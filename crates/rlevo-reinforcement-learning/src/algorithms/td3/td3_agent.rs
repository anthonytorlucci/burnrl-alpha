//! Twin Delayed DDPG (TD3) agent: actor, twin critics, and replay buffer
//! management.
//!
//! [`Td3Agent`] pairs a single deterministic actor with **two** Q-critics
//! (each with its own Polyak-averaged target), a uniform FIFO replay buffer,
//! and a Gaussian exploration module shared with DDPG. The three deltas
//! relative to [`crate::algorithms::ddpg::ddpg_agent::DdpgAgent`] are
//! (1) twin critics with a `min`-of-targets Bellman backup,
//! (2) Gaussian target-policy smoothing via
//! `super::target_smoothing::smoothed_target_action`, and
//! (3) a delayed actor update every `policy_frequency`-th critic step,
//! alongside a target Polyak update on its own, independently configured
//! cadence (ADR 0058).
//!
//! A driver steps the agent through its [`Agent`] impl.

use rlevo_core::agent::{Agent, Transition};
use rlevo_core::fitness::{Metric, UPDATE_TARGET};
use std::marker::PhantomData;

use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Tensor, TensorData};
use rand::Rng;
use rand::RngExt;

use crate::algorithms::shared::{assert_batch_rank, row_len, upload_one, upload_rows};
use crate::replay::{
    ActionVec, ContinuousTransition, ReplayStrategy, UniformReplay, UniformReplayConfig,
};
use rlevo_core::action::BoundedAction;
use rlevo_core::base::HostRow;
use rlevo_core::config::Validate;
use rlevo_core::environment::EpisodeStatus;

use crate::algorithms::ddpg::exploration::GaussianNoise;
#[cfg(test)]
use crate::algorithms::shared::param_checksum;
use crate::algorithms::shared::{
    FiniteLossGuard, FiniteObsGuard, FiniteRewardGuard, Slot, UNIFORM_REPLAY_BETA,
    action_bound_tensors, assert_bounds_match_components, rl_counter, with_action_buf,
};
use crate::algorithms::td3::target_smoothing::smoothed_target_action;
use crate::algorithms::td3::td3_config::Td3TrainingConfig;
use crate::algorithms::td3::td3_model::{ContinuousQ, DeterministicPolicy};
use crate::utils::{PolyakError, compute_target_q_values, polyak_update};

/// Summary values returned by a single [`Td3Agent::learn_step`].
#[derive(Debug, Clone, Copy)]
pub struct LearnOutcome {
    /// Sum of the two critics' mean-squared Bellman errors on this batch.
    pub critic_loss: f32,
    /// Actor loss, or `None` on critic-only iterations (delayed-update
    /// skips).
    pub actor_loss: Option<f32>,
    /// Mean of `min(q1, q2)` across the batch.
    pub q_mean: f32,
}

/// Computes the twin-critic TD target:
/// `$y = r + \gamma \cdot (1 - \text{terminated}) \cdot \min(Q_1', Q_2')$`.
///
/// Exposed at crate visibility so the unit tests can cover the core TD3
/// invariant without standing up a full agent.
pub(crate) fn compute_twin_critic_target(
    rewards: Tensor<1>,
    next_q1: Tensor<1>,
    next_q2: Tensor<1>,
    terminated: Tensor<1>,
    gamma: f32,
) -> Tensor<1> {
    let min_q = next_q1.min_pair(next_q2);
    compute_target_q_values(rewards, min_q, terminated, gamma)
}

/// Twin Delayed DDPG (TD3) agent.
///
/// Holds the live actor, two independent critics, their three Polyak-averaged
/// target networks, three separate Adam optimizers, a FIFO replay buffer, and
/// A driver steps it through its [`Agent`] impl; [`remember`](Self::remember)
/// and [`learn_step`](Self::learn_step) let a caller pace the learning itself.
///
/// # Const generics
///
/// Same layout as [`DdpgAgent`](crate::algorithms::ddpg::ddpg_agent::DdpgAgent):
/// - `BOR` — the rank of the batch of observations the model takes: the
///   observation's rank, `O::SHAPE.len()`, plus the batch axis. The
///   constructor asserts the relation when the crate is built (ADR 0101), so a
///   mismatch fails `cargo build` and `cargo test`; `cargo check` does not
///   report it.
///
/// # Network ownership
///
/// The actor and both critics live in a `Slot`, because Burn's
/// [`ModuleOptimizer::step`](burn::optim::ModuleOptimizer::step) consumes the module it
/// updates and each network must briefly leave the agent to be trained. Every
/// *fallible* operation — the forward pass, the loss, `backward`, and gradient
/// reduction — instead runs on a borrow, so a network is out of the agent only
/// for the duration of the `step` call itself. The actor and the two critics are
/// stepped in three disjoint windows: a panic while stepping `critic_1` leaves
/// `critic_2` and the actor fully intact and usable.
///
/// # Panics
///
/// If `ModuleOptimizer::step` itself panics (a shape mismatch, a device error), the
/// network it was stepping is lost; `Slot` documents why that residual window
/// cannot be closed. The agent is then *poisoned* with respect to that one
/// network: every later read of it — [`act`](Self::act),
/// [`inference_net`](Self::inference_net), [`learn_step`](Self::learn_step) —
/// panics with a message naming the cause and the remedy, which is to rebuild
/// the agent from a fresh network.
pub struct Td3Agent<Actor, Critic, O, A, const BOR: usize>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    actor: Slot<Actor>,
    /// Plain-device snapshot of `actor`, refreshed after every applied actor
    /// gradient step. Serves action selection, `inference_net`, and target
    /// Polyak updates without building an autodiff graph.
    actor_snapshot: Actor,
    target_actor: Actor,
    critic_1: Slot<Critic>,
    critic_2: Slot<Critic>,
    target_critic_1: Critic,
    target_critic_2: Critic,
    actor_opt: ModuleOptimizer,
    critic_1_opt: ModuleOptimizer,
    critic_2_opt: ModuleOptimizer,
    buffer: UniformReplay<ContinuousTransition<O>>,
    exploration: GaussianNoise,
    low: &'static [f32],
    high: &'static [f32],
    /// `[1, COMPONENTS]` per-component bounds for the Eq. 14 target clip,
    /// built once at construction on the plain device — see
    /// [`action_bound_tensors`].
    low_t: Tensor<2>,
    high_t: Tensor<2>,
    config: Td3TrainingConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where the target path runs.
    plain_device: Device,
    step: usize,
    critic_updates: usize,
    last_actor_loss: f32,
    /// Most recent *applied* critic-1 loss — carried forward across a
    /// non-finite skip so the reported metric never folds in a NaN.
    last_qf1_loss: f32,
    /// Most recent *applied* critic-2 loss (see [`Self::last_qf1_loss`]).
    last_qf2_loss: f32,
    /// Most recent batch-mean `min(q1, q2)` from a step where both critics
    /// applied — carried forward whenever either critic update is skipped.
    last_q_mean: f32,
    /// Non-finite-loss guard for the critic-1 loss site (ADR 0056). The
    /// **skip** fires on every occurrence (ADR 0056, Decision 3, reaffirmed by
    /// ADR 0072, Decision 1); the **`warn!`** follows a decade schedule — at the
    /// 1st, 10th, 100th, … skip, each line carrying the running total (ADR
    /// 0072). The count itself is per-site and readable via
    /// [`skipped_critic_1_updates`](Self::skipped_critic_1_updates).
    critic_1_guard: FiniteLossGuard,
    /// Non-finite-loss guard for the critic-2 loss site. Independent counter and
    /// independent decade schedule; read it via
    /// [`skipped_critic_2_updates`](Self::skipped_critic_2_updates).
    critic_2_guard: FiniteLossGuard,
    /// Non-finite-loss guard for the actor loss site. Independent counter and
    /// independent decade schedule; read it via
    /// [`skipped_actor_updates`](Self::skipped_actor_updates).
    actor_guard: FiniteLossGuard,
    /// Non-finite-reward guard for the `remember` ingestion site (ADR 0065).
    /// Drops the transition on every occurrence; the `warn!` escalates
    /// by decades.
    reward_guard: FiniteRewardGuard,
    /// Non-finite-**observation** guard for the `remember` ingestion site (ADR
    /// 0067). Drops the transition on every occurrence; the `warn!`
    /// escalates by decades. Runs *after* [`Self::reward_guard`], which returns
    /// early — so the two counters are not additive (see
    /// [`dropped_observations`](Self::dropped_observations)).
    obs_guard: FiniteObsGuard,
    /// Non-finite-observation guard for the action-selection sites
    /// ([`act`](Self::act), [`act_with`](Self::act_with)). Detect-and-report
    /// only: it counts and warns, and the action is returned unchanged (ADR
    /// 0067 Decision 4).
    act_obs_guard: FiniteObsGuard,
    /// Reusable host staging buffer for the ingestion-side row-finiteness
    /// check. `remember` takes `&mut self`, so it can own one buffer and
    /// amortize the allocation across calls; the `&self` action-selection path
    /// cannot, and pays a per-call `Vec` instead — see [`act`](Self::act).
    obs_scratch: Vec<f32>,
    _action: PhantomData<A>,
    /// Whether the [`Agent`] impl explores and learns (`true`, the state a
    /// new agent starts in) or acts greedily and learns nothing; see
    /// [`Agent::set_training`].
    training: bool,
}

impl<Actor, Critic, O, A, const BOR: usize> std::fmt::Debug for Td3Agent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Td3Agent")
            .field("step", &self.step)
            .field("critic_updates", &self.critic_updates)
            .field("buffer_len", &self.buffer.len())
            .field("sigma", &self.exploration.sigma())
            .field("low", &self.low)
            .field("high", &self.high)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<Actor, Critic, O, A, const BOR: usize> Td3Agent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    /// Constructs a new agent from pre-built actor and two independent
    /// critic networks.
    ///
    /// The caller is expected to initialise `critic_1` and `critic_2` with
    /// different random seeds — Fujimoto et al. rely on independent initial
    /// errors so the `min` target actually suppresses overestimation.
    ///
    /// The agent trains on `device` with autodiff on, and switches all three
    /// networks to training ([`Module::train`](burn::module::Module::train)), so
    /// networks built on a plain device train as well. Target networks are
    /// [`valid`](burn::module::Module::valid) snapshots of the supplied modules.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`](rlevo_core::config::ConfigError) if `config`
    /// fails [`Td3TrainingConfig::validate`](rlevo_core::config::Validate::validate).
    ///
    /// # Panics
    ///
    /// Panics if `A`'s [`BoundedAction`] impl violates its length contract —
    /// i.e. if `A::low().len()` or `A::high().len()` differs from
    /// `A::COMPONENTS`. `&'static [f32]` cannot carry that guarantee in the
    /// type system (ADR 0053), so it is checked once here rather than being
    /// discovered as an out-of-bounds index mid-episode.
    pub fn new(
        actor: Actor,
        critic_1: Critic,
        critic_2: Critic,
        config: Td3TrainingConfig,
        device: Device,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BOR>();
        assert_bounds_match_components::<A>();
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let actor = actor.train();
        let critic_1 = critic_1.train();
        let critic_2 = critic_2.train();
        let actor_snapshot = actor.valid();
        let target_actor = actor_snapshot.clone();
        let target_critic_1 = critic_1.valid();
        let target_critic_2 = critic_2.valid();
        let adam = config.optimizer.clone();
        let (actor_opt, critic_1_opt, critic_2_opt) = match &config.clip_grad {
            Some(clip) => (
                adam.clone().with_grad_clipping(Some(clip.clone())).init(),
                adam.clone().with_grad_clipping(Some(clip.clone())).init(),
                adam.clone().with_grad_clipping(Some(clip.clone())).init(),
            ),
            None => (
                adam.clone().init(),
                adam.clone().init(),
                adam.clone().init(),
            ),
        };
        let exploration = GaussianNoise::new(config.exploration_noise);
        let (low_t, high_t) = action_bound_tensors::<A>(&plain_device);
        // The capacity is a runtime config field, not a literal, so it takes
        // the fallible path: an out-of-range value is a `ConfigError` naming
        // `capacity`, never an allocation abort inside `VecDeque`.
        let buffer = UniformReplay::from_config(UniformReplayConfig {
            capacity: config.replay_buffer_capacity,
        })?;
        Ok(Self {
            training: true,
            actor: Slot::new(actor),
            actor_snapshot,
            target_actor,
            critic_1: Slot::new(critic_1),
            critic_2: Slot::new(critic_2),
            target_critic_1,
            target_critic_2,
            actor_opt,
            critic_1_opt,
            critic_2_opt,
            buffer,
            exploration,
            low: A::low(),
            high: A::high(),
            low_t,
            high_t,
            config,
            device,
            plain_device,
            step: 0,
            critic_updates: 0,
            last_actor_loss: 0.0,
            last_qf1_loss: 0.0,
            last_qf2_loss: 0.0,
            last_q_mean: 0.0,
            critic_1_guard: FiniteLossGuard::new("td3/critic_1"),
            critic_2_guard: FiniteLossGuard::new("td3/critic_2"),
            actor_guard: FiniteLossGuard::new("td3/actor"),
            reward_guard: FiniteRewardGuard::new("td3/remember"),
            obs_guard: FiniteObsGuard::ingestion("td3/remember"),
            act_obs_guard: FiniteObsGuard::act("td3/act"),
            obs_scratch: Vec::new(),
            _action: PhantomData,
        })
    }

    /// Number of transitions currently stored.
    #[must_use]
    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    /// Global env-step count.
    #[must_use]
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of critic updates **attempted** so far. Exposed for tests that
    /// need to verify the delayed-update schedule.
    ///
    /// This is the cadence counter both the actor gate (`policy_frequency`) and
    /// the target gate ([`TargetUpdate::fires_at`]) read, so it advances
    /// **unconditionally** — including on a learn step whose critic loss was
    /// non-finite and therefore skipped (ADR 0059, Decision 4). It is an
    /// attempt count, not an applied count.
    ///
    /// Subtract [`skipped_critic_1_updates`](Self::skipped_critic_1_updates) or
    /// [`skipped_critic_2_updates`](Self::skipped_critic_2_updates) to recover how many of those
    /// attempts actually reached that critic's optimizer:
    /// `$\text{applied} = \text{attempts} - \text{skipped}$`.
    ///
    /// [`TargetUpdate::fires_at`]: crate::target::TargetUpdate::fires_at
    #[must_use]
    pub fn critic_updates(&self) -> usize {
        self.critic_updates
    }

    /// Number of critic-1 gradient updates skipped because the critic-1 loss
    /// was non-finite (ADR 0056, ADR 0072).
    ///
    /// Each skip is one entered learn step whose `backward()` and optimizer step were both
    /// suppressed so a `NaN`/`$\pm\infty$` loss could not be folded into critic-1's weights.
    /// [`critic_updates`](Self::critic_updates) counts **attempts** and advances anyway, so
    /// `$\text{applied} = \text{critic\_updates}() - \text{skipped\_critic\_1\_updates}()$`.
    ///
    /// # Not the same event as a *drop*
    ///
    /// [`dropped_transitions`](Self::dropped_transitions) and
    /// [`dropped_observations`](Self::dropped_observations) count **data that
    /// never entered the replay buffer**. This counts an **update that never
    /// reached the optimizer**. A run can have zero drops and many skips (a
    /// diverging critic on clean data), or the reverse.
    ///
    /// # The two critics skip independently
    ///
    /// Critic-1 and critic-2 run their `backward()` + optimizer step in
    /// disjoint windows on independent graphs, each behind its own guard, so
    /// one can skip while the other applies on the very same learn step. Do not
    /// expect these two counters to agree.
    #[must_use]
    pub const fn skipped_critic_1_updates(&self) -> u64 {
        self.critic_1_guard.skipped()
    }

    /// Number of critic-2 gradient updates skipped because the critic-2 loss
    /// was non-finite (ADR 0056, ADR 0072).
    ///
    /// The critic-1 counter's twin; see
    /// [`skipped_critic_1_updates`](Self::skipped_critic_1_updates) for the
    /// attempts-versus-skips relationship, the skip-versus-drop distinction,
    /// and why the two critics' counts need not agree.
    #[must_use]
    pub const fn skipped_critic_2_updates(&self) -> u64 {
        self.critic_2_guard.skipped()
    }

    /// Number of actor gradient updates skipped because the actor loss was
    /// non-finite (ADR 0056, ADR 0072).
    ///
    /// # Not comparable with the critic counts
    ///
    /// The actor guard sits **inside** the `policy_frequency` cadence block
    /// (Fujimoto et al. 2018 delayed policy update), so the actor is
    /// only *attempted* on every `policy_frequency`-th critic update. At the
    /// shipped default of `2` the actor therefore has roughly half as many
    /// attempts as either critic, and a smaller skip count than critic-1 does
    /// **not** mean the actor is healthier. Compare each count against its own
    /// attempt base — `critic_updates() / policy_frequency` for the actor — not
    /// against another site's.
    ///
    /// The skip-versus-drop distinction is the same as for
    /// [`skipped_critic_1_updates`](Self::skipped_critic_1_updates): a *drop*
    /// is data that never entered the buffer, a *skip* is an update that never
    /// reached the optimizer.
    #[must_use]
    pub const fn skipped_actor_updates(&self) -> u64 {
        self.actor_guard.skipped()
    }

    /// Total gradient updates skipped for a non-finite loss across **all** of
    /// this agent's loss sites — critic-1, critic-2 and the actor.
    ///
    /// This is the canonical `skipped_updates` metric (ADR 0072). It exists as the single aggregation point on purpose: a
    /// future fourth loss site is added to this sum once, and cannot be
    /// silently omitted from the reporting path.
    ///
    /// The sum is `saturating_add`-chained, so it pins at `u64::MAX` rather than wrapping — an
    /// unreachable total in practice, but a wrapped one would read as a
    /// *healthy* run.
    ///
    /// # It is a sum of unlike terms
    ///
    /// The three sites do not share an attempt base — the actor is only
    /// attempted every `policy_frequency`-th critic update, the critics on
    /// every one — so this total is a throughput figure ("this many updates
    /// never reached an optimizer"), not a rate. Read the per-site accessors to
    /// attribute it.
    #[must_use]
    pub const fn skipped_updates(&self) -> u64 {
        self.critic_1_guard
            .skipped()
            .saturating_add(self.critic_2_guard.skipped())
            .saturating_add(self.actor_guard.skipped())
    }

    /// Samples an action for the current observation.
    ///
    /// Before `learning_starts` steps, draws a uniform random action on
    /// `[low, high]`. Afterwards runs the actor, adds Gaussian exploration
    /// noise, and clips to the action bounds. The unnoised policy mean is
    /// emitted when `training == false`.
    ///
    /// # Behavior on a non-finite observation
    ///
    /// The observation row is checked for finiteness before it reaches the actor. A `NaN` /
    /// `$\pm\infty$` row is **counted and warned about, and the action is returned unchanged** —
    /// nothing is substituted, no fallback is returned, and the clamping is not altered (ADR 0067
    /// Decision 4). Read the count with
    /// [`degenerate_action_selections`](Self::degenerate_action_selections).
    ///
    /// The warm-up branch is deliberately outside the check: it never reads
    /// `obs`, so no action was selected *from* a poisoned observation there.
    /// The step is still caught at [`remember`](Self::remember).
    ///
    /// # Why the check stays
    ///
    /// Under Burn 0.21 the continuous failure mode was **backend-split**.
    /// Measured on Pendulum/DDPG, whose actor path is the same shape as this
    /// one: on wgpu/Metal a non-finite observation yielded `raw_actor = [NaN]`
    /// and an action whose `is_valid()` was `false`; on Flex `relu` rescued
    /// `NaN` to `0.0`, so the actor emitted a finite, plausible, in-bounds
    /// torque (measured `0.08646313`) from a **fully** `NaN` observation, with
    /// `is_valid() == true`, and nothing downstream could see it.
    ///
    /// Burn 0.22's `relu` propagates `NaN` on every backend measured (Flex and
    /// wgpu/Metal), so both now return an action with `is_valid() == false`.
    /// The check names the cause where that action shows only the effect, and
    /// it remains the one observer on any backend whose `relu` erases `NaN`.
    ///
    /// # The clamp here is host `f32::clamp`, and must stay that way
    ///
    /// Every continuous act-path clip in this crate is [`f32::clamp`] over a
    /// `&[f32]` already read back from the actor — **not** `Tensor::clamp`.
    /// `f32::clamp(NaN, lo, hi)` propagates `NaN`, and does so identically on
    /// every backend, so ADR 0066's `clamp_preserving_nan` does **not** apply
    /// here and must not be introduced. Moving this clip into tensor space
    /// would make it depend on each backend's `Tensor::clamp` again — the C51
    /// defect: Burn 0.21's wgpu rescued `NaN` to the lower bound, turning a
    /// reported failure into a plausible in-domain torque with `is_valid()`
    /// back to `true`. (TD3's *target-smoothing* clip is a separate,
    /// tensor-space site on the learn path — this note is about the act path
    /// only.)
    ///
    /// # The action type validates nothing on this path
    ///
    /// The action is built with
    /// [`ContinuousAction::from_slice`](rlevo_core::action::ContinuousAction::from_slice),
    /// which is unchecked by contract, so an action type's own `NaN` rejection
    /// is bypassed here (`PendulumAction::new` rejects `NaN`; no agent calls
    /// it). ADR 0067 records that as deliberately out of scope — do not read
    /// the returned `A` as having been validated.
    ///
    /// # Panics
    ///
    /// Panics if the actor slot was poisoned by a panic inside an earlier
    /// actor optimizer step (see the type-level docs); the agent must then be
    /// rebuilt. Also panics if the actor's output tensor is not `f32`, or if
    /// it yields fewer than `A::COMPONENTS` values: that host-read is an
    /// `.expect` on a named invariant, the form the Error Handling section of
    /// `docs/rules.md` sanctions here because `act` returns a bare action and
    /// so has no error channel to report the failure through — making the path
    /// fallible is a breaking change, deferred and tracked separately.
    fn select(&self, obs: &O, training: bool, rng: &mut (impl Rng + ?Sized)) -> A {
        if training && self.step < self.config.learning_starts {
            return with_action_buf(A::COMPONENTS, |buf| {
                for (i, dst) in buf.iter_mut().enumerate() {
                    *dst = rng.random_range(self.low[i]..=self.high[i]);
                }
                A::from_slice(buf)
            });
        }

        // `&self` (agents must stay `Sync` — the evolution layer evaluates them in parallel), so
        // the staging buffer cannot be a field and must not be a shared `RefCell` / `Mutex`. Cost
        // of the deliberate alternative: one `Vec<f32>` allocation per call, and only for f32
        // feature-vector observations (`$\leq 24$` elements in this workspace). The four
        // integer-backed observation types override `row_is_finite` without touching `scratch`, so
        // this `Vec` is never allocated into for them (ADR 0067, Decision 2).
        let _ = self.actor.get();
        let mut scratch: Vec<f32> = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));

        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        let raw: Tensor<2> = self.actor_snapshot.forward(batched);
        let data = raw.into_data().convert::<f32>();
        let slice = data.as_slice::<f32>().expect("actor output is f32");
        let mean = &slice[..A::COMPONENTS];
        with_action_buf(A::COMPONENTS, |out| {
            if training {
                self.exploration
                    .apply_into(mean, self.low, self.high, out, rng);
            } else {
                for (dst, ((&v, &lo), &hi)) in out
                    .iter_mut()
                    .zip(mean.iter().zip(self.low.iter()).zip(self.high.iter()))
                {
                    *dst = v.clamp(lo, hi);
                }
            }
            A::from_slice(out)
        })
    }

    /// Snapshots the actor onto the plain (non-autodiff) device for repeated
    /// greedy inference.
    ///
    /// Returns a frozen inference handle for use with
    /// [`act_with`](Self::act_with). Snapshot once after training, then reuse
    /// across many steps — the snapshot goes stale if the actor is updated
    /// again.
    ///
    /// # Panics
    ///
    /// Panics if the actor slot was poisoned by a panic inside an earlier
    /// actor optimizer step (see the type-level docs); the agent must then be
    /// rebuilt.
    #[must_use]
    pub fn inference_net(&self) -> Actor {
        let _ = self.actor.get();
        self.actor_snapshot.clone()
    }

    /// Deterministic action against a pre-snapshotted inner actor.
    ///
    /// Equivalent to `act(obs, false, _)` (the unnoised, bound-clipped policy
    /// mean) evaluated against a caller-held frozen snapshot from
    /// [`inference_net`](Self::inference_net). [`act`](Self::act) itself also
    /// runs on the plain device via the agent's cached snapshot (ADR 0117).
    ///
    /// # Behavior on a non-finite observation
    ///
    /// Identical to [`act`](Self::act), and sharing its counter: the row is
    /// checked, a non-finite row is counted and warned about, and the action is
    /// returned **unchanged**. See [`act`](Self::act) for why nothing is
    /// substituted, why the backends disagreed under Burn 0.21, and why the
    /// clamp below must stay a host [`f32::clamp`].
    ///
    /// # Panics
    ///
    /// Panics if the actor's output tensor is not `f32`, or if it yields fewer
    /// than `A::COMPONENTS` values. Both indicate the supplied `net` does not
    /// match the action type this agent was built for. Making this path
    /// fallible so the first of those becomes an `Err` instead is deferred
    /// and tracked separately.
    #[must_use]
    pub fn act_with(&self, net: &Actor, obs: &O) -> A {
        // Function-local for the same `&self` / `Sync` reason as `act`.
        let mut scratch: Vec<f32> = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));

        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        let raw: Tensor<2> = net.forward(batched);
        let data = raw.into_data().convert::<f32>();
        let slice = data.as_slice::<f32>().expect("actor output is f32");
        with_action_buf(A::COMPONENTS, |out| {
            for (dst, ((&v, &lo), &hi)) in out.iter_mut().zip(
                slice[..A::COMPONENTS]
                    .iter()
                    .zip(self.low.iter())
                    .zip(self.high.iter()),
            ) {
                *dst = v.clamp(lo, hi);
            }
            A::from_slice(out)
        })
    }

    /// Appends a transition to the replay buffer, evicting the oldest entry
    /// when the buffer is at capacity.
    ///
    /// Each call counts one environment step, whether the transition is
    /// stored or dropped: the counter `learning_starts` gates learning on.
    ///
    /// # Arguments
    ///
    /// - `status` — the snapshot's status, unchanged. When the transition is
    ///   sampled, only [`EpisodeStatus::Terminated`] zeroes the Bellman
    ///   bootstrap; after a truncation (a time-limit cut) `next_obs` is a
    ///   genuine continuation state whose value is still bootstrapped. See
    ///   [`Transition::status`].
    ///
    /// [`Transition::status`]: rlevo_core::agent::Transition::status
    /// [`EpisodeStatus::Terminated`]: rlevo_core::environment::EpisodeStatus::Terminated
    ///
    /// # Behavior
    ///
    /// A non-finite `reward` (`NaN` or `$\pm\infty$`) is **discarded, not stored**: the transition
    /// never enters the replay buffer and the call is otherwise a no-op. Storing it would let every
    /// minibatch that later resampled it produce a non-finite loss, which `FiniteLossGuard` then
    /// skips — silently costing gradient updates for as long as the poisoned transition stayed
    /// resident (ADR 0065). A `tracing::warn!` fires on the 1st, 10th, 100th, … drop; use
    /// [`dropped_transitions`](Self::dropped_transitions) to detect the loss programmatically.
    ///
    /// A non-finite **observation** — on either `obs` or `next_obs` — is
    /// discarded the same way, with its own counter
    /// ([`dropped_observations`](Self::dropped_observations)) and its own
    /// decade-scheduled `warn!` (ADR 0067). The reward check runs
    /// **first** and returns early, so a transition that is bad in both ways
    /// increments only `dropped_transitions`.
    pub fn remember(
        &mut self,
        obs: O,
        action: &A,
        reward: f32,
        next_obs: O,
        status: EpisodeStatus,
    ) {
        // Every step offered counts, stored or dropped: `learning_starts` and
        // the replay schedule read environment steps, not stored transitions.
        self.step += 1;
        if !self.reward_guard.admit(reward) {
            return;
        }
        // Ordering is load-bearing and documented on both accessors: the reward
        // guard above already returned, so this counter never sees a
        // both-bad transition.
        //
        // `&mut self` here, so the staging buffer is the agent-owned field and
        // the check costs no allocation after the first call. `&&`
        // short-circuits: a poisoned `obs` skips staging `next_obs` entirely.
        let rows_finite = obs.row_is_finite(&mut self.obs_scratch)
            && next_obs.row_is_finite(&mut self.obs_scratch);
        if !self.obs_guard.admit(rows_finite) {
            return;
        }
        self.buffer.push(ContinuousTransition {
            obs,
            action: ActionVec::from_slice(action.as_slice()),
            reward,
            next_obs,
            status,
        });
    }

    /// Number of transitions [`remember`](Self::remember) discarded because
    /// their reward was non-finite.
    ///
    /// A non-zero count means those environment steps **never entered the
    /// replay buffer** and can never be sampled — the agent learned nothing
    /// from them. Watch it to detect a misbehaving environment (a division by
    /// zero, an unbounded accumulator, an exploding dynamics term in its reward
    /// function): the guard keeps the poison out of the buffer, but only the
    /// caller knows whether the resulting data loss invalidates the run. A
    /// persistently rising count also explains a buffer that never reaches
    /// `batch_size`, i.e. training that silently never starts.
    ///
    /// # Not additive with [`dropped_observations`](Self::dropped_observations)
    ///
    /// The reward check runs **first** in [`remember`](Self::remember) and
    /// returns early, so a transition carrying both a non-finite reward and a
    /// non-finite observation increments **only this** counter. The two will
    /// legitimately disagree; neither is the total number of dropped
    /// transitions on its own, and their **sum** is that total (ADR 0067
    /// Consequences).
    #[must_use]
    pub const fn dropped_transitions(&self) -> u64 {
        self.reward_guard.dropped()
    }

    /// Number of transitions [`remember`](Self::remember) discarded because `obs` or `next_obs`
    /// carried a non-finite value (`NaN` / `$\pm\infty$`).
    ///
    /// A non-zero count means those environment steps **never entered the
    /// replay buffer** and can never be sampled. The usual source is the
    /// environment's own state update — a division by zero, an unbounded
    /// accumulator, or an exploding physics/dynamics term — which for the
    /// continuous agents is the whole rapier/box2d family. As with
    /// [`dropped_transitions`](Self::dropped_transitions), a persistently
    /// rising count explains a buffer that never reaches `batch_size`, i.e.
    /// training that silently never starts.
    ///
    /// Not test-gated: `remember` is public API driven directly from outside
    /// this crate (integration tests, benches, hand-rolled training loops), so
    /// a caller needs a programmatic way to discover that its data was dropped
    /// rather than having to scrape log output.
    ///
    /// # Not additive with [`dropped_transitions`](Self::dropped_transitions)
    ///
    /// The reward guard runs **first** and returns early, so a transition that
    /// is bad in both ways increments only `dropped_transitions` and **not**
    /// this counter. Expect the two to disagree; each drop increments exactly
    /// one of them, so their **sum** is the total number of dropped
    /// transitions and neither is that total on its own (the Consequences
    /// section of ADR 0067).
    #[must_use]
    pub fn dropped_observations(&self) -> u64 {
        self.obs_guard.count()
    }

    /// Number of actions [`act`](Self::act) / [`act_with`](Self::act_with)
    /// returned from a **non-finite observation**.
    ///
    /// This is not a drop count: per ADR 0067, Decision 4, the action was
    /// selected, clamped, and returned to the caller unchanged. Every step it
    /// counts is unattributable — on the CPU backend the network erased the
    /// observation and returned a finite, in-bounds, `is_valid() == true`
    /// action, and no loss guard, Q-value check, or action-validity check will
    /// ever fire on it. Treat a non-zero count as invalidating the affected
    /// episode's return, and fix the observation source.
    ///
    /// # Comparability across algorithms
    ///
    /// This count is comparable **within** an algorithm family across runs. It
    /// is **not** comparable between the discrete and the continuous family
    /// during the early exploration / warm-up period, because the two families
    /// place the guard on opposite sides of their random-action branch.
    ///
    /// - **Discrete** (`dqn`, `c51`, `qrdqn`) — the guard sits *inside* the
    ///   `$\epsilon$`-explore branch, and the greedy branch delegates to `act_greedy`,
    ///   which guards itself. So **every** `act` call is counted, including the
    ///   whole early period where `epsilon_start = 1.0` means every action is
    ///   random and `obs` is read *only* to run this check.
    /// - **Continuous** (`ddpg`, `td3`, `sac`) — the guard sits *after* the
    ///   `learning_starts` warm-up early return, which draws a uniform random
    ///   action without ever reading `obs`. So while `step < learning_starts`
    ///   (and `training == true`) the count moves on **zero** calls.
    ///
    /// Both placements are correct for their own path — there is no
    /// observation read to attribute in the continuous warm-up branch — so this
    /// is a reporting caveat, not a defect. The practical consequence: a DQN
    /// run and a comparably configured SAC run over the same environment will
    /// report very different counts across their opening steps for reasons of
    /// guard placement, not environment health. Compare like with like, and
    /// note that the continuous family's `remember`-side
    /// [`dropped_observations`](Self::dropped_observations) *does* cover the
    /// warm-up steps.
    #[must_use]
    pub fn degenerate_action_selections(&self) -> u64 {
        self.act_obs_guard.count()
    }

    /// Test-only view of the Bellman bootstrap masks currently held in the
    /// replay buffer, oldest first.
    ///
    /// Exists so the driven tests can assert that a *truncated* step was
    /// recorded with `terminated = false` — the invariant that separates a
    /// time-limit cutoff from a real MDP termination.
    #[cfg(test)]
    pub(crate) fn replay_terminated_flags(&self) -> Vec<bool> {
        self.buffer
            .iter()
            .map(|t| t.status.is_terminated())
            .collect()
    }

    /// Test-only parameter checksums of the three **target** networks, as
    /// `[target_actor, target_critic_1, target_critic_2]`.
    ///
    /// The target-network observation seam of ADR 0058: nothing else in this
    /// crate can read a target's weights, which is how the two-schedule
    /// defect survived its tests. Paired with
    /// [`live_checksums`](Self::live_checksums) it makes a target update's
    /// *cadence* and *magnitude* both assertable — see
    /// [`param_checksum`](crate::algorithms::shared::param_checksum) for why a
    /// sum suffices under Polyak averaging.
    #[cfg(test)]
    pub(crate) fn target_checksums(&self) -> [f64; 3] {
        [
            param_checksum(&self.target_actor),
            param_checksum(&self.target_critic_1),
            param_checksum(&self.target_critic_2),
        ]
    }

    /// Test-only parameter checksums of the three **live** networks, in the
    /// same order as [`target_checksums`](Self::target_checksums).
    #[cfg(test)]
    pub(crate) fn live_checksums(&self) -> [f64; 3] {
        [
            param_checksum(self.actor.get()),
            param_checksum(self.critic_1.get()),
            param_checksum(self.critic_2.get()),
        ]
    }

    /// Returns `true` once the warm-up period has elapsed and the buffer has
    /// enough transitions to draw a batch.
    fn can_learn(&self) -> bool {
        self.buffer.len() >= self.config.batch_size && self.step >= self.config.learning_starts
    }

    /// Runs one learning step.
    ///
    /// 1. Samples a uniformly random batch of size `batch_size` (with
    ///    replacement) from the replay buffer.
    /// 2. Builds the twin-critic TD target on the plain (non-autodiff) device:
    ///    `$y = r + \gamma(1-d) \cdot \min(Q_1'(s', a'), Q_2'(s', a'))$`
    ///    where `$a' = \text{clip}(\text{target\_actor}(s') + \text{clip}(\mathcal{N}(0, \sigma^2), -c, c), \text{low}, \text{high})$`
    ///    (target-policy smoothing; see `super::target_smoothing`).
    /// 3. Runs an independent backward pass and Adam step for each critic.
    /// 4. Every `policy_frequency`-th critic step, updates the actor with
    ///    deterministic policy gradient against `critic_1`.
    /// 5. Every [`target_update.every()`](crate::target::TargetUpdate::every)-th
    ///    critic step, Polyak-averages all three target networks. When both
    ///    cadences fire on the same critic update — as they do at the shipped
    ///    defaults — step 4 runs first, so no target tracks a stale actor.
    ///
    /// Returns `None` if the agent is still in warm-up
    /// (`can_learn` returns `false`).
    ///
    /// Every fallible stage — forward, loss, `backward`, gradient reduction —
    /// runs on a borrow of the network, so a panic anywhere in this method
    /// other than inside an optimizer step leaves all three networks intact and
    /// the agent usable.
    ///
    /// # Panics
    ///
    /// Panics if an earlier optimizer step panicked and poisoned the slot of a
    /// network this call reads. Only the network whose step unwound is lost:
    /// the three steps run in disjoint windows, so a `critic_1` step panic does
    /// not affect `critic_2` or the actor. A poisoned agent cannot be recovered
    /// and must be rebuilt — see the type-level docs.
    ///
    /// # Errors
    ///
    /// Returns a [`PolyakError`] if a target soft-update finds a
    /// parameter-topology mismatch between a live network and its target twin
    /// (see `polyak_update`). Every in-tree
    /// target is cloned from its active network, so this cannot occur for
    /// agents built normally.
    // The body is one linear pipeline — sample, forward, loss, backward,
    // optimizer step, priority writeback, metrics — with a borrow structure
    // around the module slot that the inline comments below depend on. Splitting
    // it into helpers to satisfy the line count would thread that borrow through
    // signatures without making the sequence easier to follow.
    #[allow(clippy::too_many_lines)]
    pub fn learn_step(
        &mut self,
        rng: &mut (impl Rng + ?Sized),
    ) -> Result<Option<LearnOutcome>, PolyakError> {
        if !self.can_learn() {
            return Ok(None);
        }
        let batch_size = self.config.batch_size;
        let device = self.device.clone();
        let plain = self.plain_device.clone();

        // --- Sample batch ---
        // `can_learn()` above already established `buffer.len() >= batch_size`,
        // so the only variant `sample` can return here is unreachable; treat it
        // as a skipped step for safety.
        let Ok(batch) = self.buffer.sample(batch_size, UNIFORM_REPLAY_BETA, rng) else {
            return Ok(None);
        };

        let obs_numel: usize = row_len::<O>();
        let action_numel: usize = A::COMPONENTS;

        let mut obs_flat: Vec<f32> = Vec::with_capacity(batch_size * obs_numel);
        let mut next_flat: Vec<f32> = Vec::with_capacity(batch_size * obs_numel);
        let mut action_flat: Vec<f32> = Vec::with_capacity(batch_size * action_numel);
        let mut rewards: Vec<f32> = Vec::with_capacity(batch_size);
        let mut terminated: Vec<f32> = Vec::with_capacity(batch_size);

        for &id in batch.ids() {
            let t = self.buffer.get(id).expect("a freshly sampled id is live");
            // Stage host-side: `to_tensor` would upload each row only to read it
            // straight back -- one wgpu sync point per row, no op in between.
            t.obs.write_host_row(&mut obs_flat);
            t.next_obs.write_host_row(&mut next_flat);
            action_flat.extend_from_slice(&t.action);
            rewards.push(t.reward);
            terminated.push(f32::from(t.status.is_terminated()));
        }

        let obs_t: Tensor<BOR> = upload_rows::<O, BOR>(obs_flat, batch_size, &device);
        let next_t_inner: Tensor<BOR> = upload_rows::<O, BOR>(next_flat, batch_size, &plain);
        let action_t: Tensor<2> = Tensor::from_data(
            TensorData::new(action_flat, [batch_size, A::COMPONENTS]),
            &device,
        );

        let rewards_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(rewards, vec![batch_size]), &plain);
        let terminated_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(terminated, vec![batch_size]), &plain);

        // --- Target computation (no autodiff) ---
        // Eq. 14's outer clip is against the `Box(low, high)` **vectors**, one
        // limit per component. Collapsing them to `low[0]`/`high[0]` is only
        // equivalent when every component shares a bound; under an asymmetric
        // space such as CarRacing's `Box([-1,0,0], [1,1,1])` it would leave
        // negative gas and brake in the target action — the "values of
        // impossible actions" the clip exists to suppress. The inner
        // `noise_clip` stays scalar: it bounds the smoothing noise *magnitude*
        // symmetrically and is scalar in the paper too.
        let raw_next_action: Tensor<2> = self.target_actor.forward(next_t_inner.clone());
        let next_actions = smoothed_target_action(
            raw_next_action,
            self.config.policy_noise,
            self.config.noise_clip,
            self.low_t.clone(),
            self.high_t.clone(),
            rng,
        );

        let next_q1: Tensor<1> = self
            .target_critic_1
            .forward(next_t_inner.clone(), next_actions.clone());
        let next_q2: Tensor<1> = self.target_critic_2.forward(next_t_inner, next_actions);
        let target_inner: Tensor<1> = compute_twin_critic_target(
            rewards_inner,
            next_q1,
            next_q2,
            terminated_inner,
            self.config.gamma,
        );
        let target: Tensor<1> = target_inner.to_device(&device);

        // --- Critic updates: two independent backward passes ---
        // Both critics stay in their slots for the forward / loss / backward
        // region; each is out of its slot only inside its own `step_with`. The
        // two windows are therefore disjoint — a panic stepping `critic_1`
        // leaves `critic_2` intact.
        let q1_pred: Tensor<1> = self.critic_1.get().forward(obs_t.clone(), action_t.clone());
        let q2_pred: Tensor<1> = self.critic_2.get().forward(obs_t.clone(), action_t);

        let q_mean = q1_pred
            .clone()
            .inner()
            .min_pair(q2_pred.clone().inner())
            .mean()
            .into_scalar::<f32>();

        let loss_1_tensor = (q1_pred - target.clone()).powi_scalar(2).mean();
        let loss_2_tensor = (q2_pred - target).powi_scalar(2).mean();
        let loss_1 = loss_1_tensor.clone().into_scalar::<f32>();
        let loss_2 = loss_2_tensor.clone().into_scalar::<f32>();

        // ADR 0056: the two critics run in DISJOINT backward+step windows
        // (independent graphs), so each site gets its own guard — a non-finite
        // loss in one critic skips only that critic's `backward()` + optimizer
        // step, while the other still updates. `loss_1`/`loss_2` are already
        // host-resident, so the check costs no extra sync. A skipped critic's
        // value is excluded from the reported metric: `last_qf{1,2}_loss`
        // carries its last *applied* value forward rather than folding in a NaN,
        // and `last_q_mean` advances only when both critics apply (since
        // `min(q1, q2)` depends on both). `critic_updates` (the actor cadence
        // counter) still advances unconditionally, per ADR 0056, Decision 3.
        let critic_1_applied = self.critic_1_guard.check(loss_1);
        if critic_1_applied {
            let grads_1 = loss_1_tensor.backward();
            let grads_1_params = GradientsParams::from_grads(grads_1, self.critic_1.get());
            self.critic_1.step_with(
                &mut self.critic_1_opt,
                self.config.critic_lr,
                grads_1_params,
            );
            self.last_qf1_loss = loss_1;
        }

        let critic_2_applied = self.critic_2_guard.check(loss_2);
        if critic_2_applied {
            let grads_2 = loss_2_tensor.backward();
            let grads_2_params = GradientsParams::from_grads(grads_2, self.critic_2.get());
            self.critic_2.step_with(
                &mut self.critic_2_opt,
                self.config.critic_lr,
                grads_2_params,
            );
            self.last_qf2_loss = loss_2;
        }

        if critic_1_applied && critic_2_applied && q_mean.is_finite() {
            self.last_q_mean = q_mean;
        }

        self.critic_updates += 1;

        // --- Actor update (every policy_frequency-th critic step) ---
        let mut actor_loss_opt: Option<f32> = None;
        if self
            .critic_updates
            .is_multiple_of(self.config.policy_frequency)
        {
            // Same shape as the critic block: the actor stays in its slot for
            // the whole fallible region, and `step_with` is its own isolated
            // window — independent of both critics'.
            let predicted_actions: Tensor<2> = self.actor.get().forward(obs_t.clone());
            let q_actor: Tensor<1> = self.critic_1.get().forward(obs_t, predicted_actions);
            let actor_loss_tensor = q_actor.mean().neg();
            let actor_loss_value = actor_loss_tensor.clone().into_scalar::<f32>();

            // ADR 0056: guard the actor site. A non-finite actor loss
            // skips the actor `backward()` + optimizer step and leaves
            // `actor_loss` reported as `None` this iteration (mirroring the
            // delayed-update skip) rather than folding a NaN into
            // `last_actor_loss`. `actor_loss_value` is already host-resident.
            if self.actor_guard.check(actor_loss_value) {
                let grads = actor_loss_tensor.backward();
                let actor_grads = GradientsParams::from_grads(grads, self.actor.get());
                self.actor
                    .step_with(&mut self.actor_opt, self.config.actor_lr, actor_grads);
                self.actor_snapshot = self.actor.get().valid();

                self.last_actor_loss = actor_loss_value;
                actor_loss_opt = Some(actor_loss_value);
            }
        }

        // --- Target Polyak updates (every target_update.every()-th critic
        // step) ---
        // This gate is deliberately *adjacent to*, not nested in, the actor
        // block above: before ADR 0058 the three Polyak calls lived inside it,
        // which made `policy_frequency` an undeclared alias for the target
        // cadence — an operator could not change Fujimoto's actor delay `d`
        // without also changing how often the targets moved. Both gates read
        // the same post-increment `critic_updates` counter, so at the shipped
        // defaults (`policy_frequency == target_update.every() == 2`) the
        // predicate is identical and the trajectory is unchanged.
        //
        // Order is load-bearing and matches the pre-ADR-0058 code exactly: the
        // actor step must precede this block, or the target actor would track a
        // stale actor for one cadence period.
        //
        // Target Polyak updates: cadence-driven (per ADR 0056, Decision 3), so they
        // run whether or not the actor step was skipped — the healthy
        // networks keep being tracked by their targets. That invariant survives
        // the move unchanged: this block never consults the actor guard, and a
        // skipped actor step still leaves `self.actor` a valid network to blend
        // from. Clone rather than move out: `polyak_update` consumes `target` by
        // value, so on `Err` the `?` returns before the reassignment and each
        // target field keeps its prior weights — no silent hard-sync onto its
        // live network (the invariant now holds via early return, and equally
        // for a panic).
        if let Some(tau) = self.config.target_update.fires_at(self.critic_updates) {
            // Poison check for critic-only steps where `policy_frequency` did
            // not fire (ADR 0058 / `Slot::get` contract).
            let _ = self.actor.get();
            self.target_actor =
                polyak_update(&self.actor_snapshot, self.target_actor.clone(), tau)?;
            self.target_critic_1 = polyak_update(
                &self.critic_1.get().valid(),
                self.target_critic_1.clone(),
                tau,
            )?;
            self.target_critic_2 = polyak_update(
                &self.critic_2.get().valid(),
                self.target_critic_2.clone(),
                tau,
            )?;
        }

        let outcome = LearnOutcome {
            // Report the most recent *applied* critic losses and Q-mean so a
            // skipped (non-finite) step carries its last healthy values forward
            // rather than poisoning the metrics with a NaN (ADR 0056, Decision 3).
            critic_loss: self.last_qf1_loss + self.last_qf2_loss,
            actor_loss: actor_loss_opt,
            q_mean: self.last_q_mean,
        };
        if critic_1_applied || critic_2_applied || actor_loss_opt.is_some() {
            self.log_update(&outcome);
        }
        Ok(Some(outcome))
    }

    /// Emits the per-update training statistics on the update-rate target
    /// ([`UPDATE_TARGET`]): every field but `step` is a metric under `rl/`.
    ///
    /// None of [`emit_metrics`](Agent::emit_metrics)'s counters are repeated
    /// here. `rl/actor_loss` is omitted on critic-only steps (or when the actor
    /// update was skipped for a non-finite loss), never logged as `0.0`.
    fn log_update(&self, outcome: &LearnOutcome) {
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/critic_loss" = outcome.critic_loss,
            "rl/actor_loss" = outcome.actor_loss,
            "rl/q_mean" = outcome.q_mean,
            "td3 update",
        );
    }

    /// Most recent actor loss (persists between policy updates).
    #[must_use]
    pub fn last_actor_loss(&self) -> f32 {
        self.last_actor_loss
    }
}

/// Driven through [`Agent`], the agent acts with exploration and learns
/// while training, and acts on its deterministic actor otherwise.
///
/// Each step [`on_transition`](Agent::on_transition) stores the transition,
/// advances the step counter and takes a learning step, which does nothing
/// until the buffer holds `learning_starts` transitions. While evaluating it
/// does nothing.
///
/// [`emit_metrics`](Agent::emit_metrics) reports six [`Metric::Counter`]s,
/// each a total since the agent was built, under `rl/`: `rl/env_steps`
/// ([`step`](Td3Agent::step)), then `rl/critic_updates`,
/// `rl/skipped_updates`, `rl/dropped_transitions`,
/// `rl/dropped_observations` and `rl/degenerate_action_selections`, each
/// what the accessor of that name returns.
impl<Actor, Critic, O, A, const BOR: usize> Agent<O, A> for Td3Agent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    fn act(&mut self, obs: &O, rng: &mut dyn Rng) -> A {
        self.select(obs, self.training, rng)
    }

    fn on_transition(&mut self, t: Transition<&O, &A>, rng: &mut dyn Rng) {
        if !self.training {
            return;
        }
        self.remember(
            t.obs.clone(),
            t.action,
            t.reward,
            t.next_obs.clone(),
            t.status,
        );
        self.learn_step(rng)
            .expect("a target network cloned from its online network shares its parameter ids");
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    fn emit_metrics(&self) -> Vec<Metric> {
        vec![
            rl_counter("env_steps", self.step() as u64),
            rl_counter("critic_updates", self.critic_updates() as u64),
            rl_counter("skipped_updates", self.skipped_updates()),
            rl_counter("dropped_transitions", self.dropped_transitions()),
            rl_counter("dropped_observations", self.dropped_observations()),
            rl_counter(
                "degenerate_action_selections",
                self.degenerate_action_selections(),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values are
    // config literals read back unchanged, or a computed result whose bit-exactness
    // is itself the property under test (that an anneal lands exactly on its
    // endpoint, that `-0.0` is accepted as the no-correction setting). A tolerance
    // would let a real regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::MAX_BUFFER_CAPACITY;
    use crate::algorithms::shared::{params_are_plain, params_train};
    use rlevo_core::config::ConstraintKind;

    #[test]
    fn test_td3agent_td3_target_is_min_of_twin_critics() {
        // `next_q1 = [2.0, 1.0, 5.0]` and `next_q2 = [3.0, 0.5, 4.0]` → element-wise min is
        // `[2.0, 0.5, 4.0]`. With `$\gamma$` = 0.9, non-terminal rewards `[0.1, 0.2, 0.3]` and
        // terminated `[0, 0, 1]`, the target is `[0.1 + 0.9*2.0, 0.2 + 0.9*0.5, 0.3 + 0.9*4.0*0]`
        // `= [1.9, 0.65, 0.3]`.
        let device = Device::flex();
        let rewards =
            Tensor::<1>::from_data(TensorData::new(vec![0.1_f32, 0.2, 0.3], vec![3]), &device);
        let next_q1 =
            Tensor::<1>::from_data(TensorData::new(vec![2.0_f32, 1.0, 5.0], vec![3]), &device);
        let next_q2 =
            Tensor::<1>::from_data(TensorData::new(vec![3.0_f32, 0.5, 4.0], vec![3]), &device);
        let terminated =
            Tensor::<1>::from_data(TensorData::new(vec![0.0_f32, 0.0, 1.0], vec![3]), &device);

        let target = compute_twin_critic_target(rewards, next_q1, next_q2, terminated, 0.9);
        let data = target.into_data().convert::<f32>();
        let slice = data.as_slice::<f32>().unwrap();
        assert!((slice[0] - 1.9).abs() < 1e-6, "row 0: {}", slice[0]);
        assert!((slice[1] - 0.65).abs() < 1e-6, "row 1: {}", slice[1]);
        assert!((slice[2] - 0.3).abs() < 1e-6, "row 2: {}", slice[2]);
    }

    // -------- non-finite-loss guard (ADR 0056) --------

    use crate::algorithms::ddpg::ddpg_model::MlpActor;
    use crate::algorithms::ddpg::ddpg_model::MlpCritic;
    use crate::test_support::{MaskContinuousAction, MaskObservation, tiny_actor, tiny_critic};
    use burn::module::{Module, ModuleMapper, Param};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::action::ContinuousAction;

    type GuardAgent = Td3Agent<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>;

    /// Replaces every float parameter of a module with `NaN`, simulating a
    /// critic that has diverged to non-finite weights — the realistic source of
    /// a single non-finite critic loss.
    struct NanInjector;

    impl ModuleMapper for NanInjector {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.mul_scalar(f32::NAN), mapper)
        }
    }

    /// Builds a `MaskObservation` from two feature values (its fields are
    /// private to `test_support`).
    fn make_obs(a: f32, b: f32) -> MaskObservation {
        MaskObservation::new([a, b])
    }

    /// Evaluates critic-2 on a fixed (obs, action) pair and reads the scalar
    /// back — a change across a learn step proves the weights were updated.
    fn critic_2_probe(agent: &GuardAgent) -> f32 {
        let device = Device::flex();
        let obs = Tensor::<2>::from_data(TensorData::new(vec![0.3_f32, 0.7], vec![1, 2]), &device);
        let act = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32], vec![1, 1]), &device);
        agent
            .critic_2
            .get()
            .forward(obs, act)
            .inner()
            .into_scalar::<f32>()
    }

    /// One diverged critic must not poison the other (ADR 0056). TD3 makes
    /// the same twin-critic independence claim as SAC: the two critics run their
    /// backward + optimizer step in disjoint windows on independent graphs, so a
    /// non-finite loss in critic-1 must skip only critic-1's update while
    /// critic-2 still learns and the agent stays finite.
    #[test]
    fn test_td3agent_one_nonfinite_critic_skips_only_that_critic() {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            critic_lr: 0.05,
            // policy_frequency = 2 keeps the actor + Polyak updates off this
            // single critic step, isolating the twin-critic disjoint-window
            // property under test.
            policy_frequency: 2,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent");

        // Prime the buffer past `batch_size` with finite transitions.
        let action = MaskContinuousAction::from_slice(&[0.0]);
        for x in [0.0_f32, 0.1, 0.2, 0.3] {
            agent.remember(
                make_obs(x, 1.0 - x),
                &action,
                0.5,
                make_obs(x + 0.1, 0.9 - x),
                EpisodeStatus::Running,
            );
        }

        // Diverge critic-1 to non-finite weights so ONLY its loss is NaN; the
        // shared Bellman target and critic-2 stay finite. Poison a *clone* of
        // the live critic-1 so its `ParamId`s are preserved and the target
        // Polyak pairing stays valid.
        let poisoned = agent.critic_1.get().clone().map(&mut NanInjector);
        agent.critic_1 = Slot::new(poisoned);

        let before = critic_2_probe(&agent);
        let mut rng = StdRng::seed_from_u64(0);
        // No panic: a panic here (e.g. a pruned shared-leaf backward) fails the
        // test outright.
        let outcome = agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent past warm-up learns");
        let after = critic_2_probe(&agent);

        // Exactly one site skipped, and it was critic-1's. These are exact
        // values, not `warning_fired()` booleans: a latch reads the same
        // whether one update or ten thousand were thrown away (ADR 0072, Decision 1),
        // and `!fired` was satisfiable by an already-fired latch.
        assert_eq!(
            agent.skipped_critic_1_updates(),
            1,
            "critic-1's non-finite loss must skip exactly this one update"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "critic-2's loss was finite: the sibling critic must be untouched, \
             at exactly zero skips"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            0,
            "the actor did not update this step (policy_frequency = 2), so it \
             cannot have skipped: exactly zero"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the aggregate is the sum of the three sites: 1 + 0 + 0"
        );

        // critic-2 still updated.
        assert!(
            (before - after).abs() > 1e-6,
            "critic-2 must still learn while critic-1 is skipped: {before} -> {after}"
        );

        // The skip kept the poison contained — no global NaN.
        assert!(after.is_finite(), "critic-2 output must stay finite");
        assert!(
            outcome.critic_loss.is_finite(),
            "the summed critic loss must stay finite despite the skipped site"
        );
        let probe_action = agent.select(&make_obs(0.2, 0.8), false, &mut rng);
        assert!(
            probe_action.as_slice()[0].is_finite(),
            "the actor must remain finite — critic-1's NaN must not reach it"
        );
    }

    // -------- skip COUNTERS (ADR 0072) --------

    /// A primed agent whose live critic-1 has diverged to `NaN` weights, so
    /// every subsequent learn step produces a non-finite critic-1 loss.
    ///
    /// Same fixture as [`td3_one_nonfinite_critic_skips_only_that_critic`],
    /// parameterised on the two cadences so a test can decide whether the actor
    /// gate and the Polyak gate fire during its run. Critic-1 is poisoned via a
    /// *clone* of the live network, preserving `ParamId`s so the target Polyak
    /// pairing stays valid.
    ///
    /// The poison is self-sustaining on purpose: critic-1's optimizer step is
    /// skipped every time, so its weights are never overwritten and stay `NaN`
    /// for the whole run — which is what makes a repeated-skip count testable
    /// at all.
    fn poisoned_critic_1_agent(policy_frequency: usize, target_update: TargetUpdate) -> GuardAgent {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            critic_lr: 0.05,
            policy_frequency,
            target_update,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent");

        let action = MaskContinuousAction::from_slice(&[0.0]);
        for x in [0.0_f32, 0.1, 0.2, 0.3] {
            agent.remember(
                make_obs(x, 1.0 - x),
                &action,
                0.5,
                make_obs(x + 0.1, 0.9 - x),
                EpisodeStatus::Running,
            );
        }

        let poisoned = agent.critic_1.get().clone().map(&mut NanInjector);
        agent.critic_1 = Slot::new(poisoned);
        assert_eq!(
            agent.skipped_updates(),
            0,
            "precondition: a freshly built agent must have skipped nothing, or every \
             count below would be reading someone else's skips"
        );
        agent
    }

    /// The counter counts **every** skip, not merely the first.
    ///
    /// Three consecutive poisoned learn steps must read exactly `3`. Three and
    /// not one: a `1` is what a bool-to-counter mistranslation produces — a
    /// latch that sets on the first occurrence and never moves again is
    /// indistinguishable from a correct counter at n = 1, and that latch is
    /// precisely what ADR 0072 replaced.
    #[test]
    fn test_td3agent_counts_repeated_loss_skips() {
        // Both cadences are pushed out to 8 so neither fires within the three
        // steps: the actor never attempts (so it cannot skip) and no Polyak
        // update can carry critic-1's NaN into `target_critic_1`, which would
        // poison the shared Bellman target and make critic-2 skip too. The
        // single varying site is critic-1's.
        let mut agent = poisoned_critic_1_agent(8, TargetUpdate::polyak(0.005, 8));
        let mut rng = StdRng::seed_from_u64(0);

        for _ in 0..3 {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
        }

        assert_eq!(
            agent.critic_updates(),
            3,
            "critic_updates counts ATTEMPTS and advances on a skip too (ADR 0059 \
             §Decision 4): three learn steps must read 3, not 0"
        );
        assert_eq!(
            agent.skipped_critic_1_updates(),
            3,
            "each of the three poisoned learn steps must increment the critic-1 skip \
             count: exactly 3, not a latched 1"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "critic-2's loss stayed finite across all three steps: exactly 0"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            0,
            "policy_frequency = 8 means the actor was never attempted in three \
             steps, so it cannot have skipped: exactly 0"
        );
        assert_eq!(
            agent.skipped_updates(),
            3,
            "the aggregate over the three sites: 3 + 0 + 0"
        );
    }

    /// The aggregate is the sum of three **different, nonzero** numbers.
    ///
    /// The parts are critic-1 = 5, critic-2 = 2, actor = 1 — aggregate **8**.
    /// Both properties of that triple are load-bearing, against two different
    /// defects:
    ///
    /// - **Pairwise unequal** catches *duplication*: an aggregate that adds one
    ///   guard twice and another not at all still reads correctly when the terms
    ///   are equal. Here every duplicated-guard sum misses — `5+5+2 = 12`,
    ///   `5+5+1 = 11`, `2+2+5 = 9`, `2+2+1 = 5`, `1+1+5 = 7`, `1+1+2 = 4`, and
    ///   the all-one-guard sums `15 / 6 / 3`.
    /// - **All nonzero** catches *omission*: a zero term contributes nothing, so
    ///   dropping its summand leaves the total unchanged. The earlier shape of
    ///   this test (2 / **0** / 1 = 3) passed against a `skipped_updates` with
    ///   `skipped_critic_2_updates()` deleted from the chain. With no zero, the
    ///   three single-term omissions give `5+2 = 7`, `5+1 = 6`, `2+1 = 3`; `8`
    ///   is reachable only by summing each guard exactly once.
    ///
    /// How the cadence produces exactly that triple, over five learn steps with
    /// `policy_frequency = 4` and the Polyak cadence pushed out to 100:
    ///
    /// - critic-1 is `NaN`-poisoned from the start and never re-stepped (its
    ///   optimizer step is skipped every time, so the poison is self-sustaining):
    ///   it skips on **all five** steps.
    /// - critic-2 and the shared Bellman target stay finite for steps 1-3 —
    ///   critic-1's `NaN` is never blended into `target_critic_1`, so the
    ///   sibling stays clean. Critic-2 is then diverged deliberately *between*
    ///   steps 3 and 4 and, like critic-1, never re-stepped: **two** skips.
    ///   Diverging it mid-run rather than up front is what keeps the two critic
    ///   terms unequal; poisoning both at step 0 would give `5 / 5 / 1` and
    ///   re-open the duplication hole between them.
    /// - the actor sits behind `policy_frequency = 4`, so it is attempted only
    ///   on critic update 4, where its loss is `$-\text{mean}(\text{critic\_1}(s, \pi(s)))$` and
    ///   therefore `NaN`: one attempt, **one** skip.
    ///
    /// This does not weaken the sibling-isolation property pinned by
    /// [`td3_one_nonfinite_critic_skips_only_that_critic`] — the intermediate
    /// assertion below re-pins `critic-2 == 0` right up to the moment critic-2 is
    /// diverged on purpose.
    #[test]
    fn test_td3agent_aggregate_skip_count_sums_unequal_sites() {
        let mut agent = poisoned_critic_1_agent(4, TargetUpdate::polyak(0.005, 100));
        let mut rng = StdRng::seed_from_u64(0);

        for _ in 0..3 {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
        }

        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "sibling isolation: three steps of a NaN critic-1 must not have made \
             critic-2 skip — the divergence below is the only reason it starts"
        );

        // Diverge critic-2 too, via a *clone* so `ParamId`s (and hence the
        // target Polyak pairing) stay valid — the same treatment critic-1 got
        // inside `poisoned_critic_1_agent`.
        let poisoned_2 = agent.critic_2.get().clone().map(&mut NanInjector);
        agent.critic_2 = Slot::new(poisoned_2);

        for _ in 0..2 {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
        }

        assert_eq!(
            agent.skipped_critic_1_updates(),
            5,
            "critic-1 is permanently poisoned: it must skip on all five learn steps"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            2,
            "critic-2 was diverged after step 3 and never re-stepped: exactly 2 \
             skips. NONZERO on purpose — a zero here would be invisible to the \
             aggregate, letting a chain that omits this summand still total 8"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            1,
            "the actor is attempted only on critic update 4 (policy_frequency = 4) \
             and its loss reads through the poisoned critic-1: exactly 1 skip from \
             exactly 1 attempt"
        );
        assert_eq!(
            agent.skipped_updates(),
            8,
            "the aggregate must be 5 + 2 + 1 = 8 over three DISTINCT per-site \
             counts — no sum that double-counts one guard, and no sum that omits \
             one, can land on 8 here"
        );
        assert_eq!(
            agent.critic_updates(),
            5,
            "attempts advance unconditionally: five learn steps read 5 even though \
             critic-1 applied none (applied = attempts − skipped = 0)"
        );
    }

    // -------- target-update cadence (ADR 0058 / 0059) --------

    use crate::target::TargetUpdate;
    use approx::assert_abs_diff_eq;

    /// Slack for the Polyak identity below. Each checksum is an `f32` device
    /// reduction over a handful of parameters and each blended parameter costs
    /// two `f32` roundings, so ~2e-6 is the realistic worst case; the smallest
    /// signal any assertion here reads is `$\tau \cdot \text{gap} \approx \text{7.5e-3}$`, three orders of
    /// magnitude larger.
    const CHECKSUM_EPS: f64 = 1e-5;

    /// Adds a constant to every float parameter of a module.
    ///
    /// All three targets are built by cloning their live network, so they start
    /// *identical* — and a Polyak blend between identical networks is a no-op
    /// that every "did the target move, and by how much?" assertion would pass
    /// vacuously. That exact vacuity is how the two-schedule defect survived
    /// its tests; this mapper removes it by opening a known gap. It maps a *clone*,
    /// so `ParamId`s are preserved and the Polyak pairing stays valid.
    struct AddConstant(f32);

    impl ModuleMapper for AddConstant {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.add_scalar(self.0), mapper)
        }
    }

    /// A primed agent whose live networks are held a known distance from their
    /// targets, so every cadence assertion below is non-vacuous.
    fn cadence_agent(policy_frequency: usize, target_update: TargetUpdate) -> GuardAgent {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            actor_lr: 1e-3,
            critic_lr: 1e-3,
            policy_frequency,
            target_update,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent");

        let action = MaskContinuousAction::from_slice(&[0.0]);
        for x in [0.0_f32, 0.1, 0.2, 0.3] {
            agent.remember(
                make_obs(x, 1.0 - x),
                &action,
                0.5,
                make_obs(x + 0.1, 0.9 - x),
                EpisodeStatus::Running,
            );
        }

        // Nudge the *targets*, not the live networks. Perturbing a live network
        // would disturb Burn's autodiff registration across consecutive learn
        // steps, and pushing the actor's weights up saturates its `tanh`,
        // zeroing the very actor gradient one of these tests asserts on. The
        // targets are plain-device modules with no graph attached, and
        // `AddConstant` preserves their `ParamId`s, so the Polyak pairing holds.
        agent.target_actor = agent.target_actor.clone().map(&mut AddConstant(0.5));
        agent.target_critic_1 = agent.target_critic_1.clone().map(&mut AddConstant(0.5));
        agent.target_critic_2 = agent.target_critic_2.clone().map(&mut AddConstant(0.5));
        for (i, (live, target)) in agent
            .live_checksums()
            .iter()
            .zip(agent.target_checksums().iter())
            .enumerate()
        {
            assert!(
                (live - target).abs() > 0.5,
                "precondition: network {i}'s live and target checksums must differ, or a \
                 Polyak no-op would satisfy every assertion below; got live {live} vs \
                 target {target}"
            );
        }
        agent
    }

    /// Asserts that a fired Polyak update landed exactly where the rule says:
    /// `$\text{target} \leftarrow (1 - \tau) \cdot \text{target} + \tau \cdot \text{active}$`, and that it moved at all.
    fn assert_fired(before: [f64; 3], after: [f64; 3], live: [f64; 3], tau: f64) {
        for (i, ((&b, &a), &l)) in before.iter().zip(after.iter()).zip(live.iter()).enumerate() {
            assert_abs_diff_eq!(a, (1.0 - tau) * b + tau * l, epsilon = CHECKSUM_EPS);
            assert!(
                (a - b).abs() > 1e-4,
                "network {i}'s target must actually have moved: {b} -> {a}"
            );
        }
    }

    /// TD3's shipped cadence is `polyak(0.005, 2)`: all three targets move on
    /// critic updates 2, 4, … and are **bit-identically unchanged** on 1, 3, ….
    ///
    /// This is the test that proves lifting the Polyak calls out of the
    /// `policy_frequency` block did not shift the cadence — `every = 2` is the
    /// same number the block used to be gated on, i.e. the `d` of section 5.2 of
    /// Fujimoto et al.
    #[test]
    fn test_td3agent_default_cadence_fires_every_second_critic_update() {
        let rule = TargetUpdate::polyak(0.005, 2);
        let tau = f64::from(rule.tau());
        let mut agent = cadence_agent(2, rule);
        let mut rng = StdRng::seed_from_u64(0);

        for critic_update in 1..=4_usize {
            let before = agent.target_checksums();
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
            let after = agent.target_checksums();

            if critic_update.is_multiple_of(2) {
                assert_fired(before, after, agent.live_checksums(), tau);
            } else {
                assert_eq!(
                    after, before,
                    "critic update {critic_update} is not a multiple of the cadence 2, so \
                     every target weight must be untouched"
                );
            }
        }
    }

    /// The configuration that was **unexpressible** before ADR 0058: the actor
    /// updates on every critic step while the targets still move only every
    /// second one. While the Polyak calls lived inside the `policy_frequency`
    /// block, `policy_frequency = 1` forced the targets to move every step too.
    #[test]
    fn test_td3agent_actor_cadence_and_target_cadence_are_independent() {
        let rule = TargetUpdate::polyak(0.005, 2);
        let tau = f64::from(rule.tau());
        let mut agent = cadence_agent(1, rule);
        let mut rng = StdRng::seed_from_u64(0);

        // Critic update 1: the actor fires (policy_frequency = 1); the targets
        // must not (every = 2).
        let target_before = agent.target_checksums();
        let actor_before = agent.live_checksums()[0];
        let outcome = agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent past warm-up learns");
        assert!(
            outcome.actor_loss.is_some(),
            "policy_frequency = 1 must run the actor on every critic update"
        );
        assert!(
            (agent.live_checksums()[0] - actor_before).abs() > 1e-6,
            "the actor step must have moved the live actor's weights, or 'the actor \
             updated while the target did not' is vacuous"
        );
        assert_eq!(
            agent.target_checksums(),
            target_before,
            "the target cadence is 2: an actor update on critic update 1 must not drag \
             the targets with it"
        );

        // Critic update 2: now the target cadence fires.
        let before = agent.target_checksums();
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent past warm-up learns");
        assert_fired(
            before,
            agent.target_checksums(),
            agent.live_checksums(),
            tau,
        );
    }

    // ---- ADR 0065: non-finite reward is dropped at ingestion ----
    //
    // Every off-policy agent needs its OWN copy of this test. The defect had
    // six sites, not the four originally named, precisely because C51 and
    // QR-DQN were added by copying an unguarded `remember` and no shared test
    // noticed. A per-file test is what makes agent #7's author notice.

    #[test]
    fn test_td3agent_remember_drops_a_nonfinite_reward() {
        let device = Device::flex();
        let config = Td3TrainingConfig::default();
        let mut agent = GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent");
        let action = MaskContinuousAction::from_slice(&[0.0]);

        agent.remember(
            make_obs(0.0, 1.0),
            &action,
            f32::NAN,
            make_obs(0.1, 0.9),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            0,
            "a NaN-reward transition must never enter the replay buffer"
        );
        assert_eq!(
            agent.dropped_transitions(),
            1,
            "the drop must be visible to the caller through the public counter"
        );

        agent.remember(
            make_obs(0.1, 0.9),
            &action,
            0.5,
            make_obs(0.2, 0.8),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            1,
            "the drop must not latch: the next finite reward is still stored"
        );
        assert_eq!(
            agent.dropped_transitions(),
            1,
            "a finite reward must not increment the drop counter"
        );
    }

    // ---- ADR 0067: non-finite observation ----
    //
    // Same per-file rule as the reward test above: each agent carries its own
    // copy rather than trusting one shared test to stand in for three call
    // sites. `MaskObservation` is the deliberately NaN-emitting observation
    // type here — its `write_host_row` copies its `[f32; 2]` payload verbatim,
    // so `make_obs(f32::NAN, _)` puts a real NaN in the staged row.

    /// A fresh agent with capacity to spare, for the observation-guard tests.
    fn obs_guard_agent() -> GuardAgent {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            // No larger than the buffer, which `validate` requires.
            batch_size: 64,
            replay_buffer_capacity: 64,
            ..Default::default()
        };
        GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent")
    }

    #[test]
    fn test_td3agent_remember_drops_a_nonfinite_obs() {
        let mut agent = obs_guard_agent();
        let action = MaskContinuousAction::from_slice(&[0.0]);

        agent.remember(
            make_obs(f32::NAN, 1.0),
            &action,
            0.5,
            make_obs(0.1, 0.9),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            0,
            "a transition whose `obs` carries NaN must never enter the replay buffer"
        );
        assert_eq!(
            agent.dropped_observations(),
            1,
            "the drop must be visible through the public observation counter"
        );
        assert_eq!(
            agent.dropped_transitions(),
            0,
            "the reward was finite: the reward counter must not move"
        );

        agent.remember(
            make_obs(0.1, 0.9),
            &action,
            0.5,
            make_obs(0.2, 0.8),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            1,
            "the drop must not latch: the next finite transition is still stored"
        );
        assert_eq!(
            agent.dropped_observations(),
            1,
            "a finite observation must not increment the drop counter"
        );
    }

    #[test]
    fn test_td3agent_remember_drops_a_nonfinite_next_obs() {
        let mut agent = obs_guard_agent();
        let action = MaskContinuousAction::from_slice(&[0.0]);

        agent.remember(
            make_obs(0.0, 1.0),
            &action,
            0.5,
            make_obs(0.1, f32::INFINITY),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            0,
            "a transition whose `next_obs` carries ±Inf must never enter the replay buffer"
        );
        assert_eq!(
            agent.dropped_observations(),
            1,
            "the `next_obs` drop must be visible through the public counter"
        );

        agent.remember(
            make_obs(0.1, 0.9),
            &action,
            0.5,
            make_obs(0.2, 0.8),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            1,
            "the drop must not latch: the next finite transition is still stored"
        );
        assert_eq!(
            agent.dropped_observations(),
            1,
            "a finite `next_obs` must not increment the drop counter"
        );
    }

    /// The Consequences section of ADR 0067: the reward guard runs first and returns early,
    /// so a transition that is bad in *both* ways increments only
    /// `dropped_transitions`. This test pins that ordering — it is the reason
    /// the two counters legitimately disagree, and both accessors document it.
    #[test]
    fn test_td3agent_remember_both_bad_counts_only_the_reward_drop() {
        let mut agent = obs_guard_agent();
        let action = MaskContinuousAction::from_slice(&[0.0]);

        agent.remember(
            make_obs(f32::NAN, 1.0),
            &action,
            f32::NAN,
            make_obs(f32::NAN, 0.9),
            EpisodeStatus::Running,
        );
        assert_eq!(agent.buffer_len(), 0, "the transition must be dropped");
        assert_eq!(
            agent.dropped_transitions(),
            1,
            "the reward guard runs first and must own this drop"
        );
        assert_eq!(
            agent.dropped_observations(),
            0,
            "the reward guard returned early: the observation guard must not \
             also count the same transition"
        );
    }

    /// ADR 0067, Decision 4: `act` detects and reports, and **returns the
    /// action anyway**. Not substituting is the decision under test, so the
    /// assertion that an action comes back is as load-bearing as the counter.
    #[test]
    fn test_td3agent_act_counts_a_nonfinite_obs_and_still_returns_an_action() {
        let agent = obs_guard_agent();
        let mut rng = StdRng::seed_from_u64(0);

        let action = agent.select(&make_obs(f32::NAN, 1.0), false, &mut rng);
        assert_eq!(
            agent.degenerate_action_selections(),
            1,
            "a non-finite observation at `act` must be counted"
        );
        assert_eq!(
            action.as_slice().len(),
            1,
            "the action must still be returned: ADR 0067 §Decision 4 substitutes nothing"
        );

        // Non-latching, and a healthy observation is not counted.
        let _ = agent.select(&make_obs(0.2, 0.8), false, &mut rng);
        assert_eq!(
            agent.degenerate_action_selections(),
            1,
            "a finite observation must not increment the act counter"
        );
    }

    /// `act_with` is a **second, independent** entry point — it runs against a
    /// snapshotted inner actor and shares `act`'s counter, but not its code
    /// path. ADR 0065's copy-paste finding (two of six `remember` sites went
    /// missing behind coverage that never reached them) applies verbatim here:
    /// without this test, deleting the guard line from `act_with` is invisible.
    ///
    /// Same decision under test as [`act`]: count, warn, and **return the
    /// action anyway** (ADR 0067, Decision 4).
    #[test]
    fn test_td3agent_act_with_counts_a_nonfinite_obs_and_still_returns_an_action() {
        let agent = obs_guard_agent();
        let net = agent.inference_net();

        let action = agent.act_with(&net, &make_obs(f32::NAN, 1.0));
        assert_eq!(
            agent.degenerate_action_selections(),
            1,
            "`act_with` is its own site and must count a NaN observation"
        );
        assert_eq!(
            action.as_slice().len(),
            1,
            "the action must still be returned: ADR 0067 §Decision 4 substitutes nothing"
        );

        let action = agent.act_with(&net, &make_obs(0.1, f32::NEG_INFINITY));
        assert_eq!(
            agent.degenerate_action_selections(),
            2,
            "the count must not latch: a second ±Inf row increments again"
        );
        assert_eq!(
            action.as_slice().len(),
            1,
            "an action still comes back on the second degenerate row"
        );

        // A healthy row through the same entry point must leave the counter put.
        let _ = agent.act_with(&net, &make_obs(0.2, 0.8));
        assert_eq!(
            agent.degenerate_action_selections(),
            2,
            "a finite observation must not increment the `act_with` counter"
        );
    }

    /// An out-of-range `replay_buffer_capacity` must come back as an `Err`
    /// from `new`, never as a panic. `UniformReplay::new` *asserts* on both
    /// bounds, so before this constructor took the fallible
    /// `UniformReplay::from_config` path the only thing standing between a bad
    /// capacity and an abort was the `config.validate()?` line happening to
    /// run first. This pins the observable contract so a reordering — or a
    /// seventh agent copied from this one — cannot quietly turn it back into
    /// a panic.
    #[test]
    fn test_td3agent_new_rejects_out_of_range_replay_buffer_capacity() {
        let over = MAX_BUFFER_CAPACITY + 1;
        let cases = [
            (0usize, ConstraintKind::Zero),
            (
                over,
                ConstraintKind::TooLarge {
                    max: u64::try_from(MAX_BUFFER_CAPACITY).expect("the ceiling fits in u64"),
                    got: u64::try_from(over).expect("the ceiling plus one fits in u64"),
                },
            ),
        ];

        for (capacity, kind) in cases {
            let device = Device::flex();
            let config = Td3TrainingConfig {
                replay_buffer_capacity: capacity,
                ..Td3TrainingConfig::default()
            };
            let Err(err) = GuardAgent::new(
                tiny_actor(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            ) else {
                panic!("capacity {capacity} must be rejected, not allocated");
            };
            assert_eq!(err.config, "Td3TrainingConfig");
            assert_eq!(err.field, "replay_buffer_capacity");
            assert_eq!(err.kind, kind);
        }
    }

    /// The target path never tracks. Autodiff is device state in Burn 0.22, so
    /// no type keeps the target networks off the graph: each target must hold plain parameters
    /// after construction and after a learn step's Polyak update, while
    /// the actor and both critics train.
    #[test]
    fn test_td3_agent_target_path_is_never_tracked() {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            policy_frequency: 1,
            target_update: crate::target::TargetUpdate::polyak(0.005, 1),
            ..Default::default()
        };
        let mut agent = GuardAgent::new(
            tiny_actor(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent");
        let action = MaskContinuousAction::from_slice(&[0.0]);
        for x in [0.0_f32, 0.1, 0.2, 0.3] {
            agent.remember(
                make_obs(x, 1.0 - x),
                &action,
                0.5,
                make_obs(x + 0.1, 0.9 - x),
                EpisodeStatus::Running,
            );
        }
        assert!(
            params_train(agent.actor.get()),
            "precondition: the actor trains"
        );
        assert!(
            params_train(agent.critic_1.get()),
            "precondition: critic 1 trains"
        );
        assert!(
            params_train(agent.critic_2.get()),
            "precondition: critic 2 trains"
        );
        for (net, name) in [
            (&agent.target_critic_1, "target critic 1"),
            (&agent.target_critic_2, "target critic 2"),
        ] {
            assert!(params_are_plain(net), "{name} starts plain");
        }
        assert!(
            params_are_plain(&agent.actor_snapshot),
            "the actor snapshot starts plain"
        );
        assert!(
            params_are_plain(&agent.target_actor),
            "the target actor starts plain"
        );
        // Compared value by value: a sum can stay put while every parameter
        // moves (see `param_checksum`). Run `policy_frequency` steps so the
        // actor update and snapshot refresh fire as well as the critic updates.
        let before_critic = crate::algorithms::shared::param_values(&agent.target_critic_1);
        let before_snapshot = crate::algorithms::shared::param_values(&agent.actor_snapshot);
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..agent.config.policy_frequency {
            agent.learn_step(&mut rng).expect("learn").expect("a step");
        }
        assert_ne!(
            crate::algorithms::shared::param_values(&agent.target_critic_1),
            before_critic,
            "precondition: the Polyak update ran"
        );
        assert!(
            params_are_plain(&agent.actor_snapshot),
            "the refreshed actor snapshot stays plain"
        );
        assert_ne!(
            crate::algorithms::shared::param_values(&agent.actor_snapshot),
            before_snapshot,
            "the actor snapshot must refresh after an actor update"
        );
        assert_eq!(
            crate::algorithms::shared::param_values(&agent.actor_snapshot),
            crate::algorithms::shared::param_values(&agent.actor.get().valid()),
            "the cached actor snapshot must match the live actor weights"
        );
        for (net, name) in [
            (&agent.target_critic_1, "target critic 1"),
            (&agent.target_critic_2, "target critic 2"),
        ] {
            assert!(
                params_are_plain(net),
                "the Polyak update leaves {name} plain"
            );
        }
        assert!(
            params_are_plain(&agent.target_actor),
            "the Polyak update leaves the target actor plain"
        );
        assert!(
            params_are_plain(&agent.inference_net()),
            "`inference_net` is a plain snapshot"
        );
    }

    #[test]
    fn test_td3_agent_select_uses_plain_device_without_autodiff() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Module, Debug)]
        struct TestPlainAssertActor {
            inner: MlpActor,
            #[module(skip)]
            require_plain: Arc<AtomicBool>,
            #[module(skip)]
            calls: Arc<AtomicUsize>,
        }

        impl DeterministicPolicy<2> for TestPlainAssertActor {
            fn forward(&self, obs: Tensor<2>) -> Tensor<2> {
                if self.require_plain.load(Ordering::Relaxed) {
                    assert!(
                        !obs.device().is_autodiff(),
                        "TD3 act must run on the plain device without autodiff"
                    );
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.forward(obs)
            }
        }

        let device = Device::flex();
        let require_plain = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let actor = TestPlainAssertActor {
            inner: tiny_actor(&device),
            require_plain: Arc::clone(&require_plain),
            calls: Arc::clone(&calls),
        };
        let critic_1 = tiny_critic(&device);
        let critic_2 = tiny_critic(&device);
        let config = Td3TrainingConfig {
            learning_starts: 0,
            ..Default::default()
        };
        let mut agent = Td3Agent::<
            TestPlainAssertActor,
            MlpCritic,
            MaskObservation,
            MaskContinuousAction,
            2,
        >::new(actor, critic_1, critic_2, config, device)
        .expect("valid config");

        require_plain.store(true, Ordering::Relaxed);
        let obs = make_obs(0.4, -0.3);
        let mut rng = StdRng::seed_from_u64(0);
        let _train_act = agent.act(&obs, &mut rng);
        agent.set_training(false);
        let eval_act = agent.act(&obs, &mut rng);
        let snap = agent.inference_net();
        let act_with = agent.act_with(&snap, &obs);
        assert!(
            (eval_act.as_slice()[0] - act_with.as_slice()[0]).abs() < 1e-6,
            "eval act ({:?}) must match act_with ({:?})",
            eval_act.as_slice(),
            act_with.as_slice()
        );
        assert_eq!(
            calls.load(Ordering::Relaxed),
            3,
            "train act, eval act, and act_with must each run one plain forward"
        );
    }
}

#[cfg(test)]
mod driven_tests {
    use super::*;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use crate::algorithms::ddpg::ddpg_model::MlpActor;
    use crate::algorithms::ddpg::ddpg_model::MlpCritic;
    use crate::test_support::{
        ContinuousMaskEnv, MaskContinuousAction, MaskObservation, drive, tiny_critic,
    };

    /// Episodes end every `PERIOD` steps; `STEPS` spans three whole episodes.
    const PERIOD: usize = 3;
    const STEPS: usize = 9;

    use crate::test_support::tiny_actor;

    /// Drives the agent through its `Agent` hooks against a clock env whose
    /// episodes all end with `end_status`, and returns the bootstrap masks
    /// it stored.
    ///
    /// `learning_starts` is pushed past the step budget so no gradient step
    /// ever runs — this guard is about *which predicate reaches `remember`*,
    /// not about learning.
    fn recorded_masks(end_status: EpisodeStatus) -> Vec<bool> {
        let device = Device::flex();
        let config = Td3TrainingConfig {
            learning_starts: 1_000_000,
            // No larger than the buffer, which `validate` requires.
            batch_size: 64,
            replay_buffer_capacity: 64,
            ..Td3TrainingConfig::default()
        };
        let actor = tiny_actor(&device);
        let critic_1 = tiny_critic(&device);
        let critic_2 = tiny_critic(&device);
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                actor, critic_1, critic_2, config, device,
            )
            .expect("default config is valid");
        let mut env = ContinuousMaskEnv::new(PERIOD, end_status);
        let mut rng = StdRng::seed_from_u64(7);
        drive(&mut env, &mut agent, STEPS, &mut rng);
        agent.replay_terminated_flags()
    }

    /// The episode boundaries this fixture produces: steps 3, 6 and 9.
    fn episode_end_steps() -> Vec<bool> {
        (1..=STEPS).map(|s| s.is_multiple_of(PERIOD)).collect()
    }

    /// A genuine environmental termination *must* zero the bootstrap.
    ///
    /// This also pins the fixture's episode cadence, which is what makes the
    /// truncation test below non-vacuous: it proves three of these nine steps
    /// really do end an episode.
    #[test]
    fn test_train_termination_sets_bootstrap_mask() {
        assert_eq!(
            recorded_masks(EpisodeStatus::Terminated),
            episode_end_steps(),
            "an environmental termination must zero the Bellman bootstrap"
        );
    }

    /// A truncation must **not** zero the bootstrap.
    ///
    /// Same env, same cadence, same `is_done()` pattern as the test above —
    /// only `is_terminated()` differs. Masking on `is_done()` here would
    /// reproduce `episode_end_steps()` and bias every Q-value downward on any
    /// time-limited env (Pardo et al., ICML 2018, Eq. 6).
    #[test]
    fn test_train_truncation_leaves_bootstrap_mask_clear() {
        let flags = recorded_masks(EpisodeStatus::Truncated);
        assert_eq!(
            flags.len(),
            STEPS,
            "every step must reach the replay buffer"
        );
        assert!(
            flags.iter().all(|f| !f),
            "truncation must not zero the bootstrap; got {flags:?}"
        );
    }

    /// [`Agent::emit_metrics`] reports every counter under its own name,
    /// with the count its accessor returns.
    #[test]
    fn test_td3_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_counters};

        let device = Device::flex();
        let config = Td3TrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            replay_buffer_capacity: 64,
            ..Td3TrainingConfig::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(7);
        exercise_counters(
            &mut agent,
            ContinuousMaskEnv::new(PERIOD, EpisodeStatus::Terminated),
            &mut rng,
        );
        assert_rl_counters(
            &agent.emit_metrics(),
            &[
                ("env_steps", agent.step() as u64),
                ("critic_updates", agent.critic_updates() as u64),
                ("skipped_updates", agent.skipped_updates()),
                ("dropped_transitions", agent.dropped_transitions()),
                ("dropped_observations", agent.dropped_observations()),
                (
                    "degenerate_action_selections",
                    agent.degenerate_action_selections(),
                ),
            ],
        );
    }

    /// A skipped critic-1 update carries `last_q_mean` forward instead of
    /// returning `NaN` in `LearnOutcome.q_mean` (#1083).
    #[test]
    fn test_td3_agent_nonfinite_critic_carries_forward_q_mean() {
        use burn::module::{Module, ModuleMapper, Param};
        use rlevo_core::action::ContinuousAction;

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 16,
            policy_frequency: 2,
            ..Default::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let action = MaskContinuousAction::from_slice(&[0.5]);
        for x in [0.5_f32, 1.0, 1.5, 2.0] {
            agent.remember(
                MaskObservation::new([x, -x]),
                &action,
                1.0,
                MaskObservation::new([x + 0.1, -x - 0.1]),
                EpisodeStatus::Running,
            );
        }

        let mut rng = StdRng::seed_from_u64(3);
        let healthy = agent
            .learn_step(&mut rng)
            .expect("polyak ok")
            .expect("primed agent learns");
        assert!(
            healthy.q_mean.is_finite() && healthy.q_mean != 0.0,
            "baseline healthy q_mean must be finite and non-zero, got {}",
            healthy.q_mean
        );

        let poisoned = agent.critic_1.get().clone().map(&mut NanMapper);
        agent.critic_1 = Slot::new(poisoned);
        let skipped = agent
            .learn_step(&mut rng)
            .expect("polyak ok")
            .expect("learn_step returns outcome on partial critic skip");
        assert_eq!(
            agent.skipped_critic_1_updates(),
            1,
            "poisoned critic-1 must record one skip"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "healthy critic-2 must still apply"
        );
        assert!(
            skipped.q_mean.is_finite(),
            "q_mean must stay finite when critic-1 skips, got {}",
            skipped.q_mean
        );
        assert_eq!(
            skipped.q_mean, healthy.q_mean,
            "skipped critic-1 update must carry forward the last healthy q_mean"
        );
    }

    /// Emits `rlevo::update` events with `rl/actor_loss` omitted on
    /// critic-only iterations and present on actor iterations, and stays
    /// silent during warm-up (`WD10(b)`).
    #[test]
    fn test_td3_update_event_omits_actor_loss_on_critic_only_steps() {
        use crate::test_support::{capture_update_events, metric_names};
        use burn::module::{Module, ModuleMapper, Param};

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = Td3TrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            policy_frequency: 2,
            replay_buffer_capacity: 64,
            ..Td3TrainingConfig::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let mut env = ContinuousMaskEnv::new(PERIOD, EpisodeStatus::Terminated);
        let mut rng = StdRng::seed_from_u64(23);

        let warmup = capture_update_events(|| drive(&mut env, &mut agent, 3, &mut rng));
        assert!(
            warmup.is_empty(),
            "warm-up steps must emit no rlevo::update events, got {warmup:?}"
        );

        let events = capture_update_events(|| drive(&mut env, &mut agent, 2, &mut rng));
        assert_eq!(
            events.iter().map(|e| e.step).collect::<Vec<_>>(),
            [Some(4), Some(5)],
            "steps 4 and 5 must each emit one rlevo::update event"
        );
        assert_eq!(
            metric_names(&events[0]),
            ["rl/critic_loss", "rl/q_mean"],
            "critic-only TD3 step must omit rl/actor_loss rather than logging 0.0"
        );
        assert_eq!(
            metric_names(&events[1]),
            ["rl/actor_loss", "rl/critic_loss", "rl/q_mean"],
            "actor-update TD3 step must include rl/actor_loss"
        );
        for event in &events {
            assert!(
                event.not_numbers.is_empty(),
                "all TD3 update fields must be numeric, got {:?}",
                event.not_numbers
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "all TD3 update metrics must be finite: {event:?}"
            );
        }

        // Poison both critics on a critic-only step (critic_updates will be 3,
        // odd for policy_frequency = 2) so every update is skipped: no event
        // may be emitted.
        let p1 = agent.critic_1.get().clone().map(&mut NanMapper);
        let p2 = agent.critic_2.get().clone().map(&mut NanMapper);
        agent.critic_1 = Slot::new(p1);
        agent.critic_2 = Slot::new(p2);
        let skipped = capture_update_events(|| {
            let outcome = agent.learn_step(&mut rng).expect("polyak ok");
            assert!(outcome.is_some(), "TD3 returns carried-forward outcome");
        });
        assert!(
            skipped.is_empty(),
            "fully skipped TD3 learn_step must emit no rlevo::update event, got {skipped:?}"
        );
    }

    /// Pins TD3's multi-slot `Slot` invariant (#320): a borrow-region panic in
    /// `critic_1` leaves all three slots intact, and an optimizer-step panic in
    /// `critic_1` poisons `critic_1` alone while `critic_2` and `actor` stay
    /// unpoisoned and usable.
    #[test]
    fn test_td3_slot_borrow_region_and_twin_critic_disjointness() {
        use crate::test_support::FaultyCritic;
        use rlevo_core::action::ContinuousAction;
        use std::panic::AssertUnwindSafe;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let device = Device::flex();
        let c1_fwd = Arc::new(AtomicBool::new(false));
        let c1_map = Arc::new(AtomicBool::new(false));
        let c2_fwd = Arc::new(AtomicBool::new(false));
        let c2_map = Arc::new(AtomicBool::new(false));
        let critic_1 = FaultyCritic::new(&device, Arc::clone(&c1_fwd), Arc::clone(&c1_map));
        let critic_2 = FaultyCritic::new(&device, c2_fwd, c2_map);
        let config = Td3TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            policy_frequency: 2,
            replay_buffer_capacity: 16,
            ..Default::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, FaultyCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                critic_1,
                critic_2,
                config,
                device,
            )
            .expect("valid config");
        let obs = MaskObservation::new([0.2, -0.3]);
        let action = MaskContinuousAction::from_slice(&[0.1]);
        for _ in 0..4 {
            agent.remember(obs, &action, 1.0, obs, EpisodeStatus::Running);
        }
        let mut rng = StdRng::seed_from_u64(5);

        // 1. Borrow-region panic in critic_1 leaves all three slots intact.
        c1_fwd.store(true, Ordering::SeqCst);
        let unwound = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = agent.learn_step(&mut rng);
        }));
        assert!(unwound.is_err(), "armed critic_1 forward panic must unwind");
        assert!(
            !agent.critic_1.is_poisoned()
                && !agent.critic_2.is_poisoned()
                && !agent.actor.is_poisoned(),
            "borrow-region panic must leave critic_1, critic_2, and actor intact"
        );
        c1_fwd.store(false, Ordering::SeqCst);
        agent
            .learn_step(&mut rng)
            .expect("polyak ok")
            .expect("TD3 must recover after borrow-region panic");

        // 2. Optimizer-step panic in critic_1 poisons ONLY critic_1.
        c1_map.store(true, Ordering::SeqCst);
        let unwound = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = agent.learn_step(&mut rng);
        }));
        assert!(
            unwound.is_err(),
            "armed critic_1 map panic must unwind inside step_with"
        );
        assert!(
            agent.critic_1.is_poisoned(),
            "critic_1 must be poisoned after panic inside its optimizer step"
        );
        assert!(
            !agent.critic_2.is_poisoned(),
            "critic_2 must stay unpoisoned when critic_1's optimizer step panics"
        );
        assert!(
            !agent.actor.is_poisoned(),
            "actor must stay unpoisoned when critic_1's optimizer step panics"
        );
        let _ = agent.critic_2.get();
        let _ = agent.inference_net();
        let _ = agent.act(&obs, &mut rng);
    }

    /// Multi-row staging content test (#374) for TD3.
    #[test]
    fn test_td3_learn_step_stages_multi_row_obs_next_obs_and_actions_in_order() {
        use crate::test_support::SpyCritic;
        use rlevo_core::action::ContinuousAction;
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};

        let device = Device::flex();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let critic_1 = SpyCritic::new(&device, Arc::clone(&seen));
        let critic_2 = SpyCritic::new(&device, Arc::new(Mutex::new(Vec::new())));
        let config = Td3TrainingConfig {
            batch_size: 4,
            learning_starts: 0,
            policy_frequency: 2,
            replay_buffer_capacity: 16,
            ..Default::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, SpyCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                critic_1,
                critic_2,
                config,
                device,
            )
            .expect("valid config");

        for k in 1_u8..=4 {
            let kf = f32::from(k);
            agent.remember(
                MaskObservation::new([kf, kf * 10.0]),
                &MaskContinuousAction::from_slice(&[kf * 0.2]),
                1.0,
                MaskObservation::new([-kf, -kf * 10.0]),
                EpisodeStatus::Running,
            );
        }

        let mut rng = StdRng::seed_from_u64(42);
        agent
            .learn_step(&mut rng)
            .expect("polyak ok")
            .expect("primed agent learns");

        let log = seen.lock().expect("lock");
        let (_, obs_vals, act_vals) = log
            .iter()
            .find(|(is_ad, _, _)| *is_ad)
            .expect("autodiff critic_1 forward on (obs_t, action_t)");
        let (_, next_vals, _) = log
            .iter()
            .find(|(is_ad, _, _)| !*is_ad)
            .expect("plain target_critic_1 forward on next_t_inner");

        assert_eq!(obs_vals.len(), 8, "4 rows x 2 features for obs_t");
        assert_eq!(next_vals.len(), 8, "4 rows x 2 features for next_t_inner");
        assert_eq!(act_vals.len(), 4, "4 rows x 1 component for action_t");

        let mut distinct_ids = HashSet::new();
        for row in 0..4 {
            let k = obs_vals[2 * row];
            assert!(
                [1.0_f32, 2.0, 3.0, 4.0].contains(&k),
                "obs row {row} must carry a stored positive id, got {k}"
            );
            assert_eq!(obs_vals[2 * row + 1], k * 10.0, "obs row {row} layout");
            assert_eq!(next_vals[2 * row], -k, "next_obs row {row} pairing");
            assert_eq!(
                next_vals[2 * row + 1],
                -k * 10.0,
                "next_obs row {row} layout"
            );
            assert!(
                (act_vals[row] - k * 0.2).abs() < 1e-6,
                "action row {row} must match obs row {row}'s paired transition"
            );
            distinct_ids.insert(k.to_bits());
        }
        assert!(
            distinct_ids.len() >= 2,
            "multi-row staging test must sample at least two distinct transitions"
        );
    }

    /// Pins TD3 replay-buffer FIFO eviction at capacity, `can_learn` gating,
    /// and training exploration vs deterministic evaluation via
    /// `set_training(false)` (#176).
    #[test]
    fn test_td3_orchestration_eviction_can_learn_and_eval_determinism() {
        use rlevo_core::action::ContinuousAction;

        let device = Device::flex();
        let config = Td3TrainingConfig {
            replay_buffer_capacity: 4,
            batch_size: 4,
            learning_starts: 2,
            exploration_noise: 0.4,
            ..Td3TrainingConfig::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                tiny_actor(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let obs = MaskObservation::new([0.2, -0.3]);
        let act = MaskContinuousAction::from_slice(&[0.1]);
        let mut rng = StdRng::seed_from_u64(13);

        for _ in 0..3 {
            agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        }
        agent.remember(obs, &act, f32::NAN, obs, EpisodeStatus::Running);
        assert_eq!(agent.step(), 4, "step counts dropped transitions too");
        assert_eq!(agent.buffer_len(), 3, "dropped transition is not stored");
        assert!(
            agent.learn_step(&mut rng).expect("polyak ok").is_none(),
            "can_learn must gate on buffer_len >= batch_size"
        );

        for _ in 0..3 {
            agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        }
        assert_eq!(
            agent.buffer_len(),
            4,
            "pushing past capacity must evict oldest entry and hold len == 4"
        );
        assert!(
            agent.learn_step(&mut rng).expect("polyak ok").is_some(),
            "primed TD3 agent must learn once buffer_len >= batch_size"
        );

        let train_samples: Vec<MaskContinuousAction> =
            (0..8).map(|_| agent.act(&obs, &mut rng)).collect();
        assert!(
            train_samples.iter().any(|&a| a != train_samples[0]),
            "training TD3 act with exploration_noise > 0 must vary across draws"
        );

        agent.set_training(false);
        let expected = agent.act_with(&agent.inference_net(), &obs);
        for _ in 0..8 {
            assert_eq!(
                agent.act(&obs, &mut rng),
                expected,
                "evaluating TD3 agent must act deterministically and match act_with"
            );
        }
    }
}
