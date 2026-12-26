//! Soft Actor-Critic (SAC) agent: stochastic actor, twin critics, learnable
//! temperature, and replay buffer management.
//!
//! [`SacAgent`] pairs a squashed-Gaussian actor with **two** Q-critics (each
//! with its own Polyak-averaged target) and a single scalar `$\log \alpha$` module.
//! Compared to [`Td3Agent`](crate::algorithms::td3::td3_agent::Td3Agent), SAC:
//!
//! 1. drops the target actor (the stochastic policy + `min`-of-twin-Q backup
//!    already addresses critic overestimation),
//! 2. replaces deterministic-actor + exploration-noise with a single
//!    reparameterized sample from the policy at every env step, and
//! 3. adds an entropy term `$-\alpha \cdot \log \pi(a'|s')$` to the Bellman target and an
//!    auto-tuning loss for `$\log \alpha$`.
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

use crate::algorithms::sac::sac_alpha::LogAlpha;
use crate::algorithms::sac::sac_config::SacTrainingConfig;
use crate::algorithms::sac::sac_model::{ContinuousQ, SquashedGaussianPolicy};
#[cfg(test)]
use crate::algorithms::shared::param_checksum;
use crate::algorithms::shared::{
    FiniteLossGuard, FiniteObsGuard, FiniteRewardGuard, Slot, UNIFORM_REPLAY_BETA,
    assert_bounds_match_components, rl_counter, with_action_buf,
};
use crate::utils::{PolyakError, compute_target_q_values, polyak_update};

/// Summary values returned by a single [`SacAgent::learn_step`].
#[derive(Debug, Clone, Copy)]
pub struct LearnOutcome {
    /// Sum of the two critics' MSE Bellman errors on this batch.
    pub critic_loss: f32,
    /// Critic-1 MSE Bellman error on this batch (`qf1_loss`).
    pub qf1_loss: f32,
    /// Critic-2 MSE Bellman error on this batch (`qf2_loss`).
    pub qf2_loss: f32,
    /// Actor loss, or `None` on critic-only iterations (delayed-update
    /// skips).
    pub actor_loss: Option<f32>,
    /// Current `$\alpha$` (after an auto-tuning step on actor-update iterations).
    pub alpha: f32,
    /// Batch-mean `$-\log \pi(a|s)$` on the most recent actor update, or `None`
    /// on critic-only iterations.
    pub entropy: Option<f32>,
    /// Mean of `min(q1, q2)` across the batch.
    pub q_mean: f32,
}

/// Computes the SAC Bellman target:
/// `$y = r + \gamma \cdot (1 - \text{terminated}) \cdot (\min(Q_1', Q_2') - \alpha \cdot \log \pi(a'|s'))$`.
///
/// Exposed at crate visibility so the unit tests can exercise the SAC
/// entropy-augmented backup without standing up a full agent.
pub(crate) fn compute_sac_target(
    rewards: Tensor<1>,
    next_q1: Tensor<1>,
    next_q2: Tensor<1>,
    next_log_prob: Tensor<1>,
    alpha: f32,
    terminated: Tensor<1>,
    gamma: f32,
) -> Tensor<1> {
    let min_q = next_q1.min_pair(next_q2);
    let entropy_adjusted = min_q - next_log_prob.mul_scalar(alpha);
    compute_target_q_values(rewards, entropy_adjusted, terminated, gamma)
}

/// Soft Actor-Critic (SAC) agent.
///
/// # Const generics
///
/// Same layout as [`Td3Agent`](crate::algorithms::td3::td3_agent::Td3Agent):
/// - `BOR` — the rank of the batch of observations the model takes: the
///   observation's rank, `O::SHAPE.len()`, plus the batch axis. The
///   constructor asserts the relation when the crate is built (ADR 0101), so a
///   mismatch fails `cargo build` and `cargo test`; `cargo check` does not
///   report it.
///
/// # Network ownership
///
/// The actor and both critics live in a `Slot`, which owns each network
/// across Burn's by-value [`ModuleOptimizer::step`](burn::optim::ModuleOptimizer::step).
/// Every read — the forward pass, [`GradientsParams::from_grads`], the
/// `.valid()` snapshots — goes through `Slot::get`, so a network is out of
/// its field only for the duration of the `step` call inside
/// `Slot::step_with`.
///
/// The three slots are stepped independently and in sequence, so their windows
/// are disjoint: a panic inside `critic_1`'s optimizer step poisons `critic_1`
/// alone and leaves `critic_2` and the actor intact. A panic inside a `step`
/// is nonetheless terminal for the network it was stepping — see `Slot` for
/// why that residual window cannot be closed.
pub struct SacAgent<Actor, Critic, O, A, const BOR: usize>
where
    Actor: SquashedGaussianPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    actor: Slot<Actor>,
    // Plain snapshot of `actor`, refreshed after each actor update
    // and used by the target-Q computation. Kept separately from the live
    // actor so `learn_step` never has to call `.valid()` on a Module that
    // also participates in the critic autodiff graph (observed on Burn 0.20;
    // re-test when revisiting Burn's autodiff graph handling).
    actor_snapshot: Actor,
    critic_1: Slot<Critic>,
    critic_2: Slot<Critic>,
    target_critic_1: Critic,
    target_critic_2: Critic,
    log_alpha: LogAlpha,
    actor_opt: ModuleOptimizer,
    critic_1_opt: ModuleOptimizer,
    critic_2_opt: ModuleOptimizer,
    buffer: UniformReplay<ContinuousTransition<O>>,
    low: &'static [f32],
    high: &'static [f32],
    target_entropy: f32,
    config: SacTrainingConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where action selection and the target path
    /// run.
    plain_device: Device,
    step: usize,
    critic_updates: usize,
    last_actor_loss: f32,
    last_alpha: f32,
    last_entropy: f32,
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
    /// Non-finite-observation guard for the action-selection site
    /// ([`act`](Self::act) — SAC has no `act_with`). Detect-and-report only: it
    /// counts and warns, and the action is returned unchanged (ADR 0067,
    /// Decision 4).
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

impl<Actor, Critic, O, A, const BOR: usize> std::fmt::Debug for SacAgent<Actor, Critic, O, A, BOR>
where
    Actor: SquashedGaussianPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SacAgent")
            .field("step", &self.step)
            .field("critic_updates", &self.critic_updates)
            .field("buffer_len", &self.buffer.len())
            .field("alpha", &self.last_alpha)
            .field("target_entropy", &self.target_entropy)
            .field("low", &self.low)
            .field("high", &self.high)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<Actor, Critic, O, A, const BOR: usize> SacAgent<Actor, Critic, O, A, BOR>
where
    Actor: SquashedGaussianPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    /// Constructs a new agent from pre-built actor and two independent
    /// critic networks.
    ///
    /// The caller is expected to initialise `critic_1` and `critic_2` with
    /// different random seeds — SAC, like TD3, relies on independent initial
    /// errors so the `min` target meaningfully suppresses overestimation.
    ///
    /// The agent trains on `device` with autodiff on, and switches all three
    /// networks to training ([`Module::train`](burn::module::Module::train)), so
    /// networks built on a plain device train as well. The target critics and
    /// the actor snapshot are [`valid`](burn::module::Module::valid) snapshots.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`](rlevo_core::config::ConfigError) if `config`
    /// fails [`SacTrainingConfig::validate`](rlevo_core::config::Validate::validate).
    ///
    /// # Panics
    ///
    /// Panics if `A`'s [`BoundedAction`] impl violates its length contract —
    /// i.e. if `A::low().len()` or `A::high().len()` differs from
    /// `A::COMPONENTS` (ADR 0053) — or if `actor.action_dim() != A::COMPONENTS`.
    /// Both are checked once at construction rather than being discovered as
    /// an out-of-bounds index or silent truncation mid-episode.
    // Divisor/normalizer derived from a count -- batch size, minibatch count,
    // history length, iteration number. All are bounded by configured sizes far
    // below f32's 2^24 (f64's 2^53) exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        actor: Actor,
        critic_1: Critic,
        critic_2: Critic,
        config: SacTrainingConfig,
        device: Device,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BOR>();
        assert_bounds_match_components::<A>();
        let actor_dim = actor.action_dim();
        assert_eq!(
            actor_dim,
            A::COMPONENTS,
            "SacAgent: actor.action_dim() is {actor_dim}, but the action type has COMPONENTS = {}",
            A::COMPONENTS,
        );
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let actor = actor.train();
        let critic_1 = critic_1.train();
        let critic_2 = critic_2.train();
        let actor_snapshot = actor.valid();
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
        let initial_alpha = config.initial_alpha;
        let log_alpha = LogAlpha::from_alpha(initial_alpha);
        let target_entropy = config
            .target_entropy
            .unwrap_or_else(|| -(A::COMPONENTS as f32));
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
            critic_1: Slot::new(critic_1),
            critic_2: Slot::new(critic_2),
            target_critic_1,
            target_critic_2,
            log_alpha,
            actor_opt,
            critic_1_opt,
            critic_2_opt,
            buffer,
            low: A::low(),
            high: A::high(),
            target_entropy,
            config,
            device,
            plain_device,
            step: 0,
            critic_updates: 0,
            last_actor_loss: 0.0,
            last_alpha: initial_alpha,
            last_entropy: 0.0,
            last_qf1_loss: 0.0,
            last_qf2_loss: 0.0,
            last_q_mean: 0.0,
            critic_1_guard: FiniteLossGuard::new("sac/critic_1"),
            critic_2_guard: FiniteLossGuard::new("sac/critic_2"),
            actor_guard: FiniteLossGuard::new("sac/actor"),
            reward_guard: FiniteRewardGuard::new("sac/remember"),
            obs_guard: FiniteObsGuard::ingestion("sac/remember"),
            act_obs_guard: FiniteObsGuard::act("sac/act"),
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

    /// Number of critic updates **attempted** so far.
    ///
    /// Advances unconditionally, including on a step whose loss was non-finite and therefore
    /// skipped (ADR 0059, Decision 4) — it is the cadence counter that drives the actor /
    /// `$\alpha$` schedule, so it must not stall on a skip.
    /// [`skipped_updates`](Self::skipped_updates) and its per-site siblings count the subset that
    /// never reached an optimizer, so `applied = critic_updates() - skipped_*` for the
    /// corresponding site.
    #[must_use]
    pub fn critic_updates(&self) -> usize {
        self.critic_updates
    }

    /// Number of **critic-1** gradient updates skipped for a non-finite loss.
    ///
    /// See [`skipped_updates`](Self::skipped_updates) for the attempts-vs-skips
    /// relationship and for what this counter deliberately excludes.
    #[must_use]
    pub const fn skipped_critic_1_updates(&self) -> u64 {
        self.critic_1_guard.skipped()
    }

    /// Number of **critic-2** gradient updates skipped for a non-finite loss.
    ///
    /// Independent of [`skipped_critic_1_updates`](Self::skipped_critic_1_updates):
    /// the twins run their `backward()` + optimizer step in disjoint windows on
    /// independent graphs, so one may be skipped while the other applies (ADR
    /// 0056). The two counters will legitimately disagree.
    #[must_use]
    pub const fn skipped_critic_2_updates(&self) -> u64 {
        self.critic_2_guard.skipped()
    }

    /// Number of **actor** gradient updates skipped for a non-finite loss.
    ///
    /// # Fewer attempts than the critics, by construction
    ///
    /// The actor site sits inside the delayed-update cadence block — it is only
    /// reached every `policy_frequency`-th critic step — so actor *attempts*
    /// are a fraction of critic attempts and this counter is bounded by
    /// `critic_updates() / policy_frequency`, not by `critic_updates()`. Do not
    /// read a small value here as evidence that the actor is healthier than the
    /// critics; normalize by attempts first.
    ///
    /// # A skipped actor step also skips the snapshot refresh
    ///
    /// On a skip the plain-device actor snapshot used by later target-Q
    /// computations is *not* refreshed either — the two are inside the same
    /// branch. That is deliberate (a snapshot of un-stepped weights would be a
    /// redundant copy), but it means a run with a persistently non-finite actor
    /// loss serves stale target actions as well as losing policy updates.
    #[must_use]
    pub const fn skipped_actor_updates(&self) -> u64 {
        self.actor_guard.skipped()
    }

    /// Total gradient updates skipped for a non-finite loss across **all three**
    /// of this agent's loss sites — critic-1, critic-2 and the actor.
    ///
    /// This is the canonical `skipped_updates` metric (ADR 0072, Decision 2). It is the
    /// aggregate, not a per-site read, precisely so that a future fourth loss
    /// site cannot be added without appearing here: callers and the training
    /// loop consume this one accessor, and the sum is the single place that has
    /// to learn about a new guard. Saturating throughout, so the sum cannot wrap
    /// even in the physically-unreachable case of three near-`u64::MAX` terms.
    ///
    /// # Does NOT include `$\alpha$`-update skips
    ///
    /// The temperature (`$\alpha$`) update carries its own, separate guard on
    /// `LogAlpha` (ADR 0056, Decision 5; ADR 0118), which guards a closed-form
    /// scalar Adam step driven by the batch-mean log-prob rather than a
    /// `backward()` over a loss tensor. Its skips are reported separately via
    /// [`skipped_alpha_updates`](Self::skipped_alpha_updates) and
    /// `rl/skipped_alpha_updates` rather than summed here. This accessor is
    /// therefore "all non-finite *gradient* skips", not "all non-finite events
    /// in the agent"; check both counters when diagnosing instability.
    ///
    /// # Relationship to [`critic_updates`](Self::critic_updates)
    ///
    /// [`critic_updates`](Self::critic_updates) counts **attempts** and advances
    /// unconditionally, including on a skip (ADR 0059, Decision 4); the
    /// `skipped_*` family counts the **subset of attempts that was skipped** for
    /// a non-finite loss (ADR 0056, ADR 0072). So, per site,
    ///
    /// ```text
    /// applied = attempts - skipped
    /// ```
    ///
    /// and the subtraction can never underflow, because every skip is first
    /// counted as an attempt. Note that the actor's attempt count is *not*
    /// `critic_updates()` — see
    /// [`skipped_actor_updates`](Self::skipped_actor_updates).
    ///
    /// # Relationship to the `dropped_*` counters
    ///
    /// A *drop* and a *skip* are different losses at different seams. A drop —
    /// [`dropped_transitions`](Self::dropped_transitions),
    /// [`dropped_observations`](Self::dropped_observations) — is **data that
    /// never entered the replay buffer** and can never be sampled. A skip is an
    /// **update that never reached the optimizer**, computed from data that is
    /// still in the buffer and will be sampled again. Neither counter bounds the
    /// other, and a run can show one without the other.
    ///
    #[must_use]
    pub const fn skipped_updates(&self) -> u64 {
        self.skipped_critic_1_updates()
            .saturating_add(self.skipped_critic_2_updates())
            .saturating_add(self.skipped_actor_updates())
    }

    /// Total `$\alpha$`-temperature updates skipped by `LogAlpha`'s guards
    /// (non-finite gradient/LR, raw moment overflow, or bias-corrected moment
    /// overflow; ADR 0118).
    ///
    /// Reported through [`Agent::emit_metrics`] as `rl/skipped_alpha_updates`,
    /// kept distinct from [`skipped_updates`](Self::skipped_updates) so the
    /// three neural-network gradient sites remain comparable across algorithms.
    #[must_use]
    pub const fn skipped_alpha_updates(&self) -> u64 {
        self.log_alpha.skipped_updates()
    }

    /// Most recent `$\alpha$` value (exposed for metrics / tests).
    #[must_use]
    pub fn last_alpha(&self) -> f32 {
        self.last_alpha
    }

    /// Target entropy H̄ in effect.
    #[must_use]
    pub fn target_entropy(&self) -> f32 {
        self.target_entropy
    }

    /// Most recent actor loss (persists between policy updates).
    #[must_use]
    pub fn last_actor_loss(&self) -> f32 {
        self.last_actor_loss
    }

    /// Most recent batch-mean `$-\log \pi(a|s)$` proxy for policy entropy.
    #[must_use]
    pub fn last_entropy(&self) -> f32 {
        self.last_entropy
    }

    /// Samples an action for the current observation.
    ///
    /// Before `learning_starts` steps, draws a uniform random action on
    /// `[low, high]`. Afterwards the action is a reparameterized sample from
    /// the squashed-Gaussian policy when `training=true`, and the
    /// deterministic policy mean (tanh-squashed) otherwise.
    ///
    /// # Behavior on a non-finite observation
    ///
    /// The observation row is checked for finiteness before it reaches the actor. A `NaN` /
    /// `$\pm\infty$` row is **counted and warned about, and the action is returned unchanged** —
    /// nothing is substituted, no fallback is returned, and the clamping is not altered (ADR 0067,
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
    /// `is_valid() == true`, and nothing downstream could see it. SAC's `tanh`
    /// squash maps a finite erased pre-activation to an ordinary in-bounds
    /// action, so it changed nothing.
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
    /// reported failure into a plausible in-domain action with `is_valid()`
    /// back to `true`.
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
    /// Panics if the actor slot is poisoned — i.e. a previous
    /// [`learn_step`](Self::learn_step) unwound *inside* the actor's optimizer
    /// step. The agent cannot recover and must be rebuilt; see [`Slot`]. Also
    /// panics if the actor's emitted action width disagrees with
    /// `actor.action_dim()`, or if the output tensor is not `f32`.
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
        let mut scratch: Vec<f32> = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));

        // Run action-selection on the plain device so the autodiff graph
        // isn't expanded every env step — the result is never `.backward`'d
        // (orphan graphs also interfered with later critic backwards on Burn
        // 0.20; ADR 0117 standardises plain-device inference across all agents).
        let batched_inner: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);

        let action_dim = self.actor.get().action_dim();
        let raw: Tensor<2> = if training {
            let eps = sample_noise(1, action_dim, &self.plain_device, rng);
            self.actor_snapshot
                .forward_sample(batched_inner, eps)
                .action
        } else {
            self.actor_snapshot.deterministic_action(batched_inner)
        };
        assert_eq!(
            raw.dims()[1],
            action_dim,
            "SacAgent: actor emitted action width {}, expected action_dim() = {action_dim}",
            raw.dims()[1],
        );

        let data = raw.into_data().convert::<f32>();
        let slice = data.as_slice::<f32>().expect("actor output is f32");
        // Actions are already squashed into `[bias - scale, bias + scale]`
        // by the policy; still clip against `low/high` to be robust to users
        // whose scale/bias disagree with the action type's bounds.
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
    /// transitions on its own, and their **sum** is that total (the
    /// Consequences section of ADR 0067).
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

    /// Number of actions [`act`](Self::act) returned from a **non-finite
    /// observation**.
    ///
    /// This is not a drop count: per ADR 0067, Decision 4, the action was
    /// sampled, clamped, and returned to the caller unchanged. Every step it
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

    /// Test-only parameter checksums of the two **target** critics, as
    /// `[target_critic_1, target_critic_2]`. SAC has no target actor.
    ///
    /// The target-network observation seam of ADR 0058: nothing else in this
    /// crate can read a target's weights, which is how the
    /// two-schedule defect survived its tests. Paired with
    /// [`live_checksums`](Self::live_checksums) it makes a target update's
    /// *cadence* and *magnitude* both assertable — see
    /// [`param_checksum`](crate::algorithms::shared::param_checksum) for why a
    /// sum suffices under Polyak averaging.
    #[cfg(test)]
    pub(crate) fn target_checksums(&self) -> [f64; 2] {
        [
            param_checksum(&self.target_critic_1),
            param_checksum(&self.target_critic_2),
        ]
    }

    /// Test-only parameter checksums of the two **live** critics, in the same
    /// order as [`target_checksums`](Self::target_checksums).
    #[cfg(test)]
    pub(crate) fn live_checksums(&self) -> [f64; 2] {
        [
            param_checksum(self.critic_1.get()),
            param_checksum(self.critic_2.get()),
        ]
    }

    /// Returns `true` once warm-up has elapsed and the buffer has enough
    /// transitions to draw a batch.
    fn can_learn(&self) -> bool {
        self.buffer.len() >= self.config.batch_size && self.step >= self.config.learning_starts
    }

    /// Runs one learning step.
    ///
    /// 1. Samples a batch from the replay buffer.
    /// 2. Draws `next_eps`, runs `(next_a, next_logp) = actor(next_obs, next_eps)`
    ///    on the inner (no-autodiff) backend and computes the SAC target
    ///    `$y = r + \gamma(1-d) \cdot (\min(Q_1', Q_2') - \alpha \cdot \text{next\_logp})$`.
    /// 3. Runs an independent backward + optimizer step for each critic.
    /// 4. Every `policy_frequency`-th critic step, runs an actor update
    ///    (`$L_\pi = \alpha \cdot \text{logp} - \min(Q_1(s,a), Q_2(s,a))$`) and — when `autotune` is
    ///    enabled — an `$\alpha$`-update (`$L_\alpha = -(\log \alpha \cdot (\text{logp} + \bar{H}))$`).
    /// 5. Every [`target_update.every()`](crate::target::TargetUpdate::every)-th
    ///    critic step, Polyak-averages both critic targets by
    ///    [`target_update.tau()`](crate::target::TargetUpdate::tau).
    ///
    /// Returns `None` if the agent is still in warm-up.
    ///
    /// Every network stays in its `Slot` for the whole forward / loss /
    /// `backward` region and is moved out only for its own optimizer step, so a
    /// panic anywhere in that region leaves all three networks intact and the
    /// agent usable.
    ///
    /// # Panics
    ///
    /// Panics if any network slot is poisoned by an earlier unwind *inside* an
    /// optimizer step, or if a custom actor's `forward_sample` emits an action
    /// tensor whose width disagrees with `actor.action_dim()`. The three slots
    /// are stepped in sequence and never held simultaneously, so an optimizer
    /// unwind poisons only the one network being stepped.
    ///
    /// # Errors
    ///
    /// Returns a [`PolyakError`] if a target soft-update finds a
    /// parameter-topology mismatch between a live critic and its target twin
    /// (see `polyak_update`). Every in-tree
    /// target is cloned from its active critic, so this cannot occur for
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
        let action_dim = self.actor.get().action_dim();
        let next_eps: Tensor<2> = sample_noise(batch_size, action_dim, &plain, rng);
        let next_sample = self
            .actor_snapshot
            .forward_sample(next_t_inner.clone(), next_eps);
        assert_eq!(
            next_sample.action.dims()[1],
            action_dim,
            "SacAgent: actor forward_sample emitted action width {}, expected action_dim() = {action_dim}",
            next_sample.action.dims()[1],
        );
        let next_action = next_sample.action;
        let next_log_prob = next_sample.log_prob;

        let next_q1: Tensor<1> = self
            .target_critic_1
            .forward(next_t_inner.clone(), next_action.clone());
        let next_q2: Tensor<1> = self.target_critic_2.forward(next_t_inner, next_action);

        let alpha_val = self.log_alpha.alpha();
        let target_inner: Tensor<1> = compute_sac_target(
            rewards_inner,
            next_q1,
            next_q2,
            next_log_prob,
            alpha_val,
            terminated_inner,
            self.config.gamma,
        );
        let target: Tensor<1> = target_inner.to_device(&device);

        // --- Critic updates: two independent backward passes ---
        // Both forwards run on borrows, so neither critic leaves its slot for
        // the shared forward / loss / backward region below. The two
        // `step_with` windows are therefore disjoint: `critic_2` survives a
        // panic inside `critic_1`'s optimizer step, and vice versa.
        let q1_pred: Tensor<1> = self.critic_1.get().forward(obs_t.clone(), action_t.clone());
        let q2_pred: Tensor<1> = self.critic_2.get().forward(obs_t.clone(), action_t);

        // Drop both predictions to the plain device before computing `min_pair`
        // and reading the scalar, keeping the diagnostic off the autodiff graph.
        let q_mean = q1_pred
            .clone()
            .inner()
            .min_pair(q2_pred.clone().inner())
            .mean()
            .into_scalar::<f32>();

        let loss_1_tensor = (q1_pred - target.clone()).powi_scalar(2).mean();
        let loss_2_tensor = (q2_pred - target).powi_scalar(2).mean();
        // Drop to the plain device before reading the scalar so the autodiff
        // graph retaining `target`'s leaf isn't pruned prematurely (observed
        // on Burn 0.20; re-test when revisiting Burn's autodiff graph handling).
        let loss_1 = loss_1_tensor.clone().inner().into_scalar::<f32>();
        let loss_2 = loss_2_tensor.clone().inner().into_scalar::<f32>();

        // ADR 0056: the two critics run in DISJOINT backward+step windows (independent graphs), so
        // each site gets its own guard — a non-finite loss in one critic skips only that critic's
        // `backward()` + optimizer step, while the other still updates. `loss_1`/`loss_2` are
        // already host-resident (read via `.inner()` above), so the check costs no extra sync. A
        // skipped critic's value is excluded from the reported metric: `last_qf{1,2}_loss` carries
        // its last *applied* value forward rather than folding in a NaN, and `last_q_mean`
        // advances only when both critics apply (since `min(q1, q2)` depends on both).
        // `critic_updates` (the actor/`$\alpha$` cadence counter) still advances unconditionally,
        // per ADR 0056, Decision 3.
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

        // --- Actor + `$\alpha$` update (every policy_frequency-th critic step) ---
        let mut actor_loss_opt: Option<f32> = None;
        let mut entropy_opt: Option<f32> = None;
        let mut alpha_applied = false;
        if self
            .critic_updates
            .is_multiple_of(self.config.policy_frequency)
        {
            let eps: Tensor<2> = sample_noise(batch_size, action_dim, &device, rng);
            let sample = self.actor.get().forward_sample(obs_t.clone(), eps);
            assert_eq!(
                sample.action.dims()[1],
                action_dim,
                "SacAgent: actor forward_sample emitted action width {}, expected action_dim() = {action_dim}",
                sample.action.dims()[1],
            );
            let log_prob = sample.log_prob;
            // NOTE: canonical SAC uses `min(Q1(s,a), Q2(s,a))` in the actor
            // loss to pessimise the Q estimate the policy optimises against.
            // Running backward through *both* critics consumed both critics'
            // param nodes in Burn's autodiff server (observed on Burn 0.20;
            // re-test when revisiting Burn's autodiff graph handling) and
            // caused the next learn step's second-critic backward to panic. We
            // follow DDPG / TD3's practical variant and score the actor against
            // `critic_1` alone; the pessimism still enters the policy via the
            // Bellman target's min-of-twin-target-Q backup, which is the term
            // that drives most of the overestimation control anyway.
            let min_q_pi: Tensor<1> = self.critic_1.get().forward(obs_t.clone(), sample.action);

            let alpha_scalar = self.log_alpha.alpha();
            let actor_loss_tensor = (log_prob.clone().mul_scalar(alpha_scalar) - min_q_pi).mean();
            let actor_loss_value = actor_loss_tensor.clone().inner().into_scalar::<f32>();

            // Capture batch-mean log-prob for the `$\alpha$` Adam update and the entropy metric
            // before consuming the actor graph in backward.
            let log_prob_mean = log_prob.clone().mean().inner().into_scalar::<f32>();
            let entropy_value = -log_prob_mean;

            // ADR 0056: guard the actor site. A non-finite actor loss
            // skips the actor `backward()` + optimizer step and the snapshot
            // refresh, and leaves `actor_loss`/`entropy` reported as `None` for
            // this iteration (mirroring the delayed-update skip) rather than
            // folding a NaN into `last_actor_loss`. `actor_loss_value` is
            // already host-resident (via `.inner()`), so the check adds no sync.
            if self.actor_guard.check(actor_loss_value) {
                let grads = actor_loss_tensor.backward();
                let actor_grads = GradientsParams::from_grads(grads, self.actor.get());
                self.actor
                    .step_with(&mut self.actor_opt, self.config.actor_lr, actor_grads);
                // Refresh the plain-device snapshot used by future target-Q
                // computations.
                self.actor_snapshot = self.actor.get().valid();

                self.last_actor_loss = actor_loss_value;
                actor_loss_opt = Some(actor_loss_value);
                if entropy_value.is_finite() {
                    self.last_entropy = entropy_value;
                    entropy_opt = Some(entropy_value);
                }
            }

            // `$\alpha$` update (optional). Closed-form scalar Adam with its own non-finite guard
            // (`LogAlpha::adam_step`), independent of the actor-loss guard above: it is driven by
            // `log_prob_mean`, not the actor loss, and keeps the `$\alpha$` cadence honest even if
            // the actor step was skipped this iteration.
            if self.config.autotune {
                let alpha_skips_before = self.log_alpha.skipped_updates();
                self.log_alpha
                    .adam_step(log_prob_mean, self.target_entropy, self.config.alpha_lr);
                alpha_applied = self.log_alpha.skipped_updates() == alpha_skips_before;
            }
            self.last_alpha = self.log_alpha.alpha();
        }

        // --- Target Polyak updates --- `fires_at` takes the *post-increment* `critic_updates`
        // counter and yields the `$\tau$` to apply, or `None` (ADR 0058). It reproduces the former
        // `critic_updates.is_multiple_of(target_update_frequency)` gate exactly.
        if let Some(tau) = self.config.target_update.fires_at(self.critic_updates) {
            // Clone rather than move out: `polyak_update` consumes `target` by
            // value, so on `Err` the `?` returns before the reassignment and
            // each target field keeps its prior weights — no silent hard-sync
            // onto its live critic (the invariant now holds via early return,
            // and equally for a panic).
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
            // Report the most recent *applied* critic losses and Q-mean, so a
            // skipped (non-finite) step carries its last healthy values forward
            // rather than poisoning the metrics with a NaN (ADR 0056, Decision 3).
            critic_loss: self.last_qf1_loss + self.last_qf2_loss,
            qf1_loss: self.last_qf1_loss,
            qf2_loss: self.last_qf2_loss,
            actor_loss: actor_loss_opt,
            alpha: self.last_alpha,
            entropy: entropy_opt,
            q_mean: self.last_q_mean,
        };
        if critic_1_applied || critic_2_applied || actor_loss_opt.is_some() || alpha_applied {
            self.log_update(&outcome);
        }
        Ok(Some(outcome))
    }

    /// Emits the per-update training statistics on the update-rate target
    /// ([`UPDATE_TARGET`]): every field but `step` is a metric under `rl/`.
    ///
    /// None of [`emit_metrics`](Agent::emit_metrics)'s counters are repeated
    /// here. `rl/actor_loss` and `rl/entropy` are omitted on critic-only steps
    /// (or when the actor update was skipped for a non-finite loss), never
    /// logged as `0.0`.
    fn log_update(&self, outcome: &LearnOutcome) {
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/critic_loss" = outcome.critic_loss,
            "rl/qf1_loss" = outcome.qf1_loss,
            "rl/qf2_loss" = outcome.qf2_loss,
            "rl/actor_loss" = outcome.actor_loss,
            "rl/alpha" = outcome.alpha,
            "rl/entropy" = outcome.entropy,
            "rl/q_mean" = outcome.q_mean,
            "sac update",
        );
    }
}

/// Draws `rows * cols` iid standard-normal samples on CPU and assembles them
/// into a `[rows, cols]` tensor, the layout of a batch of actions.
// `rand`'s standard-normal sampler yields f64; the tensor being filled is f32.
// Narrowing to the tensor's own dtype is the intent, and the sample is finite
// by construction.
#[allow(clippy::cast_possible_truncation)]
/// Draws `$\text{rows} \times \text{cols}$` iid standard-normal `f32` samples
/// on CPU and uploads them as a `(rows, cols)` tensor on `device`.
pub(crate) fn sample_noise(
    rows: usize,
    cols: usize,
    device: &Device,
    rng: &mut (impl Rng + ?Sized),
) -> Tensor<2> {
    use rand_distr::{Distribution, StandardNormal};
    let data: Vec<f32> = StandardNormal.sample_iter(rng).take(rows * cols).collect();
    Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), device)
}

/// Driven through [`Agent`], the agent acts with exploration and learns
/// while training, and acts on the mean of its policy otherwise.
///
/// Each step [`on_transition`](Agent::on_transition) stores the transition,
/// advances the step counter and takes a learning step, which does nothing
/// until the buffer holds `learning_starts` transitions. While evaluating it
/// does nothing.
///
/// [`emit_metrics`](Agent::emit_metrics) reports seven [`Metric::Counter`]s,
/// each a total since the agent was built, under `rl/`: `rl/env_steps`
/// ([`step`](SacAgent::step)), then `rl/critic_updates`,
/// `rl/skipped_updates`, `rl/skipped_alpha_updates`, `rl/dropped_transitions`,
/// `rl/dropped_observations` and `rl/degenerate_action_selections`, each
/// what the accessor of that name returns.
impl<Actor, Critic, O, A, const BOR: usize> Agent<O, A> for SacAgent<Actor, Critic, O, A, BOR>
where
    Actor: SquashedGaussianPolicy<BOR>,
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
            rl_counter("skipped_alpha_updates", self.skipped_alpha_updates()),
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

    /// SAC target folds the `$-\alpha \cdot \text{next\_logp}$` entropy term into the backup.
    /// With `q1 = [2, 1, 5]`, `q2 = [3, 0.5, 4]`, `next_logp = [0.1, 0.2, 0.3]`,
    /// `$\alpha = 0.5$`, `r = [0.1, 0.2, 0.3]`, `$\gamma = 0.9$`, `terminated = [0, 0, 1]`:
    /// - `min_q` = `[2.0, 0.5, 4.0]`
    /// - `min_q` `$- \alpha \cdot \text{logp}$` = `[2.0 - 0.05, 0.5 - 0.10, 4.0 - 0.15]`
    ///   = `[1.95, 0.40, 3.85]`
    /// - `y` = `[0.1 + 0.9*1.95, 0.2 + 0.9*0.40, 0.3 + 0*3.85]`
    ///   = `[1.855, 0.560, 0.300]`
    #[test]
    fn test_sac_target_includes_entropy_term() {
        let device = Device::flex();
        let rewards =
            Tensor::<1>::from_data(TensorData::new(vec![0.1_f32, 0.2, 0.3], vec![3]), &device);
        let next_q1 =
            Tensor::<1>::from_data(TensorData::new(vec![2.0_f32, 1.0, 5.0], vec![3]), &device);
        let next_q2 =
            Tensor::<1>::from_data(TensorData::new(vec![3.0_f32, 0.5, 4.0], vec![3]), &device);
        let next_logp =
            Tensor::<1>::from_data(TensorData::new(vec![0.1_f32, 0.2, 0.3], vec![3]), &device);
        let terminated =
            Tensor::<1>::from_data(TensorData::new(vec![0.0_f32, 0.0, 1.0], vec![3]), &device);

        let target = compute_sac_target(rewards, next_q1, next_q2, next_logp, 0.5, terminated, 0.9);
        let data = target.into_data().convert::<f32>();
        let slice = data.as_slice::<f32>().unwrap();
        assert!((slice[0] - 1.855).abs() < 1e-5, "row 0: {}", slice[0]);
        assert!((slice[1] - 0.560).abs() < 1e-5, "row 1: {}", slice[1]);
        assert!((slice[2] - 0.300).abs() < 1e-5, "row 2: {}", slice[2]);
    }

    /// With a fixed `min_q`, a policy that moves probability toward the
    /// boundary (higher |logp|) should raise the actor loss by `$\alpha \cdot \Delta\text{logp}$`.
    #[test]
    fn actor_loss_penalizes_higher_log_prob() {
        let device = Device::flex();
        let min_q = Tensor::<1>::from_data(TensorData::new(vec![1.0_f32; 4], vec![4]), &device);
        let logp_low = Tensor::<1>::from_data(TensorData::new(vec![-0.5_f32; 4], vec![4]), &device);
        let logp_high = Tensor::<1>::from_data(TensorData::new(vec![0.5_f32; 4], vec![4]), &device);
        let alpha = 0.3_f32;
        let low_loss = (logp_low.mul_scalar(alpha) - min_q.clone())
            .mean()
            .into_scalar::<f32>();
        let high_loss = (logp_high.mul_scalar(alpha) - min_q)
            .mean()
            .into_scalar::<f32>();
        // `$\Delta = \alpha(0.5 - (-0.5)) = 0.3$`.
        assert!((high_loss - low_loss - 0.3).abs() < 1e-5);
        assert!(high_loss > low_loss);
    }

    // -------- non-finite-loss guard (ADR 0056) --------

    use crate::algorithms::ddpg::ddpg_model::MlpCritic;
    use crate::test_support::{MaskContinuousAction, MaskObservation, TinySacActor, tiny_critic};
    use burn::module::{Module, ModuleMapper, Param};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::action::ContinuousAction;

    type GuardAgent = SacAgent<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>;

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

    /// One diverged critic must not poison the other (ADR 0056, `.inner()`
    /// pruning path, `sac_agent.rs:611-614`).
    ///
    /// The two critics run their backward + optimizer step in disjoint windows
    /// on independent graphs, so a non-finite loss in critic-1 must skip only
    /// critic-1's update while critic-2 still learns and the agent stays finite.
    #[test]
    fn test_sac_agent_one_nonfinite_critic_skips_only_that_critic() {
        let device = Device::flex();
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            critic_lr: 0.05,
            // policy_frequency = 2 keeps the actor update off this single step,
            // isolating the twin-critic disjoint-window property under test.
            policy_frequency: 2,
            autotune: false,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            TinySacActor::new(&device),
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
        // (c) no panic: a panic here (e.g. a pruned shared-leaf backward) fails
        // the test outright.
        let outcome = agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent past warm-up learns");
        let after = critic_2_probe(&agent);

        // (a) critic-1 skipped exactly this one update; the untouched sites
        // skipped nothing. Exact counts, not `warning_fired()` booleans: a
        // `!fired` assertion was satisfiable by an already-armed latch, whereas
        // `== 0` pins that the site was never entered at all (ADR 0072).
        assert_eq!(
            agent.skipped_critic_1_updates(),
            1,
            "critic-1's one non-finite loss must count exactly one skipped update"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "critic-2's loss was finite: the sibling critic must be untouched, with zero skips"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            0,
            "the actor did not update this step (policy_frequency = 2): zero actor skips"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the aggregate must equal the single critic-1 skip"
        );

        // (b) critic-2 still updated.
        assert!(
            (before - after).abs() > 1e-6,
            "critic-2 must still learn while critic-1 is skipped: {before} -> {after}"
        );

        // (d) the skip kept the poison contained — no global NaN.
        assert!(after.is_finite(), "critic-2 output must stay finite");
        assert!(
            outcome.qf2_loss.is_finite(),
            "the reported critic-2 loss must be finite"
        );
        assert_eq!(
            outcome.qf1_loss, 0.0,
            "the skipped critic-1 loss must not poison the reported metric (stays at its 0.0 seed)"
        );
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

    /// Builds a primed agent whose live critic-1 has been diverged to `NaN`
    /// weights, so every subsequent critic-1 loss (and, once the cadence lets
    /// the actor run, every actor loss — the actor is scored against critic-1)
    /// is non-finite while critic-2's Bellman target stays clean.
    ///
    /// Shares the exact fixture of
    /// [`sac_one_nonfinite_critic_skips_only_that_critic`]: same config shape,
    /// same four priming transitions, same `NanInjector` applied to a *clone*
    /// of the live critic so `ParamId`s — and hence the target Polyak pairing —
    /// stay valid.
    ///
    /// # Why the target update is pushed out of range
    ///
    /// The one departure from that fixture is `target_update`, held at a
    /// cadence of 100 so it never fires inside these short runs. It is
    /// load-bearing and was found empirically: with the default per-step Polyak
    /// blend, step 1 mixes the *live* critic-1's `NaN` weights into
    /// `target_critic_1`, so from step 2 the shared Bellman target — a
    /// `min(target_q1, target_q2)` — is itself `NaN` and **critic-2 starts
    /// skipping too**. That contagion is correct behaviour, but it collapses
    /// every multi-step run onto "both critics skip", destroying the unequal
    /// per-site counts these tests exist to distinguish.
    fn poisoned_critic_1_agent(policy_frequency: usize) -> GuardAgent {
        let device = Device::flex();
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            critic_lr: 0.05,
            policy_frequency,
            // See the doc comment: keeps critic-1's NaN out of the targets, so
            // critic-2's loss stays finite for the duration of the run.
            target_update: TargetUpdate::polyak(0.005, 100),
            autotune: false,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            TinySacActor::new(&device),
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
        agent
    }

    /// The skip counter accumulates across repeated non-finite losses — it is a
    /// running total, not a "has it ever happened" flag (ADR 0072, Decision 2).
    ///
    /// Three poisoned steps, not one: a `1` would also be produced by a
    /// bool-to-counter mistranslation (a latch that sets the count to `1` and
    /// never advances), which is the exact defect the counter replaced.
    #[test]
    fn test_sac_agent_counts_repeated_loss_skips() {
        // policy_frequency = 8 keeps the actor cadence off all three steps, so
        // the only site that can skip is critic-1 and the aggregate is
        // unambiguous.
        let mut agent = poisoned_critic_1_agent(8);
        let mut rng = StdRng::seed_from_u64(0);

        for step in 0..3 {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
            assert_eq!(
                agent.skipped_critic_1_updates(),
                u64::try_from(step).expect("small loop index") + 1,
                "critic-1's skip count must advance by exactly one per poisoned step"
            );
        }

        assert_eq!(
            agent.skipped_critic_1_updates(),
            3,
            "three consecutive non-finite critic-1 losses must count exactly three skips"
        );
        assert_eq!(
            agent.critic_updates(),
            3,
            "critic_updates counts ATTEMPTS and must advance on every skipped step \
             (ADR 0059 §Decision 4), giving applied = 3 - 3 = 0 for critic-1"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "critic-2's losses stayed finite: zero skips at the sibling site"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            0,
            "policy_frequency = 8 kept the actor site unreached: zero actor skips"
        );
        assert_eq!(
            agent.skipped_updates(),
            3,
            "the aggregate must equal the three critic-1 skips and nothing else"
        );
    }

    /// The aggregate sums three *different* per-site counts — it does not read
    /// one guard three times, and it does not drop one (ADR 0072, Decision 3).
    ///
    /// The distribution is **critic-1 = 5, critic-2 = 2, actor = 1,
    /// aggregate = 8**: three *nonzero, pairwise distinct* terms. Both
    /// properties are load-bearing, and for different defects.
    ///
    /// - **Pairwise distinct** kills duplication. Every chain that reads one
    ///   guard twice lands elsewhere: `5+5+2 = 12`, `5+5+1 = 11`,
    ///   `2+2+5 = 9`, `2+2+1 = 5`, `1+1+5 = 7`, `1+1+2 = 4`, and the
    ///   all-one-guard sums `15 / 6 / 3`. None is `8`.
    /// - **All nonzero** kills omission. A zero term is invisible to the sum, so
    ///   a chain that simply forgets that summand still totals correctly; the
    ///   earlier shape of this test (3 / **0** / 1 = 4) passed against a
    ///   `skipped_updates` with `skipped_critic_2_updates()` deleted. Here the
    ///   three single-term omissions give `5+2 = 7`, `5+1 = 6`, `2+1 = 3` —
    ///   again none is `8`. `8` is reachable only by summing each of the three
    ///   guards exactly once.
    ///
    /// # Deriving the triple from the cadence
    ///
    /// The run is five learn steps with `policy_frequency = 4`, and critic-2 is
    /// diverged *part-way through* — after step 3 — which is what makes the two
    /// critics skip by different amounts rather than in lockstep:
    ///
    /// - critic-1 is `NaN` from step 1 and its optimizer step is skipped every
    ///   time, so its weights are never overwritten: non-finite loss on all five
    ///   steps → **critic-1 = 5**.
    /// - critic-2 runs clean for steps 1-3 (its Bellman target is built from the
    ///   *target* critics and the actor snapshot, and the out-of-range Polyak
    ///   cadence documented on [`poisoned_critic_1_agent`] keeps critic-1's
    ///   `NaN` out of `target_critic_1`). It is diverged before step 4 and, like
    ///   critic-1, is never re-stepped afterwards: non-finite on steps 4 and 5 →
    ///   **critic-2 = 2**.
    /// - the actor site is reached only when `critic_updates` is a multiple of
    ///   4, i.e. on step 4 alone within a five-step run. The actor is scored
    ///   against critic-1 (see the `min_q_pi` note in `learn_step`), whose
    ///   weights are `NaN`, so that single attempt skips → **actor = 1**. This
    ///   is also the concrete case for the "actor attempts are fewer than critic
    ///   attempts by construction" note on
    ///   [`SacAgent::skipped_actor_updates`].
    ///
    /// Mid-run divergence, rather than poisoning both critics up front, is what
    /// preserves the inequality: poisoning both at step 0 would give `5 / 5 / 1`
    /// and re-open the duplication hole between the two critic terms.
    ///
    /// The sibling-isolation property (one bad critic does not drag the other
    /// down) is *not* weakened here — it is pinned by
    /// [`sac_one_nonfinite_critic_skips_only_that_critic`] and by the
    /// intermediate `critic-2 == 0` assertion below, which holds right up to the
    /// step where critic-2 is diverged deliberately.
    #[test]
    fn test_sac_agent_aggregate_skip_count_sums_unequal_sites() {
        let mut agent = poisoned_critic_1_agent(4);
        let mut rng = StdRng::seed_from_u64(0);

        for _ in 0..3 {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
        }

        // Sibling isolation still holds: three steps of a `NaN` critic-1 have
        // not made critic-2 skip once.
        assert_eq!(
            agent.skipped_critic_2_updates(),
            0,
            "critic-2 must still be clean after three critic-1 skips — the \
             mid-run divergence below is the ONLY reason it starts skipping"
        );

        // Diverge critic-2 as well, via a clone so `ParamId`s (and the target
        // Polyak pairing) survive — exactly the treatment critic-1 got in
        // `poisoned_critic_1_agent`.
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
            "critic-1's loss was non-finite on all five steps: exactly five skips"
        );
        assert_eq!(
            agent.skipped_critic_2_updates(),
            2,
            "critic-2 was diverged after step 3 and never re-stepped: exactly two \
             skips, on steps 4 and 5 — a NONZERO term, so an aggregate that omits \
             this summand cannot still total 8"
        );
        assert_eq!(
            agent.skipped_actor_updates(),
            1,
            "the actor site was reached once in five steps (policy_frequency = 4, \
             on critic update 4) and its critic-1-scored loss was non-finite: \
             exactly one skip"
        );
        assert_eq!(
            agent.critic_updates(),
            5,
            "attempts advance unconditionally (ADR 0059 §Decision 4): five learn \
             steps read 5, pinning the cadence arithmetic the triple rests on"
        );
        assert_eq!(
            agent.skipped_updates(),
            8,
            "the aggregate must be 5 + 2 + 1 = 8 — a sum over three DISTINCT, \
             pairwise-unequal, NONZERO guards: no single-guard duplication and no \
             single-summand omission reaches 8"
        );
    }

    // -------- target-update cadence (ADR 0058 / 0059) --------

    use crate::target::TargetUpdate;
    use approx::assert_abs_diff_eq;

    /// Slack for the Polyak identity below. Each checksum is an `f32` device
    /// reduction over a handful of parameters and each blended parameter costs
    /// two `f32` roundings, so ~2e-6 is the realistic worst case; the smallest
    /// signal any assertion here reads is `$\tau \cdot \text{gap} \approx 10^{-2}$`, three orders of
    /// magnitude larger.
    const CHECKSUM_EPS: f64 = 1e-5;

    /// Adds a constant to every float parameter of a module.
    ///
    /// Both critic targets are built by cloning their live critic, so they
    /// start *identical* — and a Polyak blend between identical networks is a
    /// no-op that every "did the target move, and by how much?" assertion would
    /// pass vacuously. That exact vacuity is how the two-schedule defect
    /// survived its tests; this mapper removes it by opening a known gap. It maps a
    /// *clone*, so `ParamId`s are preserved and the Polyak pairing stays valid.
    struct AddConstant(f32);

    impl ModuleMapper for AddConstant {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.add_scalar(self.0), mapper)
        }
    }

    /// A primed agent whose live critics are held a known distance from their
    /// targets, so every cadence assertion below is non-vacuous.
    fn cadence_agent(target_update: TargetUpdate) -> GuardAgent {
        let device = Device::flex();
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            actor_lr: 1e-3,
            critic_lr: 1e-3,
            autotune: false,
            target_update,
            ..Default::default()
        };

        let mut agent = GuardAgent::new(
            TinySacActor::new(&device),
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

        // Nudge the *targets*, not the live critics. Perturbing a live network
        // would disturb Burn's autodiff registration across consecutive learn
        // steps; the targets are plain-device modules with no graph
        // attached, and `AddConstant` preserves their `ParamId`s, so the Polyak
        // pairing holds.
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
                "precondition: critic {i}'s live and target checksums must differ, or a \
                 Polyak no-op would satisfy every assertion below; got live {live} vs \
                 target {target}"
            );
        }
        agent
    }

    /// SAC's shipped cadence is `polyak(0.005, 1)`: both critic targets move on **every** critic
    /// update, by exactly `$\tau$` of the gap.
    ///
    /// The pre-ADR-0058 gate was `critic_updates.is_multiple_of(1)`, a no-op
    /// that no test varied — so "every step" was assumed, never observed.
    #[test]
    fn test_sac_agent_default_cadence_fires_on_every_critic_update() {
        let rule = TargetUpdate::polyak(0.005, 1);
        let tau = f64::from(rule.tau());
        let mut agent = cadence_agent(rule);
        let mut rng = StdRng::seed_from_u64(0);

        for _ in 1..=3_usize {
            let before = agent.target_checksums();
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
            let after = agent.target_checksums();
            let live = agent.live_checksums();

            for (i, ((&b, &a), &l)) in before.iter().zip(after.iter()).zip(live.iter()).enumerate()
            {
                assert_abs_diff_eq!(a, (1.0 - tau) * b + tau * l, epsilon = CHECKSUM_EPS);
                assert!(
                    (a - b).abs() > 1e-4,
                    "critic {i}'s target must actually have moved: {b} -> {a}"
                );
            }
        }
    }

    /// A cadence SAC's flat `target_update_frequency` could express but nothing
    /// in-tree ever exercised: every second critic update, silent in between.
    #[test]
    fn test_sac_agent_cadence_of_two_skips_odd_critic_updates() {
        let rule = TargetUpdate::polyak(0.005, 2);
        let tau = f64::from(rule.tau());
        let mut agent = cadence_agent(rule);
        let mut rng = StdRng::seed_from_u64(0);

        for critic_update in 1..=4_usize {
            let before = agent.target_checksums();
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent past warm-up learns");
            let after = agent.target_checksums();

            if critic_update.is_multiple_of(2) {
                let live = agent.live_checksums();
                for (i, ((&b, &a), &l)) in
                    before.iter().zip(after.iter()).zip(live.iter()).enumerate()
                {
                    assert_abs_diff_eq!(a, (1.0 - tau) * b + tau * l, epsilon = CHECKSUM_EPS);
                    assert!(
                        (a - b).abs() > 1e-4,
                        "critic {i}'s target must actually have moved: {b} -> {a}"
                    );
                }
            } else {
                assert_eq!(
                    after, before,
                    "critic update {critic_update} is not a multiple of the cadence 2, so \
                     every target weight must be untouched"
                );
            }
        }
    }

    // ---- ADR 0065: non-finite reward is dropped at ingestion ----
    //
    // Every off-policy agent needs its OWN copy of this test. The defect had
    // six sites, not the four the issue named, precisely because C51 and
    // QR-DQN were added by copying an unguarded `remember` and no shared test
    // noticed. A per-file test is what makes agent #7's author notice.

    #[test]
    fn test_sac_agent_remember_drops_a_nonfinite_reward() {
        let device = Device::flex();
        let config = SacTrainingConfig::default();
        let mut agent = GuardAgent::new(
            TinySacActor::new(&device),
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
        let config = SacTrainingConfig {
            // No larger than the buffer, which `validate` requires.
            batch_size: 64,
            replay_buffer_capacity: 64,
            ..Default::default()
        };
        GuardAgent::new(
            TinySacActor::new(&device),
            tiny_critic(&device),
            tiny_critic(&device),
            config,
            device,
        )
        .expect("valid agent")
    }

    #[test]
    fn test_sac_agent_remember_drops_a_nonfinite_obs() {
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
    fn test_sac_agent_remember_drops_a_nonfinite_next_obs() {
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
    fn test_sac_agent_remember_both_bad_counts_only_the_reward_drop() {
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
    fn test_sac_agent_act_counts_a_nonfinite_obs_and_still_returns_an_action() {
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

    /// An out-of-range `replay_buffer_capacity` must come back as an `Err`
    /// from `new`, never as a panic. `UniformReplay::new` *asserts* on both
    /// bounds, so before this constructor took the fallible
    /// `UniformReplay::from_config` path the only thing standing between a bad
    /// capacity and an abort was the `config.validate()?` line happening to
    /// run first. This pins the observable contract so a reordering — or a
    /// seventh agent copied from this one — cannot quietly turn it back into
    /// a panic.
    #[test]
    fn test_sac_agent_new_rejects_out_of_range_replay_buffer_capacity() {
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
            let config = SacTrainingConfig {
                replay_buffer_capacity: capacity,
                ..SacTrainingConfig::default()
            };
            let Err(err) = GuardAgent::new(
                TinySacActor::new(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            ) else {
                panic!("capacity {capacity} must be rejected, not allocated");
            };
            assert_eq!(err.config, "SacTrainingConfig");
            assert_eq!(err.field, "replay_buffer_capacity");
            assert_eq!(err.kind, kind);
        }
    }

    /// The target path never tracks. Autodiff is device state in Burn 0.22, so
    /// no type keeps the target critics or the actor snapshot off the graph: each must hold plain parameters
    /// after construction and after a learn step's Polyak update, while
    /// the actor and both critics train.
    #[test]
    fn test_sac_agent_target_path_is_never_tracked() {
        let device = Device::flex();
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 64,
            policy_frequency: 1,
            target_update: crate::target::TargetUpdate::polyak(0.005, 1),
            ..Default::default()
        };
        let mut agent = GuardAgent::new(
            TinySacActor::new(&device),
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
        // Compared value by value: a sum can stay put while every parameter
        // moves (see `param_checksum`).
        let before = crate::algorithms::shared::param_values(&agent.target_critic_1);
        let mut rng = StdRng::seed_from_u64(0);
        agent.learn_step(&mut rng).expect("learn").expect("a step");
        assert_ne!(
            crate::algorithms::shared::param_values(&agent.target_critic_1),
            before,
            "precondition: the Polyak update ran"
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
            params_are_plain(&agent.actor_snapshot),
            "the refreshed actor snapshot is plain"
        );
    }
}

#[cfg(test)]
mod driven_tests {
    use super::*;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use crate::algorithms::ddpg::ddpg_model::MlpCritic;
    use crate::test_support::{
        ContinuousMaskEnv, MaskContinuousAction, MaskObservation, drive, tiny_critic,
    };

    /// Episodes end every `PERIOD` steps; `STEPS` spans three whole episodes.
    const PERIOD: usize = 3;
    const STEPS: usize = 9;

    use crate::test_support::TinySacActor;

    /// Drives the agent through its `Agent` hooks against a clock env whose
    /// episodes all end with `end_status`, and returns the bootstrap masks
    /// it stored.
    ///
    /// `learning_starts` is pushed past the step budget so no gradient step
    /// ever runs — this guard is about *which predicate reaches `remember`*,
    /// not about learning.
    fn recorded_masks(end_status: EpisodeStatus) -> Vec<bool> {
        let device = Device::flex();
        let config = SacTrainingConfig {
            learning_starts: 1_000_000,
            // No larger than the buffer, which `validate` requires.
            batch_size: 64,
            replay_buffer_capacity: 64,
            ..SacTrainingConfig::default()
        };
        let actor = TinySacActor::new(&device);
        let critic_1 = tiny_critic(&device);
        let critic_2 = tiny_critic(&device);
        let mut agent =
            SacAgent::<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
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
    fn test_sac_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_counters};

        let device = Device::flex();
        let config = SacTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            replay_buffer_capacity: 64,
            ..SacTrainingConfig::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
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
        // Give `skipped_alpha_updates` a distinct non-zero count (4) so
        // `assert_rl_counters` catches any swap with `skipped_updates` (0) or
        // the drop/degenerate counters (1, 2, 3).
        for _ in 0..4 {
            agent.log_alpha.adam_step(f32::NAN, -1.0, 1e-3);
        }
        assert_rl_counters(
            &agent.emit_metrics(),
            &[
                ("env_steps", agent.step() as u64),
                ("critic_updates", agent.critic_updates() as u64),
                ("skipped_updates", agent.skipped_updates()),
                ("skipped_alpha_updates", agent.skipped_alpha_updates()),
                ("dropped_transitions", agent.dropped_transitions()),
                ("dropped_observations", agent.dropped_observations()),
                (
                    "degenerate_action_selections",
                    agent.degenerate_action_selections(),
                ),
            ],
        );
    }

    #[derive(burn::module::Module, Debug)]
    struct InspectSacActor {
        inner: TinySacActor,
        #[module(skip)]
        sample_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        #[module(skip)]
        det_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        #[module(skip)]
        require_plain_det: bool,
    }

    impl SquashedGaussianPolicy<2> for InspectSacActor {
        fn action_dim(&self) -> usize {
            self.inner.action_dim()
        }

        fn forward_sample(
            &self,
            obs: Tensor<2>,
            eps: Tensor<2>,
        ) -> crate::algorithms::sac::sac_model::SampleOutput {
            self.sample_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.forward_sample(obs, eps)
        }

        fn deterministic_action(&self, obs: Tensor<2>) -> Tensor<2> {
            if self.require_plain_det {
                assert!(
                    !obs.device().is_autodiff(),
                    "SAC evaluation deterministic_action must run on plain_device"
                );
            }
            self.det_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.deterministic_action(obs)
        }
    }

    #[derive(burn::module::Module, Debug)]
    struct WrongWidthSacActor {
        inner: TinySacActor,
        reported_dim: usize,
        emitted_dim: usize,
    }

    impl SquashedGaussianPolicy<2> for WrongWidthSacActor {
        fn action_dim(&self) -> usize {
            self.reported_dim
        }

        fn forward_sample(
            &self,
            obs: Tensor<2>,
            _eps: Tensor<2>,
        ) -> crate::algorithms::sac::sac_model::SampleOutput {
            let batch = obs.dims()[0];
            let device = obs.device();
            crate::algorithms::sac::sac_model::SampleOutput {
                action: Tensor::zeros([batch, self.emitted_dim], &device),
                log_prob: Tensor::zeros([batch], &device),
            }
        }

        fn deterministic_action(&self, obs: Tensor<2>) -> Tensor<2> {
            let batch = obs.dims()[0];
            Tensor::zeros([batch, self.emitted_dim], &obs.device())
        }
    }

    /// `SacAgent::new` must fail fast when `actor.action_dim() != A::COMPONENTS`
    /// (#466).
    #[test]
    #[should_panic(expected = "actor.action_dim()")]
    fn test_sac_agent_new_panics_when_actor_action_dim_mismatches_components() {
        let device = Device::flex();
        let actor = WrongWidthSacActor {
            inner: TinySacActor::new(&device),
            reported_dim: 2,
            emitted_dim: 2,
        };
        let _ = SacAgent::<WrongWidthSacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
            actor,
            tiny_critic(&device),
            tiny_critic(&device),
            SacTrainingConfig::default(),
            device,
        );
    }

    /// Evaluation `Agent::act` (`set_training(false)`) must dispatch to
    /// `deterministic_action` on `plain_device` rather than `forward_sample`
    /// (#457).
    #[test]
    fn test_sac_agent_eval_act_uses_deterministic_action_not_forward_sample() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let device = Device::flex();
        let sample_calls = Arc::new(AtomicUsize::new(0));
        let det_calls = Arc::new(AtomicUsize::new(0));
        let actor = InspectSacActor {
            inner: TinySacActor::new(&device),
            sample_calls: Arc::clone(&sample_calls),
            det_calls: Arc::clone(&det_calls),
            require_plain_det: true,
        };
        let config = SacTrainingConfig {
            learning_starts: 0,
            ..SacTrainingConfig::default()
        };
        let mut agent =
            SacAgent::<InspectSacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                actor,
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(5);
        let obs = MaskObservation::new([0.2, -0.3]);

        agent.set_training(false);
        let _ = agent.act(&obs, &mut rng);
        assert_eq!(
            det_calls.load(Ordering::Relaxed),
            1,
            "eval Agent::act must call deterministic_action once"
        );
        assert_eq!(
            sample_calls.load(Ordering::Relaxed),
            0,
            "eval Agent::act must not call forward_sample"
        );

        agent.set_training(true);
        let _ = agent.act(&obs, &mut rng);
        assert_eq!(
            sample_calls.load(Ordering::Relaxed),
            1,
            "training Agent::act past learning_starts must call forward_sample"
        );
    }

    /// A custom actor whose emitted action width disagrees with `action_dim()`
    /// must panic in `select` (#453).
    #[test]
    #[should_panic(expected = "emitted action width")]
    fn test_sac_agent_select_panics_when_actor_emits_wrong_action_width() {
        let device = Device::flex();
        let actor = WrongWidthSacActor {
            inner: TinySacActor::new(&device),
            reported_dim: 1,
            emitted_dim: 2,
        };
        let mut agent = SacAgent::<
            WrongWidthSacActor,
            MlpCritic,
            MaskObservation,
            MaskContinuousAction,
            2,
        >::new(
            actor,
            tiny_critic(&device),
            tiny_critic(&device),
            SacTrainingConfig {
                learning_starts: 0,
                ..SacTrainingConfig::default()
            },
            device,
        )
        .expect("valid config");
        let mut rng = StdRng::seed_from_u64(11);
        agent.set_training(false);
        let _ = agent.act(&MaskObservation::new([0.1, 0.2]), &mut rng);
    }

    /// A custom actor whose `forward_sample` emits a wrong action width must
    /// panic in `learn_step` (#453).
    #[test]
    #[should_panic(expected = "emitted action width")]
    fn test_sac_agent_learn_step_panics_when_actor_emits_wrong_action_width() {
        use rlevo_core::action::ContinuousAction;

        let device = Device::flex();
        let actor = WrongWidthSacActor {
            inner: TinySacActor::new(&device),
            reported_dim: 1,
            emitted_dim: 2,
        };
        let mut agent = SacAgent::<
            WrongWidthSacActor,
            MlpCritic,
            MaskObservation,
            MaskContinuousAction,
            2,
        >::new(
            actor,
            tiny_critic(&device),
            tiny_critic(&device),
            SacTrainingConfig {
                learning_starts: 1,
                batch_size: 1,
                replay_buffer_capacity: 8,
                ..SacTrainingConfig::default()
            },
            device,
        )
        .expect("valid config");
        let mut rng = StdRng::seed_from_u64(12);
        let obs = MaskObservation::new([0.1, 0.2]);
        let action = MaskContinuousAction::from_slice(&[0.0]);
        agent.remember(obs, &action, 1.0, obs, EpisodeStatus::Running);
        let _ = agent.learn_step(&mut rng);
    }

    #[derive(burn::module::Module, Debug)]
    struct NanLogProbSacActor {
        inner: TinySacActor,
    }

    impl SquashedGaussianPolicy<2> for NanLogProbSacActor {
        fn action_dim(&self) -> usize {
            self.inner.action_dim()
        }

        fn forward_sample(
            &self,
            obs: Tensor<2>,
            eps: Tensor<2>,
        ) -> crate::algorithms::sac::sac_model::SampleOutput {
            let mut out = self.inner.forward_sample(obs, eps);
            let batch = out.log_prob.dims()[0];
            out.log_prob = Tensor::from_data(
                TensorData::new(vec![f32::NAN; batch], [batch]),
                &out.log_prob.device(),
            );
            out
        }

        fn deterministic_action(&self, obs: Tensor<2>) -> Tensor<2> {
            self.inner.deterministic_action(obs)
        }
    }

    /// A non-finite `log_prob_mean` during `learn_step` increments
    /// `SacAgent::skipped_alpha_updates()` and surfaces through
    /// `Agent::emit_metrics` as `rl/skipped_alpha_updates` (ADR 0118).
    #[test]
    fn test_sac_agent_skipped_alpha_updates_surfaces_in_accessor_and_emit_metrics() {
        use rlevo_core::action::ContinuousAction;
        use rlevo_core::fitness::Metric;

        let device = Device::flex();
        let actor = NanLogProbSacActor {
            inner: TinySacActor::new(&device),
        };
        let mut agent = SacAgent::<
            NanLogProbSacActor,
            MlpCritic,
            MaskObservation,
            MaskContinuousAction,
            2,
        >::new(
            actor,
            tiny_critic(&device),
            tiny_critic(&device),
            SacTrainingConfig {
                learning_starts: 1,
                batch_size: 1,
                policy_frequency: 1,
                autotune: true,
                replay_buffer_capacity: 8,
                ..SacTrainingConfig::default()
            },
            device,
        )
        .expect("valid config");
        let mut rng = StdRng::seed_from_u64(1081);
        let obs = MaskObservation::new([0.1, 0.2]);
        let action = MaskContinuousAction::from_slice(&[0.0]);
        agent.remember(obs, &action, 1.0, obs, EpisodeStatus::Running);

        assert_eq!(
            agent.skipped_alpha_updates(),
            0,
            "fresh agent must start with zero skipped alpha updates"
        );
        let _ = agent.learn_step(&mut rng).expect("polyak ok");
        assert_eq!(
            agent.skipped_alpha_updates(),
            1,
            "NaN log_prob_mean must increment skipped_alpha_updates"
        );

        let alpha_metric = agent.emit_metrics().into_iter().find_map(|m| match m {
            Metric::Counter { name, count } if name == "rl/skipped_alpha_updates" => Some(count),
            _ => None,
        });
        assert_eq!(
            alpha_metric,
            Some(1),
            "emit_metrics must report rl/skipped_alpha_updates = 1"
        );
    }

    /// A skipped critic-1 update carries `last_q_mean` forward instead of
    /// returning `NaN` in `LearnOutcome.q_mean` (#1083).
    #[test]
    fn test_sac_agent_nonfinite_critic_carries_forward_q_mean() {
        use burn::module::{Module, ModuleMapper, Param};
        use rlevo_core::action::ContinuousAction;

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            replay_buffer_capacity: 16,
            policy_frequency: 2,
            autotune: false,
            ..Default::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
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

    /// Emits `rlevo::update` events with `rl/actor_loss` and `rl/entropy`
    /// omitted on critic-only iterations and present on actor iterations, and
    /// stays silent during warm-up (`WD10(b)`).
    #[test]
    fn test_sac_update_event_omits_actor_loss_and_entropy_on_critic_only_steps() {
        use crate::test_support::{capture_update_events, metric_names};
        use burn::module::{Module, ModuleMapper, Param};

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = SacTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            policy_frequency: 2,
            replay_buffer_capacity: 64,
            ..SacTrainingConfig::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let mut env = ContinuousMaskEnv::new(PERIOD, EpisodeStatus::Terminated);
        let mut rng = StdRng::seed_from_u64(29);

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
            [
                "rl/alpha",
                "rl/critic_loss",
                "rl/q_mean",
                "rl/qf1_loss",
                "rl/qf2_loss",
            ],
            "critic-only SAC step must omit rl/actor_loss and rl/entropy"
        );
        assert_eq!(
            metric_names(&events[1]),
            [
                "rl/actor_loss",
                "rl/alpha",
                "rl/critic_loss",
                "rl/entropy",
                "rl/q_mean",
                "rl/qf1_loss",
                "rl/qf2_loss",
            ],
            "actor-update SAC step must include all seven rl/* statistics"
        );
        for event in &events {
            assert!(
                event.not_numbers.is_empty(),
                "all SAC update fields must be numeric, got {:?}",
                event.not_numbers
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "all SAC update metrics must be finite: {event:?}"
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
            assert!(outcome.is_some(), "SAC returns carried-forward outcome");
        });
        assert!(
            skipped.is_empty(),
            "fully skipped SAC learn_step must emit no rlevo::update event, got {skipped:?}"
        );
    }

    /// Pins SAC's multi-slot `Slot` invariant (#320): a borrow-region panic in
    /// `critic_1` leaves all three slots intact, and an optimizer-step panic in
    /// `critic_1` poisons `critic_1` alone while `critic_2` and `actor` stay
    /// unpoisoned and usable.
    #[test]
    fn test_sac_slot_borrow_region_and_twin_critic_disjointness() {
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
        let config = SacTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            policy_frequency: 2,
            autotune: false,
            replay_buffer_capacity: 16,
            ..Default::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, FaultyCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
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
            .expect("SAC must recover after borrow-region panic");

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
        let _ = agent.act(&obs, &mut rng);
    }

    /// Multi-row staging content test (#374) for SAC.
    #[test]
    fn test_sac_learn_step_stages_multi_row_obs_next_obs_and_actions_in_order() {
        use crate::test_support::SpyCritic;
        use rlevo_core::action::ContinuousAction;
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};

        let device = Device::flex();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let critic_1 = SpyCritic::new(&device, Arc::clone(&seen));
        let critic_2 = SpyCritic::new(&device, Arc::new(Mutex::new(Vec::new())));
        let config = SacTrainingConfig {
            batch_size: 4,
            learning_starts: 0,
            policy_frequency: 2,
            autotune: false,
            replay_buffer_capacity: 16,
            ..Default::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, SpyCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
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

    /// Pins SAC replay-buffer FIFO eviction at capacity, `can_learn` gating,
    /// and stochastic training vs deterministic evaluation via
    /// `set_training(false)` (#176).
    #[test]
    fn test_sac_orchestration_eviction_can_learn_and_eval_determinism() {
        use rlevo_core::action::ContinuousAction;

        let device = Device::flex();
        let config = SacTrainingConfig {
            replay_buffer_capacity: 4,
            batch_size: 4,
            learning_starts: 2,
            autotune: false,
            ..SacTrainingConfig::default()
        };
        let mut agent =
            SacAgent::<TinySacActor, MlpCritic, MaskObservation, MaskContinuousAction, 2>::new(
                TinySacActor::new(&device),
                tiny_critic(&device),
                tiny_critic(&device),
                config,
                device,
            )
            .expect("valid config");
        let obs = MaskObservation::new([0.2, -0.3]);
        let act = MaskContinuousAction::from_slice(&[0.1]);
        let mut rng = StdRng::seed_from_u64(17);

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
            "primed SAC agent must learn once buffer_len >= batch_size"
        );

        let train_samples: Vec<MaskContinuousAction> =
            (0..8).map(|_| agent.act(&obs, &mut rng)).collect();
        assert!(
            train_samples.iter().any(|&a| a != train_samples[0]),
            "training SAC act must sample stochastically across draws"
        );

        agent.set_training(false);
        let eval_first = agent.act(&obs, &mut rng);
        for _ in 0..8 {
            assert_eq!(
                agent.act(&obs, &mut rng),
                eval_first,
                "evaluating SAC agent must emit deterministic mean actions"
            );
        }
    }
}
