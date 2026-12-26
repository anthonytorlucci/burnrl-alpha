//! Quantile Regression DQN (QR-DQN) agent: actor, trainer, and replay buffer.
//!
//! The [`QrDqnAgent`] struct owns the policy network (returning raw quantile values), a frozen
//! target network, an Adam optimizer, a uniform replay buffer, and the `$\epsilon$`-greedy
//! exploration schedule shared with DQN. Action selection uses the mean-quantile Q-value
//! `$(1/N) \cdot \sum_i \theta_i(s, a)$`; the learning step computes target quantiles via a
//! one-step Bellman backup on the bootstrap action's quantile vector — no categorical projection —
//! and minimises the quantile Huber loss (see `crate::algorithms::qrdqn::quantile_loss`).

use rlevo_core::agent::{Agent, Transition};
use rlevo_core::fitness::{Metric, UPDATE_TARGET};
use std::marker::PhantomData;

use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::{Rng, RngExt};

use crate::algorithms::shared::{assert_batch_rank, row_len, upload_one, upload_rows};
use crate::replay::{DiscreteTransition, ReplayKind, ReplayStrategy, UniformReplayConfig};
use rlevo_core::action::DiscreteAction;
use rlevo_core::base::HostRow;
use rlevo_core::config::Validate;
use rlevo_core::environment::EpisodeStatus;

use crate::algorithms::dqn::dqn_model::DqnModel;
use crate::algorithms::dqn::exploration::EpsilonGreedy;
use crate::algorithms::qrdqn::qrdqn_config::QrDqnTrainingConfig;
use crate::algorithms::qrdqn::quantile_loss::quantile_huber_loss_per_sample;
use crate::algorithms::shared::{
    FiniteLossGuard, FiniteObsGuard, FiniteRewardGuard, Slot, UNIFORM_REPLAY_BETA,
    reduce_weighted_loss, rl_counter,
};
use crate::utils::{PolyakError, compute_target_quantiles, polyak_update};

/// Summary values returned by a single [`QrDqnAgent::learn_step`].
#[derive(Debug, Clone, Copy)]
pub struct LearnOutcome {
    /// Quantile Huber loss.
    pub loss: f32,
    /// Mean Q-value `$E[Z]$` (across actions and batch), for diagnostics.
    pub q_mean: f32,
    /// Batch-mean per-sample quantile spread (std of quantile values at
    /// the taken action).
    pub quantile_spread: f32,
}

/// Quantile Regression DQN agent.
///
/// # Const generics
///
/// - `BOR` — the rank of the batch of observations the model takes: the
///   observation's rank, `O::SHAPE.len()`, plus the batch axis. The
///   constructor asserts the relation when the crate is built (ADR 0101), so a
///   mismatch fails `cargo build` and `cargo test`; `cargo check` does not
///   report it.
///
/// # Field notes
///
/// - `policy_net` is held in a `Slot`, the newtype that owns a network across
///   Burn's by-value [`ModuleOptimizer::step`](burn::optim::ModuleOptimizer::step). Every
///   read goes through `Slot::get`, and the module leaves the field only for the
///   duration of the `step` call itself inside `Slot::step_with` — the forward
///   pass, loss, and `backward` all run on a borrow, so a panic in any of them
///   leaves the agent intact. The one exception is a panic *inside* `step`,
///   which poisons the slot permanently; that window is irreducible and is
///   documented on `Slot`.
/// - `target_net` is a [`valid`](burn::module::Module::valid) snapshot of the policy, on the
///   plain device, so computing bootstrap quantiles never builds an autodiff
///   graph.
///
/// # Panics
///
/// Methods that read the policy network or check its output width —
/// [`learn_step`](Self::learn_step), [`act_greedy_with`](Self::act_greedy_with),
/// [`inference_net`](Self::inference_net), and the greedy branch of
/// [`Agent::act`] — panic if the policy `Slot` was poisoned by a panic inside
/// an earlier optimizer step, or if the model's output shape disagrees with
/// `A::ACTION_COUNT` or [`QrDqnTrainingConfig::num_quantiles`]. See
/// [`learn_step`](Self::learn_step) and
/// [`act_greedy_with`](Self::act_greedy_with) for details.
pub struct QrDqnAgent<M, O, A, const BOR: usize>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    policy_net: Slot<M>,
    /// Plain-device snapshot of `policy_net`, refreshed after every applied
    /// gradient step. Serves greedy action selection and target Polyak updates
    /// without building an autodiff graph.
    policy_snapshot: M,
    target_net: M,
    /// Fixed quantile midpoint vector `[(i + 0.5) / N]` cached on `device` at
    /// construction so `learn_step` never rebuilds and re-uploads it per step.
    quantile_taus: Tensor<1>,
    optimizer: ModuleOptimizer,
    buffer: ReplayKind<DiscreteTransition<O>>,
    exploration: EpsilonGreedy,
    config: QrDqnTrainingConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where the target path runs.
    plain_device: Device,
    step: usize,
    /// Gradient (optimizer) updates attempted so far — the unit
    /// `config.target_update`'s cadence counts (ADR 0059). Advanced
    /// unconditionally, including on a non-finite-loss skip.
    gradient_updates: usize,
    /// Non-finite-loss guard for the quantile-Huber loss site (ADR 0056).
    /// Skips the update on every occurrence; the `warn!` escalates by decades —
    /// skips 1, 10, 100, … — each carrying the running total (ADR 0072,
    /// Decision 1), readable via [`Self::skipped_updates`].
    loss_guard: FiniteLossGuard,
    /// Non-finite-reward guard for the `remember` ingestion site (ADR 0065).
    /// Drops the transition on every occurrence; the `warn!` escalates
    /// by decades.
    reward_guard: FiniteRewardGuard,
    /// Non-finite-**observation** guard for the `remember` ingestion site (ADR
    /// 0067). Drops the transition on every occurrence — `obs` and
    /// `next_obs` are checked together, so one guard covers both rows. Distinct
    /// from `reward_guard`, and its counter is not a subset of that one: see
    /// [`dropped_observations`](Self::dropped_observations).
    obs_guard: FiniteObsGuard,
    /// Non-finite-observation guard for the three action-selection sites (ADR
    /// 0067, Decision 4). **Detect and report only**: it counts and warns, and
    /// the action is returned unchanged. See
    /// [`degenerate_action_selections`](Self::degenerate_action_selections).
    act_obs_guard: FiniteObsGuard,
    /// Reusable host buffer backing `remember`'s finiteness check.
    ///
    /// `remember` takes `&mut self`, so the ingestion path — the hot one, once
    /// per environment step — stages its rows into an owned buffer and settles
    /// to zero allocations. The three `act` sites take `&self` and cannot share
    /// it; see the comment in [`act_greedy`](Self::act_greedy).
    obs_scratch: Vec<f32>,
    _action: PhantomData<A>,
    /// Whether the [`Agent`] impl explores and learns (`true`, the state a
    /// new agent starts in) or acts greedily and learns nothing; see
    /// [`Agent::set_training`].
    training: bool,
}

impl<M, O, A, const BOR: usize> std::fmt::Debug for QrDqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QrDqnAgent")
            .field("step", &self.step)
            .field("gradient_updates", &self.gradient_updates)
            .field("buffer_len", &self.buffer.len())
            .field("epsilon", &self.exploration.value())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<M, O, A, const BOR: usize> QrDqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    /// Constructs a new agent from a pre-built policy network and config.
    ///
    /// The agent trains on `device` with autodiff on, and switches `policy_net`
    /// to training ([`Module::train`](burn::module::Module::train)), so a network
    /// built on a plain device trains as well. The target network is a
    /// [`valid`](burn::module::Module::valid) snapshot of the policy.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`](rlevo_core::config::ConfigError) if `config`
    /// fails [`QrDqnTrainingConfig::validate`](rlevo_core::config::Validate::validate).
    pub fn new(
        policy_net: M,
        config: QrDqnTrainingConfig,
        device: Device,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BOR>();
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let policy_net = policy_net.train();
        let policy_snapshot = policy_net.valid();
        let target_net = policy_snapshot.clone();
        let quantile_taus = config.quantile_taus(&device);
        let adam = config.optimizer.clone();
        let optimizer = match &config.clip_grad {
            Some(clip) => adam.with_grad_clipping(Some(clip.clone())).init(),
            None => adam.init(),
        };
        // `$\epsilon$`-greedy is reused verbatim from DQN.
        let exploration = EpsilonGreedy::new(
            config.epsilon_start,
            config.epsilon_end,
            config.epsilon_decay,
        );
        let buffer = match &config.prioritized_replay {
            None => ReplayKind::uniform_from_config(UniformReplayConfig {
                capacity: config.replay_buffer_capacity,
            })?,
            Some(per) => ReplayKind::prioritized(per.buffer_config(config.replay_buffer_capacity))?,
        };
        Ok(Self {
            training: true,
            policy_net: Slot::new(policy_net),
            policy_snapshot,
            target_net,
            quantile_taus,
            optimizer,
            buffer,
            exploration,
            config,
            device,
            plain_device,
            step: 0,
            gradient_updates: 0,
            loss_guard: FiniteLossGuard::new("qrdqn/loss"),
            reward_guard: FiniteRewardGuard::new("qrdqn/remember"),
            obs_guard: FiniteObsGuard::ingestion("qrdqn/remember"),
            act_obs_guard: FiniteObsGuard::act("qrdqn/act"),
            obs_scratch: Vec::new(),
            _action: PhantomData,
        })
    }

    /// Current exploration rate (`$\epsilon$`).
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        self.exploration.value()
    }

    /// Number of transitions currently stored.
    #[must_use]
    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    /// Global **environment** step count.
    #[must_use]
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of gradient (optimizer) updates attempted so far.
    ///
    /// This is the counter [`QrDqnTrainingConfig::target_update`]'s cadence is
    /// read against (ADR 0059), and it is *not* [`step`](Self::step) — the two
    /// differ by `train_frequency` and by the `learning_starts` warm-up. It
    /// advances once per [`learn_step`] that gets as far as computing a loss,
    /// **including** one the non-finite-loss guard then skips (ADR 0056,
    /// Decision 3): counting only applied updates would make the target cadence
    /// a function of run health, stretching it exactly when a run is diverging.
    ///
    /// Because it counts *attempts*, it is an upper bound on the updates that
    /// actually reached the optimizer:
    /// [`skipped_updates`](Self::skipped_updates) counts the subset that did
    /// not, so `applied = gradient_updates() - skipped_updates()`.
    ///
    /// [`QrDqnTrainingConfig::target_update`]: crate::algorithms::qrdqn::qrdqn_config::QrDqnTrainingConfig::target_update
    /// [`learn_step`]: Self::learn_step
    #[must_use]
    pub fn gradient_updates(&self) -> usize {
        self.gradient_updates
    }

    /// Number of gradient updates skipped because their loss was non-finite.
    ///
    /// QR-DQN has a single loss site (the quantile-Huber loss), so this
    /// per-site count *is* the agent's aggregate contribution to the canonical
    /// `skipped_updates` metric (ADR 0072, Decision 2). A non-zero count means
    /// those attempted updates never reached `backward()` or the optimizer step:
    /// the guard kept the poison out of the weights (ADR 0056, Decision 3), and
    /// what the run lost instead is throughput. Watch it to size that loss —
    /// one skip in a long run is a blip; a steadily rising count means the
    /// run's nominal step budget bought materially less learning than it
    /// appears to have.
    ///
    /// # Relationship to [`gradient_updates`](Self::gradient_updates)
    ///
    /// [`gradient_updates`](Self::gradient_updates) counts **attempts** and
    /// advances unconditionally, *including* on a skip (ADR 0059, Decision 4).
    /// This counter is the skipped **subset** of those attempts (ADR 0056, ADR
    /// 0072), so the two compose exactly:
    ///
    /// ```text
    /// applied = gradient_updates() - skipped_updates()
    /// ```
    ///
    /// # Not a drop count
    ///
    /// Distinct from [`dropped_observations`](Self::dropped_observations) and
    /// [`dropped_transitions`](Self::dropped_transitions): a *drop* is data that
    /// never entered the replay buffer, so it can never be learned from at all.
    /// A *skip* is an update that was computed from admitted data and then never
    /// reached the optimizer. The two can move independently — a clean buffer
    /// still skips when the network itself diverges.
    #[must_use]
    pub const fn skipped_updates(&self) -> u64 {
        self.loss_guard.skipped()
    }

    /// Read-only view of the target network.
    ///
    /// The observation seam for the target-update rule: with it, a caller — or a test — can check
    /// *that* a target update fired on the expected gradient update and moved the weights by the
    /// expected `$\tau$`. The double-update defect survived its own test suite precisely because no
    /// such seam existed, so every assertion had to be made through Q-values, which are a lossy
    /// function of the weights.
    ///
    /// `pub`, and a shared borrow rather than a clone: `M` is the
    /// caller's own network type, so this hands back nothing the caller did not
    /// supply, and `&` cannot perturb agent state.
    #[must_use]
    pub fn target_net(&self) -> &M {
        &self.target_net
    }

    fn policy(&self) -> &M {
        self.policy_net.get()
    }

    /// `$\epsilon$`-greedy action selection using the mean-quantile Q-value of the predicted return
    /// distribution.
    ///
    /// # Non-finite observations
    ///
    /// Counted and warned about, never substituted — see
    /// [`act_greedy`](Self::act_greedy) for the full reasoning and
    /// [`degenerate_action_selections`](Self::degenerate_action_selections) for
    /// the counter.
    ///
    /// # Panics
    ///
    /// Panics on the greedy branch if the policy network was lost to a panic
    /// inside an earlier optimizer step; an exploring call returns a random
    /// action without reading the network. Such an agent is poisoned and must
    /// be rebuilt — see [`Slot`].
    fn explore(&self, obs: &O, rng: &mut (impl Rng + ?Sized)) -> A {
        if self.exploration.should_explore(rng) {
            // Guarded here rather than once at the top of the function: the
            // greedy path below delegates to `act_greedy`, which guards itself,
            // so a top-of-function check would count that branch twice. The
            // explore branch never reaches `act_greedy`, and it still needs
            // counting — the returned action does not come from the network, but
            // the step is just as unattributable, because the *next* observation
            // it produces comes from an environment already emitting NaN.
            let mut scratch = Vec::new();
            self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
            return A::from_index(rng.random_range(0..A::ACTION_COUNT));
        }
        self.act_greedy(obs)
    }

    /// Greedy (deterministic) action selection — the argmax over mean-quantile
    /// Q-values of the predicted return distribution.
    ///
    /// Unlike [`act`](Self::act) this never explores, so it is the policy to use for evaluation: it
    /// reflects what the network has learned without the `$\epsilon$`-greedy exploration noise that
    /// floors at `epsilon_end`.
    ///
    /// # Non-finite observations
    ///
    /// A `NaN`/`$\pm\infty$` observation is **counted and warned about; the action is returned
    /// unchanged** (ADR 0067, Decision 4). Do not "improve" this into a substitution or a fallback
    /// action, and do not delete the check as redundant — it is the *only* thing in the system that
    /// can observe this failure:
    ///
    /// 1. The poisoned observation still yields an in-domain action. On Burn
    ///    0.22 a `NaN` propagates through the network on every backend
    ///    measured (Flex and wgpu/Metal), and `argmax` over a row holding a
    ///    `NaN` returns the index of the *first* `NaN` (`[1, NaN, 3, 2] -> 1`;
    ///    an all-`NaN` row gives `0`). `from_index` accepts it, and nothing
    ///    reads the Q row, so an action check cannot fire.
    /// 2. On a backend whose `relu` maps `NaN` to `0.0`, as Burn 0.21's Flex
    ///    did, a ReLU-fronted network erases a **fully** non-finite observation
    ///    instead: measured on DQN under 0.21, the one-NaN and all-NaN Q rows
    ///    were bit-identical and bias-only, with no `NaN` anywhere for
    ///    `FiniteLossGuard` or a Q-value check to see. (0.21's wgpu returned
    ///    the finite max's index from a partly-`NaN` row, so the failure was
    ///    then CPU-only.)
    ///
    /// The `argmax` behaviour itself is deliberately **not**
    /// fixed here; this guard only makes it attributable.
    ///
    /// # Panics
    ///
    /// Panics if the policy network was lost to a panic inside an earlier
    /// optimizer step. Such an agent is poisoned and must be rebuilt — see
    /// [`Slot`].
    fn act_greedy(&self, obs: &O) -> A {
        let _ = self.policy();
        self.act_greedy_with(&self.policy_snapshot, obs)
    }

    /// Snapshots the policy network without autodiff ([`valid`](burn::module::Module::valid)).
    ///
    /// Returns a frozen inference handle for use with
    /// [`act_greedy_with`](Self::act_greedy_with). Snapshot once after
    /// training, then reuse across many steps — the snapshot goes stale if the
    /// policy is updated again.
    ///
    /// # Panics
    ///
    /// Panics if the policy network was lost to a panic inside an earlier
    /// optimizer step. Such an agent is poisoned and must be rebuilt — see
    /// `Slot`.
    #[must_use]
    pub fn inference_net(&self) -> M {
        let _ = self.policy();
        self.policy_snapshot.clone()
    }

    /// Greedy action selection against a pre-snapshotted plain-device network.
    ///
    /// Equivalent to `act_greedy`, evaluated against a caller-held frozen
    /// snapshot from [`inference_net`](Self::inference_net). `act_greedy`
    /// itself also runs on the plain device via the agent's cached snapshot
    /// (ADR 0117).
    ///
    /// # Non-finite observations
    ///
    /// Counted and warned about, never substituted — see
    /// `act_greedy`.
    ///
    /// # Panics
    ///
    /// Panics if `net`'s output is not `(1, A::ACTION_COUNT, num_quantiles)`.
    /// The message names both counts.
    // Action indices only. `assert_output_shape` guarantees `quantiles` has
    // `A::ACTION_COUNT` action rows, so `argmax` yields a non-negative index
    // below `A::ACTION_COUNT` and the i64 -> usize narrowing can neither wrap
    // nor lose a sign. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    #[must_use]
    pub fn act_greedy_with(&self, net: &M, obs: &O) -> A {
        // Function-local scratch for the same `&self` / `Sync` reason as
        // `act_greedy`; same per-call allocation cost, same zero cost for the
        // integer-backed observation types.
        let mut scratch = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        let quantiles: Tensor<3> = net.forward(batched); // (1, A, N)
        self.assert_output_shape(&quantiles);
        let q: Tensor<2> = quantiles.mean_dim(2).squeeze_dim::<2>(2); // (1, A)
        let idx = q.argmax(1).into_scalar::<i64>();
        A::from_index(idx as usize)
    }

    /// Checks a network output's action and quantile axes against
    /// `A::ACTION_COUNT` and `QrDqnTrainingConfig::num_quantiles`.
    ///
    /// # Panics
    ///
    /// Panics if `quantiles` is not `(batch, A::ACTION_COUNT, num_quantiles)`.
    fn assert_output_shape(&self, quantiles: &Tensor<3>) {
        let [_, model_actions, model_quantiles] = quantiles.dims();
        assert!(
            model_actions == A::ACTION_COUNT,
            "QrDqnAgent: the model outputs {model_actions} actions, but \
             A::ACTION_COUNT is {}; build the model with the action type's count",
            A::ACTION_COUNT,
        );
        let num_quantiles = self.config.num_quantiles;
        assert!(
            model_quantiles == num_quantiles,
            "QrDqnAgent: the model outputs {model_quantiles} quantiles per action, but \
             QrDqnTrainingConfig::num_quantiles is {num_quantiles}; build the model with the \
             config's quantile count"
        );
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
    /// A non-finite **observation** — a `NaN` or `$\pm\infty$` anywhere in the host row of *either*
    /// `obs` or `next_obs` — is discarded on the same terms, and counted separately by
    /// [`dropped_observations`](Self::dropped_observations) (ADR 0067).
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
        // Ordering is load-bearing and is documented on both counters: the
        // reward guard runs first and returns early, so a transition that is
        // bad in both ways increments `dropped_transitions` only.
        let rows_finite = obs.row_is_finite(&mut self.obs_scratch)
            && next_obs.row_is_finite(&mut self.obs_scratch);
        if !self.obs_guard.admit(rows_finite) {
            return;
        }
        self.buffer.push(DiscreteTransition {
            obs,
            action: action.to_index(),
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
    /// # Relationship to [`dropped_observations`](Self::dropped_observations)
    ///
    /// The two counters are disjoint, and **neither is the total** on its own.
    /// The reward check runs *first* in [`remember`](Self::remember) and returns
    /// early, so a transition carrying both a non-finite reward and a non-finite
    /// observation increments only this counter. Every dropped transition
    /// increments exactly one of the two, so their sum is the total — but they
    /// will legitimately disagree, and neither can be read as the other's
    /// superset (the Consequences section of ADR 0067).
    #[must_use]
    pub const fn dropped_transitions(&self) -> u64 {
        self.reward_guard.dropped()
    }

    /// Number of transitions [`remember`](Self::remember) discarded because
    /// `obs` or `next_obs` carried a non-finite value.
    ///
    /// A non-zero count means those environment steps **never entered the
    /// replay buffer** and can never be sampled. Watch it to detect a
    /// misbehaving environment — a `NaN` observation is the signature of an
    /// exploding physics/dynamics term or a division by zero in the state
    /// update, which is precisely the failure mode of the rapier/box2d family.
    /// Under prioritized replay the drop is worth more than it looks: a poisoned
    /// row that *did* enter would yield a `NaN` TD error, have its priority
    /// writeback rejected, and stay pinned at the running maximum forever — so
    /// it would be resampled more often than average and never decay.
    ///
    /// Not test-gated: [`remember`](Self::remember) is public API driven from
    /// outside this crate (integration tests, benches, hand-rolled training
    /// loops), so a caller needs a programmatic way to discover that its data
    /// was dropped rather than having to scrape log output.
    ///
    /// # Relationship to [`dropped_transitions`](Self::dropped_transitions)
    ///
    /// See that accessor: the reward guard runs first and returns early, so a
    /// transition that is bad in *both* ways is counted there and **not** here.
    /// The two counters will disagree; that is by design, not a defect.
    #[must_use]
    pub fn dropped_observations(&self) -> u64 {
        self.obs_guard.count()
    }

    /// Number of action selections made from a non-finite observation.
    ///
    /// The counterpart to [`dropped_observations`](Self::dropped_observations)
    /// on the [`act`](Self::act) / `act_greedy` /
    /// [`act_greedy_with`](Self::act_greedy_with) path, and **not** a drop
    /// count: per ADR 0067, Decision 4, the action was computed, returned to the
    /// caller, and left unchanged. Substituting a plausible in-domain action
    /// would be the same class of failure this counter exists to surface.
    ///
    /// A non-zero count means every affected step is *unattributable*: on the
    /// CPU backend the network silently erased the observation and returned a
    /// finite, valid-looking action anyway (see
    /// `act_greedy`). Discard the affected episode's return
    /// rather than trusting it, and fix the observation source.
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

    /// Decays `$\epsilon$` by one step.
    fn decay_exploration(&mut self) {
        self.exploration.decay();
    }

    /// Returns `true` when the agent has enough transitions to run a learn step.
    fn can_learn(&self) -> bool {
        self.buffer.len() >= self.config.batch_size && self.step >= self.config.learning_starts
    }

    /// Returns `true` when the agent's internal clock matches
    /// `config.train_frequency`.
    fn should_train(&self) -> bool {
        self.config.train_frequency > 0 && self.step.is_multiple_of(self.config.train_frequency)
    }

    /// Runs one learning step: samples a batch uniformly, computes target
    /// quantiles via a one-step Bellman backup, and minimises the quantile
    /// Huber loss against the policy's predicted quantiles.
    ///
    /// The target network is updated here and nowhere else: once the loss is
    /// computed, [`gradient_updates`](Self::gradient_updates) advances and the
    /// cadence in `QrDqnTrainingConfig::target_update` decides whether this
    /// update moves the target (ADR 0058 / 0059).
    ///
    /// Returns `None` when `can_learn` is false (buffer too small or fewer than
    /// `learning_starts` steps taken), and also when the computed loss is non-finite
    /// (NaN/`$\pm$`Inf): in that case the backward pass, optimizer step, target update, and PER
    /// writeback are all skipped (ADR
    /// 0056) and [`skipped_updates`](Self::skipped_updates) advances, so
    /// the caller keeps its last healthy reported metrics rather than folding a
    /// NaN into them. The accompanying `warn!` fires on a decade schedule —
    /// skips 1, 10, 100, … — each line carrying the running total (ADR 0072,
    /// Decision 1), so a run discarding 1% of its updates is distinguishable
    /// from one discarding 40%. The
    /// gradient-update counter advances even then, so the target cadence does
    /// not drift on a diverging run. Returns
    /// [`Some(LearnOutcome)`](LearnOutcome) with the loss and diagnostic values
    /// after a successful gradient update.
    ///
    /// # Panics
    ///
    /// Panics if the agent was poisoned by a panic *inside* a previous
    /// optimizer step — the one window in which the network is out of its
    /// `Slot`. Such an agent cannot be recovered and must be rebuilt; see
    /// `Slot` for why. The forward pass, the loss, and `backward` all run
    /// against a borrow of the network, so a panic in any of them (a shape
    /// mismatch, a device error, a failed host read) leaves the agent fully
    /// usable.
    ///
    /// Panics if the model's output is not
    /// `(batch, A::ACTION_COUNT, num_quantiles)` for the action type's count
    /// and the config's `num_quantiles`. The message names both counts.
    ///
    /// # Errors
    ///
    /// Returns a [`PolyakError`] if the target soft-update finds a
    /// parameter-topology mismatch between the policy and target networks (see
    /// `polyak_update`). Every in-tree target is
    /// cloned from its policy, so this cannot occur for agents built normally.
    // The body is one linear pipeline — sample, forward, loss, backward,
    // optimizer step, priority writeback, metrics — with a borrow structure
    // around the module slot that the inline comments below depend on. Splitting
    // it into helpers to satisfy the line count would thread that borrow through
    // signatures without making the sequence easier to follow.
    #[allow(clippy::too_many_lines)]
    // Config knobs are stored as f64 for ergonomics; every tensor in this crate is
    // f32. This is the intended narrowing point, and the values are hyperparameters
    // (rates, discounts, epsilons) where f32 has far more precision than the
    // schedules that produce them.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn learn_step(
        &mut self,
        rng: &mut (impl Rng + ?Sized),
    ) -> Result<Option<LearnOutcome>, PolyakError> {
        if !self.can_learn() {
            return Ok(None);
        }
        let batch_size = self.config.batch_size;
        let num_quantiles = self.config.num_quantiles;

        // `$\beta$` is only consulted by prioritized replay; uniform ignores it.
        let beta = self
            .config
            .prioritized_replay
            .as_ref()
            .map_or(UNIFORM_REPLAY_BETA, |per| per.beta(self.step));
        // `can_learn()` above already established `buffer.len() >= batch_size`,
        // so the only variant `sample` can return here is unreachable; treat it
        // as a skipped step for safety.
        let Ok(batch) = self.buffer.sample(batch_size, beta, rng) else {
            return Ok(None);
        };

        let numel_per_obs: usize = row_len::<O>();

        let mut obs_flat: Vec<f32> = Vec::with_capacity(batch_size * numel_per_obs);
        let mut next_flat: Vec<f32> = Vec::with_capacity(batch_size * numel_per_obs);
        let mut action_idxs: Vec<i64> = Vec::with_capacity(batch_size);
        let mut rewards: Vec<f32> = Vec::with_capacity(batch_size);
        let mut terminated: Vec<f32> = Vec::with_capacity(batch_size);

        for &id in batch.ids() {
            let t = self.buffer.get(id).expect("a freshly sampled id is live");
            // Stage host-side: `to_tensor` would upload each row only to read it
            // straight back -- one wgpu sync point per row, no op in between.
            t.obs.write_host_row(&mut obs_flat);
            t.next_obs.write_host_row(&mut next_flat);
            action_idxs.push(t.action as i64);
            rewards.push(t.reward);
            terminated.push(f32::from(t.status.is_terminated()));
        }

        let device = self.device.clone();
        let plain = self.plain_device.clone();
        let obs_tensor: Tensor<BOR> = upload_rows::<O, BOR>(obs_flat, batch_size, &device);
        let next_tensor_inner: Tensor<BOR> = upload_rows::<O, BOR>(next_flat, batch_size, &plain);

        let action_tensor_1: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(action_idxs, vec![batch_size]), &device);

        let rewards_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(rewards, vec![batch_size]), &plain);
        let terminated_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(terminated, vec![batch_size]), &plain);

        // --- Target quantiles (plain device, no autodiff) ---
        let next_quantiles_all: Tensor<3> = self.target_net.forward(next_tensor_inner); // (B, A, N)
        self.assert_output_shape(&next_quantiles_all);

        // Pick bootstrap action a* = argmax_a mean_i `$\theta$`_target(s', a)_i.
        let q_next: Tensor<2> = next_quantiles_all.clone().mean_dim(2).squeeze_dim::<2>(2); // (B, A)
        let a_star_2: Tensor<2, Int> = q_next.argmax(1); // (B, 1)
        let a_star_3: Tensor<3, Int> = a_star_2.unsqueeze_dim::<3>(2).repeat_dim(2, num_quantiles); // (B, 1, N)
        let next_quantiles_chosen: Tensor<2> =
            next_quantiles_all.gather(1, a_star_3).squeeze_dim::<2>(1); // (B, N)

        // Bellman backup (no projection): T `$\theta$`_j = r + `$\gamma$` `$\cdot$`
        // `$\theta$`_target_j on a non-terminal transition, and T `$\theta$`_j = r on a terminal
        // one — the bootstrap is *masked away* there, not scaled by `$(1 - \text{terminated})$`.
        // Scaling would let a non-finite target-network quantile survive the terminal transition,
        // since `$\text{NaN} \cdot 0.0 = \text{NaN}$`.
        let rewards_bn: Tensor<2> = rewards_inner.unsqueeze_dim::<2>(1); // (B, 1)
        let terminated_bn: Tensor<2> = terminated_inner.unsqueeze_dim::<2>(1); // (B, 1)
        let gamma = self.config.gamma as f32;
        let target_inner: Tensor<2> =
            compute_target_quantiles(rewards_bn, next_quantiles_chosen, terminated_bn, gamma);

        // --- Policy forward (autodiff) ---
        //
        // Everything from here to `step_with` runs against a borrow of the
        // network, so a panic in the forward pass, the loss, or `backward`
        // leaves `policy_net` populated and the agent usable.
        let quantiles: Tensor<3> = self.policy().forward(obs_tensor); // (B, A, N)
        self.assert_output_shape(&quantiles);

        // Diagnostic: mean Q-value across actions and batch on plain_device
        // (off the autodiff tape).
        let q_all: Tensor<2> = quantiles.clone().inner().mean_dim(2).squeeze_dim::<2>(2); // (B, A)
        let q_mean = q_all.mean().into_scalar::<f32>();

        // Gather the quantile vector for the taken action → (B, N).
        let action_idx_3d: Tensor<3, Int> = action_tensor_1
            .unsqueeze_dim::<2>(1)
            .unsqueeze_dim::<3>(2)
            .repeat_dim(2, num_quantiles); // (B, 1, N)
        let pred_quantiles: Tensor<2> = quantiles.gather(1, action_idx_3d).squeeze_dim::<2>(1);

        // Spread diagnostic: batch-mean std of pred_quantiles along the quantile axis,
        // computed on plain_device so it builds no autodiff graph. Low spread `$\Rightarrow$`
        // distribution collapse.
        let pred_inner: Tensor<2> = pred_quantiles.clone().inner();
        let pred_mean: Tensor<2> = pred_inner.clone().mean_dim(1); // (B, 1)
        let centered: Tensor<2> = pred_inner - pred_mean;
        let variance: Tensor<1> = centered.powi_scalar(2).mean_dim(1).squeeze_dim::<1>(1); // (B,)
        let spread_value = variance.sqrt().mean().into_scalar::<f32>();

        // Move the target quantile vector to the training device.
        let target_autodiff: Tensor<2> = target_inner.to_device(&device);

        // Per-sample `[batch]` quantile Huber loss, scaled by importance weights
        // before the mean (ADR 0050, Decision 14). Kept for the priority writeback below.
        let per_sample_qh = quantile_huber_loss_per_sample(
            &pred_quantiles,
            &target_autodiff,
            &self.quantile_taus,
            self.config.kappa,
        );
        let per_qh_inner = self
            .buffer
            .is_prioritized()
            .then(|| per_sample_qh.clone().inner());
        let loss_tensor = reduce_weighted_loss(per_sample_qh, &batch, &device);
        let loss_value = loss_tensor.clone().inner().into_scalar::<f32>();

        // An optimizer step is now attempted, so the cadence counter advances —
        // unconditionally, BEFORE the non-finite-loss guard below (ADR 0059,
        // Decision 4, matching SAC/DDPG/TD3). Counting only *applied* updates
        // would make the target-update rhythm a function of run health: a
        // diverging run emitting non-finite losses would advance the cadence
        // more slowly exactly when stability matters most.
        self.gradient_updates += 1;

        // ADR 0056: `loss_value` is already host-resident, so the
        // finiteness check costs no extra sync. A non-finite loss skips
        // `backward()`, the optimizer step, the target soft-update, and the PER
        // writeback (Burn would otherwise fold NaN into the weights silently),
        // and returns `None` — the caller keeps its last healthy reported
        // metrics rather than advancing them with a NaN, and never counts this
        // as an applied update. The `warn!` is the surfacing mechanism.
        if !self.loss_guard.check(loss_value) {
            return Ok(None);
        }

        let grads = loss_tensor.backward();
        // `from_grads` takes `&M` and returns an owned, lifetime-free value, so
        // NLL ends the borrow here — the only window in which the module is out
        // of the slot is the `ModuleOptimizer::step` call inside `step_with`.
        let grads = GradientsParams::from_grads(grads, self.policy());
        self.policy_net
            .step_with(&mut self.optimizer, self.config.learning_rate, grads);
        self.policy_snapshot = self.policy().valid();

        // One target-update mechanism, gated on gradient updates (ADR 0058 / 0059). `fires_at`
        // yields the `$\tau$` to apply on this update, or `None`. A hard copy is the degenerate
        // `$\tau$` = 1.0, not a separate path.
        if let Some(tau) = self.config.target_update.fires_at(self.gradient_updates) {
            // Clone rather than move out: `polyak_update` consumes `target` by
            // value, so on `Err` the `?` returns before this reassignment and
            // the field keeps its prior weights — no silent hard-sync (the
            // invariant now holds via early return, and equally for a panic).
            self.target_net = polyak_update(&self.policy_snapshot, self.target_net.clone(), tau)?;
        }

        // PER priority writeback (Schaul Alg. 1 lines 11-12): the QR-DQN priority
        // signal is the per-sample quantile Huber loss magnitude. This
        // combination is UNCITED — Dabney et al. (2018) explicitly compare the
        // pure C51/QR-DQN "without these additions"; it is an extrapolation by
        // analogy from Rainbow's "prioritize by what the algorithm is minimizing"
        // principle, documented as such on `QrDqnTrainingConfig::prioritized_replay`,
        // and is not a literature result. A no-op for uniform replay.
        if let Some(per_qh) = per_qh_inner {
            let qh_host: Vec<f32> = per_qh
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("finite quantile-Huber priorities read to host");
            if let Err(err) = self
                .buffer
                .update_priorities_from_td_errors(batch.ids(), &qh_host)
            {
                tracing::warn!(
                    ?err,
                    "skipping PER priority writeback: non-finite quantile loss (diverging network)"
                );
            }
        }

        let outcome = LearnOutcome {
            loss: loss_value,
            q_mean,
            quantile_spread: spread_value,
        };
        self.log_update(&outcome);
        Ok(Some(outcome))
    }

    /// Emits the per-update training statistics on the update-rate target
    /// ([`UPDATE_TARGET`]): every field but `step` is a metric under `rl/`.
    ///
    /// None of [`emit_metrics`](Agent::emit_metrics)'s counters are repeated
    /// here.
    fn log_update(&self, outcome: &LearnOutcome) {
        let q_mean = outcome.q_mean.is_finite().then_some(outcome.q_mean);
        let quantile_spread = outcome
            .quantile_spread
            .is_finite()
            .then_some(outcome.quantile_spread);
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/loss" = outcome.loss,
            "rl/q_mean" = q_mean,
            "rl/quantile_spread" = quantile_spread,
            "rl/epsilon" = self.epsilon(),
            "qrdqn update",
        );
    }
}

/// Driven through [`Agent`], the agent explores `$\epsilon$`-greedily and
/// learns while training, and acts greedily otherwise.
///
/// Each step [`on_transition`](Agent::on_transition) stores the transition,
/// advances the step counter, takes a learning step when
/// `should_train` says so, and decays `$\epsilon$`. While
/// evaluating it does nothing.
///
/// [`emit_metrics`](Agent::emit_metrics) reports six [`Metric::Counter`]s,
/// each a total since the agent was built, under `rl/`: `rl/env_steps`
/// ([`step`](QrDqnAgent::step)), then `rl/gradient_updates`,
/// `rl/skipped_updates`, `rl/dropped_transitions`,
/// `rl/dropped_observations` and `rl/degenerate_action_selections`, each
/// what the accessor of that name returns.
impl<M, O, A, const BOR: usize> Agent<O, A> for QrDqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    fn act(&mut self, obs: &O, rng: &mut dyn Rng) -> A {
        if self.training {
            self.explore(obs, rng)
        } else {
            self.act_greedy(obs)
        }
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
        if self.should_train() {
            self.learn_step(rng)
                .expect("a target network cloned from its policy shares its parameter ids");
        }
        self.decay_exploration();
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    fn emit_metrics(&self) -> Vec<Metric> {
        vec![
            rl_counter("env_steps", self.step() as u64),
            rl_counter("gradient_updates", self.gradient_updates() as u64),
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
    use crate::algorithms::shared::{param_values, params_are_plain, params_train};
    use rlevo_core::config::ConstraintKind;

    use burn::module::{Module, ModuleMapper, Param};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use rlevo_environments::classic::cartpole::{CartPoleAction, CartPoleObservation};

    use crate::replay::PrioritizedReplaySettings;
    use crate::target::TargetUpdate;

    const TEST_OBS_FEATURES: usize = 4; // CartPoleObservation is [4].
    const TEST_ACTIONS: usize = 2;
    const TEST_QUANTILES: usize = 4;

    /// Minimal QR-DQN network: one weight matrix, no RNG.
    ///
    /// Every parameter is built from explicit [`TensorData`] rather than a
    /// random init, so the target-cadence tests below observe weight movement
    /// that is entirely attributable to the gradient and Polyak steps — no
    /// backend RNG in the picture.
    #[derive(Module, Debug)]
    struct TestQrDqnNet {
        w: Param<Tensor<2>>,
    }

    impl TestQrDqnNet {
        fn new(fill: f32, device: &Device) -> Self {
            let cols = TEST_ACTIONS * TEST_QUANTILES;
            let data = vec![fill; TEST_OBS_FEATURES * cols];
            let w: Tensor<2> =
                Tensor::from_data(TensorData::new(data, vec![TEST_OBS_FEATURES, cols]), device);
            Self {
                w: Param::from_tensor(w),
            }
        }

        fn forward_impl(&self, observations: Tensor<2>) -> Tensor<3> {
            let [batch_size, _] = observations.dims();
            observations
                .matmul(self.w.val())
                .reshape([batch_size, TEST_ACTIONS, TEST_QUANTILES])
        }
    }

    impl DqnModel<2, 3> for TestQrDqnNet {
        fn forward(&self, observations: Tensor<2>) -> Tensor<3> {
            self.forward_impl(observations)
        }
    }

    type TestAgent = QrDqnAgent<TestQrDqnNet, CartPoleObservation, CartPoleAction, 2>;

    /// Reads a network's single parameter matrix back to the host.
    fn weights_of(net: &TestQrDqnNet) -> Vec<f32> {
        net.w
            .val()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a parameter this test just built")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(
            a.len(),
            b.len(),
            "parameter vectors must be the same length"
        );
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    /// A `CartPole` observation with all four features set to `v`.
    fn obs(v: f32) -> CartPoleObservation {
        CartPoleObservation {
            cart_pos: v,
            cart_vel: v,
            pole_angle: v,
            pole_ang_vel: v,
        }
    }

    /// Builds a uniform-replay agent primed with four transitions and
    /// `learning_starts = 0`, so each `learn_step` runs immediately. `rule` is
    /// the target-update rule under test; the target network is
    /// `policy.valid()` (built by `QrDqnAgent::new`), so its `ParamId`s match
    /// the policy's and `polyak_update` can pair them.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn primed_agent(rule: TargetUpdate) -> TestAgent {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            target_update: rule,
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.01,
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let policy: TestQrDqnNet = TestQrDqnNet::new(0.1, &device);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        for i in 0..4 {
            let x = i as f32;
            let action = if i % 2 == 0 {
                CartPoleAction::Left
            } else {
                CartPoleAction::Right
            };
            agent.remember(obs(x), &action, 1.0, obs(x + 1.0), EpisodeStatus::Running);
        }
        agent
    }

    #[test]
    #[should_panic(
        expected = "the model outputs 4 quantiles per action, but QrDqnTrainingConfig::num_quantiles is 7"
    )]
    #[allow(clippy::cast_precision_loss)]
    fn test_qrdqn_learn_step_names_a_model_and_config_quantile_mismatch() {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            num_quantiles: TEST_QUANTILES + 3,
            ..Default::default()
        };
        let policy: TestQrDqnNet = TestQrDqnNet::new(0.1, &device);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        for i in 0..4 {
            let x = i as f32;
            agent.remember(
                obs(x),
                &CartPoleAction::Left,
                1.0,
                obs(x + 1.0),
                EpisodeStatus::Running,
            );
        }
        let _ = agent.learn_step(&mut StdRng::seed_from_u64(7));
    }

    /// Builds a prioritized-replay agent primed with four transitions and
    /// `learning_starts = 0`, so a single `learn_step` runs the quantile-Huber
    /// priority writeback.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn primed_prioritized_agent() -> TestAgent {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            target_update: TargetUpdate::polyak(0.005, 1),
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.01,
            num_quantiles: TEST_QUANTILES,
            prioritized_replay: Some(PrioritizedReplaySettings {
                beta_anneal_steps: 100,
                ..PrioritizedReplaySettings::default()
            }),
            ..Default::default()
        };
        let policy: TestQrDqnNet = TestQrDqnNet::new(0.1, &device);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        for i in 0..4 {
            let x = i as f32;
            let action = if i % 2 == 0 {
                CartPoleAction::Left
            } else {
                CartPoleAction::Right
            };
            agent.remember(obs(x), &action, 1.0, obs(x + 1.0), EpisodeStatus::Running);
        }
        agent
    }

    #[test]
    fn test_qrdqn_agent_defaults_to_uniform_replay() {
        let agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        assert!(
            !agent.buffer.is_prioritized(),
            "the default config must keep uniform replay (PER is opt-in)"
        );
    }

    /// The quantile-Huber priority feedback edge (an uncited extrapolation, see
    /// the config rustdoc): a learn step rewrites the sampled transitions'
    /// priorities off the running-max seed, moving the total mass.
    #[test]
    fn test_qrdqn_agent_priority_writeback_runs_after_learn_step() {
        let mut agent = primed_prioritized_agent();
        assert!(
            agent.buffer.is_prioritized(),
            "the opt-in config must select prioritized replay"
        );
        let before = agent
            .buffer
            .as_prioritized()
            .expect("prioritized")
            .total_priority();
        let mut rng = StdRng::seed_from_u64(7);
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("primed agent with learning_starts = 0 learns");
        let after = agent
            .buffer
            .as_prioritized()
            .expect("prioritized")
            .total_priority();
        assert!(
            (after - before).abs() > 1e-9,
            "the quantile-Huber priority writeback must change the sampling mass: {before} -> {after}"
        );
    }

    // -------- Bellman target reaches the loss --------
    //
    // `learn_step` hands `(rewards, next_quantiles, terminated, gamma)` to
    // `compute_target_quantiles`, and `rewards` and `terminated` are both
    // `(B, 1)` `f32` tensors — the compiler cannot tell them apart. Nothing else
    // in this suite asserts a numeric target or loss, so a swap of those two
    // arguments used to pass every QR-DQN test. The fixture below makes the
    // target value fully hand-computable and pins it through `LearnOutcome.loss`.

    /// Weight fill for the target-arithmetic fixture.
    ///
    /// `TestQrDqnNet` computes `$\text{obs} \cdot W$` with every element of `W` equal to this fill,
    /// and `obs(x)` is four copies of `x`, so every one of the network's `$A \times N$` outputs is
    /// exactly `$4 \cdot x \cdot \text{fill}$` — `x` for `fill = 0.25`. Both action heads therefore
    /// carry the same quantile vector, so the bootstrap `argmax` and the taken action cannot change
    /// the arithmetic.
    const BELLMAN_FILL: f32 = 0.25;
    /// Reward on the fixture's single transition.
    ///
    /// Deliberately neither `0.0` nor `1.0`: those are the only two values the
    /// terminated column ever holds, so a reward/terminated swap at the call
    /// site would be numerically invisible if the reward were one of them.
    const BELLMAN_REWARD: f32 = 3.0;
    /// Discount for the fixture. Dyadic, so `$\gamma \cdot \theta$` is exact in `f32` and the
    /// `f64` config knob round-trips without rounding.
    const BELLMAN_GAMMA: f32 = 0.5;
    /// `$\sum_i \tau_i$` for `$\tau_i = (i + 0.5)/N$`, which is `N/2` for any `N` — spelled as a
    /// literal, with the `TEST_QUANTILES = 4` it assumes asserted below.
    const TAU_SUM: f32 = 2.0;
    const _: () = assert!(TEST_QUANTILES == 4, "TAU_SUM is N/2, written out for N = 4");

    /// Builds a uniform-replay agent holding exactly **one** transition, with
    /// `batch_size = 1`, so the sampled batch is that transition whatever the
    /// RNG does and the reported loss is a deterministic function of the
    /// Bellman target.
    fn bellman_agent(terminated: bool) -> TestAgent {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            target_update: TargetUpdate::polyak(0.005, 1),
            batch_size: 1,
            learning_starts: 0,
            gamma: f64::from(BELLMAN_GAMMA),
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let policy: TestQrDqnNet = TestQrDqnNet::new(BELLMAN_FILL, &device);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        // obs(1.0) -> every predicted quantile is 1.0.
        // obs(2.0) -> every target-network quantile is 2.0.
        agent.remember(
            obs(1.0),
            &CartPoleAction::Left,
            BELLMAN_REWARD,
            obs(2.0),
            if terminated {
                EpisodeStatus::Terminated
            } else {
                EpisodeStatus::Running
            },
        );
        agent
    }

    /// Runs one learn step on the fixture and returns `(loss, q_mean)`.
    fn bellman_learn_once(terminated: bool) -> (f32, f32) {
        let mut agent = bellman_agent(terminated);
        let mut rng = StdRng::seed_from_u64(357);
        let outcome = agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("one transition, batch_size = 1, learning_starts = 0");
        (outcome.loss, outcome.q_mean)
    }

    /// The closed form of this fixture's loss.
    ///
    /// Every predicted quantile is `1.0` and every target quantile is the same
    /// value `target`, so `$u_{ij} = \text{target} - 1.0$` for all `(i, j)`. With
    /// `target > 1.0` the sign indicator is `0`, the weight is `$\tau_i$`, and
    /// `$\text{mean}_j \to \text{sum}_i$` collapses to `$L_\kappa(u) \cdot \sum_i \tau_i$`.
    fn bellman_expected_loss(target: f32) -> f32 {
        let u = target - 1.0;
        assert!(u > 0.0, "closed form assumes a positive residual");
        // `$\kappa = 1.0$` (config default) and `$u > \kappa$` here, so
        // `$L_\kappa(u) = \lvert u\rvert - 0.5$`.
        let huber = u - 0.5;
        huber * TAU_SUM
    }

    /// Pins the Bellman target numerically **through the agent**, on a terminal
    /// and a non-terminal transition.
    ///
    /// Terminal: the bootstrap is masked away, so the target is the reward
    /// alone, `3.0`. Non-terminal: the target is `$3.0 + 0.5 \cdot 2.0 = 4.0$`. Both
    /// land in `LearnOutcome.loss` through the quantile-Huber closed form above.
    ///
    /// Swapping the `rewards` and `terminated` arguments at the
    /// `compute_target_quantiles` call site makes the terminal target `$1.0 +
    /// 0.5 \cdot 2.0 = 2.0$` and the non-terminal target `$0.0 + 0.5 \cdot 2.0 = 1.0$`,
    /// i.e. losses of `1.0` and `0.0` against the `3.0` and `5.0` asserted here.
    #[test]
    fn test_qrdqn_agent_learn_step_pins_the_bellman_target_through_the_loss() {
        let (terminal_loss, q_mean) = bellman_learn_once(true);
        // Precondition: the network really is the hand-set constant net, so the
        // closed form above applies. Every predicted quantile is 1.0, hence
        // q_mean = 1.0.
        assert!(
            (q_mean - 1.0).abs() < 1e-6,
            "fixture precondition: every predicted quantile must be 1.0 \
             (q_mean = {q_mean})"
        );

        // Terminal: target = reward = 3.0, u = 2.0, L_1(2.0) = 1.5, loss = 3.0.
        let want_terminal = bellman_expected_loss(BELLMAN_REWARD);
        assert!(
            (terminal_loss - want_terminal).abs() < 1e-5,
            "a terminal transition must back up the reward alone: loss \
             {terminal_loss}, want {want_terminal}"
        );

        // Non-terminal: `$\text{target} = 3.0 + 0.5 \cdot 2.0 = 4.0$`, `$u = 3.0$`, L_1(3.0) = 2.5,
        // loss = 5.0.
        let (nonterminal_loss, _) = bellman_learn_once(false);
        let want_nonterminal = bellman_expected_loss(BELLMAN_REWARD + BELLMAN_GAMMA * 2.0);
        assert!(
            (nonterminal_loss - want_nonterminal).abs() < 1e-5,
            "a non-terminal transition must keep the discounted bootstrap: loss \
             {nonterminal_loss}, want {want_nonterminal}"
        );

        // Non-vacuity: the two branches must actually differ, or the pair of
        // assertions above could be satisfied by a target that ignores the
        // terminal mask entirely.
        assert!(
            (terminal_loss - nonterminal_loss).abs() > 1e-3,
            "the terminal mask must be observable in the loss: terminal \
             {terminal_loss} vs non-terminal {nonterminal_loss}"
        );
    }

    // -------- target-update cadence (ADR 0058 / 0059) --------
    //
    // These replace the three `sync_target` tests that pinned the
    // two-mechanism gate. `sync_target` is gone; the cadence gate lives inside
    // `learn_step`, so the same three properties — no-op off-cadence, exact
    // copy on-cadence, Polyak lag preserved — are asserted against gradient
    // updates rather than env steps, with `TargetUpdate::hard(n)` expressing
    // what `tau = 0.0, target_update_frequency = n` used to. They read the
    // target through `target_net()`, the seam whose absence let the
    // double-update defect pass a Q-value-only suite.

    /// The behaviour-preserving default: at `polyak(0.005, 1)` the target moves on **every** learn
    /// step, by exactly `$\tau$` toward the post-step policy, and stays lagged behind it rather
    /// than being copied onto it.
    #[test]
    fn test_qrdqn_agent_polyak_default_moves_target_on_every_learn_step() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        let tau = 0.005_f32;
        let mut rng = StdRng::seed_from_u64(11);

        for update in 1..=3_usize {
            let target_before = weights_of(agent.target_net());
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent with learning_starts = 0 learns");
            assert_eq!(agent.gradient_updates(), update);

            let policy_after = weights_of(&agent.policy().valid());
            let target_after = weights_of(agent.target_net());
            for ((&before, &policy), &after) in target_before
                .iter()
                .zip(policy_after.iter())
                .zip(target_after.iter())
            {
                let expected = (1.0 - tau).mul_add(before, tau * policy);
                assert!(
                    (after - expected).abs() < 1e-6,
                    "update {update}: target must move by exactly τ toward the \
                     post-step policy: got {after}, want {expected}"
                );
            }
            let lag = max_abs_diff(&policy_after, &target_after);
            assert!(
                lag > 1e-6,
                "update {update}: τ = 0.005 must leave the target lagged behind \
                 the policy, not copied onto it (max |Δw| = {lag:e})"
            );
        }
    }

    /// At `hard(n)` the target is frozen between firings (the old
    /// `skips_non_multiple_steps` property) and becomes an exact copy of the
    /// policy at one (the old `hard_copies` property), now counted in gradient
    /// updates.
    #[test]
    fn test_qrdqn_agent_hard_cadence_holds_target_between_firings_then_copies() {
        let mut agent = primed_agent(TargetUpdate::hard(3));
        let mut rng = StdRng::seed_from_u64(12);
        let initial = weights_of(agent.target_net());

        for update in 1..=2_usize {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent learns");
            assert_eq!(agent.gradient_updates(), update);
            assert!(
                max_abs_diff(&weights_of(agent.target_net()), &initial) < 1e-9,
                "update {update} is not a multiple of 3 — the target must be untouched"
            );
        }
        let diverged = max_abs_diff(&weights_of(&agent.policy().valid()), &initial);
        assert!(
            diverged > 1e-6,
            "precondition failed: the policy must have moved (max |Δw| = {diverged:e}), \
             or the copy assertion below is vacuous"
        );

        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent learns");
        assert_eq!(agent.gradient_updates(), 3);
        let after = max_abs_diff(
            &weights_of(&agent.policy().valid()),
            &weights_of(agent.target_net()),
        );
        assert!(
            after < 1e-9,
            "at a firing, hard(3) must copy the post-step policy exactly \
             (max |Δw| = {after:e})"
        );
    }

    /// ADR 0059: the counter must advance even when the non-finite-loss
    /// guard skips the optimizer step, or a diverging run silently stretches
    /// the target cadence. The three skips consume updates 1–3, so the healthy
    /// step lands on update 4 and `hard(2)` fires.
    ///
    /// The paired counters over the all-poisoned prefix —
    /// `gradient_updates == skipped_updates == 3` — are the executable statement of "every attempt
    /// advanced, none was applied" (ADR 0059, Decision 4 ∧ ADR 0072): neither counter alone can
    /// express it, and `$\text{applied} = \text{attempts} - \text{skipped}$` is only meaningful if
    /// both move on the same events.
    #[test]
    fn test_qrdqn_agent_gradient_counter_advances_through_a_nonfinite_loss_skip() {
        let mut agent = primed_agent(TargetUpdate::hard(2));
        let healthy_policy = agent.policy().clone();
        let target_before = weights_of(agent.target_net());
        let mut rng = StdRng::seed_from_u64(13);

        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);
        for _ in 0..3 {
            assert!(
                agent
                    .learn_step(&mut rng)
                    .expect("no polyak error")
                    .is_none(),
                "a non-finite loss must skip the step"
            );
        }
        assert_eq!(
            agent.gradient_updates(),
            3,
            "the counter must advance on a skipped step (ADR 0059 §4) — gating it \
             on a successful step would let the cadence drift on a diverging run"
        );
        assert_eq!(
            agent.skipped_updates(),
            3,
            "all three attempts were skipped, so the skip counter equals the \
             attempt counter and applied = 3 - 3 = 0 (ADR 0072)"
        );
        assert!(
            max_abs_diff(&weights_of(agent.target_net()), &target_before) < 1e-9,
            "no skipped attempt may sync the target — not even update 2, which \
             *is* a multiple of the hard(2) cadence"
        );

        agent.policy_snapshot = healthy_policy.valid();
        agent.policy_net = Slot::new(healthy_policy);
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a healthy primed agent learns");
        assert_eq!(agent.gradient_updates(), 4);
        assert_eq!(
            agent.skipped_updates(),
            3,
            "an applied update must not advance the skip counter: attempts is now \
             4, skips stay 3, so exactly one update reached the optimizer"
        );
        let after = max_abs_diff(
            &weights_of(&agent.policy().valid()),
            &weights_of(agent.target_net()),
        );
        assert!(
            after < 1e-9,
            "the skipped attempts still consumed updates 1-3, so the healthy step \
             is update 4 and hard(2) fires on it (max |Δw| = {after:e})"
        );
    }

    /// The counter is *not* the env-step counter: `remember` must not move
    /// it, and a `learn_step` that cannot learn must not either. If these two
    /// drifted together the ADR 0059 unit change would be invisible — a cadence
    /// read in env steps instead of gradient updates silently rescales every
    /// target update in the run by `train_frequency` and the warm-up.
    #[test]
    fn test_qrdqn_agent_gradient_counter_is_not_the_env_step_counter() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        let before = agent.step();
        for _ in 0..5 {
            agent.remember(
                obs(0.0),
                &CartPoleAction::Left,
                1.0,
                obs(1.0),
                EpisodeStatus::Running,
            );
        }
        assert_eq!(agent.step(), before + 5);
        assert_eq!(
            agent.gradient_updates(),
            0,
            "environment steps must not advance the gradient-update counter"
        );

        // Starve the buffer so `can_learn()` is false: no attempted update.
        let mut starved = primed_agent(TargetUpdate::polyak(0.005, 1));
        starved.config.batch_size = 1_000;
        let mut rng = StdRng::seed_from_u64(14);
        assert!(
            starved
                .learn_step(&mut rng)
                .expect("no polyak error")
                .is_none()
        );
        assert_eq!(
            starved.gradient_updates(),
            0,
            "a learn step that never reaches a loss is not an attempted update"
        );
    }

    // -------- non-finite-loss guard (ADR 0056) --------

    /// Replaces every float parameter of a module with `NaN`, simulating a
    /// policy network that has diverged to non-finite weights — the realistic
    /// source of a non-finite quantile-Huber loss. Applied to a *clone* so the
    /// live net's `ParamId`s are preserved and the target pairing stays valid.
    struct NanInjector;

    impl ModuleMapper for NanInjector {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.mul_scalar(f32::NAN), mapper)
        }
    }

    /// QR-DQN shares DQN's single-loss shape: a non-finite quantile-Huber loss
    /// must skip `backward`, the optimizer step, and the soft target sync (ADR
    /// 0056). Diverging the policy net to NaN forces a NaN loss; the guard
    /// must fire, `learn_step` must return `None`, and the target must stay
    /// untouched and finite.
    #[test]
    fn test_qrdqn_agent_nonfinite_loss_skips_step_and_warns() {
        let mut agent = primed_prioritized_agent();
        // The target net is the healthy sibling: a skipped step leaves it intact.
        let target_before = weights_of(&agent.target_net);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        let outcome = agent.learn_step(&mut rng).expect("no polyak error");

        assert!(
            outcome.is_none(),
            "a non-finite quantile-Huber loss must skip the step and return None"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "exactly one attempted update was skipped — the guard counts every \
             non-finite loss, and this run produced exactly one"
        );
        assert!(
            max_abs_diff(&weights_of(&agent.target_net), &target_before) < 1e-9,
            "the soft target update must be skipped, leaving the target untouched"
        );
        assert!(
            weights_of(&agent.target_net).iter().all(|w| w.is_finite()),
            "the target net must stay finite — the policy NaN must not reach it"
        );
        let action = agent.explore(&obs(0.2), &mut rng);
        assert!(
            action.to_index() < <CartPoleAction as DiscreteAction>::ACTION_COUNT,
            "act must still return a valid action after a skipped step"
        );
    }

    /// ADR 0072: the skip counter is a *running total*, not a fired/not-fired
    /// latch. Three consecutive poisoned learn steps must read back as three —
    /// a counter that saturates at 1 (the shape a bool-to-counter translation
    /// produces) reports a run that lost 37% of its updates identically to one
    /// that hiccupped once, which is exactly the distinction ADR 0072 exists to
    /// preserve.
    #[test]
    fn test_qrdqn_agent_counts_repeated_loss_skips() {
        let mut agent = primed_prioritized_agent();

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        for attempt in 1..=3 {
            assert!(
                agent
                    .learn_step(&mut rng)
                    .expect("no polyak error")
                    .is_none(),
                "attempt {attempt}: a non-finite loss must skip the step every \
                 time, not just the first"
            );
            assert_eq!(
                agent.skipped_updates(),
                attempt,
                "the skip counter must equal the number of poisoned attempts so \
                 far, not latch at 1"
            );
        }
        assert_eq!(
            agent.skipped_updates(),
            3,
            "three poisoned learn steps skip three updates"
        );
        assert_eq!(
            agent.gradient_updates(),
            3,
            "all three attempts were counted as attempts, so applied = 3 - 3 = 0"
        );
    }

    // ---- ADR 0065: non-finite reward is dropped at ingestion ----
    //
    // Every off-policy agent needs its OWN copy of this test. The defect had
    // six sites, not the four the issue named, precisely because C51 and
    // QR-DQN were added by copying an unguarded `remember` and no shared test
    // noticed. A per-file test is what makes agent #7's author notice.

    #[test]
    fn test_qrdqn_agent_remember_drops_a_nonfinite_reward() {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let mut agent: TestAgent = QrDqnAgent::new(TestQrDqnNet::new(0.1, &device), config, device)
            .expect("agent constructs");

        agent.remember(
            obs(0.0),
            &CartPoleAction::Left,
            f32::NAN,
            obs(1.0),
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
            obs(1.0),
            &CartPoleAction::Right,
            1.0,
            obs(2.0),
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
    // Per-file, for the same reason as the ADR 0065 block above: six sites, and
    // a shared test would not notice a `remember` copied without its guard.

    /// A deliberately NaN-emitting observation: one poisoned feature of four.
    ///
    /// `CartPoleObservation::write_host_row` copies its four features verbatim,
    /// so the `NaN` reaches `row_is_finite` intact — the check is on the host
    /// row, *before* `to_tensor`, which is the only place the failure is visible
    /// at all. A single poisoned feature is also the realistic case (a diverging
    /// integrator blows one state variable first) and the one `argmax` gets
    /// silently wrong on the CPU backend.
    fn nan_obs() -> CartPoleObservation {
        CartPoleObservation {
            cart_pos: f32::NAN,
            ..obs(0.1)
        }
    }

    fn obs_guard_agent() -> TestAgent {
        let device: Device = Device::flex().autodiff();
        let config = QrDqnTrainingConfig {
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        QrDqnAgent::new(TestQrDqnNet::new(0.1, &device), config, device).expect("agent constructs")
    }

    #[test]
    fn test_qrdqn_agent_remember_drops_a_nonfinite_obs() {
        let mut agent = obs_guard_agent();

        agent.remember(
            nan_obs(),
            &CartPoleAction::Left,
            1.0,
            obs(1.0),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            0,
            "a NaN-observation transition must never enter the replay buffer"
        );
        assert_eq!(
            agent.dropped_observations(),
            1,
            "the drop must be visible to the caller through the public counter"
        );
        assert_eq!(
            agent.dropped_transitions(),
            0,
            "the reward was finite: the reward counter must not move"
        );

        agent.remember(
            obs(0.0),
            &CartPoleAction::Right,
            1.0,
            nan_obs(),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            0,
            "a NaN `next_obs` is checked too — it is the Bellman bootstrap input"
        );
        assert_eq!(agent.dropped_observations(), 2, "both rows are guarded");

        agent.remember(
            obs(1.0),
            &CartPoleAction::Right,
            1.0,
            obs(2.0),
            EpisodeStatus::Running,
        );
        assert_eq!(
            agent.buffer_len(),
            1,
            "the drop must not latch: the next finite transition is still stored"
        );
        assert_eq!(
            agent.dropped_observations(),
            2,
            "a finite observation must not increment the drop counter"
        );
    }

    /// Pins the documented ordering: the reward guard runs first and returns
    /// early, so a doubly-bad transition is counted once, on the reward side.
    /// Both accessors' rustdoc states this; this test is what keeps it true.
    #[test]
    fn test_qrdqn_agent_remember_counts_a_doubly_bad_transition_as_a_reward_drop_only() {
        let mut agent = obs_guard_agent();

        agent.remember(
            nan_obs(),
            &CartPoleAction::Left,
            f32::NAN,
            nan_obs(),
            EpisodeStatus::Running,
        );

        assert_eq!(agent.buffer_len(), 0, "the transition must not be stored");
        assert_eq!(
            agent.dropped_transitions(),
            1,
            "the reward guard runs first and returns early"
        );
        assert_eq!(
            agent.dropped_observations(),
            0,
            "the observation guard is never reached, so the two counters \
             legitimately disagree — the documented ordering (ADR 0067)"
        );
    }

    /// The decision under test is that the agent does **not** substitute: the
    /// counter moves and an action still comes back, at all three `act` sites.
    #[test]
    fn test_qrdqn_agent_act_reports_a_nonfinite_obs_and_still_returns_an_action() {
        let agent = obs_guard_agent();
        let mut rng = StdRng::seed_from_u64(7);
        let count = <CartPoleAction as DiscreteAction>::ACTION_COUNT;

        let action = agent.explore(&nan_obs(), &mut rng);
        assert!(
            action.to_index() < count,
            "ADR 0067 §Decision 4: the action is returned unchanged, not substituted"
        );
        assert_eq!(
            agent.degenerate_action_selections(),
            1,
            "`act` must count the degenerate selection on either ε-branch"
        );

        let action = agent.act_greedy(&nan_obs());
        assert!(
            action.to_index() < count,
            "act_greedy must still return an action"
        );
        assert_eq!(
            agent.degenerate_action_selections(),
            2,
            "`act_greedy` is its own site and must count"
        );

        let net = agent.inference_net();
        let action = agent.act_greedy_with(&net, &nan_obs());
        assert!(
            action.to_index() < count,
            "act_greedy_with must still return an action"
        );
        assert_eq!(
            agent.degenerate_action_selections(),
            3,
            "`act_greedy_with` is its own site and must count"
        );

        agent.act_greedy(&obs(0.2));
        assert_eq!(
            agent.degenerate_action_selections(),
            3,
            "a finite observation must not increment the counter"
        );
    }

    /// An out-of-range `replay_buffer_capacity` must come back as an `Err`
    /// from `new`, never as a panic. `UniformReplay::new` *asserts* on both
    /// bounds, so before this constructor took the fallible
    /// `ReplayKind::uniform_from_config` path the only thing standing between a bad
    /// capacity and an abort was the `config.validate()?` line happening to
    /// run first. This pins the observable contract so a reordering — or a
    /// seventh agent copied from this one — cannot quietly turn it back into
    /// a panic.
    #[test]
    fn test_qrdqn_agent_new_rejects_out_of_range_replay_buffer_capacity() {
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
            let device: Device = Device::flex().autodiff();
            let config = QrDqnTrainingConfig {
                replay_buffer_capacity: capacity,
                ..QrDqnTrainingConfig::default()
            };
            let Err(err) = TestAgent::new(TestQrDqnNet::new(0.1, &device), config, device) else {
                panic!("capacity {capacity} must be rejected, not allocated");
            };
            assert_eq!(err.config, "QrDqnTrainingConfig");
            assert_eq!(err.field, "replay_buffer_capacity");
            assert_eq!(err.kind, kind);
        }
    }

    /// The target path never tracks. Autodiff is device state in Burn 0.22, so
    /// no type keeps the target network off the graph: the target must hold plain parameters
    /// after construction and after a learn step's Polyak update, while
    /// the policy trains.
    #[test]
    fn test_qrdqn_agent_target_path_is_never_tracked() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        assert!(
            params_train(agent.policy()),
            "precondition: the policy trains"
        );
        assert!(
            params_are_plain(agent.target_net()),
            "the target starts plain"
        );
        assert!(
            params_are_plain(&agent.policy_snapshot),
            "the policy snapshot starts plain"
        );
        // Compared value by value: a sum can stay put while every parameter
        // moves (see `param_checksum`).
        let target_before = param_values(agent.target_net());
        let snapshot_before = param_values(&agent.policy_snapshot);
        let mut rng = StdRng::seed_from_u64(0);
        let outcome = agent.learn_step(&mut rng).expect("learn").expect("a step");
        assert!(
            outcome.loss.is_finite() && outcome.loss >= 0.0,
            "quantile Huber loss must be finite and non-negative, got {}",
            outcome.loss
        );
        assert!(
            outcome.q_mean.is_finite(),
            "q_mean must be finite, got {}",
            outcome.q_mean
        );
        assert!(
            outcome.quantile_spread.is_finite() && outcome.quantile_spread >= 0.0,
            "quantile_spread must be finite and non-negative, got {}",
            outcome.quantile_spread
        );
        let cached_taus: Vec<f32> = agent
            .quantile_taus
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("cached taus");
        let fresh_taus: Vec<f32> = agent
            .config
            .quantile_taus(&agent.device)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("fresh taus");
        assert_eq!(
            cached_taus, fresh_taus,
            "cached quantile_taus must match config.quantile_taus"
        );
        assert_ne!(
            param_values(agent.target_net()),
            target_before,
            "precondition: the Polyak update ran"
        );
        assert!(
            params_are_plain(agent.target_net()),
            "the Polyak update leaves the target plain"
        );
        assert!(
            params_are_plain(&agent.policy_snapshot),
            "the refreshed policy snapshot stays plain"
        );
        assert_ne!(
            param_values(&agent.policy_snapshot),
            snapshot_before,
            "the policy snapshot must refresh after a gradient step"
        );
        assert_eq!(
            param_values(&agent.policy_snapshot),
            param_values(&agent.policy().valid()),
            "the cached policy snapshot must match the live policy weights"
        );
        assert!(
            params_are_plain(&agent.inference_net()),
            "`inference_net` is a plain snapshot"
        );
    }

    #[test]
    fn test_qrdqn_agent_act_greedy_uses_plain_device_without_autodiff() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Module, Debug)]
        struct TestPlainAssertNet {
            inner: TestQrDqnNet,
            #[module(skip)]
            require_plain: Arc<AtomicBool>,
            #[module(skip)]
            calls: Arc<AtomicUsize>,
        }

        impl DqnModel<2, 3> for TestPlainAssertNet {
            fn forward(&self, observations: Tensor<2>) -> Tensor<3> {
                if self.require_plain.load(Ordering::Relaxed) {
                    assert!(
                        !observations.device().is_autodiff(),
                        "QR-DQN greedy inference must run on the plain device without autodiff"
                    );
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.forward(observations)
            }
        }

        let device = Device::flex();
        let require_plain = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let net = TestPlainAssertNet {
            inner: TestQrDqnNet::new(0.25, &device),
            require_plain: Arc::clone(&require_plain),
            calls: Arc::clone(&calls),
        };
        let config = QrDqnTrainingConfig {
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let mut agent =
            QrDqnAgent::<TestPlainAssertNet, CartPoleObservation, CartPoleAction, 2>::new(
                net, config, device,
            )
            .expect("valid config");
        agent.set_training(false);

        require_plain.store(true, Ordering::Relaxed);
        let o = obs(0.5);
        let mut rng = StdRng::seed_from_u64(0);
        let act_eval = agent.act(&o, &mut rng);
        let snap = agent.inference_net();
        let act_with = agent.act_greedy_with(&snap, &o);
        assert_eq!(
            act_eval, act_with,
            "eval act must agree with act_greedy_with"
        );
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "both act and act_greedy_with must run one forward pass"
        );
    }

    #[test]
    #[should_panic(expected = "the model outputs 3 actions, but A::ACTION_COUNT is 2")]
    fn test_qrdqn_act_greedy_with_names_a_model_and_action_mismatch() {
        use crate::algorithms::dqn::dqn_model::{MlpDistributionalQ, MlpDistributionalQConfig};

        let device = Device::flex();
        let net: MlpDistributionalQ = MlpDistributionalQConfig {
            obs_dim: 4,
            hidden: vec![4],
            num_actions: CartPoleAction::ACTION_COUNT + 1,
            num_atoms: TEST_QUANTILES,
        }
        .try_init(&device)
        .expect("valid network");
        let config = QrDqnTrainingConfig {
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let agent = QrDqnAgent::<MlpDistributionalQ, CartPoleObservation, CartPoleAction, 2>::new(
            net, config, device,
        )
        .expect("valid config");
        let snap = agent.inference_net();
        let _ = agent.act_greedy_with(&snap, &obs(0.0));
    }

    #[test]
    #[should_panic(
        expected = "the model outputs 5 quantiles per action, but QrDqnTrainingConfig::num_quantiles is 8"
    )]
    fn test_qrdqn_act_greedy_with_names_a_model_and_config_quantile_mismatch() {
        use crate::algorithms::dqn::dqn_model::{MlpDistributionalQ, MlpDistributionalQConfig};

        let device = Device::flex();
        let net: MlpDistributionalQ = MlpDistributionalQConfig {
            obs_dim: 4,
            hidden: vec![4],
            num_actions: CartPoleAction::ACTION_COUNT,
            num_atoms: 5,
        }
        .try_init(&device)
        .expect("valid network");
        let config = QrDqnTrainingConfig {
            num_quantiles: 8,
            ..Default::default()
        };
        let agent = QrDqnAgent::<MlpDistributionalQ, CartPoleObservation, CartPoleAction, 2>::new(
            net, config, device,
        )
        .expect("valid config");
        let snap = agent.inference_net();
        let _ = agent.act_greedy_with(&snap, &obs(0.0));
    }

    #[test]
    #[should_panic(expected = "the model outputs 1 actions, but A::ACTION_COUNT is 2")]
    fn test_qrdqn_learn_step_names_a_narrow_model_and_action_mismatch() {
        use crate::algorithms::dqn::dqn_model::{MlpDistributionalQ, MlpDistributionalQConfig};

        let device = Device::flex();
        let net: MlpDistributionalQ = MlpDistributionalQConfig {
            obs_dim: 4,
            hidden: vec![4],
            num_actions: 1,
            num_atoms: TEST_QUANTILES,
        }
        .try_init(&device)
        .expect("valid network");
        let config = QrDqnTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            num_quantiles: TEST_QUANTILES,
            ..Default::default()
        };
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, CartPoleObservation, CartPoleAction, 2>::new(
                net, config, device,
            )
            .expect("valid config");
        for i in 0..4 {
            // Small loop bound, exact in f32.
            #[allow(clippy::cast_precision_loss)]
            let x = i as f32;
            let action = if i % 2 == 0 {
                CartPoleAction::Left
            } else {
                CartPoleAction::Right
            };
            agent.remember(obs(x), &action, 1.0, obs(x + 1.0), EpisodeStatus::Running);
        }
        let _ = agent.learn_step(&mut StdRng::seed_from_u64(0));
    }
}

#[cfg(test)]
mod driven_tests {
    use super::*;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Episodes end every `PERIOD` steps; `STEPS` spans three whole episodes.
    const PERIOD: usize = 3;
    const STEPS: usize = 9;

    use crate::algorithms::dqn::dqn_model::MlpDistributionalQ;
    use crate::test_support::{
        DiscreteMaskEnv, MaskDiscreteAction, MaskObservation, atom_net, drive,
    };

    /// Drives the agent through its `Agent` hooks against a clock env whose
    /// episodes all end with `end_status`, and returns the bootstrap masks
    /// it stored.
    ///
    /// `learning_starts` is pushed past the step budget so no gradient step
    /// ever runs — this guard is about *which predicate reaches `remember`*,
    /// not about learning.
    fn recorded_masks(end_status: EpisodeStatus) -> Vec<bool> {
        let device = Device::flex();
        let config = QrDqnTrainingConfig {
            learning_starts: 1_000_000,
            replay_buffer_capacity: 64,
            ..QrDqnTrainingConfig::default()
        };
        let net = atom_net(config.num_quantiles, &device);
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                net, config, device,
            )
            .expect("default config is valid");
        let mut env = DiscreteMaskEnv::new(PERIOD, end_status);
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

    /// Driven through [`Agent`], the agent explores while training and acts
    /// greedily once `set_training(false)` turns training off.
    ///
    /// At the default `epsilon_start` of 1.0 every training step explores, a
    /// uniform draw over two actions, so some of 64 calls leave the greedy
    /// action; evaluating, every call is the greedy one. The calls are
    /// method calls, so an inherent `act` would resolve before the trait's.
    #[test]
    fn test_qrdqn_act_explores_while_training_and_is_greedy_after() {
        let device = Device::flex();
        let config = QrDqnTrainingConfig::default();
        let net = atom_net(config.num_quantiles, &device);
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                net, config, device,
            )
            .expect("default config is valid");
        let obs = MaskObservation::new([0.3, -0.7]);
        let greedy = agent.act_greedy(&obs);
        let mut rng = StdRng::seed_from_u64(7);

        let explored = (0..64)
            .filter(|_| agent.act(&obs, &mut rng) != greedy)
            .count();
        assert!(explored > 0, "a training step at epsilon 1 must explore");

        agent.set_training(false);
        for _ in 0..64 {
            assert_eq!(
                agent.act(&obs, &mut rng),
                greedy,
                "an evaluating agent acts greedily"
            );
        }
    }

    /// [`Agent::emit_metrics`] reports every counter under its own name,
    /// with the count its accessor returns.
    #[test]
    fn test_qrdqn_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_counters};

        let device = Device::flex();
        let config = QrDqnTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..QrDqnTrainingConfig::default()
        };
        let net = atom_net(config.num_quantiles, &device);
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                net, config, device,
            )
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(7);
        exercise_counters(
            &mut agent,
            DiscreteMaskEnv::new(PERIOD, EpisodeStatus::Terminated),
            &mut rng,
        );
        assert_rl_counters(
            &agent.emit_metrics(),
            &[
                ("env_steps", agent.step() as u64),
                ("gradient_updates", agent.gradient_updates() as u64),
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

    /// Emits one `rlevo::update` event per applied learn step with `step` and
    /// `rl/{epsilon,loss,q_mean,quantile_spread}` as finite numbers, and stays
    /// silent during warm-up or when a non-finite loss skips the update.
    #[test]
    fn test_qrdqn_update_event_emits_metrics_and_is_silent_on_warmup_or_skip() {
        use crate::test_support::{capture_update_events, metric_names};
        use burn::module::{Module, ModuleMapper, Param};

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = QrDqnTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..QrDqnTrainingConfig::default()
        };
        let net = atom_net(config.num_quantiles, &device);
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                net, config, device,
            )
            .expect("valid config");
        let mut env = DiscreteMaskEnv::new(PERIOD, EpisodeStatus::Terminated);
        let mut rng = StdRng::seed_from_u64(17);

        let warmup = capture_update_events(|| drive(&mut env, &mut agent, 3, &mut rng));
        assert!(
            warmup.is_empty(),
            "warm-up steps must emit no rlevo::update events, got {warmup:?}"
        );

        let updates = capture_update_events(|| drive(&mut env, &mut agent, 2, &mut rng));
        assert_eq!(
            updates.iter().map(|e| e.step).collect::<Vec<_>>(),
            [Some(4), Some(5)],
            "steps 4 and 5 must each emit one rlevo::update event"
        );
        for event in &updates {
            assert_eq!(
                metric_names(event),
                ["rl/epsilon", "rl/loss", "rl/q_mean", "rl/quantile_spread"],
                "QR-DQN update event must emit the exact rl/* schema"
            );
            assert!(
                event.not_numbers.is_empty(),
                "all QR-DQN update fields must be numeric, got {:?}",
                event.not_numbers
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "all QR-DQN update metrics must be finite: {event:?}"
            );
        }

        let poisoned = agent.policy_net.get().clone().map(&mut NanMapper);
        agent.policy_net = Slot::new(poisoned);
        let skipped = capture_update_events(|| {
            let outcome = agent.learn_step(&mut rng).expect("polyak ok");
            assert!(
                outcome.is_none(),
                "non-finite loss must skip and return None"
            );
        });
        assert!(
            skipped.is_empty(),
            "skipped QR-DQN learn_step must emit no rlevo::update event, got {skipped:?}"
        );
    }

    /// Multi-row staging content test (#374) for QR-DQN.
    #[test]
    fn test_qrdqn_learn_step_stages_multi_row_obs_and_next_obs_in_paired_order() {
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};

        type ForwardLog = Arc<Mutex<Vec<(bool, Vec<f32>)>>>;

        #[derive(burn::module::Module, Debug)]
        struct SpyDistNet {
            inner: MlpDistributionalQ,
            #[module(skip)]
            seen: ForwardLog,
        }

        impl DqnModel<2, 3> for SpyDistNet {
            fn forward(&self, observations: Tensor<2>) -> Tensor<3> {
                let is_ad = observations.device().is_autodiff();
                let vals: Vec<f32> = observations
                    .clone()
                    .inner()
                    .into_data()
                    .convert::<f32>()
                    .try_into_vec()
                    .expect("f32 obs");
                self.seen.lock().expect("lock").push((is_ad, vals));
                self.inner.forward(observations)
            }
        }

        let device = Device::flex();
        let config = QrDqnTrainingConfig {
            learning_starts: 0,
            batch_size: 4,
            train_frequency: 1,
            replay_buffer_capacity: 16,
            ..QrDqnTrainingConfig::default()
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let net = SpyDistNet {
            inner: atom_net(config.num_quantiles, &device),
            seen: Arc::clone(&seen),
        };
        let mut agent = QrDqnAgent::<SpyDistNet, MaskObservation, MaskDiscreteAction, 2>::new(
            net, config, device,
        )
        .expect("valid config");

        for k in 1_u8..=4 {
            let kf = f32::from(k);
            agent.remember(
                MaskObservation::new([kf, kf * 10.0]),
                &MaskDiscreteAction::from_index(usize::from(k) % 2),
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
        let obs_vals = &log
            .iter()
            .find(|(is_ad, _)| *is_ad)
            .expect("autodiff policy forward on obs_t")
            .1;
        let next_vals = &log
            .iter()
            .find(|(is_ad, _)| !*is_ad)
            .expect("plain target forward on next_t_inner")
            .1;

        assert_eq!(obs_vals.len(), 8, "4 rows x 2 features for obs_t");
        assert_eq!(next_vals.len(), 8, "4 rows x 2 features for next_t_inner");

        let mut distinct_ids = HashSet::new();
        for row in 0..4 {
            let k = obs_vals[2 * row];
            assert!(
                [1.0_f32, 2.0, 3.0, 4.0].contains(&k),
                "obs row {row} must carry a stored positive obs id, got {k}"
            );
            assert_eq!(obs_vals[2 * row + 1], k * 10.0, "obs row {row} layout");
            assert_eq!(next_vals[2 * row], -k, "next_obs row {row} id pairing");
            assert_eq!(
                next_vals[2 * row + 1],
                -k * 10.0,
                "next_obs row {row} feature pairing"
            );
            distinct_ids.insert(k.to_bits());
        }
        assert!(
            distinct_ids.len() >= 2,
            "multi-row staging test must sample at least two distinct transitions"
        );
    }

    /// Pins QR-DQN replay-buffer FIFO eviction at capacity, `can_learn` gating,
    /// and `should_train` cadence gating on `train_frequency` (#176).
    #[test]
    fn test_qrdqn_orchestration_eviction_can_learn_and_train_frequency() {
        let device = Device::flex();
        let config = QrDqnTrainingConfig {
            replay_buffer_capacity: 4,
            batch_size: 3,
            learning_starts: 4,
            train_frequency: 3,
            ..QrDqnTrainingConfig::default()
        };
        let quantiles = config.num_quantiles;
        let mut agent =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                atom_net(quantiles, &device),
                config,
                device.clone(),
            )
            .expect("valid config");
        let obs = MaskObservation::new([0.1, 0.2]);
        let act = MaskDiscreteAction::from_index(0);
        let mut rng = StdRng::seed_from_u64(5);

        for expected_len in 1..=3 {
            agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
            assert_eq!(
                agent.buffer_len(),
                expected_len,
                "buffer grows up to capacity"
            );
            assert_eq!(
                agent.should_train(),
                expected_len == 3,
                "should_train tracks train_frequency = 3 independently of learning_starts"
            );
            assert!(
                !agent.can_learn(),
                "can_learn must stay false before learning_starts"
            );
            assert!(
                agent.learn_step(&mut rng).expect("polyak ok").is_none(),
                "learn_step must return None before learning_starts"
            );
        }

        agent.remember(obs, &act, f32::NAN, obs, EpisodeStatus::Running);
        assert_eq!(agent.step(), 4, "dropped transition still counts as a step");
        assert_eq!(agent.buffer_len(), 3, "dropped transition is not stored");
        assert!(!agent.should_train(), "step 4 is off train_frequency = 3");

        agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        assert_eq!(
            agent.buffer_len(),
            4,
            "pushing past capacity must evict oldest entry and hold len == 4"
        );
        assert!(agent.should_train(), "step 6 hits train_frequency = 3");
        assert!(
            agent.learn_step(&mut rng).expect("polyak ok").is_some(),
            "primed QR-DQN agent must run a learn step"
        );

        let mut gated =
            QrDqnAgent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                atom_net(quantiles, &device),
                QrDqnTrainingConfig {
                    replay_buffer_capacity: 4,
                    batch_size: 4,
                    learning_starts: 2,
                    train_frequency: 1,
                    ..QrDqnTrainingConfig::default()
                },
                device,
            )
            .expect("valid config");
        for _ in 0..3 {
            gated.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        }
        gated.remember(obs, &act, f32::NAN, obs, EpisodeStatus::Running);
        assert!(
            gated.learn_step(&mut rng).expect("polyak ok").is_none(),
            "can_learn must gate on buffer_len >= batch_size"
        );
    }
}
