//! Deep Q-Network agent: actor, trainer, and replay buffer management.
//!
//! The [`DqnAgent`] struct owns the policy network, frozen target network, optimizer, a uniform
//! replay buffer, and the `$\epsilon$`-greedy exploration schedule. It implements
//! [`Agent`], through which a driver (the harness's `train`, or a
//! trial) steps it. [`DqnAgent::remember`] and [`DqnAgent::learn_step`] are the externally
//! paced path: a caller that keeps its own cadence pushes transitions and takes gradient steps
//! itself.

use rlevo_core::agent::{Agent, Transition};
use rlevo_core::fitness::{Metric, UPDATE_TARGET};
use std::marker::PhantomData;

use burn::nn::loss::HuberLossConfig;
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::{Rng, RngExt};

use crate::algorithms::shared::{assert_batch_rank, row_len, upload_one, upload_rows};
use crate::replay::{DiscreteTransition, ReplayKind, ReplayStrategy, UniformReplayConfig};
use rlevo_core::action::DiscreteAction;
use rlevo_core::base::HostRow;
use rlevo_core::config::Validate;
use rlevo_core::environment::EpisodeStatus;

use crate::algorithms::dqn::dqn_config::DqnTrainingConfig;
use crate::algorithms::dqn::dqn_model::DqnModel;
use crate::algorithms::dqn::exploration::EpsilonGreedy;
use crate::algorithms::shared::{
    FiniteLossGuard, FiniteObsGuard, FiniteRewardGuard, Slot, UNIFORM_REPLAY_BETA,
    reduce_weighted_loss, rl_counter,
};
use crate::utils::{PolyakError, compute_target_q_values, polyak_update};

/// Summary values returned by a single [`DqnAgent::learn_step`].
#[derive(Debug, Clone, Copy)]
pub struct LearnOutcome {
    /// Huber loss between predicted and target Q-values.
    pub loss: f32,
    /// Mean predicted Q-value across the batch, for diagnostics.
    pub q_mean: f32,
}

/// Deep Q-Network agent.
///
/// `DqnAgent` owns the full DQN training state: policy network, frozen target network, Adam
/// optimizer, uniform replay buffer, and the `$\epsilon$`-greedy exploration schedule. A driver
/// steps it through its [`Agent`] impl; [`remember`](Self::remember) and
/// [`learn_step`](Self::learn_step) let a caller pace the learning itself.
///
/// # Const generics
///
/// - `BOR` — the rank of the batch of observations the model takes: the
///   observation's rank, `O::SHAPE.len()`, plus the batch axis. The
///   constructor asserts the relation when the crate is built (ADR 0101), so a
///   mismatch fails `cargo build` and `cargo test`; `cargo check` does not
///   report it.
///
/// # Panics
///
/// Methods that read the policy network or check its output width —
/// [`learn_step`](Self::learn_step), [`act_greedy_with`](Self::act_greedy_with),
/// [`inference_net`](Self::inference_net), and the greedy branch of
/// [`Agent::act`] — panic if the policy `Slot` was poisoned by a panic inside
/// an earlier optimizer step, or if the model's action axis disagrees with
/// `A::ACTION_COUNT`. See [`learn_step`](Self::learn_step) and
/// [`act_greedy_with`](Self::act_greedy_with) for details.
///
/// # Field notes
///
/// - `policy_net` is held in a `Slot`, the newtype that owns a network across
///   Burn's by-value [`Optimizer::step`](burn::optim::Optimizer::step). Every
///   read goes through `Slot::get`, and the module leaves the field only for the
///   duration of the `step` call itself inside `Slot::step_with` — the forward
///   pass, loss, and `backward` all run on a borrow, so a panic in any of them
///   leaves the agent intact. The one exception is a panic *inside* `step`,
///   which poisons the slot permanently; that window is irreducible and is
///   documented on `Slot`.
/// - `target_net` is a [`valid`](burn::module::Module::valid) snapshot of the policy, on the
///   plain device, so computing bootstrap targets never builds an autodiff
///   graph.
/// - `step` counts **environment** steps and drives `learning_starts` /
///   `train_frequency`; `gradient_updates` counts **optimizer** steps and
///   drives the target-update cadence. The two units are deliberately distinct
///   (ADR 0059) — see [`gradient_updates`](Self::gradient_updates).
pub struct DqnAgent<M, O, A, const BOR: usize>
where
    M: DqnModel<BOR>,
    O: HostRow,
    A: DiscreteAction,
{
    policy_net: Slot<M>,
    /// Plain-device snapshot of `policy_net`, refreshed after every applied
    /// gradient step. Serves greedy action selection, double-Q action choice,
    /// and target Polyak updates without building an autodiff graph.
    policy_snapshot: M,
    target_net: M,
    optimizer: ModuleOptimizer,
    buffer: ReplayKind<DiscreteTransition<O>>,
    exploration: EpsilonGreedy,
    config: DqnTrainingConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where the target path runs.
    plain_device: Device,
    step: usize,
    /// Gradient (optimizer) updates attempted so far — the unit
    /// `config.target_update`'s cadence counts (ADR 0059). Advanced
    /// unconditionally, including on a non-finite-loss skip.
    gradient_updates: usize,
    /// Non-finite-loss guard for the TD-loss site (ADR 0056). DQN's only
    /// loss site, so its counter is the agent's whole
    /// [`skipped_updates`](Self::skipped_updates) (ADR 0072). Skips every
    /// occurrence; the `warn!` escalates by decades.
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
    /// 0067 §Decision 4). **Detect and report only**: it counts and warns, and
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

impl<M, O, A, const BOR: usize> std::fmt::Debug for DqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR>,
    O: HostRow,
    A: DiscreteAction,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DqnAgent")
            .field("step", &self.step)
            .field("gradient_updates", &self.gradient_updates)
            .field("buffer_len", &self.buffer.len())
            .field("epsilon", &self.exploration.value())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<M, O, A, const BOR: usize> DqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR>,
    O: HostRow,
    A: DiscreteAction,
{
    /// Constructs a new agent from a pre-built policy network and training config.
    ///
    /// The agent trains on `device` with autodiff on, and switches `policy_net`
    /// to training ([`Module::train`](burn::module::Module::train)), which puts its parameters on the
    /// autodiff form of their device, so a network built on a plain device
    /// trains as well as one built on an autodiff device. The target network
    /// is a [`valid`](burn::module::Module::valid) snapshot of the policy. Gradient
    /// clipping is applied to the Adam optimizer when
    /// [`DqnTrainingConfig::clip_grad`] is `Some`. The replay buffer is
    /// pre-allocated to `config.replay_buffer_capacity` entries, and the
    /// running-average statistics window is fixed at 100 episodes.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`](rlevo_core::config::ConfigError) if `config`
    /// fails [`DqnTrainingConfig::validate`](rlevo_core::config::Validate::validate).
    ///
    /// # Build errors
    ///
    /// `BOR` must be the observation's rank plus one, `O::SHAPE.len() + 1`
    /// (ADR 0101). A mismatch is an error when the crate is built, naming the
    /// instantiation; `cargo check` does not report it. `CartPoleObservation`
    /// is rank 1, so a model taking rank-3 input does not build:
    ///
    /// ```compile_fail,E0080
    /// use burn::tensor::Device;
    /// use rlevo_core::action::DiscreteAction;
    /// use rlevo_environments::classic::{CartPoleAction, CartPoleObservation};
    /// use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::DqnAgent;
    /// use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
    /// use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{
    ///     MlpQNetwork, MlpQNetworkConfig,
    /// };
    ///
    /// let device = Device::flex();
    /// let network = MlpQNetworkConfig {
    ///     obs_dim: 4,
    ///     hidden: vec![8],
    ///     num_actions: CartPoleAction::ACTION_COUNT,
    /// }
    /// .try_init(&device)
    /// .unwrap();
    /// let _agent = DqnAgent::<MlpQNetwork, CartPoleObservation, CartPoleAction, 3>::new(
    ///     network,
    ///     DqnTrainingConfig::default(),
    ///     device,
    /// );
    /// ```
    pub fn new(
        policy_net: M,
        config: DqnTrainingConfig,
        device: Device,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BOR>();
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let policy_net = policy_net.train();
        let policy_snapshot = policy_net.valid();
        let target_net = policy_snapshot.clone();
        let adam = config.optimizer.clone();
        let optimizer = match &config.clip_grad {
            Some(clip) => adam.with_grad_clipping(Some(clip.clone())).init(),
            None => adam.init(),
        };
        let exploration = EpsilonGreedy::from_config(&config);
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
            optimizer,
            buffer,
            exploration,
            config,
            device,
            plain_device,
            step: 0,
            gradient_updates: 0,
            loss_guard: FiniteLossGuard::new("dqn/loss"),
            reward_guard: FiniteRewardGuard::new("dqn/remember"),
            obs_guard: FiniteObsGuard::ingestion("dqn/remember"),
            act_obs_guard: FiniteObsGuard::act("dqn/act"),
            obs_scratch: Vec::new(),
            _action: PhantomData,
        })
    }

    /// Current exploration rate (`$\epsilon$`).
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        self.exploration.value()
    }

    /// Configured optimiser learning rate (DQN uses a fixed rate, no annealing).
    #[must_use]
    pub fn learning_rate(&self) -> f64 {
        self.config.learning_rate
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
    /// This is the counter [`DqnTrainingConfig::target_update`]'s cadence is
    /// read against (ADR 0059), and it is *not*
    /// [`step`](Self::step) — the two differ by `train_frequency` and by the
    /// `learning_starts` warm-up. It advances once per [`learn_step`] that gets
    /// as far as computing a loss, **including** one the non-finite-loss guard
    /// then skips (ADR 0056 §3): counting only applied updates would make the
    /// target cadence a function of run health, stretching it exactly when a
    /// run is diverging.
    ///
    /// Because it counts attempts rather than applications, it is only half the
    /// picture on an unhealthy run: pair it with
    /// [`skipped_updates`](Self::skipped_updates), which counts the attempts
    /// that never reached the optimizer.
    ///
    /// [`DqnTrainingConfig::target_update`]: crate::algorithms::dqn::dqn_config::DqnTrainingConfig::target_update
    /// [`learn_step`]: Self::learn_step
    #[must_use]
    pub fn gradient_updates(&self) -> usize {
        self.gradient_updates
    }

    /// Number of gradient updates skipped because the TD loss was non-finite
    /// (ADR 0056, ADR 0072).
    ///
    /// DQN has exactly one loss site, so this per-site counter *is* the agent's
    /// aggregate skip count — the canonical `skipped_updates` metric (ADR
    /// 0072). A non-zero value means the guard kept a `NaN`/`inf`
    /// loss out of the weights, but also that those attempts bought no learning:
    /// throughput was lost, and a persistently rising count is the signature of
    /// a diverging run (an exploding TD target, a learning rate past the stable
    /// regime), not a self-healing hiccup. The guard's `warn!` reports the same
    /// fact on a decade schedule; this accessor is its programmatic half, so a
    /// caller need not scrape log output.
    ///
    /// # Relationship to [`gradient_updates`](Self::gradient_updates)
    ///
    /// [`gradient_updates`](Self::gradient_updates) counts **attempts** and
    /// advances unconditionally, including on a skip (ADR 0059 §Decision 4);
    /// this counts the **subset of those attempts that was skipped**. So the
    /// number of updates that actually reached the optimizer is
    ///
    /// ```text
    /// applied = gradient_updates() - skipped_updates()
    /// ```
    ///
    /// and the subtraction can never underflow, because every skip is first
    /// counted as an attempt.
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
    /// supply, and `&` cannot perturb agent state. Compare
    /// [`inference_net`](Self::inference_net), which already returns an owned
    /// snapshot of the *policy* side.
    #[must_use]
    pub fn target_net(&self) -> &M {
        &self.target_net
    }

    fn policy(&self) -> &M {
        self.policy_net.get()
    }

    /// Checks a network output's action axis against `A::ACTION_COUNT`.
    ///
    /// Neither [`DqnModel`] nor [`DqnTrainingConfig`] binds the network's
    /// output width to `A::ACTION_COUNT`, so a mismatch would otherwise either
    /// panic inside [`DiscreteAction::from_index`] / Burn's `gather` or
    /// silently leave higher-index actions unreachable.
    ///
    /// # Panics
    ///
    /// Panics if `q_values` does not have `A::ACTION_COUNT` columns.
    fn assert_action_count(q_values: &Tensor<2>) {
        let [_, model_actions] = q_values.dims();
        assert!(
            model_actions == A::ACTION_COUNT,
            "DqnAgent: the model outputs {model_actions} actions, but \
             A::ACTION_COUNT is {}; build the model with the action type's count",
            A::ACTION_COUNT,
        );
    }

    /// `$\epsilon$`-greedy action selection.
    ///
    /// With probability `$\epsilon$` returns a uniformly random discrete action;
    /// otherwise runs the policy network on `obs` and returns the argmax.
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
            // greedy branch below delegates to `act_greedy`, which guards
            // itself, so a top-of-function check would count that branch twice.
            // The explore branch never reaches `act_greedy`, and it still needs
            // counting — the returned action does not come from the network, but
            // the step is just as unattributable, because the *next* observation
            // it produces comes from an environment already emitting NaN.
            let mut scratch = Vec::new();
            self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
            A::from_index(rng.random_range(0..A::ACTION_COUNT))
        } else {
            self.act_greedy(obs)
        }
    }

    /// Greedy (deterministic) action selection — the argmax over Q-values.
    ///
    /// Unlike [`act`](Self::act) this never explores, so it is the policy to use for evaluation: it
    /// reflects what the network has learned without the `$\epsilon$`-greedy exploration noise that
    /// floors at `epsilon_end`.
    ///
    /// # Non-finite observations
    ///
    /// A `NaN`/`$\pm\infty$` observation is **counted and warned about; the action is returned
    /// unchanged** (ADR 0067 §Decision 4). Do not "improve" this into a substitution or a fallback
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
    /// The `argmax` behaviour itself is deliberately **not** fixed here; this
    /// guard only makes it attributable.
    ///
    /// # Panics
    ///
    /// Panics if the policy network was lost to a panic inside an earlier
    /// optimizer step (such an agent is poisoned and must be rebuilt — see
    /// [`Slot`]), or if the model's output width disagrees with
    /// `A::ACTION_COUNT`.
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
    /// Panics if `net`'s output is not `(1, A::ACTION_COUNT)`. The message
    /// names both counts.
    // Action indices only. `assert_action_count` guarantees `q_values` has
    // `A::ACTION_COUNT` columns, so `argmax` yields a non-negative index below
    // `A::ACTION_COUNT` and the i64 -> usize narrowing can neither wrap nor
    // lose a sign. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    #[must_use]
    pub fn act_greedy_with(&self, net: &M, obs: &O) -> A {
        // Function-local scratch for the same `&self` / `Sync` reason as
        // `act_greedy`; same per-call allocation cost, same zero cost for the
        // integer-backed observation types.
        let mut scratch = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        let q_values: Tensor<2> = net.forward(batched);
        Self::assert_action_count(&q_values);
        let idx = q_values.argmax(1).into_scalar::<i64>();
        A::from_index(idx as usize)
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
    /// superset (ADR 0067 §Consequences).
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
    /// count: per ADR 0067 §Decision 4 the action was computed, returned to the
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

    /// Test-only view of the rewards currently held in the replay buffer,
    /// oldest first.
    ///
    /// Exists so the driven tests can assert the ADR 0065 invariant
    /// directly on buffer *contents*: no non-finite reward is ever resident,
    /// however the environment misbehaved. Mirrors
    /// [`replay_terminated_flags`](Self::replay_terminated_flags).
    #[cfg(test)]
    pub(crate) fn replay_rewards(&self) -> Vec<f32> {
        self.buffer.iter().map(|t| t.reward).collect()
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

    /// Runs one learning step: samples a batch uniformly, computes the Huber
    /// loss against the Bellman target, and updates the policy network.
    ///
    /// The target network is updated here and nowhere else: once the loss is
    /// computed, [`gradient_updates`](Self::gradient_updates) advances and
    /// [`TargetUpdate::fires_at`] decides whether this update moves the target
    /// (ADR 0059).
    ///
    /// Returns `None` if the agent does not yet have enough transitions to form a batch, or if the
    /// computed loss is non-finite (NaN/`$\pm$`Inf): in that case the backward pass, optimizer
    /// step, target update, and PER writeback are all skipped (ADR 0056) and
    /// [`skipped_updates`](Self::skipped_updates) advances, so the caller keeps its last healthy
    /// reported metrics rather than folding a NaN into them. The accompanying `warn!` fires on a
    /// decade schedule — skips 1, 10, 100, … — each line carrying the running total (ADR 0072 §1),
    /// so a run discarding 1% of its updates is distinguishable from one discarding 40%. The
    /// gradient-update counter advances even then, so the target cadence does not drift on a
    /// diverging run.
    ///
    /// [`TargetUpdate::fires_at`]: crate::target::TargetUpdate::fires_at
    ///
    /// # Panics
    ///
    /// Panics if the agent was poisoned by a panic *inside* a previous
    /// optimizer step — the one window in which the network is out of its
    /// `Slot`. Such an agent cannot be recovered and must be rebuilt; see
    /// `Slot` for why. The forward pass, the loss, and `backward` all run
    /// against a borrow of the network, so a panic in any of them leaves the
    /// agent fully usable.
    ///
    /// Also panics if the model's output width disagrees with
    /// `A::ACTION_COUNT` (the message names both counts), or if the replay
    /// buffer hands back an id that is no longer live. Sampling and lookup run
    /// under the same `&mut self`, so the latter can only fire if a
    /// `ReplayStrategy` implementation violates the contract that a freshly
    /// sampled id resolves.
    ///
    /// # Errors
    ///
    /// Returns a [`PolyakError`] if the target soft-update finds a
    /// parameter-topology mismatch between the policy and target networks (see
    /// `polyak_update`). Every in-tree target is
    /// cloned from its policy, so this cannot occur for agents built normally.
    // Config knobs are stored as f64 for ergonomics; every tensor in this crate is
    // f32. This is the intended narrowing point, and the values are hyperparameters
    // (rates, discounts, epsilons) where f32 has far more precision than the
    // schedules that produce them.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_lines
    )]
    pub fn learn_step(
        &mut self,
        rng: &mut (impl Rng + ?Sized),
    ) -> Result<Option<LearnOutcome>, PolyakError> {
        if !self.can_learn() {
            return Ok(None);
        }
        let batch_size = self.config.batch_size;
        // `$\beta$` is only consulted by prioritized replay; uniform ignores it. When PER is
        // enabled, evaluate the annealing schedule at the current step.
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
        let action_tensor: Tensor<2, Int> = action_tensor_1.unsqueeze_dim::<2>(1);

        let rewards_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(rewards, vec![batch_size]), &plain);
        let terminated_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(terminated, vec![batch_size]), &plain);

        // --- Forward ---
        //
        // Everything from here to `step_with` runs against a borrow of the
        // network, so a panic in the forward pass, the target computation, the
        // loss, or `backward` leaves `policy_net` populated and the agent usable.
        let q_all: Tensor<2> = self.policy().forward(obs_tensor);
        Self::assert_action_count(&q_all);
        let q_mean = q_all.clone().inner().mean().into_scalar::<f32>();
        let q_pred: Tensor<2> = q_all.gather(1, action_tensor);
        let q_pred_flat: Tensor<1> = q_pred.squeeze_dim::<1>(1);

        // --- Target ---
        let next_q_max_inner: Tensor<1> = if self.config.double_q {
            let next_q_target_inner: Tensor<2> = self.target_net.forward(next_tensor_inner.clone());
            Self::assert_action_count(&next_q_target_inner);
            let next_q_policy_inner: Tensor<2> = self.policy_snapshot.forward(next_tensor_inner);
            Self::assert_action_count(&next_q_policy_inner);
            let next_actions: Tensor<2, Int> = next_q_policy_inner.argmax(1);
            next_q_target_inner
                .gather(1, next_actions)
                .squeeze_dim::<1>(1)
        } else {
            let next_q_target_inner: Tensor<2> = self.target_net.forward(next_tensor_inner);
            Self::assert_action_count(&next_q_target_inner);
            next_q_target_inner.max_dim(1).squeeze_dim::<1>(1)
        };

        let target_inner: Tensor<1> = compute_target_q_values(
            rewards_inner,
            next_q_max_inner,
            terminated_inner,
            self.config.gamma as f32,
        );
        // Keep plain-device handles for PER priority writeback only when PER is
        // enabled, so uniform replay pays zero extra clones and PER TD errors
        // never build an autodiff graph.
        let per_inputs = self
            .buffer
            .is_prioritized()
            .then(|| (q_pred_flat.clone().inner(), target_inner.clone()));
        let target: Tensor<1> = target_inner.to_device(&device);

        // Per-sample `[batch]` Huber residual, reduced here rather than inside `forward`, so an
        // importance-sampling weight scales each sample before the mean (ADR 0050 §14). At
        // `$w \equiv 1$` (uniform replay) this is bit-identical to `forward(.., Reduction::Mean)`,
        // which burn-nn 0.21.0 implements as literally `forward_no_reduction(..).mean()`
        // (`loss/huber.rs:92-94`).
        let per_sample_loss = HuberLossConfig::new(1.0)
            .init()
            .forward_no_reduction(q_pred_flat, target);
        let loss_tensor = reduce_weighted_loss(per_sample_loss, &batch, &device);
        let loss_value = loss_tensor.clone().inner().into_scalar::<f32>();

        // An optimizer step is now attempted, so the cadence counter advances —
        // unconditionally, BEFORE the non-finite-loss guard below (ADR 0059 §4,
        // matching SAC/DDPG/TD3). Counting only *applied* updates would make
        // the target-update rhythm a function of run health: a diverging run
        // emitting non-finite losses would advance the cadence more slowly
        // exactly when stability matters most.
        self.gradient_updates += 1;

        // ADR 0056: `loss_value` is already host-resident, so the
        // finiteness check costs no extra sync. A non-finite loss skips
        // `backward()`, the optimizer step, the target soft-update, and the PER
        // writeback (Burn would otherwise fold NaN into the weights silently),
        // and returns `None` — the caller keeps its last healthy reported
        // loss/q-mean rather than advancing them with a NaN, and never counts
        // this as an applied update. The `warn!` is the surfacing mechanism.
        if !self.loss_guard.check(loss_value) {
            return Ok(None);
        }

        let grads = loss_tensor.backward();
        // `from_grads` takes `&M` and returns an owned, lifetime-free value, so
        // NLL ends the borrow here — the only window in which the module is out
        // of the slot is the `Optimizer::step` call inside `step_with`.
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

        // PER priority writeback (Schaul Alg. 1 lines 11-12): the DQN priority signal is the
        // per-sample TD error `$\delta = q_{pred} - \text{target}$`; the buffer applies
        // `$p = \lvert\delta\rvert + \epsilon$`. Runs on the plain device and is skipped completely
        // for uniform replay. The writeback never enters the target computation — `$\delta$` is
        // read here only after the gradient step.
        if let Some((q_pred_per, target_per)) = per_inputs {
            let td = q_pred_per - target_per;
            let td_host: Vec<f32> = td
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("finite TD errors read to host");
            if let Err(err) = self
                .buffer
                .update_priorities_from_td_errors(batch.ids(), &td_host)
            {
                tracing::warn!(
                    ?err,
                    "skipping PER priority writeback: non-finite TD error (diverging network)"
                );
            }
        }

        let outcome = LearnOutcome {
            loss: loss_value,
            q_mean,
        };
        self.log_update(outcome);
        Ok(Some(outcome))
    }

    /// Emits the per-update training statistics on the update-rate target
    /// ([`UPDATE_TARGET`]): every field but `step` is a metric under `rl/`.
    ///
    /// None of [`emit_metrics`](Agent::emit_metrics)'s counters are repeated
    /// here.
    fn log_update(&self, outcome: LearnOutcome) {
        let q_mean = outcome.q_mean.is_finite().then_some(outcome.q_mean);
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/loss" = outcome.loss,
            "rl/q_mean" = q_mean,
            "rl/epsilon" = self.epsilon(),
            "dqn update",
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
/// ([`step`](DqnAgent::step)), then `rl/gradient_updates`,
/// `rl/skipped_updates`, `rl/dropped_transitions`,
/// `rl/dropped_observations` and `rl/degenerate_action_selections`, each
/// what the accessor of that name returns.
impl<M, O, A, const BOR: usize> Agent<O, A> for DqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR>,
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
    use crate::algorithms::shared::{params_are_plain, params_train};
    use rlevo_core::config::ConstraintKind;

    use burn::module::{Module, ModuleMapper, Param};
    use burn::nn::{Linear, LinearConfig};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::base::Action;
    use rlevo_core::base::Observation;
    use serde::{Deserialize, Serialize};

    use crate::replay::PrioritizedReplaySettings;
    use crate::target::TargetUpdate;

    type TestAgent = DqnAgent<TestNet, TestObs, TestAction, 2>;

    /// Minimal two-in/two-out linear Q-network used by the target-sync tests.
    ///
    /// Weights are set to a caller-chosen constant so "policy differs from
    /// target" is provable by inspection rather than by luck of the seed.
    #[derive(Module, Debug)]
    struct TestNet {
        linear: Linear,
    }

    impl TestNet {
        /// Builds a bias-free 2x2 linear layer whose every weight equals `value`.
        fn constant(device: &Device, value: f32) -> Self {
            let linear: Linear = LinearConfig::new(2, 2).with_bias(false).init(device);
            let weight: Tensor<2> =
                Tensor::from_data(TensorData::new(vec![value; 4], vec![2, 2]), device);
            Self {
                linear: Linear {
                    weight: Param::from_tensor(weight),
                    ..linear
                },
            }
        }
    }

    /// Reads a network's weight tensor back to the host for exact comparison.
    fn weights(net: &TestNet) -> Vec<f32> {
        net.linear
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("weight tensor is float data")
    }

    impl DqnModel<2> for TestNet {
        fn forward(&self, observations: Tensor<2>) -> Tensor<2> {
            self.linear.forward(observations)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct TestObs([f32; 2]);

    impl Observation for TestObs {
        const SHAPE: &'static [usize] = &[2];
    }

    impl HostRow for TestObs {
        fn write_host_row(&self, buf: &mut Vec<f32>) {
            buf.extend_from_slice(&self.0);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestAction(usize);

    impl Action for TestAction {
        fn is_valid(&self) -> bool {
            self.0 < 2
        }
    }

    impl DiscreteAction for TestAction {
        const ACTION_COUNT: usize = 2;

        fn from_index(index: usize) -> Self {
            assert!(index < Self::ACTION_COUNT, "action index out of range");
            Self(index)
        }

        fn to_index(&self) -> usize {
            self.0
        }
    }

    /// Builds a prioritized-replay agent primed with four transitions and
    /// `learning_starts = 0`, so a single `learn_step` runs immediately.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn primed_prioritized_agent() -> TestAgent {
        let device = Device::flex();
        let config = DqnTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.05,
            prioritized_replay: Some(PrioritizedReplaySettings {
                beta_anneal_steps: 100,
                ..PrioritizedReplaySettings::default()
            }),
            ..Default::default()
        };
        let policy: TestNet = TestNet::constant(&device, 0.5);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        for i in 0..4usize {
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % 2),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    #[test]
    fn test_dqn_agent_defaults_to_uniform_replay() {
        let device = Device::flex();
        let agent = TestAgent::new(
            TestNet::constant(&device, 0.5),
            DqnTrainingConfig::default(),
            device,
        )
        .expect("default config is valid");
        assert!(
            !agent.buffer.is_prioritized(),
            "the default config must keep uniform replay (PER is opt-in)"
        );
    }

    #[test]
    fn test_dqn_agent_prioritized_opt_in_selects_prioritized_replay() {
        let agent = primed_prioritized_agent();
        assert!(
            agent.buffer.is_prioritized(),
            "a Some(prioritized_replay) config must select the prioritized buffer"
        );
    }

    /// The feedback edge: after a learn step, the sampled transitions' priorities
    /// have been rewritten from the initial running-max seed, so the total
    /// sampling mass moves. A uniform buffer's `learn_step` cannot do this.
    #[test]
    fn test_dqn_agent_priority_writeback_runs_after_learn_step() {
        let mut agent = primed_prioritized_agent();
        let before = agent
            .buffer
            .as_prioritized()
            .expect("prioritized")
            .total_priority();
        let mut rng = StdRng::seed_from_u64(7);
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent with learning_starts = 0 learns");
        let after = agent
            .buffer
            .as_prioritized()
            .expect("prioritized")
            .total_priority();
        assert!(
            (after - before).abs() > 1e-9,
            "the |δ| priority writeback must change the sampling mass: {before} -> {after}"
        );
    }

    // -------- non-finite-loss guard (ADR 0056) --------

    /// Replaces every float parameter of a module with `NaN`, simulating a
    /// policy network that has diverged to non-finite weights — the realistic
    /// source of a non-finite TD loss. Applied to a *clone* so the live net's
    /// `ParamId`s are preserved and the target pairing stays valid.
    struct NanInjector;

    impl ModuleMapper for NanInjector {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.mul_scalar(f32::NAN), mapper)
        }
    }

    /// Builds a uniform-replay agent primed with four transitions and
    /// `learning_starts = 0`, so each `learn_step` runs immediately. `rule` is
    /// the target-update rule under test; the target network is `policy.valid()`
    /// (built by `DqnAgent::new`), so its `ParamId`s match and `polyak_update`
    /// can pair them.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    fn primed_uniform_agent_with(rule: TargetUpdate) -> TestAgent {
        let device = Device::flex();
        let config = DqnTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.05,
            target_update: rule,
            ..Default::default()
        };
        let policy: TestNet = TestNet::constant(&device, 0.5);
        let mut agent = TestAgent::new(policy, config, device).expect("valid config");
        for i in 0..4usize {
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % 2),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    /// The default-configured fixture: `polyak(0.005, 1)`, i.e. a soft update
    /// on every gradient step, so a skipped step is provable by the target
    /// network staying untouched.
    fn primed_uniform_agent() -> TestAgent {
        let agent = primed_uniform_agent_with(DqnTrainingConfig::default().target_update);
        assert_eq!(
            agent.config.target_update,
            TargetUpdate::polyak(0.005, 1),
            "the soft target update must be live on every gradient update"
        );
        agent
    }

    /// A non-finite TD loss must skip the whole learn step: `backward`, the
    /// optimizer step, and the soft target sync (ADR 0056). Diverging the
    /// policy net to NaN forces a NaN loss; the guard must fire, `learn_step`
    /// must return `None`, the target must stay untouched and finite, and the
    /// agent must remain usable.
    #[test]
    fn test_dqn_agent_nonfinite_loss_skips_step_and_warns() {
        let mut agent = primed_uniform_agent();
        // The target net is the healthy sibling: a skipped step leaves it intact.
        let target_before = weights(&agent.target_net);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        let outcome = agent.learn_step(&mut rng).expect("no polyak error");

        assert!(
            outcome.is_none(),
            "a non-finite TD loss must skip the step and return None"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the one non-finite TD loss must be counted as exactly one skipped \
             update — not zero (guard never fired) and not more than one (a \
             single learn_step must not double-count)"
        );
        assert_eq!(
            weights(&agent.target_net),
            target_before,
            "the soft target update must be skipped, leaving the target untouched"
        );
        assert!(
            weights(&agent.target_net).iter().all(|w| w.is_finite()),
            "the target net must stay finite — the policy NaN must not reach it"
        );
        // The agent is still usable: action selection returns a valid action.
        let action = agent.explore(&TestObs([0.2, -0.2]), &mut rng);
        assert!(
            action.is_valid(),
            "act must still return a valid action after a skipped step"
        );
    }

    /// ADR 0072: the skip counter must *count*, not latch. Three consecutive
    /// poisoned `learn_step`s must read back as exactly three skips — a `1`
    /// here would be the bool-to-counter mistranslation (a latched "it
    /// happened" flag widened to `u64`), which is invisible to any single-skip
    /// test. The attempt counter must track it one-for-one on an all-poisoned
    /// run: `applied = gradient_updates() - skipped_updates() = 0`, i.e.
    /// attempts advanced (ADR 0059 §Decision 4) and none of them was applied.
    #[test]
    fn test_dqn_agent_counts_repeated_loss_skips() {
        const SKIPS: usize = 3;

        let mut agent = primed_uniform_agent();
        let target_before = weights(&agent.target_net);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        for i in 1..=SKIPS {
            assert!(
                agent
                    .learn_step(&mut rng)
                    .expect("no polyak error")
                    .is_none(),
                "skip #{i}: a non-finite TD loss must still skip the step — the \
                 skip must never latch off after the first occurrence"
            );
            assert_eq!(
                agent.skipped_updates(),
                i as u64,
                "after {i} poisoned learn_step(s) the counter must read {i}"
            );
        }

        assert_eq!(
            agent.skipped_updates(),
            SKIPS as u64,
            "every one of the three non-finite losses must be counted"
        );
        assert_eq!(
            agent.gradient_updates(),
            SKIPS,
            "each skipped step still counts as an attempt (ADR 0059 §Decision 4)"
        );
        assert_eq!(
            agent.gradient_updates() as u64 - agent.skipped_updates(),
            0,
            "applied = attempts − skips must be zero on an all-poisoned run"
        );
        assert_eq!(
            weights(&agent.target_net),
            target_before,
            "no optimizer step ran, so no soft target update may have run either"
        );
    }

    /// Agent-level guard for ADR 0057: when the target soft-update
    /// fails inside `learn_step` because the target network carries independent
    /// `ParamId`s, the agent must (a) surface the failure as
    /// `PolyakError::MissingActive(_)` and (b) leave its
    /// `target_net` field byte-identical — no silent hard-sync onto the live
    /// network. The unit tests in `utils.rs` prove `polyak_update` itself
    /// returns `Err` without mutating; this proves the agent propagates that
    /// `Err` through `?` *before* the `self.target_net = …` reassignment.
    #[test]
    fn test_dqn_agent_soft_update_err_leaves_target_untouched() {
        let mut agent = primed_uniform_agent();
        assert_eq!(
            agent.config.target_update.every(),
            1,
            "the target update must fire on this learn step for this path to run"
        );

        // Inject a target built independently of the policy: `TestNet::constant`
        // mints fresh `ParamId`s, so its weight id has no counterpart in the
        // policy net and `polyak_update` must reject it — a *topology* mismatch,
        // not merely a value divergence.
        let device = Device::flex();
        let foreign_target: TestNet = TestNet::constant(&device, 2.0);
        agent.target_net = foreign_target;

        // Byte-for-byte snapshot of the target field before the failed step.
        let target_before = weights(&agent.target_net);

        let mut rng = StdRng::seed_from_u64(0);
        let err = agent
            .learn_step(&mut rng)
            .expect_err("an independently-minted target must fail the soft update");

        assert!(
            matches!(err, PolyakError::MissingActive(_)),
            "a foreign target param must surface as \
             PolyakError::MissingActive(_); got {err:?}"
        );
        assert_eq!(
            weights(&agent.target_net),
            target_before,
            "a failed soft update must leave the target field untouched — no silent hard-sync"
        );
    }

    // -------- target-update cadence (ADR 0058 / 0059) --------
    //
    // These four replace the pair of `sync_target` tests that pinned the
    // two-mechanism gate (`sync_target_is_noop_when_tau_positive` /
    // `..._hard_copies_when_tau_zero`). `sync_target` is gone: the cadence gate
    // now lives inside `learn_step`, so the same properties are asserted
    // against gradient updates instead of env steps, and `TargetUpdate::hard(n)`
    // expresses what `tau = 0.0, target_update_frequency = n` used to.
    //
    // All four assert on parameter tensors, via `target_net()`, not on
    // Q-values: a greedy action is a lossy argmax of the weights and would
    // agree under both correct and defective behaviour — the reason the
    // double-update defect survived its first test suite.

    /// The behaviour-preserving default: at `polyak(0.005, 1)` the target moves on **every** learn
    /// step, by exactly `$\tau$` toward the post-step policy.
    #[test]
    fn test_dqn_agent_polyak_default_moves_target_on_every_learn_step() {
        let mut agent = primed_uniform_agent();
        let tau = 0.005_f32;
        let mut rng = StdRng::seed_from_u64(3);

        for update in 1..=3_usize {
            let target_before = weights(agent.target_net());
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent with learning_starts = 0 learns");
            assert_eq!(
                agent.gradient_updates(),
                update,
                "one attempted optimizer step is one gradient update"
            );

            let policy_after = weights(agent.policy());
            let target_after = weights(agent.target_net());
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
            assert_ne!(
                target_after, target_before,
                "update {update}: τ = 0.005 must actually move the target"
            );
        }
    }

    /// At `hard(n)` the target is frozen between firings and becomes an exact
    /// copy of the policy at one. This is the property the old
    /// `tau = 0.0` + `target_update_frequency = n` pair expressed, now counted
    /// in gradient updates rather than env steps.
    #[test]
    fn test_dqn_agent_hard_cadence_holds_target_between_firings_then_copies() {
        let mut agent = primed_uniform_agent_with(TargetUpdate::hard(3));
        let mut rng = StdRng::seed_from_u64(4);
        let initial = weights(agent.target_net());

        // Updates 1 and 2 are not multiples of 3: the target must not move.
        for update in 1..=2_usize {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("a primed agent learns");
            assert_eq!(agent.gradient_updates(), update);
            assert_eq!(
                weights(agent.target_net()),
                initial,
                "update {update} is not a multiple of 3 — the target must be untouched"
            );
        }
        assert_ne!(
            weights(agent.policy()),
            initial,
            "precondition: the policy must have moved, or the copy below is vacuous"
        );

        // Update 3 fires: `$\tau$` = 1.0 degenerates the blend to a copy.
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a primed agent learns");
        assert_eq!(agent.gradient_updates(), 3);
        assert_eq!(
            weights(agent.target_net()),
            weights(agent.policy()),
            "at a firing, hard(3) must copy the post-step policy exactly"
        );
    }

    /// ADR 0059 §4, the subtle one: the counter must advance even when the
    /// non-finite-loss guard skips the optimizer step, or a diverging run
    /// silently stretches the target cadence. Pinned by driving one skipped
    /// step and one healthy step through `hard(2)`: the skip consumes update 1,
    /// so the healthy step lands on update 2 and fires.
    #[test]
    fn test_dqn_agent_gradient_counter_advances_through_a_nonfinite_loss_skip() {
        let mut agent = primed_uniform_agent_with(TargetUpdate::hard(2));
        let healthy_policy = agent.policy().clone();
        let target_before = weights(agent.target_net());
        let mut rng = StdRng::seed_from_u64(5);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);
        assert!(
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .is_none(),
            "a non-finite loss must skip the step"
        );
        assert_eq!(
            agent.gradient_updates(),
            1,
            "the counter must advance on a skipped step (ADR 0059 §4) — gating it \
             on a successful step would let the cadence drift on a diverging run"
        );
        // The executable form of ADR 0059 §Decision 4 ∧ ADR 0072: attempts advanced and *none* was
        // applied — `$\text{applied} = 1 - 1 = 0$`.
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the same attempt must also be counted as a skip, so that \
             gradient_updates() − skipped_updates() = 0 applied updates"
        );
        assert_eq!(
            weights(agent.target_net()),
            target_before,
            "update 1 is not a multiple of 2, and the step was skipped anyway"
        );

        // Restore a healthy policy; the next attempt is update 2, which fires.
        agent.policy_snapshot = healthy_policy.valid();
        agent.policy_net = Slot::new(healthy_policy);
        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("a healthy primed agent learns");
        assert_eq!(agent.gradient_updates(), 2);
        assert_eq!(
            agent.skipped_updates(),
            1,
            "a healthy step must not increment the skip counter: 2 attempts − 1 \
             skip = 1 applied update"
        );
        assert_eq!(
            weights(agent.target_net()),
            weights(agent.policy()),
            "the skipped attempt still consumed update 1, so the healthy step is \
             update 2 and hard(2) fires on it"
        );
    }

    /// The counter is *not* the env-step counter: `remember` must not move
    /// it, and a `learn_step` that cannot learn must not either. If these two
    /// drifted together the ADR 0059 unit change would be invisible.
    #[test]
    fn test_dqn_agent_gradient_counter_is_not_the_env_step_counter() {
        let mut agent = primed_uniform_agent();
        let before = agent.step();
        for _ in 0..5 {
            agent.remember(
                TestObs([0.0, 0.0]),
                &TestAction(0),
                1.0,
                TestObs([1.0, 0.0]),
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
        let mut starved = primed_uniform_agent_with(TargetUpdate::polyak(0.005, 1));
        starved.config.batch_size = 1_000;
        let mut rng = StdRng::seed_from_u64(6);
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

    // ---- ADR 0065: non-finite reward is dropped at ingestion ----
    //
    // Every off-policy agent needs its OWN copy of this test. The defect had
    // six sites, not the four originally named, precisely because C51 and
    // QR-DQN were added by copying an unguarded `remember` and no shared test
    // noticed. A per-file test is what makes agent #7's author notice.

    #[test]
    fn test_dqn_agent_remember_drops_a_nonfinite_reward() {
        let device = Device::flex();
        let mut agent = TestAgent::new(
            TestNet::constant(&device, 0.5),
            DqnTrainingConfig::default(),
            device,
        )
        .expect("default config is valid");

        agent.remember(
            TestObs([0.0, 0.0]),
            &TestAction(0),
            f32::NAN,
            TestObs([1.0, 0.0]),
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
            TestObs([1.0, 0.0]),
            &TestAction(1),
            1.0,
            TestObs([2.0, 0.0]),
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

    /// A deliberately NaN-emitting observation.
    ///
    /// `TestObs`'s `write_host_row` copies its array verbatim, so this row
    /// reaches `row_is_finite` with the `NaN` intact — the check is on the host
    /// row, *before* `to_tensor`, which is the only place the failure is
    /// visible at all.
    fn nan_obs() -> TestObs {
        TestObs([f32::NAN, 0.0])
    }

    fn obs_guard_agent() -> TestAgent {
        let device = Device::flex();
        TestAgent::new(
            TestNet::constant(&device, 0.5),
            DqnTrainingConfig::default(),
            device,
        )
        .expect("default config is valid")
    }

    #[test]
    fn test_dqn_agent_remember_drops_a_nonfinite_obs() {
        let mut agent = obs_guard_agent();

        agent.remember(
            nan_obs(),
            &TestAction(0),
            1.0,
            TestObs([1.0, 0.0]),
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
            TestObs([0.0, 0.0]),
            &TestAction(1),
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
            TestObs([1.0, 0.0]),
            &TestAction(1),
            1.0,
            TestObs([2.0, 0.0]),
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
    fn test_dqn_agent_remember_counts_a_doubly_bad_transition_as_a_reward_drop_only() {
        let mut agent = obs_guard_agent();

        agent.remember(
            nan_obs(),
            &TestAction(0),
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
    fn test_dqn_agent_act_reports_a_nonfinite_obs_and_still_returns_an_action() {
        let agent = obs_guard_agent();
        let mut rng = StdRng::seed_from_u64(7);

        let action = agent.explore(&nan_obs(), &mut rng);
        assert!(
            action.is_valid(),
            "ADR 0067 §Decision 4: the action is returned unchanged, not substituted"
        );
        assert_eq!(
            agent.degenerate_action_selections(),
            1,
            "`act` must count the degenerate selection on either ε-branch"
        );

        let action = agent.act_greedy(&nan_obs());
        assert!(action.is_valid(), "act_greedy must still return an action");
        assert_eq!(
            agent.degenerate_action_selections(),
            2,
            "`act_greedy` is its own site and must count"
        );

        let net = agent.inference_net();
        let action = agent.act_greedy_with(&net, &nan_obs());
        assert!(
            action.is_valid(),
            "act_greedy_with must still return an action"
        );
        assert_eq!(
            agent.degenerate_action_selections(),
            3,
            "`act_greedy_with` is its own site and must count"
        );

        agent.act_greedy(&TestObs([0.5, -0.5]));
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
    fn test_dqn_agent_new_rejects_out_of_range_replay_buffer_capacity() {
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
            let config = DqnTrainingConfig {
                replay_buffer_capacity: capacity,
                ..DqnTrainingConfig::default()
            };
            let Err(err) = TestAgent::new(TestNet::constant(&device, 0.5), config, device) else {
                panic!("capacity {capacity} must be rejected, not allocated");
            };
            assert_eq!(err.config, "DqnTrainingConfig");
            assert_eq!(err.field, "replay_buffer_capacity");
            assert_eq!(err.kind, kind);
        }
    }

    /// The target path never tracks. Autodiff is device state in Burn 0.22, so
    /// no type keeps the target network off the graph: the target must hold plain parameters
    /// after construction and after a learn step's Polyak update, while
    /// the policy trains.
    #[test]
    fn test_dqn_agent_target_path_is_never_tracked() {
        let mut agent = primed_uniform_agent();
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
        // Element-wise: this fixture's equal weights make a summed checksum
        // cancel (see `weights`).
        let target_before = weights(agent.target_net());
        let snapshot_before = weights(&agent.policy_snapshot);
        let mut rng = StdRng::seed_from_u64(0);
        agent.learn_step(&mut rng).expect("learn").expect("a step");
        assert_ne!(
            weights(agent.target_net()),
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
            weights(&agent.policy_snapshot),
            snapshot_before,
            "the policy snapshot must refresh after a gradient step"
        );
        assert_eq!(
            weights(&agent.policy_snapshot),
            weights(&agent.policy().valid()),
            "the cached policy snapshot must match the live policy weights"
        );
        assert!(
            params_are_plain(&agent.inference_net()),
            "`inference_net` is a plain snapshot"
        );
    }

    #[test]
    fn test_dqn_agent_act_greedy_uses_plain_device_without_autodiff() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Module, Debug)]
        struct TestPlainAssertNet {
            inner: TestNet,
            #[module(skip)]
            require_plain: Arc<AtomicBool>,
            #[module(skip)]
            calls: Arc<AtomicUsize>,
        }

        impl DqnModel<2> for TestPlainAssertNet {
            fn forward(&self, observations: Tensor<2>) -> Tensor<2> {
                if self.require_plain.load(Ordering::Relaxed) {
                    assert!(
                        !observations.device().is_autodiff(),
                        "DQN greedy inference must run on the plain device without autodiff"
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
            inner: TestNet::constant(&device, 1.0),
            require_plain: Arc::clone(&require_plain),
            calls: Arc::clone(&calls),
        };
        let mut agent = DqnAgent::<TestPlainAssertNet, TestObs, TestAction, 2>::new(
            net,
            DqnTrainingConfig::default(),
            device,
        )
        .expect("valid config");
        agent.set_training(false);

        require_plain.store(true, Ordering::Relaxed);
        let obs = TestObs([0.5, -0.25]);
        let mut rng = StdRng::seed_from_u64(0);
        let act_eval = agent.act(&obs, &mut rng);
        let snap = agent.inference_net();
        let act_with = agent.act_greedy_with(&snap, &obs);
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

    #[derive(Module, Debug)]
    struct WideNet {
        linear: Linear,
    }

    impl DqnModel<2> for WideNet {
        fn forward(&self, observations: Tensor<2>) -> Tensor<2> {
            self.linear.forward(observations)
        }
    }

    fn agent_with_mismatched_action_count(
        out_actions: usize,
    ) -> DqnAgent<WideNet, TestObs, TestAction, 2> {
        let device = Device::flex();
        let net = WideNet {
            linear: LinearConfig::new(2, out_actions).init(&device),
        };
        let config = DqnTrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            ..Default::default()
        };
        let mut agent = DqnAgent::new(net, config, device).expect("valid config");
        for i in 0..4 {
            // Small loop bound, exact in f32.
            #[allow(clippy::cast_precision_loss)]
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % TestAction::ACTION_COUNT),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    #[test]
    #[should_panic(expected = "the model outputs 3 actions, but A::ACTION_COUNT is 2")]
    fn test_dqn_act_greedy_names_a_model_and_action_mismatch() {
        let agent = agent_with_mismatched_action_count(3);
        let _ = agent.act_greedy(&TestObs([0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "the model outputs 1 actions, but A::ACTION_COUNT is 2")]
    fn test_dqn_act_greedy_with_names_a_narrow_model_and_action_mismatch() {
        let agent = agent_with_mismatched_action_count(1);
        let snap = agent.inference_net();
        let _ = agent.act_greedy_with(&snap, &TestObs([0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "the model outputs 3 actions, but A::ACTION_COUNT is 2")]
    fn test_dqn_learn_step_names_a_model_and_action_mismatch() {
        let mut agent = agent_with_mismatched_action_count(3);
        let _ = agent.learn_step(&mut StdRng::seed_from_u64(0));
    }

    #[test]
    fn test_dqn_learn_step_returns_finite_outcome_for_vanilla_and_double_q() {
        for double_q in [false, true] {
            let device = Device::flex();
            let config = DqnTrainingConfig {
                batch_size: 2,
                learning_starts: 0,
                double_q,
                ..Default::default()
            };
            let mut agent: TestAgent =
                DqnAgent::new(TestNet::constant(&device, 0.5), config, device)
                    .expect("valid config");
            for i in 0..4 {
                // Small loop bound, exact in f32.
                #[allow(clippy::cast_precision_loss)]
                let x = i as f32;
                agent.remember(
                    TestObs([x, 1.0]),
                    &TestAction(i % 2),
                    1.0,
                    TestObs([x + 1.0, 1.0]),
                    EpisodeStatus::Running,
                );
            }
            let outcome = agent
                .learn_step(&mut StdRng::seed_from_u64(0))
                .expect("polyak ok")
                .expect("step ran");
            assert!(
                outcome.loss.is_finite() && outcome.loss >= 0.0,
                "double_q={double_q}: loss must be finite and non-negative, got {}",
                outcome.loss
            );
            assert!(
                outcome.q_mean.is_finite(),
                "double_q={double_q}: q_mean must be finite, got {}",
                outcome.q_mean
            );
        }
    }
}

#[cfg(test)]
mod driven_tests {
    use super::*;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use crate::algorithms::dqn::dqn_model::MlpQNetwork;
    use crate::test_support::{
        DiscreteMaskEnv, MaskDiscreteAction, MaskObservation, drive, flat_net,
    };

    /// Episodes end every `PERIOD` steps; `STEPS` spans three whole episodes.
    const PERIOD: usize = 3;
    const STEPS: usize = 9;

    /// Drives the agent through its `Agent` hooks against a clock env whose
    /// episodes all end with `end_status`, and returns the bootstrap masks
    /// it stored.
    ///
    /// `learning_starts` is pushed past the step budget so no gradient step
    /// ever runs — this guard is about *which predicate reaches `remember`*,
    /// not about learning.
    fn recorded_masks(end_status: EpisodeStatus) -> Vec<bool> {
        let device = Device::flex();
        let config = DqnTrainingConfig {
            learning_starts: 1_000_000,
            replay_buffer_capacity: 64,
            ..DqnTrainingConfig::default()
        };
        let net = flat_net(&device);
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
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
    fn test_dqn_on_transition_termination_sets_bootstrap_mask() {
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
    fn test_dqn_on_transition_truncation_leaves_bootstrap_mask_clear() {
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

    /// The regression test guarding that a single non-finite reward emitted
    /// mid-run must never reach the replay buffer.
    ///
    /// Nothing caught the original defect because no test had ever asserted
    /// anything about buffer *contents*. The cross-crate suites assert
    /// `*_produces_finite_rewards` — the *environment's* output, i.e. the input
    /// side of this very boundary — and the reproducibility suites assert
    /// same-seed self-consistency, which a deterministic `NaN` satisfies
    /// perfectly. This asserts the output side.
    #[test]
    fn test_dqn_on_transition_drops_a_nonfinite_reward_without_panicking() {
        /// The one step (1-based, from construction) whose reward is `NaN`.
        const NAN_STEP: usize = 4;

        let device = Device::flex();
        let config = DqnTrainingConfig {
            learning_starts: 1_000_000,
            replay_buffer_capacity: 64,
            ..DqnTrainingConfig::default()
        };
        let net = flat_net(&device);
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
            net, config, device,
        )
        .expect("default config is valid");
        let mut env =
            DiscreteMaskEnv::new(PERIOD, EpisodeStatus::Truncated).with_nan_reward_at(NAN_STEP);
        let mut rng = StdRng::seed_from_u64(7);

        // (a) rules.md, Error Handling: never panic in response to user-supplied runtime
        // data. An environment's reward is exactly that.
        drive(&mut env, &mut agent, STEPS, &mut rng);

        // (b) the drop is counted and visible through the public accessor.
        assert_eq!(
            agent.dropped_transitions(),
            1,
            "exactly one of the {STEPS} steps emitted a non-finite reward"
        );

        // (c) the invariant that actually matters: nothing non-finite is
        // resident in the buffer, so no minibatch can ever be poisoned.
        let rewards = agent.replay_rewards();
        assert_eq!(
            rewards.len(),
            STEPS - 1,
            "every step but the poisoned one must have been stored; got {rewards:?}"
        );
        assert!(
            rewards.iter().all(|r| r.is_finite()),
            "no non-finite reward may be resident in the replay buffer; got {rewards:?}"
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
    fn test_dqn_act_explores_while_training_and_is_greedy_after() {
        let device = Device::flex();
        let config = DqnTrainingConfig::default();
        let net = flat_net(&device);
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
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
    fn test_dqn_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_counters};

        let device = Device::flex();
        let config = DqnTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..DqnTrainingConfig::default()
        };
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
            flat_net(&device),
            config,
            device,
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
    /// `rl/{epsilon,loss,q_mean}` as finite numbers, stays silent during
    /// warm-up, and stays silent when a non-finite loss skips the update.
    #[test]
    fn test_dqn_update_event_emits_metrics_and_is_silent_on_warmup_or_skip() {
        use crate::test_support::{capture_update_events, metric_names};
        use burn::module::{Module, ModuleMapper, Param};

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = DqnTrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..DqnTrainingConfig::default()
        };
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
            flat_net(&device),
            config,
            device,
        )
        .expect("valid config");
        let mut env = DiscreteMaskEnv::new(PERIOD, EpisodeStatus::Terminated);
        let mut rng = StdRng::seed_from_u64(11);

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
                ["rl/epsilon", "rl/loss", "rl/q_mean"],
                "DQN update event must emit the exact rl/* schema"
            );
            assert!(
                event.not_numbers.is_empty(),
                "all DQN update fields must be numeric, got {:?}",
                event.not_numbers
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "all DQN update metrics must be finite: {event:?}"
            );
        }

        // Poison the policy network so the next learn_step skips and returns None.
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
            "skipped DQN learn_step must emit no rlevo::update event, got {skipped:?}"
        );
    }

    /// Multi-row staging content test (#374): pins that `obs_flat` reaches the
    /// autodiff policy pass and `next_flat` reaches the plain target pass with
    /// exact row-by-row `(obs[i], next_obs[i])` pairing and element order.
    #[test]
    fn test_dqn_learn_step_stages_multi_row_obs_and_next_obs_in_paired_order() {
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};

        type ForwardLog = Arc<Mutex<Vec<(bool, Vec<f32>)>>>;

        #[derive(burn::module::Module, Debug)]
        struct SpyQNet {
            inner: MlpQNetwork,
            #[module(skip)]
            seen: ForwardLog,
        }

        impl DqnModel<2> for SpyQNet {
            fn forward(&self, observations: Tensor<2>) -> Tensor<2> {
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
        let seen = Arc::new(Mutex::new(Vec::new()));
        let net = SpyQNet {
            inner: flat_net(&device),
            seen: Arc::clone(&seen),
        };
        let config = DqnTrainingConfig {
            learning_starts: 0,
            batch_size: 4,
            train_frequency: 1,
            replay_buffer_capacity: 16,
            ..DqnTrainingConfig::default()
        };
        let mut agent =
            DqnAgent::<SpyQNet, MaskObservation, MaskDiscreteAction, 2>::new(net, config, device)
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
            assert_eq!(
                obs_vals[2 * row + 1],
                k * 10.0,
                "obs row {row} second feature must stay paired with its first feature"
            );
            assert_eq!(
                next_vals[2 * row],
                -k,
                "next_obs row {row} must match obs row {row}'s paired transition"
            );
            assert_eq!(
                next_vals[2 * row + 1],
                -k * 10.0,
                "next_obs row {row} second feature must match its paired transition"
            );
            distinct_ids.insert(k.to_bits());
        }
        assert!(
            distinct_ids.len() >= 2,
            "multi-row staging test must sample at least two distinct transitions"
        );
    }

    /// Pins DQN replay-buffer FIFO eviction at capacity, `can_learn` gating
    /// when `step >= learning_starts` but `buffer_len < batch_size`, and
    /// `should_train` cadence gating on `train_frequency` (#176).
    #[test]
    fn test_dqn_orchestration_eviction_can_learn_and_train_frequency() {
        let device = Device::flex();
        let config = DqnTrainingConfig {
            replay_buffer_capacity: 4,
            batch_size: 3,
            learning_starts: 4,
            train_frequency: 3,
            ..DqnTrainingConfig::default()
        };
        let mut agent = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
            flat_net(&device),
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

        // Step 4: non-finite reward advances `step` to 4 without storing.
        agent.remember(obs, &act, f32::NAN, obs, EpisodeStatus::Running);
        assert_eq!(agent.step(), 4, "dropped transition still counts as a step");
        assert_eq!(agent.buffer_len(), 3, "dropped transition is not stored");
        assert!(
            !agent.should_train(),
            "step 4 is not a multiple of train_frequency = 3"
        );

        // Push 2 more valid transitions: capacity caps buffer_len at 4 (FIFO eviction).
        agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        assert_eq!(agent.buffer_len(), 4, "buffer fills to capacity 4");
        assert!(!agent.should_train(), "step 5 is off train_frequency = 3");
        agent.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        assert_eq!(
            agent.buffer_len(),
            4,
            "pushing past capacity must evict oldest entry and hold len == 4"
        );
        assert!(agent.should_train(), "step 6 hits train_frequency = 3");
        assert!(
            agent.learn_step(&mut rng).expect("polyak ok").is_some(),
            "primed agent past learning_starts must run a learn step"
        );

        // `step >= learning_starts` alone is insufficient when drops leave buffer < batch_size.
        let mut gated = DqnAgent::<MlpQNetwork, MaskObservation, MaskDiscreteAction, 2>::new(
            flat_net(&device),
            DqnTrainingConfig {
                replay_buffer_capacity: 4,
                batch_size: 4,
                learning_starts: 2,
                train_frequency: 1,
                ..DqnTrainingConfig::default()
            },
            device,
        )
        .expect("valid config");
        for _ in 0..3 {
            gated.remember(obs, &act, 1.0, obs, EpisodeStatus::Running);
        }
        gated.remember(obs, &act, f32::NAN, obs, EpisodeStatus::Running);
        assert_eq!(gated.step(), 4, "step exceeds learning_starts");
        assert_eq!(gated.buffer_len(), 3, "buffer remains below batch_size = 4");
        assert!(
            gated.learn_step(&mut rng).expect("polyak ok").is_none(),
            "can_learn must gate on buffer_len >= batch_size"
        );
    }
}
