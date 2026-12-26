//! Categorical DQN (C51) agent: actor, trainer, and replay buffer.
//!
//! The [`C51Agent`] struct owns the policy network (returning atom logits), a frozen target
//! network, an Adam optimizer, a uniform replay buffer, and the `$\epsilon$`-greedy exploration
//! schedule shared with DQN. Action selection uses the expected Q-value
//! `$\sum_i z_i \cdot \text{softmax}(\text{logits}_i)$`; the learning step projects the bootstrap
//! distribution onto the fixed atom support (see `crate::algorithms::c51::projection`) and
//! minimises the categorical cross-entropy against the policy's log-probabilities.

use rlevo_core::agent::{Agent, Transition};
use rlevo_core::fitness::{Metric, UPDATE_TARGET};
use std::marker::PhantomData;

use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::activation;
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::{Rng, RngExt};

use crate::algorithms::shared::{assert_batch_rank, row_len, upload_one, upload_rows};
use crate::replay::{DiscreteTransition, ReplayKind, ReplayStrategy, UniformReplayConfig};
use rlevo_core::action::DiscreteAction;
use rlevo_core::base::HostRow;
use rlevo_core::config::Validate;
use rlevo_core::environment::EpisodeStatus;

use crate::algorithms::c51::c51_config::C51TrainingConfig;
use crate::algorithms::c51::loss::{
    LogProbs, Probs, categorical_cross_entropy_per_sample, categorical_kl_per_sample,
};
use crate::algorithms::c51::projection::{C51Support, project_distribution};
use crate::algorithms::dqn::dqn_model::DqnModel;
use crate::algorithms::dqn::exploration::EpsilonGreedy;
use crate::algorithms::shared::{
    FiniteLossGuard, FiniteObsGuard, FiniteRewardGuard, Slot, UNIFORM_REPLAY_BETA,
    reduce_weighted_loss, rl_counter,
};
use crate::utils::{PolyakError, polyak_update};

/// Summary values returned by a single [`C51Agent::learn_step`].
#[derive(Debug, Clone, Copy)]
pub struct LearnOutcome {
    /// Categorical cross-entropy loss.
    pub loss: f32,
    /// Mean expected Q-value `E[Z]` across the batch, for diagnostics.
    pub q_mean: f32,
    /// Mean entropy of the predicted return distribution.
    pub entropy: f32,
}

/// Categorical DQN (C51) agent.
///
/// # Const generics
///
/// - `BS` — the rank of the batch of observations the model takes: the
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
///   plain device, so computing bootstrap distributions never builds an
///   autodiff graph.
///
/// # Panics
///
/// Methods that read the policy network or check its output width —
/// [`learn_step`](Self::learn_step), [`act_greedy_with`](Self::act_greedy_with),
/// [`inference_net`](Self::inference_net), and the greedy branch of
/// [`Agent::act`] — panic if the policy `Slot` was poisoned by a panic inside
/// an earlier optimizer step, or if the model's output shape disagrees with
/// `A::ACTION_COUNT` or [`C51TrainingConfig::num_atoms`]. See
/// [`learn_step`](Self::learn_step) for the full panic contract.
pub struct C51Agent<M, O, A, const BS: usize>
where
    M: DqnModel<BS, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    policy_net: Slot<M>,
    /// Plain-device snapshot of `policy_net`, refreshed after every applied
    /// gradient step. Serves greedy action selection and target Polyak updates
    /// without building an autodiff graph.
    policy_snapshot: M,
    target_net: M,
    /// Fixed atom-support `[z_0, …, z_{N-1}]` on `plain_device`, built once at
    /// construction so greedy action selection, diagnostics, and target
    /// projection never rebuild it per step.
    support_plain: C51Support,
    optimizer: ModuleOptimizer,
    buffer: ReplayKind<DiscreteTransition<O>>,
    exploration: EpsilonGreedy,
    config: C51TrainingConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where the target path runs.
    plain_device: Device,
    step: usize,
    /// Gradient (optimizer) updates attempted so far — the unit
    /// `config.target_update`'s cadence counts (ADR 0059). Advanced
    /// unconditionally, including on a non-finite-loss skip.
    gradient_updates: usize,
    /// Non-finite-loss guard for the cross-entropy loss site (ADR 0056).
    /// Skips the update on every occurrence; the `warn!` escalates by decades —
    /// skips 1, 10, 100, … — each carrying the running total (ADR 0072 §1),
    /// readable via [`Self::skipped_updates`].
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

impl<M, O, A, const BS: usize> std::fmt::Debug for C51Agent<M, O, A, BS>
where
    M: DqnModel<BS, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("C51Agent")
            .field("step", &self.step)
            .field("gradient_updates", &self.gradient_updates)
            .field("buffer_len", &self.buffer.len())
            .field("epsilon", &self.exploration.value())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<M, O, A, const BS: usize> C51Agent<M, O, A, BS>
where
    M: DqnModel<BS, 3>,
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
    /// fails [`C51TrainingConfig::validate`](rlevo_core::config::Validate::validate)
    /// (e.g. a degenerate support or `num_atoms < 2`).
    pub fn new(
        policy_net: M,
        config: C51TrainingConfig,
        device: Device,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BS>();
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let policy_net = policy_net.train();
        let policy_snapshot = policy_net.valid();
        let target_net = policy_snapshot.clone();
        let support_plain = C51Support::new(config.support, config.num_atoms, &plain_device);
        let adam = config.optimizer.clone();
        let optimizer = match &config.clip_grad {
            Some(clip) => adam.with_grad_clipping(Some(clip.clone())).init(),
            None => adam.init(),
        };
        // `$\epsilon$`-greedy is reused verbatim from DQN — construct it from the shared epsilon
        // fields.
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
            support_plain,
            optimizer,
            buffer,
            exploration,
            config,
            device,
            plain_device,
            step: 0,
            gradient_updates: 0,
            loss_guard: FiniteLossGuard::new("c51/loss"),
            reward_guard: FiniteRewardGuard::new("c51/remember"),
            obs_guard: FiniteObsGuard::ingestion("c51/remember"),
            act_obs_guard: FiniteObsGuard::act("c51/act"),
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
    /// This is the counter [`C51TrainingConfig::target_update`]'s cadence is
    /// read against (ADR 0059), and it is *not* [`step`](Self::step) — the two
    /// differ by `train_frequency` and by the `learning_starts` warm-up. It
    /// advances once per [`learn_step`] that gets as far as computing a loss,
    /// **including** one the non-finite-loss guard then skips (ADR 0056 §3):
    /// counting only applied updates would make the target cadence a function
    /// of run health, stretching it exactly when a run is diverging.
    ///
    /// Because this counts *attempts*, it is an upper bound on the updates that
    /// actually reached the optimizer. Pair it with
    /// [`skipped_updates`](Self::skipped_updates) to recover the applied count:
    /// `applied = gradient_updates() - skipped_updates()`.
    ///
    /// [`C51TrainingConfig::target_update`]: crate::algorithms::c51::c51_config::C51TrainingConfig::target_update
    /// [`learn_step`]: Self::learn_step
    #[must_use]
    pub fn gradient_updates(&self) -> usize {
        self.gradient_updates
    }

    /// Number of attempted gradient updates the non-finite-loss guard skipped.
    ///
    /// The subset of [`gradient_updates`](Self::gradient_updates) whose
    /// categorical cross-entropy loss came out non-finite, so `backward()`, the
    /// optimizer step and the target sync were all skipped to keep the weights
    /// uncorrupted (ADR 0056, ADR 0072). C51 has exactly one loss site, so this
    /// per-site count *is* the agent's aggregate.
    ///
    /// A non-zero count means those attempts cost wall-clock time but moved no
    /// weights. Watch the *rate*: an isolated skip in a long run is usually
    /// harmless, while a persistently rising count is a diverging network, a
    /// learning rate that is too high, or a degenerate `log`/division — the run
    /// is burning its step budget without training.
    ///
    /// # Relationship to [`gradient_updates`](Self::gradient_updates)
    ///
    /// [`gradient_updates`](Self::gradient_updates) counts **attempts** and
    /// advances unconditionally once a loss is computed, *including* on a skip
    /// (ADR 0059 §Decision 4) — gating it on success would make the target
    /// cadence a function of run health. This counter is the skipped subset, so
    /// the two compose exactly:
    ///
    /// ```text
    /// applied = gradient_updates() - skipped_updates()
    /// ```
    ///
    /// # Relationship to [`dropped_observations`](Self::dropped_observations)
    ///
    /// A **drop** and a **skip** are different losses at different boundaries.
    /// [`dropped_transitions`](Self::dropped_transitions) and
    /// [`dropped_observations`](Self::dropped_observations) count *data* that
    /// never entered the replay buffer and can never be sampled; this counts an
    /// *update* that was computed from admitted data but never reached the
    /// optimizer. A drop is permanent (the experience is gone); a skip is
    /// transient (the offending minibatch is gone by the next step, and the run
    /// can recover on its own). Neither counter bounds the other.
    #[must_use]
    pub const fn skipped_updates(&self) -> u64 {
        self.loss_guard.skipped()
    }

    /// Read-only view of the target network.
    ///
    /// The observation seam for the target-update rule: with it, a caller — or a test — can check
    /// *that* a target update fired on the expected gradient update and moved the weights by the
    /// expected `$\tau$`. The double-update defect where `sync_target` ignored `tau` survived its
    /// own test suite precisely because no such seam existed, so every assertion had to be made
    /// through Q-values, which are a lossy function of the weights.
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

    /// Checks a network output's action and atom axes against `A::ACTION_COUNT`
    /// and `C51TrainingConfig::num_atoms`.
    ///
    /// Neither [`DqnModel`] nor the config ties the network's output dimensions
    /// to `A::ACTION_COUNT` and `num_atoms`, so a mismatch would otherwise
    /// surface as a shape error or out-of-range action index deep inside
    /// `gather` / `from_index`.
    ///
    /// # Panics
    ///
    /// Panics if `logits` is not `(batch, A::ACTION_COUNT, num_atoms)`.
    fn assert_output_shape(&self, logits: &Tensor<3>) {
        let [_, model_actions, model_atoms] = logits.dims();
        assert!(
            model_actions == A::ACTION_COUNT,
            "C51Agent: the model outputs {model_actions} actions, but \
             A::ACTION_COUNT is {}; build the model with the action type's count",
            A::ACTION_COUNT,
        );
        let num_atoms = self.config.num_atoms;
        assert!(
            model_atoms == num_atoms,
            "C51Agent: the model outputs {model_atoms} atoms per action, but \
             C51TrainingConfig::num_atoms is {num_atoms}; build the model with the config's \
             atom count"
        );
    }

    /// `$\epsilon$`-greedy action selection using the expected value of the predicted return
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

    /// Greedy (deterministic) action selection — the argmax over expected
    /// return computed from the predicted distribution.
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
    /// The `argmax` behaviour itself — including the out-of-range index 0.21's
    /// wgpu could hand `from_index` from an all-`NaN` row — is deliberately
    /// **not** fixed here; this guard only makes it attributable.
    ///
    /// # Panics
    ///
    /// Panics if the policy network was lost to a panic inside an earlier
    /// optimizer step. Such an agent is poisoned and must be rebuilt — see
    /// [`Slot`].
    fn act_greedy(&self, obs: &O) -> A {
        let _ = self.policy();
        self.act_greedy_with(&self.policy_snapshot, self.support_plain.tensor(), obs)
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
        let _ = self.policy(); // poison check
        self.policy_snapshot.clone()
    }

    /// Returns the fixed atom-support vector on the plain device.
    ///
    /// Pair with [`act_greedy_with`](Self::act_greedy_with); the support is
    /// built once at construction and handle-cloned here.
    #[must_use]
    pub fn inference_support(&self) -> Tensor<1> {
        self.support_plain.tensor().clone()
    }

    /// Greedy action selection against a pre-snapshotted plain-device network.
    ///
    /// Equivalent to `act_greedy`, evaluated against a caller-held frozen
    /// snapshot from [`inference_net`](Self::inference_net) and support tensor
    /// from [`inference_support`](Self::inference_support). `act_greedy`
    /// itself also runs on the plain device via the agent's cached snapshot
    /// and support (ADR 0117).
    ///
    /// # Non-finite observations
    ///
    /// Counted and warned about, never substituted — see
    /// `act_greedy`.
    ///
    /// # Panics
    ///
    /// Panics if `net`'s output is not `(1, A::ACTION_COUNT, num_atoms)`. The
    /// message names both counts.
    // Action indices only. `assert_output_shape` guarantees `logits` has
    // `A::ACTION_COUNT` action rows, so `argmax` yields a non-negative index
    // below `A::ACTION_COUNT` and the i64 -> usize narrowing can neither wrap
    // nor lose a sign. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    #[must_use]
    pub fn act_greedy_with(&self, net: &M, support: &Tensor<1>, obs: &O) -> A {
        // Function-local scratch for the same `&self` / `Sync` reason as
        // `act_greedy`; same per-call allocation cost, same zero cost for the
        // integer-backed observation types.
        let mut scratch = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
        let batched: Tensor<BS> = upload_one::<O, BS>(obs, &self.plain_device);
        let logits: Tensor<3> = net.forward(batched); // (1, A, N)
        self.assert_output_shape(&logits);
        let probs: Tensor<3> = activation::softmax(logits, 2);
        let support_3d: Tensor<3> = support.clone().unsqueeze::<3>(); // (1, 1, N)
        let q: Tensor<2> = (probs * support_3d).sum_dim(2).squeeze_dim::<2>(2); // (1, A)
        let idx = q.argmax(1).into_scalar::<i64>();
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

    /// Samples a minibatch, projects the bootstrap distribution, and
    /// performs one gradient update on the policy network.
    ///
    /// The sequence of operations:
    ///
    /// 1. Sample `batch_size` transitions uniformly from the replay buffer.
    /// 2. Run the frozen target network on next-observations (plain device,
    ///    no autodiff graph) and pick the greedy bootstrap action via
    ///    `argmax E[Z]` (the double-DQN selection step).
    /// 3. Project the bootstrap distribution through the Bellman operator
    ///    onto the fixed support via
    ///    `project_distribution`.
    /// 4. Run the policy network on current-observations (autodiff device).
    /// 5. Compute categorical cross-entropy between the projected target and
    ///    the policy's log-softmax probabilities at the taken action.
    /// 6. Back-propagate and apply an Adam gradient step.
    /// 7. Advance [`gradient_updates`](Self::gradient_updates) and, when
    ///    [`C51TrainingConfig::target_update`] fires at that count, move the
    ///    target network toward the policy by `$\tau$` (ADR 0058 / 0059). This is the
    ///    only place the target is updated.
    ///
    /// [`C51TrainingConfig::target_update`]: crate::algorithms::c51::c51_config::C51TrainingConfig::target_update
    ///
    /// # Returns
    ///
    /// `Some(LearnOutcome)` with loss, mean Q-value, and distribution entropy when a gradient step
    /// was taken. Returns `None` without side-effects when `can_learn` is false
    /// (buffer too small or step count below `learning_starts`), and also when the computed loss is
    /// non-finite (NaN/`$\pm$`Inf): in that case the backward pass, optimizer step, target update,
    /// and PER writeback are all skipped (ADR 0056) and [`skipped_updates`](Self::skipped_updates)
    /// advances, so the caller keeps its last healthy reported metrics rather than folding a NaN
    /// into them. The accompanying `warn!` fires on a decade schedule — skips 1, 10, 100, … — each
    /// line carrying the running total (ADR 0072 §1), so a run discarding 1% of its updates is
    /// distinguishable from one discarding 40%. The gradient-update counter advances even then, so
    /// the target cadence does not drift on a diverging run.
    ///
    /// # Panics
    ///
    /// Panics if the agent was poisoned by a panic *inside* a previous
    /// optimizer step — the one window in which the network is out of its
    /// `Slot`. Such an agent cannot be recovered and must be rebuilt; see
    /// `Slot` for why. Steps 1–6 above all run against a borrow of the
    /// network, so a panic in any of them (a shape mismatch, a device error, a
    /// failed host read) leaves the agent fully usable.
    ///
    /// Panics if the model's output is not `(batch, A::ACTION_COUNT, num_atoms)`
    /// for the action type's count and the config's `num_atoms`. The message
    /// names both counts.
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
        let num_atoms = self.config.num_atoms;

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
        let obs_tensor: Tensor<BS> = upload_rows::<O, BS>(obs_flat, batch_size, &device);
        let next_tensor_inner: Tensor<BS> = upload_rows::<O, BS>(next_flat, batch_size, &plain);

        let action_tensor_1: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(action_idxs, vec![batch_size]), &device);

        let rewards_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(rewards, vec![batch_size]), &plain);
        let terminated_inner: Tensor<1> =
            Tensor::from_data(TensorData::new(terminated, vec![batch_size]), &plain);

        // --- Target (plain device, no autodiff) ---
        let next_logits_inner: Tensor<3> = self.target_net.forward(next_tensor_inner);
        self.assert_output_shape(&next_logits_inner);
        let next_probs_all: Tensor<3> = activation::softmax(next_logits_inner, 2);

        let support_3d_plain: Tensor<3> = self.support_plain.tensor().clone().unsqueeze::<3>();
        let q_next: Tensor<2> = (next_probs_all.clone() * support_3d_plain.clone())
            .sum_dim(2)
            .squeeze_dim::<2>(2); // (B, A)
        let a_star_2: Tensor<2, Int> = q_next.argmax(1); // (B, 1)
        let a_star_3: Tensor<3, Int> = a_star_2.unsqueeze_dim::<3>(2).repeat_dim(2, num_atoms); // (B, 1, N)
        let next_probs_chosen: Tensor<2> = next_probs_all.gather(1, a_star_3).squeeze_dim::<2>(1); // (B, N)

        let target_inner: Tensor<2> = project_distribution(
            next_probs_chosen,
            rewards_inner,
            terminated_inner,
            &self.support_plain,
            self.config.gamma as f32,
        );

        // --- Policy forward (autodiff) ---
        //
        // Everything from here to `step_with` runs against a borrow of the
        // network, so a panic in the forward pass, the loss, or `backward`
        // leaves `policy_net` populated and the agent usable.
        let logits: Tensor<3> = self.policy().forward(obs_tensor); // (B, A, N)
        self.assert_output_shape(&logits);

        // Scalar Q-mean diagnostic runs on the plain device via `.inner()`,
        // reusing the cached plain support and keeping the diagnostic off the
        // autodiff graph.
        let probs_all: Tensor<3> = activation::softmax(logits.clone().inner(), 2);
        let q_all: Tensor<2> = (probs_all * support_3d_plain)
            .sum_dim(2)
            .squeeze_dim::<2>(2); // (B, A)
        let q_mean = q_all.mean().into_scalar::<f32>();

        // Gather the atom logits for the taken action → (B, N).
        let action_idx_3d: Tensor<3, Int> = action_tensor_1
            .unsqueeze_dim::<2>(1)
            .unsqueeze_dim::<3>(2)
            .repeat_dim(2, num_atoms); // (B, 1, N)
        let pred_logits: Tensor<2> = logits.gather(1, action_idx_3d).squeeze_dim::<2>(1);
        let pred_log_p: Tensor<2> = activation::log_softmax(pred_logits, 1);

        // Keep plain-device handles for the entropy diagnostic (and PER KL
        // priority writeback when prioritized replay is enabled) so neither
        // builds an autodiff graph and uniform replay pays no extra clones.
        let pred_log_p_inner: Tensor<2> = pred_log_p.clone().inner();
        let per_inputs = self
            .buffer
            .is_prioritized()
            .then(|| (target_inner.clone(), pred_log_p_inner.clone()));
        let entropy_value = mean_entropy_from_log_probs(pred_log_p_inner);

        // Move the target distribution to the training device and compute the
        // cross-entropy loss.
        let target_autodiff: Tensor<2> = target_inner.to_device(&device);
        // Per-sample `[batch]` cross-entropy, scaled by importance weights before
        // the mean (ADR 0050 §14). The **loss** stays CE — the KL correction is
        // only the priority signal below.
        let per_sample_ce = categorical_cross_entropy_per_sample(
            Probs::new(target_autodiff),
            LogProbs::new(pred_log_p),
        );
        let loss_tensor = reduce_weighted_loss(per_sample_ce, &batch, &device);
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

        // PER priority writeback (Schaul Alg. 1 lines 11-12): the C51 priority signal is the **KL
        // divergence** `$D_{KL}(\text{target} \Vert \text{pred})$`, not the cross-entropy above.
        // They differ by the per-sample target entropy `H(target)` — constant in `$\theta$` (so the
        // gradient is unchanged) but varying per sample (so replay ranking differs). Rainbow
        // prioritizes by KL "since this is what the algorithm is minimizing". Runs on the plain
        // device and is skipped completely for uniform replay.
        if let Some((target_per, log_p_per)) = per_inputs {
            let kl = categorical_kl_per_sample(Probs::new(target_per), LogProbs::new(log_p_per));
            let kl_host: Vec<f32> = kl
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("finite KL priorities read to host");
            if let Err(err) = self
                .buffer
                .update_priorities_from_td_errors(batch.ids(), &kl_host)
            {
                tracing::warn!(
                    ?err,
                    "skipping PER priority writeback: non-finite KL priority (diverging network)"
                );
            }
        }

        let outcome = LearnOutcome {
            loss: loss_value,
            q_mean,
            entropy: entropy_value,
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
        let entropy = outcome.entropy.is_finite().then_some(outcome.entropy);
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/loss" = outcome.loss,
            "rl/q_mean" = q_mean,
            "rl/entropy" = entropy,
            "rl/epsilon" = self.epsilon(),
            "c51 update",
        );
    }
}

/// Mean Shannon entropy `$-\frac{1}{B}\sum_{b,i} e^{\log p_{b,i}} \log p_{b,i}$`
/// across a batch of `(batch, num_atoms)` log-probabilities on the plain device.
///
/// Any non-finite result (`NaN` or `$\pm\infty$` from a diverging network) is
/// normalised to [`f32::NAN`] so downstream diagnostics never observe an
/// infinite entropy.
fn mean_entropy_from_log_probs(log_probs: Tensor<2>) -> f32 {
    let probs: Tensor<2> = log_probs.clone().exp();
    let raw = (probs * log_probs)
        .sum_dim(1)
        .squeeze_dim::<1>(1)
        .neg()
        .mean()
        .into_scalar::<f32>();
    if raw.is_finite() { raw } else { f32::NAN }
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
/// ([`step`](C51Agent::step)), then `rl/gradient_updates`,
/// `rl/skipped_updates`, `rl/dropped_transitions`,
/// `rl/dropped_observations` and `rl/degenerate_action_selections`, each
/// what the accessor of that name returns.
impl<M, O, A, const BS: usize> Agent<O, A> for C51Agent<M, O, A, BS>
where
    M: DqnModel<BS, 3>,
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
    use rlevo_core::bounds::Bounds;
    use rlevo_core::config::ConstraintKind;

    use burn::module::{Module, ModuleMapper, Param};
    use burn::nn::{Linear, LinearConfig};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use serde::{Deserialize, Serialize};

    use crate::replay::PrioritizedReplaySettings;
    use crate::target::TargetUpdate;
    use rlevo_core::base::{Action as ActionTrait, Observation};

    const TEST_ACTIONS: usize = 2;
    const TEST_ATOMS: usize = 5;

    /// Two-feature observation — the smallest thing the agent will accept.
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

    /// Binary discrete action.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestAction(usize);

    impl ActionTrait for TestAction {
        fn is_valid(&self) -> bool {
            self.0 < TEST_ACTIONS
        }
    }

    impl DiscreteAction for TestAction {
        const ACTION_COUNT: usize = TEST_ACTIONS;
        fn from_index(index: usize) -> Self {
            assert!(index < TEST_ACTIONS, "action index out of bounds");
            Self(index)
        }
        fn to_index(&self) -> usize {
            self.0
        }
    }

    /// Minimal trainable C51 network.
    #[derive(Module, Debug)]
    struct TestNet {
        linear: Linear,
    }

    impl TestNet {
        fn init(device: &Device) -> Self {
            Self {
                linear: LinearConfig::new(2, TEST_ACTIONS * TEST_ATOMS).init(device),
            }
        }

        fn forward_impl(&self, observations: Tensor<2>) -> Tensor<3> {
            let [batch, _] = observations.dims();
            self.linear
                .forward(observations)
                .reshape([batch, TEST_ACTIONS, TEST_ATOMS])
        }
    }

    impl DqnModel<2, 3> for TestNet {
        fn forward(&self, observations: Tensor<2>) -> Tensor<3> {
            self.forward_impl(observations)
        }
    }

    type TestAgent = C51Agent<TestNet, TestObs, TestAction, 2>;

    /// Reads the linear layer's weights back to the host, element-wise.
    ///
    /// Deliberately not a `sum()` proxy: per-element optimizer steps very
    /// nearly cancel in a sum, which would make "did the target change" a
    /// coin flip rather than a measurement.
    fn weights(net: &TestNet) -> Vec<f32> {
        net.linear
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("weight tensor host read")
    }

    fn policy_weights(agent: &TestAgent) -> Vec<f32> {
        weights(&agent.policy().valid())
    }

    fn target_weights(agent: &TestAgent) -> Vec<f32> {
        weights(&agent.target_net)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "weight snapshots must have equal length");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    /// Builds an agent whose buffer is primed and whose `learning_starts` is `0`, so a single
    /// [`C51Agent::learn_step`] can be driven directly without a training loop (and thus without
    /// coupling to `$\epsilon$` decay or the buffer-fill schedule).
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn primed_agent(rule: TargetUpdate) -> TestAgent {
        let device = Device::flex();
        let config = C51TrainingConfig {
            target_update: rule,
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.01,
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };

        let mut agent: TestAgent =
            C51Agent::new(TestNet::init(&device), config, device).expect("agent constructs");
        for i in 0..4 {
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % TEST_ACTIONS),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    /// Same as [`primed_agent`] but with prioritized replay opted in, so a
    /// single `learn_step` exercises the KL-priority writeback.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn primed_prioritized_agent() -> TestAgent {
        let device = Device::flex();
        let config = C51TrainingConfig {
            target_update: TargetUpdate::polyak(0.005, 1),
            batch_size: 2,
            learning_starts: 0,
            learning_rate: 0.01,
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            prioritized_replay: Some(PrioritizedReplaySettings {
                beta_anneal_steps: 100,
                ..PrioritizedReplaySettings::default()
            }),
            ..Default::default()
        };

        let mut agent: TestAgent =
            C51Agent::new(TestNet::init(&device), config, device).expect("agent constructs");
        for i in 0..4 {
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % TEST_ACTIONS),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    #[test]
    fn test_c51_defaults_to_uniform_replay() {
        let agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        assert!(
            !agent.buffer.is_prioritized(),
            "the default config must keep uniform replay (PER is opt-in)"
        );
    }

    /// The KL-priority feedback edge: a learn step rewrites the sampled
    /// transitions' priorities off the running-max seed, moving the total mass.
    /// An agent whose config asks for three atoms more than `TestNet` emits.
    #[allow(clippy::cast_precision_loss)]
    fn agent_with_a_mismatched_atom_count() -> TestAgent {
        let device = Device::flex();
        let config = C51TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            num_atoms: TEST_ATOMS + 3,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };
        let mut agent: TestAgent =
            C51Agent::new(TestNet::init(&device), config, device).expect("agent constructs");
        for i in 0..4 {
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % TEST_ACTIONS),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        agent
    }

    #[test]
    #[should_panic(
        expected = "the model outputs 5 atoms per action, but C51TrainingConfig::num_atoms is 8"
    )]
    fn test_c51_learn_step_names_a_model_and_config_atom_mismatch() {
        let mut agent = agent_with_a_mismatched_atom_count();
        let _ = agent.learn_step(&mut StdRng::seed_from_u64(7));
    }

    #[test]
    #[should_panic(
        expected = "the model outputs 5 atoms per action, but C51TrainingConfig::num_atoms is 8"
    )]
    fn test_c51_act_greedy_names_a_model_and_config_atom_mismatch() {
        let agent = agent_with_a_mismatched_atom_count();
        let _ = agent.act_greedy(&TestObs([0.0, 0.0]));
    }

    #[test]
    #[should_panic(
        expected = "the model outputs 5 atoms per action, but C51TrainingConfig::num_atoms is 8"
    )]
    fn test_c51_act_greedy_with_names_a_model_and_config_atom_mismatch() {
        let agent = agent_with_a_mismatched_atom_count();
        let (net, support) = (agent.inference_net(), agent.inference_support());
        let _ = agent.act_greedy_with(&net, &support, &TestObs([0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "the model outputs 3 actions, but A::ACTION_COUNT is 2")]
    fn test_c51_act_greedy_with_names_a_model_and_action_mismatch() {
        use crate::algorithms::dqn::dqn_model::{MlpDistributionalQ, MlpDistributionalQConfig};

        let device = Device::flex();
        let net: MlpDistributionalQ = MlpDistributionalQConfig {
            obs_dim: 2,
            hidden: vec![4],
            num_actions: TEST_ACTIONS + 1,
            num_atoms: TEST_ATOMS,
        }
        .try_init(&device)
        .expect("valid network");
        let config = C51TrainingConfig {
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };
        let agent =
            C51Agent::<MlpDistributionalQ, TestObs, TestAction, 2>::new(net, config, device)
                .expect("valid config");
        let (snap, support) = (agent.inference_net(), agent.inference_support());
        let _ = agent.act_greedy_with(&snap, &support, &TestObs([0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "the model outputs 1 actions, but A::ACTION_COUNT is 2")]
    fn test_c51_learn_step_names_a_narrow_model_and_action_mismatch() {
        use crate::algorithms::dqn::dqn_model::{MlpDistributionalQ, MlpDistributionalQConfig};

        let device = Device::flex();
        let net: MlpDistributionalQ = MlpDistributionalQConfig {
            obs_dim: 2,
            hidden: vec![4],
            num_actions: 1,
            num_atoms: TEST_ATOMS,
        }
        .try_init(&device)
        .expect("valid network");
        let config = C51TrainingConfig {
            batch_size: 2,
            learning_starts: 0,
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };
        let mut agent =
            C51Agent::<MlpDistributionalQ, TestObs, TestAction, 2>::new(net, config, device)
                .expect("valid config");
        for i in 0..4 {
            // Small loop bound, exact in f32.
            #[allow(clippy::cast_precision_loss)]
            let x = i as f32;
            agent.remember(
                TestObs([x, -x]),
                &TestAction(i % TEST_ACTIONS),
                1.0,
                TestObs([x + 1.0, -x]),
                EpisodeStatus::Running,
            );
        }
        let _ = agent.learn_step(&mut StdRng::seed_from_u64(0));
    }

    #[test]
    fn test_c51_priority_writeback_runs_after_learn_step() {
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
            "the KL priority writeback must change the sampling mass: {before} -> {after}"
        );
    }

    // -------- target-update cadence (ADR 0058 / 0059) --------
    //
    // These replace `sync_target_is_noop_when_tau_is_positive` and
    // `sync_target_hard_copies_when_tau_is_zero`, which pinned the two-mechanism
    // gate that kept `sync_target` from ignoring `tau`. `sync_target` is gone;
    // the cadence gate lives inside `learn_step`, so the same properties are
    // asserted against gradient updates instead of env steps, and
    // `TargetUpdate::hard(n)` expresses what `tau = 0.0,
    // target_update_frequency = n` used to. They read the target through
    // `target_net()` — the seam whose absence let that defect pass a
    // Q-value-only test suite.

    /// The behaviour-preserving default: at `polyak(0.005, 1)` the target moves on **every** learn
    /// step, by exactly `$\tau$` toward the post-step policy, and stays Polyak-lagged behind it
    /// (never a copy).
    #[test]
    fn test_c51_polyak_default_moves_target_on_every_learn_step() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        let tau = 0.005_f32;
        let mut rng = StdRng::seed_from_u64(42);

        for update in 1..=3_usize {
            let target_before = target_weights(&agent);
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("learn_step runs with a primed buffer and learning_starts = 0");
            assert_eq!(agent.gradient_updates(), update);

            let policy_after = policy_weights(&agent);
            let target_after = target_weights(&agent);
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
                lag > 1e-5,
                "update {update}: τ = 0.005 must leave the target lagged behind \
                 the policy, not copied onto it (max |Δw| = {lag:e})"
            );
        }
    }

    /// At `hard(n)` the target is frozen between firings and becomes an exact
    /// copy of the policy at one — the property the old `tau = 0.0` +
    /// `target_update_frequency = n` pair expressed, now in gradient units.
    #[test]
    fn test_c51_hard_cadence_holds_target_between_firings_then_copies() {
        let mut agent = primed_agent(TargetUpdate::hard(3));
        let mut rng = StdRng::seed_from_u64(42);
        let initial = target_weights(&agent);

        for update in 1..=2_usize {
            agent
                .learn_step(&mut rng)
                .expect("no polyak error")
                .expect("primed agent learns");
            assert_eq!(agent.gradient_updates(), update);
            assert_eq!(
                target_weights(&agent),
                initial,
                "update {update} is not a multiple of 3 — the target must be untouched"
            );
        }
        let diverged = max_abs_diff(&policy_weights(&agent), &initial);
        assert!(
            diverged > 1e-5,
            "precondition failed: the policy must have moved (max |Δw| = {diverged:e}), \
             or the copy assertion below is vacuous"
        );

        agent
            .learn_step(&mut rng)
            .expect("no polyak error")
            .expect("primed agent learns");
        assert_eq!(agent.gradient_updates(), 3);
        let after = max_abs_diff(&policy_weights(&agent), &target_weights(&agent));
        assert!(
            after < 1e-9,
            "at a firing, hard(3) must copy the post-step policy exactly \
             (max |Δw| = {after:e})"
        );
    }

    /// ADR 0059: the counter must advance even when the non-finite-loss
    /// guard skips the optimizer step, or a diverging run silently stretches
    /// the target cadence. The skip consumes update 1, so the healthy step
    /// lands on update 2 and `hard(2)` fires.
    #[test]
    fn test_c51_gradient_counter_advances_through_a_nonfinite_loss_skip() {
        let mut agent = primed_agent(TargetUpdate::hard(2));
        let healthy_policy = agent.policy().clone();
        let target_before = target_weights(&agent);
        let mut rng = StdRng::seed_from_u64(42);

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
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the only attempt so far was skipped: attempts = skips = 1, so \
             applied = 0 (ADR 0059 §4 ∧ ADR 0072)"
        );
        assert_eq!(
            target_weights(&agent),
            target_before,
            "update 1 is not a multiple of 2, and the step was skipped anyway"
        );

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
            "the healthy step reached the optimizer, so it adds an attempt but no \
             skip: applied = 2 - 1 = 1"
        );
        let after = max_abs_diff(&policy_weights(&agent), &target_weights(&agent));
        assert!(
            after < 1e-9,
            "the skipped attempt still consumed update 1, so the healthy step is \
             update 2 and hard(2) fires on it (max |Δw| = {after:e})"
        );
    }

    /// The counter is *not* the env-step counter: `remember` must not move
    /// it, and a `learn_step` that cannot learn must not either. If these two
    /// drifted together the ADR 0059 unit change would be invisible — a cadence
    /// read in env steps instead of gradient updates silently rescales every
    /// target update in the run by `train_frequency` and the warm-up.
    #[test]
    fn test_c51_gradient_counter_is_not_the_env_step_counter() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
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
        let mut starved = primed_agent(TargetUpdate::polyak(0.005, 1));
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

    // -------- non-finite-loss guard (ADR 0056) --------

    /// Replaces every float parameter of a module with `NaN`, simulating a
    /// policy network that has diverged to non-finite weights — the realistic
    /// source of a non-finite cross-entropy loss. Applied to a *clone* so the
    /// live net's `ParamId`s are preserved and the target pairing stays valid.
    struct NanInjector;

    impl ModuleMapper for NanInjector {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.mul_scalar(f32::NAN), mapper)
        }
    }

    /// C51 shares DQN's single-loss shape: a non-finite categorical
    /// cross-entropy loss must skip `backward`, the optimizer step, and the
    /// soft target sync (ADR 0056). Diverging the policy net to NaN forces
    /// a NaN loss; the guard must fire, `learn_step` must return `None`, and the
    /// target must stay untouched and finite.
    #[test]
    fn test_c51_nonfinite_loss_skips_step_and_warns() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        // The target net is the healthy sibling: a skipped step leaves it intact.
        let target_before = target_weights(&agent);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        let poisoned = agent.policy().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy_net = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        let outcome = agent.learn_step(&mut rng).expect("no polyak error");

        assert!(
            outcome.is_none(),
            "a non-finite cross-entropy loss must skip the step and return None"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "exactly one attempted update was skipped — the guard counts the skip \
             itself, not merely that it has ever fired"
        );
        assert_eq!(
            target_weights(&agent),
            target_before,
            "the soft target update must be skipped, leaving the target untouched"
        );
        assert!(
            target_weights(&agent).iter().all(|w| w.is_finite()),
            "the target net must stay finite — the policy NaN must not reach it"
        );
        let action = agent.explore(&TestObs([0.2, -0.2]), &mut rng);
        assert!(
            action.is_valid(),
            "act must still return a valid action after a skipped step"
        );
    }

    /// ADR 0072: `skipped_updates` is a running **count**, not a boolean latch
    /// wearing a counter's type. Three consecutive poisoned learn steps must
    /// read back as `3` — a counter that saturates at `1` (the shape a
    /// bool-to-counter mistranslation produces) would report a run that skipped
    /// every one of its updates identically to a run that skipped one, which is
    /// precisely the distinction the metric exists to make.
    #[test]
    fn test_c51_counts_repeated_loss_skips() {
        let mut agent = primed_agent(TargetUpdate::polyak(0.005, 1));
        let target_before = target_weights(&agent);

        // Poison a *clone* of the live policy so its `ParamId`s are preserved.
        // The NaN weights persist across steps, so every attempt below is
        // poisoned: nothing here can restore a finite loss.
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
                "attempt {attempt} must skip the step and return None"
            );
            assert_eq!(
                agent.skipped_updates(),
                attempt,
                "the counter must advance by exactly one per skip, not latch"
            );
        }

        assert_eq!(
            agent.skipped_updates(),
            3,
            "three poisoned learn steps skipped three updates"
        );
        assert_eq!(
            agent.gradient_updates(),
            3,
            "all three attempts still counted as attempts (ADR 0059 §4), so \
             applied = 3 - 3 = 0"
        );
        assert_eq!(
            target_weights(&agent),
            target_before,
            "no optimizer step ran, so no soft target sync moved the target"
        );
    }

    // ---- ADR 0065: non-finite reward is dropped at ingestion ----
    //
    // Every off-policy agent needs its OWN copy of this test. The defect had
    // six sites, not the four the issue named, precisely because C51 and
    // QR-DQN were added by copying an unguarded `remember` and no shared test
    // noticed. A per-file test is what makes agent #7's author notice.

    #[test]
    fn test_c51_remember_drops_a_nonfinite_reward() {
        let device = Device::flex();
        let config = C51TrainingConfig {
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };
        let mut agent: TestAgent =
            C51Agent::new(TestNet::init(&device), config, device).expect("agent constructs");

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
        let config = C51TrainingConfig {
            num_atoms: TEST_ATOMS,
            support: Bounds::new(-1.0, 1.0),
            ..Default::default()
        };
        C51Agent::new(TestNet::init(&device), config, device).expect("agent constructs")
    }

    #[test]
    fn test_c51_remember_drops_a_nonfinite_obs() {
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
    fn test_c51_remember_counts_a_doubly_bad_transition_as_a_reward_drop_only() {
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
    fn test_c51_act_reports_a_nonfinite_obs_and_still_returns_an_action() {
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
        let support = agent.inference_support();
        let action = agent.act_greedy_with(&net, &support, &nan_obs());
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
    fn test_new_rejects_out_of_range_replay_buffer_capacity() {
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
            let config = C51TrainingConfig {
                replay_buffer_capacity: capacity,
                ..C51TrainingConfig::default()
            };
            let Err(err) = TestAgent::new(TestNet::init(&device), config, device) else {
                panic!("capacity {capacity} must be rejected, not allocated");
            };
            assert_eq!(err.config, "C51TrainingConfig");
            assert_eq!(err.field, "replay_buffer_capacity");
            assert_eq!(err.kind, kind);
        }
    }

    /// The target path never tracks. Autodiff is device state in Burn 0.22, so
    /// no type keeps the target network off the graph: the target must hold plain parameters
    /// after construction and after a learn step's Polyak update, while
    /// the policy trains.
    #[test]
    fn test_c51_agent_target_path_is_never_tracked() {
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
        assert!(
            !agent.support_plain.tensor().device().is_autodiff(),
            "the cached support tensor lives on the plain device"
        );
        // Compared value by value: a sum can stay put while every parameter
        // moves (see `param_checksum`).
        let target_before = param_values(agent.target_net());
        let snapshot_before = param_values(&agent.policy_snapshot);
        let mut rng = StdRng::seed_from_u64(0);
        let outcome = agent.learn_step(&mut rng).expect("learn").expect("a step");
        assert!(
            outcome.loss.is_finite() && outcome.loss >= 0.0,
            "cross-entropy loss must be finite and non-negative, got {}",
            outcome.loss
        );
        assert!(
            outcome.q_mean.is_finite()
                && outcome.q_mean >= agent.config.support.lo()
                && outcome.q_mean <= agent.config.support.hi(),
            "q_mean must be finite and lie within support {:?}, got {}",
            agent.config.support,
            outcome.q_mean
        );
        // `TEST_ATOMS` is a small compile-time constant, exact in `f32`.
        #[allow(clippy::cast_precision_loss)]
        let max_entropy = (TEST_ATOMS as f32).ln();
        assert!(
            outcome.entropy.is_finite()
                && outcome.entropy >= -1e-5
                && outcome.entropy <= max_entropy + 1e-5,
            "entropy must be finite and in [0, ln({TEST_ATOMS})={max_entropy}], got {}",
            outcome.entropy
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
    fn test_c51_agent_act_greedy_uses_plain_device_without_autodiff() {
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

        impl DqnModel<2, 3> for TestPlainAssertNet {
            fn forward(&self, observations: Tensor<2>) -> Tensor<3> {
                if self.require_plain.load(Ordering::Relaxed) {
                    assert!(
                        !observations.device().is_autodiff(),
                        "C51 greedy inference must run on the plain device without autodiff"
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
            inner: TestNet::init(&device),
            require_plain: Arc::clone(&require_plain),
            calls: Arc::clone(&calls),
        };
        let config = C51TrainingConfig {
            num_atoms: TEST_ATOMS,
            ..Default::default()
        };
        let mut agent =
            C51Agent::<TestPlainAssertNet, TestObs, TestAction, 2>::new(net, config, device)
                .expect("valid config");
        agent.set_training(false);

        require_plain.store(true, Ordering::Relaxed);
        let obs = TestObs([0.5, -0.25]);
        let mut rng = StdRng::seed_from_u64(0);
        let act_eval = agent.act(&obs, &mut rng);
        let snap = agent.inference_net();
        let support = agent.inference_support();
        let act_with = agent.act_greedy_with(&snap, &support, &obs);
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
    fn test_c51_entropy_helper_computes_exact_values_and_normalises_non_finite() {
        let device = Device::flex();

        // Uniform distribution over 4 atoms has entropy ln(4).
        let uniform_lp = Tensor::<2>::from_data(
            TensorData::new(vec![(0.25_f32).ln(); 8], vec![2, 4]),
            &device,
        );
        let h_uniform = mean_entropy_from_log_probs(uniform_lp);
        assert!(
            (h_uniform - 4.0_f32.ln()).abs() < 1e-5,
            "uniform 4-atom entropy must be ln(4), got {h_uniform}"
        );

        // Divergent `+inf` log-probs produce `-inf` raw entropy, which must be
        // normalised to `NaN` rather than leaking an infinite diagnostic.
        let inf_lp = Tensor::<2>::from_data(
            TensorData::new(vec![f32::INFINITY, 0.0], vec![1, 2]),
            &device,
        );
        let h_inf = mean_entropy_from_log_probs(inf_lp);
        assert!(
            h_inf.is_nan(),
            "infinite raw entropy must normalise to NaN, got {h_inf}"
        );

        // `NaN` log-probs stay `NaN`.
        let nan_lp =
            Tensor::<2>::from_data(TensorData::new(vec![f32::NAN, 0.0], vec![1, 2]), &device);
        let h_nan = mean_entropy_from_log_probs(nan_lp);
        assert!(h_nan.is_nan(), "NaN log-probs must yield NaN, got {h_nan}");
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
        let config = C51TrainingConfig {
            learning_starts: 1_000_000,
            replay_buffer_capacity: 64,
            ..C51TrainingConfig::default()
        };
        let net = atom_net(config.num_atoms, &device);
        let mut agent =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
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
    fn test_c51_act_explores_while_training_and_is_greedy_after() {
        let device = Device::flex();
        let config = C51TrainingConfig::default();
        let net = atom_net(config.num_atoms, &device);
        let mut agent =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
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
    fn test_c51_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_counters};

        let device = Device::flex();
        let config = C51TrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..C51TrainingConfig::default()
        };
        let net = atom_net(config.num_atoms, &device);
        let mut agent =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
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
    /// `rl/{entropy,epsilon,loss,q_mean}` as finite numbers, and stays silent
    /// during warm-up or when a non-finite loss skips the update.
    #[test]
    fn test_c51_update_event_emits_metrics_and_is_silent_on_warmup_or_skip() {
        use crate::test_support::{capture_update_events, metric_names};
        use burn::module::{Module, ModuleMapper, Param};

        struct NanMapper;
        impl ModuleMapper for NanMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| Tensor::full(t.dims(), f32::NAN, &t.device()))
            }
        }

        let device = Device::flex();
        let config = C51TrainingConfig {
            learning_starts: 4,
            batch_size: 2,
            train_frequency: 1,
            replay_buffer_capacity: 64,
            ..C51TrainingConfig::default()
        };
        let net = atom_net(config.num_atoms, &device);
        let mut agent =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                net, config, device,
            )
            .expect("valid config");
        let mut env = DiscreteMaskEnv::new(PERIOD, EpisodeStatus::Terminated);
        let mut rng = StdRng::seed_from_u64(13);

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
                ["rl/entropy", "rl/epsilon", "rl/loss", "rl/q_mean"],
                "C51 update event must emit the exact rl/* schema"
            );
            assert!(
                event.not_numbers.is_empty(),
                "all C51 update fields must be numeric, got {:?}",
                event.not_numbers
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "all C51 update metrics must be finite: {event:?}"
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
            "skipped C51 learn_step must emit no rlevo::update event, got {skipped:?}"
        );
    }

    /// Multi-row staging content test (#374) for C51.
    #[test]
    fn test_c51_learn_step_stages_multi_row_obs_and_next_obs_in_paired_order() {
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
        let config = C51TrainingConfig {
            learning_starts: 0,
            batch_size: 4,
            train_frequency: 1,
            replay_buffer_capacity: 16,
            ..C51TrainingConfig::default()
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let net = SpyDistNet {
            inner: atom_net(config.num_atoms, &device),
            seen: Arc::clone(&seen),
        };
        let mut agent = C51Agent::<SpyDistNet, MaskObservation, MaskDiscreteAction, 2>::new(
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

    /// Pins C51 replay-buffer FIFO eviction at capacity, `can_learn` gating,
    /// and `should_train` cadence gating on `train_frequency` (#176).
    #[test]
    fn test_c51_orchestration_eviction_can_learn_and_train_frequency() {
        let device = Device::flex();
        let config = C51TrainingConfig {
            replay_buffer_capacity: 4,
            batch_size: 3,
            learning_starts: 4,
            train_frequency: 3,
            ..C51TrainingConfig::default()
        };
        let atoms = config.num_atoms;
        let mut agent =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                atom_net(atoms, &device),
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
            "primed C51 agent must run a learn step"
        );

        let mut gated =
            C51Agent::<MlpDistributionalQ, MaskObservation, MaskDiscreteAction, 2>::new(
                atom_net(atoms, &device),
                C51TrainingConfig {
                    replay_buffer_capacity: 4,
                    batch_size: 4,
                    learning_starts: 2,
                    train_frequency: 1,
                    ..C51TrainingConfig::default()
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
