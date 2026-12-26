//! Phasic Policy Gradient (PPG) agent.
//!
//! Owns the policy network (categorical logits head + auxiliary value head),
//! a separate main value network, two Adam optimizers, the PPO
//! `RolloutBuffer`, an `AuxRolloutBuffer` accumulating the last
//! `n_iteration` rollouts, and the configuration. It implements [`Agent`],
//! through which a driver steps it; while training, its hooks run one
//! iteration per rollout:
//!
//! 1. `act` / `PpgAgent::record_step` — collect a rollout.
//! 2. `PpgAgent::finalize_rollout` — compute GAE (shared with PPO).
//! 3. `PpgAgent::snapshot_into_aux_buffer` — snapshot observations and
//!    target returns into the auxiliary buffer.
//! 4. `PpgAgent::policy_phase_update` — PPO policy-phase update (clipped
//!    surrogate + value loss), identical to `PpoAgent::update`.
//! 5. `PpgAgent::maybe_aux_phase` — if the auxiliary buffer holds
//!    `n_iteration` rollouts, compute the `$\pi_{old}$` logits once, by running the
//!    current (post-policy-phase) policy over every buffered observation, then
//!    run `e_aux` epochs of auxiliary updates
//!    (main-value MSE + aux-value MSE + `$\beta \cdot KL(\pi_{old} \Vert \pi_{new})$`) and drain
//!    the buffer.
//!
//! The policy-phase loop is code-wise parallel to `PpoAgent::update` but
//! kept in a separate function so `PpoAgent` remains untouched and the
//! snapshot-before-clear hook can slot in cleanly.

use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Tensor, TensorData};
use rand::Rng;
use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::{Agent, Transition};
use rlevo_core::fitness::{Metric, UPDATE_TARGET};

use crate::algorithms::shared::{FiniteLossGuard, FiniteObsGuard, Slot, rl_counter};
use crate::algorithms::shared::{assert_batch_rank, row_len, upload_one, upload_rows};
use rlevo_core::base::HostRow;
use rlevo_core::config::Validate;
use rlevo_core::environment::EpisodeStatus;

use crate::algorithms::ppg::aux_buffer::AuxRolloutBuffer;
use crate::algorithms::ppg::losses::policy_kl_categorical;
use crate::algorithms::ppg::ppg_config::PpgConfig;
use crate::algorithms::ppg::ppg_policy::PpgAuxValueHead;
use crate::algorithms::ppo::losses::{
    approx_kl, clip_fraction, clipped_surrogate_loss, clipped_value_loss, explained_variance,
    normalize_advantages, old_approx_kl, unclipped_value_loss,
};
use crate::algorithms::ppo::ppo_agent::{
    ActOutcome, FINISHED_ROLLOUT, ONE_CHUNK, OPEN_STEP, PpoUpdateStats, ROOM_FOR_A_STEP,
};
use crate::algorithms::ppo::ppo_config::annealed_learning_rate;
use crate::algorithms::ppo::ppo_policy::PpoPolicy;
use crate::algorithms::ppo::ppo_value::PpoValue;
use crate::algorithms::ppo::rollout::{Minibatch, RolloutBuffer, RolloutGuard, StepEnd};

/// Summary of one auxiliary phase (across `e_aux` epochs and its minibatches).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuxPhaseStats {
    /// Mean main-value MSE across minibatches.
    pub main_value_loss: f32,
    /// Mean aux-value MSE across minibatches.
    pub aux_value_loss: f32,
    /// Mean `$KL(\pi_{old} \Vert \pi_{new})$` distillation loss across minibatches.
    pub policy_kl: f32,
    /// Epochs actually executed.
    pub epochs_run: usize,
    /// Minibatches processed.
    pub minibatches: usize,
    /// Learning rate both optimizer steps ran at — the rate the accompanying
    /// policy phase applied, not the next tick's.
    ///
    /// Reported so callers can tell a phase that *ran but moved nothing*
    /// (`learning_rate == 0.0`) from one that moved the policy imperceptibly.
    /// The loss fields cannot make that distinction: at `lr == 0.0` every
    /// parameter is bit-exactly unchanged and [`policy_kl`](Self::policy_kl)
    /// collapses to `0.0`, which is also its value on a healthy
    /// single-minibatch phase.
    pub learning_rate: f64,
}

/// Phasic Policy Gradient agent.
///
/// Owns the policy network (`P`, which must implement both
/// [`PpoPolicy`] and
/// [`PpgAuxValueHead`]), a separate main value network (`V`), two Adam
/// optimizers, a PPO `RolloutBuffer`, an `AuxRolloutBuffer`, and the
/// [`PpgConfig`].
///
/// # Type parameters
///
/// - `P` — Policy network module implementing both `PpoPolicy<BOR>` and
///   `PpgAuxValueHead<BOR>`.
/// - `V` — Main value network implementing `PpoValue<BOR>`.
/// - `O` — Observation type; its [`HostRow`] is the row a batch is staged from.
/// - `BOR` — the rank of the batch of observations the model takes: the
///   observation's rank, `O::SHAPE.len()`, plus the batch axis. The
///   constructor asserts the relation when the crate is built (ADR 0101), so a
///   mismatch fails `cargo build` and `cargo test`; `cargo check` does not
///   report it.
///
/// # Usage
///
/// Construct with [`PpgAgent::new`], then step it through its [`Agent`] impl.
///
/// # Network ownership
///
/// The policy and value networks live in `Slot`s because Burn's
/// `ModuleOptimizer::step` consumes the module by value. In both the policy phase
/// (`policy_phase_update`) and the auxiliary phase
/// (`maybe_aux_phase`), every fallible operation — the
/// forward pass, the losses, `backward`, and `GradientsParams::from_grads` —
/// runs on a borrow, so a panic there leaves both networks intact and the agent
/// usable. Only a panic *inside* the optimizer step itself poisons a slot; that
/// window is irreducible and terminal for the agent (see `Slot`).
pub struct PpgAgent<P, V, O, const BOR: usize>
where
    P: PpoPolicy<BOR> + PpgAuxValueHead<BOR>,
    V: PpoValue<BOR>,
    O: HostRow,
{
    policy: Slot<P>,
    /// Plain-device snapshot of `policy`, refreshed after every phase that
    /// applies at least one policy gradient step. Serves rollout sampling,
    /// greedy evaluation, and `compute_old_logits_flat` without building an
    /// autodiff graph.
    policy_snapshot: P,
    value: Slot<V>,
    /// Plain-device snapshot of `value`, refreshed after every phase that
    /// applies at least one value gradient step. Serves rollout value and
    /// bootstrap reads without building an autodiff graph.
    value_snapshot: V,
    policy_optim: ModuleOptimizer,
    value_optim: ModuleOptimizer,
    buffer: RolloutBuffer<O>,
    aux_buffer: AuxRolloutBuffer<O>,
    config: PpgConfig,
    /// The training device: the caller's device with autodiff on.
    device: Device,
    /// `device` without autodiff, where the greedy inference path runs.
    plain_device: Device,
    iteration: usize,
    total_iterations: usize,
    /// Learning rate the most recent [`policy_phase_update`](Self::policy_phase_update)
    /// actually applied, snapshotted *before* that update bumped `iteration`.
    ///
    /// The auxiliary phase belongs to the policy phase it follows, so it steps
    /// at this rate rather than at `current_learning_rate()` — which, read from
    /// [`maybe_aux_phase`](Self::maybe_aux_phase), has already advanced one
    /// annealing tick.
    policy_phase_lr: f64,
    step: usize,
    last_aux: Option<AuxPhaseStats>,
    /// Non-finite-loss guard for the policy-phase policy-loss site (ADR 0056).
    /// Consulted once per minibatch: the skip fires on every non-finite
    /// occurrence, the `warn!` escalates by decades (ADR 0072). Surfaced by
    /// [`skipped_policy_updates`](Self::skipped_policy_updates).
    policy_loss_guard: FiniteLossGuard,
    /// Non-finite-loss guard for the policy-phase value-loss site.
    value_loss_guard: FiniteLossGuard,
    /// Non-finite-loss guard for the auxiliary-phase main-value-loss site.
    aux_main_value_guard: FiniteLossGuard,
    /// Non-finite-loss guard for the auxiliary-phase combined loss
    /// (`$\text{aux\_v\_loss} + \beta \cdot KL$`); its input is host-*derived* from the two summands
    /// already read, adding no sync (ADR 0056, Decision 5).
    aux_total_guard: FiniteLossGuard,
    /// Keeps non-finite data out of the rollout (ADR 0113): refuses a step
    /// whose reward or observation is non-finite, and a finished rollout
    /// whose advantages came out non-finite. See
    /// [`Self::dropped_transitions`], [`Self::dropped_observations`] and
    /// [`Self::discarded_rollouts`].
    rollout_guard: RolloutGuard,
    /// Counts and reports the actions chosen from a non-finite observation
    /// (ADR 0114).
    act_obs_guard: FiniteObsGuard,
    /// Whether the [`Agent`] impl explores and learns (`true`, the state a
    /// new agent starts in) or acts greedily and learns nothing; see
    /// [`Agent::set_training`].
    training: bool,
    /// The sample [`Agent::act`] drew while training, which
    /// [`Agent::on_transition`] then records with the step it produced.
    pending: Option<ActOutcome>,
    /// The next observation of the rollout's last step while that step
    /// leaves its episode `Running`, kept so the step can still be truncated
    /// if the driver ends the episode there; see `close_open_step`.
    continuation: Option<O>,
}

impl<P, V, O, const BOR: usize> std::fmt::Debug for PpgAgent<P, V, O, BOR>
where
    P: PpoPolicy<BOR> + PpgAuxValueHead<BOR>,
    V: PpoValue<BOR>,
    O: HostRow,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PpgAgent")
            .field("iteration", &self.iteration)
            .field("policy_phase_lr", &self.policy_phase_lr)
            .field("step", &self.step)
            .field("buffer_len", &self.buffer.len())
            .field("aux_slices", &self.aux_buffer.num_slices())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<P, V, O, const BOR: usize> PpgAgent<P, V, O, BOR>
where
    P: PpoPolicy<BOR> + PpgAuxValueHead<BOR>,
    V: PpoValue<BOR>,
    O: HostRow,
{
    /// Snapshots the policy without autodiff ([`valid`](burn::module::Module::valid)) for
    /// repeated greedy inference.
    ///
    /// Returns a frozen inference handle for use with
    /// [`act_greedy_env_row_with`](Self::act_greedy_env_row_with). Snapshot
    /// once after training, then reuse across many steps — the snapshot goes
    /// stale if the policy is updated again. Mirrors
    /// [`PpoAgent::inference_net`](crate::algorithms::ppo::ppo_agent::PpoAgent::inference_net).
    ///
    /// # Panics
    ///
    /// Panics if the policy network was lost to a panic inside an earlier
    /// optimizer step. Such an agent is poisoned and must be rebuilt — see
    /// `Slot`.
    #[must_use]
    pub fn inference_net(&self) -> P {
        let _ = self.policy();
        self.policy_snapshot.clone()
    }

    /// Deterministic env-space action row for `obs`, evaluated against a
    /// pre-snapshotted network on the plain device — no sampling, no autodiff
    /// graph.
    ///
    /// Equivalent to evaluating [`Agent::act`] in evaluation mode (the
    /// categorical mode is the argmax over logits, and `raw_to_env_row` is the
    /// identity for the discrete head), evaluated against a caller-held frozen
    /// snapshot from [`inference_net`](Self::inference_net). `Agent::act`
    /// itself also runs on the plain device via the agent's cached snapshot
    /// (ADR 0117).
    #[must_use]
    pub fn act_greedy_env_row_with(&self, net: &P, obs: &O) -> Vec<f32> {
        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        net.deterministic_env_row(batched)
    }
}

impl<P, V, O, const BOR: usize> PpgAgent<P, V, O, BOR>
where
    P: PpoPolicy<BOR> + PpgAuxValueHead<BOR>,
    V: PpoValue<BOR>,
    O: HostRow,
{
    /// Construct a new agent from a pre-built policy and value network.
    ///
    /// Initialises both Adam optimizers from `config.ppo.optimizer` (with
    /// optional gradient clipping), creates an empty rollout buffer sized to
    /// `config.ppo.batch_size()`, and an empty auxiliary buffer. The
    /// `total_iterations` value is used only for learning-rate annealing.
    ///
    /// The agent trains on `device` with autodiff on, and switches both
    /// networks to training ([`Module::train`](burn::module::Module::train)), so
    /// networks built on a plain device train as well.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`](rlevo_core::config::ConfigError) if `config`
    /// fails [`PpgConfig::validate`](rlevo_core::config::Validate::validate). In
    /// particular, PPG v1 supports sequential rollout only, so
    /// `config.ppo.num_envs != 1` is rejected here.
    pub fn new(
        policy: P,
        value: V,
        config: PpgConfig,
        device: Device,
        total_iterations: usize,
    ) -> Result<Self, rlevo_core::config::ConfigError> {
        config.validate()?;
        assert_batch_rank::<O, BOR>();
        let device = device.autodiff();
        let plain_device = device.clone().without_autodiff();
        let policy = policy.train();
        let value = value.train();
        let policy_snapshot = policy.valid();
        let value_snapshot = value.valid();
        let action_dim = policy.action_dim();
        let capacity = config.ppo.batch_size();

        let adam_policy = config.ppo.optimizer.clone();
        let policy_optim = match &config.ppo.clip_grad {
            Some(clip) => adam_policy.with_grad_clipping(Some(clip.clone())).init(),
            None => adam_policy.init(),
        };
        let adam_value = config.ppo.optimizer.clone();
        let value_optim = match &config.ppo.clip_grad {
            Some(clip) => adam_value.with_grad_clipping(Some(clip.clone())).init(),
            None => adam_value.init(),
        };

        let buffer = RolloutBuffer::new(capacity, action_dim);
        let aux_buffer = AuxRolloutBuffer::new();
        // What `current_learning_rate()` returns at `iteration == 0`: the
        // annealed rate at tick zero is the base rate, and with annealing off it
        // is the base rate throughout. Seeding the field here keeps a
        // `maybe_aux_phase` that somehow precedes any policy phase on-schedule
        // instead of stepping at an uninitialised rate.
        let policy_phase_lr = config.ppo.learning_rate;

        Ok(Self {
            training: true,

            pending: None,
            continuation: None,
            policy: Slot::new(policy),
            policy_snapshot,
            value: Slot::new(value),
            value_snapshot,
            policy_optim,
            value_optim,
            buffer,
            aux_buffer,
            config,
            device,
            plain_device,
            iteration: 0,
            total_iterations,
            policy_phase_lr,
            step: 0,
            last_aux: None,
            policy_loss_guard: FiniteLossGuard::new("ppg/policy_loss"),
            value_loss_guard: FiniteLossGuard::new("ppg/value_loss"),
            aux_main_value_guard: FiniteLossGuard::new("ppg/aux_main_value_loss"),
            aux_total_guard: FiniteLossGuard::new("ppg/aux_total_loss"),
            rollout_guard: RolloutGuard::new("ppg/rollout"),
            act_obs_guard: FiniteObsGuard::act("ppg/act"),
        })
    }

    /// Number of policy-phase updates completed so far.
    #[must_use]
    pub fn iteration(&self) -> usize {
        self.iteration
    }

    /// Total environment steps taken across all rollouts.
    #[must_use]
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of transitions currently held in the rollout buffer.
    #[must_use]
    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    /// Number of rollout slices currently held in the auxiliary buffer.
    ///
    /// The auxiliary phase fires when this reaches `config.n_iteration`.
    #[must_use]
    pub fn aux_buffer_slices(&self) -> usize {
        self.aux_buffer.num_slices()
    }

    /// Total policy-phase iterations the agent was initialised to run.
    ///
    /// Used only for learning-rate annealing; has no effect when
    /// `config.ppo.anneal_lr` is `false`.
    #[must_use]
    pub fn total_iterations(&self) -> usize {
        self.total_iterations
    }

    /// Policy-phase **policy** updates skipped for a non-finite loss (ADR 0056,
    /// ADR 0072).
    ///
    /// Counts the `ppg/policy_loss` site only, and counts **minibatches**: the guard is consulted
    /// once per minibatch inside `policy_phase_update`, so one phase
    /// can contribute up to `$\text{update\_epochs} \times \text{num\_minibatches}$` to this total.
    /// It is a lifetime count over every policy phase the agent has run, never reset.
    ///
    /// # Relationship to the reported mean
    ///
    /// The policy phase's reported mean loss divides by the `policy_healthy` count of
    /// that *single* call — the per-call complement of this counter, not a
    /// duplicate of it. This accessor answers "how much of the run's step budget
    /// never reached the optimizer", which no per-call mean can express.
    ///
    #[must_use]
    pub const fn skipped_policy_updates(&self) -> u64 {
        self.policy_loss_guard.skipped()
    }

    /// Policy-phase **value** updates skipped for a non-finite loss (ADR 0056,
    /// ADR 0072).
    ///
    /// The `ppg/value_loss` site, counted per minibatch on the same terms as
    /// [`skipped_policy_updates`](Self::skipped_policy_updates). The two
    /// policy-phase sites are guarded independently — the value net can keep
    /// learning across a phase in which every policy step was skipped, and vice
    /// versa — so this is not a subset of, nor bounded by, that counter.
    #[must_use]
    pub const fn skipped_value_updates(&self) -> u64 {
        self.value_loss_guard.skipped()
    }

    /// Auxiliary-phase **main-value** updates skipped for a non-finite loss
    /// (ADR 0056, ADR 0072).
    ///
    /// The `ppg/aux_main_value_loss` site, counted per minibatch inside
    /// `maybe_aux_phase`.
    ///
    /// # Not comparable with the policy-phase counters
    ///
    /// The auxiliary phase runs on its own cadence — once every
    /// `config.n_iteration` policy phases, for `e_aux` epochs over the whole
    /// auxiliary buffer — so its attempt budget is unrelated to the policy
    /// phase's. A larger `aux_*` count than
    /// [`skipped_policy_updates`](Self::skipped_policy_updates) does **not**
    /// mean the auxiliary phase is the sicker half of the run; the two have
    /// different denominators. Compare each against its own phase's attempts.
    #[must_use]
    pub const fn skipped_aux_value_updates(&self) -> u64 {
        self.aux_main_value_guard.skipped()
    }

    /// Auxiliary-phase **combined-loss** updates skipped for a non-finite loss
    /// (ADR 0056, ADR 0072).
    ///
    /// The `ppg/aux_total_loss` site: the aux-value MSE plus `$\beta \cdot KL$`
    /// distillation term, counted per minibatch inside
    /// `maybe_aux_phase` on the same cadence caveat as
    /// [`skipped_aux_value_updates`](Self::skipped_aux_value_updates).
    ///
    /// # One guard, two reported quantities
    ///
    /// This site's guard input is host-*derived* —
    /// `total_val = aux_v_loss_val + kl_val * beta_clone`, rebuilt on the host
    /// from two scalars already read, rather than a third tensor read back (ADR
    /// 0056, Decision 5). It gates a single optimizer step that owns *both* the
    /// aux-value loss and the KL term, so on a skip **both** are excluded
    /// together. That is why [`AuxPhaseStats::aux_value_loss`] and
    /// [`AuxPhaseStats::policy_kl`] share the one `aux_total_healthy`
    /// denominator, and why four guards do not imply four independent counts
    /// over four independent quantities: three losses are individually gated,
    /// and the fourth gate covers two reported values at once.
    ///
    #[must_use]
    pub const fn skipped_aux_total_updates(&self) -> u64 {
        self.aux_total_guard.skipped()
    }

    /// Total gradient updates skipped for a non-finite loss across **all four**
    /// of PPG's loss sites — the canonical `skipped_updates` metric (ADR 0072,
    /// Decisions 2 and 3).
    ///
    /// PPG has more loss sites than any other agent in the crate, so this
    /// aggregate — not any single per-site accessor — is what its progress
    /// event logs. It exists so that adding a fifth guarded site cannot silently drop
    /// out of the reported metric: the sum is written once, here, rather than
    /// re-derived at each call site.
    ///
    /// The sum is `saturating_add`ed rather than `+`ed: a counter that pins at `u64::MAX` is a better
    /// failure mode for a long-lived agent than one that wraps in release or
    /// panics under `overflow-checks`. Reaching the ceiling is not physically
    /// attainable here, so the saturation is a convention, not a live concern.
    ///
    /// # What one unit means
    ///
    /// One skipped **minibatch** at one site — not one skipped phase call. Policy-phase sites
    /// accumulate over `$\text{update\_epochs} \times \text{num\_minibatches}$` per
    /// `policy_phase_update`; auxiliary-phase sites over
    /// `$e_{aux} \times$` (auxiliary minibatches) per firing of
    /// `maybe_aux_phase`, which is itself on a `n_iteration` cadence.
    /// Because the four terms are measured against different denominators, the aggregate is a
    /// **health signal**, not a rate: read it as "this many optimizer steps were bought and not
    /// received", and use the per-site accessors to attribute them.
    ///
    /// # `$\text{applied} = \text{attempts} - \text{skipped}$`
    ///
    /// Every guard is consulted on an attempt that was already made — the
    /// forward pass and loss ran — so a skip is always a subset of an attempt
    /// and the subtraction can never underflow. The per-call complements are the
    /// `*_healthy` locals behind the policy phase's statistics and [`AuxPhaseStats`]: they
    /// denominate that one call's means, while this counter is the lifetime
    /// total. Complements, not duplicates.
    ///
    #[must_use]
    pub const fn skipped_updates(&self) -> u64 {
        self.policy_loss_guard
            .skipped()
            .saturating_add(self.value_loss_guard.skipped())
            .saturating_add(self.aux_main_value_guard.skipped())
            .saturating_add(self.aux_total_guard.skipped())
    }

    /// Steps kept out of the rollout for a non-finite reward (ADR 0113).
    ///
    /// The step is not stored, and the step before it is closed as a
    /// truncation that bootstraps from its own next observation, so the
    /// advantages never run through the missing step. The environment step
    /// still counts in [`step`](Self::step).
    ///
    /// A step with a non-finite reward **and** a non-finite observation
    /// counts here only: the reward is checked first.
    #[must_use]
    pub const fn dropped_transitions(&self) -> u64 {
        self.rollout_guard.dropped_transitions()
    }

    /// Steps kept out of the rollout for a non-finite observation, their
    /// reward being finite (ADR 0113).
    ///
    /// The step's own observation must be finite. Its next observation must
    /// be too, unless the step terminated its episode: a terminated step
    /// bootstraps nothing, so a diverged environment's last step, which
    /// carries the non-finite observation as it was read, is kept.
    #[must_use]
    pub fn dropped_observations(&self) -> u64 {
        self.rollout_guard.dropped_observations()
    }

    /// Finished rollouts discarded whole because a stored log-probability,
    /// advantage or return was non-finite (ADR 0113).
    ///
    /// Rewards and observations are checked per step, so what reaches this
    /// check is a network output: a diverged value or policy network, or an
    /// overflow in the advantage recursion. No update runs on a discarded
    /// rollout and it is not kept for the auxiliary phase, which therefore
    /// waits for `n_iteration` usable rollouts. [`iteration`](Self::iteration)
    /// still advances, because the rollout was collected and the
    /// learning-rate schedule is a schedule over collected rollouts.
    #[must_use]
    pub const fn discarded_rollouts(&self) -> u64 {
        self.rollout_guard.discarded_rollouts()
    }

    /// Actions chosen from a non-finite observation (ADR 0114).
    ///
    /// [`Agent::act`] checks the observation it is given, while training and
    /// while evaluating. A network cannot make a meaningful choice from a
    /// `NaN`: the categorical head answers with action `0`.
    /// The agent returns that action unchanged, since any substitute would
    /// make a broken run look healthy, and counts it here; a warning names
    /// the count on a decade schedule. A non-zero count means the
    /// environment is emitting non-finite observations.
    #[must_use]
    pub fn degenerate_action_selections(&self) -> u64 {
        self.act_obs_guard.count()
    }

    /// Counts and reports `obs` if it is non-finite. Called once by each
    /// [`Agent::act`], before the network sees the observation.
    fn report_observation(&self, obs: &O) {
        let mut scratch = Vec::new();
        self.act_obs_guard.report(obs.row_is_finite(&mut scratch));
    }

    /// What every head's [`Agent::emit_metrics`] reports.
    fn rl_counters(&self) -> Vec<Metric> {
        vec![
            rl_counter("env_steps", self.step() as u64),
            rl_counter("iterations", self.iteration() as u64),
            rl_counter("skipped_updates", self.skipped_updates()),
            rl_counter("dropped_transitions", self.dropped_transitions()),
            rl_counter("dropped_observations", self.dropped_observations()),
            rl_counter("discarded_rollouts", self.discarded_rollouts()),
            rl_counter(
                "degenerate_action_selections",
                self.degenerate_action_selections(),
            ),
        ]
    }

    /// The active configuration.
    #[must_use]
    pub fn config(&self) -> &PpgConfig {
        &self.config
    }

    /// Statistics from the most recent auxiliary phase, or `None` if no
    /// auxiliary phase has run yet.
    pub fn last_aux_phase(&self) -> Option<AuxPhaseStats> {
        self.last_aux
    }

    /// Borrows the policy network.
    ///
    /// # Panics
    ///
    /// Panics if the policy slot was poisoned by a panic inside a previous
    /// optimizer step — see [`Slot::get`].
    fn policy(&self) -> &P {
        self.policy.get()
    }

    /// Borrows the value network.
    ///
    /// # Panics
    ///
    /// Panics if the value slot was poisoned by a panic inside a previous
    /// optimizer step — see [`Slot::get`].
    fn value(&self) -> &V {
        self.value.get()
    }

    /// Learning rate the **next** policy phase will use, accounting for linear
    /// annealing.
    ///
    /// Returns `config.ppo.learning_rate` unchanged when `anneal_lr` is
    /// `false`; otherwise linearly decays toward zero over `total_iterations`,
    /// reaching exactly `0.0` at `iteration == total_iterations`.
    ///
    /// This is a *forward-looking* read: it is a pure function of `iteration`,
    /// which `policy_phase_update` increments on
    /// its way out. Called after an update, it therefore reports one annealing
    /// tick *past* the rate that update applied — and at the end of a run it
    /// reports `0.0`. Anything that must step at the rate of the phase that just
    /// ran reads `policy_phase_lr` instead; that is exactly what the auxiliary
    /// phase does (see `maybe_aux_phase`).
    #[must_use]
    pub fn current_learning_rate(&self) -> f64 {
        if self.config.ppo.anneal_lr {
            annealed_learning_rate(
                self.config.ppo.learning_rate,
                self.iteration,
                self.total_iterations,
            )
        } else {
            self.config.ppo.learning_rate
        }
    }

    /// Sample one action for a single observation during a training rollout.
    ///
    /// Runs forward passes through both the policy (to obtain action, log-prob,
    /// and entropy) and the main value network (to obtain the baseline value
    /// estimate). All values are pushed into the rollout buffer via
    /// [`record_step`](Self::record_step).
    ///
    /// For evaluation use [`Agent::act`] with `set_training(false)` (no
    /// exploration noise) or
    /// [`act_greedy_env_row_with`](Self::act_greedy_env_row_with) (against a
    /// caller-held frozen snapshot); both run on the plain device without
    /// autodiff graph overhead (ADR 0117).
    ///
    /// # Panics
    ///
    /// Panics if the policy or value network was lost to a panic inside an
    /// earlier optimizer step. Such an agent is poisoned and must be rebuilt —
    /// see [`Slot`].
    fn sample(&self, obs: &O, rng: &mut (impl Rng + ?Sized)) -> ActOutcome {
        let _ = self.policy();
        let _ = self.value();
        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);

        let sample = self
            .policy_snapshot
            .sample_with_logprob(batched.clone(), rng);
        let raw_row = P::action_row_from_tensor(&sample.action, 0);
        let env_row = self.policy_snapshot.raw_to_env_row(&raw_row);

        let log_prob = sample.log_prob.into_scalar::<f32>();

        let value = self.value_snapshot.forward(batched).into_scalar::<f32>();

        ActOutcome {
            raw_row,
            env_row,
            log_prob,
            value,
        }
    }

    /// Logs one iteration's statistics as an update-rate event
    /// ([`UPDATE_TARGET`]): every field but `step` is a metric under `rl/`.
    ///
    /// The step, iteration and skipped-update counts are not repeated here;
    /// they are the counters `emit_metrics` reports. The three auxiliary
    /// fields are `Option`s, `None` on an iteration with no auxiliary phase,
    /// so that iteration records nothing for them: a `0.0` there would be
    /// read as a loss of zero.
    fn log_update(&self, stats: &PpoUpdateStats, aux: Option<AuxPhaseStats>) {
        tracing::info!(
            target: UPDATE_TARGET,
            step = self.step,
            "rl/policy_loss" = stats.policy_loss,
            "rl/value_loss" = stats.value_loss,
            "rl/entropy" = stats.entropy,
            "rl/approx_kl" = stats.approx_kl,
            "rl/old_approx_kl" = stats.old_approx_kl,
            "rl/clip_frac" = stats.clip_frac,
            "rl/explained_variance" = stats.explained_variance,
            "rl/epochs_run" = stats.epochs_run,
            "rl/min_log_std" = stats.min_log_std,
            "rl/max_log_std" = stats.max_log_std,
            "rl/learning_rate" = self.current_learning_rate(),
            "rl/aux_main_value_loss" = aux.map(|a| a.main_value_loss),
            "rl/aux_value_loss" = aux.map(|a| a.aux_value_loss),
            "rl/aux_policy_kl" = aux.map(|a| a.policy_kl),
            "ppg update"
        );
    }

    /// Pushes one step into the rollout buffer.
    ///
    /// `next_obs` is the transition's continuation observation, used only on a
    /// [`EpisodeStatus::Truncated`] step to compute the `V(s_continuation)`
    /// bootstrap for partial-episode bootstrapping (ADR 0048). It must be the
    /// **pre-reset** observation from the snapshot `env.step` returned. See
    /// [`PpoAgent::record_step`](crate::algorithms::ppo::ppo_agent::PpoAgent::record_step).
    ///
    /// # Panics
    ///
    /// Panics if `status` is [`EpisodeStatus::Truncated`] and the value network
    /// was lost to a panic inside an earlier optimizer step — the bootstrap
    /// forward reads it. Such an agent is poisoned and must be rebuilt — see
    /// [`Slot`].
    fn record_step(
        &mut self,
        obs: O,
        action: &ActOutcome,
        reward: f32,
        next_obs: &O,
        status: EpisodeStatus,
    ) {
        let end = match status {
            EpisodeStatus::Truncated => StepEnd::Truncated {
                bootstrap_value: self.value_of(next_obs),
            },
            EpisodeStatus::Terminated => StepEnd::Terminated,
            EpisodeStatus::Running => StepEnd::Running,
        };
        self.buffer
            .push_step(
                obs,
                &action.raw_row,
                action.log_prob,
                action.value,
                reward,
                end,
            )
            .expect(ROOM_FOR_A_STEP);
        self.step += 1;
    }

    /// One main-value-network forward on a single observation (plain device,
    /// no autodiff graph).
    fn value_of(&self, obs: &O) -> f32 {
        let _ = self.value();
        let batched: Tensor<BOR> = upload_one::<O, BOR>(obs, &self.plain_device);
        self.value_snapshot.forward(batched).into_scalar::<f32>()
    }

    /// Computes GAE advantages/returns from `last_obs`. Identical to PPO's
    /// finalize step.
    ///
    /// As in
    /// [`PpoAgent::finalize_rollout`](crate::algorithms::ppo::ppo_agent::PpoAgent::finalize_rollout),
    /// `last_obs` is consulted only when the rollout's final step left the
    /// episode `Running`; otherwise the value forward is skipped.
    ///
    /// # Panics
    ///
    /// Panics if the rollout's final step left the episode `Running` and the
    /// value network was lost to a panic inside an earlier optimizer step —
    /// the bootstrap forward reads it. Such an agent is poisoned and must be
    /// rebuilt — see [`Slot`].
    fn finalize_rollout(&mut self, last_obs: &O) {
        let last_value = if self.buffer.last_step_ended() {
            0.0
        } else {
            self.value_of(last_obs)
        };
        self.buffer.finish(
            last_value,
            self.config.ppo.gamma,
            self.config.ppo.gae_lambda,
        );
    }

    /// Snapshots the current finished rollout's observations and target
    /// returns into the auxiliary buffer.
    ///
    /// Must be called **after** [`Self::finalize_rollout`] (so returns are
    /// populated) and **before** [`Self::policy_phase_update`] (which will
    /// clear the rollout). The `$\pi_{old}$` logits for the distillation KL are
    /// **not** captured here — they are computed fresh at the start of
    /// [`Self::maybe_aux_phase`] against the post-policy-phase policy, so
    /// the distillation preserves (rather than undoes) the policy-phase's
    /// learning.
    fn snapshot_into_aux_buffer(&mut self) {
        if self.buffer.is_empty() {
            return;
        }
        self.aux_buffer
            .push_slice(self.buffer.obs(), self.buffer.returns())
            .expect("a finished rollout has one return for each observation");
    }

    /// PPO policy-phase update.
    ///
    /// Structurally mirrors
    /// [`crate::algorithms::ppo::ppo_agent::PpoAgent::update`].
    /// Clears the rollout buffer, increments the iteration counter, returns
    /// the same [`PpoUpdateStats`].
    ///
    /// The annealed learning rate is snapshotted once, *before* the increment,
    /// and retained in `policy_phase_lr` so the auxiliary phase that may follow
    /// this update steps at the same rate.
    ///
    /// # Panics
    ///
    /// Panics if the policy or value network was lost to a panic inside an
    /// earlier optimizer step. Such an agent is poisoned and must be rebuilt —
    /// see [`Slot`]. The forward passes, the losses, and `backward` all run
    /// against a borrow, so a panic in any of them leaves the agent usable;
    /// only a panic inside an optimizer step poisons a network.
    // The body is one linear pipeline — sample, forward, loss, backward,
    // optimizer step, priority writeback, metrics — with a borrow structure
    // around the module slot that the inline comments below depend on. Splitting
    // it into helpers to satisfy the line count would thread that borrow through
    // signatures without making the sequence easier to follow.
    #[allow(clippy::too_many_lines)]
    // Divisor/normalizer derived from a count -- batch size, minibatch count,
    // history length, iteration number. All are bounded by configured sizes far
    // below f32's 2^24 (f64's 2^53) exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    fn policy_phase_update(&mut self, rng: &mut (impl Rng + ?Sized)) -> PpoUpdateStats {
        let batch_size = self.buffer.len();
        let mb_size = (batch_size / self.config.ppo.num_minibatches.max(1)).max(1);
        // Read before `self.iteration += 1` below, so this is the rate for the
        // phase about to run. Retained for the auxiliary phase, which belongs to
        // this policy phase and must not anneal ahead of it.
        let lr = self.current_learning_rate();
        self.policy_phase_lr = lr;

        let mut policy_loss_acc = 0.0_f32;
        let mut value_loss_acc = 0.0_f32;
        let mut entropy_acc = 0.0_f32;
        let mut clip_frac_acc = 0.0_f32;
        let mut last_kl = 0.0_f32;
        let mut first_old_kl = 0.0_f32;
        let mut mb_count = 0_usize;
        let mut epochs_run = 0_usize;
        // Denominators for the two gated means: only minibatches whose loss was
        // finite and applied (ADR 0056, Decision 3). `mb_count` still denominates
        // the ungated diagnostics.
        let mut policy_healthy = 0_usize;
        let mut value_healthy = 0_usize;

        'epochs: for _epoch in 0..self.config.ppo.update_epochs {
            epochs_run += 1;
            let indices = self.buffer.indices_shuffled(rng);
            let mut kl_sum = 0.0_f32;
            let mut kl_count = 0_usize;

            for chunk in indices.chunks(mb_size) {
                if chunk.is_empty() {
                    continue;
                }
                let Minibatch {
                    obs: obs_batch,
                    action_flat,
                    log_probs: old_lp,
                    values: old_v,
                    returns,
                    advantages: advs_raw,
                } = self
                    .buffer
                    .minibatch::<BOR>(chunk, &self.device)
                    .expect(FINISHED_ROLLOUT);
                let actions: P::ActionTensor =
                    P::action_tensor_from_flat(&action_flat, chunk.len(), &self.device);
                let advs = if self.config.ppo.normalize_advantages {
                    normalize_advantages(advs_raw)
                } else {
                    advs_raw
                };

                // Policy update. Everything up to `step_with` runs on a borrow,
                // so a panic in the forward/loss/backward region leaves the
                // slot intact.
                let eval = self.policy().evaluate(obs_batch.clone(), actions);
                let pg = clipped_surrogate_loss(
                    eval.log_prob.clone(),
                    old_lp.clone(),
                    advs,
                    self.config.ppo.clip_coef,
                )
                .expect(ONE_CHUNK);
                let entropy_mean = eval.entropy.mean();
                let policy_loss = pg.clone()
                    - entropy_mean
                        .clone()
                        .mul_scalar(self.config.ppo.entropy_coef);
                let policy_loss_val = policy_loss.clone().into_scalar::<f32>();

                let kl = approx_kl(eval.log_prob.clone(), old_lp.clone()).expect(ONE_CHUNK);
                let cf = clip_fraction(
                    eval.log_prob.clone(),
                    old_lp.clone(),
                    self.config.ppo.clip_coef,
                )
                .expect(ONE_CHUNK);
                // Capture the pre-update (k1) KL on the very first minibatch,
                // before any gradient step has perturbed the policy, matching
                // `PpoAgent::update`.
                if mb_count == 0 {
                    first_old_kl =
                        old_approx_kl(eval.log_prob.clone(), old_lp.clone()).expect(ONE_CHUNK);
                }
                kl_sum += kl;
                kl_count += 1;

                // ADR 0056: `policy_loss_val` is already host-resident,
                // so the finiteness check costs no extra sync. A non-finite
                // loss skips `backward()` + the optimizer step and is excluded
                // from the reported mean.
                if self.policy_loss_guard.check(policy_loss_val) {
                    let grads = policy_loss.backward();
                    let grads_params = GradientsParams::from_grads(grads, self.policy());
                    self.policy
                        .step_with(&mut self.policy_optim, lr, grads_params);
                    policy_loss_acc += policy_loss_val;
                    policy_healthy += 1;
                }

                // Value update.
                let new_v = self.value().forward(obs_batch);
                let v_loss = if self.config.ppo.clip_value_loss {
                    clipped_value_loss(new_v, old_v, returns, self.config.ppo.clip_coef)
                } else {
                    unclipped_value_loss(new_v, returns)
                }
                .expect(ONE_CHUNK);
                let v_loss_scaled = v_loss.clone().mul_scalar(self.config.ppo.value_coef);
                let v_loss_val = v_loss.into_scalar::<f32>();
                // ADR 0056: same guard type for the value site, counted
                // separately from the policy site — its own per-site total
                // (`skipped_value_updates`) and its own decade `warn!` schedule,
                // and, like the policy site, its skip fires on every non-finite
                // minibatch rather than only the first (ADR 0056, Decision 3;
                // ADR 0072).
                if self.value_loss_guard.check(v_loss_val) {
                    let grads = v_loss_scaled.backward();
                    let grads_params = GradientsParams::from_grads(grads, self.value());
                    self.value
                        .step_with(&mut self.value_optim, lr, grads_params);
                    value_loss_acc += v_loss_val;
                    value_healthy += 1;
                }

                entropy_acc += entropy_mean.into_scalar::<f32>();
                clip_frac_acc += cf;
                mb_count += 1;
            }

            let mean_kl = if kl_count == 0 {
                0.0
            } else {
                kl_sum / kl_count as f32
            };
            last_kl = mean_kl;

            if let Some(target) = self.config.ppo.target_kl
                && mean_kl > 1.5 * target
            {
                break 'epochs;
            }
        }

        if policy_healthy > 0 {
            self.policy_snapshot = self.policy().valid();
        }
        if value_healthy > 0 {
            self.value_snapshot = self.value().valid();
        }

        // Value-net health over the whole rollout, computed before the buffer
        // is cleared, matching `PpoAgent::update`. Returns/values are the
        // CPU-resident slices the buffer already holds, so this adds no
        // forward pass.
        let ev = explained_variance(self.buffer.returns(), self.buffer.values())
            .expect("the rollout buffer holds one value for each return");

        // Wired only because PPG reports through PPO's `PpoUpdateStats`; PPG has
        // no continuous head in v1, so both of these are always `None`. A future
        // Gaussian PPG head would reuse `TanhGaussianPolicyHead` and would then
        // inherit its log_std bound and its one-shot-per-bound clamp warnings
        // here — the ceiling half included, which is why `max_log_std` is wired
        // now alongside the minimum rather than left for that head to add
        // later (ADR 0049, Decision 4).
        let min_log_std = self.policy().min_log_std();
        let max_log_std = self.policy().max_log_std();

        self.buffer.clear();
        self.iteration += 1;

        // The two gated losses divide by their own healthy counts (`0.0`, not
        // NaN, when every minibatch skipped); the ungated diagnostics keep the
        // total minibatch denominator (ADR 0056, Decision 3).
        let denom = mb_count.max(1) as f32;
        PpoUpdateStats {
            policy_loss: if policy_healthy == 0 {
                0.0
            } else {
                policy_loss_acc / policy_healthy as f32
            },
            value_loss: if value_healthy == 0 {
                0.0
            } else {
                value_loss_acc / value_healthy as f32
            },
            entropy: entropy_acc / denom,
            approx_kl: last_kl,
            old_approx_kl: first_old_kl,
            clip_frac: clip_frac_acc / denom,
            explained_variance: ev,
            epochs_run,
            min_log_std,
            max_log_std,
        }
    }

    /// Runs the auxiliary phase if the auxiliary buffer is full.
    ///
    /// When `aux_buffer.num_slices() >= n_iteration`, iterates `e_aux` epochs
    /// of auxiliary updates:
    ///
    /// - main-value MSE against target returns,
    /// - aux-value-head MSE against target returns,
    /// - `$\beta \cdot KL(\pi_{old} \Vert \pi_{new})$` distillation pulling the policy back to the
    ///   snapshot taken at the *start* of the auxiliary phase (i.e. the
    ///   policy that has just finished `n_iteration` policy-phase updates).
    ///
    /// Drains the buffer afterwards. If the buffer reports ready with zero
    /// buffered steps (impossible under normal `Agent` driving, where
    /// `num_steps >= 1`, but reachable if empty slices are pushed directly),
    /// logs a `tracing::warn!`, clears the buffer, and returns `None`.
    /// Otherwise, no-op.
    ///
    /// # Learning rate
    ///
    /// Both optimizer steps use `policy_phase_lr` — the rate the policy phase
    /// this auxiliary phase accompanies actually applied — **not**
    /// [`current_learning_rate`](Self::current_learning_rate), which has already
    /// advanced past it. This matches `CleanRL`'s `ppg_procgen.py`, where the
    /// `# AUXILIARY PHASE` block is nested inside the phase body, shares the
    /// policy optimizer, and never rewrites its `lr`; and Algorithm 1 of Cobbe
    /// et al. (2021), where the auxiliary phase sits inside the phase rather
    /// than after a schedule tick. Reading the annealed rate here instead made
    /// every auxiliary phase run one tick early and, whenever
    /// `total_iterations % n_iteration == 0`, made the final one a bit-exact
    /// no-op at `lr == 0.0`.
    ///
    /// # Panics
    ///
    /// Panics if the auxiliary phase runs and the policy or value network was
    /// lost to a panic inside an earlier optimizer step. Such an agent is
    /// poisoned and must be rebuilt — see [`Slot`]. A call that returns `None`
    /// without running the phase reads neither network.
    // The body is one linear pipeline — snapshot old logits, iterate aux epochs
    // and minibatches, step main-value and policy slots under separate loss
    // guards, refresh snapshots, return stats — matching `policy_phase_update`.
    #[allow(clippy::too_many_lines)]
    // Divisor/normalizer derived from a count -- batch size, minibatch count,
    // history length, iteration number. All are bounded by configured sizes far
    // below f32's 2^24 (f64's 2^53) exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    fn maybe_aux_phase(&mut self, rng: &mut (impl Rng + ?Sized)) -> Option<AuxPhaseStats> {
        if !self.aux_buffer.is_ready(self.config.n_iteration) {
            return None;
        }
        let e_aux = self.config.e_aux;
        let mb_size = self.config.aux_batch_size.max(1);
        let beta_clone = self.config.beta_clone;
        // The accompanying policy phase's rate, not the next one's.
        let lr = self.policy_phase_lr;
        let total_steps = self.aux_buffer.len_steps();
        if total_steps == 0 {
            tracing::warn!(
                site = "ppg/maybe_aux_phase",
                n_iteration = self.config.n_iteration,
                "auxiliary buffer is ready with zero buffered steps; clearing and skipping auxiliary phase"
            );
            self.aux_buffer.clear();
            return None;
        }

        // Snapshot `$\pi_{old}$` once, against the current (post-policy-phase) policy. Stored flat
        // row-major so minibatch slicing is a trivial copy.
        let (old_logits_flat, num_actions) = self.compute_old_logits_flat();

        let mut main_v_acc = 0.0_f32;
        let mut aux_v_acc = 0.0_f32;
        let mut kl_acc = 0.0_f32;
        let mut mb_count = 0_usize;
        let mut epochs_run = 0_usize;
        // Healthy-minibatch denominators for the two gated aux losses
        // (ADR 0056, Decision 3). The main-value site feeds `main_v_acc`; the combined
        // aux site feeds both `aux_v_acc` and `kl_acc`, so they share a count.
        let mut main_v_healthy = 0_usize;
        let mut aux_total_healthy = 0_usize;

        for _epoch in 0..e_aux {
            epochs_run += 1;
            let indices = self.aux_buffer.indices_shuffled(rng);

            for chunk in indices.chunks(mb_size) {
                if chunk.is_empty() {
                    continue;
                }
                let (obs_t, returns_t) = self
                    .aux_buffer
                    .gather_minibatch::<BOR>(chunk, &self.device)
                    .expect("the indices are the ones the auxiliary buffer drew");

                let mut old_logits_mb: Vec<f32> = Vec::with_capacity(chunk.len() * num_actions);
                for &global in chunk {
                    let start = global * num_actions;
                    let end = start + num_actions;
                    old_logits_mb.extend_from_slice(&old_logits_flat[start..end]);
                }
                let old_logits_t: Tensor<2> = Tensor::from_data(
                    TensorData::new(old_logits_mb, vec![chunk.len(), num_actions]),
                    &self.device,
                );

                // Main value-net update. As in the policy phase, all fallible
                // work runs on a borrow ahead of `step_with`.
                let new_v = self.value().forward(obs_t.clone());
                let v_loss = unclipped_value_loss(new_v, returns_t.clone()).expect(ONE_CHUNK);
                let v_loss_val = v_loss.clone().into_scalar::<f32>();
                // ADR 0056: skip backward + step on a non-finite
                // main-value loss; exclude it from the reported mean.
                if self.aux_main_value_guard.check(v_loss_val) {
                    let grads = v_loss.backward();
                    let grads_params = GradientsParams::from_grads(grads, self.value());
                    self.value
                        .step_with(&mut self.value_optim, lr, grads_params);
                    main_v_acc += v_loss_val;
                    main_v_healthy += 1;
                }

                // Policy-net update: aux-value MSE + `$\beta$` `$\cdot$` KL distillation.
                let (aux_v_pred, new_logits) =
                    PpgAuxValueHead::aux_value_and_logits(self.policy(), obs_t);
                let aux_v_loss = unclipped_value_loss(aux_v_pred, returns_t).expect(ONE_CHUNK);
                // Both come from this head: the old logits were read from it
                // at `num_actions` a row when the phase began, and are
                // gathered here for the rows of this chunk.
                let kl = policy_kl_categorical(old_logits_t, new_logits)
                    .expect("old and new logits are one head's, over one chunk");
                let aux_v_loss_val = aux_v_loss.clone().into_scalar::<f32>();
                let kl_val = kl.clone().into_scalar::<f32>();
                let total = aux_v_loss + kl.mul_scalar(beta_clone);
                // ADR 0056: `$\text{total} = \text{aux\_v\_loss} + \beta \cdot \text{kl}$` is never
                // read host-side, so guard on the host-*derived* scalar built from its two
                // already-read summands — no extra device→host sync. Both accumulators this site
                // feeds are excluded on a skip.
                let total_val = aux_v_loss_val + kl_val * beta_clone;
                if self.aux_total_guard.check(total_val) {
                    let grads = total.backward();
                    let grads_params = GradientsParams::from_grads(grads, self.policy());
                    self.policy
                        .step_with(&mut self.policy_optim, lr, grads_params);
                    aux_v_acc += aux_v_loss_val;
                    kl_acc += kl_val;
                    aux_total_healthy += 1;
                }

                mb_count += 1;
            }
        }

        if main_v_healthy > 0 {
            self.value_snapshot = self.value().valid();
        }
        if aux_total_healthy > 0 {
            self.policy_snapshot = self.policy().valid();
        }

        self.aux_buffer.clear();

        // Each gated loss divides by its own healthy count (`0.0`, not NaN,
        // when every minibatch skipped); `minibatches` still reports the total
        // count attempted (ADR 0056, Decision 3).
        let stats = AuxPhaseStats {
            main_value_loss: if main_v_healthy == 0 {
                0.0
            } else {
                main_v_acc / main_v_healthy as f32
            },
            // `aux_value_loss` and `policy_kl` intentionally share the `aux_total_healthy`
            // denominator: both are fed by the single aux-total guard site
            // (`$\text{aux\_v\_loss} + \beta\,\text{kl}$`), so they are applied and skipped
            // together — this is not a copy-pasted divisor.
            aux_value_loss: if aux_total_healthy == 0 {
                0.0
            } else {
                aux_v_acc / aux_total_healthy as f32
            },
            policy_kl: if aux_total_healthy == 0 {
                0.0
            } else {
                kl_acc / aux_total_healthy as f32
            },
            epochs_run,
            minibatches: mb_count,
            learning_rate: lr,
        };
        self.last_aux = Some(stats);
        Some(stats)
    }

    /// Computes `$\pi_{old}$` logits for every step in the auxiliary buffer.
    ///
    /// Returns a row-major flat `Vec<f32>` of length
    /// `len_steps() * num_actions`, and `num_actions`, read from the shape
    /// of the logits the policy returned. Runs on the cached plain-device
    /// `policy_snapshot` in chunks so no autodiff graph is built and peak
    /// batch memory stays bounded.
    fn compute_old_logits_flat(&self) -> (Vec<f32>, usize) {
        const CHUNK: usize = 1024;
        let _ = self.policy();
        let numel_per_obs: usize = row_len::<O>();
        let total_steps = self.aux_buffer.len_steps();
        let mut out: Vec<f32> = Vec::new();
        let mut num_actions = 0_usize;

        for rows in self.aux_buffer.obs().chunks(CHUNK) {
            let n = rows.len();
            let mut obs_flat: Vec<f32> = Vec::with_capacity(n * numel_per_obs);
            for obs in rows {
                obs.write_host_row(&mut obs_flat);
            }
            let obs_batch: Tensor<BOR> = upload_rows::<O, BOR>(obs_flat, n, &self.plain_device);
            let logits = PpgAuxValueHead::logits(&self.policy_snapshot, obs_batch);
            if out.is_empty() {
                num_actions = logits.dims()[1];
                out.reserve_exact(total_steps * num_actions);
            }
            let logits_data = logits.into_data().convert::<f32>();
            out.extend_from_slice(
                logits_data
                    .as_slice::<f32>()
                    .expect("TensorData::convert::<f32> above guarantees f32 storage"),
            );
        }
        (out, num_actions)
    }

    /// Truncates the rollout's last step when the driver ends its episode
    /// without the environment ending it: at the driver's `max_steps` cut, or
    /// when it switches phase. That step was recorded `Running`, so GAE would
    /// otherwise bootstrap from, and carry the advantage recursion into, the
    /// next step recorded, the first of a new episode after its reset. It
    /// bootstraps from its own next observation instead (ADR 0048).
    fn close_open_step(&mut self) {
        if let Some(next_obs) = self.continuation.take() {
            let bootstrap_value = self.value_of(&next_obs);
            self.buffer
                .truncate_last_step(bootstrap_value)
                .expect(OPEN_STEP);
        }
    }
}

/// Driven through [`Agent`], the agent samples from its policy while
/// training and acts on the most probable action otherwise.
///
/// Each training step [`on_transition`](Agent::on_transition) records the
/// step with the sample [`act`](Agent::act) drew. When the rollout holds
/// `num_steps` steps it finishes the rollout on the step's `next_obs`, keeps
/// it for the auxiliary phase, runs the policy phase, and runs the auxiliary
/// phase when its cadence is due. A rollout the driver leaves unfinished is
/// not used. While evaluating it does nothing.
///
/// A step after which the driver ends the episode, or switches phase,
/// without the environment ending it becomes a truncation that bootstraps
/// from its own next observation, so the advantages never run across the
/// driver's reset into the next episode.
///
/// A step whose reward or observation is non-finite is not recorded, and
/// the step before it becomes such a truncation too. Its next observation
/// may be non-finite if the step is `Terminated`, since nothing reads it.
/// If a finished rollout still holds a non-finite advantage, return or
/// log-probability, the agent discards the rollout: it neither keeps it
/// nor runs a phase on it (ADR 0113).
///
/// `act` returns the head's action for a non-finite observation as the head
/// produced it, and counts it
/// ([`degenerate_action_selections`](PpgAgent::degenerate_action_selections),
/// ADR 0114).
///
/// [`emit_metrics`](Agent::emit_metrics) reports seven [`Metric::Counter`]s,
/// each a total since the agent was built, under `rl/`: `rl/env_steps`
/// ([`step`](PpgAgent::step)), `rl/iterations`
/// ([`iteration`](PpgAgent::iteration)), `rl/skipped_updates`
/// ([`skipped_updates`](PpgAgent::skipped_updates)),
/// `rl/dropped_transitions`
/// ([`dropped_transitions`](PpgAgent::dropped_transitions)),
/// `rl/dropped_observations`
/// ([`dropped_observations`](PpgAgent::dropped_observations)),
/// `rl/discarded_rollouts`
/// ([`discarded_rollouts`](PpgAgent::discarded_rollouts)) and
/// `rl/degenerate_action_selections`
/// ([`degenerate_action_selections`](PpgAgent::degenerate_action_selections)).
///
/// # Panics
///
/// `act` panics when the head's
/// [`num_actions`](crate::algorithms::ppg::policies::PpgCategoricalPolicyHead::num_actions)
/// is not `A::ACTION_COUNT`. Nothing ties the two at construction, since the
/// agent does not name its action type, so the first `act` checks it.
///
/// `on_transition` panics, while training, when no [`act`](Agent::act)
/// preceded it: there is no sample to record.
impl<V, O, A> Agent<O, A>
    for PpgAgent<crate::algorithms::ppg::policies::PpgCategoricalPolicyHead, V, O, 2>
where
    V: PpoValue<2>,
    O: HostRow,
    A: DiscreteAction,
{
    fn act(&mut self, obs: &O, rng: &mut dyn Rng) -> A {
        let num_actions = self.policy().num_actions();
        assert_eq!(
            num_actions,
            A::ACTION_COUNT,
            "PpgAgent: the policy head chooses among {num_actions} actions, but the action type \
             has ACTION_COUNT = {}",
            A::ACTION_COUNT,
        );
        self.report_observation(obs);
        if self.training {
            let sample = self.sample(obs, rng);
            let action = crate::algorithms::ppo::policies::categorical::discrete_action_from_row::<A>(
                &sample.env_row,
            );
            self.pending = Some(sample);
            action
        } else {
            let batched: Tensor<2> = upload_one::<O, 2>(obs, &self.plain_device);
            debug_assert!(
                !batched.device().is_autodiff(),
                "PPG evaluation Agent::act must upload onto plain_device (ADR 0117)"
            );
            A::from_index(self.policy_snapshot.greedy_action_index(batched))
        }
    }

    fn on_transition(&mut self, t: Transition<&O, &A>, rng: &mut dyn Rng) {
        if !self.training {
            return;
        }
        let sample = self
            .pending
            .take()
            .expect("a training step's act precedes its on_transition");
        if !self
            .rollout_guard
            .admit_step(t.obs, t.reward, t.next_obs, t.status)
        {
            // The environment step happened, so it counts; the step is not
            // stored. The step before it, if it is still open, ends here: it
            // bootstraps from its own next observation, which was checked
            // when that step was admitted (ADR 0113).
            self.step += 1;
            self.close_open_step();
            return;
        }
        self.record_step(t.obs.clone(), &sample, t.reward, t.next_obs, t.status);
        if self.buffer.len() == self.config.ppo.num_steps {
            self.finalize_rollout(t.next_obs);
            if self.rollout_guard.admit_rollout(&self.buffer) {
                self.snapshot_into_aux_buffer();
                let stats = self.policy_phase_update(rng);
                let aux = self.maybe_aux_phase(rng);
                self.log_update(&stats, aux);
            } else {
                // Collected, and unusable: it is checked before the snapshot,
                // so its returns never reach the auxiliary buffer, where they
                // would be resampled until that buffer drains. The schedule
                // moves on as it does after a policy phase (ADR 0113).
                self.buffer.clear();
                self.iteration += 1;
            }
            self.continuation = None;
        } else {
            self.continuation = (!t.status.is_done()).then(|| t.next_obs.clone());
        }
    }

    fn on_episode_end(&mut self, _status: EpisodeStatus) {
        self.close_open_step();
    }

    fn set_training(&mut self, training: bool) {
        self.close_open_step();
        self.training = training;
    }

    fn emit_metrics(&self) -> Vec<Metric> {
        self.rl_counters()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::grad_clipping::GradientClippingConfig;
    use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
    use burn::nn::{Linear, LinearConfig};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::base::Observation;
    use rlevo_core::config::ConstraintKind;
    use serde::{Deserialize, Serialize};

    use crate::algorithms::ppg::policies::{
        PpgCategoricalPolicyHead, PpgCategoricalPolicyHeadConfig,
    };
    use crate::algorithms::ppo::ppo_config::PpoTrainingConfig;
    use crate::test_support::{
        FINITE_ROW, MaskDiscreteAction as Act, MaskObservation, NAN_ROW, NEXT_ROW, show,
    };

    type TestAgent = PpgAgent<PpgCategoricalPolicyHead, TestValue, TestObs, 2>;

    /// Minimal scalar main-value head, one linear layer. Not the crate's
    /// `MlpValue`: the tests below read its `head` field.
    #[derive(Module, Debug)]
    struct TestValue {
        head: Linear,
    }

    impl TestValue {
        fn init(device: &Device) -> Self {
            Self {
                head: LinearConfig::new(2, 1).init(device),
            }
        }
    }

    impl PpoValue<2> for TestValue {
        fn forward(&self, obs: Tensor<2>) -> Tensor<1> {
            self.head.forward(obs).squeeze_dim(1)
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

    /// Builds an agent whose `config.ppo.clip_grad` is exactly `clip_grad`,
    /// leaving every other knob at its default.
    fn agent_with_clip_grad(clip_grad: Option<GradientClippingConfig>) -> TestAgent {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let config = PpgConfig {
            ppo: PpoTrainingConfig {
                clip_grad,
                ..Default::default()
            },
            ..Default::default()
        };
        TestAgent::new(policy, value, config, device, 1).expect("valid config")
    }

    /// An invalid config comes back as an `Err` from `new`, naming the config
    /// and field that rejected it: two of PPG's own fields, and one of the PPO
    /// config it wraps. `config.validate()?` is the only check a config passes
    /// on its way into the agent, so dropping its error must fail here.
    #[test]
    fn test_ppg_agent_new_rejects_invalid_config() {
        let cases = [
            (
                PpgConfig {
                    e_aux: 0,
                    ..Default::default()
                },
                ("PpgConfig", "e_aux", ConstraintKind::Zero),
            ),
            (
                PpgConfig {
                    aux_batch_size: 0,
                    ..Default::default()
                },
                ("PpgConfig", "aux_batch_size", ConstraintKind::Zero),
            ),
            (
                PpgConfig {
                    ppo: PpoTrainingConfig {
                        num_envs: 2,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                (
                    "PpoTrainingConfig",
                    "num_envs",
                    ConstraintKind::Custom("v1 supports num_envs == 1 only"),
                ),
            ),
        ];

        for (config, (name, field, kind)) in cases {
            let device = Device::flex();
            let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
                obs_dim: 2,
                hidden: 4,
                num_actions: 2,
            }
            .try_init(&device)
            .expect("valid head config");
            let value = TestValue::init(&device);
            let Err(err) = TestAgent::new(policy, value, config, device, 1) else {
                panic!("{name}.{field} must be rejected by PpgAgent::new");
            };
            assert_eq!(err.config, name);
            assert_eq!(err.field, field);
            assert_eq!(err.kind, kind);
        }
    }

    /// Regression: PPG builds its optimizers from
    /// `config.ppo.clip_grad` itself rather than delegating to `PpoAgent`, so
    /// this wiring can rot independently of the PPO copy — assert it here too.
    #[test]
    fn test_ppg_agent_clip_grad_none_leaves_both_optimizers_unclipped() {
        let agent = agent_with_clip_grad(None);
        assert!(
            !agent.policy_optim.has_gradient_clipping(),
            "clip_grad: None must leave the policy optimizer unclipped"
        );
        assert!(
            !agent.value_optim.has_gradient_clipping(),
            "clip_grad: None must leave the value optimizer unclipped"
        );
    }

    #[test]
    fn test_ppg_agent_clip_grad_some_reaches_both_optimizers() {
        let agent = agent_with_clip_grad(Some(GradientClippingConfig::Norm(0.5)));
        assert!(
            agent.policy_optim.has_gradient_clipping(),
            "clip_grad: Some(..) must configure the policy optimizer"
        );
        assert!(
            agent.value_optim.has_gradient_clipping(),
            "clip_grad: Some(..) must configure the value optimizer"
        );
    }

    // -------- non-finite-loss guard (ADR 0056) --------

    /// Replaces every float parameter of a module with `NaN`, simulating a
    /// network that has diverged to non-finite weights — the realistic source
    /// of a non-finite loss. Applied to a *clone* so the live net's `ParamId`s
    /// are preserved.
    struct NanInjector;

    impl ModuleMapper for NanInjector {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            Param::from_mapped_value(id, tensor.mul_scalar(f32::NAN), mapper)
        }
    }

    /// Flattens every float parameter of a module into one host `Vec<f32>`, in
    /// visit order, so two snapshots taken around a phase can be diffed
    /// element-wise.
    ///
    /// Visits rather than naming fields: the policy heads keep their `Linear`
    /// layers private, and a whole-module sweep also cannot miss a parameter a
    /// future head adds.
    struct ParamSnapshot {
        values: Vec<f32>,
    }

    impl ModuleVisitor for ParamSnapshot {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.values.extend(
                param
                    .val()
                    .into_data()
                    .convert::<f32>()
                    .try_into_vec::<f32>()
                    .expect("f32 parameter host read"),
            );
        }
    }

    fn param_snapshot<M: Module>(module: &M) -> Vec<f32> {
        let mut snapshot = ParamSnapshot { values: Vec::new() };
        module.visit(&mut snapshot);
        snapshot.values
    }

    /// Reads the main value head's weights back to the host, element-wise, so a
    /// change across a phase proves the value net actually stepped.
    fn value_weights(v: &TestValue) -> Vec<f32> {
        v.head
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 weight host read")
    }

    /// Collects and finalizes one four-step rollout on `agent`, leaving the
    /// buffer full and its advantages/returns populated — i.e. ready for
    /// `policy_phase_update`.
    // Test fixture data: the loop counter is bounded by a small constant, far
    // below f32's 2^24 exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    fn collect_rollout(agent: &mut TestAgent, rng: &mut StdRng) {
        let mut last = TestObs([0.4, 0.6]);
        for i in 0..4usize {
            let x = i as f32 * 0.1;
            let obs = TestObs([x, 1.0 - x]);
            let next = TestObs([x + 0.1, 0.9 - x]);
            let outcome = agent.sample(&obs, rng);
            agent.record_step(obs, &outcome, 1.0, &next, EpisodeStatus::Running);
            last = next;
        }
        agent.finalize_rollout(&last);
    }

    /// Builds an agent with a single four-step rollout collected and finalized
    /// (advantages/returns populated) with *healthy* networks. `n_iteration = 1`
    /// so a single `snapshot_into_aux_buffer` makes the auxiliary phase ready.
    fn primed_ppg_agent() -> TestAgent {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                anneal_lr: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = TestAgent::new(policy, value, config, device, 1).expect("valid config");

        let mut rng = StdRng::seed_from_u64(0);
        collect_rollout(&mut agent, &mut rng);
        agent
    }

    /// Policy-phase site: a non-finite policy loss must skip the policy
    /// `backward` + optimizer step and be excluded from the reported mean (ADR
    /// 0056). Diverging the policy net to NaN forces a NaN clipped
    /// surrogate; the guard must fire, the reported `policy_loss` must be the
    /// `0.0` all-skipped sentinel, and the value site must still learn.
    #[test]
    #[allow(clippy::float_cmp)]
    fn test_ppg_agent_policy_phase_nonfinite_policy_loss_skips_and_warns() {
        let mut agent = primed_ppg_agent();
        let value_before = value_weights(agent.value.get());

        let poisoned = agent.policy.get().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(1);
        let stats = agent.policy_phase_update(&mut rng);

        // `primed_ppg_agent`: num_steps = 4, num_minibatches = 1 → mb_size = 4, so 1 minibatch per
        // epoch `$\times$` update_epochs = 1 → 1 guarded attempt, all of it skipped.
        assert_eq!(
            agent.skipped_policy_updates(),
            1,
            "the single NaN policy minibatch (1 minibatch × 1 epoch) must be \
             counted exactly once at the ppg/policy_loss site"
        );
        assert_eq!(
            agent.skipped_value_updates(),
            0,
            "the value net was healthy: the sibling site must be untouched, \
             pinned at exactly 0 rather than merely 'not yet warned'"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the aggregate over all four sites must equal the one policy-site \
             skip: 1 + 0 + 0 + 0"
        );
        assert_eq!(
            stats.policy_loss, 0.0,
            "every policy minibatch skipped → reported 0.0, never a propagated NaN"
        );

        let value_after = value_weights(agent.value.get());
        assert!(
            value_before
                .iter()
                .zip(&value_after)
                .any(|(a, b)| (a - b).abs() > 1e-9),
            "the value net must still learn while the policy step is skipped"
        );
        assert!(
            value_after.iter().all(|w| w.is_finite()),
            "the value weights must stay finite"
        );
        assert!(
            stats.value_loss.is_finite(),
            "the reported value loss must stay finite"
        );
    }

    /// Auxiliary-phase site: the aux-total guard fires on the host-*derived*
    /// `$\text{aux\_v\_loss\_val} + \text{kl\_val} \cdot \beta$` input (ADR 0056, Decision 5).
    /// Diverging the policy net makes both the aux-value prediction and the
    /// distillation logits NaN, so the combined loss is non-finite; the guard
    /// must fire and skip only the policy step, while the independent
    /// main-value site still learns. Both `aux_value_loss` and `policy_kl`
    /// report `0.0` (they share the skipped aux-total site's healthy
    /// denominator).
    #[test]
    #[allow(clippy::float_cmp)]
    fn test_ppg_agent_aux_phase_nonfinite_total_loss_skips_and_warns() {
        let mut agent = primed_ppg_agent();
        // Snapshot the finalized rollout; `n_iteration = 1` arms the aux phase.
        agent.snapshot_into_aux_buffer();
        let value_before = value_weights(agent.value.get());

        // Poison the policy: the aux-total site (`$\text{aux\_value} + \beta\,\text{KL}$`) runs
        // through the policy, so its guard input goes NaN; the main-value site (value net) stays
        // finite.
        let poisoned = agent.policy.get().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(3);
        let stats = agent
            .maybe_aux_phase(&mut rng)
            .expect("n_iteration = 1 makes the aux phase ready after one snapshot");

        // `primed_ppg_agent`: one 4-step slice in the aux buffer, aux_batch_size = 4 → 1 minibatch
        // per epoch `$\times$` e_aux = 1 → 1 guarded attempt at each aux site.
        assert_eq!(
            agent.skipped_aux_total_updates(),
            1,
            "the single NaN aux-total minibatch (1 minibatch × 1 aux epoch) \
             must be counted exactly once at the ppg/aux_total_loss site"
        );
        assert_eq!(
            agent.skipped_aux_value_updates(),
            0,
            "the main-value site ran on the healthy value net: pinned at \
             exactly 0, not merely 'not yet warned'"
        );
        assert_eq!(
            agent.skipped_updates(),
            1,
            "the aggregate must equal the one aux-total skip: 0 + 0 + 0 + 1"
        );
        assert_eq!(
            stats.aux_value_loss, 0.0,
            "the skipped aux-total site must report 0.0 aux value loss"
        );
        assert_eq!(
            stats.policy_kl, 0.0,
            "the skipped aux-total site must report 0.0 policy KL (shared denominator)"
        );

        let value_after = value_weights(agent.value.get());
        assert!(
            value_before
                .iter()
                .zip(&value_after)
                .any(|(a, b)| (a - b).abs() > 1e-9),
            "the main value net must still learn while the aux-total site is skipped"
        );
        assert!(
            stats.main_value_loss.is_finite(),
            "the reported main-value loss must stay finite"
        );
    }

    /// Like [`primed_ppg_agent`], but with the minibatch/epoch shape under the
    /// caller's control so a test can predict the exact number of guarded
    /// attempts a phase makes.
    ///
    /// The rollout is still four steps (`collect_rollout`), so the policy phase runs
    /// `$\text{update\_epochs} \times (4/\text{num\_minibatches}\ \lceil\text{chunks}\rceil)$`
    /// minibatches and the auxiliary phase
    /// `$e_{aux} = 1 \times \lceil \text{steps}/\text{aux\_batch\_size}\rceil$`. `target_kl` is
    /// pinned to `None` so no epoch can end early and change that arithmetic.
    fn shaped_ppg_agent(
        num_minibatches: usize,
        update_epochs: usize,
        aux_batch_size: usize,
    ) -> TestAgent {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches,
                update_epochs,
                anneal_lr: false,
                target_kl: None,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = TestAgent::new(policy, value, config, device, 1).expect("valid config");

        let mut rng = StdRng::seed_from_u64(0);
        collect_rollout(&mut agent, &mut rng);
        agent
    }

    /// The skip counter is a *counter*, not a latch (ADR 0072, Decision 2): PPG's guards
    /// are consulted once per minibatch, so a phase in which every minibatch is
    /// non-finite must record one skip per minibatch, not one per phase.
    ///
    /// This is the property `warning_fired()` could never express — a boolean
    /// latch reads identically for 1 skip and for 8.
    #[test]
    #[allow(clippy::float_cmp)]
    fn test_ppg_agent_counts_repeated_loss_skips() {
        // 4 rollout steps / num_minibatches = 4 → mb_size = 1 → 4 minibatches per epoch; `$\times$`
        // update_epochs = 2 → 8 guarded policy attempts.
        const EXPECTED_SKIPS: u64 = 8;

        let mut agent = shaped_ppg_agent(4, 2, 4);

        let poisoned = agent.policy.get().clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy = Slot::new(poisoned);

        let mut rng = StdRng::seed_from_u64(0);
        let stats = agent.policy_phase_update(&mut rng);

        assert_eq!(
            stats.epochs_run, 2,
            "both epochs must run (target_kl is None), pinning the 4 × 2 \
             minibatch arithmetic below"
        );
        assert_eq!(
            agent.skipped_policy_updates(),
            EXPECTED_SKIPS,
            "every one of the 4 minibatches × 2 epochs = 8 NaN policy losses \
             must be counted; a latch would report 1"
        );
        assert!(
            agent.skipped_policy_updates() > 1,
            "the counter must exceed 1 — this is the assertion that fails for a \
             one-shot latch"
        );
        assert_eq!(
            agent.skipped_value_updates(),
            0,
            "the healthy value site is pinned at exactly 0 across all 8 \
             minibatches"
        );
        assert_eq!(
            agent.skipped_updates(),
            EXPECTED_SKIPS,
            "the aggregate must equal 8 + 0 + 0 + 0"
        );
        assert_eq!(
            stats.policy_loss, 0.0,
            "all 8 policy minibatches skipped → the 0.0 all-skipped sentinel"
        );
    }

    /// The aggregate must sum **four distinct** per-site counters, each exactly
    /// once (ADR 0072). Constructed so all four terms are different *and*
    /// none is zero — 2, 6, 4, 8, aggregate **20** — because the two properties
    /// close two different holes:
    ///
    /// - **Distinct** rules out *duplication*: a chain that adds one guard twice
    ///   and another not at all still reads correctly when terms are equal. With
    ///   `{2, 6, 4, 8}` every such chain misses `20` (e.g. `2+2+4+8 = 16`,
    ///   `6+6+4+8 = 24`, `2+6+4+4 = 16`, `2+6+8+8 = 24`).
    /// - **Nonzero** rules out *omission*: a zero term is invisible to a sum, so
    ///   deleting its summand changes nothing. The earlier shape of this test
    ///   (2 / **0** / 8 / 4 = 14) passed against a `skipped_updates` with
    ///   `value_loss_guard.skipped()` removed from the chain. Here the four
    ///   single-term omissions give `18`, `14`, `16`, `12` — none is `20`.
    ///
    /// # Where each term comes from
    ///
    /// `shaped_ppg_agent(2, 1, 1)`: every policy phase runs 4 rollout steps / 2 minibatches =
    /// `mb_size` 2 → 2 minibatches `$\times$` 1 epoch = **2 guarded attempts per site per policy
    /// phase**; every aux phase runs `$\lceil \text{total\_steps}/1 \rceil = \text{total\_steps}$`
    /// minibatches `$\times$` `e_aux = 1`.
    ///
    /// The policy and value sites share those attempts, so their counts are separated by *which net
    /// is diverged* and by *how many policy phases run*: one phase with a `NaN` policy (policy =
    /// 2), then three phases with a `NaN` value net (value = 3 `$\times$` 2 = 6). Each of the
    /// latter re-collects its rollout with a **healthy** value net first — a rollout collected
    /// through a `NaN` critic would store `NaN` values, hence `NaN` advantages, and the policy site
    /// would skip too, collapsing the two terms back together.
    #[test]
    fn test_ppg_agent_skipped_updates_aggregates_unequal_per_site_counts() {
        // Policy phase #1: 2 minibatches `$\times$` 1 epoch = 2 guarded policy attempts, all NaN
        // (policy poisoned).
        const POLICY_SKIPS: u64 = 2;
        // Policy phases #2-#4: 3 phases `$\times$` 2 minibatches = 6 guarded value attempts, all
        // NaN (value poisoned, policy healthy). NONZERO on purpose — see the doc comment.
        const VALUE_PHASES: usize = 3;
        const VALUE_SKIPS: u64 = 6;
        // Aux phase #1: 1 slice `$\times$` 4 steps, aux_batch_size 1 → 4 minibatches `$\times$`
        // e_aux 1 = 4 guarded aux-total attempts, all NaN (policy poisoned).
        const AUX_TOTAL_SKIPS: u64 = 4;
        // Aux phase #2: 2 slices `$\times$` 4 steps = 8 steps, aux_batch_size 1 → 8 minibatches
        // `$\times$` e_aux 1 = 8 guarded main-value attempts, all NaN (value poisoned).
        const AUX_MAIN_SKIPS: u64 = 8;

        let mut agent = shaped_ppg_agent(2, 1, 1);
        let mut rng = StdRng::seed_from_u64(0);

        // Keep healthy copies of both nets: each phase below diverges exactly
        // one site, and restores the other from these before any rollout
        // collection so the stored values/returns stay finite.
        let healthy_policy = agent.policy.get().clone();
        let healthy_value = agent.value.get().clone();

        // One 4-step slice, snapshotted while both nets are healthy so the
        // stored returns are finite.
        agent.snapshot_into_aux_buffer();

        // --- policy phase #1, poisoned policy: policy site only ---
        let poisoned = healthy_policy.clone().map(&mut NanInjector);
        agent.policy_snapshot = poisoned.valid();
        agent.policy = Slot::new(poisoned);
        agent.policy_phase_update(&mut rng);

        // --- aux phase #1, still poisoned policy: aux-total site only ---
        agent
            .maybe_aux_phase(&mut rng)
            .expect("n_iteration = 1: one snapshotted slice arms the aux phase");

        assert_eq!(
            agent.skipped_value_updates(),
            0,
            "site isolation: the value net was healthy throughout phase #1, so \
             the value site is still silent — the divergence below is the only \
             reason it starts counting"
        );

        // --- policy phases #2-#4, healthy policy but poisoned value: value
        // site only. Restore BOTH nets before each rollout: the rollout's
        // stored values must be finite or the policy site would skip as well.
        agent.policy_snapshot = healthy_policy.valid();
        agent.policy = Slot::new(healthy_policy.clone());
        for _ in 0..VALUE_PHASES {
            agent.value_snapshot = healthy_value.valid();
            agent.value = Slot::new(healthy_value.clone());
            collect_rollout(&mut agent, &mut rng);
            let poisoned_v = healthy_value.clone().map(&mut NanInjector);
            agent.value_snapshot = poisoned_v.valid();
            agent.value = Slot::new(poisoned_v);
            agent.policy_phase_update(&mut rng);
        }

        // --- aux phase #2, healthy policy but poisoned value: main-value only ---
        agent.value_snapshot = healthy_value.valid();
        agent.value = Slot::new(healthy_value.clone());
        collect_rollout(&mut agent, &mut rng);
        agent.snapshot_into_aux_buffer();
        agent.snapshot_into_aux_buffer();
        let poisoned_v = healthy_value.map(&mut NanInjector);
        agent.value_snapshot = poisoned_v.valid();
        agent.value = Slot::new(poisoned_v);
        agent
            .maybe_aux_phase(&mut rng)
            .expect("two snapshotted slices arm the aux phase again");

        assert_eq!(
            agent.skipped_policy_updates(),
            POLICY_SKIPS,
            "policy site: 2 minibatches × 1 epoch = 2 NaN policy losses, accrued \
             only in policy phase #1; phases #2-#4 ran a healthy policy against \
             finite advantages and added nothing"
        );
        assert_eq!(
            agent.skipped_value_updates(),
            VALUE_SKIPS,
            "value site: 3 policy phases × 2 minibatches = 6 NaN value losses. \
             NONZERO on purpose — a zero here would be invisible to the \
             aggregate, letting a chain that drops this summand still total 20"
        );
        assert_eq!(
            agent.skipped_aux_value_updates(),
            AUX_MAIN_SKIPS,
            "aux main-value site: 8 minibatches × 1 aux epoch = 8 NaN losses, \
             accrued only in the second aux phase"
        );
        assert_eq!(
            agent.skipped_aux_total_updates(),
            AUX_TOTAL_SKIPS,
            "aux-total site: 4 minibatches × 1 aux epoch = 4 NaN losses, \
             accrued only in the first aux phase"
        );
        assert_eq!(
            agent.skipped_updates(),
            POLICY_SKIPS + VALUE_SKIPS + AUX_MAIN_SKIPS + AUX_TOTAL_SKIPS,
            "the aggregate must be 2 + 6 + 8 + 4 = 20: each of the four \
             distinct, nonzero per-site counters summed exactly once"
        );
        assert_eq!(
            agent.skipped_updates(),
            20,
            "pinned literal, so a change to any summand's arithmetic must be \
             restated here rather than cancelling out"
        );
    }

    #[test]
    fn test_ppg_agent_inference_snapshots_are_plain_and_track_both_phases() {
        use crate::algorithms::shared::{param_values, params_are_plain, params_train};

        let mut agent = primed_ppg_agent();
        assert!(params_train(agent.policy()), "policy trains");
        assert!(params_train(agent.value()), "value trains");
        assert!(
            params_are_plain(&agent.policy_snapshot),
            "policy_snapshot starts plain"
        );
        assert!(
            params_are_plain(&agent.value_snapshot),
            "value_snapshot starts plain"
        );

        agent.snapshot_into_aux_buffer();
        let policy_before_pp = param_values(&agent.policy_snapshot);
        let value_before_pp = param_values(&agent.value_snapshot);

        let mut rng = StdRng::seed_from_u64(19);
        let _ = agent.policy_phase_update(&mut rng);

        assert!(
            params_are_plain(&agent.policy_snapshot),
            "policy_snapshot remains plain after policy_phase_update"
        );
        assert!(
            params_are_plain(&agent.value_snapshot),
            "value_snapshot remains plain after policy_phase_update"
        );
        assert_ne!(
            param_values(&agent.policy_snapshot),
            policy_before_pp,
            "policy_snapshot must refresh after policy_phase_update"
        );
        assert_ne!(
            param_values(&agent.value_snapshot),
            value_before_pp,
            "value_snapshot must refresh after policy_phase_update"
        );
        assert_eq!(
            param_values(&agent.policy_snapshot),
            param_values(&agent.policy().valid()),
            "policy_snapshot must match live policy weights after policy phase"
        );
        assert_eq!(
            param_values(&agent.value_snapshot),
            param_values(&agent.value().valid()),
            "value_snapshot must match live value weights after policy phase"
        );

        let policy_before_aux = param_values(&agent.policy_snapshot);
        let value_before_aux = param_values(&agent.value_snapshot);
        let _ = agent
            .maybe_aux_phase(&mut rng)
            .expect("aux phase runs when n_iteration = 1");

        assert!(
            params_are_plain(&agent.policy_snapshot),
            "policy_snapshot remains plain after maybe_aux_phase"
        );
        assert!(
            params_are_plain(&agent.value_snapshot),
            "value_snapshot remains plain after maybe_aux_phase"
        );
        assert_ne!(
            param_values(&agent.policy_snapshot),
            policy_before_aux,
            "policy_snapshot must refresh after maybe_aux_phase"
        );
        assert_ne!(
            param_values(&agent.value_snapshot),
            value_before_aux,
            "value_snapshot must refresh after maybe_aux_phase"
        );
        assert_eq!(
            param_values(&agent.policy_snapshot),
            param_values(&agent.policy().valid()),
            "policy_snapshot must match live policy weights after aux phase"
        );
        assert_eq!(
            param_values(&agent.value_snapshot),
            param_values(&agent.value().valid()),
            "value_snapshot must match live value weights after aux phase"
        );
        assert!(
            params_are_plain(&agent.inference_net()),
            "inference_net returns a plain snapshot"
        );
    }

    #[derive(Debug, Clone)]
    struct TestCountingObs {
        values: [f32; 2],
        writes: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Observation for TestCountingObs {
        const SHAPE: &'static [usize] = &[2];
    }

    impl HostRow for TestCountingObs {
        fn write_host_row(&self, buf: &mut Vec<f32>) {
            self.writes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            buf.extend_from_slice(&self.values);
        }
    }

    #[derive(Module, Debug)]
    struct TestInspectPolicy {
        inner: PpgCategoricalPolicyHead,
        #[module(skip)]
        require_plain_logits: std::sync::Arc<std::sync::atomic::AtomicBool>,
        #[module(skip)]
        require_plain_sample: std::sync::Arc<std::sync::atomic::AtomicBool>,
        #[module(skip)]
        fused_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        #[module(skip)]
        separate_aux_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl PpgAuxValueHead<2> for TestInspectPolicy {
        fn aux_value(&self, obs: Tensor<2>) -> Tensor<1> {
            self.separate_aux_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.aux_value(obs)
        }

        fn logits(&self, obs: Tensor<2>) -> Tensor<2> {
            if self
                .require_plain_logits
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                assert!(
                    !obs.device().is_autodiff(),
                    "compute_old_logits_flat must run on plain_device (#508)"
                );
            }
            self.inner.logits(obs)
        }

        fn aux_value_and_logits(&self, obs: Tensor<2>) -> (Tensor<1>, Tensor<2>) {
            self.fused_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.aux_value_and_logits(obs)
        }
    }

    impl PpoPolicy<2> for TestInspectPolicy {
        type ActionTensor = <PpgCategoricalPolicyHead as PpoPolicy<2>>::ActionTensor;

        fn action_dim(&self) -> usize {
            self.inner.action_dim()
        }

        fn sample_with_logprob(
            &self,
            obs: Tensor<2>,
            rng: &mut (impl Rng + ?Sized),
        ) -> crate::algorithms::ppo::ppo_policy::PolicyOutput<Self::ActionTensor> {
            if self
                .require_plain_sample
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                assert!(
                    !obs.device().is_autodiff(),
                    "PPG rollout sample_with_logprob must run on plain_device (#177)"
                );
            }
            self.inner.sample_with_logprob(obs, rng)
        }

        fn evaluate(
            &self,
            obs: Tensor<2>,
            actions: Self::ActionTensor,
        ) -> crate::algorithms::ppo::ppo_policy::LogProbEntropy {
            self.inner.evaluate(obs, actions)
        }

        fn action_row_from_tensor(action: &Self::ActionTensor, row: usize) -> Vec<f32> {
            PpgCategoricalPolicyHead::action_row_from_tensor(action, row)
        }

        fn action_tensor_from_flat(
            flat: &[f32],
            n_rows: usize,
            device: &Device,
        ) -> Self::ActionTensor {
            PpgCategoricalPolicyHead::action_tensor_from_flat(flat, n_rows, device)
        }

        fn deterministic_env_row(&self, obs: Tensor<2>) -> Vec<f32> {
            if self
                .require_plain_sample
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                assert!(
                    !obs.device().is_autodiff(),
                    "PPG act_greedy_env_row_with must run on plain_device (#177)"
                );
            }
            self.inner.deterministic_env_row(obs)
        }
    }

    #[derive(Module, Debug)]
    struct TestInspectValue {
        inner: TestValue,
        #[module(skip)]
        require_plain: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl PpoValue<2> for TestInspectValue {
        fn forward(&self, obs: Tensor<2>) -> Tensor<1> {
            if self
                .require_plain
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                assert!(
                    !obs.device().is_autodiff(),
                    "PPG rollout/bootstrap value forward must run on plain_device (#177)"
                );
            }
            self.inner.forward(obs)
        }
    }

    #[test]
    fn test_ppg_agent_inference_paths_use_plain_device_single_upload_and_fused_aux() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let device = Device::flex();
        let require_plain_logits = Arc::new(AtomicBool::new(true));
        let require_plain_sample = Arc::new(AtomicBool::new(true));
        let require_plain_value = Arc::new(AtomicBool::new(true));
        let fused_calls = Arc::new(AtomicUsize::new(0));
        let separate_aux_calls = Arc::new(AtomicUsize::new(0));

        let policy = TestInspectPolicy {
            inner: PpgCategoricalPolicyHeadConfig {
                obs_dim: 2,
                hidden: 4,
                num_actions: 2,
            }
            .try_init(&device)
            .expect("valid head config"),
            require_plain_logits: Arc::clone(&require_plain_logits),
            require_plain_sample: Arc::clone(&require_plain_sample),
            fused_calls: Arc::clone(&fused_calls),
            separate_aux_calls: Arc::clone(&separate_aux_calls),
        };
        let value = TestInspectValue {
            inner: TestValue::init(&device),
            require_plain: Arc::clone(&require_plain_value),
        };
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                anneal_lr: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = PpgAgent::<TestInspectPolicy, TestInspectValue, TestCountingObs, 2>::new(
            policy, value, config, device, 1,
        )
        .expect("valid config");

        let writes = Arc::new(AtomicUsize::new(0));
        let obs = TestCountingObs {
            values: [0.2, -0.4],
            writes: Arc::clone(&writes),
        };
        let mut rng = StdRng::seed_from_u64(13);

        // 1. Rollout sample: plain device and single upload (#177, #504).
        let first = agent.sample(&obs, &mut rng);
        assert_eq!(
            writes.load(Ordering::Relaxed),
            1,
            "PpgAgent::sample must upload obs once and share it between policy and value (#504)"
        );

        // 2. Greedy eval and value_of: plain device (#177).
        let snap = agent.inference_net();
        let greedy = agent.act_greedy_env_row_with(&snap, &obs);
        assert_eq!(
            greedy.len(),
            1,
            "act_greedy_env_row_with must return one action entry"
        );
        assert!(
            agent.value_of(&obs).is_finite(),
            "value_of on a finite observation must return a finite baseline"
        );

        // 3. Collect 4 steps, snapshot, and run aux phase:
        //    - compute_old_logits_flat must run on plain_device (#508)
        //    - maybe_aux_phase must call fused aux_value_and_logits, not separate aux_value (#510)
        agent.record_step(obs.clone(), &first, 1.0, &obs, EpisodeStatus::Running);
        for _ in 1..4 {
            let outcome = agent.sample(&obs, &mut rng);
            agent.record_step(obs.clone(), &outcome, 1.0, &obs, EpisodeStatus::Running);
        }
        agent.finalize_rollout(&obs);
        agent.snapshot_into_aux_buffer();

        // Value forward during aux phase trains on autodiff device; keep
        // `require_plain_logits` true so `compute_old_logits_flat` is verified
        // on `plain_device` (the minibatch loop uses `aux_value_and_logits`).
        require_plain_value.store(false, Ordering::Relaxed);
        let (old_flat, num_actions) = agent.compute_old_logits_flat();
        assert_eq!(
            num_actions, 2,
            "compute_old_logits_flat must preserve the policy's action width"
        );
        assert_eq!(
            old_flat.len(),
            4 * 2,
            "compute_old_logits_flat must return one logit row per buffered step"
        );

        let _ = agent
            .maybe_aux_phase(&mut rng)
            .expect("aux phase must run when n_iteration = 1");
        assert_eq!(
            fused_calls.load(Ordering::Relaxed),
            1,
            "maybe_aux_phase must call fused aux_value_and_logits once per minibatch (#510)"
        );
        assert_eq!(
            separate_aux_calls.load(Ordering::Relaxed),
            0,
            "maybe_aux_phase must not call separate aux_value when fused method is available (#510)"
        );
    }

    // -------- auxiliary-phase learning-rate alignment --------

    /// Builds an empty agent with LR annealing **on** over `total_iterations`
    /// policy phases. Mirrors [`primed_ppg_agent`]'s shapes; the rollout is left
    /// to the caller so several phases can be driven in sequence.
    fn annealing_ppg_agent(total_iterations: usize) -> TestAgent {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                anneal_lr: true,
                ..Default::default()
            },
            ..Default::default()
        };
        TestAgent::new(policy, value, config, device, total_iterations).expect("valid config")
    }

    /// Regression: the auxiliary phase must step at the learning
    /// rate of the policy phase it accompanies, so `policy_phase_lr` has to hold
    /// the rate read *before* `policy_phase_update` bumped `iteration` — one
    /// tick behind `current_learning_rate()`. On the final iteration that
    /// distinction is the whole defect: `current_learning_rate()` is exactly
    /// `0.0` there, which would make the closing auxiliary phase a bit-exact
    /// no-op.
    #[test]
    // Exact comparison is the property: `annealed_learning_rate` lands on
    // *exactly* 0.0 at the last tick, and `policy_phase_lr` is a copy of a
    // `current_learning_rate()` return value, not a recomputation. A tolerance
    // would let the one-tick offset this test exists to catch slip through.
    #[allow(clippy::float_cmp)]
    fn test_ppg_agent_policy_phase_lr_trails_current_learning_rate_by_one_tick() {
        const TOTAL_ITERATIONS: usize = 4;
        let mut agent = annealing_ppg_agent(TOTAL_ITERATIONS);
        let mut rng = StdRng::seed_from_u64(9);

        for completed in 0..TOTAL_ITERATIONS {
            let lr_of_this_phase = agent.current_learning_rate();
            collect_rollout(&mut agent, &mut rng);
            agent.policy_phase_update(&mut rng);

            assert_eq!(
                agent.iteration(),
                completed + 1,
                "each policy phase must advance the iteration counter exactly once"
            );
            assert_eq!(
                agent.policy_phase_lr, lr_of_this_phase,
                "policy_phase_lr must be the pre-increment rate the phase applied"
            );
            assert!(
                agent.policy_phase_lr > agent.current_learning_rate(),
                "the annealed rate must have advanced past the phase that just ran: \
                 policy_phase_lr = {}, current_learning_rate() = {}",
                agent.policy_phase_lr,
                agent.current_learning_rate()
            );
        }

        assert_eq!(
            agent.current_learning_rate(),
            0.0,
            "the anneal lands on exactly 0.0 at iteration == total_iterations"
        );
        assert!(
            agent.policy_phase_lr > 0.0,
            "the last policy phase ran at a positive rate, so the auxiliary phase \
             that accompanies it must too — got {}",
            agent.policy_phase_lr
        );
    }

    /// Behavioral companion to
    /// [`test_ppg_agent_policy_phase_lr_trails_current_learning_rate_by_one_tick`]: the
    /// aligned rate must actually *move parameters*, not merely be positive.
    ///
    /// Measures a host-side weight delta across the terminal auxiliary phase — the phase the
    /// one-tick offset above turned into a bit-exact no-op. A weight delta is
    /// `$\text{lr} \cdot \text{step}$`, linear in the learning rate and here ~1e-4 against weights
    /// of order 1e-1, so it clears `f32` resolution by several orders of magnitude.
    ///
    /// This exists because the equivalent end-to-end check in
    /// `crates/rlevo/tests/ppg_integration.rs` used to assert `AuxPhaseStats::policy_kl > 0.0`.
    /// That also catches the regression — at `lr == 0.0` the parameters are bitwise unchanged and
    /// every minibatch's KL is an exact zero — but it decides the question through an `f32` mean of
    /// log-differences between near-identical logits, measured at ~`$3.4\times$` `f32::EPSILON` on
    /// a healthy run. A backend with a different reduction order could round a *healthy* phase to
    /// zero. The integration test now asserts on `AuxPhaseStats::learning_rate`, which is exact,
    /// and the "a nonzero rate moves the policy" half lives here, where the observable has margin
    /// to spare.
    #[test]
    // `current_learning_rate()` landing on *exactly* 0.0 at the terminal
    // iteration is the precondition that makes this the regression's failing
    // configuration rather than an ordinary interior phase.
    #[allow(clippy::float_cmp)]
    fn test_ppg_agent_aux_phase_at_nonzero_lr_moves_policy_parameters() {
        const TOTAL_ITERATIONS: usize = 4;
        let mut agent = annealing_ppg_agent(TOTAL_ITERATIONS);
        let mut rng = StdRng::seed_from_u64(9);

        // `annealing_ppg_agent` sets `n_iteration = 1`, so an auxiliary phase
        // fires after every policy phase; the loop keeps the last one. Mirrors
        // the per-iteration order in `algorithms::ppg::train`.
        let mut terminal = None;
        for _ in 0..TOTAL_ITERATIONS {
            collect_rollout(&mut agent, &mut rng);
            agent.snapshot_into_aux_buffer();
            agent.policy_phase_update(&mut rng);
            let before = param_snapshot(agent.policy());
            let stats = agent.maybe_aux_phase(&mut rng);
            let after = param_snapshot(agent.policy());
            if let Some(stats) = stats {
                terminal = Some((before, after, stats));
            }
        }

        let (before, after, stats) =
            terminal.expect("with n_iteration = 1 an auxiliary phase fires every iteration");
        assert_eq!(
            agent.current_learning_rate(),
            0.0,
            "the anneal must land on exactly 0.0 at the terminal iteration, or this is not \
             the configuration the regression broke"
        );
        assert!(
            stats.learning_rate > 0.0,
            "the terminal auxiliary phase must step at the rate of the policy phase it \
             accompanies, got {}",
            stats.learning_rate
        );
        assert_eq!(
            before.len(),
            after.len(),
            "the auxiliary phase must not change the policy's parameter topology"
        );
        let max_delta = before
            .iter()
            .zip(&after)
            .map(|(b, a)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_delta > 0.0,
            "the terminal auxiliary phase left every policy parameter bit-exactly unchanged \
             (max |Δw| = {max_delta}) — that is what stepping at lr = 0.0 does"
        );
    }

    /// As PPO's: a driver that ends an episode the environment did not end,
    /// at its `max_steps` cut or by switching phase, leaves the last step
    /// recorded `Running`, and that step must become a truncation so GAE does
    /// not run on into the next episode's first step.
    #[test]
    fn test_ppg_driver_end_truncates_an_open_step() {
        use crate::test_support::MaskDiscreteAction as Act;

        let mut agent = agent_with_clip_grad(None);
        let mut rng = StdRng::seed_from_u64(0);
        let (obs, next) = (TestObs([0.1, -0.2]), TestObs([0.3, 0.4]));
        let step = |agent: &mut TestAgent, rng: &mut StdRng| {
            let action: Act = agent.act(&obs, rng);
            agent.on_transition(
                Transition {
                    obs: &obs,
                    action: &action,
                    reward: 1.0,
                    next_obs: &next,
                    status: EpisodeStatus::Running,
                },
                rng,
            );
        };

        step(&mut agent, &mut rng);
        assert!(
            !agent.buffer.last_step_ended(),
            "the step was recorded Running"
        );
        Agent::<TestObs, Act>::on_episode_end(&mut agent, EpisodeStatus::Truncated);
        assert!(
            agent.buffer.last_step_ended(),
            "a cut after a Running step must end the step"
        );

        step(&mut agent, &mut rng);
        Agent::<TestObs, Act>::set_training(&mut agent, false);
        assert!(
            agent.buffer.last_step_ended(),
            "leaving training after a Running step must end the step"
        );
    }

    type MaskAgent = PpgAgent<PpgCategoricalPolicyHead, TestValue, MaskObservation, 2>;

    const RUNNING: EpisodeStatus = EpisodeStatus::Running;

    /// A four-step-rollout agent over [`MaskObservation`], for the tests that
    /// hand the agent each step's data outright. The auxiliary phase runs
    /// once `n_iteration` rollouts are kept.
    fn mask_ppg_agent(n_iteration: usize) -> MaskAgent {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let config = PpgConfig {
            n_iteration,
            e_aux: 2,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                anneal_lr: false,
                ..Default::default()
            },
            ..Default::default()
        };
        MaskAgent::new(policy, value, config, device, 1).expect("valid config")
    }

    /// [`Agent::emit_metrics`] reports every counter under its own name, with
    /// the count its accessor returns. The steps shown make every count
    /// different, so no two counters can be swapped.
    #[test]
    fn test_ppg_emit_metrics_reports_each_counter_under_its_name() {
        use crate::test_support::{assert_rl_counters, exercise_rollout_counters};

        let mut agent = mask_ppg_agent(1);
        let mut rng = StdRng::seed_from_u64(0);
        exercise_rollout_counters::<Act, _>(&mut agent, &mut rng);
        assert_rl_counters(
            &Agent::<MaskObservation, Act>::emit_metrics(&agent),
            &[
                ("env_steps", 24),
                ("iterations", 5),
                ("skipped_updates", 0),
                ("dropped_transitions", 3),
                ("dropped_observations", 1),
                ("discarded_rollouts", 2),
                ("degenerate_action_selections", 4),
            ],
        );
        assert_eq!(
            (
                agent.step(),
                agent.iteration(),
                agent.skipped_updates(),
                agent.dropped_transitions(),
                agent.dropped_observations(),
                agent.discarded_rollouts(),
                agent.degenerate_action_selections(),
            ),
            (24, 5, 0, 3, 1, 2, 4)
        );
    }

    // -------- actions chosen from a non-finite observation (ADR 0114) --------

    /// `act` counts an observation holding a `NaN`, while training and while
    /// evaluating, and counts nothing for a finite one. The action is
    /// returned as the head produced it: index `0`, which is what a row of
    /// `NaN` logits gives, with nothing put in its place.
    #[test]
    fn test_ppg_act_counts_a_non_finite_observation() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut agent = mask_ppg_agent(1);
        let (finite, nan) = (
            MaskObservation::new(FINITE_ROW),
            MaskObservation::new(NAN_ROW),
        );
        for training in [true, false] {
            Agent::<MaskObservation, Act>::set_training(&mut agent, training);
            let before = agent.degenerate_action_selections();
            for _ in 0..5 {
                let _: Act = agent.act(&finite, &mut rng);
            }
            assert_eq!(agent.degenerate_action_selections(), before);
            for seen in 1..=3 {
                let action: Act = agent.act(&nan, &mut rng);
                assert_eq!(action.to_index(), 0, "training {training}");
                assert_eq!(agent.degenerate_action_selections(), before + seen);
            }
        }
        assert_eq!(agent.degenerate_action_selections(), 6);
    }

    /// A head whose action count is not the action type's is refused at the
    /// first `act`, by name.
    #[test]
    #[should_panic(expected = "chooses among 3 actions, but the action type has ACTION_COUNT = 2")]
    fn test_ppg_act_rejects_a_head_of_another_width() {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 3,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = TestValue::init(&device);
        let mut agent =
            MaskAgent::new(policy, value, PpgConfig::default(), device, 1).expect("valid config");
        let _: Act = agent.act(
            &MaskObservation::new(FINITE_ROW),
            &mut StdRng::seed_from_u64(0),
        );
    }

    /// The auxiliary phase reads the action count from the logits the policy
    /// returns, for a head of any width.
    #[test]
    fn test_ppg_old_logits_carry_the_head_width() {
        for num_actions in [2_usize, 5] {
            let device = Device::flex();
            let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
                obs_dim: 2,
                hidden: 4,
                num_actions,
            }
            .try_init(&device)
            .expect("valid head config");
            let value = TestValue::init(&device);
            let mut agent = MaskAgent::new(policy, value, PpgConfig::default(), device, 1)
                .expect("valid config");
            agent
                .aux_buffer
                .push_slice(
                    &[
                        MaskObservation::new(FINITE_ROW),
                        MaskObservation::new(NEXT_ROW),
                        MaskObservation::new(FINITE_ROW),
                    ],
                    &[0.0; 3],
                )
                .expect("one return for each observation");
            let (flat, width) = agent.compute_old_logits_flat();
            assert_eq!(width, num_actions);
            assert_eq!(flat.len(), 3 * num_actions);
        }
    }

    // -------- non-finite rollout data (ADR 0113) --------

    /// A step with a non-finite reward or observation is not stored, still
    /// counts as an environment step, and ends the step before it. The next
    /// observation of a terminated step is never read, so that step is kept.
    #[test]
    fn test_ppg_non_finite_step_is_dropped_and_closes_the_one_before() {
        let cases = [
            (f32::NAN, NEXT_ROW, RUNNING, (1, 0)),
            (f32::INFINITY, NAN_ROW, RUNNING, (1, 0)),
            (1.0, NAN_ROW, RUNNING, (0, 1)),
            (1.0, NAN_ROW, EpisodeStatus::Truncated, (0, 1)),
            (1.0, NAN_ROW, EpisodeStatus::Terminated, (0, 0)),
        ];
        for (reward, next_obs, status, dropped) in cases {
            let mut rng = StdRng::seed_from_u64(7);
            let mut agent = mask_ppg_agent(1);
            show::<Act, _>(&mut agent, &mut rng, FINITE_ROW, 1.0, NEXT_ROW, RUNNING);
            assert!(!agent.buffer.last_step_ended());

            show::<Act, _>(&mut agent, &mut rng, FINITE_ROW, reward, next_obs, status);

            let case = format!("reward {reward}, next_obs {next_obs:?}, {status:?}");
            let kept = usize::from(dropped == (0, 0));
            assert_eq!(agent.buffer_len(), 1 + kept, "{case}");
            assert_eq!(agent.step(), 2, "{case}");
            assert_eq!(
                (agent.dropped_transitions(), agent.dropped_observations()),
                dropped,
                "{case}"
            );
            assert!(agent.buffer.last_step_ended(), "{case}");
        }
    }

    /// One `NaN` reward in the first of three rollouts. Without the guard it
    /// made the first policy phase's losses `NaN`, and then, two rollouts
    /// later, every auxiliary minibatch that drew one of that rollout's
    /// returns. With it the step is dropped, all three rollouts train, and
    /// the auxiliary phase runs with no update skipped anywhere.
    #[test]
    fn test_ppg_non_finite_reward_never_reaches_the_auxiliary_phase() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut agent = mask_ppg_agent(3);
        for step in 0..13 {
            let reward = if step == 2 { f32::NAN } else { 1.0 };
            show::<Act, _>(&mut agent, &mut rng, FINITE_ROW, reward, NEXT_ROW, RUNNING);
        }
        assert_eq!(agent.iteration(), 3);
        assert_eq!(agent.dropped_transitions(), 1);
        assert_eq!(agent.discarded_rollouts(), 0);
        let aux = agent.last_aux_phase().expect("three rollouts are kept");
        assert_eq!(aux.minibatches, 6, "2 epochs over 12 steps in batches of 4");
        assert_eq!(agent.skipped_updates(), 0, "a loss went non-finite");
    }

    /// A rollout whose advantages overflow is discarded before it is copied
    /// to the auxiliary buffer, where its returns would be drawn again until
    /// that buffer drains. Neither phase runs on it, and the auxiliary phase
    /// waits for `n_iteration` rollouts that were kept.
    #[test]
    fn test_ppg_discarded_rollout_is_not_kept_for_the_auxiliary_phase() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut agent = mask_ppg_agent(2);
        for _ in 0..4 {
            show::<Act, _>(
                &mut agent,
                &mut rng,
                FINITE_ROW,
                f32::MAX,
                NEXT_ROW,
                RUNNING,
            );
        }
        assert_eq!(agent.discarded_rollouts(), 1);
        assert_eq!(agent.aux_buffer_slices(), 0, "the rollout was kept");
        assert_eq!(agent.iteration(), 1);
        assert_eq!(agent.buffer_len(), 0);

        for _ in 0..4 {
            show::<Act, _>(&mut agent, &mut rng, FINITE_ROW, 1.0, NEXT_ROW, RUNNING);
        }
        assert_eq!(agent.aux_buffer_slices(), 1);
        assert!(
            agent.last_aux_phase().is_none(),
            "the discarded rollout counted toward n_iteration"
        );

        for _ in 0..4 {
            show::<Act, _>(&mut agent, &mut rng, FINITE_ROW, 1.0, NEXT_ROW, RUNNING);
        }
        assert!(agent.last_aux_phase().is_some());
        assert_eq!(agent.iteration(), 3);
        assert_eq!(agent.skipped_updates(), 0, "a loss went non-finite");
    }

    /// One update-rate event per iteration, at the update target, every
    /// statistic a number under `rl/`. With an auxiliary phase every second
    /// iteration, the first event carries none of the three auxiliary
    /// statistics and the second carries all three: an iteration with no
    /// auxiliary phase must not report an auxiliary loss of `0.0`.
    #[test]
    fn test_ppg_update_event_carries_auxiliary_statistics_only_when_the_phase_ran() {
        use crate::test_support::{MaskDiscreteAction as Act, capture_update_events, metric_names};

        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let config = PpgConfig {
            n_iteration: 2,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = TestAgent::new(policy, TestValue::init(&device), config, device, 10)
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(0);
        let (obs, next) = (TestObs([0.1, -0.2]), TestObs([0.3, 0.4]));

        let events = capture_update_events(|| {
            for _ in 0..9 {
                let action: Act = agent.act(&obs, &mut rng);
                agent.on_transition(
                    Transition {
                        obs: &obs,
                        action: &action,
                        reward: 1.0,
                        next_obs: &next,
                        status: EpisodeStatus::Running,
                    },
                    &mut rng,
                );
            }
        });

        let every_iteration = [
            "rl/approx_kl",
            "rl/clip_frac",
            "rl/entropy",
            "rl/epochs_run",
            "rl/explained_variance",
            "rl/learning_rate",
            "rl/old_approx_kl",
            "rl/policy_loss",
            "rl/value_loss",
        ];
        let mut with_aux = every_iteration.to_vec();
        with_aux.extend([
            "rl/aux_main_value_loss",
            "rl/aux_policy_kl",
            "rl/aux_value_loss",
        ]);
        with_aux.sort_unstable();

        assert_eq!(
            events.iter().map(|e| e.step).collect::<Vec<_>>(),
            [Some(4), Some(8)],
            "nine steps of a four-step rollout are two updates"
        );
        assert_eq!(
            metric_names(&events[0]),
            every_iteration,
            "non-aux iteration must log all 9 policy-phase metrics and no aux metrics"
        );
        assert_eq!(
            metric_names(&events[1]),
            with_aux,
            "aux iteration must log all 9 policy-phase metrics plus all 3 aux metrics"
        );
        for event in &events {
            assert_eq!(
                event.not_numbers,
                Vec::<String>::new(),
                "every logged PPG metric must be numeric"
            );
            assert!(
                event.metrics.values().all(|v| v.is_finite()),
                "every logged PPG metric must be finite: {event:?}"
            );
        }
    }

    /// `policy_phase_update` must compute `explained_variance` and
    /// `old_approx_kl` rather than hardcoding `0.0` (#509), and
    /// `PpoUpdateStats` must derive `Default` + `PartialEq` (#491).
    #[test]
    fn test_ppg_policy_phase_computes_explained_variance_and_old_approx_kl() {
        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 8,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 8,
                num_minibatches: 2,
                update_epochs: 2,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = TestAgent::new(policy, TestValue::init(&device), config, device, 4)
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(19);

        // Collect one rollout with varying rewards (so return variance > 0 and
        // `explained_variance` is non-zero) and shifted rollout log-probs (so
        // pre-update `old_approx_kl` on minibatch 0 is strictly non-zero and
        // cannot be confused with a hardcoded `0.0`).
        let mut obs = TestObs([0.1, -0.2]);
        for step in 0..8_u8 {
            let next = TestObs([
                f32::from(step + 1) * 0.15,
                -0.2 + f32::from(step + 1) * 0.05,
            ]);
            let mut outcome = agent.sample(&obs, &mut rng);
            outcome.log_prob -= 0.5;
            let reward = f32::from(step + 1);
            agent.record_step(obs, &outcome, reward, &next, EpisodeStatus::Running);
            obs = next;
        }
        agent.finalize_rollout(&obs);

        let expected_ev = explained_variance(agent.buffer.returns(), agent.buffer.values())
            .expect("rollout buffer holds one value per return");
        assert!(
            expected_ev.abs() > 1e-6,
            "test fixture must have non-zero explained variance, got {expected_ev}"
        );

        // Capture expected first-minibatch pre-update old_approx_kl using two
        // identically seeded RNGs before `policy_phase_update` mutates policy.
        let mut shadow_rng = StdRng::seed_from_u64(99);
        let mut update_rng = StdRng::seed_from_u64(99);
        let indices = agent.buffer.indices_shuffled(&mut shadow_rng);
        let first_chunk = &indices[..4];
        let mb = agent
            .buffer
            .minibatch::<2>(first_chunk, &agent.device)
            .expect("finished rollout");
        let actions = PpgCategoricalPolicyHead::action_tensor_from_flat(
            &mb.action_flat,
            first_chunk.len(),
            &agent.device,
        );
        let eval = agent.policy().evaluate(mb.obs, actions);
        let expected_old_kl =
            old_approx_kl(eval.log_prob, mb.log_probs).expect("matching minibatch lengths");
        assert!(
            expected_old_kl.abs() > 0.1,
            "test fixture must have strictly non-zero pre-update old_approx_kl, got {expected_old_kl}"
        );

        let stats = agent.policy_phase_update(&mut update_rng);
        assert!(
            (stats.explained_variance - expected_ev).abs() < 1e-6,
            "policy_phase_update explained_variance {} must match buffer formula {}",
            stats.explained_variance,
            expected_ev
        );
        assert!(
            (stats.old_approx_kl - expected_old_kl).abs() < 1e-6,
            "policy_phase_update old_approx_kl {} must match pre-update first minibatch {}",
            stats.old_approx_kl,
            expected_old_kl
        );
        assert_eq!(
            PpoUpdateStats::default(),
            PpoUpdateStats::default(),
            "PpoUpdateStats::default must equal itself"
        );
        assert_ne!(
            stats,
            PpoUpdateStats::default(),
            "real update stats must differ from Default::default()"
        );
    }

    /// `Agent::act` in evaluation mode must agree with
    /// `act_greedy_env_row_with` and read the plain-device `policy_snapshot`
    /// rather than the autodiff `Slot` (ADR 0117), `AuxPhaseStats` must derive
    /// `PartialEq`, and a ready-but-empty auxiliary buffer must emit a warning,
    /// clear cleanly, and return `None` (#511).
    #[test]
    fn test_ppg_eval_greedy_parity_aux_partial_eq_and_empty_ready_aux_buffer() {
        use crate::test_support::capture_events;

        struct SetLogitsBias([f32; 2]);
        impl ModuleMapper for SetLogitsBias {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|tensor| {
                    if D == 1 && tensor.dims()[0] == 2 {
                        let device = tensor.device();
                        let replaced: Tensor<1> =
                            Tensor::from_data(TensorData::new(self.0.to_vec(), vec![2]), &device);
                        return replaced.reshape(tensor.shape());
                    }
                    tensor
                })
            }
        }

        let device = Device::flex();
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 8,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ..Default::default()
        };
        let mut agent = TestAgent::new(policy, TestValue::init(&device), config, device, 4)
            .expect("valid config");
        let mut rng = StdRng::seed_from_u64(23);

        Agent::<TestObs, Act>::set_training(&mut agent, false);
        let snap = agent.inference_net();
        for sign_a in [-2.0_f32, 2.0] {
            for sign_b in [-2.0_f32, 2.0] {
                let probe_obs = TestObs([sign_a, sign_b]);
                let eval_action: Act = agent.act(&probe_obs, &mut rng);
                let env_row = agent.act_greedy_env_row_with(&snap, &probe_obs);
                let expected =
                    crate::algorithms::ppo::policies::categorical::discrete_action_from_row::<Act>(
                        &env_row,
                    );
                assert_eq!(
                    eval_action, expected,
                    "eval Agent::act must match act_greedy_env_row_with for {probe_obs:?}"
                );
            }
        }

        // Pin ADR 0117 Decision 5 on the evaluation `Agent::act` branch: force
        // the autodiff `Slot` to prefer action 0 and the plain `policy_snapshot`
        // to prefer action 1, then verify `Agent::act` picks action 1.
        let live_prefers_zero = agent
            .policy()
            .clone()
            .map(&mut SetLogitsBias([100.0, -100.0]));
        agent.policy = Slot::new(live_prefers_zero);
        agent.policy_snapshot = agent
            .policy_snapshot
            .clone()
            .map(&mut SetLogitsBias([-100.0, 100.0]));
        let snap_action: Act = agent.act(&TestObs([0.0, 0.0]), &mut rng);
        assert_eq!(
            snap_action,
            Act::from_index(1),
            "eval Agent::act must read the plain-device policy_snapshot, not the autodiff Slot"
        );

        agent
            .aux_buffer
            .push_slice(&[], &[])
            .expect("empty slice has matching lengths");
        let mut maybe_stats = None;
        let warnings = capture_events(
            |event| (*event.metadata().level() == tracing::Level::WARN).then_some(()),
            || {
                maybe_stats = agent.maybe_aux_phase(&mut rng);
            },
        );
        assert!(
            maybe_stats.is_none(),
            "ready aux buffer with zero steps must skip the phase and return None"
        );
        assert_eq!(
            warnings.len(),
            1,
            "ready-but-empty aux buffer must emit one tracing::warn! event"
        );
        assert_eq!(
            agent.aux_buffer_slices(),
            0,
            "empty-but-ready aux buffer must be cleared"
        );
        let aux_a = AuxPhaseStats {
            main_value_loss: 0.5,
            aux_value_loss: 0.25,
            policy_kl: 0.01,
            epochs_run: 2,
            minibatches: 4,
            learning_rate: 1e-3,
        };
        assert_eq!(aux_a, aux_a, "AuxPhaseStats must implement PartialEq");
    }

    #[derive(Module, Debug)]
    struct SpyAuxValue {
        inner: TestValue,
        #[module(skip)]
        seen_autodiff: std::sync::Arc<std::sync::Mutex<Vec<Vec<f32>>>>,
    }

    impl PpoValue<2> for SpyAuxValue {
        fn forward(&self, obs: Tensor<2>) -> Tensor<1> {
            if obs.device().is_autodiff() {
                let vals: Vec<f32> = obs
                    .clone()
                    .inner()
                    .into_data()
                    .convert::<f32>()
                    .try_into_vec()
                    .expect("f32 obs");
                self.seen_autodiff.lock().expect("lock").push(vals);
            }
            self.inner.forward(obs)
        }
    }

    /// Multi-row staging content test (#374) for PPG: pins both the policy
    /// phase (`ppg_agent.rs`) and auxiliary phase (`ppg/aux_buffer.rs`)
    /// minibatch staging sites against row reorder, swap, or interleave.
    #[test]
    fn test_ppg_policy_and_aux_phases_stage_multi_row_observations_with_intact_rows() {
        use crate::test_support::MaskDiscreteAction as Act;
        use std::collections::BTreeSet;
        use std::sync::{Arc, Mutex};

        let device = Device::flex();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 2,
        }
        .try_init(&device)
        .expect("valid head config");
        let value = SpyAuxValue {
            inner: TestValue::init(&device),
            seen_autodiff: Arc::clone(&seen),
        };
        let config = PpgConfig {
            n_iteration: 1,
            e_aux: 1,
            aux_batch_size: 4,
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 4,
                num_minibatches: 1,
                update_epochs: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut agent = PpgAgent::<PpgCategoricalPolicyHead, SpyAuxValue, TestObs, 2>::new(
            policy, value, config, device, 10,
        )
        .expect("valid config");
        let mut rng = StdRng::seed_from_u64(42);

        for k in 1_u8..=4 {
            let kf = f32::from(k);
            let obs = TestObs([kf, kf * 10.0]);
            let next = TestObs([-kf, -kf * 10.0]);
            let action: Act = agent.act(&obs, &mut rng);
            agent.on_transition(
                Transition {
                    obs: &obs,
                    action: &action,
                    reward: 1.0,
                    next_obs: &next,
                    status: EpisodeStatus::Running,
                },
                &mut rng,
            );
        }

        let batches = seen.lock().expect("lock");
        assert!(
            batches.len() >= 2,
            "n_iteration = 1 must run both policy-phase value update and aux-phase value update, got {} calls",
            batches.len()
        );
        for (phase_idx, batch) in batches.iter().enumerate() {
            assert_eq!(
                batch.len(),
                8,
                "PPG phase {phase_idx} batch must hold 4 rows x 2 features"
            );
            let mut seen_ids = BTreeSet::new();
            for row in 0..4 {
                let k = batch[2 * row];
                assert!(
                    [1.0_f32, 2.0, 3.0, 4.0].contains(&k),
                    "PPG phase {phase_idx} row {row} must carry a positive rollout obs, got {k}"
                );
                assert_eq!(
                    batch[2 * row + 1],
                    k * 10.0,
                    "PPG phase {phase_idx} row {row} second feature must stay paired with first"
                );
                seen_ids.insert(k.to_bits());
            }
            assert_eq!(
                seen_ids.len(),
                4,
                "PPG phase {phase_idx} must stage all 4 distinct rollout rows"
            );
        }
    }
}
