//! The fixtures: a clock environment that ends its episodes with a
//! caller-chosen [`EpisodeStatus`], its observation and action types, and one
//! network of one layer for each model trait an agent is generic over.
//!
//! Every off-policy agent must feed the *Bellman bootstrap mask* from
//! [`EpisodeStatus::is_terminated`], not [`EpisodeStatus::is_done`]. A
//! truncation (time limit) ends the episode but not the MDP, so
//! `$\gamma \cdot V(\text{next\_obs})$` must survive in the target; zeroing
//! it there biases every Q-value downward (Pardo et al., "Time Limits in
//! Reinforcement Learning", ICML 2018, Eq. 6). [`MaskEnv`] lets a test assert
//! that end to end without a physics simulator: with `learning_starts` set
//! past the budget no gradient work runs, and the whole check costs
//! milliseconds.

use std::marker::PhantomData;

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Device, Tensor, activation};
use serde::{Deserialize, Serialize};

use rlevo_core::action::{BoundedAction, ContinuousAction, DiscreteAction};
use rlevo_core::base::{Action, HostRow, Observation};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::reward::ScalarReward;

use crate::algorithms::ddpg::ddpg_model::{MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig};
use crate::algorithms::dqn::dqn_model::{
    MlpDistributionalQ, MlpDistributionalQConfig, MlpQNetwork, MlpQNetworkConfig,
};
use crate::algorithms::sac::sac_model::{SampleOutput, SquashedGaussianPolicy};

/// Observation width and (for the continuous envs) action width.
pub(crate) const OBS_DIM: usize = 2;
/// Number of discrete actions offered by [`MaskDiscreteAction`].
pub(crate) const ACTIONS: usize = 2;
/// Width of the continuous action vector.
pub(crate) const ACT_DIM: usize = 1;

// ---------------------------------------------------------------------------
// Domain types
// ---------------------------------------------------------------------------

/// Step counter; the whole MDP is a clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaskState {
    steps: usize,
}

/// Two-feature view of the step counter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct MaskObservation {
    values: [f32; OBS_DIM],
}

impl MaskObservation {
    /// Builds an observation from its two feature values.
    pub(crate) fn new(values: [f32; OBS_DIM]) -> Self {
        Self { values }
    }
}

impl Observation for MaskObservation {
    const SHAPE: &'static [usize] = &[OBS_DIM];
}

impl HostRow for MaskObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.values);
    }
}

/// Binary discrete action; the env dynamics ignore it entirely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaskDiscreteAction(usize);

impl Action for MaskDiscreteAction {
    fn is_valid(&self) -> bool {
        self.0 < ACTIONS
    }
}

impl DiscreteAction for MaskDiscreteAction {
    const ACTION_COUNT: usize = ACTIONS;

    fn to_index(&self) -> usize {
        self.0
    }
    fn from_index(index: usize) -> Self {
        assert!(index < ACTIONS, "action index out of range");
        Self(index)
    }
}

/// Single continuous action component in `[-1, 1]`; also ignored by dynamics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MaskContinuousAction(f32);

impl Action for MaskContinuousAction {
    fn is_valid(&self) -> bool {
        self.0.is_finite()
    }
}

impl ContinuousAction for MaskContinuousAction {
    const COMPONENTS: usize = 1;

    fn as_slice(&self) -> &[f32] {
        std::slice::from_ref(&self.0)
    }
    fn from_slice(values: &[f32]) -> Self {
        assert_eq!(values.len(), 1, "continuous action width");
        Self(values[0])
    }
}

impl BoundedAction for MaskContinuousAction {
    fn low() -> &'static [f32] {
        &[-1.0]
    }
    fn high() -> &'static [f32] {
        &[1.0]
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Deterministic clock environment whose episodes end every `period` steps
/// with a *caller-chosen* [`EpisodeStatus`].
///
/// Setting `end_status` to [`EpisodeStatus::Truncated`] models a time-limited
/// task with no terminal condition (Pendulum-like); setting it to
/// [`EpisodeStatus::Terminated`] models a genuine absorbing state. Both end the
/// episode — `is_done()` is `true` either way — so the two configurations
/// differ *only* in the bootstrap mask the agent should store. That is
/// exactly the distinction under test.
#[derive(Debug)]
pub(crate) struct MaskEnv<A> {
    state: MaskState,
    period: usize,
    end_status: EpisodeStatus,
    /// Total [`Environment::step`] calls since construction. Deliberately
    /// **not** reset by `reset()` — `state.steps` already restarts each
    /// episode, and a NaN-injection index must address a step of the *run*, not
    /// of the current episode.
    calls: usize,
    /// Value of `calls` (1-based) whose `step` returns a `NaN` reward instead
    /// of `1.0`. `None` — the default — keeps every reward finite. See
    /// [`with_nan_reward_at`](Self::with_nan_reward_at).
    nan_reward_at: Option<usize>,
    _action: PhantomData<A>,
}

impl<A> MaskEnv<A> {
    pub(crate) fn new(period: usize, end_status: EpisodeStatus) -> Self {
        assert!(period > 0, "period must be positive");
        Self {
            state: MaskState { steps: 0 },
            period,
            end_status,
            calls: 0,
            nan_reward_at: None,
            _action: PhantomData,
        }
    }

    /// Makes the `step`th call to [`Environment::step`] return a `NaN` reward
    /// (1-based, counted from construction; the counter does not reset with the
    /// episode).
    ///
    /// Models the misbehaving environment ADR 0065 exists for — a division by
    /// zero or an exploding dynamics term that emits one non-finite reward in
    /// an otherwise healthy run. Off by default so every other fixture user
    /// keeps its all-finite reward stream.
    pub(crate) const fn with_nan_reward_at(mut self, step: usize) -> Self {
        self.nan_reward_at = Some(step);
        self
    }

    fn observation(state: MaskState) -> MaskObservation {
        #[allow(clippy::cast_precision_loss)]
        let t = state.steps as f32;
        MaskObservation {
            values: [t * 0.1, 1.0 - t * 0.1],
        }
    }
}

impl<A: Action + Clone> Environment for MaskEnv<A> {
    type ObservationType = MaskObservation;
    type ActionType = A;

    fn reset(&mut self) -> Result<Snapshot<MaskObservation>, EnvironmentError> {
        self.state = MaskState { steps: 0 };
        Ok(Snapshot {
            observation: Self::observation(self.state),
            reward: ScalarReward::new(0.0),
            status: EpisodeStatus::Running,
            metadata: None,
        })
    }

    fn step(
        &mut self,
        _action: Self::ActionType,
    ) -> Result<Snapshot<MaskObservation>, EnvironmentError> {
        self.state.steps += 1;
        self.calls += 1;
        let status = if self.state.steps.is_multiple_of(self.period) {
            self.end_status
        } else {
            EpisodeStatus::Running
        };
        let reward = if self.nan_reward_at == Some(self.calls) {
            f32::NAN
        } else {
            1.0
        };
        Ok(Snapshot {
            observation: Self::observation(self.state),
            reward: ScalarReward::new(reward),
            status,
            metadata: None,
        })
    }
}

/// Discrete-action clock env, for DQN / C51 / QR-DQN.
pub(crate) type DiscreteMaskEnv = MaskEnv<MaskDiscreteAction>;
/// Continuous-action clock env, for DDPG / TD3 / SAC.
pub(crate) type ContinuousMaskEnv = MaskEnv<MaskContinuousAction>;

// ---------------------------------------------------------------------------
// Networks — one `Linear` each; these exist only to satisfy trait bounds. The
// four value-side ones are the crate's defaults with no hidden layer.
// ---------------------------------------------------------------------------

/// `(batch, OBS_DIM)` → `(batch, ACTIONS)` Q-values, for DQN.
pub(crate) fn flat_net(device: &Device) -> MlpQNetwork {
    MlpQNetworkConfig {
        obs_dim: OBS_DIM,
        hidden: vec![],
        num_actions: ACTIONS,
    }
    .try_init(device)
    .expect("valid fixture config")
}

/// `(batch, OBS_DIM)` → `(batch, ACTIONS, atoms)`, for C51 and QR-DQN.
pub(crate) fn atom_net(atoms: usize, device: &Device) -> MlpDistributionalQ {
    MlpDistributionalQConfig {
        obs_dim: OBS_DIM,
        hidden: vec![],
        num_actions: ACTIONS,
        num_atoms: atoms,
    }
    .try_init(device)
    .expect("valid fixture config")
}

/// Deterministic actor for DDPG / TD3: `(batch, OBS_DIM)` → `(batch, ACT_DIM)`
/// in `[-1, 1]`.
pub(crate) fn tiny_actor(device: &Device) -> MlpActor {
    MlpActorConfig {
        obs_dim: OBS_DIM,
        hidden: vec![],
        action_dim: ACT_DIM,
        action_scale: 1.0,
    }
    .try_init(device)
    .expect("valid fixture config")
}

/// Continuous Q-critic for DDPG / TD3 / SAC.
pub(crate) fn tiny_critic(device: &Device) -> MlpCritic {
    MlpCriticConfig {
        obs_dim: OBS_DIM,
        action_dim: ACT_DIM,
        hidden: vec![],
    }
    .try_init(device)
    .expect("valid fixture config")
}

/// Squashed-Gaussian actor for SAC. Fixed unit log-`$\sigma$` keeps it to one layer.
#[derive(Module, Debug)]
pub(crate) struct TinySacActor {
    mean: Linear,
}

impl TinySacActor {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            mean: LinearConfig::new(OBS_DIM, ACT_DIM).init(device),
        }
    }
    fn sample(&self, obs: Tensor<2>, eps: Tensor<2>) -> SampleOutput {
        let mu = self.mean.forward(obs);
        let pre_tanh = mu + eps;
        let action = activation::tanh(pre_tanh);
        // Constant log-density: the fixture never asserts on SAC's entropy
        // term, only on which bootstrap mask reached the replay buffer.
        let log_prob = action
            .clone()
            .sum_dim(1)
            .squeeze_dim::<1>(1)
            .mul_scalar(0.0);
        SampleOutput { action, log_prob }
    }
}

impl SquashedGaussianPolicy<2> for TinySacActor {
    fn action_dim(&self) -> usize {
        ACT_DIM
    }
    fn forward_sample(&self, obs: Tensor<2>, eps: Tensor<2>) -> SampleOutput {
        self.sample(obs, eps)
    }
    fn deterministic_action(&self, obs: Tensor<2>) -> Tensor<2> {
        activation::tanh(self.mean.forward(obs))
    }
}

// ---------------------------------------------------------------------------
// Fault-injection & spy critics for Slot disjointness (#320) and staging (#374)
// ---------------------------------------------------------------------------

/// Zero-parameter [`Module`] that panics inside [`Module::map`] when `armed` is
/// set, letting tests provoke a real unwind *inside* `ModuleOptimizer::step`
/// during `learn_step` without altering production code (#320).
#[derive(Clone, Debug)]
pub(crate) struct PanicOnMap {
    armed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl PanicOnMap {
    pub(crate) fn new(armed: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { armed }
    }
}

impl burn::module::ModuleDisplayDefault for PanicOnMap {
    fn content(&self, content: burn::module::Content) -> Option<burn::module::Content> {
        Some(content)
    }
}

impl burn::module::ModuleDisplay for PanicOnMap {}

impl burn::module::Module for PanicOnMap {
    fn collect_devices(&self, devices: burn::module::Devices) -> burn::module::Devices {
        devices
    }

    fn fork(self, _device: &Device) -> Self {
        self
    }

    fn to_device(self, _device: &Device) -> Self {
        self
    }

    fn visit<Visitor: burn::module::ModuleVisitor>(&self, _visitor: &mut Visitor) {}

    fn map<Mapper: burn::module::ModuleMapper>(self, _mapper: &mut Mapper) -> Self {
        assert!(
            !self.armed.load(std::sync::atomic::Ordering::SeqCst),
            "simulated panic inside optimizer step"
        );
        self
    }

    fn train(self) -> Self {
        self
    }

    fn valid(&self) -> Self {
        self.clone()
    }

    fn materialize(self) -> Self {
        self
    }
}

/// [`ContinuousQ`] wrapper that can panic either in `forward` (borrow region)
/// or inside `Module::map` (inside `ModuleOptimizer::step`) on demand (#320).
#[derive(Module, Debug)]
pub(crate) struct FaultyCritic {
    inner: MlpCritic,
    #[module(skip)]
    panic_on_forward: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tripwire: PanicOnMap,
}

impl FaultyCritic {
    pub(crate) fn new(
        device: &Device,
        panic_on_forward: std::sync::Arc<std::sync::atomic::AtomicBool>,
        panic_on_map: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            inner: tiny_critic(device),
            panic_on_forward,
            tripwire: PanicOnMap::new(panic_on_map),
        }
    }
}

impl crate::algorithms::ddpg::ddpg_model::ContinuousQ<2> for FaultyCritic {
    fn forward(&self, observations: Tensor<2>, actions: Tensor<2>) -> Tensor<1> {
        assert!(
            !self
                .panic_on_forward
                .load(std::sync::atomic::Ordering::SeqCst),
            "simulated panic inside critic forward"
        );
        self.inner.forward(observations, actions)
    }
}

/// Recorded inputs from one [`SpyCritic::forward`] invocation:
/// `(is_autodiff, flattened_obs, flattened_actions)`.
pub(crate) type CriticCall = (bool, Vec<f32>, Vec<f32>);

/// [`ContinuousQ`] wrapper that records every `(obs, action)` batch it sees,
/// used to pin multi-row minibatch staging in DDPG, TD3, and SAC (#374).
#[derive(Module, Debug)]
pub(crate) struct SpyCritic {
    inner: MlpCritic,
    #[module(skip)]
    seen: std::sync::Arc<std::sync::Mutex<Vec<CriticCall>>>,
}

impl SpyCritic {
    pub(crate) fn new(
        device: &Device,
        seen: std::sync::Arc<std::sync::Mutex<Vec<CriticCall>>>,
    ) -> Self {
        Self {
            inner: tiny_critic(device),
            seen,
        }
    }
}

impl crate::algorithms::ddpg::ddpg_model::ContinuousQ<2> for SpyCritic {
    fn forward(&self, observations: Tensor<2>, actions: Tensor<2>) -> Tensor<1> {
        let is_ad = observations.device().is_autodiff();
        let obs_vals: Vec<f32> = observations
            .clone()
            .inner()
            .into_data()
            .convert::<f32>()
            .try_into_vec()
            .expect("f32 obs");
        let act_vals: Vec<f32> = actions
            .clone()
            .inner()
            .into_data()
            .convert::<f32>()
            .try_into_vec()
            .expect("f32 actions");
        self.seen
            .lock()
            .expect("lock")
            .push((is_ad, obs_vals, act_vals));
        self.inner.forward(observations, actions)
    }
}
