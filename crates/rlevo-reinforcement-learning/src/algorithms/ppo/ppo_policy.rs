//! The [`PpoPolicy`] trait implemented by every policy network used with
//! [`PpoAgent`](crate::algorithms::ppo::ppo_agent::PpoAgent).
//!
//! Modelled on [`DqnModel`](crate::algorithms::dqn::dqn_model::DqnModel): the
//! trait is deliberately scoped to this module rather than being promoted to a
//! crate-level "stochastic policy" trait. Each algorithm family in
//! `rlevo-reinforcement-learning` owns its model trait (`DqnModel` for DQN,
//! C51 and QR-DQN; `DeterministicPolicy` and `ContinuousQ` for DDPG and
//! TD3); cross-algo abstraction waits until SAC/PPG drive a concrete second
//! consumer.
//!
//! # Associated `ActionTensor`
//!
//! Discrete categorical policies produce a `Tensor<2, Int>` of shape
//! `(batch, 1)`; continuous tanh-squashed-Gaussian policies produce a
//! `Tensor<2>` of shape `(batch, action_dim)`. The element-type difference
//! is surfaced via the associated `ActionTensor` type so one generic
//! `PpoAgent<P, V, ...>` serves both.
//!
//! # Serialisation to/from the rollout buffer
//!
//! The rollout buffer stores action rows as plain `Vec<f32>` (indices
//! cast-to-f32 for discrete, raw components for continuous). Each policy
//! implementation is responsible for round-tripping between its
//! [`ActionTensor`](PpoPolicy::ActionTensor) and flat f32 rows — see
//! [`PpoPolicy::action_row_from_tensor`] and
//! [`PpoPolicy::action_tensor_from_flat`].

use burn::module::Module;
use burn::tensor::{Device, Tensor};
use rand::Rng;

/// Result of sampling from a policy: action tensor plus its log-probability
/// and entropy under the current policy.
///
/// # Invariants
///
/// - `log_prob` and `entropy` both have shape `(batch,)`, matching the
///   leading batch axis of `action`.
/// - For finite inputs, `log_prob` is finite (and `$\leq 0$` for discrete
///   distributions) and `entropy` is finite (and `$\geq 0$` for discrete
///   distributions).
#[derive(Debug, Clone)]
pub struct PolicyOutput<A> {
    /// Sampled action batch. Shape and dtype are policy-specific.
    pub action: A,
    /// Log-probability of each sampled action under the policy that produced
    /// it, shape `(batch,)`.
    pub log_prob: Tensor<1>,
    /// Per-row entropy of the policy distribution, shape `(batch,)`.
    pub entropy: Tensor<1>,
}

/// Log-probability and entropy of GIVEN actions under the current policy.
///
/// # Invariants
///
/// - `log_prob` and `entropy` both have shape `(batch,)`.
/// - For finite inputs, `log_prob` is finite (and `$\leq 0$` for discrete
///   distributions) and `entropy` is finite (and `$\geq 0$` for discrete
///   distributions).
#[derive(Debug, Clone)]
pub struct LogProbEntropy {
    /// Log-probability of each row's action under the current policy.
    pub log_prob: Tensor<1>,
    /// Per-row entropy.
    pub entropy: Tensor<1>,
}

/// Contract implemented by any network usable as a PPO policy.
///
/// The `BOR` const generic is the batched observation tensor rank
/// (`BOR = O::SHAPE.len() + 1`, usually `2` for vector observations of shape
/// `[batch, features]`).
///
/// # Invariants
///
/// - [`sample_with_logprob`](Self::sample_with_logprob) and
///   [`evaluate`](Self::evaluate) must return finite `log_prob` and `entropy`
///   tensors of shape `[obs.dims()[0]]` for finite inputs; PPO computes
///   `$\exp(\text{new\_log\_prob} - \text{old\_log\_prob})$` directly and
///   relies on `FiniteLossGuard` only as a backstop against divergence.
/// - [`action_row_from_tensor`](Self::action_row_from_tensor) and
///   [`action_tensor_from_flat`](Self::action_tensor_from_flat) must round-trip
///   rows of width [`action_dim`](Self::action_dim) faithfully.
///
/// # Examples
///
/// ```rust
/// use burn::tensor::{Device, Tensor};
/// use rand::{Rng, SeedableRng};
/// use rand::rngs::StdRng;
/// use rlevo_reinforcement_learning::algorithms::ppo::policies::CategoricalPolicyHeadConfig;
/// use rlevo_reinforcement_learning::algorithms::ppo::ppo_policy::PpoPolicy;
///
/// fn sample_once<P: PpoPolicy<2>, R: Rng + ?Sized>(
///     policy: &P,
///     obs: Tensor<2>,
///     rng: &mut R,
/// ) -> usize {
///     let out = policy.sample_with_logprob(obs, rng);
///     out.log_prob.dims()[0]
/// }
///
/// let device = Device::flex();
/// let head = CategoricalPolicyHeadConfig {
///     obs_dim: 4,
///     hidden: 8,
///     num_actions: 2,
/// }
/// .try_init(&device)
/// .unwrap();
/// let mut rng = StdRng::seed_from_u64(0);
/// assert_eq!(sample_once(&head, Tensor::zeros([3, 4], &device), &mut rng), 3);
/// ```
pub trait PpoPolicy<const BOR: usize>: Module + Send + Sync {
    /// The tensor type produced by [`sample_with_logprob`](Self::sample_with_logprob)
    /// and consumed by [`evaluate`](Self::evaluate).
    type ActionTensor: Clone;

    /// Number of f32 components used to represent one action row in the
    /// rollout buffer. `1` for categorical (the index), `action_dim` for
    /// continuous.
    fn action_dim(&self) -> usize;

    /// Samples actions for each row of `obs`, returning action, log-prob, and
    /// entropy. Implementations must thread `rng` explicitly rather than
    /// relying on thread-local state.
    fn sample_with_logprob(
        &self,
        obs: Tensor<BOR>,
        rng: &mut (impl Rng + ?Sized),
    ) -> PolicyOutput<Self::ActionTensor>;

    /// Evaluates log-probability and entropy of `actions` under the current
    /// policy. Used by the PPO update loop to compute the new log-probs for
    /// importance weighting.
    fn evaluate(&self, obs: Tensor<BOR>, actions: Self::ActionTensor) -> LogProbEntropy;

    /// Extracts one action row from the sampled tensor as `action_dim()`
    /// f32s in the **buffer representation**. For the tanh-squashed
    /// Gaussian this is the pre-squash Gaussian sample `z`; for the
    /// categorical this is the index cast to f32. The buffer stores this
    /// representation so that [`evaluate`](Self::evaluate) can be called on
    /// exactly the value the old policy log-prob was computed against.
    fn action_row_from_tensor(action: &Self::ActionTensor, row: usize) -> Vec<f32>;

    /// Rebuilds a batched action tensor from row-major f32 data of length
    /// `$\text{n\_rows} \cdot \text{action\_dim}()$`. Called at minibatch materialisation time.
    /// Must be the inverse of [`action_row_from_tensor`](Self::action_row_from_tensor).
    fn action_tensor_from_flat(flat: &[f32], n_rows: usize, device: &Device) -> Self::ActionTensor;

    /// Transforms one action row from the buffer representation (the
    /// pre-squash `z` for Gaussian, the index for Categorical) into the
    /// representation the environment expects. Default: identity.
    ///
    /// Gaussian heads override this to apply `$\text{scale} \cdot \tanh(z)$`.
    fn raw_to_env_row(&self, raw_row: &[f32]) -> Vec<f32> {
        raw_row.to_vec()
    }

    /// Smallest `$\log \sigma$` across action dims, or `None` for policies with no
    /// `$\log \sigma$` at all.
    ///
    /// Continuous (Gaussian) heads report the minimum of their **clamped**
    /// `$\log \sigma$`; discrete categorical heads have no scale parameter and keep the
    /// `None` default. The value is a health signal: a `$\log \sigma$` drifting toward
    /// `log_std_min` is a policy collapsing to a deterministic action, and on a
    /// state-independent `log_std` reaching the bound freezes the parameter
    /// permanently (see
    /// [`TanhGaussianPolicyHead`](crate::algorithms::ppo::policies::gaussian::TanhGaussianPolicyHead)).
    ///
    /// # Cost
    ///
    /// Implementations read from device to host, so this **must not** be called
    /// per environment step. `PpoAgent::update`
    /// calls it exactly once per update, after the epoch loop.
    fn min_log_std(&self) -> Option<f32> {
        None
    }

    /// Largest `$\log \sigma$` across action dims, or `None` for policies with no
    /// `$\log \sigma$` at all.
    ///
    /// Continuous (Gaussian) heads report the maximum of their **clamped**
    /// `$\log \sigma$`; discrete categorical heads have no scale parameter and keep the
    /// `None` default. The value is the ceiling-side health signal, and it is
    /// not redundant with [`min_log_std`](Self::min_log_std): a `$\log \sigma$` drifting
    /// up toward `log_std_max` is a policy *diverging* — that dim samples
    /// near-uniform noise across the whole action range and carries almost no
    /// policy signal — and on a state-independent `log_std`, reaching the upper
    /// bound freezes that dim's gradient exactly as reaching the lower one does
    /// (see
    /// [`TanhGaussianPolicyHead`](crate::algorithms::ppo::policies::gaussian::TanhGaussianPolicyHead)).
    /// A minimum is structurally blind to that: it reports the healthiest dim,
    /// so a head with one dim pinned at the ceiling still reads fine.
    ///
    /// # Cost
    ///
    /// Implementations read from device to host, so this **must not** be called
    /// per environment step. `PpoAgent::update`
    /// calls it exactly once per update, after the epoch loop.
    fn max_log_std(&self) -> Option<f32> {
        None
    }

    /// Deterministic (greedy) env-space action for the first row of `obs`.
    ///
    /// Returns the policy's mode — the Gaussian mean squashed into the env
    /// range, or the categorical argmax — with no sampling and no autodiff
    /// graph. This is the policy to use for evaluation and throughput
    /// benchmarking: it reflects what the network learned without the
    /// exploration noise that [`sample_with_logprob`](Self::sample_with_logprob)
    /// injects, and it skips the per-call graph construction that the autodiff
    /// `sample_with_logprob` path incurs when called on a
    /// [`valid`](Module::valid) snapshot, taken once and reused across many
    /// steps.
    fn deterministic_env_row(&self, obs: Tensor<BOR>) -> Vec<f32>;
}
