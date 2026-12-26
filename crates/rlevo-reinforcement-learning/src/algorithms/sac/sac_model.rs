//! Model traits implemented by every actor and critic used with
//! [`SacAgent`](super::sac_agent::SacAgent).
//!
//! SAC pairs a **stochastic** squashed-Gaussian actor with **two** continuous
//! Q-critics. The critics reuse the DDPG/TD3 [`ContinuousQ`] contract
//! verbatim (same signatures, same Polyak-averaged target twins). The actor
//! trait is SAC-specific: instead of emitting a single deterministic action,
//! it samples `$a \sim \pi(\cdot|s)$` via the reparameterization trick and returns the
//! paired `$\log \pi(a|s)$` so the agent can score the entropy term used in both
//! the Bellman backup (`$y = r + \gamma(1-d)(\min Q - \alpha \log \pi)$`) and the actor loss
//! (`$L_\pi = \alpha \log \pi - \min Q$`).
//!
//! There is **no target actor**: SAC's stochastic policy plus
//! `min`-of-twin-Q already handles critic overestimation, so target bootstraps
//! go through the live actor. Callers must pre-sample the reparameterization
//! noise `$\epsilon \sim \mathcal{N}(0, I)$` on CPU and pass it to [`forward_sample`] so the
//! stochasticity stays reproducible under a seeded `rand::Rng`.
//!
//! [`forward_sample`]: SquashedGaussianPolicy::forward_sample

use burn::module::Module;
use burn::tensor::Tensor;

pub use crate::algorithms::ddpg::ddpg_model::ContinuousQ;

/// Paired squashed-action sample and per-row log-probability.
///
/// # Invariants
///
/// - `action` has shape `(batch, action_dim)` and lies in the env's action
///   range.
/// - `log_prob` has shape `(batch,)` and holds the finite log-density of
///   `action` (including the tanh Jacobian correction).
#[derive(Debug, Clone)]
pub struct SampleOutput {
    /// Post-squash action tensor of shape `(batch, ...action)` already in the
    /// env's action range.
    pub action: Tensor<2>,
    /// Summed log-probability of `action` under the current policy, including
    /// the tanh Jacobian correction. Shape `(batch,)`.
    pub log_prob: Tensor<1>,
}

/// Contract implemented by any network usable as a SAC actor.
///
/// The actor maps a batch of observations of rank `BOR` (batch size included)
/// to a `[batch, COMPONENTS]` batch of reparameterized squashed-Gaussian samples,
/// along with their log-probabilities under the current policy. The squashing
/// (`tanh` + optional scale/bias) and the associated Jacobian correction must
/// be applied by the implementor so the returned `action` is already in the
/// env-visible range and the returned `log_prob` is the true log-density of
/// that squashed sample.
///
/// # Invariants
///
/// - `BOR` equals `O::SHAPE.len() + 1` (observation rank plus batch axis).
/// - Both [`forward_sample`](Self::forward_sample) and
///   [`deterministic_action`](Self::deterministic_action) must preserve
///   `obs.dims()[0]` on axis `0` and emit `self.action_dim()` on axis `1`.
/// - Finite observations and finite `eps` should yield finite `action` and
///   finite `log_prob` values; non-finite outputs trigger the agent's
///   finite-loss and `LogAlpha` guards.
///
/// # Examples
///
/// ```rust
/// use burn::tensor::{Device, Tensor};
/// use rlevo_core::bounds::Bounds;
/// use rlevo_reinforcement_learning::algorithms::sac::sac_model::SquashedGaussianPolicy;
/// use rlevo_reinforcement_learning::algorithms::sac::sac_policy::SquashedGaussianPolicyHeadConfig;
///
/// fn eval_mean<P: SquashedGaussianPolicy<2>>(policy: &P, obs: Tensor<2>) -> Tensor<2> {
///     policy.deterministic_action(obs)
/// }
///
/// let device = Device::flex();
/// let head = SquashedGaussianPolicyHeadConfig {
///     obs_dim: 3,
///     hidden: 8,
///     action_dim: 1,
///     log_std: Bounds::new(-5.0, 2.0),
///     action_scale: 2.0,
///     action_bias: 0.0,
/// }
/// .try_init(&device)
/// .unwrap();
/// let act = eval_mean(&head, Tensor::zeros([2, 3], &device));
/// assert_eq!(act.dims(), [2, 1]);
/// ```
pub trait SquashedGaussianPolicy<const BOR: usize>: Module + Send + Sync {
    /// Number of continuous action dimensions emitted per row. Needed by the
    /// agent to size the `$\epsilon$` noise tensor without another trait bound.
    ///
    /// # Invariant
    ///
    /// Both [`forward_sample`](Self::forward_sample) and
    /// [`deterministic_action`](Self::deterministic_action) **must** return an
    /// action tensor whose second axis (`dims()[1]`) equals `self.action_dim()`.
    /// [`SacAgent`](super::sac_agent::SacAgent) asserts this width at
    /// construction (`actor.action_dim() == A::COMPONENTS`) and after every
    /// actor forward call.
    fn action_dim(&self) -> usize;

    /// Given a pre-drawn standard-normal noise `eps` of shape
    /// `(batch, self.action_dim())`, returns the squashed action (shape
    /// `(batch, self.action_dim())`) and its log-probability (shape `(batch,)`)
    /// under the current policy. The agent runs it on the training actor and,
    /// for the Bellman target against `next_obs`, on a [`valid`](Module::valid)
    /// snapshot of it.
    fn forward_sample(&self, obs: Tensor<BOR>, eps: Tensor<2>) -> SampleOutput;

    /// Deterministic evaluation action (policy mean squashed) — used by
    /// `SacAgent::act` when evaluation mode is active (`set_training(false)`).
    /// Returns shape `(batch, self.action_dim())` already in the env's action
    /// range.
    fn deterministic_action(&self, obs: Tensor<BOR>) -> Tensor<2>;
}
