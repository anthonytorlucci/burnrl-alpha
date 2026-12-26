//! Hyperparameter configuration for the PPO (Proximal Policy Optimization) algorithm.
//!
//! Field defaults follow `CleanRL`'s [`ppo.py`](https://docs.cleanrl.dev/rl-algorithms/ppo/)
//! and [`ppo_continuous_action.py`]. See
//! [Huang et al. 2022, *The 37 Implementation Details of PPO*](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
//! for the rationale behind each value.
//!
//! The continuous policy head's `log_std` initialisation and action scale are
//! **not** here: they live on
//! [`TanhGaussianPolicyHeadConfig`](crate::algorithms::ppo::policies::gaussian::TanhGaussianPolicyHeadConfig),
//! the config that is actually consumed to build the head and where the squash
//! is applied (ADR 0049).
//!
//! [`ppo_continuous_action.py`]: https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy

use crate::MAX_BUFFER_CAPACITY;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamConfig;
use rlevo_core::config::{self, ConfigError, ConstraintKind, Validate};
use serde::{Deserialize, Serialize};

/// Configuration for training a PPO agent.
///
/// Covers rollout sizing, optimization, and objective weights. One `PpoAgent`
/// instance is parameterised by the same config regardless of whether the env
/// is discrete or continuous; head-specific knobs (`log_std` init, action
/// scale) belong to the policy head's own config, not to this one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PpoTrainingConfig {
    // ----- rollout sizing -----
    /// Number of environments stepped in parallel.
    ///
    /// v1 only supports sequential rollout (`num_envs == 1`). Vectorised rollout
    /// is deferred to a future release.
    pub num_envs: usize,

    /// Rollout horizon per env (steps collected before each update).
    ///
    /// Default `128` matches `CleanRL`'s `ppo.py`.
    pub num_steps: usize,

    // ----- optimization -----
    /// Number of minibatches the rollout is split into per update epoch.
    pub num_minibatches: usize,

    /// Number of update epochs per rollout.
    pub update_epochs: usize,

    /// Base learning rate passed to Adam.
    pub learning_rate: f64,

    /// When `true`, linearly anneal `learning_rate` to `0` across the total
    /// number of iterations.
    pub anneal_lr: bool,

    /// Underlying optimizer config. Adam epsilon defaults to `1e-5` when the
    /// agent is constructed.
    pub optimizer: AdamConfig,

    /// Optional gradient-clipping config — the *only* gradient-clipping knob
    /// on this config. Defaults to `None`, so **no clipping is applied unless
    /// you set it**.
    ///
    /// When set, the Burn optimizer applies the clip during its update step.
    /// Note that Burn's [`GradientClippingConfig::Norm`] clips **per tensor**:
    /// each parameter's gradient is rescaled against its own L2 norm. It does
    /// *not* rescale against the global norm of the flattened parameter
    /// vector, so it does **not** reproduce Huang et al. detail #10
    /// (global-norm clipping at `0.5`, as in `CleanRL`). True global-norm
    /// clipping — reducing over the whole flattened parameter vector instead
    /// of one tensor at a time — is not implemented: Burn's optimizer hook
    /// has no built-in way to reduce across `GradientsParams` before
    /// `step_with`, so it would need a manual accumulation pass inserted
    /// there.
    pub clip_grad: Option<GradientClippingConfig>,

    // ----- objective -----
    /// Discount factor `$\gamma$`.
    pub gamma: f32,

    /// GAE bootstrap parameter `$\lambda$`.
    pub gae_lambda: f32,

    /// PPO clipping coefficient `$\epsilon$` (applied symmetrically as
    /// `$[1-\epsilon, 1+\epsilon]$`).
    pub clip_coef: f32,

    /// When `true`, value-function targets use the clipped loss
    /// `$\max((v_{clipped} - R)^2, (v - R)^2)$`. `CleanRL` default: on.
    pub clip_value_loss: bool,

    /// Entropy bonus coefficient. `0.01` is the discrete default; use `0.0`
    /// for continuous envs unless entropy-driven exploration helps.
    pub entropy_coef: f32,

    /// Value-loss coefficient `c_v`.
    pub value_coef: f32,

    /// When `true`, advantages are standardised batch-wise before being
    /// multiplied into the surrogate objective.
    pub normalize_advantages: bool,

    /// Optional early-stop target for the approximate KL divergence. When `Some(k)`, the update
    /// epoch loop aborts as soon as the running mean-approx-KL exceeds `$1.5k$`.
    pub target_kl: Option<f32>,
}

impl PpoTrainingConfig {
    /// Size of a single minibatch under the configured rollout.
    ///
    /// `$(\text{num\_envs} \cdot \text{num\_steps})/\text{num\_minibatches}$`, floored to `1` so a
    /// mis-sized `num_minibatches` never yields a zero-length batch. This mirrors the `.max(1)`
    /// clamp in `PpoAgent::update`'s `mb_size`.
    #[must_use]
    pub fn minibatch_size(&self) -> usize {
        (self.batch_size() / self.num_minibatches.max(1)).max(1)
    }

    /// Total transitions per rollout: `$\text{num\_envs} \cdot \text{num\_steps}$`.
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.num_envs * self.num_steps
    }
}

impl Default for PpoTrainingConfig {
    fn default() -> Self {
        let mut adam = AdamConfig::new();
        adam = adam.with_epsilon(1e-5);
        Self {
            num_envs: 1,
            num_steps: 128,
            num_minibatches: 4,
            update_epochs: 4,
            learning_rate: 2.5e-4,
            anneal_lr: true,
            optimizer: adam,
            clip_grad: None,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_coef: 0.2,
            clip_value_loss: true,
            entropy_coef: 0.01,
            value_coef: 0.5,
            normalize_advantages: true,
            target_kl: None,
        }
    }
}

impl Validate for PpoTrainingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "PpoTrainingConfig";
        if self.num_envs != 1 {
            return Err(ConfigError {
                config: C,
                field: "num_envs",
                kind: ConstraintKind::Custom("v1 supports num_envs == 1 only"),
            });
        }
        config::nonzero(C, "num_steps", self.num_steps)?;
        // `batch_size()` is `num_envs * num_steps`, and that product — not
        // either factor — is the capacity handed to `RolloutBuffer::new` by
        // `PpoAgent::new` and `PpgAgent::new`. Reject it here so an
        // out-of-range rollout size surfaces as a `ConfigError` at construction
        // rather than as an allocation abort inside the buffer.
        let batch_size = self
            .num_envs
            .checked_mul(self.num_steps)
            .ok_or(ConfigError {
                config: C,
                field: "num_steps",
                kind: ConstraintKind::Custom("num_envs * num_steps overflows usize"),
            })?;
        config::at_most(C, "num_steps", batch_size, MAX_BUFFER_CAPACITY)?;
        config::nonzero(C, "num_minibatches", self.num_minibatches)?;
        config::nonzero(C, "update_epochs", self.update_epochs)?;
        config::positive(C, "learning_rate", self.learning_rate)?;
        config::in_range(C, "gamma", 0.0, 1.0, f64::from(self.gamma))?;
        config::in_range(C, "gae_lambda", 0.0, 1.0, f64::from(self.gae_lambda))?;
        config::positive(C, "clip_coef", f64::from(self.clip_coef))?;
        config::in_range(
            C,
            "entropy_coef",
            0.0,
            f64::INFINITY,
            f64::from(self.entropy_coef),
        )?;
        config::in_range(
            C,
            "value_coef",
            0.0,
            f64::INFINITY,
            f64::from(self.value_coef),
        )?;
        if let Some(kl) = self.target_kl {
            config::positive(C, "target_kl", f64::from(kl))?;
        }
        Ok(())
    }
}

/// Computes the linearly-annealed learning rate at `iteration` out of
/// `total_iterations`.
///
/// At `iteration == 0`, returns `base_lr`; at `iteration == total_iterations`,
/// returns `0`. Linear interpolation between.
#[must_use]
// Divisor/normalizer derived from a count -- batch size, minibatch count,
// history length, iteration number. All are bounded by configured sizes far
// below f32's 2^24 (f64's 2^53) exact-integer limit.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn annealed_learning_rate(
    base_lr: f64,
    iteration: usize,
    total_iterations: usize,
) -> f64 {
    if total_iterations == 0 {
        return base_lr;
    }
    let frac = 1.0 - (iteration as f64) / (total_iterations as f64);
    base_lr * frac.max(0.0)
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

    #[test]
    fn test_ppo_config_defaults_match_cleanrl() {
        let cfg = PpoTrainingConfig::default();
        assert_eq!(cfg.num_envs, 1);
        assert_eq!(cfg.num_steps, 128);
        assert_eq!(cfg.num_minibatches, 4);
        assert_eq!(cfg.update_epochs, 4);
        assert!((cfg.learning_rate - 2.5e-4).abs() < 1e-12);
        assert_eq!(cfg.clip_coef, 0.2);
        assert_eq!(cfg.gae_lambda, 0.95);
        assert_eq!(cfg.gamma, 0.99);
        // CleanRL clips at norm 0.5, but rlevo ships clipping *off* by
        // default; the docs must keep saying so. Asserted because a
        // now-removed dead `max_grad_norm` field defaulted to `0.5`,
        // making the default look like clipping was on when `clip_grad`
        // was actually `None`.
        assert!(cfg.clip_grad.is_none());
    }

    #[test]
    fn test_ppo_config_batch_and_minibatch_sizes() {
        let cfg = PpoTrainingConfig {
            num_envs: 1,
            num_steps: 128,
            num_minibatches: 4,
            ..Default::default()
        };
        assert_eq!(cfg.batch_size(), 128);
        assert_eq!(cfg.minibatch_size(), 32);
    }

    #[test]
    fn test_ppo_config_minibatch_size_never_zero() {
        // num_minibatches > batch_size must floor to 1, matching
        // PpoAgent::update's mb_size, not integer-divide to 0.
        let cfg = PpoTrainingConfig {
            num_envs: 1,
            num_steps: 10,
            num_minibatches: 20,
            ..Default::default()
        };
        assert_eq!(cfg.minibatch_size(), 1);
    }

    #[test]
    fn test_ppo_config_lr_anneals_to_zero() {
        let total = 100;
        assert!((annealed_learning_rate(1.0, 0, total) - 1.0).abs() < 1e-12);
        assert!((annealed_learning_rate(1.0, 100, total) - 0.0).abs() < 1e-12);
        assert!((annealed_learning_rate(1.0, 50, total) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_ppo_config_lr_anneal_clamped_at_zero_past_end() {
        assert!((annealed_learning_rate(1.0, 200, 100) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_ppo_config_default_config_is_valid() {
        assert!(PpoTrainingConfig::default().validate().is_ok());
    }

    /// `num_steps` alone is `nonzero`-checked, but the value that reaches
    /// `RolloutBuffer::new` is `batch_size() == num_envs * num_steps`. With
    /// `num_envs == 1` the product is `num_steps`, so an out-of-range horizon
    /// must be rejected by `validate` rather than becoming an allocation abort
    /// in the buffer.
    #[test]
    fn test_ppo_config_rejects_batch_size_above_ceiling() {
        let err = PpoTrainingConfig {
            num_envs: 1,
            num_steps: MAX_BUFFER_CAPACITY + 1,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "num_steps");
        assert_eq!(
            err.kind,
            ConstraintKind::TooLarge {
                max: MAX_BUFFER_CAPACITY as u64,
                got: (MAX_BUFFER_CAPACITY + 1) as u64,
            }
        );
    }

    #[test]
    fn test_ppo_config_rejects_multiple_envs() {
        let err = PpoTrainingConfig {
            num_envs: 2,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "num_envs");
    }
}
