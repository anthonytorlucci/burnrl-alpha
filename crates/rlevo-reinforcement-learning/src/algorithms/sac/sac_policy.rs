//! Built-in squashed-Gaussian policy head for SAC.
//!
//! Two-hidden-layer MLP emitting a state-conditional mean and `$\log \sigma$` per action dimension.
//! Samples via the reparameterization trick `$z = \mu + \sigma \cdot \epsilon$`, squashes to
//! `$a = \text{action\_scale} \cdot \tanh(z) + \text{action\_bias}$`, and returns the
//! log-probability of `a` under the true squashed-Gaussian density — Jacobian correction included.
//!
//! # Why state-conditional `$\log \sigma$`?
//!
//! Unlike [PPO's continuous head](crate::algorithms::ppo::policies::gaussian),
//! which uses a free `log_std` parameter and deliberately skips the tanh
//! Jacobian (it cancels in the PPO ratio), SAC needs (a) a policy whose
//! entropy can shrink in certainty regions and grow in uncertain ones, which
//! requires `$\log \sigma$` to depend on the observation, and (b) the exact log-density
//! of the squashed sample because the entropy appears directly in both the
//! Bellman target and the actor loss.
//!
//! # Numerical stability
//!
//! The tanh Jacobian `$\log(1 - \tanh^2(z))$` is computed as
//! `$2 \cdot (\ln 2 - z - \text{softplus}(-2z))$` — the identity used throughout the SAC
//! literature to avoid catastrophic cancellation near the saturation region.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
#[cfg(test)]
use burn::tensor::TensorData;
use burn::tensor::activation::{relu, softplus, tanh};
use burn::tensor::{Device, Tensor};
use rlevo_core::bounds::Bounds;
use rlevo_core::config::{self, ConfigError, ConstraintKind, Validate};
use serde::{Deserialize, Serialize};

use crate::algorithms::sac::sac_model::{SampleOutput, SquashedGaussianPolicy};
use crate::algorithms::shared::clamp_preserving_nan;

/// Smallest permitted `log_std` lower bound for [`SquashedGaussianPolicyHeadConfig`].
///
/// `exp(log_std)` leaves `f32`'s normal positive range at
/// `$\ln(\text{f32::MIN\_POSITIVE}) = \ln(2^{-126}) \approx -87.34$` and
/// underflows to exact `0.0` at `$\ln(\text{f32::from\_bits}(1)) \approx -103.28$`.
/// Clamping at or below that collapses `$\sigma \cdot \epsilon$` to zero while
/// inflating `$-\log \sigma$` in `log_prob`. Rounding `-87.34` up to `-87.0`
/// keeps `$\sigma$` strictly inside `f32`'s normal range while remaining far
/// below every usable SAC floor (`CleanRL` uses `-5`; `SB3` uses `-20`).
const MIN_LOG_STD_FLOOR: f32 = -87.0;

/// Largest permitted `log_std` upper bound for [`SquashedGaussianPolicyHeadConfig`].
///
/// `exp(log_std)` overflows `f32` to `$+\infty$` above
/// `$\ln(\text{f32::MAX}) \approx 88.72$`, turning `$z = \mu + \sigma\epsilon$`
/// into `$\pm\infty$` (or `NaN` when `$\epsilon = 0$`) and producing `NaN` in
/// the tanh Jacobian `$2(\ln 2 - z - \text{softplus}(-2z))$`. Rounding `88.72`
/// down to `88.0` guarantees `$\sigma = \exp(\log \sigma)$` stays finite in `f32`.
const MAX_LOG_STD_CEILING: f32 = 88.0;

/// Construction-time knobs for [`SquashedGaussianPolicyHead`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SquashedGaussianPolicyHeadConfig {
    /// Observation feature count.
    pub obs_dim: usize,
    /// Hidden layer width (shared across both hidden layers).
    pub hidden: usize,
    /// Number of continuous action dimensions.
    pub action_dim: usize,
    /// Clamp applied to the `$\log \sigma$` head output. `CleanRL` uses `[-5, 2]`.
    ///
    /// A [`Bounds`] rather than a `(min, max)` pair because the clamp that
    /// consumes it is [`Tensor::clamp`], whose `Flex` implementation delegates
    /// to [`f32::clamp`] and **panics** when `min > max` — while the autodiff
    /// path's default `clamp_min(clamp_max(x, max), min)` instead silently pins
    /// every `$\log \sigma$` to `min`. An inverted range is therefore a
    /// backend-divergent failure, and `Bounds` makes it unrepresentable rather
    /// than merely rejected.
    ///
    /// `Bounds` permits the degenerate `lo == hi`; this config does not.
    /// [`validate`](Validate::validate) rejects it explicitly, because a
    /// zero-width range pins `$\sigma$` to a constant for every observation.
    /// It also rejects bounds outside `[-87.0, 88.0]`, where `exp(log_std)`
    /// leaves `f32`'s normal range or overflows to `$+\infty$`.
    pub log_std: Bounds,
    /// Multiplier applied to `tanh(z)` before the env sees the action.
    ///
    /// Must be finite and strictly positive (enforced by
    /// [`Validate::validate`]).
    pub action_scale: f32,
    /// Bias added after the tanh-scale so asymmetric ranges (e.g., `[0, 1]`)
    /// can be encoded.
    pub action_bias: f32,
}

impl SquashedGaussianPolicyHeadConfig {
    /// Validates the config, then constructs a [`SquashedGaussianPolicyHead`]
    /// on `device`.
    ///
    /// [`validate`](Validate::validate) runs first, so an invalid config can
    /// never reach a built head. This is the *only* constructor: there is
    /// deliberately no infallible `init`, because an unchecked path would
    /// simply reinstate the bypass this method exists to close. The
    /// `try_` prefix marks the departure from Burn's own infallible
    /// `*Config::init` idiom.
    ///
    /// All four linear layers (`fc1`, `fc2`, `mean`, `log_std`) are
    /// initialized with Burn's default weight initializer. Call this after
    /// seeding the backend's RNG if reproducible weight initialization is
    /// required.
    ///
    /// # Errors
    ///
    /// Returns the first [`ConfigError`] reported by
    /// [`validate`](Validate::validate) — a zero `obs_dim` / `hidden` /
    /// `action_dim`, a degenerate (zero-width) or out-of-range `log_std`
    /// (`lo < -87.0` or `hi > 88.0`), or a non-positive `action_scale`.
    pub fn try_init(&self, device: &Device) -> Result<SquashedGaussianPolicyHead, ConfigError> {
        self.validate()?;
        Ok(SquashedGaussianPolicyHead {
            fc1: LinearConfig::new(self.obs_dim, self.hidden).init(device),
            fc2: LinearConfig::new(self.hidden, self.hidden).init(device),
            mean: LinearConfig::new(self.hidden, self.action_dim).init(device),
            log_std: LinearConfig::new(self.hidden, self.action_dim).init(device),
            action_dim: self.action_dim,
            log_std_min: self.log_std.lo(),
            log_std_max: self.log_std.hi(),
            action_scale: self.action_scale,
            action_bias: self.action_bias,
        })
    }
}

impl Validate for SquashedGaussianPolicyHeadConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "SquashedGaussianPolicyHeadConfig";
        config::nonzero(C, "obs_dim", self.obs_dim)?;
        config::nonzero(C, "hidden", self.hidden)?;
        config::nonzero(C, "action_dim", self.action_dim)?;
        // Ordering is *not* checked here: `Bounds` cannot be constructed inverted, so `lo <= hi`
        // holds by type (ADR 0027). What `Bounds` does permit and `config::ordered`'s strict `<`
        // did not is the degenerate `lo == hi`, so that case is re-checked explicitly. A zero-width
        // `$\log \sigma$` range collapses `$\sigma$` to a constant for every observation: the clamp
        // saturates, so `$\partial\sigma/\partial(\log \sigma\ \text{head})$` is zero and the
        // entropy term SAC's temperature is tuned against becomes a constant. Unlike PPO's shared
        // `Param` this does not permanently freeze one weight — the `log_std` head still receives
        // gradient through the mean path — but the policy is state-independently deterministic in
        // scale, which is silent misconfiguration rather than a usable setting.
        config::nondegenerate_bounds(C, "log_std", self.log_std)?;
        // Reject bounds where `exp(log_std)` leaves `f32`'s normal positive
        // range (`ln(f32::MIN_POSITIVE) ~= -87.34`, exact 0.0 at `-103.28`) or
        // overflows to `+inf` (`ln(f32::MAX) ~= 88.72`).
        if self.log_std.lo() < MIN_LOG_STD_FLOOR {
            return Err(ConfigError {
                config: C,
                field: "log_std",
                kind: ConstraintKind::Custom(
                    "log_std.lo() must be >= -87.0: exp(log_std) leaves f32's normal \
                     positive range below ln(f32::MIN_POSITIVE) ~= -87.34 and underflows \
                     to exact 0.0 at ~= -103.28",
                ),
            });
        }
        if self.log_std.hi() > MAX_LOG_STD_CEILING {
            return Err(ConfigError {
                config: C,
                field: "log_std",
                kind: ConstraintKind::Custom(
                    "log_std.hi() must be <= 88.0: exp(log_std) overflows f32 to +inf \
                     above ln(f32::MAX) ~= 88.72, producing NaN in the tanh Jacobian",
                ),
            });
        }
        config::positive(C, "action_scale", f64::from(self.action_scale))?;
        Ok(())
    }
}

/// MLP → `$(\mu, \log \sigma)$` squashed-Gaussian head with tanh output.
///
/// `log_std_min` / `log_std_max` / `action_scale` / `action_bias` are
/// constants captured at construction time. They are **not** learnable and
/// travel with the module only because Burn's `#[derive(Module)]` requires
/// fields to be either `Param`s, sub-modules, or plain data.
///
/// The two `$\log \sigma$` bounds are stored as separate `f32`s rather than as the
/// config's [`Bounds`]: the clamp site is [`Tensor::clamp`], which takes two
/// scalars, and keeping plain `f32` fields leaves the `#[derive(Module)]`
/// plain-data classification and the module record untouched. The fields are
/// private and only
/// [`try_init`](SquashedGaussianPolicyHeadConfig::try_init) writes them, so
/// they are populated from an already-validated `Bounds` and `lo <= hi` still
/// holds for every head that can be observed.
#[derive(Module, Debug)]
pub struct SquashedGaussianPolicyHead {
    fc1: Linear,
    fc2: Linear,
    mean: Linear,
    log_std: Linear,
    action_dim: usize,
    log_std_min: f32,
    log_std_max: f32,
    action_scale: f32,
    action_bias: f32,
}

impl SquashedGaussianPolicyHead {
    /// Shared hidden-feature extractor.
    fn features(&self, obs: Tensor<2>) -> Tensor<2> {
        let h = relu(self.fc1.forward(obs));
        relu(self.fc2.forward(h))
    }

    /// `$(\mu, \log \sigma)$` with `$\log \sigma$` clamped to `[log_std_min, log_std_max]`.
    /// Exposed at crate visibility so the agent can pull the mean for
    /// deterministic evaluation without re-running the feature extractor.
    pub(crate) fn mean_and_log_std(&self, obs: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let h = self.features(obs);
        let mean = self.mean.forward(h.clone());
        let raw_log_std = self.log_std.forward(h);
        // A `NaN` stays `NaN` on every backend (ADR 0066), so the loss
        // guards see a diverged head instead of a floor-width Gaussian.
        let log_std = clamp_preserving_nan(raw_log_std, self.log_std_min, self.log_std_max);
        (mean, log_std)
    }

    /// Squashed policy mean (deterministic action):
    /// `$\text{scale} \cdot \tanh(\mu) + \text{bias}$`.
    ///
    /// Runs only the shared trunk and mean head — skips `log_std` and its clamp.
    #[must_use]
    pub fn mean_action(&self, obs: Tensor<2>) -> Tensor<2> {
        let h = self.features(obs);
        let mean = self.mean.forward(h);
        tanh(mean)
            .mul_scalar(self.action_scale)
            .add_scalar(self.action_bias)
    }

    /// Scale multiplier applied after tanh.
    #[must_use]
    pub fn action_scale(&self) -> f32 {
        self.action_scale
    }

    /// Bias added after `$\text{scale} \cdot \tanh(z)$`.
    #[must_use]
    pub fn action_bias(&self) -> f32 {
        self.action_bias
    }

    /// Clamp lower bound applied to `$\log \sigma$`.
    #[must_use]
    pub fn log_std_min(&self) -> f32 {
        self.log_std_min
    }

    /// Clamp upper bound applied to `$\log \sigma$`.
    #[must_use]
    pub fn log_std_max(&self) -> f32 {
        self.log_std_max
    }
}

/// Shared reparameterized-sample math for the squashed-Gaussian policy.
///
/// Given pre-computed `$(\mu, \log \sigma)$` tensors of shape `(batch, action_dim)`
/// and a noise tensor `$\epsilon$` of the same shape, computes:
///
/// ```math
/// \begin{aligned}
/// z &= \mu + \exp(\log \sigma) \cdot \varepsilon &&\text{(reparameterization)} \\
/// \log \pi(z) &= \log \mathcal{N}(z \mid \mu, \sigma^2) - \log|\det J_{\tanh}| &&\text{(Jacobian-corrected)} \\
/// a &= \text{action\_scale} \cdot \tanh(z) + \text{action\_bias} &&\text{(squashed action)}
/// \end{aligned}
/// ```
///
/// The Jacobian term `$\log(1 - \tanh^2(z))$` is evaluated as
/// `$2 \cdot (\ln 2 - z - \text{softplus}(-2z))$` for numerical stability near saturation.
/// The `log|action_scale|` contribution is subtracted once per action
/// dimension to account for the scale of the squashed sample.
///
/// Returns `(action, log_prob)` where `action` has shape `(batch, action_dim)`
/// and `log_prob` has shape `(batch,)`.
// Divisor/normalizer derived from a count -- batch size, minibatch count,
// history length, iteration number. All are bounded by configured sizes far
// below f32's 2^24 (f64's 2^53) exact-integer limit.
#[allow(clippy::cast_precision_loss)]
fn squashed_sample_log_prob(
    mean: Tensor<2>,
    log_std: Tensor<2>,
    eps: Tensor<2>,
    action_scale: f32,
    action_bias: f32,
) -> (Tensor<2>, Tensor<1>) {
    let action_dim = mean.dims()[1];
    // `$z = \mu + \sigma\epsilon$`
    let std = log_std.clone().exp();
    let eps_sq = eps.clone() * eps.clone();
    let z = mean + std * eps;

    // `$\log \mathcal{N}(z \mid \mu, \sigma^2)$` per dim, summed across action dim.
    // By reparameterization `$(z - \mu)/\sigma \equiv \epsilon$` identically (zero
    // pathwise derivative w.r.t. `$\mu$` and `$\log \sigma$`), so using `$\epsilon^2$`
    // directly is gradient-identical while avoiding an extra `exp` and division by `$\sigma$`.
    let log_2pi = (2.0_f32 * std::f32::consts::PI).ln();
    let per_dim_gauss: Tensor<2> = eps_sq.mul_scalar(-0.5) - log_std - log_2pi * 0.5;

    // Tanh Jacobian per dim: `$\log(1 - \tanh^2(z)) = 2(\ln 2 - z - \mathrm{softplus}(-2z))$`
    // Additionally, `$\text{action} = \text{scale} \cdot \tanh(z) + \text{bias}$` introduces a
    // `$\log\lvert\text{scale}\rvert$` term per action dim (the `+bias` shift has unit Jacobian).
    let ln_2 = std::f32::consts::LN_2;
    let neg_two_z = z.clone().mul_scalar(-2.0);
    let sp = softplus(neg_two_z, 1.0);
    let per_dim_jac: Tensor<2> = (z.clone().neg() - sp + ln_2).mul_scalar(2.0);

    let per_dim = per_dim_gauss - per_dim_jac;
    let log_prob_z = per_dim.sum_dim(1).squeeze_dim::<1>(1);
    let log_scale_abs = action_scale.abs().ln();
    let log_prob = log_prob_z.sub_scalar(log_scale_abs * action_dim as f32);

    let action = tanh(z).mul_scalar(action_scale).add_scalar(action_bias);
    (action, log_prob)
}

impl SquashedGaussianPolicy<2> for SquashedGaussianPolicyHead {
    fn action_dim(&self) -> usize {
        self.action_dim
    }

    fn forward_sample(&self, obs: Tensor<2>, eps: Tensor<2>) -> SampleOutput {
        let (mean, log_std) = self.mean_and_log_std(obs);
        let (action, log_prob) =
            squashed_sample_log_prob(mean, log_std, eps, self.action_scale, self.action_bias);
        SampleOutput { action, log_prob }
    }

    fn deterministic_action(&self, obs: Tensor<2>) -> Tensor<2> {
        self.mean_action(obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::sac::sac_agent::sample_noise;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// A config template with valid values; individual tests perturb one field.
    fn valid_cfg() -> SquashedGaussianPolicyHeadConfig {
        SquashedGaussianPolicyHeadConfig {
            obs_dim: 4,
            hidden: 64,
            action_dim: 2,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 1.0,
            action_bias: 0.0,
        }
    }

    #[test]
    fn test_sac_policy_representative_head_config_is_valid() {
        assert!(valid_cfg().validate().is_ok());
    }

    /// The inverted-bounds case this fix targeted is no longer a *config*
    /// error, because it is no longer a constructible config: `Bounds` rejects
    /// `lo > hi` at its own boundary, so the head cannot be reached at all.
    ///
    /// This is the replacement for the ordering check `validate()` used to
    /// carry. It is asserted here rather than left to `rlevo-core`'s own tests
    /// because the *reason* the check was deleted from `validate()` is that
    /// this rejection subsumes it — if `Bounds` ever started accepting an
    /// inverted range, SAC would silently lose the guard entirely.
    #[test]
    fn test_sac_policy_inverted_log_std_bounds_are_unrepresentable() {
        assert!(
            Bounds::try_new(5.0, -5.0).is_err(),
            "an inverted log_std range must not be constructible"
        );
        assert!(Bounds::try_new(-5.0, 2.0).is_ok());
    }

    /// `Bounds` permits the degenerate `lo == hi` (clamping to a constant is well-defined), but SAC
    /// does not: a zero-width range saturates the clamp for every observation, pinning `$\sigma$`
    /// to a constant and flattening the entropy term the temperature is tuned against. The old
    /// strict-`<` `config::ordered` rejected this as a side effect; the explicit
    /// `config::nondegenerate_bounds` check preserves it.
    #[test]
    fn test_sac_policy_validate_rejects_equal_log_std_bounds() {
        let cfg = SquashedGaussianPolicyHeadConfig {
            log_std: Bounds::new(1.0, 1.0),
            ..valid_cfg()
        };
        let err = cfg.validate().unwrap_err();
        assert_eq!(err.field, "log_std");
        assert_eq!(err.kind, ConstraintKind::DegenerateInterval { value: 1.0 });
    }

    /// The degenerate range must be rejected at the *construction* path too,
    /// not merely by a `validate()` call a caller might never make — closing
    /// that bypass is what `try_init` exists to do.
    #[test]
    fn test_sac_policy_try_init_rejects_equal_log_std_bounds() {
        let device = Device::flex();
        let cfg = SquashedGaussianPolicyHeadConfig {
            log_std: Bounds::new(1.0, 1.0),
            ..valid_cfg()
        };
        let err = cfg.try_init(&device).unwrap_err();
        assert_eq!(err.config, "SquashedGaussianPolicyHeadConfig");
        assert_eq!(err.field, "log_std");
        assert_eq!(err.kind, ConstraintKind::DegenerateInterval { value: 1.0 });
    }

    /// The whole point of `try_init` is that the validation that already
    /// existed must now be *reachable* from the construction path.
    ///
    /// `obs_dim: 0` is the case that survives the `Bounds` migration — a
    /// zero-width `LinearConfig::new(0, hidden)` builds silently, so without
    /// this check the defect merely changes shape rather than going away.
    #[test]
    fn test_sac_policy_try_init_rejects_zero_obs_dim() {
        let device = Device::flex();
        let cfg = SquashedGaussianPolicyHeadConfig {
            obs_dim: 0,
            ..valid_cfg()
        };
        let err = cfg.try_init(&device).unwrap_err();
        assert_eq!(err.config, "SquashedGaussianPolicyHeadConfig");
        assert_eq!(err.field, "obs_dim");
        assert_eq!(err.kind, ConstraintKind::Zero);
    }

    /// Every remaining `validate()` invariant must be reachable through
    /// `try_init`, not just the first one.
    #[test]
    fn test_sac_policy_try_init_rejects_every_invalid_field() {
        let device = Device::flex();
        let cases: [(SquashedGaussianPolicyHeadConfig, &str); 4] = [
            (
                SquashedGaussianPolicyHeadConfig {
                    obs_dim: 0,
                    ..valid_cfg()
                },
                "obs_dim",
            ),
            (
                SquashedGaussianPolicyHeadConfig {
                    hidden: 0,
                    ..valid_cfg()
                },
                "hidden",
            ),
            (
                SquashedGaussianPolicyHeadConfig {
                    action_dim: 0,
                    ..valid_cfg()
                },
                "action_dim",
            ),
            (
                SquashedGaussianPolicyHeadConfig {
                    action_scale: 0.0,
                    ..valid_cfg()
                },
                "action_scale",
            ),
        ];
        for (cfg, field) in cases {
            let err = cfg
                .try_init(&device)
                .expect_err("invalid config must not build a head");
            assert_eq!(err.field, field);
        }
    }

    /// A valid config still builds, and the bounds land on the head in order.
    #[test]
    fn test_sac_policy_try_init_accepts_a_valid_config_and_carries_the_bounds() {
        let device = Device::flex();
        let head: SquashedGaussianPolicyHead =
            valid_cfg().try_init(&device).expect("valid head config");
        assert!((head.log_std_min() - (-5.0)).abs() < f32::EPSILON);
        assert!((head.log_std_max() - 2.0).abs() < f32::EPSILON);
        assert!(
            head.log_std_min() <= head.log_std_max(),
            "the head's clamp bounds must be ordered"
        );
    }

    /// Pin `$\mu$`=0, `log_std=0`, `$\epsilon=0.5$` (so `$z=0.5$`, `$\sigma=1$`) with scale=1,
    /// bias=0. Hand-rolled reference:
    ///   `$\log N(0.5\mid 0,1) = -0.5\log(2\pi) - 0.5 \cdot 0.25$`
    ///   `$-\log\lvert 1 - \tanh^2(0.5)\rvert$` (two terms since `action_dim=2` and we feed the
    ///   same values twice → just double the single-dim result).
    #[test]
    fn test_sac_policy_squashed_gaussian_logprob_matches_hand_roll_at_pinned_inputs() {
        let device = Device::flex();
        let mean = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32, 0.0], vec![1, 2]), &device);
        let log_std =
            Tensor::<2>::from_data(TensorData::new(vec![0.0_f32, 0.0], vec![1, 2]), &device);
        let eps = Tensor::<2>::from_data(TensorData::new(vec![0.5_f32, 0.5], vec![1, 2]), &device);
        let (action, log_prob) = squashed_sample_log_prob(mean, log_std, eps, 1.0, 0.0);

        let z = 0.5_f32;
        let gauss_per_dim = -0.5 * (2.0_f32 * std::f32::consts::PI).ln() - 0.5 * z * z;
        let jac_per_dim = (1.0_f32 - z.tanh().powi(2)).ln();
        let expected = 2.0 * (gauss_per_dim - jac_per_dim);
        let got = log_prob.into_scalar::<f32>();
        assert!(
            (got - expected).abs() < 1e-4,
            "expected {expected}, got {got}"
        );

        // Sanity-check the squashed action equals tanh(z) in both dims.
        let a = action.into_data().convert::<f32>();
        let slice = a.as_slice::<f32>().unwrap();
        let expected_a = z.tanh();
        assert!((slice[0] - expected_a).abs() < 1e-6);
        assert!((slice[1] - expected_a).abs() < 1e-6);
    }

    /// Evaluating `deterministic_action` yields `$\text{scale} \cdot \tanh(\mu) + \text{bias}$` and
    /// ignores any `$\epsilon$` / `log_std` contribution.
    #[test]
    fn test_sac_policy_deterministic_action_applies_scale_and_bias() {
        let device = Device::flex();
        let cfg = SquashedGaussianPolicyHeadConfig {
            obs_dim: 1,
            hidden: 2,
            action_dim: 1,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 2.0,
            action_bias: 0.5,
        };
        let head: SquashedGaussianPolicyHead = cfg.try_init(&device).expect("valid head config");
        let obs = Tensor::<2>::from_data(TensorData::new(vec![0.1_f32], vec![1, 1]), &device);
        let det = head.deterministic_action(obs.clone());
        let (mean, _) = head.mean_and_log_std(obs);
        let expected = tanh(mean).mul_scalar(2.0).add_scalar(0.5);
        let a = det.into_data().convert::<f32>();
        let b = expected.into_data().convert::<f32>();
        assert!((a.as_slice::<f32>().unwrap()[0] - b.as_slice::<f32>().unwrap()[0]).abs() < 1e-6);
    }

    /// Two calls with the same `$\epsilon$` produce identical samples and log-probs.
    #[test]
    fn test_sac_policy_forward_sample_is_deterministic_under_same_eps() {
        let device = Device::flex();
        let cfg = SquashedGaussianPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            action_dim: 1,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 1.0,
            action_bias: 0.0,
        };
        let head: SquashedGaussianPolicyHead = cfg.try_init(&device).expect("valid head config");
        let obs = Tensor::<2>::from_data(TensorData::new(vec![0.2_f32, -0.3], vec![1, 2]), &device);
        let mut rng = StdRng::seed_from_u64(9);
        let eps1: Tensor<2> = sample_noise(1, 1, &device, &mut rng);
        let eps2 = eps1.clone();
        let o1 = head.forward_sample(obs.clone(), eps1);
        let o2 = head.forward_sample(obs, eps2);
        let a1 = o1.action.into_scalar::<f32>();
        let a2 = o2.action.into_scalar::<f32>();
        let lp1 = o1.log_prob.into_scalar::<f32>();
        let lp2 = o2.log_prob.into_scalar::<f32>();
        assert!((a1 - a2).abs() < 1e-6);
        assert!((lp1 - lp2).abs() < 1e-6);
    }

    /// `validate` and `try_init` must reject `log_std` bounds where `exp`
    /// leaves `f32`'s normal range (`< -87.0`) or overflows (`> 88.0`) and
    /// accept the exact inclusive boundary values (#1053).
    #[test]
    fn test_sac_policy_log_std_floor_and_ceiling_boundaries() {
        let device = Device::flex();
        for (bounds, label) in [
            (Bounds::new(-120.0, -110.0), "reproducer below floor"),
            (Bounds::new(-87.01, 2.0), "just below MIN_LOG_STD_FLOOR"),
            (Bounds::new(-5.0, 88.01), "just above MAX_LOG_STD_CEILING"),
        ] {
            let cfg = SquashedGaussianPolicyHeadConfig {
                log_std: bounds,
                ..valid_cfg()
            };
            let Err(err) = cfg.try_init(&device) else {
                panic!("{label} must be rejected");
            };
            assert_eq!(err.field, "log_std", "{label} error must name log_std");
            assert!(
                matches!(err.kind, ConstraintKind::Custom(_)),
                "{label} error must be ConstraintKind::Custom, got {:?}",
                err.kind
            );
        }

        for (bounds, label) in [
            (Bounds::new(MIN_LOG_STD_FLOOR, 2.0), "exact floor"),
            (Bounds::new(-5.0, MAX_LOG_STD_CEILING), "exact ceiling"),
            (
                Bounds::new(MIN_LOG_STD_FLOOR, MAX_LOG_STD_CEILING),
                "full valid span",
            ),
        ] {
            let cfg = SquashedGaussianPolicyHeadConfig {
                log_std: bounds,
                ..valid_cfg()
            };
            assert!(
                cfg.try_init(&device).is_ok(),
                "{label} must be accepted by try_init"
            );
        }
    }

    /// Non-unit `action_scale` must subtract `action_dim * ln(|action_scale|)`
    /// from `log_prob`, and `action_bias` must shift `action` without altering
    /// `log_prob` (#459).
    #[test]
    fn test_sac_policy_logprob_non_unit_scale_and_bias_matches_hand_roll() {
        let device = Device::flex();
        let mean_vals = [0.2_f32, -0.4, 0.7];
        let log_std_vals = [-0.5_f32, 0.1, 0.3];
        let eps_vals = [0.5_f32, -1.2, 0.8];
        let scale = 2.5_f32;
        let bias = -0.3_f32;

        let mean = Tensor::<2>::from_data(TensorData::new(mean_vals.to_vec(), [1, 3]), &device);
        let log_std =
            Tensor::<2>::from_data(TensorData::new(log_std_vals.to_vec(), [1, 3]), &device);
        let eps = Tensor::<2>::from_data(TensorData::new(eps_vals.to_vec(), [1, 3]), &device);

        let (action, log_prob) =
            squashed_sample_log_prob(mean.clone(), log_std.clone(), eps.clone(), scale, bias);
        let (_, unit_log_prob) = squashed_sample_log_prob(mean, log_std, eps, 1.0, 0.0);

        let log_2pi = (2.0_f32 * std::f32::consts::PI).ln();
        let mut expected_lp = 0.0_f32;
        let mut expected_action = [0.0_f32; 3];
        for i in 0..3 {
            let z = mean_vals[i] + log_std_vals[i].exp() * eps_vals[i];
            let gauss = -0.5 * eps_vals[i] * eps_vals[i] - log_std_vals[i] - 0.5 * log_2pi;
            let jac = (1.0 - z.tanh().powi(2)).ln();
            expected_lp += gauss - jac;
            expected_action[i] = scale * z.tanh() + bias;
        }
        expected_lp -= 3.0 * scale.abs().ln();

        let got_lp = log_prob.into_scalar::<f32>();
        let got_unit_lp = unit_log_prob.into_scalar::<f32>();
        assert!(
            (got_lp - expected_lp).abs() < 1e-4,
            "scaled log_prob {got_lp} must match hand-rolled {expected_lp}"
        );
        assert!(
            ((got_unit_lp - got_lp) - 3.0 * scale.ln()).abs() < 1e-4,
            "scale Jacobian delta must equal action_dim * ln(scale)"
        );

        let act_data = action.into_data().convert::<f32>();
        let act_slice = act_data.as_slice::<f32>().expect("f32 action");
        for i in 0..3 {
            assert!(
                (act_slice[i] - expected_action[i]).abs() < 1e-5,
                "action[{i}] {} must match {}",
                act_slice[i],
                expected_action[i]
            );
        }
    }

    /// `forward_sample` must propagate finite, non-zero gradients into all four
    /// linear layers, and the direct `eps^2` log-prob (#456) must match the
    /// `(z - mean) / exp(log_std)` reference in both value and gradients (#459).
    #[test]
    fn test_sac_policy_forward_sample_backward_grads_and_eps_sq_parity() {
        let device = Device::flex().autodiff();
        let cfg = SquashedGaussianPolicyHeadConfig {
            obs_dim: 4,
            hidden: 8,
            action_dim: 2,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 2.0,
            action_bias: -0.25,
        };
        let head = cfg.try_init(&device).expect("valid head config");
        let obs = Tensor::<2>::from_data(
            TensorData::new(vec![0.4_f32, -0.3, 0.7, -0.2, -0.5, 0.6, 0.1, 0.8], [2, 4]),
            &device,
        );
        let eps = Tensor::<2>::from_data(
            TensorData::new(vec![0.5_f32, -0.7, 1.1, -0.2], [2, 2]),
            &device,
        );

        let out = head.forward_sample(obs.clone(), eps.clone());
        let loss = out.action.sum() + out.log_prob.clone().sum();
        let grads = loss.backward();
        for (name, param) in [
            ("fc1.weight", &head.fc1.weight),
            ("fc2.weight", &head.fc2.weight),
            ("mean.weight", &head.mean.weight),
            ("log_std.weight", &head.log_std.weight),
        ] {
            let g = param
                .grad(&grads)
                .unwrap_or_else(|| panic!("{name} must receive a gradient"))
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 grad");
            assert!(
                g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 0.0),
                "{name} gradient must be finite and non-zero"
            );
        }

        // Verify direct `eps^2` matches `(z - mean) / exp(log_std)` in both
        // log_prob value and parameter gradients.
        let (mean, log_std) = head.mean_and_log_std(obs);
        let std = log_std.clone().exp();
        let z = mean.clone() + std * eps;
        let diff = z.clone() - mean;
        let scaled = diff / log_std.clone().exp();
        let log_2pi = (2.0_f32 * std::f32::consts::PI).ln();
        let per_dim_gauss = (scaled.clone() * scaled).mul_scalar(-0.5) - log_std - log_2pi * 0.5;
        let sp = softplus(z.clone().mul_scalar(-2.0), 1.0);
        let per_dim_jac = (z.clone().neg() - sp + std::f32::consts::LN_2).mul_scalar(2.0);
        let ref_lp = (per_dim_gauss - per_dim_jac)
            .sum_dim(1)
            .squeeze_dim::<1>(1)
            .sub_scalar(2.0_f32.ln() * 2.0);
        let ref_action = tanh(z).mul_scalar(2.0).add_scalar(-0.25);

        let lp_got = out
            .log_prob
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        let lp_ref = ref_lp
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        for (i, (a, b)) in lp_got.iter().zip(&lp_ref).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "log_prob[{i}] direct={a} vs restandardized={b}"
            );
        }

        let ref_grads = (ref_action.sum() + ref_lp.sum()).backward();
        for (name, param) in [
            ("mean.weight", &head.mean.weight),
            ("log_std.weight", &head.log_std.weight),
        ] {
            let g_got = param
                .grad(&grads)
                .expect("direct grad")
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32");
            let g_ref = param
                .grad(&ref_grads)
                .expect("ref grad")
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32");
            for (i, (a, b)) in g_got.iter().zip(&g_ref).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "{name}[{i}] grad mismatch: direct={a} vs ref={b}"
                );
            }
        }
    }

    /// `mean_action` must bypass `log_std` completely — neither feeding
    /// gradients into `log_std` nor reading its weights (#457).
    #[test]
    fn test_sac_policy_mean_action_skips_log_std_head() {
        let device = Device::flex().autodiff();
        let head = valid_cfg().try_init(&device).expect("valid head config");
        let obs = Tensor::<2>::from_data(
            TensorData::new(vec![0.1_f32, -0.2, 0.3, 0.4], [1, 4]),
            &device,
        );

        let action = head.mean_action(obs);
        let grads = action.sum().backward();
        assert!(
            head.mean.weight.grad(&grads).is_some(),
            "mean_action must depend on mean head"
        );
        assert!(
            head.log_std.weight.grad(&grads).is_none(),
            "mean_action must not touch log_std head"
        );
    }

    /// Empty minibatches (`batch == 0`) must yield empty `(0, action_dim)` and
    /// `(0,)` tensors without panicking (#454).
    #[test]
    fn test_sac_policy_empty_batch_preserves_zero_batch_shapes() {
        let device = Device::flex();
        let head = valid_cfg().try_init(&device).expect("valid head config");
        let obs = Tensor::<2>::from_data(TensorData::new(Vec::<f32>::new(), [0, 4]), &device);
        let eps = Tensor::<2>::from_data(TensorData::new(Vec::<f32>::new(), [0, 2]), &device);

        let sampled = head.forward_sample(obs.clone(), eps);
        assert_eq!(
            sampled.action.dims(),
            [0, 2],
            "empty batch forward_sample action shape must be [0, action_dim]"
        );
        assert_eq!(
            sampled.log_prob.dims(),
            [0],
            "empty batch forward_sample log_prob shape must be [0]"
        );

        let det = head.deterministic_action(obs);
        assert_eq!(
            det.dims(),
            [0, 2],
            "empty batch deterministic_action shape must be [0, action_dim]"
        );
    }

    /// Tanh saturation (`log_std` pinned at `log_std_max`/`log_std_min` with
    /// large `|eps|`) and a seeded grid over `(mu, log_std, eps)` must keep
    /// `log_prob` finite and `action` inside `[bias - scale, bias + scale]`
    /// (#454, #459).
    #[test]
    fn test_sac_policy_saturation_and_seeded_grid_stay_finite_and_in_range() {
        use rand::RngExt;

        let device = Device::flex();
        let scale = 2.5_f32;
        let bias = -0.5_f32;
        let lo = bias - scale.abs();
        let hi = bias + scale.abs();

        // 1. Saturated corners: log_std at bounds + extreme |eps|.
        let mut mu_v = Vec::new();
        let mut ls_v = Vec::new();
        let mut eps_v = Vec::new();
        for &m in &[-10.0_f32, 0.0, 10.0] {
            for &ls in &[-20.0_f32, 2.0] {
                for &e in &[-50.0_f32, -10.0, 0.0, 10.0, 50.0] {
                    mu_v.push(m);
                    ls_v.push(ls);
                    eps_v.push(e);
                }
            }
        }
        let n = mu_v.len();
        let (action, log_prob) = squashed_sample_log_prob(
            Tensor::<2>::from_data(TensorData::new(mu_v, [n, 1]), &device),
            Tensor::<2>::from_data(TensorData::new(ls_v, [n, 1]), &device),
            Tensor::<2>::from_data(TensorData::new(eps_v, [n, 1]), &device),
            scale,
            bias,
        );
        let lp_vec = log_prob
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        let act_vec = action
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        assert!(
            lp_vec.iter().all(|v| v.is_finite()),
            "saturated log_prob must stay finite across all corners: {lp_vec:?}"
        );
        assert!(
            act_vec
                .iter()
                .all(|&a| a.is_finite() && (lo - 1e-5..=hi + 1e-5).contains(&a)),
            "saturated actions must stay in [{lo}, {hi}]"
        );

        // 2. Seeded 64-row grid over (mu, log_std, eps ~ N(0, 1)).
        let mut rng = StdRng::seed_from_u64(314);
        let rows = 64;
        let cols = 3;
        let mean_grid: Vec<f32> = (0..rows * cols)
            .map(|_| rng.random_range(-5.0_f32..=5.0))
            .collect();
        let ls_grid: Vec<f32> = (0..rows * cols)
            .map(|_| rng.random_range(-20.0_f32..=2.0))
            .collect();
        let eps_grid = sample_noise(rows, cols, &device, &mut rng);
        let (grid_act, grid_lp) = squashed_sample_log_prob(
            Tensor::<2>::from_data(TensorData::new(mean_grid, [rows, cols]), &device),
            Tensor::<2>::from_data(TensorData::new(ls_grid, [rows, cols]), &device),
            eps_grid,
            scale,
            bias,
        );
        let grid_lp_vec = grid_lp
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        let grid_act_vec = grid_act
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32");
        assert!(
            grid_lp_vec.iter().all(|v| v.is_finite()),
            "seeded grid log_prob must stay finite"
        );
        assert!(
            grid_act_vec
                .iter()
                .all(|&a| a.is_finite() && (lo - 1e-5..=hi + 1e-5).contains(&a)),
            "seeded grid actions must stay inside [{lo}, {hi}]"
        );
    }
}
