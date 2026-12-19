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
use rlevo_core::config::{self, ConfigError, Validate};

use crate::algorithms::sac::sac_model::{SampleOutput, SquashedGaussianPolicy};
use crate::algorithms::shared::clamp_preserving_nan;

/// Construction-time knobs for [`SquashedGaussianPolicyHead`].
#[derive(Debug, Clone)]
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
    pub log_std: Bounds,
    /// Multiplier applied to `tanh(z)` before the env sees the action.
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
    /// `action_dim`, a degenerate (zero-width) `log_std` range, or a
    /// non-positive `action_scale`.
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
    #[must_use]
    pub fn mean_action(&self, obs: Tensor<2>) -> Tensor<2> {
        let (mean, _) = self.mean_and_log_std(obs);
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
    let z = mean.clone() + std * eps;

    // log N(z | `$\mu$`, `$\sigma$`) per dim, summed across action dim.
    let diff = z.clone() - mean;
    let scaled = diff / log_std.clone().exp();
    let scaled_sq = scaled.clone() * scaled;
    let log_2pi = (2.0_f32 * std::f32::consts::PI).ln();
    let per_dim_gauss: Tensor<2> = scaled_sq.mul_scalar(-0.5) - log_std - log_2pi * 0.5;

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

/// Draws `$\text{rows} \times \text{cols}$` iid standard-normal samples on CPU and stacks them into
/// a `(rows, cols)` tensor on `device`. Callers own the RNG so the sampled noise stays reproducible
/// under a seeded `rand::Rng`.
// `rand`'s standard-normal sampler yields f64; the tensor being filled is f32.
// Narrowing to the tensor's own dtype is the intent, and the sample is finite
// by construction.
#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn standard_normal_tensor(
    rows: usize,
    cols: usize,
    device: &Device,
    rng: &mut (impl rand::Rng + ?Sized),
) -> Tensor<2> {
    use rand_distr::{Distribution, StandardNormal};
    let mut data: Vec<f32> = Vec::with_capacity(rows * cols);
    let normal = StandardNormal;
    for _ in 0..(rows * cols) {
        let x: f64 = normal.sample(rng);
        data.push(x as f32);
    }
    Tensor::from_data(TensorData::new(data, vec![rows, cols]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::config::ConstraintKind;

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
        let eps1: Tensor<2> = standard_normal_tensor(1, 1, &device, &mut rng);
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
}
