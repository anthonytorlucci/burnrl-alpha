//! Stateless loss functions and diagnostics used by the PPO update step.
//!
//! Every function takes tensors in, returns either a loss tensor (for the
//! three loss variants) or a scalar diagnostic (for `approx_kl`,
//! `clip_fraction`). Nothing here depends on `PpoAgent`; each is independently
//! unit-testable.
//!
//! # References
//! - Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.
//! - Huang et al. (2022), *The 37 Implementation Details of PPO*.

use burn::tensor::Tensor;

/// Added to the standard deviation [`normalize_advantages`] divides by.
const ADVANTAGE_STD_FLOOR: f32 = 1e-8;

/// The factor on both value losses: half the mean squared error.
const VALUE_LOSS_SCALE: f32 = 0.5;

/// Two inputs to a PPO loss or diagnostic differ in length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{left} has {left_len} entries and {right} has {right_len}")]
pub struct LengthMismatch {
    /// The first input's name.
    pub left: &'static str,
    /// Its number of entries.
    pub left_len: usize,
    /// The second input's name.
    pub right: &'static str,
    /// Its number of entries.
    pub right_len: usize,
}

impl LengthMismatch {
    /// `Ok` when the two lengths are equal.
    pub(crate) fn check(
        left: &'static str,
        left_len: usize,
        right: &'static str,
        right_len: usize,
    ) -> Result<(), Self> {
        if left_len == right_len {
            Ok(())
        } else {
            Err(Self {
                left,
                left_len,
                right,
                right_len,
            })
        }
    }
}

/// `Ok` when `a` and `b` hold one entry per batch row each.
///
/// Burn broadcasts a length-1 tensor against any other, so a pair of
/// mismatched inputs can yield a finite loss rather than an error.
fn same_len(
    a: &Tensor<1>,
    a_name: &'static str,
    b: &Tensor<1>,
    b_name: &'static str,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(a_name, a.dims()[0], b_name, b.dims()[0])
}

/// The clipped surrogate policy objective.
///
/// `$\text{ratio} = \exp(\text{new\_log\_probs} - \text{old\_log\_probs})$`. The loss returned is
/// `$-\text{mean}(\min(\text{ratio} \cdot A, \text{clip}(\text{ratio}, 1-\epsilon, 1+\epsilon) \cdot A))$` — negative because
/// downstream code minimises. Shapes: all three inputs are `(batch,)`.
///
/// The log-ratio is not clamped before `exp` (ADR 0056). A ratio that
/// overflows gives `+inf` for a negative advantage and the clipped term for a
/// positive one; a `NaN` log-probability or advantage gives `NaN`, and so does
/// an empty batch. The caller's finite-loss guard skips the step in each
/// non-finite case.
///
/// # Arguments
///
/// - `new_log_probs`, `old_log_probs`, `advantages` — rank-1 tensors of equal
///   length `(batch,)`.
/// - `clip_coef` — positive clipping epsilon (typically in `(0, 1)`). Values
///   at or above `1.0` leave the lower bound open because a probability ratio
///   is never negative.
///
/// # Errors
///
/// [`LengthMismatch`] if the three inputs do not have the same length.
pub fn clipped_surrogate_loss(
    new_log_probs: Tensor<1>,
    old_log_probs: Tensor<1>,
    advantages: Tensor<1>,
    clip_coef: f32,
) -> Result<Tensor<1>, LengthMismatch> {
    same_len(
        &new_log_probs,
        "new_log_probs",
        &old_log_probs,
        "old_log_probs",
    )?;
    same_len(&new_log_probs, "new_log_probs", &advantages, "advantages")?;
    let log_ratio = new_log_probs - old_log_probs;
    let ratio = log_ratio.exp();
    let surrogate1 = ratio.clone() * advantages.clone();
    let surrogate2 = ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef) * advantages;
    // elementwise min, then -mean
    let pointwise_min = min_elem(surrogate1, surrogate2);
    Ok(pointwise_min.mean().neg())
}

/// Clipped value-function loss.
///
/// `$\text{v\_loss\_clipped} = \max((\text{clip}(v, v_{old} \pm \epsilon) - R)^2, (v - R)^2)$`,
/// mean `$\times 0.5$`. Follows `CleanRL`'s clipped-value variant (an ablation-selected detail in
/// Huang et al., section 5). The clip is in the value's own units, so
/// `clip_coef` above one is an ordinary setting here.
///
/// # Errors
///
/// [`LengthMismatch`] if the three inputs do not have the same length.
pub fn clipped_value_loss(
    new_values: Tensor<1>,
    old_values: Tensor<1>,
    returns: Tensor<1>,
    clip_coef: f32,
) -> Result<Tensor<1>, LengthMismatch> {
    same_len(&new_values, "new_values", &old_values, "old_values")?;
    same_len(&new_values, "new_values", &returns, "returns")?;
    let v_unclipped = new_values.clone() - returns.clone();
    let v_unclipped_sq = v_unclipped.clone() * v_unclipped;

    let delta = new_values - old_values.clone();
    let clipped = old_values + delta.clamp(-clip_coef, clip_coef);
    let v_clipped = clipped - returns;
    let v_clipped_sq = v_clipped.clone() * v_clipped;

    let pointwise_max = max_elem(v_unclipped_sq, v_clipped_sq);
    Ok(pointwise_max.mean().mul_scalar(VALUE_LOSS_SCALE))
}

/// Unclipped value-function loss `$0.5 \cdot \text{mean}((v - R)^2)$`.
///
/// # Errors
///
/// [`LengthMismatch`] if the two inputs do not have the same length.
pub fn unclipped_value_loss(
    new_values: Tensor<1>,
    returns: Tensor<1>,
) -> Result<Tensor<1>, LengthMismatch> {
    same_len(&new_values, "new_values", &returns, "returns")?;
    let delta = new_values - returns;
    let sq = delta.clone() * delta;
    Ok(sq.mean().mul_scalar(VALUE_LOSS_SCALE))
}

/// Standardise advantages to zero mean and unit variance batch-wise.
///
/// Divides by the standard deviation plus `1e-8`, as `CleanRL` and
/// Stable-Baselines3 do. The deviation is the population one (divisor `$n$`);
/// theirs is the sample one (divisor `$n - 1$`), so these advantages are larger
/// by `$\sqrt{n / (n - 1)}$`, under one percent from 64 rows up.
///
/// A batch of one row normalises to zero, so that minibatch moves the policy
/// by its entropy term alone. Rows that are all equal normalise to zero when
/// their mean is exact in `f32`, and otherwise to whatever the rounding of
/// the mean leaves, which the `1e-8` bounds only for small advantages.
///
/// Consumes and returns the tensor so the caller doesn't need an extra clone.
#[must_use]
pub fn normalize_advantages(advantages: Tensor<1>) -> Tensor<1> {
    let mean = advantages.clone().mean();
    let centered = advantages - mean;
    let var = (centered.clone() * centered.clone()).mean();
    let std = var.sqrt();
    centered / (std + ADVANTAGE_STD_FLOOR)
}

/// Schulman's "k3" approximate KL divergence: `$\text{mean}((r - 1) - \log r)$`.
///
/// Always non-negative (in expectation); used as a sanity-check diagnostic
/// and, when `target_kl` is configured, as an early-stop trigger. An empty
/// batch produces `NaN` via `.mean()`.
///
/// # Errors
///
/// [`LengthMismatch`] if the two inputs do not have the same length.
pub fn approx_kl(
    new_log_probs: Tensor<1>,
    old_log_probs: Tensor<1>,
) -> Result<f32, LengthMismatch> {
    same_len(
        &new_log_probs,
        "new_log_probs",
        &old_log_probs,
        "old_log_probs",
    )?;
    let log_ratio = new_log_probs - old_log_probs;
    let ratio = log_ratio.clone().exp();
    let kl = ratio.sub_scalar(1.0) - log_ratio;
    Ok(kl.mean().into_scalar::<f32>())
}

/// Schulman's "k1" approximate KL:
/// `$\mathrm{mean}(\text{old\_log\_probs} - \text{new\_log\_probs})$`.
///
/// This is the *pre-update* / naive KL estimator `$\text{mean}(-\log r)$`, reported
/// alongside the k3 estimator from [`approx_kl`]. Together they bracket the
/// true KL and help diagnose PPO step size (Huang et al. 2022, detail #12).
/// Unlike k3 it can be negative for a finite sample. An empty batch produces
/// `NaN` via `.mean()`.
///
/// # Errors
///
/// [`LengthMismatch`] if the two inputs do not have the same length.
pub fn old_approx_kl(
    new_log_probs: Tensor<1>,
    old_log_probs: Tensor<1>,
) -> Result<f32, LengthMismatch> {
    same_len(
        &new_log_probs,
        "new_log_probs",
        &old_log_probs,
        "old_log_probs",
    )?;
    let log_ratio = new_log_probs - old_log_probs;
    Ok(log_ratio.neg().mean().into_scalar::<f32>())
}

/// Fraction of return variance explained by the value-network predictions.
///
/// `$ev = 1 - \text{Var}(\text{returns} - \text{values}) / \text{Var}(\text{returns})$`, computed
/// over the whole rollout. `$ev \approx 1$` means the value net tracks returns well; `$ev \approx 0$`
/// means it predicts no better than a constant; negative means worse than one. It is never above
/// one. This is the single most informative value-net health signal.
///
/// # The formula is `CleanRL`'s and Stable-Baselines3's
///
/// Both compute `1 - np.var(y_true - y_pred) / np.var(y_true)`, with the
/// variance of the residual and not its mean square, so a value net with the
/// right shape and a constant offset reads `$ev = 1$`. Curves are comparable
/// with theirs (ADR 0115).
///
/// # Degenerate rollouts
///
/// Returns `0.0` when the returns are all equal, where the references return
/// `NaN`, and `0.0` for an empty rollout or a non-finite result: it never
/// emits `NaN` or `Inf`. The sums are taken in `f64`, in which equal `f32`
/// returns have a variance of exactly zero, so the test for "all equal" is
/// that and no threshold. Returns of any magnitude are measured alike.
///
/// # Errors
///
/// [`LengthMismatch`] if `returns` and `values` differ in length.
// A rollout's length is far below f64's 2^53 exact-integer limit, and the
// result is a ratio of order one that f32 holds to its own precision.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn explained_variance(returns: &[f32], values: &[f32]) -> Result<f32, LengthMismatch> {
    /// Population variance of `xs`, summed in `f64`.
    fn variance(xs: impl Iterator<Item = f64> + Clone, n: f64) -> f64 {
        let mean = xs.clone().sum::<f64>() / n;
        xs.map(|x| (x - mean).powi(2)).sum::<f64>() / n
    }

    LengthMismatch::check("returns", returns.len(), "values", values.len())?;
    if returns.is_empty() {
        return Ok(0.0);
    }
    let n = returns.len() as f64;
    let var_ret = variance(returns.iter().map(|&r| f64::from(r)), n);
    if var_ret <= 0.0 {
        return Ok(0.0);
    }
    let residuals = returns
        .iter()
        .zip(values)
        .map(|(&r, &v)| f64::from(r) - f64::from(v));
    let ev = (1.0 - variance(residuals, n) / var_ret) as f32;
    Ok(if ev.is_finite() { ev } else { 0.0 })
}

/// Fraction of batch entries whose importance ratio was clipped.
///
/// A `NaN` ratio is outside neither bound and is not counted; an empty batch
/// gives `0.0`.
///
/// # Errors
///
/// [`LengthMismatch`] if the two inputs do not have the same length.
// Divisor/normalizer derived from a count -- batch size, minibatch count,
// history length, iteration number. All are bounded by configured sizes far
// below f32's 2^24 (f64's 2^53) exact-integer limit.
#[allow(clippy::cast_precision_loss)]
pub fn clip_fraction(
    new_log_probs: Tensor<1>,
    old_log_probs: Tensor<1>,
    clip_coef: f32,
) -> Result<f32, LengthMismatch> {
    same_len(
        &new_log_probs,
        "new_log_probs",
        &old_log_probs,
        "old_log_probs",
    )?;
    let ratio = (new_log_probs - old_log_probs).exp();
    let batch = ratio.dims()[0] as f32;
    let lo = ratio.clone().lower_elem(1.0 - clip_coef).float();
    let hi = ratio.greater_elem(1.0 + clip_coef).float();
    let clipped = lo + hi;
    let total = clipped.sum().into_scalar::<f32>();
    Ok(total / batch.max(1.0))
}

fn min_elem(a: Tensor<1>, b: Tensor<1>) -> Tensor<1> {
    let mask = a.clone().lower_equal(b.clone());
    a.mask_where(mask.bool_not(), b)
}

fn max_elem(a: Tensor<1>, b: Tensor<1>) -> Tensor<1> {
    let mask = a.clone().greater_equal(b.clone());
    a.mask_where(mask.bool_not(), b)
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
    use burn::tensor::Device;
    use burn::tensor::TensorData;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    // The tests below pass inputs of one length. These call the function of
    // the same name and unwrap it; the tests of unequal lengths call
    // `super::` directly.
    const SAME: &str = "inputs of one length";

    fn clipped_surrogate_loss(n: Tensor<1>, o: Tensor<1>, a: Tensor<1>, clip: f32) -> Tensor<1> {
        super::clipped_surrogate_loss(n, o, a, clip).expect(SAME)
    }

    fn clipped_value_loss(n: Tensor<1>, o: Tensor<1>, r: Tensor<1>, clip: f32) -> Tensor<1> {
        super::clipped_value_loss(n, o, r, clip).expect(SAME)
    }

    fn unclipped_value_loss(n: Tensor<1>, r: Tensor<1>) -> Tensor<1> {
        super::unclipped_value_loss(n, r).expect(SAME)
    }

    fn approx_kl(n: Tensor<1>, o: Tensor<1>) -> f32 {
        super::approx_kl(n, o).expect(SAME)
    }

    fn old_approx_kl(n: Tensor<1>, o: Tensor<1>) -> f32 {
        super::old_approx_kl(n, o).expect(SAME)
    }

    fn clip_fraction(n: Tensor<1>, o: Tensor<1>, clip: f32) -> f32 {
        super::clip_fraction(n, o, clip).expect(SAME)
    }

    fn explained_variance(returns: &[f32], values: &[f32]) -> f32 {
        super::explained_variance(returns, values).expect(SAME)
    }

    fn host(t: Tensor<1>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 read")
    }

    fn t1(data: &[f32]) -> Tensor<1> {
        let device = Device::flex();
        Tensor::<1>::from_data(TensorData::new(data.to_vec(), vec![data.len()]), &device)
    }

    #[test]
    fn test_ppo_losses_clipped_obj_hand_rolled() {
        // ratio = [1.5, 0.5], advantages = [1.0, -1.0], clip = 0.2
        // `$\text{new\_lp} - \text{old\_lp}$` `$= \ln(\text{ratio}) \Rightarrow$` use old_lp=0,
        // new_lp=`$\ln(r)$`.
        let new_lp = t1(&[1.5_f32.ln(), 0.5_f32.ln()]);
        let old_lp = t1(&[0.0, 0.0]);
        let advs = t1(&[1.0, -1.0]);
        let loss = clipped_surrogate_loss(new_lp, old_lp, advs, 0.2);
        let v = loss.into_scalar::<f32>();
        // surrogate1 = [1.5, -0.5], surrogate2 = [clamp(1.5,[.8,1.2])=1.2,
        // clamp(0.5,[.8,1.2])`$=0.8]\cdot[-1] = [-0.8]$` surrogate1 paired with surrogate2:
        //   row 0: min(1.5, 1.2) = 1.2
        //   row 1: min(-0.5, -0.8) = -0.8
        // mean = (1.2 + (-0.8)) / 2 = 0.2
        // loss = -0.2
        assert!((v + 0.2).abs() < 1e-5, "expected -0.2, got {v}");
    }

    #[test]
    // Divisor/normalizer derived from a count -- batch size, minibatch count,
    // history length, iteration number. All are bounded by configured sizes far
    // below f32's 2^24 (f64's 2^53) exact-integer limit.
    #[allow(clippy::cast_precision_loss)]
    fn test_ppo_losses_advantage_norm_has_unit_var() {
        let advs = t1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let norm = normalize_advantages(advs);
        let data = norm.into_data();
        let v: Vec<f32> = data.as_slice::<f32>().expect("float").to_vec();
        let mean: f32 = v.iter().sum::<f32>() / v.len() as f32;
        let var: f32 = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
        assert!(mean.abs() < 1e-5, "mean not zero: {mean}");
        assert!((var.sqrt() - 1.0).abs() < 1e-4, "std not 1: {}", var.sqrt());
    }

    #[test]
    fn test_ppo_losses_unclipped_value_loss_is_half_mse() {
        let v = t1(&[0.0, 2.0]);
        let r = t1(&[1.0, 0.0]);
        // (v - r) = [-1, 2] → sq = [1, 4] → mean = 2.5 → `$\times 0.5 = 1.25$`
        let loss = unclipped_value_loss(v, r);
        assert!((loss.into_scalar::<f32>() - 1.25).abs() < 1e-5);
    }

    #[test]
    fn test_ppo_losses_clipped_value_loss_limits_update() {
        // old_v = [0], new_v = [10], returns = [0], clip = 0.5 unclipped sq = 100 clipped_v = old +
        // clamp(new - old, `$\pm$`0.5) = 0 + 0.5 = 0.5, sq = 0.25 max(100, 0.25) = 100 → 0.5 * 100
        // = 50 (clipping picks the LARGER of the two squared errors, per CleanRL)
        let new_v = t1(&[10.0]);
        let old_v = t1(&[0.0]);
        let r = t1(&[0.0]);
        let loss = clipped_value_loss(new_v, old_v, r, 0.5);
        assert!((loss.into_scalar::<f32>() - 50.0).abs() < 1e-4);
    }

    #[test]
    fn test_ppo_losses_approx_kl_nonnegative_for_shifted_distribution() {
        let new_lp = t1(&[0.6_f32.ln(), 0.4_f32.ln()]);
        let old_lp = t1(&[0.5_f32.ln(), 0.5_f32.ln()]);
        let kl = approx_kl(new_lp, old_lp);
        assert!(kl > 0.0, "expected non-negative kl, got {kl}");
    }

    #[test]
    fn test_ppo_losses_approx_kl_zero_when_identical() {
        let lp = t1(&[0.1_f32.ln(), 0.9_f32.ln()]);
        let kl = approx_kl(lp.clone(), lp);
        assert!(kl.abs() < 1e-6, "expected 0 kl, got {kl}");
    }

    #[test]
    fn test_ppo_losses_old_approx_kl_is_mean_neg_logratio() {
        // old_lp = 0, new_lp = ln(r) `$\Rightarrow$` old_approx_kl = `$\mathrm{mean}(-\ln r)$`
        let new_lp = t1(&[2.0_f32.ln(), 0.5_f32.ln()]);
        let old_lp = t1(&[0.0, 0.0]);
        let v = old_approx_kl(new_lp, old_lp);
        let expected = (-(2.0_f32.ln()) - 0.5_f32.ln()) / 2.0;
        assert!((v - expected).abs() < 1e-6, "expected {expected}, got {v}");
    }

    #[test]
    fn test_ppo_losses_explained_variance_perfect_fit_is_one() {
        let returns = [1.0, 2.0, 3.0, 4.0];
        let values = [1.0, 2.0, 3.0, 4.0];
        assert!((explained_variance(&returns, &values) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_ppo_losses_explained_variance_mean_predictor_is_zero() {
        // Predicting the constant mean explains none of the variance.
        let returns = [1.0, 2.0, 3.0, 4.0];
        let mean = 2.5;
        let values = [mean; 4];
        assert!(explained_variance(&returns, &values).abs() < 1e-6);
    }

    /// A value net with the right shape and a constant offset explains all
    /// of the variance, as it does for `CleanRL` and Stable-Baselines3, whose
    /// residual term is a variance. The mean square would give `-0.5` here.
    #[test]
    fn test_ppo_losses_explained_variance_ignores_a_constant_offset() {
        let returns = [10.0, 11.0, 12.0];
        let values = [9.0, 10.0, 11.0];
        let ev = explained_variance(&returns, &values);
        assert!((ev - 1.0).abs() < 1e-6, "expected 1, got {ev}");
    }

    /// `1 - np.var(y_true - y_pred) / np.var(y_true)` by hand: the residuals
    /// `[1, -1, 0, 2]` have variance 1.25 and the returns 1.25, so 0.
    /// Halving the residuals gives `1 - 0.3125 / 1.25 = 0.75`.
    #[test]
    fn test_ppo_losses_explained_variance_matches_the_reference_formula() {
        let returns = [1.0, 2.0, 3.0, 4.0];
        assert!(explained_variance(&returns, &[0.0, 3.0, 3.0, 2.0]).abs() < 1e-6);
        let ev = explained_variance(&returns, &[0.5, 2.5, 3.0, 3.0]);
        assert!((ev - 0.75).abs() < 1e-6, "expected 0.75, got {ev}");
    }

    /// Equal returns are degenerate whatever their value and count. Summed
    /// in `f32`, 2048 copies of 123.456 have a variance of 4e-6 from the
    /// rounding of their mean, which is not zero and not below any threshold
    /// that small returns could also pass.
    #[test]
    fn test_ppo_losses_explained_variance_of_equal_returns_is_zero() {
        for n in [3_usize, 7, 13, 100, 1000, 2048] {
            for x in [0.1_f32, 0.3, 1.7, 123.456, 1e-3, -7.7e5] {
                let returns = vec![x; n];
                let values: Vec<f32> = (0..n).map(|i| x + [0.0, 0.01, 0.02][i % 3]).collect();
                assert_eq!(explained_variance(&returns, &values), 0.0, "n={n} x={x}");
            }
        }
    }

    /// Returns a thousand times smaller or larger are explained as well.
    /// An absolute floor on the variance reported small returns as degenerate.
    #[test]
    fn test_ppo_losses_explained_variance_does_not_depend_on_scale() {
        let mut rng = StdRng::seed_from_u64(482);
        for _ in 0..50 {
            let n = rng.random_range(2..40);
            let returns: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
            let values: Vec<f32> = returns
                .iter()
                .map(|r| r + rng.random_range(-0.5..0.5))
                .collect();
            let ev = explained_variance(&returns, &values);
            for scale in [1e-6_f32, 1e-3, 1e3, 1e6] {
                let r: Vec<f32> = returns.iter().map(|x| x * scale).collect();
                let v: Vec<f32> = values.iter().map(|x| x * scale).collect();
                let scaled = explained_variance(&r, &v);
                assert!(
                    (scaled - ev).abs() < 1e-3 * (1.0 + ev.abs()),
                    "scale {scale}: {scaled} against {ev}"
                );
            }
        }
    }

    /// Never above one, for any returns and values, and unchanged by adding
    /// a constant to every value.
    #[test]
    fn test_ppo_losses_explained_variance_is_at_most_one() {
        let mut rng = StdRng::seed_from_u64(483);
        for _ in 0..200 {
            let n = rng.random_range(1..60);
            let returns: Vec<f32> = (0..n).map(|_| rng.random_range(-50.0..50.0)).collect();
            let values: Vec<f32> = (0..n).map(|_| rng.random_range(-50.0..50.0)).collect();
            let ev = explained_variance(&returns, &values);
            assert!(ev.is_finite() && ev <= 1.0, "ev = {ev}");
            let offset: Vec<f32> = values.iter().map(|v| v + 8.0).collect();
            let shifted = explained_variance(&returns, &offset);
            assert!(
                (shifted - ev).abs() < 1e-3 * (1.0 + ev.abs()),
                "offset moved {ev} to {shifted}"
            );
        }
    }

    #[test]
    fn test_ppo_losses_explained_variance_rejects_unequal_lengths() {
        let err =
            super::explained_variance(&[1.0, 2.0, 3.0], &[1.0, 2.0]).expect_err("3 against 2");
        assert_eq!(err.to_string(), "returns has 3 entries and values has 2");
    }

    #[test]
    fn test_ppo_losses_explained_variance_zero_variance_returns_zero_not_nan() {
        let returns = [5.0; 8];
        let values = [3.0; 8];
        let ev = explained_variance(&returns, &values);
        assert!(ev.is_finite(), "ev must be finite, got {ev}");
        assert_eq!(ev, 0.0);
    }

    #[test]
    fn test_ppo_losses_explained_variance_empty_is_zero() {
        assert_eq!(explained_variance(&[], &[]), 0.0);
    }

    #[test]
    fn test_ppo_losses_clip_fraction_counts_both_sides() {
        // ratios [0.5, 1.0, 1.5], clip 0.2 → below 0.8 and above 1.2 → 2/3
        let new_lp = t1(&[0.5_f32.ln(), 1.0_f32.ln(), 1.5_f32.ln()]);
        let old_lp = t1(&[0.0, 0.0, 0.0]);
        let frac = clip_fraction(new_lp, old_lp, 0.2);
        assert!((frac - 2.0 / 3.0).abs() < 1e-5, "expected 2/3, got {frac}");
    }

    /// What the finite-loss guard is shown when a ratio overflows `f32`
    /// (ADR 0056): `+inf` for a negative advantage, and the clipped term for
    /// a positive one, which is the limit of the objective.
    #[test]
    fn test_ppo_losses_clipped_obj_with_an_overflowing_ratio() {
        let loss = |adv: f32| {
            clipped_surrogate_loss(t1(&[200.0]), t1(&[0.0]), t1(&[adv]), 0.2).into_scalar::<f32>()
        };
        assert_eq!(loss(-1.0), f32::INFINITY);
        assert!((loss(2.0) + 2.4).abs() < 1e-5, "got {}", loss(2.0));
    }

    /// A `NaN` log-probability, a `NaN` advantage and an empty batch each
    /// give a `NaN` loss. None is hidden by the `min` with the clipped term.
    #[test]
    fn test_ppo_losses_clipped_obj_does_not_hide_a_nan() {
        let loss = |n: &[f32], o: &[f32], a: &[f32]| {
            clipped_surrogate_loss(t1(n), t1(o), t1(a), 0.2).into_scalar::<f32>()
        };
        for adv in [1.0, -1.0] {
            assert!(loss(&[f32::NAN, 0.0], &[0.0, 0.0], &[adv, 1.0]).is_nan());
            assert!(loss(&[0.0, 0.0], &[f32::NAN, 0.0], &[adv, 1.0]).is_nan());
        }
        assert!(loss(&[0.0, 0.0], &[0.0, 0.0], &[f32::NAN, 1.0]).is_nan());
        assert!(loss(&[], &[], &[]).is_nan());
    }

    /// With `clip_coef` above one the lower bound is below zero and never
    /// binds: ratio 0.01 with a negative advantage is left unclipped, ratio 3
    /// with a positive one is clipped at 2.5.
    #[test]
    fn test_ppo_losses_clipped_obj_window_is_open_below_at_a_wide_clip() {
        let new_lp = t1(&[3.0_f32.ln(), 0.01_f32.ln()]);
        let loss = clipped_surrogate_loss(new_lp, t1(&[0.0, 0.0]), t1(&[1.0, -1.0]), 1.5);
        // min(3, 2.5) = 2.5 and min(-0.01, -0.01) = -0.01; mean 1.245.
        let v = loss.into_scalar::<f32>();
        assert!((v + 1.245).abs() < 1e-5, "got {v}");
    }

    /// A length-1 input would broadcast against the others and give a finite
    /// loss; every loss refuses it, and names the pair that differs.
    #[test]
    fn test_ppo_losses_reject_inputs_of_unequal_length() {
        let two = || t1(&[0.1, 0.2]);
        let one = || t1(&[0.1]);
        let named = |left, right| LengthMismatch {
            left,
            left_len: 2,
            right,
            right_len: 1,
        };
        let lp = named("new_log_probs", "old_log_probs");
        assert_eq!(
            super::clipped_surrogate_loss(two(), one(), two(), 0.2).err(),
            Some(lp)
        );
        assert_eq!(
            super::clipped_surrogate_loss(two(), two(), one(), 0.2).err(),
            Some(named("new_log_probs", "advantages"))
        );
        assert_eq!(
            super::clipped_value_loss(two(), one(), two(), 0.2).err(),
            Some(named("new_values", "old_values"))
        );
        assert_eq!(
            super::clipped_value_loss(two(), two(), one(), 0.2).err(),
            Some(named("new_values", "returns"))
        );
        assert_eq!(
            super::unclipped_value_loss(two(), one()).err(),
            Some(named("new_values", "returns"))
        );
        assert_eq!(super::approx_kl(two(), one()).err(), Some(lp));
        assert_eq!(super::old_approx_kl(two(), one()).err(), Some(lp));
        assert_eq!(super::clip_fraction(two(), one(), 0.2).err(), Some(lp));
        assert_eq!(
            lp.to_string(),
            "new_log_probs has 2 entries and old_log_probs has 1"
        );
    }

    /// One row normalises to zero, and so do equal rows whose mean is exact.
    #[test]
    fn test_ppo_losses_advantage_norm_of_one_row_or_equal_rows_is_zero() {
        assert_eq!(host(normalize_advantages(t1(&[3.0]))), [0.0]);
        assert_eq!(host(normalize_advantages(t1(&[-2.5; 4]))), [0.0; 4]);
        assert_eq!(host(normalize_advantages(t1(&[]))), [] as [f32; 0]);
    }

    /// Two rows normalise to -1 and 1 with the population deviation. The
    /// sample deviation the references use would give about 0.707.
    #[test]
    fn test_ppo_losses_advantage_norm_uses_the_population_deviation() {
        let out = host(normalize_advantages(t1(&[1.0, 5.0])));
        assert!(
            (out[0] + 1.0).abs() < 1e-5 && (out[1] - 1.0).abs() < 1e-5,
            "{out:?}"
        );
    }

    /// For random advantages: mean zero, deviation one, and the order of the
    /// rows kept.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_ppo_losses_advantage_norm_keeps_the_order_of_its_rows() {
        let mut rng = StdRng::seed_from_u64(470);
        for _ in 0..50 {
            let n = rng.random_range(2..64);
            let scale = [1e-3_f32, 1.0, 1e3][rng.random_range(0..3)];
            let advs: Vec<f32> = (0..n)
                .map(|_| rng.random_range(-1.0..1.0) * scale)
                .collect();
            let out = host(normalize_advantages(t1(&advs)));
            let mean = out.iter().sum::<f32>() / n as f32;
            let var = out.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
            assert!(mean.abs() < 1e-4, "mean {mean}");
            assert!((var.sqrt() - 1.0).abs() < 1e-3, "deviation {}", var.sqrt());
            for i in 0..n {
                for j in 0..n {
                    if advs[i] < advs[j] {
                        assert!(out[i] < out[j], "order of rows {i} and {j} not kept");
                    }
                }
            }
        }
    }

    /// The clip fraction is the share of rows whose ratio is outside the
    /// window, counted here on the host, and so within `[0, 1]`.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn test_ppo_losses_clip_fraction_is_the_share_of_rows_outside_the_window() {
        let mut rng = StdRng::seed_from_u64(4830);
        for _ in 0..100 {
            let n = rng.random_range(1..50);
            let clip = rng.random_range(0.05_f32..1.5);
            let new_lp: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0_f32..2.0)).collect();
            let old_lp: Vec<f32> = (0..n).map(|_| rng.random_range(-2.0_f32..2.0)).collect();
            // Rows within 1e-4 of a bound may fall either side of it on the device.
            let (mut outside, mut unsure) = (0, 0);
            for (n_lp, o_lp) in new_lp.iter().zip(&old_lp) {
                let distance = ((n_lp - o_lp).exp() - 1.0).abs() - clip;
                if distance.abs() < 1e-4 {
                    unsure += 1;
                } else if distance > 0.0 {
                    outside += 1;
                }
            }
            let frac = clip_fraction(t1(&new_lp), t1(&old_lp), clip);
            assert!((0.0..=1.0).contains(&frac), "fraction {frac}");
            let counted = (frac * n as f32).round() as i32;
            assert!(
                (outside..=outside + unsure).contains(&counted),
                "counted {counted}, expected {outside} to {}",
                outside + unsure
            );
        }
        assert_eq!(clip_fraction(t1(&[]), t1(&[]), 0.2), 0.0);
        assert_eq!(
            clip_fraction(t1(&[f32::NAN, 0.0]), t1(&[0.0, 0.0]), 0.2),
            0.0
        );
    }

    /// `(r - 1) - ln r` is zero at `r = 1` and positive elsewhere, so the
    /// estimate is never negative, and it is the mean of that by hand.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_ppo_losses_approx_kl_is_the_mean_of_its_term_and_never_negative() {
        let mut rng = StdRng::seed_from_u64(479);
        for _ in 0..100 {
            let n = rng.random_range(1..50);
            let new_lp: Vec<f32> = (0..n).map(|_| rng.random_range(-3.0_f32..0.0)).collect();
            let old_lp: Vec<f32> = (0..n).map(|_| rng.random_range(-3.0_f32..0.0)).collect();
            let expected = new_lp
                .iter()
                .zip(&old_lp)
                .map(|(n_lp, o_lp)| {
                    let log_ratio = f64::from(*n_lp) - f64::from(*o_lp);
                    log_ratio.exp() - 1.0 - log_ratio
                })
                .sum::<f64>()
                / f64::from(n);
            let kl = approx_kl(t1(&new_lp), t1(&old_lp));
            assert!(kl >= -1e-6, "kl {kl}");
            assert!(
                (f64::from(kl) - expected).abs() < 1e-4 * (1.0 + expected),
                "kl {kl}, expected {expected}"
            );
        }
    }
}
