//! Auxiliary-phase losses specific to PPG.
//!
//! The auxiliary-value regression target and the main value loss are shared
//! with PPO's [`unclipped_value_loss`](crate::algorithms::ppo::losses::unclipped_value_loss),
//! so only the categorical KL-distillation loss needs a new implementation.
//!
//! # References
//! - Cobbe et al. (2021), *Phasic Policy Gradient*, ICML.

use burn::tensor::Tensor;
use burn::tensor::activation::log_softmax;

/// The two logit tensors given to [`policy_kl_categorical`] differ in shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("old logits have shape {old:?} and new logits have shape {new:?}")]
pub struct LogitShapeMismatch {
    /// `(batch, num_actions)` of the old logits.
    pub old: [usize; 2],
    /// `(batch, num_actions)` of the new logits.
    pub new: [usize; 2],
}

/// Mean per-batch categorical KL divergence `$KL(\pi_{old} \Vert \pi_{new})$`.
///
/// Both inputs are raw logits of shape `(batch, num_actions)`; the function
/// softmaxes internally. Returns a rank-1 scalar tensor of shape `[1]`
/// suitable for adding to other losses or reading via `.into_scalar()`.
///
/// `$KL = \sum \text{softmax}(\text{old}) \cdot (\text{log\_softmax}(\text{old}) - \text{log\_softmax}(\text{new}))$`, averaged
/// over the batch axis.
///
/// # Arguments
///
/// - `old_logits` — frozen reference policy logits of shape
///   `(batch, num_actions)`.
/// - `new_logits` — current policy logits of the same shape
///   `(batch, num_actions)`.
///
/// # Invariants
///
/// - The divergence is not symmetric, and the argument order is its direction.
/// - Nothing here stops a gradient: `old_logits` must be detached from the
///   autodiff graph (the caller uploads frozen host logits); passing a live
///   forward-pass tensor would leak gradients into `$\pi_{old}$`.
/// - A logit of `$-\infty$` in `old_logits` yields `NaN`, as does an empty
///   batch; the caller's finite-loss guard skips the step.
///
/// # Errors
///
/// [`LogitShapeMismatch`] if the two inputs differ in shape. Burn would
/// panic on a different action count, and would broadcast a one-row input
/// against the other and return a finite loss.
pub fn policy_kl_categorical(
    old_logits: Tensor<2>,
    new_logits: Tensor<2>,
) -> Result<Tensor<1>, LogitShapeMismatch> {
    let (old, new) = (old_logits.dims(), new_logits.dims());
    if old != new {
        return Err(LogitShapeMismatch { old, new });
    }
    let old_lp = log_softmax(old_logits, 1);
    let new_lp = log_softmax(new_logits, 1);
    let old_probs = old_lp.clone().exp();
    // `$\sum_a p_{old}(\log p_{old} - \log p_{new})$`, per row.
    let per_row = (old_probs * (old_lp - new_lp))
        .sum_dim(1)
        .squeeze_dim::<1>(1);
    Ok(per_row.mean())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;
    use burn::tensor::TensorData;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn t2(data: &[f32], rows: usize, cols: usize) -> Tensor<2> {
        let device: Device = Device::flex();
        Tensor::<2>::from_data(TensorData::new(data.to_vec(), vec![rows, cols]), &device)
    }

    #[test]
    fn test_ppg_losses_policy_kl_zero_when_logits_identical() {
        let l = t2(&[0.1_f32, 0.2, -0.3, 0.5, -0.1, 0.0], 2, 3);
        let kl = kl(l.clone(), l);
        assert!(kl.abs() < 1e-6, "expected 0, got {kl}");
    }

    #[test]
    fn test_ppg_losses_policy_kl_nonnegative_for_shifted_logits() {
        let old = t2(&[0.0_f32, 1.0, -1.0], 1, 3);
        let new = t2(&[0.5_f32, 0.5, 0.5], 1, 3);
        let kl = kl(old, new);
        assert!(kl > 0.0, "expected > 0, got {kl}");
    }

    #[test]
    fn test_ppg_losses_policy_kl_zero_when_logits_differ_by_constant() {
        // Softmax is shift-invariant, so KL should be 0.
        let old = t2(&[0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6], 2, 3);
        let mut shifted = vec![];
        for x in &[0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6] {
            shifted.push(x + 5.0);
        }
        let new = t2(&shifted, 2, 3);
        let kl = kl(old, new);
        assert!(kl.abs() < 1e-5, "expected ≈0, got {kl}");
    }

    fn kl(old: Tensor<2>, new: Tensor<2>) -> f32 {
        policy_kl_categorical(old, new)
            .expect("the shapes match")
            .into_scalar::<f32>()
    }

    /// `$KL(p \Vert q) = \sum p (\ln p - \ln q)$` on the host, in `f64`.
    fn kl_by_hand(old: &[f32], new: &[f32]) -> f64 {
        let log_probs = |logits: &[f32]| -> Vec<f64> {
            let norm = logits.iter().map(|&l| f64::from(l).exp()).sum::<f64>().ln();
            logits.iter().map(|&l| f64::from(l) - norm).collect()
        };
        let (p, q) = (log_probs(old), log_probs(new));
        p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum()
    }

    /// The direction is old against new. Swapping the arguments gives the
    /// other divergence, 0.738 against 0.574 here.
    #[test]
    fn test_ppg_losses_policy_kl_is_old_against_new() {
        let (old, new) = ([2.0_f32, 0.0, -1.0], [0.0_f32, 0.0, 0.0]);
        let forward = kl_by_hand(&old, &new);
        let backward = kl_by_hand(&new, &old);
        assert!(
            (forward - backward).abs() > 0.1,
            "the case tells them apart"
        );
        let got = f64::from(kl(t2(&old, 1, 3), t2(&new, 1, 3)));
        assert!(
            (got - forward).abs() < 1e-5,
            "got {got}, expected {forward}"
        );
    }

    /// The mean is over rows: two rows give the mean of their divergences.
    #[test]
    fn test_ppg_losses_policy_kl_is_the_mean_over_rows() {
        let (old, new) = (
            [2.0_f32, 0.0, -1.0, 0.3, 0.3, 4.0],
            [0.0_f32, 0.0, 0.0, 1.0, -2.0, 0.5],
        );
        let expected = f64::midpoint(
            kl_by_hand(&old[..3], &new[..3]),
            kl_by_hand(&old[3..], &new[3..]),
        );
        let got = f64::from(kl(t2(&old, 2, 3), t2(&new, 2, 3)));
        assert!(
            (got - expected).abs() < 1e-5,
            "got {got}, expected {expected}"
        );
    }

    /// One action has one distribution, so the divergence is zero.
    #[test]
    fn test_ppg_losses_policy_kl_of_one_action_is_zero() {
        assert_eq!(kl(t2(&[3.0, -2.0], 2, 1), t2(&[9.0, 1.0], 2, 1)), 0.0);
    }

    /// Logits a million apart stay finite: the old distribution's zero
    /// probability multiplies a finite log-ratio.
    #[test]
    fn test_ppg_losses_policy_kl_is_finite_for_extreme_logits() {
        let far = kl(t2(&[1e6, -1e6], 1, 2), t2(&[-1e6, 1e6], 1, 2));
        assert!((far - 2e6).abs() < 1.0, "got {far}");
        assert_eq!(kl(t2(&[1e6, -1e6], 1, 2), t2(&[1e6, -1e6], 1, 2)), 0.0);
    }

    /// What the finite-loss guard is shown for an empty batch.
    #[test]
    fn test_ppg_losses_policy_kl_of_an_empty_batch_is_nan() {
        assert!(kl(t2(&[], 0, 3), t2(&[], 0, 3)).is_nan());
    }

    /// A one-row input and a different action count are both refused, with
    /// the two shapes in the error.
    #[test]
    fn test_ppg_losses_policy_kl_rejects_inputs_of_different_shape() {
        let rows = policy_kl_categorical(t2(&[0.0; 6], 2, 3), t2(&[0.0; 3], 1, 3));
        assert_eq!(
            rows.err(),
            Some(LogitShapeMismatch {
                old: [2, 3],
                new: [1, 3]
            })
        );
        let cols = policy_kl_categorical(t2(&[0.0; 6], 2, 3), t2(&[0.0; 4], 2, 2));
        let err = cols.expect_err("a different action count");
        assert_eq!(
            err.to_string(),
            "old logits have shape [2, 3] and new logits have shape [2, 2]"
        );
    }

    /// Never negative, and equal to the host value, for random logits.
    #[test]
    fn test_ppg_losses_policy_kl_is_never_negative() {
        let mut rng = StdRng::seed_from_u64(499);
        for _ in 0..100 {
            let cols = rng.random_range(1..7);
            let old: Vec<f32> = (0..cols).map(|_| rng.random_range(-6.0_f32..6.0)).collect();
            let new: Vec<f32> = (0..cols).map(|_| rng.random_range(-6.0_f32..6.0)).collect();
            let got = f64::from(kl(t2(&old, 1, cols), t2(&new, 1, cols)));
            let expected = kl_by_hand(&old, &new);
            assert!(got >= -1e-5, "kl {got}");
            assert!(
                (got - expected).abs() < 1e-4 * (1.0 + expected),
                "got {got}, expected {expected}"
            );
        }
    }
}
