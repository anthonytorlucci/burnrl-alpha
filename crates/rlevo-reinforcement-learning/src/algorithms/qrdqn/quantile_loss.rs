//! Quantile Huber loss for QR-DQN (Dabney et al. 2018, Eq. 10).
//!
//! The asymmetric `$\kappa$`-Huber loss weighted by `$|\tau - \mathbb{1}\{u < 0\}|$` is the
//! distributional counterpart of the Huber TD loss used by DQN. Given the network's predicted
//! quantile values for the taken action together with the target quantile values (produced by the
//! Bellman backup on the bootstrap action's quantile vector), this returns the **per-sample** loss
//! aggregated as: mean over the target axis, sum over the predicted axis. The batch axis is left
//! unreduced — reduction is the caller's job.
//!
//! Leaving the batch axis unreduced is what lets a caller multiply by a per-sample
//! importance-sampling weight *before* reducing (ADR 0050 §14); at `$w \equiv 1$` the caller's
//! `.mean()` is bit-identical to reducing here.
//!
//! Kept separate from the agent struct so the math can be unit-tested on its
//! own.

use burn::tensor::Tensor;

/// Elementwise Huber loss with threshold `kappa`.
///
/// `$L_\kappa(u) = 0.5 \cdot u^2$` when `$|u| \leq \kappa$`, `$\kappa \cdot (|u| - 0.5 \cdot \kappa)$` otherwise.
///
/// Differentiable at the seam — the classic Huber smoothing used in QR-DQN
/// to avoid a discontinuous derivative at `u = 0`.
///
/// Both branches are computed for every element and the result is *selected*
/// per element, never blended as `mask * quad + (1 - mask) * linear`. A blend
/// multiplies the branch an element does not take by zero, and zero does not
/// cancel a non-finite value: with `$0.5\kappa^2$` past the top of `f32`, the
/// linear branch of a small residual is `$-\infty$` and `$0 \cdot (-\infty)$`
/// is `NaN`. A select drops that branch's value instead.
#[must_use]
fn huber<const D: usize>(u: Tensor<D>, kappa: f32) -> Tensor<D> {
    let abs_u = u.clone().abs();
    let is_linear = abs_u.clone().greater_elem(kappa);
    let quad = u.powi_scalar(2).mul_scalar(0.5);
    let linear = abs_u.sub_scalar(0.5 * kappa).mul_scalar(kappa);
    quad.mask_where(is_linear, linear)
}

/// Number of predicted-quantile rows processed per loop iteration.
///
/// The full pairwise tensor is `(B, N_pred, N_target)`. At N=200, B=128 that is ~20 MB of f32 — too
/// large for L2/L3 cache, causing repeated cache misses across the ~10 element-wise passes over the
/// data. Chunking keeps the working set at `$B \times \text{CHUNK} \times N_{target} \times 4$`
/// bytes: with CHUNK=32 and the largest benchmark config (B=128, N=200) that is 3.2 MB, which fits
/// comfortably in Apple-Silicon L2. The math is identical; only peak allocation changes.
const QUANTILE_CHUNK_SIZE: usize = 32;

/// Per-sample quantile Huber loss between `pred_quantiles` and
/// `target_quantiles`.
///
/// # Shapes
/// - `pred_quantiles`:   `(batch, num_quantiles)` — policy network's quantile
///   estimates for the taken action.
/// - `target_quantiles`: `(batch, num_target_quantiles)` — Bellman-backed-up
///   target quantile vector (for the bootstrap action). Its quantile count
///   need not equal `num_quantiles`.
/// - `taus`:             `(num_quantiles,)` — midpoint quantile levels
///   `$\tau_i = (i + 0.5) / N$`, one per predicted quantile. Their values are
///   not checked: a level outside `$[0, 1]$` gives a finite loss that is not a
///   quantile loss.
/// - `kappa`: Huber threshold, finite and strictly positive. It is the
///   divisor of the loss, so `$\kappa = 0$` would evaluate `$0/0$`.
/// - **returns**:        `(batch,)`
///
/// # Aggregation
/// `$u_{ij} = \text{target}_j - \text{pred}_i$`, then `$\rho^\kappa_{\tau_i}(u_{ij}) = |\tau_i - \mathbb{1}\{u_{ij} < 0\}| \cdot
/// L_\kappa(u_{ij}) / \kappa$`. Aggregated as `mean_j → sum_i` following Dabney Eq. 10,
/// **stopping before the batch mean**.
///
/// # Returns
///
/// An **unreduced** `Tensor<1>` of shape `[batch]`, one loss per batch
/// element. This is *not* a scalar: a caller that wants the usual training
/// loss must apply its own reduction (`.mean()`), and a caller that omits it
/// will either hit a shape error or silently backpropagate a summed-over-batch
/// gradient.
///
/// The pred axis is processed in chunks of `QUANTILE_CHUNK_SIZE` to avoid
/// materialising the full `(B, N, N)` tensor at once.
///
/// # Panics
///
/// In every build profile, and before any tensor arithmetic, so the message
/// names this function and the argument at fault:
///
/// - if `pred_quantiles` or `target_quantiles` has zero quantiles: the sum
///   over no predicted quantiles has no chunk to accumulate, and the mean over
///   no target quantiles is `NaN`;
/// - if `target_quantiles` has a different batch length from `pred_quantiles`;
/// - if `taus` does not hold one level per predicted quantile;
/// - if `kappa` is not finite and strictly positive.
#[must_use]
pub(crate) fn quantile_huber_loss_per_sample(
    pred_quantiles: &Tensor<2>,
    target_quantiles: &Tensor<2>,
    taus: &Tensor<1>,
    kappa: f32,
) -> Tensor<1> {
    let [batch, n_pred] = pred_quantiles.dims();
    let [target_batch, n_target] = target_quantiles.dims();
    let [n_taus] = taus.dims();
    assert!(
        n_pred > 0 && n_target > 0,
        "quantile_huber_loss_per_sample: pred_quantiles and target_quantiles must each have at \
         least one quantile, got {n_pred} and {n_target}"
    );
    assert_eq!(
        target_batch, batch,
        "quantile_huber_loss_per_sample: target_quantiles has batch length {target_batch}, \
         pred_quantiles has {batch}"
    );
    assert_eq!(
        n_taus, n_pred,
        "quantile_huber_loss_per_sample: taus holds {n_taus} levels for {n_pred} predicted \
         quantiles"
    );
    assert!(
        kappa.is_finite() && kappa > 0.0,
        "quantile_huber_loss_per_sample: kappa must be finite and strictly positive, got {kappa}"
    );

    // The same for every chunk, so built once. Each chunk still clones it: the subtraction
    // below consumes its operands.
    let target_3d: Tensor<3> = target_quantiles.clone().unsqueeze_dim::<3>(1); // (B, 1, N_target)

    // Accumulate `$\sum_i \mathrm{mean}_j\, \rho(u_{ij})$` for each sample, one chunk of pred
    // quantiles at a time. Each chunk materialises (B, chunk, N_target) rather than the full (B,
    // N_pred, N_target) block.
    let mut per_sample_acc: Option<Tensor<1>> = None;
    let mut chunk_start = 0;

    while chunk_start < n_pred {
        let chunk_end = (chunk_start + QUANTILE_CHUNK_SIZE).min(n_pred);

        let pred_chunk = pred_quantiles
            .clone()
            .slice([0..batch, chunk_start..chunk_end]); // (B, chunk)
        let chunk_range = chunk_start..chunk_end;
        let taus_chunk = taus.clone().slice([chunk_range]); // (chunk,)

        // Broadcast to (B, chunk, N_target).
        let pred_3d: Tensor<3> = pred_chunk.unsqueeze_dim::<3>(2); // (B, chunk, 1)
        let u = target_3d.clone() - pred_3d; // (B, chunk, N_target)

        // `$\lvert \tau_i - \mathbb{1}\{u_{ij} < 0\}\rvert$` — Bool → float detaches from autodiff
        // graph.
        let taus_3d: Tensor<3> = taus_chunk
            .unsqueeze_dim::<2>(0) // (1, chunk)
            .unsqueeze_dim::<3>(2); // (1, chunk, 1)
        let neg_mask = u.clone().lower_elem(0.0).float(); // (B, chunk, N_target)
        let weight = (taus_3d - neg_mask).abs();

        let huber_u = huber::<3>(u, kappa);
        let weighted = (weight * huber_u).div_scalar(kappa);

        // mean over target axis (dim 2) → (B, chunk); sum over chunk (dim 1) → (B,).
        let per_pred: Tensor<2> = weighted.mean_dim(2).squeeze_dim::<2>(2);
        let chunk_sum: Tensor<1> = per_pred.sum_dim(1).squeeze_dim::<1>(1);

        per_sample_acc = Some(match per_sample_acc {
            None => chunk_sum,
            Some(acc) => acc + chunk_sum,
        });

        chunk_start = chunk_end;
    }

    per_sample_acc.expect("n_pred > 0 was asserted above, so at least one chunk was accumulated")
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;
    use burn::tensor::TensorData;

    fn tensor_1d(data: Vec<f32>) -> Tensor<1> {
        let device = Device::flex();
        let n = data.len();
        Tensor::from_data(TensorData::new(data, vec![n]), &device)
    }

    fn tensor_2d(data: Vec<f32>, rows: usize, cols: usize) -> Tensor<2> {
        let device = Device::flex();
        Tensor::from_data(TensorData::new(data, vec![rows, cols]), &device)
    }

    fn scalar(t: Tensor<1>) -> f32 {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built")[0]
    }

    #[test]
    fn test_quantile_loss_is_unreduced_over_batch() {
        // The return must carry the batch axis: a 3-row input yields 3 values,
        // and their mean must equal the pre-ADR-0050 reduced-in-callee value.
        let batch = 3;
        let pred = tensor_2d(
            vec![0.3_f32, -0.5, 1.1, 0.4, -0.2, 0.9, 1.5, 0.0, -0.8],
            batch,
            3,
        );
        let target = tensor_2d(
            vec![0.1_f32, 0.2, 0.8, -0.3, 0.5, 1.0, 0.7, -0.4, 0.6],
            batch,
            3,
        );
        let taus = tensor_1d(vec![1.0 / 6.0, 0.5, 5.0 / 6.0]);
        let per_sample = quantile_huber_loss_per_sample(&pred, &target, &taus, 1.0);
        assert_eq!(
            per_sample.dims(),
            [batch],
            "per-sample loss must have shape [batch]"
        );

        let values: Vec<f32> = per_sample
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built");
        #[allow(clippy::cast_precision_loss)]
        let manual_mean = values.iter().sum::<f32>() / batch as f32;
        let reduced = scalar(per_sample.mean());
        assert!(
            (manual_mean - reduced).abs() < 1e-6,
            "caller-side mean {reduced} must match the manual mean {manual_mean}"
        );
    }

    #[test]
    fn test_quantile_loss_huber_zero_on_zero_input() {
        let u = tensor_2d(vec![0.0; 6], 2, 3);
        let h = huber::<2>(u, 1.0);
        let v: Vec<f32> = h
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built");
        for x in v {
            assert!(x.abs() < 1e-6);
        }
    }

    #[test]
    fn test_quantile_loss_huber_quadratic_below_kappa() {
        // `$\lvert u\rvert < \kappa \Rightarrow 0.5u^2$`
        let u = tensor_2d(vec![0.2_f32, -0.5, 0.75, -0.9], 2, 2);
        let h = huber::<2>(u, 1.0);
        let v: Vec<f32> = h
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built");
        let expected = [0.02_f32, 0.125, 0.28125, 0.405];
        for (got, want) in v.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
        }
    }

    #[test]
    fn test_quantile_loss_huber_linear_above_kappa() {
        // `$\lvert u\rvert > \kappa \Rightarrow \kappa(\lvert u\rvert - 0.5\kappa)$` with
        // `$\kappa=1.0 \Rightarrow \lvert u\rvert - 0.5$`
        let u = tensor_2d(vec![2.0_f32, -3.0, 5.0, -1.5], 2, 2);
        let h = huber::<2>(u, 1.0);
        let v: Vec<f32> = h
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built");
        let expected = [1.5_f32, 2.5, 4.5, 1.0];
        for (got, want) in v.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
        }
    }

    #[test]
    fn test_quantile_loss_zero_on_constant_distribution() {
        // If every predicted and target quantile equals the same constant,
        // `$u_{ij} = \text{target}_j - \text{pred}_i = 0$` for all (i, j), so the loss is 0. Note:
        // pred == target alone is NOT sufficient — off-diagonal terms
        // `$u_{ij} = \text{target}_j - \text{pred}_i$` remain non-zero whenever the quantile values
        // differ across `i`.
        let pred = tensor_2d(vec![1.0_f32; 6], 2, 3);
        let target = pred.clone();
        let taus = tensor_1d(vec![1.0 / 6.0, 0.5, 5.0 / 6.0]);
        let loss = scalar(quantile_huber_loss_per_sample(&pred, &target, &taus, 1.0).mean());
        assert!(loss.abs() < 1e-6, "loss should be ~0, got {loss}");
    }

    #[test]
    fn test_quantile_loss_nonnegative_on_random_inputs() {
        // Any finite pred/target should yield non-negative loss.
        let pred = tensor_2d(vec![0.3_f32, -0.5, 1.1, 0.4, -0.2, 0.9], 2, 3);
        let target = tensor_2d(vec![0.1_f32, 0.2, 0.8, -0.3, 0.5, 1.0], 2, 3);
        let taus = tensor_1d(vec![1.0 / 6.0, 0.5, 5.0 / 6.0]);
        let loss = scalar(quantile_huber_loss_per_sample(&pred, &target, &taus, 1.0).mean());
        assert!(loss >= 0.0, "loss must be non-negative, got {loss}");
        assert!(loss.is_finite());
    }

    #[test]
    fn test_quantile_loss_symmetric_at_median_tau_matches_mean_huber() {
        // With N=1 and `$\tau=0.5$`, `$\lvert \tau - \mathbb{1}\{u<0\}\rvert$` is always 0.5, so
        // the quantile Huber loss reduces to 0.5 `$\cdot$` `$L_\kappa$`(u) / `$\kappa$`. Verify
        // against a hand-computed scalar reference: pred=1.0, target=0.5 `$\Rightarrow u = -0.5$`,
        // `$L_1(-0.5) = 0.125$`, weight
        // `$= 0.5 \Rightarrow \text{loss} = 0.5 \cdot 0.125/1.0 = 0.0625$`.
        let pred = tensor_2d(vec![1.0_f32], 1, 1);
        let target = tensor_2d(vec![0.5_f32], 1, 1);
        let taus = tensor_1d(vec![0.5_f32]);
        let loss = scalar(quantile_huber_loss_per_sample(&pred, &target, &taus, 1.0).mean());
        assert!((loss - 0.0625).abs() < 1e-6, "got {loss}, want 0.0625");
    }

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built")
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// The first `f32` whose `0.5 * kappa * kappa` is not finite, found by
    /// bisecting bit patterns, which are monotonic over positive floats.
    fn first_overflowing_kappa() -> f32 {
        let (mut lo, mut hi) = (1.0_f32.to_bits(), f32::MAX.to_bits());
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let k = f32::from_bits(mid);
            if (0.5 * k * k).is_finite() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f32::from_bits(hi)
    }

    /// The blend `huber` used before it selected: both branches weighted by a
    /// 0/1 mask and added. Kept as the reference the select must reproduce bit
    /// for bit wherever the blend was finite.
    fn huber_blend<const D: usize>(u: Tensor<D>, kappa: f32) -> Tensor<D> {
        let abs_u = u.clone().abs();
        let small = abs_u.clone().lower_equal_elem(kappa).float();
        let quad = u.powi_scalar(2).mul_scalar(0.5);
        let linear = abs_u.sub_scalar(0.5 * kappa).mul_scalar(kappa);
        small.clone() * quad + small.neg().add_scalar(1.0) * linear
    }

    /// Residuals on both sides of every threshold the tests below use, the
    /// thresholds themselves, and zero.
    const RESIDUALS: [f32; 16] = [
        0.0, 1e-6, -1e-6, 0.25, -0.25, 0.5, -0.5, 0.999_999, 1.0, -1.0, 1.000_001, 2.0, -2.0, 7.5,
        -1e4, 3e9,
    ];

    #[test]
    /// Verifies the select returns the blend's value bit for bit at every
    /// threshold where the blend was finite, on residuals in both branches and
    /// exactly on the seam.
    fn test_huber_select_matches_the_blend_bit_for_bit() {
        for kappa in [0.5_f32, 1.0, 2.0, 1e9] {
            let u = tensor_1d(RESIDUALS.to_vec());
            let select = host(huber::<1>(u.clone(), kappa));
            let blend = host(huber_blend::<1>(u, kappa));
            assert_eq!(bits(&select), bits(&blend), "kappa {kappa}");
        }
    }

    #[test]
    /// Verifies the gradient of the select is the blend's gradient bit for
    /// bit: `u` in the quadratic branch, `kappa * sign(u)` in the linear one.
    fn test_huber_select_gradient_matches_the_blend_bit_for_bit() {
        let device = Device::flex().autodiff();
        let grad_of = |f: fn(Tensor<1>, f32) -> Tensor<1>, kappa: f32| {
            let u: Tensor<1> = Tensor::from_data(
                TensorData::new(RESIDUALS.to_vec(), vec![RESIDUALS.len()]),
                &device,
            )
            .require_grad();
            let grads = f(u.clone(), kappa).sum().backward();
            host(u.grad(&grads).expect("u requires grad"))
        };
        for kappa in [0.5_f32, 1.0, 2.0, 1e9] {
            assert_eq!(
                bits(&grad_of(huber::<1>, kappa)),
                bits(&grad_of(huber_blend::<1>, kappa)),
                "kappa {kappa}"
            );
        }
    }

    #[test]
    /// Verifies a threshold whose `0.5 * kappa^2` is past the top of `f32`
    /// leaves the quadratic branch intact. Every residual here is far below the
    /// threshold, so the answer is `0.5 * u^2`; the blend returned `NaN` for
    /// all of them, from `0 * -inf` in the branch it meant to discard.
    fn test_huber_overflowing_linear_branch_does_not_poison_the_quadratic() {
        let residuals = vec![0.0_f32, 0.5, -0.5, 3.0, -1e4];
        for kappa in [first_overflowing_kappa(), 1e20, f32::MAX] {
            let blend = host(huber_blend::<1>(tensor_1d(residuals.clone()), kappa));
            assert!(
                blend.iter().all(|v| v.is_nan()),
                "the scenario needs a threshold the blend fails at, kappa {kappa}: {blend:?}"
            );

            let got = host(huber::<1>(tensor_1d(residuals.clone()), kappa));
            let want: Vec<f32> = residuals.iter().map(|u| 0.5 * u * u).collect();
            assert_eq!(bits(&got), bits(&want), "kappa {kappa}");
        }
    }

    #[test]
    /// Verifies the loss and its gradient stay finite at a threshold whose
    /// linear branch overflows: the unselected `-inf` must reach neither the
    /// value nor the backward pass.
    fn test_quantile_loss_and_gradient_are_finite_at_an_overflowing_kappa() {
        let device = Device::flex().autodiff();
        for kappa in [first_overflowing_kappa(), 1e20, f32::MAX] {
            let pred: Tensor<2> = Tensor::from_data(
                TensorData::new(vec![0.3_f32, -0.5, 1.1, 0.4, -0.2, 0.9], vec![2, 3]),
                &device,
            )
            .require_grad();
            let target: Tensor<2> = Tensor::from_data(
                TensorData::new(vec![0.1_f32, 0.2, 0.8, -0.3, 0.5, 1.0], vec![2, 3]),
                &device,
            );
            let taus: Tensor<1> = Tensor::from_data(
                TensorData::new(vec![1.0_f32 / 6.0, 0.5, 5.0 / 6.0], vec![3]),
                &device,
            );
            let per_sample = quantile_huber_loss_per_sample(&pred, &target, &taus, kappa);
            let grads = per_sample.clone().sum().backward();
            let loss = host(per_sample);
            let grad = host(pred.grad(&grads).expect("pred requires grad"));
            assert!(
                loss.iter().all(|v| v.is_finite() && *v >= 0.0),
                "kappa {kappa}: loss {loss:?}"
            );
            assert!(
                grad.iter().all(|v| v.is_finite()),
                "kappa {kappa}: gradient {grad:?}"
            );
        }
    }

    /// Dabney et al. (2018) Eq. (10) on the host, in `f64`, in the order the
    /// function documents: mean over the target axis, then sum over the
    /// predicted axis, one value per batch row.
    fn reference_loss(
        pred: &[f32],
        target: &[f32],
        batch: usize,
        n_pred: usize,
        n_target: usize,
        kappa: f32,
    ) -> Vec<f64> {
        let kappa = f64::from(kappa);
        #[allow(clippy::cast_precision_loss)]
        (0..batch)
            .map(|b| {
                (0..n_pred)
                    .map(|i| {
                        let tau = (i as f64 + 0.5) / n_pred as f64;
                        let p = f64::from(pred[b * n_pred + i]);
                        let over_targets: f64 = (0..n_target)
                            .map(|j| {
                                let u = f64::from(target[b * n_target + j]) - p;
                                let huber = if u.abs() <= kappa {
                                    0.5 * u * u
                                } else {
                                    kappa * (u.abs() - 0.5 * kappa)
                                };
                                let indicator = if u < 0.0 { 1.0 } else { 0.0 };
                                (tau - indicator).abs() * huber / kappa
                            })
                            .sum();
                        over_targets / n_target as f64
                    })
                    .sum()
            })
            .collect()
    }

    /// Deterministic, irregular values in about `[-2.5, 2.5]`, so residuals
    /// land in both Huber branches for the thresholds tested.
    fn wavy(len: usize, phase: f32) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        (0..len)
            .map(|k| 2.5 * (0.37 * k as f32 + phase).sin() + 0.01 * (k % 7) as f32)
            .collect()
    }

    #[test]
    /// Verifies the loss against the host reference, which pins the
    /// aggregation order (mean over targets, sum over predictions, batch left
    /// alone) and the chunking. The shapes cover one chunk, a predicted axis
    /// that ends mid-chunk (70 = 2 * 32 + 6), exactly one full chunk, and a
    /// target axis of a different length, where a sum in place of the mean or
    /// a transposed residual would change the answer.
    fn test_quantile_loss_matches_the_host_reference() {
        for (batch, n_pred, n_target) in [(2, 3, 3), (3, 70, 70), (2, 32, 5), (1, 33, 2)] {
            for kappa in [0.5_f32, 1.0, 2.0] {
                let pred = wavy(batch * n_pred, 0.2);
                let target = wavy(batch * n_target, 1.3);
                #[allow(clippy::cast_precision_loss)]
                let taus: Vec<f32> = (0..n_pred)
                    .map(|i| (i as f32 + 0.5) / n_pred as f32)
                    .collect();
                let got = host(quantile_huber_loss_per_sample(
                    &tensor_2d(pred.clone(), batch, n_pred),
                    &tensor_2d(target.clone(), batch, n_target),
                    &tensor_1d(taus),
                    kappa,
                ));
                let want = reference_loss(&pred, &target, batch, n_pred, n_target, kappa);
                assert_eq!(got.len(), batch);
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (f64::from(*g) - w).abs() <= 1e-4 * w.abs().max(1.0),
                        "shape ({batch}, {n_pred}, {n_target}), kappa {kappa}: got {g}, want {w}"
                    );
                }
            }
        }
    }

    // ── argument checks ───────────────────────────────────────────────────

    fn loss_with(pred: (usize, usize), target: (usize, usize), taus: usize, kappa: f32) {
        let _ = quantile_huber_loss_per_sample(
            &tensor_2d(vec![0.5; pred.0 * pred.1], pred.0, pred.1),
            &tensor_2d(vec![0.25; target.0 * target.1], target.0, target.1),
            &tensor_1d(vec![0.5; taus]),
            kappa,
        );
    }

    #[test]
    #[should_panic(expected = "must each have at least one quantile, got 0 and 3")]
    fn test_quantile_loss_panics_on_zero_predicted_quantiles() {
        loss_with((2, 0), (2, 3), 0, 1.0);
    }

    #[test]
    #[should_panic(expected = "must each have at least one quantile, got 3 and 0")]
    fn test_quantile_loss_panics_on_zero_target_quantiles() {
        loss_with((2, 3), (2, 0), 3, 1.0);
    }

    #[test]
    #[should_panic(expected = "target_quantiles has batch length 4, pred_quantiles has 2")]
    fn test_quantile_loss_panics_on_a_batch_length_mismatch() {
        loss_with((2, 3), (4, 3), 3, 1.0);
    }

    #[test]
    #[should_panic(expected = "taus holds 5 levels for 3 predicted quantiles")]
    fn test_quantile_loss_panics_on_a_taus_length_mismatch() {
        loss_with((2, 3), (2, 3), 5, 1.0);
    }

    #[test]
    /// Verifies every threshold that is not finite and strictly positive is
    /// refused by name, where it would otherwise divide the loss by zero or
    /// return `NaN` with nothing to say why.
    fn test_quantile_loss_panics_on_an_invalid_kappa() {
        for kappa in [
            0.0_f32,
            -0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let panic = std::panic::catch_unwind(|| loss_with((2, 3), (2, 3), 3, kappa))
                .expect_err("an invalid kappa must panic");
            let message = panic
                .downcast_ref::<String>()
                .expect("an assert! with arguments panics with a String");
            assert!(
                message.contains("kappa must be finite and strictly positive"),
                "kappa {kappa}: {message}"
            );
        }
    }

    #[test]
    #[ignore = "requires a wgpu/Metal or wgpu/Vulkan adapter; every CI workflow runs on ubuntu-latest \
                with no GPU, where initializing a wgpu device aborts the test binary"]
    /// Verifies on wgpu what the Flex tests above show: at a threshold whose
    /// linear branch overflows, the loss and its gradient are finite and are
    /// the values Flex computes. A select that a backend lowered to arithmetic
    /// would bring the `NaN` back there and nowhere else.
    ///
    /// The comparison allows one `f32::MIN_POSITIVE` of absolute error: at
    /// `f32::MAX` the loss is subnormal (about `8e-40`), which Flex keeps and
    /// wgpu flushes to zero.
    fn wgpu_quantile_loss_is_finite_at_an_overflowing_kappa() {
        let wgpu = Device::wgpu(Default::default()).autodiff();
        let flex = Device::flex().autodiff();
        let on = |device: &Device, kappa: f32| {
            let pred: Tensor<2> = Tensor::from_data(
                TensorData::new(vec![0.3_f32, -0.5, 1.1, 0.4, -0.2, 0.9], vec![2, 3]),
                device,
            )
            .require_grad();
            let target: Tensor<2> = Tensor::from_data(
                TensorData::new(vec![0.1_f32, 0.2, 0.8, -0.3, 0.5, 1.0], vec![2, 3]),
                device,
            );
            let taus: Tensor<1> = Tensor::from_data(
                TensorData::new(vec![1.0_f32 / 6.0, 0.5, 5.0 / 6.0], vec![3]),
                device,
            );
            let per_sample = quantile_huber_loss_per_sample(&pred, &target, &taus, kappa);
            let grads = per_sample.clone().sum().backward();
            let mut values = host(per_sample);
            values.extend(host(pred.grad(&grads).expect("pred requires grad")));
            values
        };
        for kappa in [1.0_f32, first_overflowing_kappa(), 1e20, f32::MAX] {
            let (gpu, cpu) = (on(&wgpu, kappa), on(&flex, kappa));
            assert_eq!(gpu.len(), cpu.len());
            for (g, c) in gpu.iter().zip(&cpu) {
                assert!(
                    g.is_finite() && (g - c).abs() <= 1e-5 * c.abs() + f32::MIN_POSITIVE,
                    "kappa {kappa}: wgpu {gpu:?}, flex {cpu:?}"
                );
            }
        }
    }
}
