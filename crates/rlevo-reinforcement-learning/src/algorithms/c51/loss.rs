//! Categorical cross-entropy loss for C51.
//!
//! Given the target distribution (see
//! [`crate::algorithms::c51::projection::project_distribution`]) and the
//! policy network's **log-probabilities** for the taken action, this returns
//! the **per-sample** cross-entropy `$-\sum_i \text{target}_i \cdot \log p_i$`, one value per
//! batch element. Reduction is the caller's job.
//!
//! Leaving the batch axis unreduced is what lets a caller multiply by a
//! per-sample importance-sampling weight *before* reducing (ADR 0050);
//! at `$\omega \equiv  1$` the caller's `.mean()` is bit-identical to reducing here.
//!
//! Kept separate from the agent struct so it can be reused from benchmarks
//! and unit-tested independently.

use burn::tensor::Tensor;

/// Probability distribution tensor of shape `(batch, num_atoms)` whose rows
/// lie on the probability simplex (e.g. projected C51 targets).
///
/// Wrapping the raw `Tensor<2>` separates probability inputs from [`LogProbs`]
/// at compile time so [`categorical_cross_entropy_per_sample`] and
/// [`categorical_kl_per_sample`] cannot have their arguments transposed.
#[derive(Clone, Debug)]
pub struct Probs(Tensor<2>);

impl Probs {
    /// Wraps a `(batch, num_atoms)` probability tensor.
    #[must_use]
    pub const fn new(tensor: Tensor<2>) -> Self {
        Self(tensor)
    }

    /// Returns the tensor's `[batch, num_atoms]` dimensions.
    #[must_use]
    pub fn dims(&self) -> [usize; 2] {
        self.0.dims()
    }

    /// Unwraps the inner `Tensor<2>`.
    #[must_use]
    pub fn into_inner(self) -> Tensor<2> {
        self.0
    }
}

/// Log-probability tensor of shape `(batch, num_atoms)` (typically produced by
/// `activation::log_softmax`).
///
/// Distinct from [`Probs`] so swapping target probabilities and predicted
/// log-probabilities fails to compile.
#[derive(Clone, Debug)]
pub struct LogProbs(Tensor<2>);

impl LogProbs {
    /// Wraps a `(batch, num_atoms)` log-probability tensor.
    #[must_use]
    pub const fn new(tensor: Tensor<2>) -> Self {
        Self(tensor)
    }

    /// Returns the tensor's `[batch, num_atoms]` dimensions.
    #[must_use]
    pub fn dims(&self) -> [usize; 2] {
        self.0.dims()
    }

    /// Unwraps the inner `Tensor<2>`.
    #[must_use]
    pub fn into_inner(self) -> Tensor<2> {
        self.0
    }
}

/// Per-sample cross-entropy between `target_probs` and `predicted_log_probs`.
///
/// # Shapes
/// - `target_probs`:        `(batch, num_atoms)`
/// - `predicted_log_probs`: `(batch, num_atoms)`
/// - **returns**:           `(batch,)`
///
/// # Returns
///
/// An **unreduced** `Tensor<1>` of shape `[batch]` — element `n` is
/// `$-\sum_i \text{target\_probs}[n,i] \cdot \text{predicted\_log\_probs}[n,i]$`. This is *not* a
/// scalar: a caller that wants the usual training loss must apply its own reduction (`.mean()`),
/// and a caller that omits it will either hit a shape error or silently backpropagate a
/// summed-over-batch gradient.
///
/// `predicted_log_probs` must already be log-probabilities along the atom
/// axis (typically produced via `tensor.log_softmax(atom_axis)`); no
/// normalisation is done internally.
///
/// # Panics
///
/// Panics if `target_probs.dims() != predicted_log_probs.dims()`.
#[must_use]
pub fn categorical_cross_entropy_per_sample(
    target_probs: Probs,
    predicted_log_probs: LogProbs,
) -> Tensor<1> {
    assert_eq!(
        target_probs.dims(),
        predicted_log_probs.dims(),
        "target_probs shape ({:?}) must match predicted_log_probs shape ({:?})",
        target_probs.dims(),
        predicted_log_probs.dims(),
    );
    (target_probs.into_inner() * predicted_log_probs.into_inner())
        .sum_dim(1)
        .squeeze_dim::<1>(1)
        .neg()
}

/// Clamp floor for `log(target)` so that an exact-zero atom contributes
/// `$0 \cdot \log(\text{TINY}) = 0$` to the entropy term rather than
/// `$0 \cdot (-\infty) = \text{NaN}$`.
///
/// A projected C51 target routinely has exact-zero atoms outside the two bins a
/// backed-up value lands in, so this guard is load-bearing, not defensive.
const KL_LOG_FLOOR: f32 = 1e-30;

/// Per-sample KL divergence `$D_{KL}(\text{target} \parallel \text{pred})$` — C51's **priority** signal
/// for prioritized replay (Rainbow), which is deliberately *not* the
/// cross-entropy the gradient uses.
///
/// # Why KL and not the cross-entropy
///
/// `categorical_cross_entropy_per_sample` returns `$\text{CE} = -\sum_i t_i \cdot \log p_i$`,
/// which is what C51 minimises and therefore what the gradient sees. Rainbow
/// prioritizes transitions by the **KL loss** instead ("since this is what the
/// algorithm is minimizing", verbatim), and
///
/// ```math
/// D_{KL}(t \parallel p) = \sum_i t_i \cdot \log(t_i / p_i) = CE - H(t),
/// \qquad H(t) = -\sum_i t_i \cdot \log t_i
/// ```
///
/// The two differ by the **target entropy** `H(t)`. `H(t)` is constant with
/// respect to the network parameters `$\theta$`, so it vanishes from the gradient — the
/// loss can stay CE with no change to training. But `H(t)` **varies from sample
/// to sample**, so using CE as the replay priority ranks transitions
/// differently from KL. This function subtracts `H(t)` explicitly, computing
/// `$\text{CE} + \sum_i t_i \cdot \log t_i$`, so the priority is the KL Rainbow specifies rather
/// than the CE that happens to be lying around.
///
/// # Shapes
/// - `target_probs`:        `(batch, num_atoms)`
/// - `predicted_log_probs`: `(batch, num_atoms)`
/// - **returns**:           `(batch,)`
///
/// The result is the non-negative KL per batch element. `predicted_log_probs`
/// must already be log-probabilities along the atom axis.
///
/// # Panics
///
/// Panics if `target_probs.dims() != predicted_log_probs.dims()`.
#[must_use]
pub fn categorical_kl_per_sample(target_probs: Probs, predicted_log_probs: LogProbs) -> Tensor<1> {
    let target = target_probs.into_inner();
    // `$\text{CE} = -\sum t\log p$`; also asserts that `target` and
    // `predicted_log_probs` share the same `[batch, num_atoms]` shape.
    let ce = categorical_cross_entropy_per_sample(Probs::new(target.clone()), predicted_log_probs);
    // `$\sum t\log t$` (`$= -H(t) \leq 0$`). The clamp floors log(0) so a zero atom's `$t\log t$`
    // is `$0 \cdot \log(\text{TINY}) = 0$` rather than `$0 \cdot (-\infty) = \text{NaN}$`.
    let neg_entropy = (target.clone() * target.clamp_min(KL_LOG_FLOOR).log())
        .sum_dim(1)
        .squeeze_dim::<1>(1);
    // `$\text{KL} = \text{CE} - H(t) = \text{CE} + \sum t\log t$`.
    ce + neg_entropy
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;
    use burn::tensor::TensorData;
    use burn::tensor::activation;

    fn tensor_2d(data: Vec<f32>, rows: usize, cols: usize) -> Tensor<2> {
        let device = Device::flex();
        Tensor::from_data(TensorData::new(data, vec![rows, cols]), &device)
    }

    #[test]
    fn cross_entropy_zero_on_identity() {
        // CE(p, log p) when the distribution is one-hot is exactly 0 (log 1).
        let target = Probs::new(tensor_2d(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3));
        let logits = tensor_2d(vec![10.0, -10.0, -10.0, -10.0, 10.0, -10.0], 2, 3);
        let log_p = LogProbs::new(activation::log_softmax(logits, 1));
        let loss = categorical_cross_entropy_per_sample(target, log_p)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 loss");
        assert_eq!(
            loss.len(),
            2,
            "loss must be unreduced, one value per sample"
        );
        for (n, l) in loss.iter().enumerate() {
            assert!(l.abs() < 1e-4, "expected ~0 loss at sample {n}, got {l}");
        }
    }

    #[test]
    fn cross_entropy_is_unreduced_over_batch() {
        // The return must carry the batch axis: a 4-row input yields 4 values,
        // and their mean must equal the pre-ADR-0050 reduced-in-callee value.
        let batch = 4;
        let target = Probs::new(tensor_2d(
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0],
            batch,
            3,
        ));
        let logits = tensor_2d(
            vec![
                0.3, -0.1, 0.7, -0.4, 1.2, 0.0, 0.9, 0.2, -0.6, 0.1, 0.5, -0.2,
            ],
            batch,
            3,
        );
        let log_p = LogProbs::new(activation::log_softmax(logits, 1));
        let per_sample = categorical_cross_entropy_per_sample(target, log_p);
        assert_eq!(
            per_sample.dims(),
            [batch],
            "per-sample loss must have shape [batch]"
        );

        let values = per_sample
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 loss");
        #[allow(clippy::cast_precision_loss)]
        let manual_mean = values.iter().sum::<f32>() / batch as f32;
        let reduced = per_sample
            .mean()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 loss")[0];
        assert!(
            (manual_mean - reduced).abs() < 1e-6,
            "caller-side mean {reduced} must match the manual mean {manual_mean}"
        );
    }

    /// Reads a `[batch]` loss tensor to a host `Vec<f32>`.
    fn to_vec(t: Tensor<1>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 loss")
    }

    /// Builds `predicted_log_probs` from explicit probabilities by taking their
    /// natural log — the exact log-probs the KL formula expects.
    fn log_of(probs: Vec<f32>, rows: usize, cols: usize) -> LogProbs {
        LogProbs::new(tensor_2d(probs, rows, cols).log())
    }

    #[test]
    fn kl_matches_hand_computed_values() {
        // Sample A: t = [0.5, 0.5], p = [0.6, 0.4].
        //   `$\text{CE}_A = -(0.5\ln 0.6 + 0.5\ln 0.4) = 0.71355818$`
        //   H_A  = ln 2 = 0.69314718
        //   `$\text{KL}_A = \text{CE}_A - H_A = 0.02041100$`
        // Sample B: t = [0.9, 0.1], p = [0.7, 0.3].
        //   `$\text{CE}_B = -(0.9\ln 0.7 + 0.1\ln 0.3) = 0.44140473$`
        //   `$H_B = -(0.9\ln 0.9 + 0.1\ln 0.1) = 0.32508297$`
        //   `$\text{KL}_B = \text{CE}_B - H_B = 0.11632176$`
        let target = Probs::new(tensor_2d(vec![0.5, 0.5, 0.9, 0.1], 2, 2));
        let log_p = log_of(vec![0.6, 0.4, 0.7, 0.3], 2, 2);
        let kl = to_vec(categorical_kl_per_sample(target, log_p));
        assert!(
            (kl[0] - 0.020_411_0).abs() < 1e-4,
            "KL_A must equal the hand-computed 0.0204110, got {}",
            kl[0]
        );
        assert!(
            (kl[1] - 0.116_321_76).abs() < 1e-4,
            "KL_B must equal the hand-computed 0.1163218, got {}",
            kl[1]
        );
    }

    /// The load-bearing test: CE and KL must **rank the two transitions in
    /// opposite order**, so a future "simplification" back to CE-as-priority
    /// changes replay ranking and fails here.
    ///
    /// With the samples above, `CE_A (0.714) > CE_B (0.441)` but
    /// `KL_A (0.020) < KL_B (0.116)`: cross-entropy would prioritize A, the KL
    /// Rainbow specifies prioritizes B. The inversion is driven entirely by the
    /// per-sample target entropy `H(t)`, which CE ignores.
    #[test]
    fn kl_and_ce_rank_transitions_in_opposite_order() {
        let target = Probs::new(tensor_2d(vec![0.5, 0.5, 0.9, 0.1], 2, 2));
        let log_p = log_of(vec![0.6, 0.4, 0.7, 0.3], 2, 2);
        let ce = to_vec(categorical_cross_entropy_per_sample(
            target.clone(),
            log_p.clone(),
        ));
        let kl = to_vec(categorical_kl_per_sample(target, log_p));
        assert!(
            ce[0] > ce[1],
            "cross-entropy ranks sample A above B: {} vs {}",
            ce[0],
            ce[1]
        );
        assert!(
            kl[0] < kl[1],
            "KL ranks sample B above A — the opposite order: {} vs {}",
            kl[0],
            kl[1]
        );
    }

    #[test]
    fn kl_equals_ce_for_a_one_hot_target() {
        // A one-hot target has H(t) = 0, so KL = CE exactly — and the exact-zero
        // atom must contribute 0, not NaN, to the entropy term.
        let target = Probs::new(tensor_2d(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3));
        let log_p = log_of(vec![0.8, 0.1, 0.1, 0.2, 0.5, 0.3], 2, 3);
        let ce = to_vec(categorical_cross_entropy_per_sample(
            target.clone(),
            log_p.clone(),
        ));
        let kl = to_vec(categorical_kl_per_sample(target, log_p));
        for (n, (k, c)) in kl.iter().zip(&ce).enumerate() {
            assert!(
                k.is_finite(),
                "KL must be finite despite zero atoms (sample {n})"
            );
            assert!(
                (k - c).abs() < 1e-5,
                "one-hot target ⇒ H(t) = 0 ⇒ KL == CE (sample {n}): {k} vs {c}"
            );
        }
    }

    #[test]
    fn kl_is_nonnegative_and_zero_on_identity() {
        // `$D_{KL}(t \Vert t) = 0$`, and `$\text{KL} \geq 0$` for any distributions.
        let raw_target = tensor_2d(vec![0.2, 0.3, 0.5, 0.6, 0.1, 0.3], 2, 3);
        let target = Probs::new(raw_target.clone());
        let identical = to_vec(categorical_kl_per_sample(
            target.clone(),
            LogProbs::new(raw_target.log()),
        ));
        for (n, k) in identical.iter().enumerate() {
            assert!(k.abs() < 1e-5, "KL(t ‖ t) must be ~0 (sample {n}), got {k}");
        }
        let log_p = log_of(vec![0.3, 0.3, 0.4, 0.2, 0.5, 0.3], 2, 3);
        let kl = to_vec(categorical_kl_per_sample(target, log_p));
        for (n, k) in kl.iter().enumerate() {
            assert!(*k >= -1e-6, "KL must be non-negative (sample {n}), got {k}");
        }
    }

    #[test]
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn cross_entropy_nonnegative_on_uniform() {
        // For any valid probability distributions, CE `$\geq$` 0.
        let n = 4;
        let batch = 3;
        let target = Probs::new(tensor_2d(vec![1.0 / n as f32; batch * n], batch, n));
        let logits = tensor_2d(
            vec![
                0.5, -0.2, 1.1, -0.7, 0.0, 0.9, -1.3, 0.4, -0.5, 0.2, 0.8, -0.1,
            ],
            batch,
            n,
        );
        let log_p = LogProbs::new(activation::log_softmax(logits, 1));
        let losses = categorical_cross_entropy_per_sample(target, log_p)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 loss");
        assert_eq!(losses.len(), batch, "one loss value per batch element");
        for loss in losses {
            assert!(
                loss >= 0.0,
                "cross-entropy must be non-negative, got {loss}"
            );
            assert!(loss.is_finite(), "cross-entropy must be finite, got {loss}");
        }
    }

    #[test]
    fn cross_entropy_backward_matches_analytical_logit_gradient() {
        // For CE(t, log_softmax(z)), d(mean CE)/dz = (softmax(z) - t) / batch.
        let device = Device::flex().autodiff();
        let target_raw = Tensor::<2>::from_data(
            TensorData::new(vec![0.7_f32, 0.2, 0.1, 0.1, 0.3, 0.6], vec![2, 3]),
            &device,
        );
        let logits = Tensor::<2>::from_data(
            TensorData::new(vec![0.5_f32, -0.2, 0.1, -0.4, 0.8, 0.2], vec![2, 3]),
            &device,
        )
        .require_grad();
        let probs = activation::softmax(logits.clone().inner(), 1);
        let expected: Vec<f32> = ((probs - target_raw.clone().inner()) / 2.0)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("expected grads");

        let log_p = LogProbs::new(activation::log_softmax(logits.clone(), 1));
        let loss = categorical_cross_entropy_per_sample(Probs::new(target_raw), log_p).mean();
        let grads = loss.backward();
        let actual: Vec<f32> = logits
            .grad(&grads)
            .expect("logits must receive a gradient")
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("actual grads");

        assert!(
            actual.iter().all(|g| g.is_finite()),
            "every gradient element must be finite: {actual:?}"
        );
        assert!(
            actual.iter().any(|g| g.abs() > 1e-4),
            "gradients must be non-zero for mismatched distributions: {actual:?}"
        );
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 1e-5, "CE grad[{i}] expected {e}, got {a}");
        }
    }

    #[test]
    fn kl_backward_matches_cross_entropy_logit_gradient() {
        // Because H(target) is constant w.r.t. logits, dKL/dz == dCE/dz.
        let device = Device::flex().autodiff();
        let target_raw = Tensor::<2>::from_data(
            TensorData::new(vec![0.7_f32, 0.2, 0.1, 0.1, 0.3, 0.6], vec![2, 3]),
            &device,
        );
        let logits = Tensor::<2>::from_data(
            TensorData::new(vec![0.5_f32, -0.2, 0.1, -0.4, 0.8, 0.2], vec![2, 3]),
            &device,
        )
        .require_grad();
        let probs = activation::softmax(logits.clone().inner(), 1);
        let expected: Vec<f32> = ((probs - target_raw.clone().inner()) / 2.0)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("expected grads");

        let log_p = LogProbs::new(activation::log_softmax(logits.clone(), 1));
        let loss = categorical_kl_per_sample(Probs::new(target_raw), log_p).mean();
        let grads = loss.backward();
        let actual: Vec<f32> = logits
            .grad(&grads)
            .expect("logits must receive a gradient")
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("actual grads");

        assert!(
            actual.iter().all(|g| g.is_finite()),
            "every KL gradient element must be finite: {actual:?}"
        );
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 1e-5, "KL grad[{i}] expected {e}, got {a}");
        }
    }

    #[test]
    #[should_panic(expected = "target_probs shape")]
    fn cross_entropy_panics_on_shape_mismatch() {
        let target = Probs::new(tensor_2d(vec![0.5, 0.5, 0.5, 0.5], 2, 2));
        let log_p = log_of(vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 2, 3);
        let _ = categorical_cross_entropy_per_sample(target, log_p);
    }

    #[test]
    #[should_panic(expected = "target_probs shape")]
    fn kl_panics_on_shape_mismatch() {
        let target = Probs::new(tensor_2d(vec![0.5, 0.5], 1, 2));
        let log_p = log_of(vec![0.5, 0.5, 0.5, 0.5], 2, 2);
        let _ = categorical_kl_per_sample(target, log_p);
    }
}
