//! Gaussian exploration noise for DDPG.
//!
//! `CleanRL`'s `ddpg_continuous_action.py` defaults to additive Gaussian noise
//! rather than the Ornstein–Uhlenbeck process of the original paper; it is
//! simpler to reason about, stateless, and empirically no worse on Gym
//! continuous-control tasks. [`GaussianNoise`] is a thin newtype over the
//! standard deviation that knows how to add noise to an action row and clip
//! the result back into the valid action range.

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

// todo! consider moving GaussianNoise to utils

/// Per-component Gaussian exploration noise with a fixed standard deviation.
#[derive(Clone, Copy, Debug)]
pub struct GaussianNoise {
    sigma: f32,
}

impl GaussianNoise {
    /// Creates a new noise sampler with standard deviation `sigma`.
    ///
    /// `sigma = 0.0` disables exploration and makes [`apply_into`](Self::apply_into) a
    /// pure clip (useful for evaluation rollouts).
    /// # Panics
    ///
    /// Panics if `sigma` is not finite or is negative. Both are rejected at
    /// construction so a bad exploration scale surfaces here rather than as
    /// silent `NaN` actions later in the rollout.
    #[must_use]
    pub fn new(sigma: f32) -> Self {
        assert!(sigma.is_finite(), "sigma must be finite");
        assert!(sigma >= 0.0, "sigma must be non-negative, got {sigma}");
        Self { sigma }
    }

    /// The current standard deviation.
    #[must_use]
    pub fn sigma(self) -> f32 {
        self.sigma
    }

    /// Adds independent `$\mathcal{N}(0, \sigma^2)$` noise to each component of `mean`, clips the
    /// result into `[low[i], high[i]]`, and writes into `out` without allocating.
    ///
    /// # Panics
    ///
    /// Panics if `mean`, `low`, `high`, and `out` do not all have the same length.
    // `rand`'s standard-normal sampler yields f64; the action slice is f32.
    // Narrowing to the action's dtype is the intent, and the sample is finite
    // by construction.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn apply_into<R: Rng + ?Sized>(
        self,
        mean: &[f32],
        low: &[f32],
        high: &[f32],
        out: &mut [f32],
        rng: &mut R,
    ) {
        assert_eq!(mean.len(), low.len(), "mean/low length mismatch");
        assert_eq!(mean.len(), high.len(), "mean/high length mismatch");
        assert_eq!(mean.len(), out.len(), "mean/out length mismatch");
        let normal = StandardNormal;
        for (dst, ((&m, &lo), &hi)) in out
            .iter_mut()
            .zip(mean.iter().zip(low.iter()).zip(high.iter()))
        {
            let eps: f64 = normal.sample(rng);
            let noisy = m + self.sigma * (eps as f32);
            *dst = noisy.clamp(lo, hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn test_gaussian_noise_zero_sigma_is_identity_then_clip() {
        let noise = GaussianNoise::new(0.0);
        let mut rng = StdRng::seed_from_u64(42);
        let mut out = [0.0_f32; 2];
        noise.apply_into(&[0.3, -0.7], &[-1.0, -1.0], &[1.0, 1.0], &mut out, &mut rng);
        assert_eq!(
            out,
            [0.3, -0.7],
            "zero sigma must leave in-bounds mean unchanged"
        );
    }

    #[test]
    fn test_gaussian_noise_respects_clip_bounds() {
        // Huge sigma → noise will frequently exceed bounds; every emitted
        // component must still land inside [low, high].
        let noise = GaussianNoise::new(100.0);
        let mut rng = StdRng::seed_from_u64(7);
        let mean = [0.0_f32; 4];
        let low = [-2.0, -1.0, -0.5, -3.0];
        let high = [2.0, 1.0, 0.5, 3.0];
        let mut out = [0.0_f32; 4];
        for _ in 0..1_000 {
            noise.apply_into(&mean, &low, &high, &mut out, &mut rng);
            for (i, v) in out.iter().enumerate() {
                assert!(*v >= low[i] && *v <= high[i], "bound {i}: value {v}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "sigma must be non-negative")]
    fn test_gaussian_noise_rejects_negative_sigma() {
        let _ = GaussianNoise::new(-0.1);
    }

    #[test]
    #[should_panic(expected = "mean/low length mismatch")]
    fn test_gaussian_noise_rejects_length_mismatch() {
        let noise = GaussianNoise::new(0.1);
        let mut rng = StdRng::seed_from_u64(0);
        let mut out = [0.0_f32; 2];
        noise.apply_into(&[0.0, 1.0], &[-1.0], &[1.0, 1.0], &mut out, &mut rng);
    }

    #[test]
    #[should_panic(expected = "mean/out length mismatch")]
    fn test_gaussian_noise_apply_into_rejects_out_length_mismatch() {
        let noise = GaussianNoise::new(0.1);
        let mut rng = StdRng::seed_from_u64(0);
        let mut out = [0.0_f32; 1];
        noise.apply_into(&[0.0, 1.0], &[-1.0, -1.0], &[1.0, 1.0], &mut out, &mut rng);
    }
}
