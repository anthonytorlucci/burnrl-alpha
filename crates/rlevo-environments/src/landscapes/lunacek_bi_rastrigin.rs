//! Lunacek bi-Rastrigin function (Lunacek 2008, unrotated) — competing basins.
//!
//! This is the original unrotated canonical form. The BBOB/COCO suite lists it
//! as f24 but adds orthogonal rotation and ill-conditioning transforms on top of
//! this body; those are intentionally omitted here.
//!
//! ```math
//! f(x) = \min\left[ \sum_i (x_i - \mu_1)^2,\; d n + s \sum_i (x_i - \mu_2)^2 \right]
//!        + 10 \sum_i \left\{ 1 - \cos[2\pi (x_i - \mu_1)] \right\}
//! ```
//! with `$\mu_1 = 2.5$`, `$d = 1$`, `$s = 1 - 1/(2\sqrt{n+20} - 8.2)$`, and
//! `$\mu_2 = -\sqrt{(\mu_1^2 - d)/s}$`. Global minimum `$f^* = 0$` at `$x_i = \mu_1 = 2.5$`.
//!
//! The function pairs two Sphere funnels — a narrow global one at `$\mu_1$` and a
//! wide deceptive one at `$\mu_2$` that occupies most of the search volume — with a
//! Rastrigin oscillation. Large-population EAs distribute members proportional
//! to basin volume, biasing the majority toward the wrong funnel.
//!
//! Evaluated over `$[-5.12, 5.12]^n$`. The `$\min(\cdot,\cdot)$` is non-differentiable on the
//! hypersurface where its two arguments are equal. Requires `$n \geq 2$`.

use std::f64::consts::PI;

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Global-funnel centre `$\mu_1$`.
const MU1: f64 = 2.5;
/// Depth offset `d` of the deceptive funnel.
const D: f64 = 1.0;

/// Lunacek bi-Rastrigin function evaluator with configurable dimensionality.
///
/// The depth-scaling `s` and deceptive-funnel centre `$\mu_2$` are derived from `n` on demand (see
/// [`s`](Self::s) / [`mu2`](Self::mu2)) because they require a `sqrt`, which cannot run in a
/// `const fn` constructor. Both are total only because [`new`](Self::new) rejects `dim < 2`: `s` is
/// non-positive below `n = 2`, which would send `$\mu_2$` through the square root of a negative
/// number.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct LunacekBiRastrigin {
    /// Number of input dimensions. Always `$\geq 2$` — enforced by [`LunacekBiRastrigin::new`].
    dim: usize,
}

impl LunacekBiRastrigin {
    /// Creates a `dim`-dimensional Lunacek bi-Rastrigin evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim < 2`. The depth-scaling parameter
    /// `$s = 1 - 1/(2\sqrt{n+20} - 8.2)$` is non-positive for `$n < 2$` (`$s(0) \approx -0.344$`,
    /// `$s(1) \approx -0.036$`), which makes `$\mu_2 = -\sqrt{(\mu_1^2 - d)/s}$` the square root of a
    /// negative number — i.e. `NaN`, propagated silently through
    /// [`evaluate`](Self::evaluate) with no panic and no diagnostic. This bound is
    /// *derived* from the closed-form `s(n)` used by the BBOB/COCO benchmark suite
    /// (Hansen, Finck, Ros & Auger, "Real-Parameter Black-Box Optimization
    /// Benchmarking 2009," INRIA RR-6829); Lunacek, Whitley & Sutton's original
    /// PPSN X (2008) paper leaves `s` a free parameter in `[0.2, 1.4]` rather than
    /// a function of `n`, and neither source states this non-positivity bound
    /// explicitly.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "LunacekBiRastrigin";
        config::at_least(C, "dim", dim, 2)?;
        Ok(Self { dim })
    }

    /// Number of input dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Depth-scaling parameter `$s = 1 - 1/(2\sqrt{n+20} - 8.2)$`.
    ///
    /// Always strictly positive: `s` crosses zero between `$n = 1$` (`$\approx -0.036$`) and
    /// `$n = 2$` (`$\approx +0.153$`), and [`new`](Self::new) rejects `dim < 2`.
    #[must_use]
    pub fn s(&self) -> f64 {
        1.0 - 1.0 / (2.0 * (self.dim as f64 + 20.0).sqrt() - 8.2)
    }

    /// Deceptive-funnel centre `$\mu_2 = -\sqrt{(\mu_1^2 - d)/s}$`.
    ///
    /// Always finite: [`s`](Self::s) is positive for every constructible `dim`, so
    /// the radicand `$(\mu_1^2 - d)/s$` is positive and the `sqrt` is real.
    #[must_use]
    pub fn mu2(&self) -> f64 {
        Self::mu2_for(self.s())
    }

    /// `$\mu_2$` for a depth-scaling `s` already in hand, so a caller that
    /// needs both computes `s` once.
    fn mu2_for(s: f64) -> f64 {
        -((MU1 * MU1 - D) / s).sqrt()
    }

    /// Recommended search domain for each coordinate.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (-5.12, 5.12)
    }
}

impl Landscape for LunacekBiRastrigin {
    /// Evaluate the Lunacek bi-Rastrigin function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        let n = self.dim as f64;
        let s = self.s();
        let mu2 = Self::mu2_for(s);

        let funnel1: f64 = x.iter().map(|xi| (xi - MU1).powi(2)).sum();
        let funnel2: f64 = D * n + s * x.iter().map(|xi| (xi - mu2).powi(2)).sum::<f64>();
        // non-differentiable where funnel1 == funnel2
        let rastrigin: f64 = x
            .iter()
            .map(|xi| 1.0 - (2.0 * PI * (xi - MU1)).cos())
            .sum::<f64>();

        funnel1.min(funnel2) + 10.0 * rastrigin
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn global_minimum_at_known_location() {
        let f = LunacekBiRastrigin::new(4).expect("dim >= 2");
        assert_relative_eq!(f.evaluate(&[MU1; 4]), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        let f = LunacekBiRastrigin::new(3).expect("dim >= 2");
        assert!(
            f.evaluate(&[0.0; 3]) > 0.0,
            "value away from μ₁ must exceed the minimum 0"
        );
    }

    #[test]
    fn global_minimum_at_mu1() {
        let f = LunacekBiRastrigin::new(5).expect("dim >= 2");
        assert_relative_eq!(f.evaluate(&[2.5; 5]), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn s_parameter_positive() {
        for n in 2..=50 {
            let f = LunacekBiRastrigin::new(n).expect("dim >= 2");
            assert!(f.s() > 0.0, "s must be positive for n={n}");
        }
    }

    /// The funnel parameters are the reason `dim >= 2` is a *construction* invariant: `s` goes
    /// non-positive below `n = 2`, and `mu2` then takes the square root of a negative number and
    /// yields NaN with no panic. Pin both at the boundary dimension, where `s` is smallest and
    /// closest to the zero crossing (`$s(2) \approx 0.153$`).
    #[test]
    fn funnel_parameters_finite_at_minimum_dim() {
        let f = LunacekBiRastrigin::new(2).expect("dim >= 2");
        assert!(
            f.s() > 0.0,
            "s must be positive at the minimum dim, got {}",
            f.s()
        );
        assert!(
            f.mu2().is_finite(),
            "mu2 must be finite at the minimum dim, got {}",
            f.mu2()
        );
        assert!(f.mu2() < 0.0, "mu2 is the negative root by definition");
        // The whole surface stays finite too — no NaN leaks into evaluate.
        assert!(f.evaluate(&[0.0, 0.0]).is_finite());
    }

    /// The funnel parameters and the surface against values worked out
    /// independently of this file, in Python's `math` with the module's
    /// formulas. `s(5)` is exactly `4/9`: `2 * sqrt(25) - 8.2 = 1.8`.
    #[test]
    fn funnel_parameters_and_surface_match_reference_values() {
        let f2 = LunacekBiRastrigin::new(2).expect("dim >= 2");
        assert_relative_eq!(f2.s(), 0.153_139_136_818_552_85, max_relative = 1e-14);
        assert_relative_eq!(f2.mu2(), -5.855_130_165_030_325, max_relative = 1e-14);
        // The two funnels tie at the origin for every n, since
        // d n + s n mu2^2 = n mu1^2 by the definition of mu2: 12.5 here. The
        // Rastrigin term adds 10 * 2 * (1 - cos(-5 pi)) = 40.
        assert_relative_eq!(f2.evaluate(&[0.0, 0.0]), 52.5, max_relative = 1e-12);

        let f5 = LunacekBiRastrigin::new(5).expect("dim >= 2");
        assert_relative_eq!(f5.s(), 4.0 / 9.0, max_relative = 1e-14);
        assert_relative_eq!(f5.mu2(), -3.436_931_771_216_879, max_relative = 1e-14);
    }

    /// `evaluate` uses the same `mu2` the accessor reports: at `x_i = mu2`
    /// the deceptive funnel's quadratic vanishes and leaves its depth `d n`.
    #[test]
    fn deceptive_funnel_bottoms_out_at_mu2() {
        for n in [2_usize, 3, 10, 30] {
            let f = LunacekBiRastrigin::new(n).expect("dim >= 2");
            let mu2 = f.mu2();
            #[allow(clippy::cast_precision_loss)]
            let nf = n as f64;
            let rastrigin = 10.0 * nf * (1.0 - (2.0 * PI * (mu2 - MU1)).cos());
            assert_relative_eq!(
                f.evaluate(&vec![mu2; n]),
                D * nf + rastrigin,
                max_relative = 1e-12
            );
        }
    }

    #[test]
    fn new_rejects_dim_one() {
        // `$s(1) \approx -0.036 \Rightarrow \text{mu2} = -\sqrt{\text{negative}}$` = `NaN`,
        // silently.
        assert!(LunacekBiRastrigin::new(1).is_err());
    }

    #[test]
    fn new_rejects_dim_zero() {
        // `$s(0) \approx -0.344 \Rightarrow$` same `NaN` hole.
        assert!(LunacekBiRastrigin::new(0).is_err());
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(LunacekBiRastrigin::new(7).expect("dim >= 2").dim(), 7);
    }
}
