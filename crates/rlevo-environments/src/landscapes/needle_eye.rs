//! Needle-Eye function — extreme-precision failure-demonstration benchmark.
//!
//! ```math
//! f(x) =
//! \begin{cases}
//!   1 & \text{if } |x_i| \leq 10^{-4} \text{ for all } i \\
//!   \sum_i (100 + |x_i|) \cdot \mathbb{1}[|x_i| > 10^{-4}] & \text{otherwise}
//! \end{cases}
//! ```
//! Global minimum `$f^* = 1$` on a hypercube of side `$2 \times 10^{-4}$` centred at the
//! origin, boundary included. Outside that needle the value is `$> 100$`. Piecewise and
//! **non-differentiable**; there is no gradient information to exploit.
//!
//! A coordinate that is `NaN` is outside the needle: no comparison holds for
//! it, so it is not inside, and its penalty term `$100 + |x_i|$` is `NaN`. The
//! value is then `NaN`, as it is for every other landscape here, and never a
//! number below `$f^*$`. An infinite coordinate gives `$+\infty$`.
//!
//! Evaluated over `$[-10, 10]^n$`. For `$n \geq 2$` the optimal region is
//! astronomically small (volume fraction `$\approx 10^{-10}$` at `$n = 2$`), so this is a
//! failure-demonstration function, not a solvable test. Requires `$n \geq 1$`.

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Needle-Eye function evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Needle {
    /// Number of input dimensions.
    dim: usize,
}

impl Needle {
    /// Half-width of the optimal needle: `$|x_i| \leq \text{EYE}$` is "inside".
    pub const EYE: f64 = 1e-4;

    /// Creates a `dim`-dimensional Needle-Eye evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: the "inside the eye" predicate
    /// `$\forall i.\ |x_i| \leq \text{EYE}$` is vacuously true over an empty coordinate set, so
    /// every point returns the global minimum `$f^* = 1$` and the needle can never
    /// be missed.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Needle";
        config::nonzero(C, "dim", dim)?;
        Ok(Self { dim })
    }

    /// Number of input dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Recommended search domain for each coordinate.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (-10.0, 10.0)
    }

    /// Whether one coordinate is inside the needle, boundary included.
    ///
    /// `false` for `NaN`, for which no comparison holds.
    fn in_eye(xi: f64) -> bool {
        xi.abs() <= Self::EYE
    }
}

impl Landscape for Needle {
    /// Evaluate the Needle-Eye function at `x`.
    ///
    /// Returns `NaN` if any coordinate is `NaN`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        // non-differentiable; gradient-based agents cannot optimize this function.
        //
        // Both branches read one predicate, so "outside" is exactly "not
        // inside" and the penalty sum is never empty. Two separate comparisons
        // (`<= EYE` here, `> EYE` in the filter) are both false for NaN: the
        // coordinate is then in neither set, and a point whose only outside
        // coordinate is NaN sums nothing and scores 0, below the minimum.
        if x.iter().copied().all(Self::in_eye) {
            1.0
        } else {
            x.iter()
                .filter(|&&xi| !Self::in_eye(xi))
                .map(|xi| 100.0 + xi.abs())
                .sum()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Needle::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Needle::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_known_location() {
        // Inside the needle, f = 1 (the minimum).
        let n = Needle::new(3).expect("dim >= 1");
        assert_relative_eq!(n.evaluate(&[0.0, 0.0, 0.0]), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        let n = Needle::new(1).expect("dim >= 1");
        assert!(
            n.evaluate(&[1.0]) > 1.0,
            "value outside the needle must exceed the minimum 1"
        );
    }

    #[test]
    fn inside_eye_gives_one() {
        let n = Needle::new(3).expect("dim >= 1");
        assert_relative_eq!(n.evaluate(&[0.0, 0.0, 0.0]), 1.0, epsilon = 1e-12);
        assert_relative_eq!(n.evaluate(&[5e-5, -5e-5, 0.0]), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn outside_eye_gives_penalty() {
        let n = Needle::new(1).expect("dim >= 1");
        // |1.0| > EYE, so f = 100 + 1.0 = 101.0.
        assert_relative_eq!(n.evaluate(&[1.0]), 101.0, epsilon = 1e-10);
    }

    #[test]
    fn exact_boundary_stays_at_minimum() {
        // A point exactly on the boundary |x_i| = EYE is inside the eye, so
        // f = 1 — never below the global minimum.
        let n = Needle::new(2).expect("dim >= 1");
        assert_relative_eq!(
            n.evaluate(&[Needle::EYE, -Needle::EYE]),
            1.0,
            epsilon = 1e-12
        );
    }

    /// A `NaN` coordinate is in neither "inside" nor "greater than `EYE`".
    /// Dropped from the penalty sum, it left `[NaN]` scoring `0`, below the
    /// global minimum, and `[NaN, 5]` scoring as if the point were `[5]`.
    #[test]
    fn a_nan_coordinate_gives_nan_wherever_it_sits() {
        for dim in 1..=3 {
            let n = Needle::new(dim).expect("dim >= 1");
            // The other coordinates inside the eye, on its boundary, outside.
            for fill in [0.0, Needle::EYE, 5.0] {
                for i in 0..dim {
                    let mut x = vec![fill; dim];
                    x[i] = f64::NAN;
                    let f = n.evaluate(&x);
                    assert!(f.is_nan(), "f({x:?}) must be NaN, got {f}");
                }
            }
        }
    }

    #[test]
    fn an_infinite_coordinate_gives_positive_infinity() {
        let n = Needle::new(2).expect("dim >= 1");
        for bad in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(n.evaluate(&[bad, 0.0]), f64::INFINITY);
            assert_eq!(n.evaluate(&[5.0, bad]), f64::INFINITY);
        }
    }

    /// Only the coordinates outside the eye are penalised; one inside adds
    /// nothing, not its own `100 + |x_i|`.
    #[test]
    fn a_coordinate_inside_the_eye_adds_no_penalty() {
        let n = Needle::new(3).expect("dim >= 1");
        assert_relative_eq!(n.evaluate(&[5.0, 0.0, -2.0]), 207.0, epsilon = 1e-10);
        assert_relative_eq!(
            n.evaluate(&[Needle::EYE, 5.0, -Needle::EYE]),
            105.0,
            epsilon = 1e-10
        );
    }

    /// No finite point scores below the global minimum.
    #[test]
    fn no_finite_point_scores_below_the_minimum() {
        let n = Needle::new(2).expect("dim >= 1");
        let grid = [
            -10.0,
            -1.0,
            -1.1e-4,
            -Needle::EYE,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            Needle::EYE,
            1.1e-4,
            1.0,
            10.0,
        ];
        for a in grid {
            for b in grid {
                let f = n.evaluate(&[a, b]);
                assert!(f >= 1.0, "f([{a}, {b}]) = {f} is below f* = 1");
            }
        }
    }

    #[test]
    fn just_outside_eye_gives_penalty() {
        let n = Needle::new(1).expect("dim >= 1");
        let x = 1.1e-4_f64; // just outside the eye
        assert!(n.evaluate(&[x]) > 1.0);
    }
}
