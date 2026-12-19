//! Concatenated trap — a deceptive, additively decomposable binary landscape.
//!
//! The genome is `$\text{num\_blocks} \cdot \text{block\_size}$` binary genes, partitioned into
//! contiguous, non-overlapping blocks of `k = block_size` bits each. Genes are interpreted as bits
//! via a `>= 0.5` threshold; a `NaN` gene is no bit, and the cost of a genome that has one is `NaN`.
//! Each block contributes a cost that depends only on its *unitation* `u`
//! (the number of 1-bits in the block), and the total objective is the sum across blocks:
//!
//! ```math
//! \text{cost}(u) =
//! \begin{cases}
//!   0     & \text{if } u = k \text{ (all-ones block)} \\
//!   u + 1 & \text{otherwise}
//! \end{cases}
//! ```
//!
//! For a trap of order `k = 5`, the per-block cost table is:
//!
//! | unitation `u` | 0 | 1 | 2 | 3 | 4 | 5 |
//! |---------------|---|---|---|---|---|---|
//! | `cost(u)`     | 1 | 2 | 3 | 4 | 5 | 0 |
//!
//! This is a *minimisation* problem (lower is better), consistent with the
//! convention used throughout `rlevo-evolution`. The **global optimum** is the
//! all-ones genome with total cost `0`. There is a strong **deceptive local
//! optimum** at the all-zeros genome with total cost `num_blocks`: from
//! all-zeros, flipping any single bit to `1` lifts that block from `cost(0) = 1`
//! to `cost(1) = 2`, so every Hamming-1 neighbour is strictly worse. The cost
//! gradient over a block therefore points *away* from the all-ones optimum for
//! every unitation below `k`.
//!
//! # Deception and EDAs
//!
//! Univariate estimation-of-distribution algorithms (UMDA, PBIL, cGA) model
//! each gene's marginal `P(x_i = 1)` independently. Because the trap rewards
//! the all-zeros block at every unitation except the very last, the marginal
//! statistics of selected individuals push each bit toward `0` — the univariate
//! model cannot represent the higher-order dependency that "all `k` bits must
//! flip together" to reach the optimum. Such algorithms reliably converge to
//! the all-zeros deceptive optimum. Models that capture inter-gene structure
//! (MIMIC's dependency chain, the Bayesian Optimization Algorithm) are required
//! to solve order-`k` traps, which is precisely why concatenated traps are the
//! canonical benchmark for multivariate EDAs.
//!
//! # References
//!
//! - Deb, K. & Goldberg, D. E. (1992). "Analyzing deception in trap functions."
//!   *Foundations of Genetic Algorithms 2*, 93–108 — origin of trap-function
//!   deception analysis via GA schema theory; does not itself discuss UMDA,
//!   PBIL, or cGA, which postdate it.
//! - Baluja, S. (1994). "Population-Based Incremental Learning: A Method for
//!   Integrating Genetic Search Based Function Optimization and Competitive
//!   Learning." Tech. report CMU-CS-94-163 — introduces PBIL.
//! - Mühlenbein, H. & Paaß, G. (1996). "From recombination of genes to the
//!   estimation of distributions I: Binary parameters." *PPSN IV*, 178–187 —
//!   introduces UMDA.
//! - Harik, G. R., Lobo, F. G. & Goldberg, D. E. (1999). "The compact genetic
//!   algorithm." *IEEE Trans. Evolutionary Computation*, 3(4), 287–297 —
//!   introduces cGA.
//! - Pelikan, M., Goldberg, D. E. & Cantú-Paz, E. (1999). "BOA: The Bayesian
//!   Optimization Algorithm." *Proceedings of GECCO-99*, 525–532.

use rlevo_core::config::{self, ConfigError, ConstraintKind};
use rlevo_core::fitness::Landscape;

/// Concatenated trap evaluator: `num_blocks` order-`block_size` traps.
///
/// Construct with [`new`](Self::new), which rejects the degenerate
/// configurations (see its `# Errors` section); the fields are private so a
/// constructed value always has a well-defined, non-zero
/// [`dim`](Self::dim).
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ConcatenatedTrap {
    /// Number of contiguous, non-overlapping trap blocks. Always non-zero.
    num_blocks: usize,
    /// Trap order `k` — the number of bits in each block. Always non-zero.
    block_size: usize,
}

impl ConcatenatedTrap {
    /// Creates a concatenated trap of `num_blocks` blocks, each an order-`block_size` trap.
    ///
    /// # Errors
    ///
    /// - [`ConstraintKind::Zero`] when `num_blocks == 0` or `block_size == 0`:
    ///   either yields a zero-dimensional genome, and a zero `block_size` also
    ///   makes [`evaluate`](Self::evaluate) partition with `chunks_exact(0)`
    ///   (a panic) while scoring an empty genome at the *optimum* cost `0` —
    ///   a misconfigured run would read as "solved".
    /// - [`ConstraintKind::Custom`] when `$\text{num\_blocks} \cdot \text{block\_size}$` overflows
    ///   `usize`: the genome dimension cannot be represented, so
    ///   [`dim`](Self::dim) has no correct answer to return.
    pub fn new(num_blocks: usize, block_size: usize) -> Result<Self, ConfigError> {
        const C: &str = "ConcatenatedTrap";
        config::nonzero(C, "num_blocks", num_blocks)?;
        config::nonzero(C, "block_size", block_size)?;
        if num_blocks.checked_mul(block_size).is_none() {
            return Err(ConfigError {
                config: C,
                field: "num_blocks",
                kind: ConstraintKind::Custom("num_blocks * block_size must not overflow usize"),
            });
        }
        Ok(Self {
            num_blocks,
            block_size,
        })
    }

    /// Total genome dimension: `$\text{num\_blocks} \cdot \text{block\_size}$`. Always non-zero.
    ///
    /// The multiplication cannot overflow: [`new`](Self::new) rejects any
    /// `(num_blocks, block_size)` whose product exceeds `usize`, and the fields
    /// are private, so no other value can exist.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.num_blocks * self.block_size
    }

    /// Recommended search domain for each coordinate: the binary box `[0, 1]`.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }

    /// Per-block trap cost for a block of unitation `u` (count of 1-bits).
    ///
    /// Returns `0` when the block is all-ones (`u == block_size`), otherwise
    /// `u + 1`. This is the deceptive trap: cost rises with unitation right up
    /// until the final, rewarding all-ones configuration.
    const fn block_cost(block_size: usize, u: usize) -> usize {
        if u == block_size { 0 } else { u + 1 }
    }
}

impl Landscape for ConcatenatedTrap {
    /// Evaluate the concatenated trap at `x`.
    ///
    /// Genes are thresholded to bits via `>= 0.5`, partitioned into contiguous
    /// blocks of `block_size`, and each block's trap cost (`0` if the block is
    /// all-ones, else `u + 1` for unitation `u`) is summed. Lower is better;
    /// the all-ones genome scores `0`.
    ///
    /// Returns `NaN` if any gene is `NaN`: the threshold is false for it, so
    /// it would otherwise read as a 0-bit and score as a valid genome.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim()`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim(), "input dimension mismatch");
        if x.iter().any(|gene| gene.is_nan()) {
            return f64::NAN;
        }
        let total: usize = x
            .chunks_exact(self.block_size)
            .map(|block| {
                let u = block.iter().filter(|&&gene| gene >= 0.5).count();
                Self::block_cost(self.block_size, u)
            })
            .sum();
        // The total is bounded by `$\text{num\_blocks} \cdot (k + 1)$`, well within the exact
        // integer range of f64 (2^53), so the cast is exact, not lossy.
        #[allow(clippy::cast_precision_loss)]
        let cost = total as f64;
        cost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// A valid trap-5 `$\times$` 4 for the happy-path tests.
    fn trap_5x4() -> ConcatenatedTrap {
        ConcatenatedTrap::new(4, 5).expect("4 blocks of 5 bits is a valid trap")
    }

    #[test]
    fn dim_is_blocks_times_block_size() {
        let t = trap_5x4();
        assert_eq!(t.dim(), 20, "4 blocks of 5 bits must yield dim 20");
    }

    #[test]
    fn new_rejects_zero_num_blocks() {
        let err = ConcatenatedTrap::new(0, 5).expect_err("zero blocks must be rejected");
        assert_eq!(err.config, "ConcatenatedTrap");
        assert_eq!(err.field, "num_blocks");
        assert_eq!(err.kind, ConstraintKind::Zero);
    }

    #[test]
    fn new_rejects_zero_block_size() {
        // A zero block size would panic in `chunks_exact(0)` and score the
        // empty genome at the optimum — the silent-success failure mode.
        let err = ConcatenatedTrap::new(4, 0).expect_err("zero block size must be rejected");
        assert_eq!(err.field, "block_size");
        assert_eq!(err.kind, ConstraintKind::Zero);
    }

    #[test]
    fn new_rejects_overflowing_dim() {
        let err =
            ConcatenatedTrap::new(usize::MAX, 2).expect_err("an overflowing dim must be rejected");
        assert_eq!(err.field, "num_blocks");
        assert_eq!(
            err.kind,
            ConstraintKind::Custom("num_blocks * block_size must not overflow usize"),
        );
    }

    #[test]
    fn new_accepts_the_largest_representable_dim() {
        let t = ConcatenatedTrap::new(usize::MAX, 1).expect("dim == usize::MAX is representable");
        assert_eq!(t.dim(), usize::MAX);
    }

    #[test]
    fn global_minimum_all_ones() {
        let t = trap_5x4();
        assert_relative_eq!(t.evaluate(&[1.0; 20]), 0.0, epsilon = 1e-6);
    }

    #[test]
    fn deceptive_optimum_all_zeros_costs_num_blocks() {
        let t = trap_5x4();
        // Each all-zeros block costs cost(0) = 1, so 4 blocks cost 4.
        assert_relative_eq!(t.evaluate(&[0.0; 20]), 4.0, epsilon = 1e-6);
    }

    #[test]
    fn single_flip_from_all_zeros_is_strictly_worse() {
        let t = trap_5x4();
        let baseline = t.evaluate(&[0.0; 20]);
        for i in 0..t.dim() {
            let mut x = [0.0_f64; 20];
            x[i] = 1.0;
            let flipped = t.evaluate(&x);
            assert!(
                flipped > baseline,
                "flipping bit {i} alone must be strictly worse than all-zeros"
            );
            // The affected block moves from cost(0)=1 to cost(1)=2, lifting the
            // total from 4 to exactly 5.
            assert_relative_eq!(flipped, 5.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn per_block_cost_curve_matches_trap() {
        let t = ConcatenatedTrap::new(1, 5).expect("valid trap");
        let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 0.0];
        for (u, &want) in expected.iter().enumerate() {
            let mut x = [0.0_f64; 5];
            for bit in x.iter_mut().take(u) {
                *bit = 1.0;
            }
            assert_relative_eq!(t.evaluate(&x), want, epsilon = 1e-6);
        }
    }

    #[test]
    fn additively_decomposable_across_blocks() {
        let block = ConcatenatedTrap::new(1, 5).expect("valid trap");
        let two = ConcatenatedTrap::new(2, 5).expect("valid trap");
        // Two distinct blocks: one with u=2 leading ones, one with u=3.
        let a = [1.0, 1.0, 0.0, 0.0, 0.0];
        let b = [1.0, 1.0, 1.0, 0.0, 0.0];
        let mut joined = [0.0_f64; 10];
        joined[..5].copy_from_slice(&a);
        joined[5..].copy_from_slice(&b);
        assert_relative_eq!(
            two.evaluate(&joined),
            block.evaluate(&a) + block.evaluate(&b),
            epsilon = 1e-6,
        );
    }

    /// `NaN >= 0.5` is false, so a `NaN` gene read as a 0-bit and the genome
    /// scored as a valid one.
    #[test]
    fn a_nan_gene_gives_nan() {
        let trap = ConcatenatedTrap::new(2, 2).expect("valid block shape");
        for fill in [0.0, 1.0] {
            for at in 0..trap.dim() {
                let mut x = vec![fill; trap.dim()];
                x[at] = f64::NAN;
                assert!(trap.evaluate(&x).is_nan(), "f({x:?}) must be NaN");
            }
        }
    }

    /// An infinite gene is on one side of the threshold, so it is a bit.
    #[test]
    fn an_infinite_gene_is_a_bit() {
        let trap = ConcatenatedTrap::new(1, 2).expect("valid block shape");
        assert_relative_eq!(trap.evaluate(&[f64::INFINITY, 1.0]), 0.0);
        assert_relative_eq!(trap.evaluate(&[f64::NEG_INFINITY, 0.0]), 1.0);
    }

    #[test]
    fn threshold_rounds_genes_to_bits() {
        let t = ConcatenatedTrap::new(1, 5).expect("valid trap");
        // 0.49 -> 0, 0.5 -> 1, 0.51 -> 1, 1.0 -> 1, 0.99 -> 1 `$\Rightarrow u = 4 \Rightarrow$`
        // cost 5.
        assert_relative_eq!(
            t.evaluate(&[0.5, 0.49, 0.51, 1.0, 0.99]),
            5.0,
            epsilon = 1e-6,
        );
    }

    #[test]
    #[should_panic(expected = "input dimension mismatch")]
    fn evaluate_panics_on_dimension_mismatch() {
        let t = trap_5x4();
        let _ = t.evaluate(&[0.0; 19]);
    }
}
