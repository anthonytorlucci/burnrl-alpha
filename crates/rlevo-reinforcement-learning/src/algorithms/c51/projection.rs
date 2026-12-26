//! Categorical projection operator (Algorithm 1, Bellemare et al. 2017).
//!
//! Given the target network's probability mass at each atom for the bootstrap
//! action, together with the observed reward and terminal mask, the
//! categorical projection returns the *target distribution* on the same fixed
//! atom support that the policy network is trying to match.
//!
//! # Algorithm
//!
//! For each sample in the batch, each atom `$z_i$` of the next-state
//! distribution is shifted by the Bellman backup:
//!
//! ```math
//! Tz_i = \text{clamp}(r + \gamma \cdot (1 - \text{terminated}) \cdot z_i,\; v_{min},\; v_{max})
//! ```
//!
//! `$Tz_i$` generally falls between two atoms of the *fixed* support. The
//! projection redistributes each `next_probs_i` between the two neighbouring
//! atoms, weighted by their relative distance, producing the projected
//! probability mass `target_probs`.
//!
//! The implementation is fully vectorised; all batched bin updates use a
//! single call to [`Tensor::scatter`] per neighbour.
//!
//! # Non-finite inputs
//!
//! This is the only place in the workspace where a float tensor is converted to
//! `Int` and fed to a `scatter`, so it is the only place where a non-finite
//! *value* can become an out-of-range *index*. Two properties are held here,
//! and they are a pair — neither is safe without the other:
//!
//! 1. A `NaN` reward stays observable. Every clamp goes through
//!    `clamp_preserving_nan` rather than [`Tensor::clamp`], because `clamp`'s
//!    `NaN` behaviour is undocumented and has differed between the host and
//!    GPU backends: under Burn 0.21 Flex propagated and wgpu/Metal rescued to
//!    the lower bound, so the plain clamp turned a `NaN` reward into an
//!    all-`NaN` row on Flex but a *well-formed* row summing to exactly `1.0`
//!    on Metal — one that no finiteness guard downstream could detect. (Burn
//!    0.22 propagates on both.)
//! 2. The derived atom indices are clamped to `[0, N-1]`. Preserving the `NaN`
//!    means `floor(b).int()` now sees one, and that conversion is itself
//!    backend-dependent (the host saturates to `0`; Metal yields `i32::MIN`,
//!    measured under Burn 0.22 as under 0.21).
//!    Burn's wgpu `scatter` performs **no** bounds check at any layer, so an
//!    out-of-range index there writes into an unrelated tensor's memory instead
//!    of panicking.
//!
//! The result is a row that is non-finite on every backend — loud enough for
//! the caller's `FiniteLossGuard` to skip the step — and an index that is
//! in range on every backend. Assert on **finiteness** of the projected row,
//! never on its sum: the pre-fix Metal row summed to exactly `1.0`.

use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};
use rlevo_core::bounds::Bounds;

use crate::algorithms::shared::clamp_preserving_nan;

/// Spacing `$\Delta z$` between adjacent atoms of a uniform categorical support.
///
/// `$\Delta z = (\text{v\_max} - \text{v\_min}) / (\text{num\_atoms} - 1)$` — the single source of truth for
/// the atom scale. Both the *construction* of the support tensor
/// `$z_i = \text{v\_min} + i \cdot \Delta z$` and the *index* computation inside
/// [`project_distribution`] must use this one function; two independent
/// spellings of the same constant can disagree by an ULP and push a bin index
/// off the end of the support.
///
/// Kept as a free function taking scalars (rather than a method on a config)
/// so the projection operator stays usable by any distributional agent —
/// C51 today, a future Rainbow tomorrow — without a config dependency.
///
/// # Arguments
/// - `v_min`, `v_max`: support bounds `$z_0$` and `$z_{N-1}$`.
/// - `num_atoms`: number of atoms `$N$`.
///
/// # Returns
/// The uniform atom spacing. A support needs **at least two** atoms for a spacing to be defined;
/// for `num_atoms < 2` this returns [`f32::NAN`] rather than panicking or dividing by zero, so the
/// degeneracy propagates visibly instead of silently producing `$\pm\infty$` coordinates. Callers
/// that require a well-formed support validate `num_atoms >= 2` up front
/// (`C51TrainingConfig::validate`, and the assertion in [`C51Support::new`]).
#[must_use]
// Structural size of the distributional support (atom / quantile count). The
// configs cap these in the low hundreds, so the value is exact in f32; a
// non-finite or zero spacing is rejected by assertion before use.
#[allow(clippy::cast_precision_loss)]
pub fn atom_spacing(v_min: f32, v_max: f32, num_atoms: usize) -> f32 {
    if num_atoms < 2 {
        return f32::NAN;
    }
    (v_max - v_min) / (num_atoms as f32 - 1.0)
}

/// Precomputed fixed categorical atom support `[z_0, …, z_{N-1}]` on one device.
///
/// Bundles the uniform grid tensor together with the bounds, atom count, and
/// spacing `$\Delta z$` it was built from so [`project_distribution`] cannot be
/// called with a tensor whose bounds or atom count disagree with its scalar
/// arguments.
#[derive(Clone, Debug)]
pub struct C51Support {
    tensor: Tensor<1>,
    v_min: f32,
    v_max: f32,
    num_atoms: usize,
    delta_z: f32,
}

impl C51Support {
    /// Builds a uniform categorical support over `bounds` with `num_atoms` atoms
    /// on `device`.
    ///
    /// # Panics
    /// - If `num_atoms < 2`. A categorical support needs at least two atoms for
    ///   the `N - 1` spacing denominator to be meaningful.
    /// - If the atom spacing `$\Delta z = (v_\max - v_\min) / (N - 1)$` is not
    ///   finite and strictly positive — i.e. `bounds` is degenerate
    ///   (`lo == hi`), has an infinite endpoint, or overflows/underflows in
    ///   `f32`.
    // Structural size of the distributional support (atom / quantile count). The
    // configs cap these in the low hundreds, so the value is exact in f32; a
    // non-finite or zero spacing is rejected by assertion before use.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn new(bounds: Bounds, num_atoms: usize, device: &Device) -> Self {
        assert!(
            num_atoms >= 2,
            "C51 requires at least two atoms (got {num_atoms})"
        );
        let v_min = bounds.lo();
        let v_max = bounds.hi();
        let delta_z = atom_spacing(v_min, v_max, num_atoms);
        // A zero or non-finite spacing makes `b` NaN in `project_distribution` —
        // for every element of every batch, for the whole run, because `delta_z`
        // is config and not data. The projection operator is NaN-safe (it
        // neither hides the NaN nor derives an out-of-range index from it), so
        // this is not a safety guard: it is the difference between naming the
        // mis-specified support here and emitting an all-NaN target forever
        // while the loss guard only counts the skips and warns on its decade
        // schedule (ADR 0072 §1). Fail loudly.
        assert!(
            delta_z.is_finite() && delta_z > 0.0,
            "C51 support must satisfy v_max > v_min with finite bounds \
             (got v_min={v_min}, v_max={v_max}, num_atoms={num_atoms}, delta_z={delta_z})",
        );
        let data: Vec<f32> = (0..num_atoms)
            .map(|i| bounds.clamp(v_min + (i as f32) * delta_z))
            .collect();
        let tensor = Tensor::from_data(TensorData::new(data, vec![num_atoms]), device);
        Self {
            tensor,
            v_min,
            v_max,
            num_atoms,
            delta_z,
        }
    }

    /// Underlying `(num_atoms,)` support tensor `[z_0, …, z_{N-1}]`.
    #[must_use]
    pub fn tensor(&self) -> &Tensor<1> {
        &self.tensor
    }

    /// Lower bound `$z_0$`.
    #[must_use]
    pub const fn v_min(&self) -> f32 {
        self.v_min
    }

    /// Upper bound `$z_{N-1}$`.
    #[must_use]
    pub const fn v_max(&self) -> f32 {
        self.v_max
    }

    /// Number of atoms `$N$`.
    #[must_use]
    pub const fn num_atoms(&self) -> usize {
        self.num_atoms
    }

    /// Uniform spacing `$\Delta z = (v_\max - v_\min) / (N - 1)$`.
    #[must_use]
    pub const fn delta_z(&self) -> f32 {
        self.delta_z
    }
}

/// Projects the target distribution onto the fixed categorical support.
///
/// # Parameters
/// - `next_probs`: target-network probability mass for the bootstrap action,
///   shape `(batch_size, num_atoms)`. Must sum to `$\approx$`1 along the atom axis
///   for finite inputs; non-finite entries propagate through to the caller's
///   `FiniteLossGuard` rather than panicking (ADR 0066).
/// - `rewards`: per-sample reward `r`, shape `(batch_size,)`.
/// - `terminated`: per-sample terminal mask in `{0.0, 1.0}`, shape `(batch_size,)`.
/// - `support`: precomputed [`C51Support`] holding the uniform grid tensor,
///   bounds `[v_min, v_max]`, atom count `N`, and spacing `$\Delta z$`.
/// - `gamma`: discount factor, `$\gamma$`.
///
/// # Returns
/// A `(batch_size, num_atoms)` tensor of projected probabilities. Rows sum to `$\approx$`1 for
/// finite inputs. A row whose reward was `NaN` is **non-finite** on every backend — see the module
/// docs; do not postcondition on the row sum, which is exactly what the old, incorrect GPU path
/// satisfied while being wrong.
///
/// # Panics
/// - If `next_probs.dims()[1] != support.num_atoms()`.
/// - If `rewards.dims() != [batch_size]` or `terminated.dims() != [batch_size]`.
// Structural size of the distributional support (atom / quantile count). The
// configs cap these in the low hundreds, so the value is exact in f32 and
// cannot wrap an `i64`; a non-finite or zero spacing is rejected by assertion
// in `C51Support::new`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
#[must_use]
pub fn project_distribution(
    next_probs: Tensor<2>,
    rewards: Tensor<1>,
    terminated: Tensor<1>,
    support: &C51Support,
    gamma: f32,
) -> Tensor<2> {
    let [batch_size, n_atoms] = next_probs.dims();
    let num_atoms = support.num_atoms();
    assert_eq!(
        n_atoms, num_atoms,
        "next_probs atom axis ({n_atoms}) must match support.num_atoms() ({num_atoms})",
    );
    assert_eq!(
        rewards.dims(),
        [batch_size],
        "rewards shape ({:?}) must match next_probs batch size ({batch_size})",
        rewards.dims(),
    );
    assert_eq!(
        terminated.dims(),
        [batch_size],
        "terminated shape ({:?}) must match next_probs batch size ({batch_size})",
        terminated.dims(),
    );

    let device = next_probs.device();
    if batch_size == 0 {
        return Tensor::zeros([0, num_atoms], &device);
    }

    let v_min = support.v_min();
    let v_max = support.v_max();
    let delta_z = support.delta_z();

    // Broadcast each argument to (B, N).
    let rewards_bn: Tensor<2> = rewards.unsqueeze_dim::<2>(1); // (B, 1)
    let terminated_bn: Tensor<2> = terminated.unsqueeze_dim::<2>(1); // (B, 1)
    let support_bn: Tensor<2> = support.tensor().clone().unsqueeze_dim::<2>(0); // (1, N)

    // Bellman shift: `$Tz = \max \left ( v_\min , \min (r + \gamma \cdot (1 - \text{terminated}) \cdot z, v_\max \right )$`.
    let keep = terminated_bn.neg().add_scalar(1.0); // 1 − terminated
    let tz = rewards_bn + keep * support_bn * gamma;
    // `clamp_preserving_nan`, not `clamp`: under Burn 0.21 the plain clamp on wgpu/Metal rescued a
    // NaN reward to `v_min`, producing a projected row that sums to exactly 1.0 and asserts
    // certainty of the worst return, with no NaN left for any downstream guard to catch. `$\pm$`inf is untouched by
    // the wrapper and still pins to v_min/v_max, which is the intended semantics.
    let tz = clamp_preserving_nan(tz, v_min, v_max);

    // Continuous atom coordinate `$b \in [0, N-1]$`, and its floor/ceil as Int.
    //
    // `tz` is already clamped to [v_min, v_max], so `$b \in [0, N-1]$` holds
    // exactly in real arithmetic — Bellemare et al. 2017 Algorithm 1 states it
    // as an inline assertion. It does *not* hold in IEEE-754: for many valid
    // supports (e.g. v_min = -10, v_max = 0.1, N = 8) the f32 division rounds a
    // few ULPs above N-1, so `ceil` yields index N and the scatter below
    // indexes off the end of the support. Clamping `b` restores the invariant
    // and keeps `u_f - b == 0` exact at the boundary, so the `l == u` mask
    // below still carries the full mass. Same guard as CleanRL's `c51.py`.
    // No-op for any support that does not round out of range.
    //
    // Applying `clamp_preserving_nan` at BOTH clamps is deliberate. Applying it
    // at only one was *accidentally* sufficient on the two backends measured
    // under Burn 0.21 — on Metal the `tz` clamp ate the NaN so this one never
    // saw it; on Flex this one propagated — but that argument turns on WHICH
    // clamp eats the NaN first, which is precisely the backend-specific fact
    // this code exists to stop depending on. Each site is locally correct
    // instead.
    //
    // The `b` clamp is therefore NOT the out-of-range guard for the non-finite
    // path: it deliberately preserves NaN, so a NaN reaches `floor().int()`
    // below. That conversion is itself backend-dependent (the host saturates
    // NaN to 0; wgpu/Metal yields i32::MIN), and Burn's wgpu `scatter` is
    // launched unchecked with `bounds_checks: false` — an out-of-range index
    // does not panic there, it writes into whatever tensor shares the memory
    // pool at that offset. The clamp on the derived Int indices is what makes
    // that unreachable, and it is load-bearing: keeping the NaN-preserving
    // clamps without it would be strictly worse than the earlier, unguarded code.
    // Measured, by deleting just the index clamp and running
    // the `backend_parity` test below on an Apple M2 Pro / Metal 4:
    // the NaN row came back all ZEROS on wgpu (the NaN weights were written
    // somewhere outside the target tensor) and nothing panicked, while Flex
    // returned `[NaN, 0, …]`. Land the two changes together or neither.
    //
    // The index clamp is a no-op on the finite path. Once `$b \in [0, N-1]$`, both `0` and `N-1`
    // are exactly representable in f32 for N `$\leq$` 2^24 (the configs cap N in the low hundreds),
    // so `floor`/`ceil` land inside [0, N-1] and the clamp is the identity — in particular at
    // `b == N-1`, where the `u_f - b == 0` exactness the paragraph above protects must survive.
    let b = (tz.sub_scalar(v_min)).div_scalar(delta_z);
    let b = clamp_preserving_nan(b, 0.0, num_atoms as f32 - 1.0);
    let max_index = num_atoms as i64 - 1;
    let l_idx: Tensor<2, Int> = b.clone().floor().int().clamp(0, max_index);
    let u_idx: Tensor<2, Int> = b.clone().ceil().int().clamp(0, max_index);

    // When b lands exactly on an atom, l == u and both distance weights are
    // zero. Adding a `(l == u)` indicator onto the "lower" weight preserves
    // the full probability mass on the hit atom — mirrors the CleanRL fix.
    let l_eq_u_mask: Tensor<2> = l_idx.clone().equal(u_idx.clone()).float();

    let u_f = u_idx.clone().float();
    let l_f = l_idx.clone().float();

    let weight_lower = next_probs.clone() * (u_f - b.clone() + l_eq_u_mask);
    let weight_upper = next_probs * (b - l_f);

    let zeros: Tensor<2> = Tensor::zeros([batch_size, num_atoms], &device);
    let m = zeros.scatter(1, l_idx, weight_lower, IndexingUpdateOp::Add);
    m.scatter(1, u_idx, weight_upper, IndexingUpdateOp::Add)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_support(v_min: f32, v_max: f32, n: usize, device: &Device) -> C51Support {
        C51Support::new(Bounds::new(v_min, v_max), n, device)
    }

    fn into_vec(tensor: Tensor<2>) -> Vec<f32> {
        tensor
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 vec")
    }

    #[test]
    fn test_projection_identity_when_support_aligned() {
        // With reward = 0, \\(\gamma\\) = 1, terminated = 0 and a support that passes through
        // every atom, each atom maps to itself — the projection is the
        // identity on the input probabilities.
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![0.5_f32, 0.3, 0.2], vec![1, 3]),
            &device,
        );
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], vec![1]), &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 1.0);
        let v = into_vec(out);
        assert!((v[0] - 0.5).abs() < 1e-6, "atom 0 mismatch: {}", v[0]);
        assert!((v[1] - 0.3).abs() < 1e-6, "atom 1 mismatch: {}", v[1]);
        assert!((v[2] - 0.2).abs() < 1e-6, "atom 2 mismatch: {}", v[2]);
    }

    #[test]
    fn test_projection_terminal_reward_half_splits_between_atoms_one_and_two() {
        // Hand-computed Bellemare-style reference on a 3-atom support:
        //   support = [-1, 0, 1], reward = 0.5, terminated = 1 → `$Tz \equiv 0.5\ \forall z_i$`
        //   b = 1.5 → mass evenly split between atoms 1 and 2, independent of
        //   next_probs.
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![0.1_f32, 0.4, 0.5], vec![1, 3]),
            &device,
        );
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![0.5_f32], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![1.0_f32], vec![1]), &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 0.99);
        let v = into_vec(out);
        assert!(v[0].abs() < 1e-6, "atom 0 should be empty, got {}", v[0]);
        assert!(
            (v[1] - 0.5).abs() < 1e-6,
            "atom 1 should hold half the mass, got {}",
            v[1]
        );
        assert!(
            (v[2] - 0.5).abs() < 1e-6,
            "atom 2 should hold half the mass, got {}",
            v[2]
        );
    }

    #[test]
    fn test_projection_clamps_above_support() {
        // reward ≫ v_max `$\Rightarrow$` Tz clamps at v_max for every atom `$\Rightarrow$` all mass
        // at the top atom.
        let device: Device = Device::flex();
        let next_probs =
            Tensor::<2>::from_data(TensorData::new(vec![1.0_f32 / 3.0; 3], vec![1, 3]), &device);
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![100.0_f32], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], vec![1]), &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 1.0);
        let v = into_vec(out);
        assert!(v[0].abs() < 1e-6, "atom 0 should be empty, got {}", v[0]);
        assert!(v[1].abs() < 1e-6, "atom 1 should be empty, got {}", v[1]);
        assert!(
            (v[2] - 1.0).abs() < 1e-6,
            "top atom should hold all mass, got {}",
            v[2]
        );
    }

    #[test]
    fn test_projection_clamps_below_support() {
        // Finite reward ≪ v_min `$\Rightarrow$` Tz clamps at v_min for every atom `$\Rightarrow$`
        // all mass lands at the bottom atom.
        let device: Device = Device::flex();
        let next_probs =
            Tensor::<2>::from_data(TensorData::new(vec![1.0_f32 / 3.0; 3], vec![1, 3]), &device);
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![-100.0_f32], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], vec![1]), &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 1.0);
        let v = into_vec(out);
        assert!(
            (v[0] - 1.0).abs() < 1e-6,
            "bottom atom should hold all mass, got {}",
            v[0]
        );
        assert!(v[1].abs() < 1e-6, "atom 1 should be empty, got {}", v[1]);
        assert!(v[2].abs() < 1e-6, "atom 2 should be empty, got {}", v[2]);
    }

    #[test]
    fn test_projection_gamma_zero_ignores_next_support() {
        // With `gamma == 0.0` and `terminated == 0.0`, `$Tz_i = r$` for every atom
        // regardless of where `next_probs` places its mass.
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![0.0_f32, 0.2, 0.8], vec![1, 3]),
            &device,
        );
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![-0.5_f32], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], vec![1]), &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 0.0);
        let v = into_vec(out);
        assert!(
            (v[0] - 0.5).abs() < 1e-6,
            "atom 0 should hold half the mass, got {}",
            v[0]
        );
        assert!(
            (v[1] - 0.5).abs() < 1e-6,
            "atom 1 should hold half the mass, got {}",
            v[1]
        );
        assert!(v[2].abs() < 1e-6, "atom 2 should be empty, got {}", v[2]);
    }

    #[test]
    fn test_projection_handles_empty_batch() {
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::zeros([0, 3], &device);
        let rewards = Tensor::<1>::zeros([0], &device);
        let terminated = Tensor::<1>::zeros([0], &device);
        let support = make_support(-1.0, 1.0, 3, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 0.99);
        assert_eq!(
            out.dims(),
            [0, 3],
            "empty batch must project to shape [0, num_atoms]"
        );
    }

    #[test]
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn test_projection_preserves_total_mass() {
        // Arbitrary batch, random-ish probabilities normalised to 1: rows of the projection should
        // still sum to `$\approx$`1.
        let device: Device = Device::flex();
        let batch = 4;
        let n = 5;
        let next_probs_raw: Vec<f32> = (0..batch * n).map(|i| 1.0 + (i as f32) * 0.1).collect();
        let mut next_probs_norm = Vec::with_capacity(batch * n);
        for row in next_probs_raw.chunks(n) {
            let s: f32 = row.iter().sum();
            next_probs_norm.extend(row.iter().map(|x| x / s));
        }
        let next_probs =
            Tensor::<2>::from_data(TensorData::new(next_probs_norm, vec![batch, n]), &device);
        let rewards = Tensor::<1>::from_data(
            TensorData::new(vec![0.3_f32, -0.5, 1.2, 0.0], vec![batch]),
            &device,
        );
        let terminated = Tensor::<1>::from_data(
            TensorData::new(vec![0.0_f32, 1.0, 0.0, 0.0], vec![batch]),
            &device,
        );
        let support = make_support(-2.0, 2.0, n, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 0.9);
        let v = into_vec(out);
        for row in v.chunks(n) {
            let s: f32 = row.iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-5,
                "row sum should be 1, got {s}: {row:?}"
            );
        }
    }

    /// Drives one clamped-to-`v_max` projection and returns the projected row.
    ///
    /// A reward far above `v_max` with `terminated = 1` forces `$Tz \equiv v_{max}$` for every
    /// atom, which is exactly the `b == N-1` boundary where the f32 rounding defect bites.
    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn project_saturated_row(v_min: f32, v_max: f32, n: usize, reward: f32) -> Vec<f32> {
        assert!(
            reward >= v_max,
            "reward {reward} must saturate the support to force Tz = v_max",
        );
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![1.0_f32 / (n as f32); n], vec![1, n]),
            &device,
        );
        let rewards = Tensor::<1>::from_data(TensorData::new(vec![reward], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![1.0_f32], vec![1]), &device);
        let support = make_support(v_min, v_max, n, &device);

        let out = project_distribution(next_probs, rewards, terminated, &support, 0.99);
        into_vec(out)
    }

    #[test]
    fn test_projection_handles_f32_rounding_at_top_atom() {
        // Regression: on this *valid* support the continuous atom
        // coordinate rounds to b = 7.000000477 > N-1 = 7, so `ceil(b) = 8`
        // scattered off the end of a size-8 axis and panicked. Note the
        // default support (-10, 10, 51) cannot catch this: it lands on 50.0
        // exactly, which is why the bug survived.
        let v = project_saturated_row(-10.0, 0.1, 8, 5.0);

        let s: f32 = v.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-5,
            "row sum should be 1, got {s}: {v:?}"
        );
        assert!(
            (v[7] - 1.0).abs() < 1e-5,
            "clamped Tz = v_max should put all mass on the top atom, got {}",
            v[7]
        );
        for (i, p) in v.iter().enumerate().take(7) {
            assert!(*p < 1e-6, "atom {i} should be empty, got {p}");
        }
    }

    #[test]
    fn test_projection_handles_f32_rounding_on_symmetric_support() {
        // Second known f32-rounding overflow case: (-13, 13, 12) yields
        // b = 11.000000954 against a max valid index of 11.
        let v = project_saturated_row(-13.0, 13.0, 12, 100.0);

        let s: f32 = v.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-5,
            "row sum should be 1, got {s}: {v:?}"
        );
        assert!(
            (v[11] - 1.0).abs() < 1e-5,
            "clamped Tz = v_max should put all mass on the top atom, got {}",
            v[11]
        );
    }

    #[test]
    fn test_projection_preserves_mass_across_overflowing_supports() {
        // A spread of (v_min, v_max, N) triples, each of which
        // passes `C51TrainingConfig::validate` and each of which
        // panicked before the clamp. Mass must land wholly on the top atom.
        let supports = [
            (-10.0_f32, 0.1_f32, 8_usize),
            (-13.0, 13.0, 12),
            (-10.0, 0.1, 15),
            (-0.1, 0.1, 12),
            (-0.1, 0.2, 20),
        ];

        for (v_min, v_max, n) in supports {
            let v = project_saturated_row(v_min, v_max, n, v_max + 1000.0);
            let s: f32 = v.iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-5,
                "row sum should be 1 for ({v_min}, {v_max}, {n}), got {s}"
            );
            assert!(
                (v[n - 1] - 1.0).abs() < 1e-5,
                "top atom should hold all mass for ({v_min}, {v_max}, {n}), got {}",
                v[n - 1]
            );
        }
    }

    // -------- non-finite rewards --------

    /// Projects one row per entry of `rewards` on the `(v_min, v_max, n)`
    /// support, with a uniform `next_probs` and `terminated = 0`.
    ///
    /// Returns the flattened `(rewards.len(), n)` output. `terminated = 0` is
    /// the live path: `keep = 1`, so the reward is added to a *finite* shifted
    /// support rather than to zero, which is where a real `NaN` reward enters.
    // Test fixture data: the element count is bounded by a small constant
    // declared at each call site, far below f32's 2^24 exact-integer limit, so
    // every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn project_rows_for_rewards(v_min: f32, v_max: f32, n: usize, rewards: &[f32]) -> Vec<f32> {
        let batch = rewards.len();
        let device: Device = Device::flex();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![1.0_f32 / (n as f32); batch * n], vec![batch, n]),
            &device,
        );
        let rewards_t =
            Tensor::<1>::from_data(TensorData::new(rewards.to_vec(), vec![batch]), &device);
        let terminated =
            Tensor::<1>::from_data(TensorData::new(vec![0.0_f32; batch], vec![batch]), &device);
        let support = make_support(v_min, v_max, n, &device);

        let out = project_distribution(next_probs, rewards_t, terminated, &support, 0.99);
        into_vec(out)
    }

    #[test]
    fn test_projection_nan_reward_yields_a_non_finite_row() {
        // Regression: the postcondition is FINITENESS, never the
        // row sum: before the fix this row summed to exactly 1.0 on wgpu/Metal
        // under Burn 0.21 — a well-formed probability vector claiming
        // certainty of the worst return — because Metal's `clamp` lowered to
        // `fmin(fmax(..))` and rescued NaN to `v_min`. A row-sum assertion would have passed on the
        // corrupted output and caught nothing.
        let v = project_rows_for_rewards(-10.0, 10.0, 8, &[f32::NAN]);

        assert!(
            v.iter().any(|p| !p.is_finite()),
            "a NaN reward must leave the projected row non-finite so the \
             caller's FiniteLossGuard can skip the step, got {v:?}"
        );
    }

    #[test]
    fn test_projection_nan_reward_does_not_corrupt_a_neighbouring_row() {
        // The NaN row must stay non-finite AND the healthy row in the same
        // batch must be untouched. This is the assertion that would fail if the
        // NaN-derived index escaped `[0, N-1]`: Burn's wgpu scatter carries no
        // bounds check at any layer, so an out-of-range index writes into
        // whatever tensor shares the memory pool at that offset rather than
        // panicking. On the host the same index would panic instead — either
        // way, an unclamped index is observable here.
        let n = 8;
        let v = project_rows_for_rewards(-10.0, 10.0, n, &[f32::NAN, 0.5]);
        let (nan_row, good_row) = v.split_at(n);

        assert!(
            nan_row.iter().any(|p| !p.is_finite()),
            "the NaN row must be non-finite, got {nan_row:?}"
        );
        assert!(
            good_row.iter().all(|p| p.is_finite()),
            "a finite-reward row must not be poisoned by a NaN row beside it, \
             got {good_row:?}"
        );
        let s: f32 = good_row.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-5,
            "the healthy row must still be a probability distribution, \
             got sum {s}: {good_row:?}"
        );
    }

    #[test]
    fn test_projection_finite_reward_row_is_unchanged_and_still_sums_to_one() {
        // The NaN-preserving clamps and the index clamp are no-ops on the
        // finite path; this pins that they did not perturb ordinary inputs.
        let n = 8;
        let v = project_rows_for_rewards(-10.0, 10.0, n, &[0.0, 0.5, -2.5, 3.75]);

        for (i, row) in v.chunks(n).enumerate() {
            assert!(
                row.iter().all(|p| p.is_finite()),
                "row {i} must be finite for a finite reward, got {row:?}"
            );
            let s: f32 = row.iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-5,
                "row {i} must still sum to 1, got {s}: {row:?}"
            );
        }
    }

    #[test]
    fn test_projection_positive_infinite_reward_saturates_the_top_atom() {
        // Pins the `is_nan`-not-`is_finite` decision in `clamp_preserving_nan`. `clamp` handles
        // `$\pm$`inf correctly and IDENTICALLY on both backends, and an infinite reward genuinely
        // means "a return of at least v_max" — so it must still clamp onto the top atom rather than
        // being masked to NaN. Masking on `is_finite` would regress this to an all-NaN row.
        let n = 8;
        let v = project_rows_for_rewards(-10.0, 10.0, n, &[f32::INFINITY]);

        assert!(
            v.iter().all(|p| p.is_finite()),
            "+inf must clamp to v_max, not become NaN, got {v:?}"
        );
        assert!(
            (v[n - 1] - 1.0).abs() < 1e-5,
            "+inf must put all mass on the top atom, got {}: {v:?}",
            v[n - 1]
        );
    }

    #[test]
    fn test_projection_negative_infinite_reward_saturates_the_bottom_atom() {
        let n = 8;
        let v = project_rows_for_rewards(-10.0, 10.0, n, &[f32::NEG_INFINITY]);

        assert!(
            v.iter().all(|p| p.is_finite()),
            "-inf must clamp to v_min, not become NaN, got {v:?}"
        );
        assert!(
            (v[0] - 1.0).abs() < 1e-5,
            "-inf must put all mass on the bottom atom, got {}: {v:?}",
            v[0]
        );
    }

    #[test]
    fn test_support_clamps_top_atom_against_f32_max_ulp_overflow() {
        // On `[0.5 * f32::MAX, f32::MAX]` with 51 atoms, `v_min + 50.0 * delta_z`
        // rounds 1 ULP past `f32::MAX` to `+inf`. Clamping each atom to `bounds`
        // keeps every atom finite and prevents terminal backups (`0.0 * +inf`)
        // from poisoning the projection with `NaN`.
        let device = Device::flex();
        let bounds = Bounds::new(0.5 * f32::MAX, f32::MAX);
        let num_atoms = 51;
        let support = C51Support::new(bounds, num_atoms, &device);
        let atoms: Vec<f32> = support
            .tensor()
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 atoms");
        assert!(
            atoms.iter().all(|z| z.is_finite()),
            "every support atom must stay finite near f32::MAX: {atoms:?}"
        );
        assert!(
            atoms.iter().all(|&z| z >= bounds.lo() && z <= bounds.hi()),
            "every support atom must lie within [lo, hi]"
        );

        let next_probs = Tensor::<2>::from_data(
            TensorData::new(vec![1.0_f32 / 51.0; num_atoms], vec![1, num_atoms]),
            &device,
        );
        let rewards =
            Tensor::<1>::from_data(TensorData::new(vec![0.75 * f32::MAX], vec![1]), &device);
        let terminated = Tensor::<1>::from_data(TensorData::new(vec![1.0_f32], vec![1]), &device);
        let projected = into_vec(project_distribution(
            next_probs, rewards, terminated, &support, 0.99,
        ));
        assert!(
            projected.iter().all(|p| p.is_finite()),
            "terminal projection near f32::MAX must remain finite, got {projected:?}"
        );
        let sum: f32 = projected.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "terminal projection near f32::MAX must sum to 1, got {sum}"
        );
    }

    #[test]
    #[should_panic(expected = "C51 support must satisfy v_max > v_min")]
    fn test_support_rejects_degenerate_bounds() {
        // `$\Delta z = 0 \Rightarrow b = \text{NaN} \Rightarrow$` every index collapses to 0 and
        // the whole distribution silently lands on atom 0. Must panic instead.
        let device = Device::flex();
        let _ = C51Support::new(Bounds::new(5.0, 5.0), 51, &device);
    }

    #[test]
    #[should_panic(expected = "C51 requires at least two atoms")]
    fn test_support_rejects_fewer_than_two_atoms() {
        let device = Device::flex();
        let _ = C51Support::new(Bounds::new(-1.0, 1.0), 1, &device);
    }

    #[test]
    #[should_panic(expected = "C51 support must satisfy v_max > v_min")]
    fn test_support_rejects_overflowing_span() {
        let device = Device::flex();
        let _ = C51Support::new(Bounds::new(-f32::MAX, f32::MAX), 51, &device);
    }

    #[test]
    #[should_panic(expected = "next_probs atom axis")]
    fn test_projection_panics_on_atom_count_mismatch() {
        let device = Device::flex();
        let next_probs = Tensor::<2>::zeros([2, 4], &device);
        let rewards = Tensor::<1>::zeros([2], &device);
        let terminated = Tensor::<1>::zeros([2], &device);
        let support = make_support(-1.0, 1.0, 3, &device);
        let _ = project_distribution(next_probs, rewards, terminated, &support, 0.99);
    }

    #[test]
    #[should_panic(expected = "rewards shape")]
    fn test_projection_panics_on_rewards_batch_mismatch() {
        let device = Device::flex();
        let next_probs = Tensor::<2>::zeros([2, 3], &device);
        let rewards = Tensor::<1>::zeros([3], &device);
        let terminated = Tensor::<1>::zeros([2], &device);
        let support = make_support(-1.0, 1.0, 3, &device);
        let _ = project_distribution(next_probs, rewards, terminated, &support, 0.99);
    }

    #[test]
    #[should_panic(expected = "terminated shape")]
    fn test_projection_panics_on_terminated_batch_mismatch() {
        let device = Device::flex();
        let next_probs = Tensor::<2>::zeros([2, 3], &device);
        let rewards = Tensor::<1>::zeros([2], &device);
        let terminated = Tensor::<1>::zeros([1], &device);
        let support = make_support(-1.0, 1.0, 3, &device);
        let _ = project_distribution(next_probs, rewards, terminated, &support, 0.99);
    }

    #[test]
    fn test_atom_spacing_matches_uniform_support_and_is_nan_when_degenerate() {
        assert!((atom_spacing(-10.0, 10.0, 51) - 0.4).abs() < 1e-6);
        assert!((atom_spacing(-1.0, 1.0, 3) - 1.0).abs() < 1e-6);
        assert!(
            atom_spacing(0.0, 1.0, 1).is_nan(),
            "spacing is undefined for a single atom"
        );
        assert!(
            atom_spacing(0.0, 1.0, 0).is_nan(),
            "spacing is undefined for an empty support"
        );
    }
}

#[cfg(test)]
mod backend_parity {
    //! Cross-backend parity for the C51 categorical projection's non-finite path:
    //! on Metal, a `NaN` reward used to produce a well-formed, wrongly-confident
    //! probability row instead of the loud `NaN` the host backend produced on the
    //! same input.
    //!
    //! # This test does NOT run in CI
    //!
    //! Every workflow in `.github/workflows/` runs on `ubuntu-latest` with no GPU,
    //! and `cubecl-wgpu` **aborts** (not a catchable error) on a host with no
    //! adapter: it panics on a worker thread and the calling thread then panics on
    //! the severed channel. There is no clean in-process probe across the cubecl
    //! boundary, so the whole test is `#[ignore]`d and is only reached when a human
    //! asks for it on a GPU host. Regression protection for this class of defect is
    //! therefore a **manual GPU run**, not automation. Nothing here is covered by
    //! the pipeline; treat the in-source Flex unit tests in `projection.rs` as the
    //! automated half and this as the half that only fires when someone remembers.
    //!
    //! # What it pins
    //!
    //! `Tensor::clamp`'s `NaN` behaviour is undocumented, and it has been
    //! backend-divergent. Under burn 0.21:
    //!
    //! - `burn-flex` lowered it to `f32::clamp`, which **propagates** `NaN`.
    //! - `burn-cubecl`/wgpu lowered it to the WGSL `clamp` builtin, which naga
    //!   emits as Metal's `fmin(fmax(…))` — a composition that **rescues** `NaN`
    //!   to the lower bound.
    //!
    //! Measured on an Apple M2 Pro (macOS 26.5.2, Metal 4; burn 0.21, cubecl 0.10,
    //! wgpu 29): `clamp(NaN, -10, 10)` was `NaN` on Flex and `-10.0` on Metal.
    //! (Burn 0.22 lowers wgpu's `clamp` to cubecl's NaN-preserving `clamp_nan`,
    //! so the two now agree; this test keeps that true.) Before the fix that
    //! made `project_distribution` return `[NaN, 0, …]` on Flex
    //! — loud, and caught by the caller's `FiniteLossGuard` — but `[1.0, 0, …]` on
    //! Metal, a well-formed probability vector **summing to exactly 1.0** that
    //! claims certainty of the worst return and that no finiteness guard can see.
    //!
    //! Hence the assertions below are on the **finiteness pattern**, never on the
    //! row sum: a row-sum postcondition is exactly what the corrupted Metal output
    //! satisfied.
    //!
    //! Note also that the second half of the fix — clamping the derived `Int` atom
    //! indices — is only observable here. Preserving the `NaN` through the clamps
    //! means `floor(b).int()` sees one, and that conversion yields `0` on the host
    //! but `i32::MIN` on Metal; Burn's wgpu `scatter` carries no bounds check at
    //! any layer (`launch_unchecked`, `bounds_checks: false`), so an out-of-range
    //! index writes into an unrelated tensor's memory rather than panicking. The
    //! host path cannot exhibit that at all.
    //!
    //! # Serial execution
    //!
    //! Both backends carry process-global device state, so nothing else should
    //! run beside the two runs being compared. The GPU tier runs this crate's
    //! ignored tests one at a time (`cargo xtask test-gpu`), and this is one of
    //! them.

    use burn::tensor::{Device, Tensor, TensorData};
    use rlevo_core::bounds::Bounds;

    use super::{C51Support, project_distribution};

    /// Support bounds and atom count every case below shares.
    const V_MIN: f32 = -10.0;
    const V_MAX: f32 = 10.0;
    const N_ATOMS: usize = 8;

    /// Projects one row per entry of `rewards` on the `(V_MIN, V_MAX, N_ATOMS)`
    /// support with a uniform `next_probs` and `terminated = 0`, and reads the
    /// `(rewards.len(), N_ATOMS)` result back to the host.
    ///
    /// `terminated = 0` is the live path: `keep = 1`, so the reward is added to a
    /// finite shifted support rather than to zero — where a real `NaN` reward
    /// enters the backup.
    // Fixture sizes are small compile-time constants, far below f32's 2^24
    // exact-integer limit, so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn project_rows(rewards: &[f32], device: &Device) -> Vec<f32> {
        let batch = rewards.len();
        let next_probs = Tensor::<2>::from_data(
            TensorData::new(
                vec![1.0_f32 / (N_ATOMS as f32); batch * N_ATOMS],
                vec![batch, N_ATOMS],
            ),
            device,
        );
        let rewards_t =
            Tensor::<1>::from_data(TensorData::new(rewards.to_vec(), vec![batch]), device);
        let terminated =
            Tensor::<1>::from_data(TensorData::new(vec![0.0_f32; batch], vec![batch]), device);
        let support = C51Support::new(Bounds::new(V_MIN, V_MAX), N_ATOMS, device);

        project_distribution(next_probs, rewards_t, terminated, &support, 0.99)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of the projected distribution")
    }

    #[test]
    #[ignore = "requires a wgpu/Metal or wgpu/Vulkan adapter; every CI workflow runs on ubuntu-latest \
                with no GPU and cubecl-wgpu aborts on device init — run on a GPU host with \
                `cargo xtask test-gpu rlevo-reinforcement-learning:lib`"]
    fn wgpu_matches_flex_on_non_finite_rewards() {
        // Row 0: NaN — must be non-finite on BOTH backends after the fix.
        // Row 1: +inf — must clamp to v_max (top atom) on both, WITHOUT becoming
        //        NaN; this is the `is_nan`-not-`is_finite` decision.
        // Row 2: -inf — must clamp to v_min (bottom atom) on both.
        // Row 3: a finite reward beside them — must be untouched, which is also the
        //        witness that no NaN-derived index escaped `[0, N-1]` and scribbled
        //        over neighbouring memory in the unchecked wgpu scatter.
        let rewards = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];

        // Flex first: it has no device init that can abort, so a failure here is
        // unambiguously about the operator rather than the adapter.
        let flex_device = Device::flex();
        let flex = project_rows(&rewards, &flex_device);

        let wgpu_device = Device::wgpu(Default::default());
        let wgpu = project_rows(&rewards, &wgpu_device);

        assert_eq!(
            flex.len(),
            wgpu.len(),
            "both backends must project to the same shape"
        );

        // 1. The finiteness pattern must agree element for element. This is the
        //    whole point: pre-fix, Flex row 0 was all-NaN and Metal row 0 was a
        //    clean one-hot.
        for (i, (&f, &w)) in flex.iter().zip(&wgpu).enumerate() {
            assert_eq!(
                f.is_finite(),
                w.is_finite(),
                "element {i} must have the same finiteness on both backends: \
                 flex={f}, wgpu={w} (flex={flex:?}, wgpu={wgpu:?})"
            );
        }

        // 2. NaN reward → non-finite row, on both.
        for (name, row) in [("flex", &flex[..N_ATOMS]), ("wgpu", &wgpu[..N_ATOMS])] {
            assert!(
                row.iter().any(|p| !p.is_finite()),
                "{name}: a NaN reward must leave the projected row non-finite so the \
                 caller's FiniteLossGuard can skip the step, got {row:?}"
            );
        }

        // 3. `$\pm$`inf still saturate the support and stay finite, on both.
        for (name, all) in [("flex", &flex), ("wgpu", &wgpu)] {
            let pos_inf_row = &all[N_ATOMS..2 * N_ATOMS];
            assert!(
                pos_inf_row.iter().all(|p| p.is_finite()),
                "{name}: +inf must clamp to v_max, not become NaN, got {pos_inf_row:?}"
            );
            assert!(
                (pos_inf_row[N_ATOMS - 1] - 1.0).abs() < 1e-5,
                "{name}: +inf must put all mass on the top atom, got {pos_inf_row:?}"
            );

            let neg_inf_row = &all[2 * N_ATOMS..3 * N_ATOMS];
            assert!(
                neg_inf_row.iter().all(|p| p.is_finite()),
                "{name}: -inf must clamp to v_min, not become NaN, got {neg_inf_row:?}"
            );
            assert!(
                (neg_inf_row[0] - 1.0).abs() < 1e-5,
                "{name}: -inf must put all mass on the bottom atom, got {neg_inf_row:?}"
            );

            // 4. The healthy row beside the poisoned ones is untouched and still a
            //    probability distribution.
            let finite_row = &all[3 * N_ATOMS..4 * N_ATOMS];
            assert!(
                finite_row.iter().all(|p| p.is_finite()),
                "{name}: a finite-reward row must not be poisoned by its neighbours, \
                 got {finite_row:?}"
            );
            let sum: f32 = finite_row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "{name}: the healthy row must still sum to 1, got {sum}: {finite_row:?}"
            );
        }
    }
}
