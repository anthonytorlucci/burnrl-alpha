//! Auxiliary-phase replay buffer for PPG.
//!
//! Accumulates policy-phase rollouts until drained by the auxiliary phase, so
//! that phase can train over the combined pool. The pool is **unbounded**:
//! [`AuxRolloutBuffer::push_slice`] never evicts, and [`AuxRolloutBuffer::is_ready`]
//! only *reports* that `n_iteration` rollouts have accumulated — it does not cap
//! them. Under the normal PPG loop the auxiliary phase calls
//! [`AuxRolloutBuffer::clear`] every `n_iteration` rollouts, which bounds the
//! pool in practice. A caller that drives the `pub`
//! `PpgAgent::snapshot_into_aux_buffer` seam directly without ever running the
//! auxiliary phase will grow the pool without limit.
//!
//! Each slice stores:
//!
//! - `obs` — the rollout's observations (CPU-resident, cloned at push time)
//! - `returns` — GAE target returns `advantages + values`, used as the
//!   regression target for both the main value net and the auxiliary value
//!   head
//!
//! The pre-aux-phase policy logits (`$\pi_{old}$` for the distillation KL) are
//! **not** stored here; they are computed once at the start of the
//! auxiliary phase against the policy that has just finished `n_iteration`
//! policy-phase updates, matching `CleanRL`'s `ppg_procgen.py`. Storing them
//! per-step at rollout collection time would anchor the distillation to a
//! stale policy and undo the policy-phase's learning.
//!
//! Sampling is i.i.d. random across the concatenated pool (the simpler
//! random-obs sampling choice). The more elaborate contiguous-per-rollout
//! sampling used in `CleanRL`'s `ppg_procgen.py` is a follow-up once
//! benchmarks demand it.

use burn::tensor::TensorData;
use burn::tensor::{Device, Tensor};

use crate::algorithms::shared::{row_len, upload_rows};
use rlevo_core::base::HostRow;

/// One rollout's worth of auxiliary training data.
#[derive(Debug)]
pub struct AuxRolloutSlice<O> {
    /// Observations in collection order.
    pub obs: Vec<O>,
    /// GAE target returns, aligned with `obs`.
    pub returns: Vec<f32>,
}

/// Accumulates [`AuxRolloutSlice`]s until the auxiliary phase is ready to run.
#[derive(Debug)]
pub struct AuxRolloutBuffer<O> {
    slices: Vec<AuxRolloutSlice<O>>,
}

impl<O> Default for AuxRolloutBuffer<O> {
    fn default() -> Self {
        Self { slices: Vec::new() }
    }
}

impl<O: Clone> AuxRolloutBuffer<O> {
    /// Creates an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one rollout's worth of auxiliary data.
    ///
    /// # Panics
    /// - If `returns.len() != obs.len()`.
    pub fn push_slice(&mut self, obs: Vec<O>, returns: Vec<f32>) {
        assert_eq!(
            returns.len(),
            obs.len(),
            "aux buffer: returns len {} ≠ obs len {}",
            returns.len(),
            obs.len()
        );
        self.slices.push(AuxRolloutSlice { obs, returns });
    }

    /// `true` when the buffer holds at least `n_iteration` rollouts.
    #[must_use]
    pub fn is_ready(&self, n_iteration: usize) -> bool {
        self.slices.len() >= n_iteration
    }

    /// Number of rollouts currently held.
    #[must_use]
    pub fn num_slices(&self) -> usize {
        self.slices.len()
    }

    /// Total number of steps across all rollouts.
    #[must_use]
    pub fn len_steps(&self) -> usize {
        self.slices.iter().map(|s| s.obs.len()).sum()
    }

    /// Drops all accumulated rollouts.
    pub fn clear(&mut self) {
        self.slices.clear();
    }

    /// Resolves a global step index to `(slice_index, within_slice_index)`.
    ///
    /// # Panics
    ///
    /// Panics if `global` is out of range (i.e. `>= len_steps()`).
    fn locate(&self, mut global: usize) -> (usize, usize) {
        for (i, s) in self.slices.iter().enumerate() {
            if global < s.obs.len() {
                return (i, global);
            }
            global -= s.obs.len();
        }
        panic!("aux buffer index out of range");
    }

    /// Flat CPU-side access to one observation by global step index.
    /// Used by the agent to batch-compute `$\pi_{old}$` logits once per aux phase.
    #[must_use]
    pub fn obs_at(&self, global: usize) -> &O {
        let (si, ii) = self.locate(global);
        &self.slices[si].obs[ii]
    }

    /// Materialises a minibatch of `indices` into device tensors.
    ///
    /// Returns `(obs_tensor: [k, ..O::SHAPE], returns_tensor: [k])`.
    #[must_use]
    pub fn gather_minibatch<const BR: usize>(
        &self,
        indices: &[usize],
        device: &Device,
    ) -> (Tensor<BR>, Tensor<1>)
    where
        O: HostRow,
    {
        let n = indices.len();
        let numel_per_obs: usize = row_len::<O>();

        let mut obs_flat: Vec<f32> = Vec::with_capacity(n * numel_per_obs);
        let mut returns: Vec<f32> = Vec::with_capacity(n);

        for &global in indices {
            let (si, ii) = self.locate(global);
            let slice = &self.slices[si];
            slice.obs[ii].write_host_row(&mut obs_flat);
            returns.push(slice.returns[ii]);
        }

        let obs_tensor: Tensor<BR> = upload_rows::<O, BR>(obs_flat, n, device);
        let returns_tensor: Tensor<1> =
            Tensor::from_data(TensorData::new(returns, vec![n]), device);
        (obs_tensor, returns_tensor)
    }

    /// Returns a shuffled list of all global step indices for one auxiliary epoch.
    ///
    /// The returned `Vec` has length `len_steps()`. Pass `rng` from the
    /// caller's seeded source to keep sampling deterministic across runs.
    pub fn indices_shuffled<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Vec<usize> {
        use rand::seq::SliceRandom;
        let total = self.len_steps();
        let mut idx: Vec<usize> = (0..total).collect();
        idx.shuffle(rng);
        idx
    }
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
    use rlevo_core::base::Observation;

    #[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
    struct TestObs([f32; 2]);

    impl Observation for TestObs {
        const SHAPE: &'static [usize] = &[2];
    }

    impl HostRow for TestObs {
        fn write_host_row(&self, buf: &mut Vec<f32>) {
            buf.extend_from_slice(&self.0);
        }
    }

    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn push(buf: &mut AuxRolloutBuffer<TestObs>, n: usize) {
        let obs: Vec<TestObs> = (0..n)
            .map(|i| TestObs([i as f32, i as f32 + 0.5]))
            .collect();
        let returns: Vec<f32> = (0..n).map(|i| i as f32).collect();
        buf.push_slice(obs, returns);
    }

    #[test]
    fn test_ppg_aux_buffer_accumulates_and_drains() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        assert!(!buf.is_ready(3));
        push(&mut buf, 4);
        push(&mut buf, 4);
        push(&mut buf, 4);
        assert!(buf.is_ready(3));
        assert_eq!(buf.len_steps(), 12);
        assert_eq!(buf.num_slices(), 3);
        buf.clear();
        assert_eq!(buf.len_steps(), 0);
        assert!(!buf.is_ready(3));
    }

    #[test]
    fn test_ppg_aux_buffer_gather_minibatch_shapes() {
        let device: Device = Device::flex();
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 3);
        push(&mut buf, 3);
        let (o, r) = buf.gather_minibatch::<2>(&[0, 2, 3, 5], &device);
        assert_eq!(o.dims(), [4, 2]);
        assert_eq!(r.dims(), [4]);
    }

    #[test]
    fn test_ppg_aux_buffer_gather_minibatch_preserves_row_values() {
        let device: Device = Device::flex();
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 3);
        let (_, r) = buf.gather_minibatch::<2>(&[0, 1, 2], &device);
        let d = r.into_data().convert::<f32>();
        let slice = d.as_slice::<f32>().unwrap().to_vec();
        assert_eq!(slice, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_ppg_aux_buffer_obs_at_spans_slices() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 2); // indices 0, 1
        push(&mut buf, 3); // indices 2, 3, 4
        assert_eq!(buf.obs_at(0).0, [0.0, 0.5]);
        assert_eq!(buf.obs_at(2).0, [0.0, 0.5]);
        assert_eq!(buf.obs_at(4).0, [2.0, 2.5]);
    }

    #[test]
    #[should_panic(expected = "returns len 1")]
    fn test_ppg_aux_buffer_push_slice_rejects_mismatched_lengths() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        buf.push_slice(vec![TestObs([0.0, 0.5]), TestObs([1.0, 1.5])], vec![0.0]);
    }

    #[test]
    #[should_panic(expected = "aux buffer index out of range")]
    fn test_ppg_aux_buffer_obs_at_rejects_an_index_past_the_end() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 2);
        push(&mut buf, 3);
        let _ = buf.obs_at(5);
    }

    /// One epoch's indices are every global step exactly once, for any seed,
    /// and two seeds give two orders.
    #[test]
    fn test_ppg_aux_buffer_indices_shuffled_is_a_permutation() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 7);
        push(&mut buf, 9);
        let mut orders = Vec::new();
        for seed in 0..4_u64 {
            let order = buf.indices_shuffled(&mut StdRng::seed_from_u64(seed));
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..16).collect::<Vec<usize>>(), "seed {seed}");
            orders.push(order);
        }
        assert_ne!(orders[0], orders[1]);
    }
}
