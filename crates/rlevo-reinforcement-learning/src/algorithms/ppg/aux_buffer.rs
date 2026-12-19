//! Auxiliary-phase replay buffer for PPG.
//!
//! Accumulates policy-phase rollouts until drained by the auxiliary phase, so
//! that phase can train over the combined pool. The pool is **unbounded**:
//! [`AuxRolloutBuffer::push_slice`] never evicts, and [`AuxRolloutBuffer::is_ready`]
//! only *reports* that `n_iteration` rollouts have accumulated — it does not cap
//! them. Under the normal PPG loop the auxiliary phase calls
//! [`AuxRolloutBuffer::clear`] every `n_iteration` rollouts, which bounds the
//! pool in practice, and `clear` keeps the allocation for the next cycle.
//!
//! The pool is two flat columns, one entry per step, each pushed rollout
//! appended to the last (ADR 0116):
//!
//! - `obs` — the observations (CPU-resident, cloned at push time)
//! - `returns` — GAE target returns `advantages + values`, used as the
//!   regression target for both the main value net and the auxiliary value
//!   head
//!
//! A step's index in the pool is its position in that concatenation. A
//! caller's mistake is an `Err`, as in the rollout buffer.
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

use crate::algorithms::ppo::losses::LengthMismatch;
use crate::algorithms::ppo::rollout::{RolloutError, check_indices};
use crate::algorithms::shared::{row_len, upload_rows};
use rlevo_core::base::HostRow;

/// Accumulates finished rollouts' observations and returns until the
/// auxiliary phase is ready to run.
#[derive(Debug)]
pub struct AuxRolloutBuffer<O> {
    obs: Vec<O>,
    /// GAE target returns, aligned with `obs`.
    returns: Vec<f32>,
    /// Rollouts pushed since the last [`Self::clear`].
    rollouts: usize,
}

impl<O> Default for AuxRolloutBuffer<O> {
    fn default() -> Self {
        Self {
            obs: Vec::new(),
            returns: Vec::new(),
            rollouts: 0,
        }
    }
}

impl<O: Clone> AuxRolloutBuffer<O> {
    /// Creates an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one rollout's observations and returns, in collection order.
    /// A rollout of no steps still counts as one rollout.
    ///
    /// # Errors
    ///
    /// [`LengthMismatch`] if `returns.len() != obs.len()`; nothing is stored.
    pub fn push_slice(&mut self, obs: &[O], returns: &[f32]) -> Result<(), LengthMismatch> {
        LengthMismatch::check("obs", obs.len(), "returns", returns.len())?;
        self.obs.extend_from_slice(obs);
        self.returns.extend_from_slice(returns);
        self.rollouts += 1;
        Ok(())
    }

    /// `true` when the buffer holds at least `n_iteration` rollouts.
    #[must_use]
    pub fn is_ready(&self, n_iteration: usize) -> bool {
        self.rollouts >= n_iteration
    }

    /// Number of rollouts currently held.
    #[must_use]
    pub fn num_slices(&self) -> usize {
        self.rollouts
    }

    /// Total number of steps across all rollouts.
    #[must_use]
    pub fn len_steps(&self) -> usize {
        self.obs.len()
    }

    /// Drops all accumulated rollouts and keeps the allocation.
    pub fn clear(&mut self) {
        self.obs.clear();
        self.returns.clear();
        self.rollouts = 0;
    }

    /// Every pooled observation, in push order. The agent reads them once
    /// per auxiliary phase to compute the `$\pi_{old}$` logits.
    #[must_use]
    pub fn obs(&self) -> &[O] {
        &self.obs
    }

    /// Builds the minibatch of the pooled steps at `indices`, in that order,
    /// on `device`.
    ///
    /// Returns `(obs_tensor: [k, ..O::SHAPE], returns_tensor: [k])`.
    ///
    /// # Errors
    ///
    /// [`RolloutError::IndexOutOfRange`] for the first index that is not
    /// below [`Self::len_steps`].
    pub fn gather_minibatch<const BR: usize>(
        &self,
        indices: &[usize],
        device: &Device,
    ) -> Result<(Tensor<BR>, Tensor<1>), RolloutError>
    where
        O: HostRow,
    {
        check_indices(indices, self.len_steps())?;
        let n = indices.len();
        let mut obs_flat: Vec<f32> = Vec::with_capacity(n * row_len::<O>());
        let mut returns: Vec<f32> = Vec::with_capacity(n);
        for &i in indices {
            self.obs[i].write_host_row(&mut obs_flat);
            returns.push(self.returns[i]);
        }

        let obs_tensor: Tensor<BR> = upload_rows::<O, BR>(obs_flat, n, device);
        let returns_tensor: Tensor<1> =
            Tensor::from_data(TensorData::new(returns, vec![n]), device);
        Ok((obs_tensor, returns_tensor))
    }

    /// Every pooled step's index, once, in an order drawn from `rng`: one
    /// auxiliary epoch's visiting order.
    ///
    /// Pass `rng` from the caller's seeded source to keep sampling
    /// deterministic across runs.
    #[must_use]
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

    /// Pushes a rollout of `n` steps. Step `i` of the rollout pushed `k`-th
    /// (from zero) observes `[100k + i, 100k + i + 0.5]` and returns
    /// `1000k + i`, so every pooled number says where it came from.
    // The counts are small constants of these tests, far below f32's 2^24
    // exact-integer limit, so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn push(buf: &mut AuxRolloutBuffer<TestObs>, n: usize) {
        let k = buf.num_slices() as f32;
        let obs: Vec<TestObs> = (0..n)
            .map(|i| TestObs([100.0 * k + i as f32, 100.0 * k + i as f32 + 0.5]))
            .collect();
        let returns: Vec<f32> = (0..n).map(|i| 1000.0 * k + i as f32).collect();
        buf.push_slice(&obs, &returns)
            .expect("one return for each observation");
    }

    fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_into_vec::<f32>().expect("f32 data")
    }

    #[test]
    fn test_ppg_aux_buffer_accumulates_and_drains() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        assert!(!buf.is_ready(3));
        assert!(buf.is_ready(0));
        push(&mut buf, 4);
        push(&mut buf, 5);
        assert!(!buf.is_ready(3));
        push(&mut buf, 3);
        assert!(buf.is_ready(3));
        assert_eq!(buf.len_steps(), 12);
        assert_eq!(buf.num_slices(), 3);
        buf.clear();
        assert_eq!(buf.len_steps(), 0);
        assert_eq!(buf.num_slices(), 0);
        assert!(buf.obs().is_empty());
        assert!(!buf.is_ready(3));
        // The rollout pushed after a clear is the first again.
        push(&mut buf, 2);
        assert_eq!(buf.obs()[1].0, [1.0, 1.5]);
    }

    /// A rollout of no steps is still one rollout towards `n_iteration`.
    #[test]
    fn test_ppg_aux_buffer_counts_an_empty_rollout() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 0);
        push(&mut buf, 2);
        assert_eq!(buf.num_slices(), 2);
        assert_eq!(buf.len_steps(), 2);
    }

    /// The pool is the pushed rollouts end to end: a step's index is its
    /// position in that concatenation.
    #[test]
    fn test_ppg_aux_buffer_pools_rollouts_end_to_end() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 2); // indices 0, 1
        push(&mut buf, 3); // indices 2, 3, 4
        let rows: Vec<[f32; 2]> = buf.obs().iter().map(|o| o.0).collect();
        assert_eq!(
            rows,
            [
                [0.0, 0.5],
                [1.0, 1.5],
                [100.0, 100.5],
                [101.0, 101.5],
                [102.0, 102.5]
            ]
        );
    }

    /// Row `k` of both tensors is pooled step `indices[k]`, across rollout
    /// boundaries, out of order and with a repeat.
    #[test]
    fn test_ppg_aux_buffer_gather_minibatch_reads_the_steps_at_the_indices() {
        let device: Device = Device::flex();
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 3);
        push(&mut buf, 3);
        let (obs, returns) = buf
            .gather_minibatch::<2>(&[5, 0, 3, 2, 5], &device)
            .expect("pooled indices");
        assert_eq!(obs.dims(), [5, 2]);
        assert_eq!(returns.dims(), [5]);
        assert_eq!(host(returns), [1002.0, 0.0, 1000.0, 2.0, 1002.0]);
        assert_eq!(
            host(obs),
            [102.0, 102.5, 0.0, 0.5, 100.0, 100.5, 2.0, 2.5, 102.0, 102.5]
        );
    }

    /// The first index past the pool is reported, with the pool's size.
    #[test]
    fn test_ppg_aux_buffer_gather_minibatch_refuses_an_index_past_the_pool() {
        let device: Device = Device::flex();
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        assert_eq!(
            buf.gather_minibatch::<2>(&[0], &device).err(),
            Some(RolloutError::IndexOutOfRange { index: 0, len: 0 })
        );
        push(&mut buf, 2);
        push(&mut buf, 3);
        assert!(buf.gather_minibatch::<2>(&[4], &device).is_ok());
        assert_eq!(
            buf.gather_minibatch::<2>(&[1, 5, 0, 8], &device).err(),
            Some(RolloutError::IndexOutOfRange { index: 5, len: 5 })
        );
    }

    /// Observations and returns of unequal length are refused, either way
    /// round, and the pool is left as it was.
    #[test]
    fn test_ppg_aux_buffer_push_slice_refuses_mismatched_lengths() {
        let mut buf: AuxRolloutBuffer<TestObs> = AuxRolloutBuffer::new();
        push(&mut buf, 2);
        let two = [TestObs([0.0, 0.5]), TestObs([1.0, 1.5])];
        let refused = buf.push_slice(&two, &[0.0]);
        assert_eq!(
            refused,
            Err(LengthMismatch {
                left: "obs",
                left_len: 2,
                right: "returns",
                right_len: 1
            })
        );
        assert!(buf.push_slice(&two, &[0.0; 3]).is_err());
        assert_eq!(buf.num_slices(), 1);
        assert_eq!(buf.len_steps(), 2);
        assert_eq!(
            refused.expect_err("unequal").to_string(),
            "obs has 2 entries and returns has 1"
        );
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
