//! Discrete (categorical) policy head for PPO.
//!
//! Two-layer MLP with `tanh` activations (matching `CleanRL`'s discrete PPO
//! default) followed by a softmax over `num_actions` logits. Sampling is
//! done via **Gumbel-max on CPU** so the RNG is explicitly threaded and
//! bitwise-reproducible under the Flex backend.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{log_softmax, tanh};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::{Rng, RngExt};
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

use crate::algorithms::ppo::ppo_policy::{LogProbEntropy, PolicyOutput, PpoPolicy};

/// Construction-time knobs for [`CategoricalPolicyHead`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoricalPolicyHeadConfig {
    /// Observation feature count (flattened).
    pub obs_dim: usize,
    /// Hidden layer width. Applied to both hidden layers.
    pub hidden: usize,
    /// Number of discrete actions.
    pub num_actions: usize,
}

impl CategoricalPolicyHeadConfig {
    /// Validates the config, then constructs the module on `device` using
    /// Burn's default initializer.
    ///
    /// [`validate`](Validate::validate) runs first, so a zero `obs_dim`,
    /// `hidden`, or `num_actions` can never reach a built head — without it,
    /// `LinearConfig::new(0, hidden)` builds a zero-width layer silently. This
    /// is the *only* constructor: there is deliberately no infallible `init`,
    /// because an unchecked path would reinstate the bypass this method exists
    /// to close. The `try_` prefix marks the departure from Burn's own
    /// infallible `*Config::init` idiom.
    ///
    /// `CleanRL`'s orthogonal-init detail is a deferred follow-up; users who
    /// want it can post-process the module via a `ModuleMapper`.
    ///
    /// # Errors
    ///
    /// Returns the first [`ConfigError`] reported by
    /// [`validate`](Validate::validate).
    pub fn try_init(&self, device: &Device) -> Result<CategoricalPolicyHead, ConfigError> {
        self.validate()?;
        Ok(CategoricalPolicyHead {
            fc1: LinearConfig::new(self.obs_dim, self.hidden).init(device),
            fc2: LinearConfig::new(self.hidden, self.hidden).init(device),
            logits: LinearConfig::new(self.hidden, self.num_actions).init(device),
            num_actions: self.num_actions,
        })
    }
}

impl Validate for CategoricalPolicyHeadConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "CategoricalPolicyHeadConfig";
        config::nonzero(C, "obs_dim", self.obs_dim)?;
        config::nonzero(C, "hidden", self.hidden)?;
        config::nonzero(C, "num_actions", self.num_actions)?;
        Ok(())
    }
}

/// Two-hidden-layer MLP whose final head produces softmax logits over a
/// discrete action space.
#[derive(Module, Debug)]
pub struct CategoricalPolicyHead {
    fc1: Linear,
    fc2: Linear,
    logits: Linear,
    num_actions: usize,
}

impl CategoricalPolicyHead {
    /// Forward pass producing raw logits of shape `(batch, num_actions)`.
    #[must_use]
    pub fn logits(&self, obs: Tensor<2>) -> Tensor<2> {
        let h = tanh(self.fc1.forward(obs));
        let h = tanh(self.fc2.forward(h));
        self.logits.forward(h)
    }

    /// Number of discrete actions this head was built for.
    #[must_use]
    pub fn num_actions(&self) -> usize {
        self.num_actions
    }
}

impl PpoPolicy<2> for CategoricalPolicyHead {
    type ActionTensor = Tensor<2, Int>;

    /// Always `1`: a discrete action is a single index stored as one `f32` in
    /// the rollout buffer.
    fn action_dim(&self) -> usize {
        1
    }

    /// Samples one action per batch row using **Gumbel-max** on CPU, then
    /// returns the sampled index, its log-probability under the softmax
    /// distribution, and per-row entropy.
    ///
    /// Gumbel-max (`argmax(logits + Gumbel(0,1))`) is equivalent to categorical
    /// sampling but uses the explicit `rng` argument, keeping results
    /// bitwise-reproducible under seeded host RNGs regardless of backend.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    /// # Panics
    ///
    /// Panics if the logits tensor cannot be read back as `f32`.
    #[allow(clippy::cast_possible_wrap)]
    fn sample_with_logprob(
        &self,
        obs: Tensor<2>,
        rng: &mut (impl Rng + ?Sized),
    ) -> PolicyOutput<Self::ActionTensor> {
        let device = obs.device();

        // Forward through the autodiff module; we materialise logits on CPU to
        // sample, but also keep the autodiff tensor around so that the returned
        // log_prob / entropy stay differentiable (PPO uses these at update
        // time via `evaluate`, not directly from `sample_with_logprob`, so the
        // graph isn't actually needed — but keeping the tensors as
        // `Tensor<1>` keeps the trait surface consistent).
        let logits = self.logits(obs);
        // The row width is read from the logits, so the slicing below cannot
        // disagree with what the network produced.
        let [batch, num_actions] = logits.dims();
        let log_probs = log_softmax(logits.clone(), 1);

        // CPU-side Gumbel-max sampling for bitwise reproducibility under
        // flex. We read the logits data (cheap clone: ref-counted in Burn),
        // add Gumbel(0,1) noise, argmax per row.
        let logits_data = logits.clone().into_data().convert::<f32>();
        let logits_slice = logits_data
            .as_slice::<f32>()
            .expect("categorical head: logits are f32");

        let mut sampled = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut best_i = 0_usize;
            let mut best_v = f32::NEG_INFINITY;
            let row = &logits_slice[b * num_actions..(b + 1) * num_actions];
            for (i, &l) in row.iter().enumerate() {
                // Gumbel(0, 1) = -ln(-ln U) where U ~ Uniform(0, 1).
                let u: f32 = rng.random_range(1e-20_f32..1.0);
                let g = -(-u.ln()).ln();
                let v = l + g;
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            sampled.push(best_i as i64);
        }

        let action_1d: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(sampled, vec![batch]), &device);
        let action_2d: Tensor<2, Int> = action_1d.unsqueeze_dim::<2>(1);

        // log_prob of the sampled action per row.
        let gathered = log_probs.clone().gather(1, action_2d.clone());
        let log_prob = gathered.squeeze_dim::<1>(1);

        // Entropy = -`$\sum$` p `$\cdot$` log p per row.
        let probs = log_probs.clone().exp();
        let entropy = (probs * log_probs).sum_dim(1).squeeze_dim::<1>(1).neg();

        PolicyOutput {
            action: action_2d,
            log_prob,
            entropy,
        }
    }

    /// Computes log-probability and entropy of `actions` (integer indices, shape
    /// `(batch, 1)`) under the current softmax distribution given `obs`.
    ///
    /// Called by the PPO update loop for importance-ratio recomputation.
    fn evaluate(&self, obs: Tensor<2>, actions: Self::ActionTensor) -> LogProbEntropy {
        let logits = self.logits(obs);
        let log_probs = log_softmax(logits, 1);
        let gathered = log_probs.clone().gather(1, actions);
        let log_prob = gathered.squeeze_dim::<1>(1);
        let probs = log_probs.clone().exp();
        let entropy = (probs * log_probs).sum_dim(1).squeeze_dim::<1>(1).neg();
        LogProbEntropy { log_prob, entropy }
    }

    /// Extracts the action index at `row` as a single-element `Vec<f32>`.
    ///
    /// The buffer representation for discrete actions is the integer index
    /// cast to `f32`, so `action_tensor_from_flat` can invert this by casting
    /// back to `i64`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of bounds for `action`, or if `action` cannot be
    /// converted to `i64`.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_precision_loss)]
    fn action_row_from_tensor(action: &Self::ActionTensor, row: usize) -> Vec<f32> {
        let data = action
            .clone()
            .slice([row..row + 1, 0..1])
            .into_data()
            .convert::<i64>();
        let slice = data
            .as_slice::<i64>()
            .expect("categorical action tensor is i64");
        vec![slice[0] as f32]
    }

    /// Rebuilds the action tensor from a flat `f32` buffer slice of length
    /// `n_rows` (one index per row), casting each value to `i64` and reshaping
    /// to `(n_rows, 1)`.
    ///
    /// # Panics
    ///
    /// Panics if `flat.len() != n_rows`.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_possible_truncation)]
    fn action_tensor_from_flat(flat: &[f32], n_rows: usize, device: &Device) -> Self::ActionTensor {
        assert_eq!(
            flat.len(),
            n_rows,
            "categorical: action_dim=1, so len must equal n_rows"
        );
        let as_i64: Vec<i64> = flat.iter().map(|&x| x as i64).collect();
        let t: Tensor<1, Int> = Tensor::from_data(TensorData::new(as_i64, vec![n_rows]), device);
        t.unsqueeze_dim::<2>(1)
    }

    /// Returns the categorical mode (`argmax` over logits) as a single-element
    /// `Vec<f32>`, evaluated on the frozen plain (non-autodiff) device.
    ///
    /// No sampling noise — appropriate for evaluation and throughput benchmarking.
    ///
    /// # Panics
    ///
    /// Panics if the argmax tensor cannot be read back as `i64`.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_precision_loss)]
    fn deterministic_env_row(&self, obs: Tensor<2>) -> Vec<f32> {
        // Deterministic action = argmax over logits (the categorical mode).
        let idx: Tensor<2, Int> = self.logits(obs).argmax(1);
        let data = idx.into_data().convert::<i64>();
        let slice = data.as_slice::<i64>().expect("argmax index is i64");
        vec![slice[0] as f32]
    }
}

/// Convenience converter: extract a `DiscreteAction` value from a single
/// sampled action row produced by [`CategoricalPolicyHead`].
/// # Panics
///
/// Panics if `row` does not have exactly one component, or if the index it
/// carries is out of range for `A`.
#[must_use]
// Action indices only. `argmax` yields a non-negative index below
// `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
// sign; where an index round-trips through f32 it stays far below the 2^24
// exact-integer limit. `from_index` bounds-checks on the way back.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn discrete_action_from_row<A: rlevo_core::action::DiscreteAction>(row: &[f32]) -> A {
    assert_eq!(
        row.len(),
        1,
        "discrete action row must have exactly 1 component"
    );
    let idx = row[0] as usize;
    A::from_index(idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::config::ConstraintKind;

    #[test]
    fn test_ppo_categorical_representative_head_config_is_valid() {
        let cfg = CategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 64,
            num_actions: 2,
        };
        assert!(cfg.validate().is_ok());
    }

    /// The regression lock for the zero-width-head bypass. A categorical head
    /// has no `log_std`, so it escapes the numerical failure that motivated
    /// the original issue — but it has the same *structural* bypass:
    /// `LinearConfig::new(0, hidden)` builds a zero-width layer without
    /// complaint, so an unvalidated `init` yields a head that is silently
    /// degenerate rather than rejected. `try_init` must reach every invariant
    /// `validate()` already checked.
    #[test]
    fn test_ppo_categorical_try_init_rejects_every_zero_dimension() {
        let device = Device::flex();
        let cases: [(CategoricalPolicyHeadConfig, &str); 3] = [
            (
                CategoricalPolicyHeadConfig {
                    obs_dim: 0,
                    hidden: 64,
                    num_actions: 2,
                },
                "obs_dim",
            ),
            (
                CategoricalPolicyHeadConfig {
                    obs_dim: 4,
                    hidden: 0,
                    num_actions: 2,
                },
                "hidden",
            ),
            (
                CategoricalPolicyHeadConfig {
                    obs_dim: 4,
                    hidden: 64,
                    num_actions: 0,
                },
                "num_actions",
            ),
        ];
        for (cfg, field) in cases {
            let err = cfg
                .try_init(&device)
                .expect_err("an invalid config must not build a head");
            assert_eq!(err.config, "CategoricalPolicyHeadConfig");
            assert_eq!(err.field, field);
            assert_eq!(err.kind, ConstraintKind::Zero);
        }
    }

    /// A categorical policy has no scale parameter, so it must take
    /// [`PpoPolicy::min_log_std`]'s `None` default rather than inventing a
    /// value — the field is shared with the Gaussian head via `PpoUpdateStats`.
    #[test]
    fn test_ppo_categorical_categorical_head_reports_no_min_log_std() {
        let device = Device::flex();
        let head: CategoricalPolicyHead = CategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 8,
            num_actions: 3,
        }
        .try_init(&device)
        .expect("valid head config");
        assert!(
            <CategoricalPolicyHead as PpoPolicy<2>>::min_log_std(&head).is_none(),
            "a categorical head has no log_std"
        );
    }

    #[test]
    fn test_ppo_categorical_logprob_consistency() {
        let device = Device::flex();
        let cfg = CategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 8,
            num_actions: 3,
        };
        let head: CategoricalPolicyHead = cfg.try_init(&device).expect("valid head config");

        // Deterministic obs.
        let obs: Tensor<2> = Tensor::from_data(
            TensorData::new(vec![0.1_f32, -0.2, 0.3, 0.4], vec![1, 4]),
            &device,
        );
        let mut rng = StdRng::seed_from_u64(7);
        let out = head.sample_with_logprob(obs.clone(), &mut rng);

        // Re-evaluate on the sampled action; log_prob should match.
        let eval = head.evaluate(obs, out.action.clone());
        let a = out.log_prob.into_scalar::<f32>();
        let b = eval.log_prob.into_scalar::<f32>();
        assert!(
            (a - b).abs() < 1e-5,
            "sample log_prob {a} vs evaluate log_prob {b}"
        );
        assert!(
            (out.entropy.into_scalar::<f32>() - eval.entropy.into_scalar::<f32>()).abs() < 1e-5
        );
    }

    #[test]
    fn test_ppo_categorical_round_trips_action_rows() {
        let device = Device::flex();
        // Build a toy action tensor of shape (3, 1).
        let a1d: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(vec![0_i64, 2, 1], vec![3]), &device);
        let a2d: Tensor<2, Int> = a1d.unsqueeze_dim::<2>(1);

        let row0 = <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&a2d, 0);
        let row2 = <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&a2d, 2);
        assert_eq!(row0, vec![0.0]);
        assert_eq!(row2, vec![1.0]);

        let rebuilt = <CategoricalPolicyHead as PpoPolicy<2>>::action_tensor_from_flat(
            &[0.0, 2.0, 1.0],
            3,
            &device,
        );
        let data = rebuilt.into_data().convert::<i64>();
        let slice = data.as_slice::<i64>().unwrap();
        assert_eq!(slice, &[0, 2, 1]);
    }

    // -------- batches, closed forms and the mode --------

    fn ppo_head(num_actions: usize, device: &Device) -> CategoricalPolicyHead {
        CategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 8,
            num_actions,
        }
        .try_init(device)
        .expect("valid head config")
    }

    /// Three observation rows of four features, all different.
    const ROWS: [[f32; 4]; 3] = [
        [0.1, -0.2, 0.3, 0.4],
        [-1.5, 0.7, 0.0, 2.0],
        [0.9, 0.9, -0.6, -1.1],
    ];

    fn rows(device: &Device, rows: &[[f32; 4]]) -> Tensor<2> {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::from_data(TensorData::new(flat, vec![rows.len(), 4]), device)
    }

    fn host(t: Tensor<1>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 read")
    }

    /// Sets every parameter to zero, so every logit is zero and the policy
    /// is uniform.
    struct Zero;

    impl burn::module::ModuleMapper for Zero {
        fn map_float<const D: usize>(
            &mut self,
            param: burn::module::Param<Tensor<D>>,
        ) -> burn::module::Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            burn::module::Param::from_mapped_value(id, tensor.mul_scalar(0.0), mapper)
        }
    }

    /// Replaces every parameter with a fixed pattern of the given amplitude,
    /// a different phase for each parameter. Initialisation is not seeded in
    /// these tests, and a test that needs the rows of a batch to differ, or
    /// the largest logit to move, cannot leave that to a random draw.
    struct Pattern {
        amplitude: f32,
        phase: f32,
    }

    impl Pattern {
        fn new(amplitude: f32) -> Self {
            Self {
                amplitude,
                phase: 0.0,
            }
        }
    }

    impl burn::module::ModuleMapper for Pattern {
        #[allow(clippy::cast_precision_loss)]
        fn map_float<const D: usize>(
            &mut self,
            param: burn::module::Param<Tensor<D>>,
        ) -> burn::module::Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            let shape = tensor.dims();
            self.phase += 1.0;
            let values: Vec<f32> = (0..shape.iter().product::<usize>())
                .map(|i| (i as f32 * 0.7 + self.phase).sin() * self.amplitude)
                .collect();
            let patterned =
                Tensor::from_data(TensorData::new(values, shape.to_vec()), &tensor.device());
            burn::module::Param::from_mapped_value(id, patterned, mapper)
        }
    }

    /// Twenty-four observation rows that move the largest logit around.
    fn spread() -> Vec<[f32; 4]> {
        (0..24_u8)
            .map(|k| {
                let x = f32::from(k);
                [
                    x * 0.37 - 4.0,
                    3.0 - x * 0.21,
                    (x * 1.3).sin() * 3.0,
                    x * 0.11,
                ]
            })
            .collect()
    }

    /// Row-major host logits of `head` for `obs`.
    fn host_logits(head: &CategoricalPolicyHead, obs: Tensor<2>) -> Vec<f32> {
        CategoricalPolicyHead::logits(head, obs)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 read")
    }

    /// The index of the largest value, and its lead over the next one.
    fn argmax_and_lead(row: &[f32]) -> (usize, f32) {
        let (mut best, mut second) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
        for (i, &l) in row.iter().enumerate() {
            if l > best.1 {
                second = best.1;
                best = (i, l);
            } else if l > second {
                second = l;
            }
        }
        (best.0, best.1 - second)
    }

    /// The sampler reads each row's own logits. With logits far enough apart
    /// that the Gumbel noise cannot reorder them, the sample is the row's
    /// argmax, and the rows here have different ones. A sampler that read
    /// one row for every row, or the wrong width, returns another index.
    #[test]
    fn test_ppo_categorical_sampler_reads_each_rows_own_logits() {
        // The noise is `-ln(-ln u)` for `u` in `[1e-20, 1)`, so it lies in
        // about `[-3.9, 16.7]`: a lead of 21 cannot be overturned.
        const SAFE_LEAD: f32 = 21.0;

        let device = Device::flex();
        let head = ppo_head(4, &device).map(&mut Pattern::new(150.0));
        let spread = spread();
        let logits = host_logits(&head, rows(&device, &spread));
        let out = head.sample_with_logprob(rows(&device, &spread), &mut StdRng::seed_from_u64(2));

        let mut decided = std::collections::BTreeSet::new();
        let mut checked = 0;
        for (row, logits) in logits.chunks(4).enumerate() {
            let (argmax, lead) = argmax_and_lead(logits);
            if lead < SAFE_LEAD {
                continue;
            }
            let sampled =
                <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&out.action, row);
            #[allow(clippy::cast_precision_loss)]
            let expected = argmax as f32;
            assert_eq!(sampled, [expected], "row {row}: logits {logits:?}");
            decided.insert(argmax);
            checked += 1;
        }
        assert!(
            checked >= 6 && decided.len() >= 2,
            "{checked} rows had a safe lead, over {} distinct actions",
            decided.len()
        );
    }

    /// A batch of three rows gives, for each row, what that row gives alone:
    /// the same sampled index from the same random stream, and the same
    /// log-probability and entropy from `evaluate`. A wrong stride in the
    /// sampler's row slice or in the batched `gather` breaks one of them.
    #[test]
    fn test_ppo_categorical_batch_rows_agree_with_single_rows() {
        let device = Device::flex();
        let head = ppo_head(3, &device).map(&mut Pattern::new(0.6));

        let mut rng = StdRng::seed_from_u64(11);
        let batch = head.sample_with_logprob(rows(&device, &ROWS), &mut rng);
        let batch_idx: Vec<f32> = (0..3)
            .flat_map(|row| {
                <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&batch.action, row)
            })
            .collect();
        let sampled_lp = host(batch.log_prob);
        let eval = head.evaluate(rows(&device, &ROWS), batch.action.clone());
        let (eval_lp, eval_ent) = (host(eval.log_prob), host(eval.entropy));

        // The sampler draws row by row, so one stream serves both.
        let mut rng = StdRng::seed_from_u64(11);
        for row in 0..3 {
            let one = head.sample_with_logprob(rows(&device, &ROWS[row..=row]), &mut rng);
            let idx =
                <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&one.action, 0);
            assert_eq!(idx, [batch_idx[row]], "row {row}: sampled index");

            let action =
                <CategoricalPolicyHead as PpoPolicy<2>>::action_tensor_from_flat(&idx, 1, &device);
            let single = head.evaluate(rows(&device, &ROWS[row..=row]), action);
            let (lp, ent) = (host(single.log_prob)[0], host(single.entropy)[0]);
            assert!((lp - eval_lp[row]).abs() < 1e-5, "row {row}: log-prob");
            assert!((lp - sampled_lp[row]).abs() < 1e-5, "row {row}: sampled");
            assert!((ent - eval_ent[row]).abs() < 1e-5, "row {row}: entropy");
        }
        assert!(
            (eval_ent[0] - eval_ent[1]).abs() > 1e-6 || (eval_ent[1] - eval_ent[2]).abs() > 1e-6,
            "the rows must differ, or a mixed-up row would pass: {eval_ent:?}"
        );
    }

    /// With every logit zero the policy is uniform over `n` actions: the
    /// entropy is `ln n` and every action's log-probability is `-ln n`. With
    /// one action both are zero and the sample is always that action.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_ppo_categorical_uniform_policy_has_the_closed_form_entropy() {
        let device = Device::flex();
        for n in [1_usize, 2, 5] {
            let head = ppo_head(n, &device).map(&mut Zero);
            let mut rng = StdRng::seed_from_u64(5);
            let out = head.sample_with_logprob(rows(&device, &ROWS), &mut rng);
            let ln_n = (n as f32).ln();
            for (row, (lp, ent)) in host(out.log_prob)
                .into_iter()
                .zip(host(out.entropy))
                .enumerate()
            {
                assert!((ent - ln_n).abs() < 1e-5, "n {n}, row {row}: entropy {ent}");
                assert!((lp + ln_n).abs() < 1e-5, "n {n}, row {row}: log-prob {lp}");
            }
            if n == 1 {
                let indices: Vec<f32> = (0..3)
                    .flat_map(|row| {
                        <CategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(
                            &out.action,
                            row,
                        )
                    })
                    .collect();
                assert_eq!(indices, [0.0, 0.0, 0.0]);
            }
        }
    }

    /// The deterministic row is the index of the largest logit of the first
    /// row, for observations that put the largest logit in different places.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_ppo_categorical_deterministic_row_is_the_argmax_of_the_logits() {
        let device = Device::flex();
        let head = ppo_head(4, &device).map(&mut Pattern::new(1.5));
        let mut modes = std::collections::BTreeSet::new();
        for row in spread() {
            let logits = host_logits(&head, rows(&device, &[row]));
            let (argmax, _) = argmax_and_lead(&logits);
            assert_eq!(
                head.deterministic_env_row(rows(&device, &[row])),
                [argmax as f32],
                "logits {logits:?}"
            );
            modes.insert(argmax);
        }
        assert!(modes.len() > 1, "every observation had one mode: {modes:?}");
    }
}
