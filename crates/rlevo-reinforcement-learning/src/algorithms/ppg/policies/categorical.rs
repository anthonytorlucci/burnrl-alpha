//! Discrete (categorical) policy head for Phasic Policy Gradient.
//!
//! Structurally identical to the PPO
//! [`CategoricalPolicyHead`](crate::algorithms::ppo::policies::CategoricalPolicyHead):
//! a two-layer `tanh` MLP feeding a softmax-logits head. PPG adds an
//! **auxiliary value head** `aux_value` fed off the same trunk; it is trained
//! only in the auxiliary phase and carries no gradient during the policy
//! phase.
//!
//! Sampling uses CPU-side Gumbel-max for the same bitwise-reproducibility
//! reason as the PPO categorical head.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{log_softmax, tanh};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::{Rng, RngExt};
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

use crate::algorithms::ppg::ppg_policy::PpgAuxValueHead;
use crate::algorithms::ppo::ppo_policy::{LogProbEntropy, PolicyOutput, PpoPolicy};

/// Construction-time configuration for [`PpgCategoricalPolicyHead`].
///
/// Specifies the observation dimensionality, hidden layer width, and action
/// count. All three values are needed before the Burn module can be
/// initialised because Burn's linear layers require static shapes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpgCategoricalPolicyHeadConfig {
    /// Observation feature count (flattened).
    pub obs_dim: usize,
    /// Hidden layer width. Applied to both hidden layers.
    pub hidden: usize,
    /// Number of discrete actions.
    pub num_actions: usize,
}

impl PpgCategoricalPolicyHeadConfig {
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
    /// # Errors
    ///
    /// Returns the first [`ConfigError`] reported by
    /// [`validate`](Validate::validate).
    pub fn try_init(&self, device: &Device) -> Result<PpgCategoricalPolicyHead, ConfigError> {
        self.validate()?;
        Ok(PpgCategoricalPolicyHead {
            fc1: LinearConfig::new(self.obs_dim, self.hidden).init(device),
            fc2: LinearConfig::new(self.hidden, self.hidden).init(device),
            logits_head: LinearConfig::new(self.hidden, self.num_actions).init(device),
            aux_value_head: LinearConfig::new(self.hidden, 1).init(device),
            num_actions: self.num_actions,
        })
    }
}

impl Validate for PpgCategoricalPolicyHeadConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "PpgCategoricalPolicyHeadConfig";
        config::nonzero(C, "obs_dim", self.obs_dim)?;
        config::nonzero(C, "hidden", self.hidden)?;
        config::nonzero(C, "num_actions", self.num_actions)?;
        Ok(())
    }
}

/// Two-hidden-layer MLP with a softmax policy head and a scalar auxiliary
/// value head sharing the trunk.
#[derive(Module, Debug)]
pub struct PpgCategoricalPolicyHead {
    fc1: Linear,
    fc2: Linear,
    logits_head: Linear,
    aux_value_head: Linear,
    num_actions: usize,
}

impl PpgCategoricalPolicyHead {
    /// Number of discrete actions this head was built for.
    #[must_use]
    pub fn num_actions(&self) -> usize {
        self.num_actions
    }

    /// Shared two-layer `tanh` trunk: `$\tanh(W_2 \tanh(W_1 \,\text{obs}))$`.
    ///
    /// Both the logits head and the auxiliary value head branch off this
    /// intermediate representation.
    fn trunk(&self, obs: Tensor<2>) -> Tensor<2> {
        let h = tanh(self.fc1.forward(obs));
        tanh(self.fc2.forward(h))
    }

    /// Deterministic discrete action index — the argmax over policy logits —
    /// without allocating a single-element `Vec<f32>`.
    // Action indices only. `argmax` yields a non-negative index in
    // `0..self.num_actions`, so the i64 -> usize cast cannot wrap or lose a
    // sign.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(crate) fn greedy_action_index(&self, obs: Tensor<2>) -> usize {
        let logits = PpgAuxValueHead::logits(self, obs);
        let idx: Tensor<2, Int> = logits.argmax(1);
        let data = idx.into_data().convert::<i64>();
        let slice = data
            .as_slice::<i64>()
            .expect("TensorData::convert::<i64> above guarantees i64 storage");
        slice[0] as usize
    }
}

impl PpgAuxValueHead<2> for PpgCategoricalPolicyHead {
    fn aux_value(&self, obs: Tensor<2>) -> Tensor<1> {
        let h = self.trunk(obs);
        self.aux_value_head.forward(h).squeeze_dim::<1>(1)
    }

    fn logits(&self, obs: Tensor<2>) -> Tensor<2> {
        let h = self.trunk(obs);
        self.logits_head.forward(h)
    }

    fn aux_value_and_logits(&self, obs: Tensor<2>) -> (Tensor<1>, Tensor<2>) {
        let h = self.trunk(obs);
        let aux_v = self.aux_value_head.forward(h.clone()).squeeze_dim::<1>(1);
        let logits = self.logits_head.forward(h);
        (aux_v, logits)
    }
}

impl PpoPolicy<2> for PpgCategoricalPolicyHead {
    type ActionTensor = Tensor<2, Int>;

    /// Always `1`: one discrete action index per step.
    fn action_dim(&self) -> usize {
        1
    }

    /// Samples one action per batch row using the Gumbel-max trick.
    ///
    /// Gumbel-max sampling (`argmax(logits + Gumbel noise)`) is equivalent to
    /// categorical sampling from `softmax(logits)` but avoids materialising
    /// a full probability vector on the accelerator. Noise is drawn from the
    /// caller-supplied `rng` so action selection is fully reproducible given
    /// the same seed — consistent with the host-RNG convention used across
    /// `rlevo-evolution` and `rlevo-reinforcement-learning`.
    ///
    /// Returns a [`PolicyOutput`] containing:
    /// - `action` — shape `(batch, 1)`, integer action index.
    /// - `log_prob` — shape `(batch,)`, log-probability of the sampled action.
    /// - `entropy` — shape `(batch,)`, per-row categorical entropy.
    ///
    /// # Panics
    ///
    /// Panics if the logits tensor cannot be read back as `f32`.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_possible_wrap)]
    fn sample_with_logprob(
        &self,
        obs: Tensor<2>,
        rng: &mut (impl Rng + ?Sized),
    ) -> PolicyOutput<Self::ActionTensor> {
        let device = obs.device();
        let logits = PpgAuxValueHead::logits(self, obs);
        // The row width is read from the logits, so the slicing below cannot
        // disagree with what the network produced.
        let [batch, num_actions] = logits.dims();
        let log_probs = log_softmax(logits.clone(), 1);

        let logits_data = logits.into_data().convert::<f32>();
        let logits_slice = logits_data
            .as_slice::<f32>()
            .expect("ppg categorical head: logits are f32");

        let mut sampled = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut best_i = 0_usize;
            let mut best_v = f32::NEG_INFINITY;
            let row = &logits_slice[b * num_actions..(b + 1) * num_actions];
            for (i, &l) in row.iter().enumerate() {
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

        let gathered = log_probs.clone().gather(1, action_2d.clone());
        let log_prob = gathered.squeeze_dim::<1>(1);

        let probs = log_probs.clone().exp();
        let entropy = (probs * log_probs).sum_dim(1).squeeze_dim::<1>(1).neg();

        PolicyOutput {
            action: action_2d,
            log_prob,
            entropy,
        }
    }

    /// Evaluates stored `actions` against the current policy to produce
    /// log-probabilities and entropy used by the clipped surrogate loss.
    ///
    /// `actions` has shape `(batch, 1)` and contains integer action indices;
    /// the function gathers the corresponding log-prob column from
    /// `log_softmax(logits)`.
    fn evaluate(&self, obs: Tensor<2>, actions: Self::ActionTensor) -> LogProbEntropy {
        let logits = PpgAuxValueHead::logits(self, obs);
        let log_probs = log_softmax(logits, 1);
        let gathered = log_probs.clone().gather(1, actions);
        let log_prob = gathered.squeeze_dim::<1>(1);
        let probs = log_probs.clone().exp();
        let entropy = (probs * log_probs).sum_dim(1).squeeze_dim::<1>(1).neg();
        LogProbEntropy { log_prob, entropy }
    }

    /// Extracts one row from an `(N, 1)` integer action tensor as a `Vec<f32>`.
    ///
    /// The returned vector always has length `1` (one action index). The `f32`
    /// cast is lossless for action indices within the 24-bit float mantissa
    /// range, which covers all practical discrete action spaces.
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
            .expect("ppg categorical action tensor is i64");
        vec![slice[0] as f32]
    }

    /// Rebuilds an `(n_rows, 1)` integer action tensor from a flat `f32` slice.
    ///
    /// `flat` must have exactly `n_rows` elements (one index per row).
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
            "ppg categorical: action_dim=1, so len must equal n_rows"
        );
        let as_i64: Vec<i64> = flat.iter().map(|&x| x as i64).collect();
        let t: Tensor<1, Int> = Tensor::from_data(TensorData::new(as_i64, vec![n_rows]), device);
        t.unsqueeze_dim::<2>(1)
    }

    /// Deterministic action — the argmax over the policy logits. Called on a
    /// [`valid`](burn::module::Module::valid) snapshot, it builds no autodiff
    /// graph.
    // Action indices only. `argmax` yields a non-negative index below
    // `A::ACTION_COUNT`, so the i64 -> usize narrowing can neither wrap nor lose a
    // sign; where an index round-trips through f32 it stays far below the 2^24
    // exact-integer limit. `from_index` bounds-checks on the way back.
    #[allow(clippy::cast_precision_loss)]
    fn deterministic_env_row(&self, obs: Tensor<2>) -> Vec<f32> {
        vec![self.greedy_action_index(obs) as f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rlevo_core::config::ConstraintKind;

    #[test]
    fn test_ppg_policies_categorical_representative_head_config_is_valid() {
        let cfg = PpgCategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 64,
            num_actions: 2,
        };
        assert!(cfg.validate().is_ok());
    }

    /// The regression lock for the zero-width-head bypass. PPG's head has no
    /// `log_std`, so it escapes the numerical failure that motivated the
    /// original issue — but it has the same *structural* bypass:
    /// `LinearConfig::new(0, hidden)` builds a zero-width layer without
    /// complaint, so an unvalidated `init` yields a head that is silently
    /// degenerate rather than rejected. `try_init` must reach every invariant
    /// `validate()` already checked, including the `aux_value_head` fed off
    /// the same trunk.
    #[test]
    fn test_ppg_policies_categorical_try_init_rejects_every_zero_dimension() {
        let device = Device::flex();
        let cases: [(PpgCategoricalPolicyHeadConfig, &str); 3] = [
            (
                PpgCategoricalPolicyHeadConfig {
                    obs_dim: 0,
                    hidden: 64,
                    num_actions: 2,
                },
                "obs_dim",
            ),
            (
                PpgCategoricalPolicyHeadConfig {
                    obs_dim: 4,
                    hidden: 0,
                    num_actions: 2,
                },
                "hidden",
            ),
            (
                PpgCategoricalPolicyHeadConfig {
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
            assert_eq!(err.config, "PpgCategoricalPolicyHeadConfig");
            assert_eq!(err.field, field);
            assert_eq!(err.kind, ConstraintKind::Zero);
        }
    }

    fn head() -> PpgCategoricalPolicyHead {
        let device = Device::flex();
        PpgCategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 8,
            num_actions: 3,
        }
        .try_init(&device)
        .expect("valid head config")
    }

    // Test fixture data: the loop counter and element count are bounded by small
    // constants declared in this test, far below f32's 2^24 exact-integer limit,
    // so every generated value is represented exactly.
    #[allow(clippy::cast_precision_loss)]
    fn obs(batch: usize) -> Tensor<2> {
        let device = Device::flex();
        let data: Vec<f32> = (0..batch * 4).map(|i| 0.01 * (i as f32)).collect();
        Tensor::<2>::from_data(TensorData::new(data, vec![batch, 4]), &device)
    }

    #[test]
    fn test_ppg_policies_categorical_aux_value_forward_shape_is_batch() {
        let h = head();
        let out = h.aux_value(obs(5));
        assert_eq!(out.dims(), [5]);
    }

    #[test]
    fn test_ppg_policies_categorical_logits_shape_matches_num_actions() {
        let h = head();
        let out = PpgAuxValueHead::logits(&h, obs(5));
        assert_eq!(out.dims(), [5, 3]);
    }

    #[test]
    fn test_ppg_policies_categorical_logprob_consistency() {
        let h = head();
        let o = obs(1);
        let mut rng = StdRng::seed_from_u64(11);
        let out = h.sample_with_logprob(o.clone(), &mut rng);
        let eval = h.evaluate(o, out.action.clone());
        let a = out.log_prob.into_scalar::<f32>();
        let b = eval.log_prob.into_scalar::<f32>();
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }

    #[test]
    fn test_ppg_policies_categorical_round_trips_action_rows() {
        let device: Device = Device::flex().autodiff();
        let a1d: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(vec![0_i64, 2, 1], vec![3]), &device);
        let a2d: Tensor<2, Int> = a1d.unsqueeze_dim::<2>(1);
        let row0 = <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&a2d, 0);
        let row2 = <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&a2d, 2);
        assert_eq!(row0, vec![0.0]);
        assert_eq!(row2, vec![1.0]);
        let rebuilt = <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_tensor_from_flat(
            &[0.0, 2.0, 1.0],
            3,
            &device,
        );
        let data = rebuilt.into_data().convert::<i64>();
        let slice = data.as_slice::<i64>().unwrap();
        assert_eq!(slice, &[0, 2, 1]);
    }

    // -------- batches, closed forms and the mode --------

    fn ppg_head(num_actions: usize, device: &Device) -> PpgCategoricalPolicyHead {
        PpgCategoricalPolicyHeadConfig {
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
    fn host_logits(head: &PpgCategoricalPolicyHead, obs: Tensor<2>) -> Vec<f32> {
        PpgAuxValueHead::logits(head, obs)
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
    fn test_ppg_policies_categorical_sampler_reads_each_rows_own_logits() {
        // The noise is `-ln(-ln u)` for `u` in `[1e-20, 1)`, so it lies in
        // about `[-3.9, 16.7]`: a lead of 21 cannot be overturned.
        const SAFE_LEAD: f32 = 21.0;

        let device = Device::flex();
        let head = ppg_head(4, &device).map(&mut Pattern::new(150.0));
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
            let sampled = <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(
                &out.action,
                row,
            );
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
    fn test_ppg_policies_categorical_batch_rows_agree_with_single_rows() {
        let device = Device::flex();
        let head = ppg_head(3, &device).map(&mut Pattern::new(0.6));

        let mut rng = StdRng::seed_from_u64(11);
        let batch = head.sample_with_logprob(rows(&device, &ROWS), &mut rng);
        let batch_idx: Vec<f32> = (0..3)
            .flat_map(|row| {
                <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(
                    &batch.action,
                    row,
                )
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
                <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(&one.action, 0);
            assert_eq!(idx, [batch_idx[row]], "row {row}: sampled index");

            let action = <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_tensor_from_flat(
                &idx, 1, &device,
            );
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
    fn test_ppg_policies_categorical_uniform_policy_has_the_closed_form_entropy() {
        let device = Device::flex();
        for n in [1_usize, 2, 5] {
            let head = ppg_head(n, &device).map(&mut Zero);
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
                        <PpgCategoricalPolicyHead as PpoPolicy<2>>::action_row_from_tensor(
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
    fn test_ppg_policies_categorical_deterministic_row_is_the_argmax_of_the_logits() {
        let device = Device::flex();
        let head = ppg_head(4, &device).map(&mut Pattern::new(1.5));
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

    /// Fused `aux_value_and_logits` must match separate `(aux_value, logits)`
    /// calls in both forward values and autodiff gradients across all layers,
    /// while sharing one trunk pass (#510).
    #[test]
    fn test_ppg_policies_categorical_aux_value_and_logits_matches_separate_outputs_and_grads() {
        let device = Device::flex().autodiff();
        let head = ppg_head(3, &device).map(&mut Pattern::new(0.4)).train();
        let input = rows(&device, &ROWS);

        let (fused_v, fused_logits) = head.aux_value_and_logits(input.clone());
        let sep_v = head.aux_value(input.clone());
        let sep_logits = PpgAuxValueHead::logits(&head, input);

        let fv = host(fused_v.clone());
        let sv = host(sep_v.clone());
        for (i, (a, b)) in fv.iter().zip(&sv).enumerate() {
            assert!((a - b).abs() < 1e-6, "aux_value row {i}: {a} vs {b}");
        }

        let fl = fused_logits
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 logits");
        let sl = sep_logits
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 logits");
        for (i, (a, b)) in fl.iter().zip(&sl).enumerate() {
            assert!((a - b).abs() < 1e-6, "logits entry {i}: {a} vs {b}");
        }

        let fused_loss = fused_v.sum() + fused_logits.sum();
        let sep_loss = sep_v.sum() + sep_logits.sum();
        let g_fused = fused_loss.backward();
        let g_sep = sep_loss.backward();

        for (name, p) in [
            ("fc1.weight", &head.fc1.weight),
            ("fc2.weight", &head.fc2.weight),
            ("logits_head.weight", &head.logits_head.weight),
            ("aux_value_head.weight", &head.aux_value_head.weight),
        ] {
            let a = p
                .grad(&g_fused)
                .expect("fused grad present")
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 grad");
            let b = p
                .grad(&g_sep)
                .expect("separate grad present")
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 grad");
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() < 1e-5,
                    "{name}[{i}] grad mismatch: fused={x} vs separate={y}"
                );
            }
        }
    }

    #[test]
    fn test_ppg_policies_categorical_greedy_action_index_selects_argmax_for_each_action() {
        use burn::module::Param;
        use burn::tensor::TensorData;

        let device = Device::flex();
        let mut head: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
            obs_dim: 2,
            hidden: 4,
            num_actions: 3,
        }
        .try_init(&device)
        .expect("valid head config");
        let obs: Tensor<2> = Tensor::zeros([1, 2], &device);

        for target in 0..3_usize {
            let mut bias = vec![-10.0_f32; 3];
            bias[target] = 10.0;
            head.logits_head.bias = Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(bias, vec![3]),
                &device,
            )));
            assert_eq!(
                head.greedy_action_index(obs.clone()),
                target,
                "greedy_action_index must select argmax action {target}"
            );
            assert_eq!(
                head.deterministic_env_row(obs.clone()),
                vec![f32::from(u8::try_from(target).expect("fits in u8"))],
                "deterministic_env_row must agree with greedy_action_index for action {target}"
            );
        }
    }
}
