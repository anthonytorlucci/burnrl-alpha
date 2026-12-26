//! Hyperparameter configuration for the QR-DQN (Quantile Regression DQN)
//! algorithm.
//!
//! Mirrors [`crate::algorithms::c51::c51_config::C51TrainingConfig`] for all
//! shared training hyperparameters, but replaces the categorical
//! distributional fields (`num_atoms`, `support`) with
//! [`num_quantiles`](QrDqnTrainingConfig::num_quantiles) and the Huber
//! threshold [`kappa`](QrDqnTrainingConfig::kappa). QR-DQN learns a
//! fixed-cardinality quantile function rather than a categorical
//! distribution over a fixed support, so no `[v_min, v_max]` range is
//! required.

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamConfig;
use burn::tensor::{Device, Tensor, TensorData};
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

use crate::replay::{PrioritizedReplaySettings, UniformReplayConfig};
use crate::target::TargetUpdate;

/// Configuration for training a Quantile Regression DQN (QR-DQN) agent.
///
/// Holds all hyperparameters required to initialise and train a
/// [`crate::algorithms::qrdqn::qrdqn_agent::QrDqnAgent`]. The distribution- specific fields are
/// [`num_quantiles`](Self::num_quantiles) and [`kappa`](Self::kappa); the rest are the standard DQN
/// knobs (learning rate, `$\gamma$`, `$\tau$`, `$\epsilon$` schedule, replay capacity, …).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QrDqnTrainingConfig {
    /// Minibatch size sampled from the replay buffer each learn step.
    pub batch_size: usize,

    /// Discount factor `$\gamma$` in `[0, 1]`.
    pub gamma: f64,

    /// Optimizer learning rate.
    pub learning_rate: f64,

    /// Initial `$\epsilon$` value for the `$\epsilon$`-greedy exploration schedule.
    pub epsilon_start: f64,

    /// Floor `$\epsilon$` value for the exploration schedule.
    pub epsilon_end: f64,

    /// Multiplicative decay applied to `$\epsilon$` each env step.
    pub epsilon_decay: f64,

    /// How the target network tracks the policy network: one cadence, one `$\tau$`.
    ///
    /// [`TargetUpdate`] is a single mechanism, not two (ADR 0058). Its cadence
    /// [`every`](TargetUpdate::every) decides *when* an update fires; its
    /// coefficient [`tau`](TargetUpdate::tau) decides *how far* the target
    /// moves when it does — `$\text{target} \leftarrow (1 - \tau) \cdot \text{target} + \tau \cdot \text{policy}$`. A
    /// periodic hard copy is not a second mechanism but the degenerate
    /// `$\tau = 1.0$`, spelled [`TargetUpdate::hard`]. The update is applied inside
    /// [`QrDqnAgent::learn_step`] and nowhere else, so no train loop can forget
    /// to drive it.
    ///
    /// # The cadence counts gradient updates — its neighbours count env steps
    ///
    /// [`every`](TargetUpdate::every) is a **gradient (optimizer) update**
    /// count (ADR 0059), matching Mnih et al. (2015), whose `C` is "measured in
    /// the number of *parameter updates*" (Extended Data Table 1).
    /// [`learning_starts`](Self::learning_starts) and
    /// [`train_frequency`](Self::train_frequency) stay in **environment
    /// steps**, because they gate whether a gradient step is taken at all.
    /// This config therefore carries two units deliberately, and only this note
    /// distinguishes them: at the default `train_frequency = 4`, a cadence of
    /// `10_000` gradient updates is 40 000 environment steps (Atari scale). For
    /// classic-control runs using hard syncs, prefer
    /// `TargetUpdate::hard(125)`–`TargetUpdate::hard(250)` (500–1 000 env steps
    /// at `train_frequency = 4`), or keep the default `polyak(0.005, 1)`.
    ///
    /// The counter fed to the cadence advances once per attempted optimizer
    /// step — including one skipped by the non-finite-loss guard (ADR 0056), so
    /// a diverging run cannot silently stretch the target-update rhythm.
    ///
    /// [`QrDqnAgent::learn_step`]: crate::algorithms::qrdqn::qrdqn_agent::QrDqnAgent::learn_step
    pub target_update: TargetUpdate,

    /// Maximum number of transitions retained in the replay buffer.
    ///
    /// Must be non-zero and at most
    /// `MAX_BUFFER_CAPACITY`. The ceiling is not
    /// a taste judgement: a misconfigured value (a unit slip, a `usize::MAX`
    /// sentinel) either aborts on a failed allocation or wraps the `SumTree`'s
    /// node arithmetic. Both bounds are checked by `UniformReplayConfig`,
    /// which `validate` delegates to, and which shares its ceiling with
    /// `PrioritizedReplayConfig` so toggling
    /// [`prioritized_replay`](Self::prioritized_replay) cannot move the
    /// accept/reject boundary. See
    /// `MAX_BUFFER_CAPACITY` for why `$2^{32}$`
    /// is the bound.
    pub replay_buffer_capacity: usize,

    /// Number of env steps collected before the first gradient update.
    pub learning_starts: usize,

    /// Period, in env steps, between gradient updates.
    pub train_frequency: usize,

    /// Number of quantiles `N` used to represent the return distribution.
    ///
    /// The default is 200 — the value from Dabney et al. (2018). Quantile
    /// midpoints `$\tau_i = (i + 0.5) / N$` are implied by this field alone.
    pub num_quantiles: usize,

    /// Huber threshold `$\kappa$` used by the quantile Huber loss. Values below
    /// `$\kappa$` are treated quadratically, above `$\kappa$` linearly. Default `1.0`.
    ///
    /// # Valid domain: finite and strictly positive
    ///
    /// [`validate`](Validate::validate) rejects `$\kappa \leq 0$` and every non-finite `$\kappa$`
    /// (`NaN` and `$\pm\infty$` alike, as
    /// [`ConstraintKind::NotFinite`](rlevo_core::config::ConstraintKind::NotFinite)).
    ///
    /// Dabney et al. (2018) Eq. (10) is
    /// `$\rho^\kappa_\tau(u) = |\tau - \mathbb{1}\{u<0\}| \cdot L_\kappa(u) / \kappa$`, so
    /// `$\kappa$` is a **divisor** and `$\kappa = 0$` evaluates `$0/0$`.
    ///
    /// There is no upper bound. A `$\kappa$` above `$\sqrt{2\,\text{f32::MAX}} \approx 2.6e19$`,
    /// where `$0.5 \cdot \kappa^2$` overflows `f32`, used to be rejected: the Huber loss blended
    /// its two branches with a 0/1 mask, and the linear branch of a small residual, `$-\infty$` at
    /// that size, turned the blend into `$0 \cdot (-\infty)$` = `NaN`. The loss now selects a
    /// branch per element, so the value it does not take is dropped. A `$\kappa$` that large is
    /// still a modelling mistake: every residual is in the quadratic branch and the loss is
    /// `$0.5u^2/\kappa$`, which is subnormal for ordinary residuals by `f32::MAX`.
    ///
    /// # What an invalid `$\kappa$` actually costs
    ///
    /// It does **not** corrupt the weights. Every QR-DQN update reads its loss scalar host-side and
    /// passes it through `FiniteLossGuard` (ADR 0056) *before* `backward()`, so a `NaN` loss skips
    /// the backward pass, the optimizer step, the target update, and the PER writeback. The failure
    /// mode is quieter than corruption and harder to spot: every update becomes a no-op while
    /// `gradient_updates` keeps advancing, so training runs to completion, reports its cadence
    /// faithfully, and learns nothing — discoverable only from a single one-shot `tracing::warn!`.
    /// Rejecting `$\kappa$` here fails fast with a named-field [`ConfigError`] instead of relying
    /// on a downstream generic guard and a silent stall.
    ///
    /// # Tiny `$\kappa$` is accepted and is not a `NaN`, but is not useful
    ///
    /// Subnormal `$\kappa$` (~`1e-45`) validates and produces a finite loss, because
    /// `$L_\kappa(u)$` underflows to `0.0` before the division does any damage. The measured loss
    /// is then exactly `0.0` for ordinary residuals: the gradient signal is flushed away by `f32`
    /// precision loss rather than by any modelled behaviour. This is documented, not rejected — the
    /// boundary is unrepresentable as a clean threshold and depends on the residual magnitudes.
    /// Values below ~`1e-20` should be treated as a modelling mistake.
    ///
    /// # `$\kappa = 0$` (QR-DQN-0) is not representable here
    ///
    /// The paper notes that "as `$\kappa$` → 0 the quantile Huber loss reverts to the quantile
    /// regression loss" — a **limit** statement, not an evaluation. The paper's own `$\kappa = 0$`
    /// variant, QR-DQN-0, is the strict quantile loss of Eq. (8),
    /// `$\rho_\tau(u) = u(\tau - \mathbb{1}\{u<0\})$`, a separate unsmoothed formula substituted
    /// for Eq. (10) rather than Eq. (10) at `$\kappa = 0$`. That unsmoothed path is not implemented
    /// in this crate, so QR-DQN-0 cannot be selected by setting this field to `0.0`. The default
    /// `1.0` is the paper's recommended QR-DQN-1, which outperformed QR-DQN-0 on Atari-57.
    pub kappa: f32,

    /// Optional gradient clipping. Defaults to element-wise value clipping at
    /// `$\pm 100$` (`GradientClippingConfig::Value(100.0)`); set to `Norm(n)` for
    /// per-tensor L2-norm clipping or `None` to disable.
    pub clip_grad: Option<GradientClippingConfig>,

    /// Optimizer configuration (Adam `$\beta$`'s, `$\epsilon$`, etc.).
    pub optimizer: AdamConfig,

    /// Opt-in prioritized experience replay (Schaul et al. 2016), `None` by
    /// default (uniform replay).
    ///
    /// The priority signal for QR-DQN is the per-sample **quantile Huber loss
    /// magnitude**.
    ///
    /// # This combination is uncited — a design choice by analogy, not a result
    ///
    /// Dabney et al. (2018) explicitly **decline** to combine QR-DQN with
    /// prioritized replay: "we expect both to benefit from … prioritized replay
    /// (Schaul et al. 2016). However, in our evaluations we compare the pure
    /// versions of C51 and QR-DQN **without these additions**." Using the
    /// quantile Huber loss as the priority signal extrapolates Rainbow's stated
    /// *principle* — prioritize transitions "by what the algorithm is
    /// minimizing" — to a case **no primary source ablates**. It is offered
    /// here as an opt-in, and this note is the whole of its provenance: there is
    /// no citation for it, and none should be added. Buffer capacity comes from
    /// [`replay_buffer_capacity`](Self::replay_buffer_capacity).
    pub prioritized_replay: Option<PrioritizedReplaySettings>,
}

impl QrDqnTrainingConfig {
    /// Builds the quantile-midpoint tensor `$[(i + 0.5) / N]_{i=0..N-1}$` on
    /// the requested backend and device. Shape: `(num_quantiles,)`.
    // Structural size of the distributional support (atom / quantile count). The
    // configs cap these in the low hundreds, so the value is exact in f32; a
    // non-finite or zero spacing is rejected by assertion before use.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn quantile_taus(&self, device: &Device) -> Tensor<1> {
        let n = self.num_quantiles;
        let data: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();
        Tensor::from_data(TensorData::new(data, vec![n]), device)
    }
}

impl Default for QrDqnTrainingConfig {
    /// Returns defaults consistent with Dabney et al. 2018 QR-DQN
    /// reference hyperparameters.
    ///
    /// [`target_update`](Self::target_update) is a `$\tau$` = 0.005 Polyak step on **every**
    /// gradient update. That is bit-for-bit the pre-[`TargetUpdate`] behaviour: the old
    /// `tau = 0.005` soft update ran ungated inside every learn step, which in gradient-update
    /// units is exactly `every = 1`. The old `target_update_frequency = 10_000` is deliberately not
    /// carried over — it was inert under `tau > 0` and, read as a cadence under the unified rule,
    /// would collapse the Polyak schedule `$10\,000\times$` (ADR 0059 §Consequences).
    fn default() -> Self {
        Self {
            batch_size: 32,
            gamma: 0.99,
            learning_rate: 0.001,
            epsilon_start: 1.0,
            epsilon_end: 0.01,
            epsilon_decay: 0.995,
            target_update: TargetUpdate::polyak(0.005, 1),
            replay_buffer_capacity: 10_000,
            learning_starts: 1_000,
            train_frequency: 4,
            num_quantiles: 200,
            kappa: 1.0,
            clip_grad: Some(GradientClippingConfig::Value(100.0)),
            optimizer: AdamConfig::new(),
            prioritized_replay: None,
        }
    }
}

impl Validate for QrDqnTrainingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "QrDqnTrainingConfig";
        config::nonzero(C, "batch_size", self.batch_size)?;
        config::in_range(C, "gamma", 0.0, 1.0, self.gamma)?;
        config::positive(C, "learning_rate", self.learning_rate)?;
        config::in_range(C, "epsilon_start", 0.0, 1.0, self.epsilon_start)?;
        // The schedule decays from `epsilon_start` down to `epsilon_end`, so
        // the end is bounded above by the start, not by 1.
        config::in_range(C, "epsilon_end", 0.0, self.epsilon_start, self.epsilon_end)?;
        config::in_range(C, "epsilon_decay", 0.0, 1.0, self.epsilon_decay)?;
        // `replay_buffer_capacity` carries no `config::` lines of its own: the
        // floor-and-ceiling predicate is single-sourced in
        // `UniformReplayConfig::validate`, which is the same check the buffer
        // this field feeds runs at construction. The error is relabelled to
        // name *this* config's field, so what the caller sees is byte-identical
        // to the two hand-written lines it replaces — only `kind` passes
        // through, and only the predicate's home moved (ADR 0050).
        UniformReplayConfig {
            capacity: self.replay_buffer_capacity,
        }
        .validate()
        .map_err(|e| ConfigError {
            config: C,
            field: "replay_buffer_capacity",
            ..e
        })?;
        // A batch is sampled without replacement from what the buffer holds,
        // so a batch larger than the buffer can never be drawn: `can_learn`
        // stays false and the run finishes without one gradient update.
        config::at_most(
            C,
            "batch_size",
            self.batch_size,
            self.replay_buffer_capacity,
        )?;
        config::nonzero(C, "train_frequency", self.train_frequency)?;
        config::nonzero(C, "num_quantiles", self.num_quantiles)?;
        // `$\kappa$` is the *divisor* of Dabney et al. (2018) Eq. (10), so the whole open interval
        // is required — not the closed `$[0, \infty]$` an `in_range` would accept. `$\kappa = 0$`
        // makes the loss evaluate `0/0` → NaN, reported as `NotPositive`. This half also catches
        // every non-finite `$\kappa$` — `NaN`, `$-\infty$`, and `$+\infty$` alike — which
        // `config::positive` reports as `NotFinite`, a distinct kind from `$\kappa = 0$`'s.
        config::positive(C, "kappa", f64::from(self.kappa))?;
        if let Some(per) = &self.prioritized_replay {
            per.validate()?;
        }
        // `target_update` carries no check here, deliberately: `TargetUpdate` is valid by
        // construction (ADR 0027 §3 — a validated newtype *removes* its paired `config::` line).
        // Its `PolyakTau` excludes `$\tau$` = 0.0 and its `NonZeroUsize` cadence excludes 0, so the
        // frozen target the old cross-field check rejected is now unrepresentable rather than
        // merely rejected — including through `..Default::default()` struct update, which
        // `validate` never saw.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_BUFFER_CAPACITY;
    use rlevo_core::config::ConstraintKind;

    #[test]
    fn test_qrdqn_config_defaults_are_200_quantiles_with_kappa_1() {
        let cfg = QrDqnTrainingConfig::default();
        assert_eq!(cfg.num_quantiles, 200);
        assert!((cfg.kappa - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_qrdqn_config_default_config_is_valid() {
        assert!(QrDqnTrainingConfig::default().validate().is_ok());
    }

    /// `replay_buffer_capacity` had a floor and no ceiling, so a
    /// `usize::MAX` sentinel — a unit slip, a deserialized garbage field —
    /// validated and went straight to the buffer constructor, where it aborts
    /// on a failed allocation or wraps the `SumTree` arithmetic. The rejection
    /// must be a **recoverable `Err`**, which is why this asserts on the
    /// returned error rather than using `#[should_panic]`: a panic here would
    /// be the bug, not the fix.
    #[test]
    fn test_qrdqn_config_rejects_replay_buffer_capacity_above_ceiling() {
        let err = QrDqnTrainingConfig {
            replay_buffer_capacity: usize::MAX,
            ..Default::default()
        }
        .validate()
        .expect_err("usize::MAX capacity must be rejected, not allocated");
        assert_eq!(err.field, "replay_buffer_capacity");
        let max = u64::try_from(MAX_BUFFER_CAPACITY).expect("the ceiling fits in u64");
        let got = u64::try_from(usize::MAX).expect("usize::MAX fits in u64 on this target");
        assert_eq!(err.kind, ConstraintKind::TooLarge { max, got });
    }

    /// The boundary is inclusive: the ceiling itself is a legal (if
    /// unallocatable) capacity, so the guard cannot be off by one.
    #[test]
    fn test_qrdqn_config_accepts_replay_buffer_capacity_at_ceiling() {
        let cfg = QrDqnTrainingConfig {
            replay_buffer_capacity: MAX_BUFFER_CAPACITY,
            ..Default::default()
        };
        cfg.validate().expect("the ceiling itself must validate");
    }

    #[test]
    fn test_qrdqn_config_rejects_zero_quantiles() {
        let err = QrDqnTrainingConfig {
            num_quantiles: 0,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "num_quantiles");
    }

    /// The default is behaviour-preserving: the old `tau = 0.005` soft update
    /// ran inside *every* learn step with the hard path inert, which in
    /// gradient-update units is `every = 1` (ADR 0059 §Consequences).
    #[test]
    fn test_qrdqn_config_default_target_update_is_polyak_every_gradient_update() {
        let cfg = QrDqnTrainingConfig::default();
        assert_eq!(cfg.target_update, TargetUpdate::polyak(0.005, 1));
        assert_eq!(cfg.target_update.every(), 1);
    }

    /// `$\kappa = 0$` makes Dabney et al. (2018) Eq. (10) evaluate `$0/0$`: the loss divides by
    /// `$\kappa$`, so the config boundary — not the loss — must reject it.
    #[test]
    fn test_qrdqn_config_rejects_zero_kappa() {
        let err = QrDqnTrainingConfig {
            kappa: 0.0,
            ..Default::default()
        }
        .validate()
        .expect_err("kappa = 0 divides by zero in the quantile Huber loss");
        assert_eq!(err.field, "kappa", "the error must name the kappa field");
        assert_eq!(
            err.kind,
            ConstraintKind::NotPositive { got: 0.0 },
            "κ = 0 must be rejected as NotPositive"
        );
    }

    /// Regression guard: a negative Huber threshold was already rejected and
    /// must stay rejected.
    #[test]
    fn test_qrdqn_config_rejects_negative_kappa() {
        let err = QrDqnTrainingConfig {
            kappa: -1.0,
            ..Default::default()
        }
        .validate()
        .expect_err("a negative Huber threshold is meaningless");
        assert_eq!(err.field, "kappa", "the error must name the kappa field");
        assert_eq!(
            err.kind,
            ConstraintKind::NotPositive { got: -1.0 },
            "a negative κ must be rejected as NotPositive"
        );
    }

    /// A non-finite `$\kappa$` is caught by `config::positive`, but as `NotFinite`, a *different*
    /// kind from `$\kappa = 0$`'s `NotPositive`, because "not a number" and "not above zero" are
    /// different complaints. `$+\infty$` is in the list: it is greater than zero, so only the
    /// finiteness half of the predicate stops it.
    #[test]
    fn test_qrdqn_config_rejects_non_finite_kappa() {
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            let err = QrDqnTrainingConfig {
                kappa: bad,
                ..Default::default()
            }
            .validate()
            .expect_err("kappa must be finite");
            assert_eq!(err.field, "kappa", "the error must name the kappa field");
            match err.kind {
                ConstraintKind::NotFinite { got } => assert_eq!(
                    got.is_nan(),
                    bad.is_nan(),
                    "NotFinite must carry the offending value verbatim, got {got}"
                ),
                other => panic!("{bad} must be rejected as NotFinite, got {other:?}"),
            }
        }
    }

    /// A finite `$\kappa$` has no upper bound, including one whose `$0.5\kappa^2$` overflows
    /// `f32`. Those were rejected while the Huber loss blended its branches and returned `NaN`
    /// there; the loss selects now, and its own tests show a finite loss and gradient at these
    /// values (`test_quantile_loss_and_gradient_are_finite_at_an_overflowing_kappa`).
    #[test]
    fn test_qrdqn_config_accepts_a_kappa_whose_linear_branch_overflows() {
        for kappa in [1.0_f32, 1e9, 2.6e19, 2.7e19, 1e20, f32::MAX] {
            QrDqnTrainingConfig {
                kappa,
                ..Default::default()
            }
            .validate()
            .unwrap_or_else(|err| panic!("a finite positive κ must validate, {kappa}: {err:?}"));
        }
    }

    /// Replaces `rejects_frozen_target_when_tau_and_frequency_are_both_zero`.
    /// The frozen-target state is no longer *rejected* by `validate` — it is
    /// unrepresentable, so the assertion moves to the constructor (ADR 0058
    /// §Consequences). That is strictly stronger: the old check could be
    /// bypassed by struct-update syntax on the two `pub` scalar fields.
    #[test]
    fn test_qrdqn_config_frozen_target_is_unreachable_through_the_type() {
        assert!(
            TargetUpdate::try_polyak(0.0, 1).is_err(),
            "τ = 0 fires on schedule and moves nothing — a frozen target"
        );
        assert!(
            TargetUpdate::try_polyak(0.005, 0).is_err(),
            "a cadence of 0 never fires — a frozen target"
        );
        assert!(
            TargetUpdate::try_polyak(0.0, 0).is_err(),
            "the pair the deleted cross-field check rejected"
        );
    }

    /// Replaces the three `accepts_*_configuration` tests, which enumerated the legal (`$\tau$`,
    /// frequency) combinations of the two-mechanism era. There is one mechanism now, so the
    /// property is simply: anything constructible is valid — hard included, since hard is
    /// `$\tau = 1.0$` on the same rule.
    #[test]
    fn test_qrdqn_config_every_constructible_target_update_yields_a_valid_config() {
        for rule in [
            TargetUpdate::polyak(0.005, 1),
            TargetUpdate::polyak(0.01, 100),
            TargetUpdate::hard(1),
            TargetUpdate::hard(500),
        ] {
            let cfg = QrDqnTrainingConfig {
                target_update: rule,
                ..Default::default()
            };
            cfg.validate()
                .expect("a constructible TargetUpdate is always a valid config");
        }
    }

    #[test]
    fn test_qrdqn_config_taus_midpoints_match_dabney_eq_9_for_n_4() {
        // N = 4 `$\Rightarrow \tau_i = (i + 0.5)/4 \Rightarrow \{0.125, 0.375, 0.625, 0.875\}$`.
        let device: Device = Device::flex();
        let cfg = QrDqnTrainingConfig {
            num_quantiles: 4,
            ..Default::default()
        };
        let taus: Tensor<1> = cfg.quantile_taus(&device);
        let v: Vec<f32> = taus
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read of a tensor this test just built");
        let expected = [0.125_f32, 0.375, 0.625, 0.875];
        for (got, want) in v.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    /// A batch larger than the buffer can never be sampled, so the agent
    /// would run to the end without one update. Equal sizes are legal.
    #[test]
    fn rejects_a_batch_larger_than_the_replay_buffer() {
        let err = QrDqnTrainingConfig {
            batch_size: 64,
            replay_buffer_capacity: 32,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "batch_size");
        assert!(matches!(
            err.kind,
            rlevo_core::config::ConstraintKind::TooLarge { max: 32, got: 64 }
        ));
        assert!(
            QrDqnTrainingConfig {
                batch_size: 32,
                replay_buffer_capacity: 32,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }

    /// `epsilon_end` above `epsilon_start` pins epsilon at the end value from
    /// the first decay: fully random for the whole run. Equal values are the
    /// constant schedule and stay legal.
    #[test]
    fn rejects_an_epsilon_end_above_epsilon_start() {
        let err = QrDqnTrainingConfig {
            epsilon_start: 0.05,
            epsilon_end: 1.0,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "epsilon_end");
        assert!(
            QrDqnTrainingConfig {
                epsilon_start: 0.3,
                epsilon_end: 0.3,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }
}
