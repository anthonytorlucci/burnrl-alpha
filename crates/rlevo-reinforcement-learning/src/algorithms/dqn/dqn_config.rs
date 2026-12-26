//! Hyperparameter configuration for the DQN algorithm.
//!
//! [`DqnTrainingConfig`] defines the shared off-policy value-based training
//! hyperparameters mirrored by
//! [`C51TrainingConfig`](crate::algorithms::c51::c51_config::C51TrainingConfig)
//! and
//! [`QrDqnTrainingConfig`](crate::algorithms::qrdqn::qrdqn_config::QrDqnTrainingConfig).
//! Its `$\epsilon$`-greedy schedule fields (`epsilon_start`, `epsilon_end`,
//! `epsilon_decay`) drive the crate-internal `EpsilonGreedy` schedule in
//! `exploration`, and every hyperparameter range is enforced by
//! [`Validate`] when constructing [`DqnAgent`](crate::algorithms::dqn::dqn_agent::DqnAgent).

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamConfig;
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

use crate::replay::{PrioritizedReplaySettings, UniformReplayConfig};
use crate::target::TargetUpdate;

/// Configuration structure for training a Deep Q-Network (DQN).
///
/// This struct holds all hyperparameters and configuration settings required
/// to initialize and train a DQN agent, including learning rates,
/// epsilon-greedy parameters, target-network cadence, and optimization
/// settings.
///
/// # Validation
///
/// [`DqnAgent::new`](crate::algorithms::dqn::dqn_agent::DqnAgent::new) calls
/// [`Validate::validate`] before constructing the agent and rejects:
///
/// - `batch_size == 0` or `batch_size > replay_buffer_capacity`
/// - `gamma`, `epsilon_start`, `epsilon_decay` outside `[0.0, 1.0]` or non-finite
/// - `epsilon_end` outside `[0.0, epsilon_start]` or non-finite
/// - `learning_rate <= 0.0` or non-finite
/// - `replay_buffer_capacity == 0` or `> MAX_BUFFER_CAPACITY`
/// - `train_frequency == 0`
/// - invalid [`PrioritizedReplaySettings`] when `prioritized_replay` is `Some`
///
/// [`target_update`](Self::target_update) is validated by construction via
/// [`TargetUpdate`] (ADR 0058), so a frozen target (`$\tau = 0$` or
/// `every == 0`) is unrepresentable — including across `Deserialize`.
///
/// # Examples
///
/// Tune it with struct-update syntax; the agent's constructor validates it.
///
/// ```rust
/// use rlevo_core::config::Validate;
/// use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
///
/// let cfg = DqnTrainingConfig {
///     learning_rate: 0.0005,
///     batch_size: 64,
///     ..Default::default()
/// };
/// assert!(cfg.validate().is_ok());
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DqnTrainingConfig {
    /// The number of samples processed before the model is updated.
    pub batch_size: usize,

    /// The discount factor (`$\gamma$`).
    ///
    /// A value between 0 and 1 that balances the importance of immediate rewards
    /// versus future rewards. A value close to 0 makes the agent short-sighted,
    /// while a value close to 1 makes it strive for long-term high reward.
    pub gamma: f64,

    /// The learning rate used by the optimizer.
    pub learning_rate: f64,

    /// The starting value for epsilon in the epsilon-greedy exploration strategy.
    ///
    /// Represents the initial probability of choosing a random action over the greedy action.
    pub epsilon_start: f64,

    /// The minimum value that epsilon can decay to.
    ///
    /// Ensures that there is always a small chance of exploration.
    pub epsilon_end: f64,

    /// The decay rate for epsilon.
    ///
    /// Multiplicative factor applied to epsilon after each step or episode to reduce exploration over time.
    pub epsilon_decay: f64,

    /// How the target network tracks the policy network: one cadence, one `$\tau$`.
    ///
    /// [`TargetUpdate`] is a single mechanism, not two (ADR 0058). Its cadence
    /// [`every`](TargetUpdate::every) decides *when* an update fires; its
    /// coefficient [`tau`](TargetUpdate::tau) decides *how far* the target
    /// moves when it does — `$\text{target} \leftarrow (1 - \tau) \cdot \text{target} + \tau \cdot \text{policy}$`. A periodic
    /// hard copy is not a second mechanism but the degenerate `$\tau = 1.0$`,
    /// spelled [`TargetUpdate::hard`]. The update is applied inside
    /// [`DqnAgent::learn_step`] and nowhere else, so no train loop can forget
    /// to drive it.
    ///
    /// # The cadence counts gradient updates — its neighbours count env steps
    ///
    /// [`every`](TargetUpdate::every) is a **gradient (optimizer) update**
    /// count (ADR 0059), matching Mnih et al. (2015), whose `C` is "measured in
    /// the number of *parameter updates*" (Extended Data Table 1), and Haarnoja
    /// et al. (2018a), whose target update sits inside "for each gradient step
    /// do". [`learning_starts`](Self::learning_starts) and
    /// [`train_frequency`](Self::train_frequency) stay in **environment
    /// steps**, because they gate whether a gradient step is taken at all.
    /// This config therefore carries two units deliberately, and only this note
    /// distinguishes them: at the default `train_frequency = 4`, a cadence of
    /// `10_000` gradient updates is 40 000 environment steps (Atari scale). For
    /// classic-control runs (`CartPole`, `Acrobot`) using hard syncs, start
    /// around `TargetUpdate::hard(125)`–`TargetUpdate::hard(250)` (500–1 000
    /// env steps at `train_frequency = 4`), or keep the scale-invariant
    /// `TargetUpdate::polyak(0.005, 1)` default.
    ///
    /// The counter fed to the cadence advances once per attempted optimizer
    /// step — including one skipped by the non-finite-loss guard (ADR 0056), so
    /// a diverging run cannot silently stretch the target-update rhythm.
    ///
    /// [`DqnAgent::learn_step`]: crate::algorithms::dqn::dqn_agent::DqnAgent::learn_step
    pub target_update: TargetUpdate,

    /// The maximum number of transitions to store in the replay buffer.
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

    /// Number of environment steps collected before learning starts.
    ///
    /// Acts as a warm-up period that fills the replay buffer with diverse
    /// transitions before the first gradient update, stabilising early
    /// training.
    pub learning_starts: usize,

    /// How often (in environment steps) a learning update is performed.
    ///
    /// `train_frequency = 4` means one gradient step every four env steps,
    /// matching the Nature-DQN setting.
    pub train_frequency: usize,

    /// If `true`, compute bootstrap targets using Double-DQN
    /// (`a* = argmax_a Q_online(s', a)`, then `y = Q_target(s', a*)`).
    ///
    /// Leave `false` for vanilla DQN.
    pub double_q: bool,

    /// Configuration for gradient clipping.
    ///
    /// [`GradientClippingConfig::Value(v)`](GradientClippingConfig::Value)
    /// clamps each gradient element independently to `[-v, v]` (the default is
    /// `Value(100.0)`). [`GradientClippingConfig::Norm(n)`](GradientClippingConfig::Norm)
    /// rescales each parameter tensor independently when its L2 norm exceeds
    /// `n` (per-tensor, not global norm). Set to `None` to disable clipping.
    pub clip_grad: Option<GradientClippingConfig>,

    /// Configuration for the optimizer (e.g., Adam).
    ///
    /// This defines the optimization algorithm used to update the network weights.
    pub optimizer: AdamConfig,

    /// Opt-in prioritized experience replay (Schaul et al. 2016).
    ///
    /// `None` (the default) uses uniform replay — the pre-PER behaviour, byte
    /// for byte. `Some` enables PER: transitions are drawn in proportion to
    /// `$(|\delta| + \epsilon)^\alpha$`, and the per-sample loss is scaled by max-normalized
    /// importance weights annealed over `beta_anneal_steps`. The priority signal
    /// is the absolute Huber TD error `$|\delta|$` (Schaul §3.3, direct).
    ///
    /// Buffer capacity comes from [`replay_buffer_capacity`](Self::replay_buffer_capacity); the
    /// remaining knobs (`$\alpha$`, `$\epsilon$`, `$\beta$` schedule) live on
    /// [`PrioritizedReplaySettings`]. Rainbow's ablation puts prioritized replay among the two most
    /// crucial of its seven components on the value-based side, which is why it is offered here
    /// (ADR 0050 §Context).
    pub prioritized_replay: Option<PrioritizedReplaySettings>,
}

impl Default for DqnTrainingConfig {
    /// Returns sensible defaults suited to small discrete-action environments.
    ///
    /// Key values: `batch_size = 32`, `gamma = 0.99`,
    /// `target_update = polyak(0.005, 1)`, `learning_rate = 1e-3`,
    /// `epsilon_start = 1.0` decaying to `0.01` at rate `0.995`,
    /// `replay_buffer_capacity = 10_000`, `learning_starts = 1_000`,
    /// `train_frequency = 4`, `double_q = false`, element-wise gradient value
    /// clipping at `$\pm 100$` (`GradientClippingConfig::Value(100.0)`).
    ///
    /// The target rule is a `$\tau$` = 0.005 Polyak step on **every** gradient update. That is
    /// bit-for-bit the pre-[`TargetUpdate`] behaviour: the old `tau = 0.005` soft update ran
    /// ungated inside every learn step, which in gradient-update units is exactly `every = 1`. The
    /// old `target_update_frequency = 10_000` is deliberately not carried over — it was inert under
    /// `tau > 0` and, read as a cadence under the unified rule, would collapse the Polyak schedule
    /// `$10\,000\times$` (ADR 0059 §Consequences).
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
            learning_starts: 1000,
            train_frequency: 4,
            double_q: false,
            clip_grad: Some(GradientClippingConfig::Value(100.0)),
            optimizer: AdamConfig::new(),
            prioritized_replay: None,
        }
    }
}

impl Validate for DqnTrainingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "DqnTrainingConfig";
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
        if let Some(per) = &self.prioritized_replay {
            per.validate()?;
        }
        // `target_update` carries no check here, deliberately: `TargetUpdate` is valid by
        // construction (ADR 0027 §3 — a validated newtype *removes* its paired `config::` line).
        // Its `PolyakTau` excludes `$\tau$` = 0.0 and its `NonZeroUsize` cadence excludes 0, so the
        // frozen-target combination the old cross-field check rejected is now unrepresentable
        // rather than merely rejected — including through `..Default::default()` struct update,
        // which `validate` never saw.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_BUFFER_CAPACITY;
    use rlevo_core::config::ConstraintKind;

    #[test]
    fn test_dqn_config_default_config_is_valid() {
        assert!(DqnTrainingConfig::default().validate().is_ok());
    }

    /// `replay_buffer_capacity` had a floor and no ceiling, so a
    /// `usize::MAX` sentinel — a unit slip, a deserialized garbage field —
    /// validated and went straight to the buffer constructor, where it aborts
    /// on a failed allocation or wraps the `SumTree` arithmetic. The rejection
    /// must be a **recoverable `Err`**, which is why this asserts on the
    /// returned error rather than using `#[should_panic]`: a panic here would
    /// be the bug, not the fix.
    #[test]
    fn test_dqn_config_rejects_replay_buffer_capacity_above_ceiling() {
        let err = DqnTrainingConfig {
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
    fn test_dqn_config_accepts_replay_buffer_capacity_at_ceiling() {
        let cfg = DqnTrainingConfig {
            replay_buffer_capacity: MAX_BUFFER_CAPACITY,
            ..Default::default()
        };
        cfg.validate().expect("the ceiling itself must validate");
    }

    /// The default is the behaviour-preserving one: the pre-[`TargetUpdate`]
    /// config ran a `tau = 0.005` Polyak step inside *every* learn step with
    /// the hard path inert, which in gradient-update units is `every = 1`.
    /// Pinned literally, because ADR 0059 §Consequences turns on this pair
    /// being `(0.005, 1)` and not the old `(0.005, 10_000)` transcription.
    #[test]
    fn test_dqn_config_default_target_update_is_polyak_every_gradient_update() {
        let cfg = DqnTrainingConfig::default();
        assert_eq!(cfg.target_update, TargetUpdate::polyak(0.005, 1));
        assert!(!cfg.target_update.is_hard());
        assert_eq!(cfg.target_update.every(), 1);
    }

    /// Replaces `rejects_frozen_target_network`, which asserted `validate`
    /// rejected `tau = 0.0` with `target_update_frequency = 0`. That state is
    /// no longer *rejected* — it is unrepresentable, so the assertion moves
    /// from `validate()` to the constructor (ADR 0058 §Consequences). This is
    /// strictly stronger: the old check could be bypassed by struct-update
    /// syntax on the two `pub` scalar fields, whereas no `DqnTrainingConfig`
    /// value can hold a frozen target at all now.
    #[test]
    fn test_dqn_config_frozen_target_is_unreachable_through_the_type() {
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

    /// Replaces `accepts_soft_updates_with_inert_hard_sync_frequency`. There is
    /// no longer an "inert" second knob to accept: every constructible
    /// `TargetUpdate` is live, and a config built from one validates.
    #[test]
    fn test_dqn_config_every_constructible_target_update_yields_a_valid_config() {
        for rule in [
            TargetUpdate::polyak(0.005, 1),
            TargetUpdate::polyak(0.5, 100),
            TargetUpdate::hard(1),
            TargetUpdate::hard(10_000),
        ] {
            let cfg = DqnTrainingConfig {
                target_update: rule,
                ..Default::default()
            };
            cfg.validate()
                .expect("a constructible TargetUpdate is always a valid config");
        }
    }

    #[test]
    fn test_dqn_config_rejects_gamma_out_of_range() {
        let err = DqnTrainingConfig {
            gamma: 1.5,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "gamma");
    }

    /// Replaces `rejects_nan_tau_from_struct_update_syntax`. `tau` used to be a
    /// `pub f64`, so struct-update syntax could hand an agent a `NaN` Polyak
    /// coefficient that would poison every target weight on the first soft
    /// update; `validate` was the only thing standing in the way.
    /// `PolyakTau` now rejects `NaN` at construction, so the struct-update
    /// route cannot even build the value to place in the field.
    #[test]
    fn test_dqn_config_nan_tau_cannot_be_constructed_for_struct_update_syntax() {
        assert!(TargetUpdate::try_polyak(f32::NAN, 1).is_err());
        // And a config built the struct-update way is necessarily valid, because the only `$\tau$`
        // it can carry came through `PolyakTau`.
        let config = DqnTrainingConfig {
            target_update: TargetUpdate::polyak(0.005, 1),
            ..Default::default()
        };
        assert!(config.validate().is_ok());
    }

    /// A batch larger than the buffer can never be sampled, so the agent
    /// would run to the end without one update. Equal sizes are legal.
    #[test]
    fn rejects_a_batch_larger_than_the_replay_buffer() {
        let err = DqnTrainingConfig {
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
            DqnTrainingConfig {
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
        let err = DqnTrainingConfig {
            epsilon_start: 0.05,
            epsilon_end: 1.0,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "epsilon_end");
        assert!(
            DqnTrainingConfig {
                epsilon_start: 0.3,
                epsilon_end: 0.3,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }
}
