//! Hyperparameter configuration for the TD3 algorithm.
//!
//! Fields and defaults track `CleanRL`'s `td3_continuous_action.py` so that reproducing published
//! Pendulum/MuJoCo numbers is a matter of plugging the same values in. TD3 extends DDPG with two
//! extra knobs on top of
//! [`DdpgTrainingConfig`](crate::algorithms::ddpg::ddpg_config::DdpgTrainingConfig): Gaussian
//! target-policy-smoothing noise `$\sigma$` (`policy_noise`) and its symmetric clip range
//! (`noise_clip`).

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamConfig;
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

use crate::replay::UniformReplayConfig;
use crate::target::TargetUpdate;

/// Configuration for training a Twin Delayed DDPG (TD3) agent.
///
/// # Examples
///
/// Tune it with struct-update syntax; the agent's constructor validates it.
///
/// ```rust
/// use rlevo_core::config::Validate;
/// use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;
///
/// let cfg = Td3TrainingConfig {
///     batch_size: 128,
///     policy_noise: 0.2,
///     noise_clip: 0.5,
///     ..Default::default()
/// };
/// assert!(cfg.validate().is_ok());
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Td3TrainingConfig {
    /// Maximum number of transitions stored in the replay buffer.
    ///
    /// Must be non-zero and at most
    /// `MAX_BUFFER_CAPACITY`. The ceiling is not
    /// a taste judgement: a misconfigured value (a unit slip, a `usize::MAX`
    /// sentinel) would otherwise reach `VecDeque::with_capacity` and abort the
    /// process on a failed allocation. Both bounds are checked by
    /// `UniformReplayConfig`, which `validate` delegates to; see
    /// `MAX_BUFFER_CAPACITY` for why `$2^{32}$`
    /// is the bound.
    pub replay_buffer_capacity: usize,
    /// Mini-batch size drawn from the replay buffer each learn step.
    pub batch_size: usize,
    /// Number of warm-up env steps before the first gradient update; during
    /// warm-up the agent acts with uniformly random actions on `[low, high]`.
    pub learning_starts: usize,
    /// Learning rate for the actor's Adam optimizer.
    pub actor_lr: f64,
    /// Learning rate for both critics' Adam optimizers (a shared schedule).
    pub critic_lr: f64,
    /// Discount factor `$\gamma$` applied to the bootstrap target.
    pub gamma: f32,
    /// Standard deviation `$\sigma$` of the Gaussian exploration noise added to the actor's output
    /// at action selection time (before clipping to `[low, high]`).
    pub exploration_noise: f32,
    /// Standard deviation `$\sigma$` of the Gaussian noise added to the *target* actor's output
    /// during target-Q computation (target-policy smoothing). `0.2` matches `CleanRL`'s default.
    ///
    /// Validated to lie in `[0.0, 6.0 * noise_clip]`: past `$6\sigma$`, over 99.7% of draws
    /// saturate the symmetric clip and smoothing silently degenerates into a two-point
    /// `$\pm\text{noise\_clip}$` distribution; when `noise_clip == 0.0`, only
    /// `policy_noise == 0.0` is accepted.
    pub policy_noise: f32,
    /// Symmetric clip applied to the target-policy-smoothing noise: the raw
    /// noise is bounded to `[-noise_clip, +noise_clip]` before being added to
    /// the target action. `0.5` matches `CleanRL`'s default.
    pub noise_clip: f32,
    /// Critic-update cadence at which the **actor** update runs — TD3's delay
    /// `d` (Fujimoto et al. 2018 §5.2). `policy_frequency = 2` matches
    /// `CleanRL`'s default.
    ///
    /// This governs the actor only. Before ADR 0058 it silently doubled as the
    /// cadence of all three target networks; that role now belongs to
    /// [`target_update`](Self::target_update), so the two are independently
    /// settable.
    pub policy_frequency: usize,
    /// Update rule for the target actor and both critic targets: the Polyak coefficient `$\tau$`
    /// and the cadence at which it fires.
    ///
    /// The cadence counts **gradient (critic) updates**, not environment steps
    /// (ADR 0059) — unlike [`learning_starts`](Self::learning_starts), which is
    /// in env steps. The default `TargetUpdate::polyak(0.005, 2)` reproduces
    /// the pre-ADR-0058 behaviour exactly: `CleanRL`'s `tau = 0.005`, fired on
    /// the same cadence the default `policy_frequency = 2` used to impose —
    /// which is also Fujimoto §5.2's "update the policy *and* target networks
    /// after `d` critic updates", now stated rather than implied.
    pub target_update: TargetUpdate,
    /// Optional gradient clipping applied to actor and both critic grads.
    pub clip_grad: Option<GradientClippingConfig>,
    /// Base Adam configuration; cloned for each optimizer so actor and both critics share
    /// `$\beta$`-params but keep independent moment estimates.
    pub optimizer: AdamConfig,
}

impl Default for Td3TrainingConfig {
    /// `CleanRL`'s default hyperparameters for `td3_continuous_action.py`.
    fn default() -> Self {
        Self {
            replay_buffer_capacity: 1_000_000,
            batch_size: 256,
            learning_starts: 25_000,
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            gamma: 0.99,
            exploration_noise: 0.1,
            policy_noise: 0.2,
            noise_clip: 0.5,
            policy_frequency: 2,
            target_update: TargetUpdate::polyak(0.005, 2),
            clip_grad: None,
            optimizer: AdamConfig::new(),
        }
    }
}

impl Validate for Td3TrainingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "Td3TrainingConfig";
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
        config::nonzero(C, "batch_size", self.batch_size)?;
        config::positive(C, "actor_lr", self.actor_lr)?;
        config::positive(C, "critic_lr", self.critic_lr)?;
        config::in_range(C, "gamma", 0.0, 1.0, f64::from(self.gamma))?;
        config::in_range(
            C,
            "exploration_noise",
            0.0,
            f64::INFINITY,
            f64::from(self.exploration_noise),
        )?;
        config::in_range(
            C,
            "noise_clip",
            0.0,
            f64::INFINITY,
            f64::from(self.noise_clip),
        )?;
        // Reject `policy_noise > 6.0 * noise_clip`: past 6 sigma, >99.7% of
        // draws saturate the clip and Gaussian smoothing collapses to a
        // two-point `±noise_clip` distribution. Also rejects a positive
        // `policy_noise` paired with `noise_clip == 0.0` (which would silently
        // clamp every noise draw to zero). Account for 1-ULP `f32` rounding
        // when `noise_clip > 0.0` so valid `f32` pairs like `6.0_f32 * 0.1_f32`
        // or deserialized `{ noise_clip: 0.35, policy_noise: 2.1 }` pass.
        let exact_hi = 6.0 * f64::from(self.noise_clip);
        let f32_hi = 6.0 * self.noise_clip;
        let max_policy_noise = if self.noise_clip > 0.0 && f32_hi.is_finite() {
            exact_hi.max(f64::from(f32_hi.next_up()))
        } else {
            exact_hi
        };
        config::in_range(
            C,
            "policy_noise",
            0.0,
            max_policy_noise,
            f64::from(self.policy_noise),
        )?;
        config::at_least(C, "policy_frequency", self.policy_frequency, 1)?;
        // `target_update` carries no check here: `TargetUpdate` is valid by construction (`$\tau$`
        // `$\in$` (0, 1], cadence `$\geq$` 1), so the newtype *removes* the paired
        // `config::in_range(C, "tau", ...)` line rather than duplicating it — ADR 0027 §3, ADR 0058
        // §Consequences.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_BUFFER_CAPACITY;
    use rlevo_core::config::ConstraintKind;

    /// `replay_buffer_capacity` had a floor and no ceiling, so a
    /// `usize::MAX` sentinel — a unit slip, a deserialized garbage field —
    /// validated and went straight to `UniformReplay::new`, which aborts the
    /// process on the failed allocation. The rejection must be a **recoverable
    /// `Err`**, which is why this asserts on the returned error rather than
    /// using `#[should_panic]`: a panic here would be the bug, not the fix.
    #[test]
    fn test_td3config_rejects_replay_buffer_capacity_above_ceiling() {
        let err = Td3TrainingConfig {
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
    fn test_td3config_accepts_replay_buffer_capacity_at_ceiling() {
        let cfg = Td3TrainingConfig {
            replay_buffer_capacity: MAX_BUFFER_CAPACITY,
            ..Default::default()
        };
        cfg.validate().expect("the ceiling itself must validate");
    }

    #[test]
    fn test_td3config_defaults_match_cleanrl() {
        let cfg = Td3TrainingConfig::default();
        assert_eq!(cfg.replay_buffer_capacity, 1_000_000);
        assert_eq!(cfg.batch_size, 256);
        assert_eq!(cfg.learning_starts, 25_000);
        assert!((cfg.actor_lr - 3e-4).abs() < 1e-12);
        assert!((cfg.critic_lr - 3e-4).abs() < 1e-12);
        assert!((cfg.gamma - 0.99).abs() < 1e-6);
        assert!((cfg.exploration_noise - 0.1).abs() < 1e-6);
        assert!((cfg.policy_noise - 0.2).abs() < 1e-6);
        assert!((cfg.noise_clip - 0.5).abs() < 1e-6);
        assert_eq!(cfg.policy_frequency, 2);
        // Exact equality: both halves are source literals read back.
        assert_eq!(cfg.target_update, TargetUpdate::polyak(0.005, 2));
    }

    /// Before ADR 0058 the three Polyak updates lived *inside* the
    /// `policy_frequency` block, so the target cadence was `policy_frequency`
    /// by aliasing. The default `every` must equal the default
    /// `policy_frequency`, or the decoupling silently rescaled every default
    /// TD3 run.
    // Bit-exactness *is* the property under test here: \\(\tau\\) is a source literal
    // stored verbatim and read back unchanged, never the result of arithmetic. A
    // tolerance would let a genuine default drift pass.
    #[allow(clippy::float_cmp)]
    #[test]
    fn test_td3config_default_target_update_is_bit_identical_to_the_pre_migration_alias() {
        let cfg = Td3TrainingConfig::default();
        assert_eq!(
            cfg.target_update.tau(),
            0.005,
            "τ must survive the migration bit-for-bit"
        );
        assert_eq!(
            cfg.target_update.every(),
            cfg.policy_frequency,
            "at defaults the target cadence must still coincide with Fujimoto's actor \
             delay d, which it used to be aliased to"
        );
        // The two gates therefore agree on every critic-update index.
        for updates in 1_usize..=12 {
            assert_eq!(
                cfg.target_update.fires_at(updates).is_some(),
                updates.is_multiple_of(cfg.policy_frequency),
                "critic update {updates}: the new gate must match the old \
                 `is_multiple_of(policy_frequency)` predicate"
            );
        }
    }

    /// The configuration ADR 0058 exists to make expressible: an actor delay
    /// and a target cadence that differ.
    #[test]
    fn test_td3config_actor_delay_and_target_cadence_are_independently_settable() {
        let cfg = Td3TrainingConfig {
            policy_frequency: 1,
            target_update: TargetUpdate::polyak(0.005, 2),
            ..Default::default()
        };
        cfg.validate().expect("valid config");
        assert_eq!(cfg.policy_frequency, 1);
        assert_eq!(cfg.target_update.every(), 2);
        assert!(cfg.target_update.fires_at(1).is_none());
        assert!(cfg.target_update.fires_at(2).is_some());
    }

    #[test]
    fn test_td3config_default_config_is_valid() {
        assert!(Td3TrainingConfig::default().validate().is_ok());
    }

    #[test]
    fn test_td3config_rejects_negative_policy_noise() {
        let err = Td3TrainingConfig {
            policy_noise: -0.1,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "policy_noise");
    }

    /// The real-config-layer guard for ADR 0060's value-vs-bound distinction,
    /// at an actual `in_range(C, .., 0.0, f64::INFINITY, ..)` call site.
    /// `rlevo-core`'s own test exercises the helper with literal arguments;
    /// this one exercises the idiom where a regression would actually bite —
    /// `noise_clip` spelled "non-negative, unbounded above".
    ///
    /// Both halves are load-bearing. The failing half pins that an infinite config *value* is now
    /// rejected, and as `NotFinite` rather than `OutOfRange` — under `$\text{hi} = \infty$` a
    /// comparison-only check would *accept* it. The passing half pins that the *bound* stays legal:
    /// a future change that "simplifies" `in_range` to reject infinite bounds too would break it,
    /// which is the whole point of the test.
    #[test]
    fn test_td3config_noise_clip_accepts_large_finite_but_rejects_infinity() {
        let cfg = Td3TrainingConfig {
            noise_clip: 1e30,
            ..Default::default()
        };
        cfg.validate()
            .expect("a finite value under the f64::INFINITY upper bound must still pass");

        let err = Td3TrainingConfig {
            noise_clip: f32::INFINITY,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "noise_clip");
        assert_eq!(
            err.kind,
            config::ConstraintKind::NotFinite { got: f64::INFINITY },
            "an infinite config value is a finiteness failure, not an out-of-range one"
        );
    }

    /// The frozen-target state is not *rejected* by `validate` here — it is
    /// unrepresentable, so the assertion belongs at the constructor (ADR 0058
    /// section Consequences). Pinned per family rather than only in `target.rs`,
    /// because the guarantee a TD3 reader needs is "no `Td3TrainingConfig` can
    /// hold a frozen target", and that is a statement about this config.
    #[test]
    fn test_td3config_frozen_target_is_unreachable_through_the_type() {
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
            "both halves frozen at once"
        );
    }

    /// `target_update` is a `pub` field, so struct-update syntax sets it with no
    /// setter in between. That is safe, and the load-bearing reason is that `TargetUpdate`'s inner
    /// `tau`/`every` fields are **private** (`target.rs`): a caller cannot
    /// construct an invalid `TargetUpdate` *value* to assign into the public
    /// field, so there is nothing for `validate` to catch on this route.
    #[test]
    fn test_td3config_nan_tau_cannot_be_constructed_for_struct_update_syntax() {
        assert!(TargetUpdate::try_polyak(f32::NAN, 1).is_err());
        assert!(TargetUpdate::try_polyak(f32::INFINITY, 1).is_err());
        // Every `$\tau$` a struct-update config can carry came through `PolyakTau`, so the result
        // is necessarily valid.
        let config = Td3TrainingConfig {
            target_update: TargetUpdate::polyak(0.005, 2),
            ..Default::default()
        };
        assert!(config.validate().is_ok());
    }

    /// A batch larger than the buffer can never be sampled, so the agent
    /// would run to the end without one update. Equal sizes are legal.
    #[test]
    fn rejects_a_batch_larger_than_the_replay_buffer() {
        let err = Td3TrainingConfig {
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
            Td3TrainingConfig {
                batch_size: 32,
                replay_buffer_capacity: 32,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }

    /// `policy_noise` is capped at `6.0 * noise_clip` so target-policy
    /// smoothing cannot silently collapse into a two-point `±noise_clip`
    /// distribution (#452).
    #[test]
    fn test_td3config_bounds_policy_noise_against_noise_clip() {
        // Exact boundary: 6.0 * 0.5 = 3.0 is accepted, as are non-dyadic `f32`
        // 6x pairs such as `6.0_f32 * 0.1_f32` and `{ 0.35, 2.1 }`.
        for (noise_clip, policy_noise) in [
            (0.5_f32, 3.0_f32),
            (0.1_f32, 6.0_f32 * 0.1_f32),
            (0.35_f32, 2.1_f32),
            (0.7_f32, 4.2_f32),
        ] {
            assert!(
                Td3TrainingConfig {
                    policy_noise,
                    noise_clip,
                    ..Default::default()
                }
                .validate()
                .is_ok(),
                "policy_noise = {policy_noise} at 6.0 * noise_clip ({noise_clip}) must be accepted"
            );
        }

        // Just above boundary: rejected on `policy_noise`.
        let err = Td3TrainingConfig {
            noise_clip: 0.5,
            policy_noise: 3.01,
            ..Default::default()
        }
        .validate()
        .expect_err("policy_noise > 6.0 * noise_clip must be rejected");
        assert_eq!(
            err.field, "policy_noise",
            "oversized policy_noise must report the policy_noise field"
        );
        assert!(
            matches!(err.kind, ConstraintKind::OutOfRange { .. }),
            "expected OutOfRange for oversized policy_noise, got {:?}",
            err.kind
        );

        // Zero clip permits zero noise and rejects positive noise.
        assert!(
            Td3TrainingConfig {
                noise_clip: 0.0,
                policy_noise: 0.0,
                ..Default::default()
            }
            .validate()
            .is_ok(),
            "zero policy_noise with zero noise_clip must be accepted"
        );
        let zero_clip_err = Td3TrainingConfig {
            noise_clip: 0.0,
            policy_noise: 0.1,
            ..Default::default()
        }
        .validate()
        .expect_err("positive policy_noise with zero noise_clip must be rejected");
        assert_eq!(
            zero_clip_err.field, "policy_noise",
            "positive policy_noise with zero noise_clip must report policy_noise"
        );
    }
}
