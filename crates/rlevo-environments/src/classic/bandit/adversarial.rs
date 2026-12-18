//! Adversarial k-armed bandit — oblivious adversary with a deterministic
//! periodic reward schedule.
//!
//! Unlike the stochastic variants in this module, the rewards here are not
//! sampled from per-arm distributions. Instead, an *oblivious adversary*
//! generates a deterministic per-arm reward sequence in `[0, amplitude]`
//! before the agent ever acts:
//!
//! ```math
//! r_t(a) = \text{amplitude} \cdot 0.5 \cdot \left(1 + \cos\left(\frac{2\pi \cdot (t + \text{phase}[a])}{\text{period}}\right)\right)
//! ```
//!
//! `phase[a]` is drawn once per [`Environment::reset`] from the seeded RNG so
//! a given `(seed, period, amplitude)` triple yields identical reward
//! sequences across processes — the standard reproducibility property
//! algorithms like EXP3 are benchmarked against.
//!
//! Because the schedule does not depend on agent behaviour, the adversary is
//! *oblivious* (the standard EXP3 setting). An adaptive "punish-the-leader"
//! adversary is intentionally out of scope; it would couple the env to agent
//! state and complicate reproducibility.
//!
//! # Example
//!
//! ```rust
//! use rlevo_core::environment::{Environment, Snapshot};
//! use rlevo_environments::classic::{
//!     AdversarialBandit, AdversarialBanditConfig, KArmedBanditAction,
//! };
//!
//! let cfg = AdversarialBanditConfig {
//!     period: 10,
//!     amplitude: 1.0,
//!     ..AdversarialBanditConfig::default()
//! };
//! let mut env = AdversarialBandit::<10>::with_config(cfg).expect("valid config");
//! let _ = <AdversarialBandit<10> as Environment>::reset(&mut env)
//!     .expect("reset succeeds");
//! let action = KArmedBanditAction::<10>::new(3).expect("arm in range");
//! let _ = <AdversarialBandit<10> as Environment>::step(&mut env, action)
//!     .expect("step");
//! ```

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rlevo_core::base::Action;
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use crate::config_str::{parse_fields, parse_value};

use super::k_armed::{KArmedBanditAction, KArmedBanditObservation};
use rlevo_core::episode::EpisodeGuard;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`AdversarialBandit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialBanditConfig {
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// RNG seed driving the per-arm phase draw.
    pub seed: u64,
    /// Period (in steps) of the cosine reward schedule. Each arm completes
    /// one full cycle every `period` steps. Default: `10`.
    pub period: usize,
    /// Peak reward amplitude. Rewards are bounded in `[0, amplitude]`.
    /// Default: `1.0` (the EXP3 standard `[0, 1]` range).
    pub amplitude: f32,
}

impl Default for AdversarialBanditConfig {
    fn default() -> Self {
        Self {
            max_steps: 500,
            seed: 42,
            period: 10,
            amplitude: 1.0,
        }
    }
}

impl Validate for AdversarialBanditConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "AdversarialBanditConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        config::nonzero(C, "period", self.period)?;
        config::positive(C, "amplitude", f64::from(self.amplitude))?;
        Ok(())
    }
}

/// Parses `"N"` (sets `max_steps`) or comma-separated `key=value` pairs over
/// `max_steps`, `seed`, `period`, and `amplitude`.
///
/// # Errors
///
/// Returns a `String` error for a key other than `max_steps`, `seed`, `period` or `amplitude`, a
/// value that does not parse, a second bare value, or a field given twice,
/// which would otherwise overwrite the first silently.
impl FromStr for AdversarialBanditConfig {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut cfg = Self::default();
        parse_fields(s, &["max_steps"], |key, value| {
            match key {
                "max_steps" => cfg.max_steps = parse_value(key, value)?,
                "seed" => cfg.seed = parse_value(key, value)?,
                "period" => cfg.period = parse_value(key, value)?,
                "amplitude" => cfg.amplitude = parse_value(key, value)?,
                other => {
                    return Err(format!(
                        "unknown key `{other}` (expected max_steps, seed, period, or amplitude)"
                    ));
                }
            }
            Ok(())
        })?;
        Ok(cfg)
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Adversarial k-armed bandit with an oblivious periodic reward schedule.
///
/// Rewards are deterministic: each arm follows a cosine wave offset by a
/// per-arm phase drawn once from the seeded RNG on construction and **fixed for
/// the lifetime of the bandit** — [`Environment::reset`] preserves the schedule
/// rather than redrawing it. Because the schedule is fixed before the agent
/// acts, the adversary is *oblivious* — the standard setting for EXP3 and
/// related algorithms. Reward is a pure function of the step index, so this
/// bandit has no per-episode randomness (host-RNG seeding convention,
/// `docs/rules.md` §8); the RNG is therefore not retained past construction.
///
/// See the module-level docs for the precise formula and the default parameter
/// values exposed via [`AdversarialBanditConfig`].
#[derive(Debug)]
pub struct AdversarialBandit<const K: usize> {
    steps: usize,
    /// Episode-lifecycle guard: rejects a [`Environment::step`] taken after the
    /// episode ended (ADR 0044). `EpisodeStatus` is the single source of truth
    /// for done-ness (`docs/rules.md` §10).
    guard: EpisodeGuard,
    config: AdversarialBanditConfig,
    phases: [usize; K],
}

impl<const K: usize> Display for AdversarialBandit<K> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AdversarialBandit<{K}>(step={}/{}, period={}, status={:?})",
            self.steps,
            self.config.max_steps,
            self.config.period,
            self.guard.status()
        )
    }
}

impl<const K: usize> AdversarialBandit<K> {
    /// Construct with a specific seed; all other config fields take their
    /// defaults (`max_steps = 500`, `period = 10`, `amplitude = 1.0`).
    ///
    /// Useful for reproducible benchmark trials where only the seed varies.
    ///
    /// # Panics
    ///
    /// Panics if the default configuration fails validation. This cannot happen
    /// for the shipped defaults; it would indicate a bug in
    /// `AdversarialBanditConfig::default`, not misuse by the caller.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let config = AdversarialBanditConfig {
            seed,
            ..AdversarialBanditConfig::default()
        };
        Self::with_config(config).expect("default-derived config must validate")
    }

    /// Construct with an explicit config.
    ///
    /// Seeds the RNG from `config.seed` and draws the per-arm phase offsets
    /// from `Uniform(0, period)`. The same seed and config will always produce
    /// the same phase array and therefore the same reward schedule.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// `max_steps == 0`, `period == 0`, or non-positive `amplitude`).
    ///
    /// # Build errors
    ///
    /// `K` must be at least 1. A bandit with no arm has no action to take,
    /// so one is an error when the crate is built, naming the instantiation;
    /// `cargo check` does not report it:
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::bandit::{AdversarialBandit, AdversarialBanditConfig};
    ///
    /// let _ = AdversarialBandit::<0>::with_config(AdversarialBanditConfig::default());
    /// ```
    pub fn with_config(config: AdversarialBanditConfig) -> Result<Self, ConfigError> {
        const {
            assert!(
                K > 0,
                "a bandit needs at least one arm: K must be at least 1"
            );
        };
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let phases = sample_phases::<K>(&mut rng, config.period.max(1));
        Ok(Self {
            steps: 0,
            guard: EpisodeGuard::new(),
            config,
            phases,
        })
    }

    /// Read-only view of the per-arm phase offsets used by the reward
    /// schedule.
    #[must_use]
    pub fn phases(&self) -> &[usize; K] {
        &self.phases
    }

    /// Compute the deterministic reward for `arm` at step index `t`.
    ///
    /// The step is reduced modulo the period as an integer, before any cast.
    /// An `f32` holds every integer only up to `2^24`, so a cast of the raw
    /// step loses the fraction of a cycle that the cosine reads, and the
    /// schedule stops being periodic long before that.
    fn reward_at(&self, arm: usize, t: usize) -> f32 {
        let period = self.config.period.max(1);
        // `phases[arm] < period`, so the sum cannot overflow for any `t`.
        let cycle_step = (t % period + self.phases[arm]) % period;
        let theta = TAU * (cycle_step as f32) / (period as f32);
        self.config.amplitude * 0.5 * (1.0 + theta.cos())
    }
}

fn sample_phases<const K: usize>(rng: &mut StdRng, period: usize) -> [usize; K] {
    let mut phases = [0_usize; K];
    for phase in &mut phases {
        *phase = rng.random_range(0..period);
    }
    phases
}

impl<const K: usize> Default for AdversarialBandit<K> {
    fn default() -> Self {
        Self::with_config(AdversarialBanditConfig::default()).expect("default config must validate")
    }
}

impl<const K: usize> Environment for AdversarialBandit<K> {
    type ObservationType = KArmedBanditObservation;
    type ActionType = KArmedBanditAction<K>;

    /// Reset episode state. The per-arm phase offsets (the fixed reward
    /// schedule) are sampled once at construction and preserved; the reward is
    /// deterministic in the step index, so every episode replays the same
    /// schedule by design (host-RNG seeding convention, `docs/rules.md` §8).
    fn reset(&mut self) -> Result<Snapshot<KArmedBanditObservation>, EnvironmentError> {
        self.guard.reset();
        self.steps = 0;
        Ok(Snapshot::running(
            KArmedBanditObservation,
            ScalarReward::default(),
        ))
    }

    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] when the episode has
    /// already ended — checked **first**, before the action is validated, so a
    /// rejected call leaves the environment untouched and the reward schedule
    /// un-advanced. Returns [`EnvironmentError::InvalidAction`] when the arm
    /// index is out of range.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<KArmedBanditObservation>, EnvironmentError> {
        self.guard.check()?;
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "arm index {} out of range [0, {K})",
                action.arm(),
            )));
        }
        let reward = ScalarReward(self.reward_at(action.arm(), self.steps));
        self.steps += 1;
        let obs = KArmedBanditObservation;
        let snap = if self.steps >= self.config.max_steps {
            Snapshot::truncated(obs, reward)
        } else {
            Snapshot::running(obs, reward)
        };
        self.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// ASCII renderer
// ---------------------------------------------------------------------------

/// Draws what each arm pays on the coming step, from the adversary's fixed
/// schedule, as a labelled bar per arm and the scalar part `arm_payoff`: the
/// schedule has no means to draw.
impl<const K: usize> rlevo_core::render::SceneSource for AdversarialBandit<K> {
    fn scene(&self) -> rlevo_core::render::Scene {
        let payoffs: Vec<f32> = (0..K).map(|arm| self.reward_at(arm, self.steps)).collect();
        super::k_armed::arm_scene("arm_payoff", &payoffs)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::action::DiscreteAction;
    use rlevo_core::environment::EpisodeStatus;

    const K: usize = 10;

    #[test]
    fn default_config_validates() {
        assert!(AdversarialBanditConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_period() {
        let bad = AdversarialBanditConfig {
            period: 0,
            ..Default::default()
        };
        assert!(AdversarialBandit::<10>::with_config(bad).is_err());
    }

    #[test]
    fn environment_reset_yields_running_snapshot_with_zero_reward() {
        let mut env = AdversarialBandit::<K>::with_config(AdversarialBanditConfig::default())
            .expect("valid config");
        let snap = <AdversarialBandit<K> as Environment>::reset(&mut env).expect("reset");
        assert!(!snap.status.is_done());
        assert_eq!(f32::from(snap.reward), 0.0);
    }

    #[test]
    fn rewards_are_bounded_by_amplitude() {
        let cfg = AdversarialBanditConfig {
            max_steps: 200,
            seed: 5,
            period: 7,
            amplitude: 1.0,
        };
        let mut env = AdversarialBandit::<K>::with_config(cfg).expect("valid config");
        <AdversarialBandit<K> as Environment>::reset(&mut env).unwrap();
        for step in 0..50 {
            let action = KArmedBanditAction::<K>::from_index(step % K);
            let snap = <AdversarialBandit<K> as Environment>::step(&mut env, action).unwrap();
            let r = f32::from(snap.reward);
            assert!(
                (0.0..=1.0).contains(&r),
                "reward {r} outside [0, 1] at step {step}"
            );
        }
    }

    #[test]
    fn same_seed_produces_identical_reward_sequence() {
        let cfg = AdversarialBanditConfig {
            max_steps: 64,
            seed: 21,
            period: 8,
            amplitude: 1.0,
        };
        let mut a = AdversarialBandit::<K>::with_config(cfg.clone()).expect("valid config");
        let mut b = AdversarialBandit::<K>::with_config(cfg).expect("valid config");
        <AdversarialBandit<K> as Environment>::reset(&mut a).unwrap();
        <AdversarialBandit<K> as Environment>::reset(&mut b).unwrap();
        assert_eq!(a.phases(), b.phases());
        for step in 0..32 {
            let action = KArmedBanditAction::<K>::from_index(step % K);
            let snap_a = <AdversarialBandit<K> as Environment>::step(&mut a, action).unwrap();
            let snap_b = <AdversarialBandit<K> as Environment>::step(&mut b, action).unwrap();
            assert_eq!(f32::from(snap_a.reward), f32::from(snap_b.reward));
        }
    }

    #[test]
    fn reward_schedule_is_periodic() {
        // Pulling the same arm `period` steps apart should yield identical
        // rewards (up to f32 round-off) because the schedule is exactly
        // periodic.
        let cfg = AdversarialBanditConfig {
            max_steps: 1000,
            seed: 1,
            period: 5,
            amplitude: 1.0,
        };
        let env = AdversarialBandit::<K>::with_config(cfg).expect("valid config");
        let r0 = env.reward_at(2, 0);
        let r5 = env.reward_at(2, 5);
        let r10 = env.reward_at(2, 10);
        assert!((r0 - r5).abs() < 1e-5);
        assert!((r0 - r10).abs() < 1e-5);
    }

    /// The schedule is a function of the step modulo the period, at any step.
    /// The starts are past the point where an `f32` stops holding every
    /// integer, and the last is the largest step there is.
    #[test]
    fn reward_schedule_is_periodic_at_any_step() {
        for period in [1_usize, 7, 10, 1000] {
            let env = AdversarialBandit::<K>::with_config(AdversarialBanditConfig {
                period,
                ..AdversarialBanditConfig::default()
            })
            .expect("valid config");
            for start in [
                100_000_usize,
                16_777_217,
                4_000_000_000,
                usize::MAX - 2 * period,
            ] {
                for arm in 0..K {
                    for offset in 0..period.min(25) {
                        let t = start + offset;
                        assert_eq!(
                            env.reward_at(arm, t).to_bits(),
                            env.reward_at(arm, t % period).to_bits(),
                            "arm {arm}, period {period}, step {t}"
                        );
                    }
                }
            }
        }
    }

    /// The first cycle is what it was before the step was reduced: the
    /// closed form, to `f32` round-off.
    #[test]
    fn reward_schedule_follows_the_cosine_over_the_first_cycle() {
        let env = AdversarialBandit::<K>::with_config(AdversarialBanditConfig {
            period: 10,
            ..AdversarialBanditConfig::default()
        })
        .expect("valid config");
        for arm in 0..K {
            for t in 0..10_usize {
                let step = (t + env.phases[arm]) as f64;
                let exact = f64::midpoint(1.0, (std::f64::consts::TAU * step / 10.0).cos());
                let got = f64::from(env.reward_at(arm, t));
                assert!(
                    (got - exact).abs() < 1e-5,
                    "arm {arm}, step {t}: {got} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn environment_step_truncates_at_max_steps() {
        let mut env = AdversarialBandit::<K>::with_config(AdversarialBanditConfig {
            max_steps: 3,
            seed: 1,
            period: 4,
            amplitude: 1.0,
        })
        .expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let s1 = <AdversarialBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s1.status.is_done());
        let _ = <AdversarialBandit<K> as Environment>::step(&mut env, action).unwrap();
        let s3 = <AdversarialBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(s3.status.is_truncated());
    }

    // ── post-terminal step guard (ADR 0044) ───────────────────────────────────
    //
    // This bandit family used to carry a `done: bool` field that `step()`
    // wrote but never read, so a `step()` call taken after `steps >=
    // max_steps` still ran to completion: `self.steps` kept incrementing and
    // a fresh `Terminated` snapshot was emitted on every extra call. For this
    // env specifically that meant the deterministic reward schedule kept
    // sliding forward (see `reward_at`, which indexes on `self.steps`)
    // instead of staying pinned at the step where the episode actually ended.
    // `EpisodeGuard` replaces the dead field as the single source of truth
    // for done-ness (`docs/rules.md` §10): `guard.check()` runs first in
    // `step()`, before `self.steps` is touched, so a rejected call leaves the
    // schedule un-advanced. Sibling bandits in this family (`k_armed.rs`,
    // `contextual.rs`, `non_stationary.rs`) sample rewards from an RNG on
    // each step, so the same check-before-anything-else ordering also keeps
    // a rejected step from consuming a draw off that RNG stream. The tests
    // below exercise both properties for this env.

    /// Step budget for the guard tests: small enough to burn through quickly.
    const GUARD_MAX_STEPS: usize = 3;

    fn guard_env() -> AdversarialBandit<K> {
        AdversarialBandit::<K>::with_config(AdversarialBanditConfig {
            max_steps: GUARD_MAX_STEPS,
            seed: 7,
            period: 4,
            amplitude: 1.0,
        })
        .expect("valid config")
    }

    /// Resets, then steps arm 0 until the step budget truncates the episode.
    fn drive_to_end(env: &mut AdversarialBandit<K>) -> Snapshot<KArmedBanditObservation> {
        <AdversarialBandit<K> as Environment>::reset(env).expect("reset must succeed");
        let action = KArmedBanditAction::<K>::from_index(0);
        let mut snap = <AdversarialBandit<K> as Environment>::step(env, action)
            .expect("first step must succeed");
        while !snap.status.is_done() {
            snap = <AdversarialBandit<K> as Environment>::step(env, action)
                .expect("step must succeed while the episode is running");
        }
        snap
    }

    #[test]
    fn rejects_post_terminal_step() {
        let mut env = guard_env();
        assert_rejects_post_terminal_step(
            &mut env,
            drive_to_end,
            KArmedBanditAction::<K>::from_index(0),
        );
    }

    #[test]
    fn post_terminal_step_is_rejected_before_action_validity() {
        // The call sequence is wrong independently of the action being
        // well-formed, so StepAfterEpisodeEnd wins over InvalidAction.
        let mut env = guard_env();
        let terminal = drive_to_end(&mut env);

        let malformed = KArmedBanditAction::<K>::out_of_range_for_tests();
        assert!(!malformed.is_valid(), "the replayed action is out of range");

        let err = <AdversarialBandit<K> as Environment>::step(&mut env, malformed)
            .expect_err("a step after the episode ended must be rejected");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, terminal.status,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    #[test]
    fn post_terminal_step_does_not_advance_the_schedule() {
        // The adversary's reward is a pure function of `steps`, so an unguarded
        // post-terminal step would silently slide the whole schedule. This is
        // the deterministic analogue of the "no RNG draw" property: a rejected
        // step must leave the next episode replaying identically.
        let mut env = guard_env();
        drive_to_end(&mut env);
        let steps_at_end = env.steps;

        let _ = <AdversarialBandit<K> as Environment>::step(
            &mut env,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        assert_eq!(
            env.steps, steps_at_end,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Truncated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    fn reset_reopens_an_ended_episode() {
        let mut env = guard_env();
        drive_to_end(&mut env);
        let action = KArmedBanditAction::<K>::from_index(0);
        assert!(
            <AdversarialBandit<K> as Environment>::step(&mut env, action).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        <AdversarialBandit<K> as Environment>::reset(&mut env).expect("reset must succeed");
        assert!(
            !<AdversarialBandit<K> as Environment>::step(&mut env, action)
                .expect("reset() must re-open the environment")
                .status
                .is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    fn fromstr_kv_with_period_and_amplitude() {
        let c: AdversarialBanditConfig = "max_steps=200,seed=9,period=12,amplitude=0.5"
            .parse()
            .unwrap();
        assert_eq!(c.max_steps, 200);
        assert_eq!(c.seed, 9);
        assert_eq!(c.period, 12);
        assert!((c.amplitude - 0.5).abs() < 1e-6);
    }

    #[test]
    fn fromstr_unknown_key_errors() {
        let err: String = "wrong=1".parse::<AdversarialBanditConfig>().unwrap_err();
        assert!(err.contains("unknown key `wrong`"), "{err}");
    }

    #[test]
    fn fromstr_refuses_a_field_given_twice() {
        for s in [
            "period=3,period=9",
            "amplitude=1,amplitude=2",
            "7,max_steps=8",
        ] {
            let err: String = s.parse::<AdversarialBanditConfig>().unwrap_err();
            assert!(err.contains("given twice"), "{s:?} gave {err}");
        }
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Primitive, Scene, SceneSource};

    use super::AdversarialBandit;
    use crate::classic::bandit::KArmedBanditAction;

    fn payoffs(scene: &Scene) -> Vec<f64> {
        assert!(
            scene.parts().all(|(n, _)| n != "arm_mean"),
            "the schedule has no means"
        );
        match scene
            .parts()
            .find(|(n, _)| *n == "arm_payoff")
            .map(|(_, p)| p)
        {
            Some(Primitive::Scalar { values, .. }) => values.clone(),
            other => panic!("arm_payoff: {other:?}"),
        }
    }

    /// The payoff drawn for an arm is what the next step pays for it, every
    /// step of the schedule.
    #[test]
    fn the_drawn_payoff_is_what_the_next_step_pays() {
        let mut env: AdversarialBandit<4> = AdversarialBandit::with_seed(5);
        env.reset().expect("reset");
        for step in 0..30_usize {
            let drawn = payoffs(&env.scene());
            let arm = step % 4;
            let snap = env
                .step(KArmedBanditAction::new(arm).expect("arm"))
                .expect("step");
            assert_eq!(drawn[arm], f64::from(snap.reward.0), "step {step}");
            if snap.status.is_done() {
                break;
            }
        }
    }
}
