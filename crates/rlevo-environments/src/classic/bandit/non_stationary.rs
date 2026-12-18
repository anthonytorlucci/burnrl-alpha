//! Non-stationary k-armed bandit — random-walk drift over arm means.
//!
//! Identical to [`super::k_armed::KArmedBandit`] except that after every
//! `step` each true arm mean is perturbed by independent Gaussian noise:
//!
//! ```math
//! q_*(a) \leftarrow q_*(a) + \mathcal{N}(0, \sigma_{\text{walk}}^2) \quad \forall a \in \{0, \ldots, K-1\}
//! ```
//!
//! This is the testbed from Sutton & Barto §2.5 used to demonstrate that
//! constant step-size update rules outperform sample-average estimators when
//! the underlying problem drifts. With `$\sigma_{\text{walk}} = 0$` the environment reduces
//! to the stationary [`KArmedBandit`](super::k_armed::KArmedBandit).
//!
//! # Example
//!
//! ```rust
//! use rlevo_core::environment::{Environment, Snapshot};
//! use rlevo_environments::classic::{
//!     KArmedBanditAction, NonStationaryBandit, NonStationaryBanditConfig,
//! };
//!
//! let cfg = NonStationaryBanditConfig {
//!     sigma_walk: 0.01,
//!     ..NonStationaryBanditConfig::default()
//! };
//! let mut env = NonStationaryBandit::<10>::with_config(cfg).expect("valid config");
//! let _ = <NonStationaryBandit<10> as Environment>::reset(&mut env)
//!     .expect("reset succeeds");
//! let action = KArmedBanditAction::<10>::new(3).expect("arm in range");
//! let _ = <NonStationaryBandit<10> as Environment>::step(&mut env, action)
//!     .expect("step");
//! ```

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use rlevo_core::base::Action;
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use serde::{Deserialize, Serialize};
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use crate::config_str::{parse_fields, parse_value};

use super::k_armed::{KArmedBanditAction, KArmedBanditObservation, sample_arm_means};
use rlevo_core::episode::EpisodeGuard;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`NonStationaryBandit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonStationaryBanditConfig {
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// RNG seed, used once, at construction: the initial arm means and then
    /// every reward and drift step are drawn from one generator seeded with
    /// it. [`Environment::reset`] restores the arm means to those initial
    /// values but neither re-draws them nor re-seeds the generator, so a fresh
    /// bandit built from the same config and given the same sequence of resets
    /// and actions reproduces the trajectory. Default: `42`.
    pub seed: u64,
    /// Standard deviation of the per-step Gaussian random walk applied to
    /// every arm mean. Sutton & Barto §2.5 uses `0.01`. Setting this to `0.0`
    /// reduces the env to a stationary k-armed bandit.
    pub sigma_walk: f32,
}

impl Default for NonStationaryBanditConfig {
    fn default() -> Self {
        Self {
            max_steps: 500,
            seed: 42,
            sigma_walk: 0.01,
        }
    }
}

impl Validate for NonStationaryBanditConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "NonStationaryBanditConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        config::in_range(
            C,
            "sigma_walk",
            0.0,
            f64::INFINITY,
            f64::from(self.sigma_walk),
        )?;
        Ok(())
    }
}

/// Parses `"N"` (sets `max_steps`) or comma-separated `key=value` pairs over
/// `max_steps`, `seed`, and `sigma_walk`.
///
/// # Errors
///
/// Returns a `String` error for a key other than `max_steps`, `seed` or `sigma_walk`, a
/// value that does not parse, a second bare value, or a field given twice,
/// which would otherwise overwrite the first silently.
impl FromStr for NonStationaryBanditConfig {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut cfg = Self::default();
        parse_fields(s, &["max_steps"], |key, value| {
            match key {
                "max_steps" => cfg.max_steps = parse_value(key, value)?,
                "seed" => cfg.seed = parse_value(key, value)?,
                "sigma_walk" => cfg.sigma_walk = parse_value(key, value)?,
                other => {
                    return Err(format!(
                        "unknown key `{other}` (expected max_steps, seed, or sigma_walk)"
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

/// Non-stationary k-armed bandit with Gaussian random-walk drift over arm
/// means after each step.
#[derive(Debug)]
pub struct NonStationaryBandit<const K: usize> {
    steps: usize,
    /// Episode-lifecycle guard: rejects a [`Environment::step`] taken after the
    /// episode ended (ADR 0044). `EpisodeStatus` is the single source of truth
    /// for done-ness (`docs/rules.md` §10).
    guard: EpisodeGuard,
    config: NonStationaryBanditConfig,
    rng: StdRng,
    arm_means: [f32; K],
    /// The construction-time baseline the drifting `arm_means` are restored to
    /// on [`Environment::reset`] — the fixed problem, preserved across episodes.
    initial_arm_means: [f32; K],
}

impl<const K: usize> Display for NonStationaryBandit<K> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "NonStationaryBandit<{K}>(step={}/{}, sigma_walk={}, status={:?})",
            self.steps,
            self.config.max_steps,
            self.config.sigma_walk,
            self.guard.status()
        )
    }
}

impl<const K: usize> NonStationaryBandit<K> {
    /// Construct with a specific seed (other config fields default).
    ///
    /// # Panics
    ///
    /// Panics if the default configuration fails validation. This cannot happen
    /// for the shipped defaults; it would indicate a bug in
    /// `NonStationaryBanditConfig::default`, not misuse by the caller.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let config = NonStationaryBanditConfig {
            seed,
            ..NonStationaryBanditConfig::default()
        };
        Self::with_config(config).expect("default-derived config must validate")
    }

    /// Construct with an explicit config.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// `max_steps == 0` or a negative `sigma_walk`).
    ///
    /// # Build errors
    ///
    /// `K` must be at least 1. A bandit with no arm has no action to take,
    /// so one is an error when the crate is built, naming the instantiation;
    /// `cargo check` does not report it:
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::bandit::{NonStationaryBandit, NonStationaryBanditConfig};
    ///
    /// let _ = NonStationaryBandit::<0>::with_config(NonStationaryBanditConfig::default());
    /// ```
    pub fn with_config(config: NonStationaryBanditConfig) -> Result<Self, ConfigError> {
        const {
            assert!(
                K > 0,
                "a bandit needs at least one arm: K must be at least 1"
            );
        };
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let arm_means = sample_arm_means::<K>(&mut rng);
        Ok(Self {
            steps: 0,
            guard: EpisodeGuard::new(),
            config,
            rng,
            arm_means,
            initial_arm_means: arm_means,
        })
    }

    /// Read-only view of the current (drifting) arm means.
    #[must_use]
    pub fn arm_means(&self) -> &[f32; K] {
        &self.arm_means
    }

    fn sample_reward(&mut self, arm: usize) -> f32 {
        let mean = self.arm_means[arm];
        Normal::new(mean, 1.0)
            .expect("N(mean, 1) is always valid")
            .sample(&mut self.rng)
    }

    fn drift_arm_means(&mut self) {
        if self.config.sigma_walk == 0.0 {
            return;
        }
        let walk = Normal::new(0.0_f32, self.config.sigma_walk)
            .expect("N(0, sigma_walk) is valid for finite sigma_walk >= 0");
        for mean in &mut self.arm_means {
            *mean += walk.sample(&mut self.rng);
        }
    }
}

impl<const K: usize> Default for NonStationaryBandit<K> {
    fn default() -> Self {
        Self::with_config(NonStationaryBanditConfig::default())
            .expect("default config must validate")
    }
}

impl<const K: usize> Environment for NonStationaryBandit<K> {
    type ObservationType = KArmedBanditObservation;
    type ActionType = KArmedBanditAction<K>;

    /// Reset episode state and restore the drifting arm means to their fixed
    /// construction baseline.
    ///
    /// The baseline problem is sampled once at construction and preserved; the
    /// persistent RNG is **not** re-seeded, so the random-walk drift and reward
    /// realisations advance independently each episode (host-RNG seeding
    /// convention, `docs/rules.md` §8). For a reproducible problem, construct
    /// with a fixed seed.
    fn reset(&mut self) -> Result<Snapshot<KArmedBanditObservation>, EnvironmentError> {
        self.guard.reset();
        self.arm_means = self.initial_arm_means;
        self.steps = 0;
        Ok(Snapshot::running(
            KArmedBanditObservation,
            ScalarReward::default(),
        ))
    }

    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] when the episode has
    /// already ended — checked **first**, before the action is validated and
    /// before the reward draw or the random-walk drift, so a rejected call
    /// advances neither the arm means nor the RNG stream. Returns
    /// [`EnvironmentError::InvalidAction`] when the arm index is out of range.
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
        let reward = ScalarReward(self.sample_reward(action.arm()));
        self.drift_arm_means();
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

/// Draws each arm's current mean, which drifts every step, as the k-armed
/// bandit draws its fixed ones: a labelled bar per arm and the scalar part
/// `arm_mean`.
impl<const K: usize> rlevo_core::render::SceneSource for NonStationaryBandit<K> {
    fn scene(&self) -> rlevo_core::render::Scene {
        super::k_armed::arm_scene("arm_mean", &self.arm_means)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // Exact comparison is the property: these tests assert the arm means moved
    // (or did not move) at all between steps, not that they moved by some amount.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::action::DiscreteAction;
    use rlevo_core::environment::EpisodeStatus;

    const K: usize = 10;

    #[test]
    fn default_config_validates() {
        assert!(NonStationaryBanditConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_max_steps() {
        let bad = NonStationaryBanditConfig {
            max_steps: 0,
            ..Default::default()
        };
        assert!(NonStationaryBandit::<10>::with_config(bad).is_err());
    }

    #[test]
    fn environment_reset_yields_running_snapshot_with_zero_reward() {
        let mut env = NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig::default())
            .expect("valid config");
        let snap = <NonStationaryBandit<K> as Environment>::reset(&mut env).expect("reset");
        assert!(!snap.status.is_done());
        assert_eq!(f32::from(snap.reward), 0.0);
    }

    #[test]
    fn environment_step_truncates_at_max_steps() {
        let mut env = NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig {
            max_steps: 3,
            seed: 1,
            sigma_walk: 0.01,
        })
        .expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let s1 = <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s1.status.is_done());
        let _ = <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        let s3 = <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(s3.status.is_truncated());
    }

    // ── post-terminal step guard ──────────────────────────────────────────
    //
    // This env used to carry a `done: bool` field that was written but never
    // read by `step()`. Nothing stopped a caller from stepping again after
    // termination: `steps` kept incrementing, `steps >= max_steps` stayed
    // true, and every extra call sampled a *fresh* random reward and emitted
    // a *new* `Terminated` snapshot — silently fabricating trajectory data
    // past the end of the episode. `EpisodeGuard` (ADR 0044) replaces that
    // field as the single source of truth for done-ness (`docs/rules.md`
    // §10): `guard.check()?` runs first in `step()`, before the arm index is
    // validated and before `sample_reward`/`drift_arm_means` touch the RNG,
    // so a rejected call advances neither the reward stream nor the drift.
    // The tests below pin both halves of that contract: rejection itself,
    // and that a rejected call is a true no-op (no step-counter tick, no
    // arm-mean drift, no RNG advance — see
    // `rejected_step_does_not_advance_the_rng_stream`).

    /// Step budget for the guard tests: small enough to burn through quickly.
    const GUARD_MAX_STEPS: usize = 3;

    fn guard_env() -> NonStationaryBandit<K> {
        NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig {
            max_steps: GUARD_MAX_STEPS,
            seed: 7,
            sigma_walk: 0.1,
        })
        .expect("valid config")
    }

    /// Resets, then steps arm 0 until the step budget truncates the episode.
    fn drive_to_end(env: &mut NonStationaryBandit<K>) -> Snapshot<KArmedBanditObservation> {
        <NonStationaryBandit<K> as Environment>::reset(env).expect("reset must succeed");
        let action = KArmedBanditAction::<K>::from_index(0);
        let mut snap = <NonStationaryBandit<K> as Environment>::step(env, action)
            .expect("first step must succeed");
        while !snap.status.is_done() {
            snap = <NonStationaryBandit<K> as Environment>::step(env, action)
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

        let err = <NonStationaryBandit<K> as Environment>::step(&mut env, malformed)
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
    fn post_terminal_step_does_not_drift_the_arm_means() {
        let mut env = guard_env();
        drive_to_end(&mut env);
        let steps_at_end = env.steps;
        let means_at_end = *env.arm_means();

        let _ = <NonStationaryBandit<K> as Environment>::step(
            &mut env,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        assert_eq!(
            env.steps, steps_at_end,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            means_at_end,
            *env.arm_means(),
            "a rejected step must not random-walk the arm means"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Truncated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    fn rejected_step_does_not_advance_the_rng_stream() {
        // ADR 0029: the env's RNG is persistent, observable state and drives
        // both the reward draw and the drift. A rejected step must draw no
        // randomness, so the next episode must replay identically to a
        // same-seed env that never made the illegal call.
        let mut rejected = guard_env();
        let mut untouched = guard_env();
        drive_to_end(&mut rejected);
        drive_to_end(&mut untouched);

        let _ = <NonStationaryBandit<K> as Environment>::step(
            &mut rejected,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        let replay = |env: &mut NonStationaryBandit<K>| -> Vec<f32> {
            <NonStationaryBandit<K> as Environment>::reset(env).unwrap();
            let action = KArmedBanditAction::<K>::from_index(0);
            (0..GUARD_MAX_STEPS)
                .map(|_| {
                    f32::from(
                        <NonStationaryBandit<K> as Environment>::step(env, action)
                            .unwrap()
                            .reward,
                    )
                })
                .collect()
        };
        assert_eq!(
            replay(&mut rejected),
            replay(&mut untouched),
            "a rejected step must draw no randomness; the next episode must replay identically"
        );
    }

    #[test]
    fn reset_reopens_an_ended_episode() {
        let mut env = guard_env();
        drive_to_end(&mut env);
        let action = KArmedBanditAction::<K>::from_index(0);
        assert!(
            <NonStationaryBandit<K> as Environment>::step(&mut env, action).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        <NonStationaryBandit<K> as Environment>::reset(&mut env).expect("reset must succeed");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );
        assert!(
            !<NonStationaryBandit<K> as Environment>::step(&mut env, action)
                .expect("reset() must re-open the environment")
                .status
                .is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    fn arm_means_drift_after_each_step() {
        let mut env = NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig {
            max_steps: 100,
            seed: 7,
            sigma_walk: 0.1, // large enough to make drift overwhelmingly likely
        })
        .expect("valid config");
        <NonStationaryBandit<K> as Environment>::reset(&mut env).unwrap();
        let before = *env.arm_means();
        let action = KArmedBanditAction::<K>::from_index(0);
        <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        let after = *env.arm_means();
        // With sigma_walk = 0.1 the probability that *every* arm's drift
        // sample is exactly zero is effectively nil; require at least one
        // mean to differ.
        assert!(
            before.iter().zip(after.iter()).any(|(b, a)| b != a),
            "expected arm means to drift; before={before:?}, after={after:?}"
        );
    }

    #[test]
    fn sigma_walk_zero_keeps_means_stationary() {
        let mut env = NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig {
            max_steps: 100,
            seed: 7,
            sigma_walk: 0.0,
        })
        .expect("valid config");
        <NonStationaryBandit<K> as Environment>::reset(&mut env).unwrap();
        let before = *env.arm_means();
        let action = KArmedBanditAction::<K>::from_index(0);
        for _ in 0..10 {
            <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        }
        let after = *env.arm_means();
        assert_eq!(before, after);
    }

    #[test]
    fn same_seed_produces_identical_trajectories() {
        let cfg = NonStationaryBanditConfig {
            max_steps: 32,
            seed: 13,
            sigma_walk: 0.05,
        };
        let mut a = NonStationaryBandit::<K>::with_config(cfg.clone()).expect("valid config");
        let mut b = NonStationaryBandit::<K>::with_config(cfg).expect("valid config");
        <NonStationaryBandit<K> as Environment>::reset(&mut a).unwrap();
        <NonStationaryBandit<K> as Environment>::reset(&mut b).unwrap();
        for step in 0..32 {
            let action = KArmedBanditAction::<K>::from_index(step % K);
            let snap_a = <NonStationaryBandit<K> as Environment>::step(&mut a, action).unwrap();
            let snap_b = <NonStationaryBandit<K> as Environment>::step(&mut b, action).unwrap();
            assert_eq!(f32::from(snap_a.reward), f32::from(snap_b.reward));
        }
        assert_eq!(a.arm_means(), b.arm_means());
    }

    #[test]
    fn reset_restores_baseline_arm_means() {
        // Means drift within an episode; reset restores them to the fixed
        // construction baseline so the problem is preserved across episodes.
        let mut env = NonStationaryBandit::<K>::with_config(NonStationaryBanditConfig {
            max_steps: 100,
            seed: 7,
            sigma_walk: 0.1,
        })
        .expect("valid config");
        let baseline = *env.arm_means();
        let action = KArmedBanditAction::<K>::from_index(0);
        for _ in 0..10 {
            <NonStationaryBandit<K> as Environment>::step(&mut env, action).unwrap();
        }
        assert_ne!(baseline, *env.arm_means(), "means should have drifted");
        <NonStationaryBandit<K> as Environment>::reset(&mut env).unwrap();
        assert_eq!(
            baseline,
            *env.arm_means(),
            "reset must restore the construction baseline"
        );
    }

    #[test]
    fn successive_episodes_draw_independent_rewards() {
        // The persistent RNG advances across resets, so drift and reward
        // realisations differ between episodes on the same baseline problem.
        let cfg = NonStationaryBanditConfig {
            max_steps: 200,
            seed: 7,
            sigma_walk: 0.05,
        };
        let mut env = NonStationaryBandit::<K>::with_config(cfg).expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let episode = |env: &mut NonStationaryBandit<K>| -> Vec<f32> {
            (0..16)
                .map(|_| {
                    f32::from(
                        <NonStationaryBandit<K> as Environment>::step(env, action)
                            .unwrap()
                            .reward,
                    )
                })
                .collect()
        };
        let episode1 = episode(&mut env);
        <NonStationaryBandit<K> as Environment>::reset(&mut env).unwrap();
        let episode2 = episode(&mut env);
        assert_ne!(
            episode1, episode2,
            "reward realisations must differ across episodes"
        );
    }

    #[test]
    fn fromstr_kv_with_sigma_walk() {
        let c: NonStationaryBanditConfig = "max_steps=200,seed=9,sigma_walk=0.05".parse().unwrap();
        assert_eq!(c.max_steps, 200);
        assert_eq!(c.seed, 9);
        assert!((c.sigma_walk - 0.05).abs() < 1e-6);
    }

    #[test]
    fn fromstr_unknown_key_errors() {
        let err: String = "wrong=1".parse::<NonStationaryBanditConfig>().unwrap_err();
        assert!(err.contains("unknown key `wrong`"), "{err}");
    }

    #[test]
    fn fromstr_refuses_a_field_given_twice() {
        for s in ["max_steps=1,max_steps=2", "sigma_walk=0.1,sigma_walk=0.2"] {
            let err: String = s.parse::<NonStationaryBanditConfig>().unwrap_err();
            assert!(err.contains("given twice"), "{s:?} gave {err}");
        }
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Primitive, Scene, SceneSource};

    use super::NonStationaryBandit;
    use crate::classic::bandit::KArmedBanditAction;

    fn means(scene: &Scene) -> Vec<f64> {
        match scene
            .parts()
            .find(|(n, _)| *n == "arm_mean")
            .map(|(_, p)| p)
        {
            Some(Primitive::Scalar { values, .. }) => values.clone(),
            other => panic!("arm_mean: {other:?}"),
        }
    }

    /// The means drawn are the current ones, which drift as the bandit steps.
    #[test]
    fn the_drawn_means_drift_with_the_bandit() {
        let mut env: NonStationaryBandit<5> = NonStationaryBandit::with_seed(7);
        env.reset().expect("reset");
        let before = means(&env.scene());
        env.step(KArmedBanditAction::new(0).expect("arm"))
            .expect("step");
        let after = means(&env.scene());
        assert_ne!(before, after, "the means drifted");
        let current: Vec<f64> = env.arm_means.iter().map(|&m| f64::from(m)).collect();
        assert_eq!(after, current);
    }
}
