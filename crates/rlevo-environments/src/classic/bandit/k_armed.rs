//! K-armed bandit environment — Sutton & Barto, *Reinforcement Learning*, §2.
//!
//! Stateless k-armed bandit generic over the number of arms `K`. On each step
//! the agent selects an arm `$a \in \{0, \ldots, K-1\}$` and receives a reward sampled
//! from `N(q*(a), 1)` where the true means `q*(a)` are themselves drawn once
//! from `N(0, 1)` at construction, from the config's seed. They are kept
//! across [`Environment::reset`]: a reset starts a new episode on the same
//! problem, with fresh reward noise.
//!
//! The canonical 10-armed instance is exposed as the type alias
//! [`TenArmedBandit`](crate::classic::TenArmedBandit) for the classic
//! Sutton & Barto §2 testbed.
//!
//! # Example
//!
//! ```rust
//! use rlevo_core::environment::{Environment, Snapshot};
//! use rlevo_environments::classic::{KArmedBandit, KArmedBanditAction};
//!
//! let mut env: KArmedBandit<10> =
//!     KArmedBandit::<10>::default();
//! let _ = <KArmedBandit<10> as Environment>::reset(&mut env)
//!     .expect("reset succeeds");
//! let action = KArmedBanditAction::<10>::new(3).expect("arm index in range");
//! let snap = <KArmedBandit<10> as Environment>::step(&mut env, action)
//!     .expect("valid action");
//! assert!(!snap.status.is_done());
//! ```

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use rlevo_core::action::DiscreteAction;
use rlevo_core::base::{Action, Observation};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use serde::{Deserialize, Serialize};
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use crate::config_str::{parse_fields, parse_value};

use rlevo_core::episode::EpisodeGuard;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Observation for the k-armed bandit.
///
/// Bandit problems are stateless (the optimal action is independent of
/// history), so this struct carries no fields. The [`Observation`]
/// impl states `SHAPE = [1]`. It writes no host row, so a tensor-based
/// policy cannot consume it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct KArmedBanditObservation;

impl Observation for KArmedBanditObservation {
    const SHAPE: &'static [usize] = &[1];
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// Action for the k-armed bandit family — the choice of which arm to pull.
///
/// Valid arm indices are `0..K`. Use [`KArmedBanditAction::new`] for fallible
/// construction from untrusted input, or
/// [`KArmedBanditAction::from_index`](DiscreteAction::from_index) when the
/// caller has already validated the index. Shared across [`KArmedBandit`],
/// [`super::non_stationary::NonStationaryBandit`], and
/// [`super::adversarial::AdversarialBandit`]; the contextual variant uses the
/// same action with a different observation type.
///
/// # Traits implemented
///
/// - [`Action`]: validity check + shape reporting (`[K]`).
/// - [`DiscreteAction`]: `ACTION_COUNT = K`, plus `from_index` /
///   `to_index`.
/// - [`Display`]: renders as `"KArmedBanditAction<K>(arm=N)"`.
///
/// # Examples
///
/// ```rust
/// use rlevo_core::action::DiscreteAction;
/// use rlevo_environments::classic::KArmedBanditAction;
///
/// let a = KArmedBanditAction::<10>::new(5).expect("5 is in range");
/// assert_eq!(a.arm(), 5);
/// assert_eq!(a.to_index(), 5);
/// assert_eq!(KArmedBanditAction::<10>::ACTION_COUNT, 10);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct KArmedBanditAction<const K: usize> {
    /// The index of the selected arm (`0..K`).
    selected_arm: usize,
}

impl<const K: usize> KArmedBanditAction<K> {
    /// Fallible constructor: returns [`EnvironmentError::InvalidAction`] when
    /// `arm >= K`.
    ///
    /// Prefer this over [`DiscreteAction::from_index`] for any index that
    /// came from an external source (configuration, RPC, policy output
    /// without a saturating mask). `from_index` panics on out-of-range input
    /// by the [`DiscreteAction`] trait contract.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::InvalidAction`] if `arm >= K`.
    pub fn new(arm: usize) -> Result<Self, EnvironmentError> {
        if arm < K {
            Ok(Self { selected_arm: arm })
        } else {
            Err(EnvironmentError::InvalidAction(format!(
                "arm index {arm} out of range [0, {K})"
            )))
        }
    }

    /// The index of the arm this action selects.
    #[must_use]
    pub fn arm(&self) -> usize {
        self.selected_arm
    }

    /// Forges an action whose arm index is out of range (`selected_arm == K`).
    ///
    /// Test-only, and shared with the sibling bandit modules: every public
    /// constructor rejects an out-of-range index, so this is the only way to
    /// obtain the malformed action needed to prove that
    /// [`Environment::step`] consults the episode guard **before** it validates
    /// the action (ADR 0044 §5).
    #[cfg(test)]
    pub(super) fn out_of_range_for_tests() -> Self {
        Self { selected_arm: K }
    }
}

impl<const K: usize> Display for KArmedBanditAction<K> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "KArmedBanditAction<{K}>(arm={})", self.selected_arm)
    }
}

impl<const K: usize> Action for KArmedBanditAction<K> {
    fn is_valid(&self) -> bool {
        self.selected_arm < K
    }
}

impl<const K: usize> DiscreteAction for KArmedBanditAction<K> {
    const ACTION_COUNT: usize = K;

    /// Constructs from a validated index. Panics on out-of-range input, per
    /// the [`DiscreteAction`] trait contract. Use [`KArmedBanditAction::new`]
    /// for a fallible alternative.
    fn from_index(index: usize) -> Self {
        assert!(
            index < K,
            "KArmedBanditAction index {index} out of range [0, {K})",
        );
        Self {
            selected_arm: index,
        }
    }

    fn to_index(&self) -> usize {
        self.selected_arm
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`KArmedBandit`].
///
/// Carries no per-arm data: `K` lives at the type level, so the same config
/// is reused regardless of the arm count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KArmedBanditConfig {
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// RNG seed, used once, at construction: the arm means and then every
    /// reward are drawn from one generator seeded with it.
    /// [`Environment::reset`] neither re-draws the means nor re-seeds the
    /// generator, so a fresh bandit built from the same config and given the
    /// same sequence of resets and actions reproduces the trajectory. Default:
    /// `42` (Sutton & Barto convention).
    pub seed: u64,
}

impl Default for KArmedBanditConfig {
    fn default() -> Self {
        Self {
            max_steps: 500,
            seed: 42,
        }
    }
}

impl Validate for KArmedBanditConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "KArmedBanditConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

/// Parses configs from `"max_steps=N"`, `"seed=S"`, `"max_steps=N,seed=S"`,
/// or a bare integer interpreted as `max_steps`.
impl FromStr for KArmedBanditConfig {
    type Err = String;

    /// Parses a string into a [`KArmedBanditConfig`].
    ///
    /// Supported formats:
    /// - `"500"` — a bare integer sets `max_steps`; other fields keep their defaults.
    /// - `"max_steps=500"` / `"seed=7"` — single key-value.
    /// - `"max_steps=500,seed=7"` — comma-separated key-value pairs.
    /// - `"500,seed=7"` — the two forms mixed; only `max_steps` may be bare.
    ///
    /// An empty string is the default config.
    ///
    /// # Errors
    ///
    /// Returns an error for a key other than `max_steps` or `seed`, a value
    /// that does not parse, a second bare value, or a field given twice,
    /// which would otherwise overwrite the first silently.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::str::FromStr;
    /// use rlevo_environments::classic::KArmedBanditConfig;
    ///
    /// let c: KArmedBanditConfig = "500".parse().unwrap();
    /// assert_eq!(c.max_steps, 500);
    /// let c: KArmedBanditConfig = "max_steps=1000,seed=7".parse().unwrap();
    /// assert_eq!(c.max_steps, 1000);
    /// assert_eq!(c.seed, 7);
    /// ```
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut cfg = Self::default();
        parse_fields(s, &["max_steps"], |key, value| {
            match key {
                "max_steps" => cfg.max_steps = parse_value(key, value)?,
                "seed" => cfg.seed = parse_value(key, value)?,
                other => {
                    return Err(format!(
                        "unknown key `{other}` (expected max_steps or seed)"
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

/// K-armed bandit environment, generic over the arm count `K`.
#[derive(Debug)]
pub struct KArmedBandit<const K: usize> {
    steps: usize,
    /// Episode-lifecycle guard: rejects a [`Environment::step`] taken after the
    /// episode ended (ADR 0044). `EpisodeStatus` is the single source of truth
    /// for done-ness (`docs/rules.md` §10).
    guard: EpisodeGuard,
    config: KArmedBanditConfig,
    rng: StdRng,
    arm_means: [f32; K],
}

impl<const K: usize> Display for KArmedBandit<K> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "KArmedBandit<{K}>(step={}/{}, status={:?})",
            self.steps,
            self.config.max_steps,
            self.guard.status()
        )
    }
}

impl<const K: usize> KArmedBandit<K> {
    /// Construct a bandit with a specific seed.
    ///
    /// Sets `config.seed = seed` and samples `arm_means` once from `N(0, 1)`.
    /// The arm means are fixed for the lifetime of the bandit — [`reset`] does
    /// not redraw them — so a reproducible problem is a bandit constructed
    /// with a fixed seed. The signature is the seed-to-environment factory
    /// that `Suite::with_env` in `rlevo-harness` takes, so passing
    /// `KArmedBandit::<K>::with_seed` there builds one problem per trial from
    /// the trial's seed. Keeps other config fields at their defaults.
    ///
    /// [`reset`]: Environment::reset
    ///
    /// # Panics
    ///
    /// Panics if the default configuration fails validation. This cannot happen
    /// for the shipped defaults; it would indicate a bug in
    /// `KArmedBanditConfig::default`, not misuse by the caller.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let config = KArmedBanditConfig {
            seed,
            ..KArmedBanditConfig::default()
        };
        Self::with_config(config).expect("default-derived config must validate")
    }

    /// Construct with an explicit config.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`]
    /// (`max_steps == 0`).
    ///
    /// # Build errors
    ///
    /// `K` must be at least 1. A bandit with no arm has no action to take,
    /// so one is an error when the crate is built, naming the instantiation;
    /// `cargo check` does not report it:
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::bandit::{KArmedBandit, KArmedBanditConfig};
    ///
    /// let _ = KArmedBandit::<0>::with_config(KArmedBanditConfig::default());
    /// ```
    pub fn with_config(config: KArmedBanditConfig) -> Result<Self, ConfigError> {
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
        })
    }

    /// Pull `arm` and return a sampled reward from `N(q*(arm), 1)`.
    ///
    /// Advances the internal step counter and, like [`Environment::step`],
    /// records the resulting episode status on the guard: `Truncated` once
    /// `steps >= max_steps`, `Running` before that. Both entry points funnel
    /// through the same private `advance` helper, so the guard and the step
    /// counter can never disagree about where the episode is — pulling to the
    /// step budget closes the episode for the trait `step` too.
    ///
    /// Unlike [`Environment::step`], `pull` is **infallible and unguarded on
    /// entry**: it does not reject a post-terminal call. It is a non-trait
    /// convenience for code that holds a concrete bandit and wants a bare
    /// reward per arm index, such as a hand-written bandit loop; making it
    /// fallible would be an unrelated API break. Callers that need the
    /// post-terminal contract of ADR 0044 must use [`Environment::step`], as
    /// generic code, the evaluation harness included, does.
    ///
    /// # Panics
    ///
    /// Panics if `arm >= K`. Use [`KArmedBanditAction::new`] when validating
    /// untrusted input.
    pub fn pull(&mut self, arm: usize) -> f32 {
        let action = KArmedBanditAction::<K>::new(arm).expect("arm index in range");
        let reward = self.sample_reward(action.arm());
        let _ = self.advance(ScalarReward(reward));
        reward
    }

    /// Ticks the step counter, builds the snapshot for this transition, and
    /// records **that snapshot's own status** on the guard.
    ///
    /// The single place the episode advances: shared by [`Environment::step`]
    /// and [`Self::pull`] so the guard cannot drift from the emitted snapshot
    /// (ADR 0044 §5).
    fn advance(&mut self, reward: ScalarReward) -> Snapshot<KArmedBanditObservation> {
        self.steps += 1;
        let obs = KArmedBanditObservation;
        let snap = if self.steps >= self.config.max_steps {
            Snapshot::truncated(obs, reward)
        } else {
            Snapshot::running(obs, reward)
        };
        self.guard.record(snap.status);
        snap
    }

    /// Read-only view of the true arm means.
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
}

pub(super) fn sample_arm_means<const K: usize>(rng: &mut StdRng) -> [f32; K] {
    let normal = Normal::new(0.0_f32, 1.0).expect("N(0, 1) is always valid");
    let mut arm_means = [0.0_f32; K];
    for mean in &mut arm_means {
        *mean = normal.sample(rng);
    }
    arm_means
}

impl<const K: usize> Default for KArmedBandit<K> {
    fn default() -> Self {
        Self::with_config(KArmedBanditConfig::default()).expect("default config must validate")
    }
}

impl<const K: usize> Environment for KArmedBandit<K> {
    type ObservationType = KArmedBanditObservation;
    type ActionType = KArmedBanditAction<K>;

    /// Starts a new episode on the same problem.
    ///
    /// The arm means are sampled once, at construction, and kept across
    /// resets, and the RNG is not re-seeded, so successive episodes draw
    /// independent rewards from one problem. For a reproducible problem,
    /// construct a fresh bandit with the same seed.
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
    /// already ended — checked **first**, before the action is validated and
    /// before any RNG draw, so a rejected call leaves the environment (and its
    /// reward stream) untouched. Returns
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
        Ok(self.advance(reward))
    }
}

// ---------------------------------------------------------------------------
// ASCII renderer
// ---------------------------------------------------------------------------

/// Draws each arm as a bar from 0 to its mean, labelled with its index,
/// above a zero line, and reports the means as one named scalar part,
/// `arm_mean`, a series per arm.
impl<const K: usize> rlevo_core::render::SceneSource for KArmedBandit<K> {
    fn scene(&self) -> rlevo_core::render::Scene {
        arm_scene("arm_mean", &self.arm_means)
    }
}

/// The bandit family's drawing of a value per arm: a labelled bar per arm
/// from 0 to its value, a zero line, and the values as the scalar part
/// `name`, a series per arm (`arm_mean` for a mean, `arm_payoff` for the
/// adversarial schedule's payoff).
pub(super) fn arm_scene(name: &str, means: &[f32]) -> rlevo_core::render::Scene {
    use rlevo_core::render::{Point2, Rect, Scene};
    let arm_x = |arm: usize| f32::from(u16::try_from(arm).unwrap_or(u16::MAX));
    let last = arm_x(means.len().saturating_sub(1));
    let reach = means.iter().fold(0.0_f32, |m, v| m.max(v.abs())) + 0.5;
    Scene::new()
        .with_line_strips(
            "zero",
            [[Point2::new(-0.6, 0.0), Point2::new(last + 0.6, 0.0)]],
        )
        .with_labeled_boxes(
            "arms",
            means.iter().enumerate().map(|(arm, &mean)| {
                let x = arm_x(arm);
                (
                    Rect::new(Point2::new(x - 0.4, 0.0), Point2::new(x + 0.4, mean)),
                    format!("arm {arm}"),
                )
            }),
        )
        .with_scalars(
            name,
            means
                .iter()
                .enumerate()
                .map(|(arm, &mean)| (format!("arm {arm}"), f64::from(mean))),
        )
        .with_bounds(Rect::new(
            Point2::new(-0.8, -reach),
            Point2::new(last + 0.8, reach),
        ))
}

#[cfg(test)]
mod scene_tests {
    // Means are copied into the scene, not computed.
    #![allow(clippy::float_cmp)]

    use rlevo_core::render::{Primitive, Scene, SceneSource};

    use super::{KArmedBandit, KArmedBanditConfig};

    fn bandit() -> KArmedBandit<4> {
        KArmedBandit::with_config(KArmedBanditConfig {
            max_steps: 10,
            seed: 7,
        })
        .expect("valid config")
    }

    fn part<'a>(scene: &'a Scene, name: &str) -> &'a Primitive {
        scene
            .parts()
            .find_map(|(n, part)| (n == name).then_some(part))
            .unwrap_or_else(|| panic!("no part {name}"))
    }

    /// One bar per arm, at the arm's index, from 0 to its mean whichever
    /// its sign, labelled with the index.
    #[test]
    fn each_arm_is_a_labelled_bar_from_zero_to_its_mean() {
        let env = bandit();
        let means = *env.arm_means();
        assert!(
            means.iter().any(|m| *m < 0.0) && means.iter().any(|m| *m > 0.0),
            "seed 7 gives both signs: {means:?}"
        );
        let scene = env.scene();
        match part(&scene, "arms") {
            Primitive::Boxes { boxes, labels, .. } => {
                assert_eq!(boxes.len(), 4);
                for (arm, (bar, mean)) in boxes.iter().zip(means).enumerate() {
                    let x = f32::from(u8::try_from(arm).expect("small"));
                    assert_eq!((bar.min().x, bar.max().x), (x - 0.4, x + 0.4));
                    assert_eq!((bar.min().y, bar.max().y), (mean.min(0.0), mean.max(0.0)));
                }
                assert_eq!(labels, &["arm 0", "arm 1", "arm 2", "arm 3"]);
            }
            other => panic!("arms is {other:?}"),
        }
    }

    /// The means are one scalar part, a named value per arm.
    #[test]
    fn the_means_are_one_scalar_part_named_by_arm() {
        let env = bandit();
        let scene = env.scene();
        match part(&scene, "arm_mean") {
            Primitive::Scalar { values, names, .. } => {
                let means: Vec<f64> = env.arm_means().iter().map(|&m| f64::from(m)).collect();
                assert_eq!(values, &means);
                assert_eq!(names, &["arm 0", "arm 1", "arm 2", "arm 3"]);
            }
            other => panic!("arm_mean is {other:?}"),
        }
        let bounds = scene.bounds().expect("bounds");
        assert!(
            env.arm_means().iter().all(|m| m.abs() < bounds.max().y),
            "every bar inside"
        );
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
    use rlevo_core::environment::EpisodeStatus;

    #[test]
    fn default_config_validates() {
        assert!(KArmedBanditConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_max_steps() {
        let bad = KArmedBanditConfig {
            max_steps: 0,
            seed: 0,
        };
        assert!(KArmedBandit::<3>::with_config(bad).is_err());
    }

    const K: usize = 10;

    #[test]
    fn action_from_index_round_trips() {
        for i in 0..K {
            let action = KArmedBanditAction::<K>::from_index(i);
            assert_eq!(action.to_index(), i);
            assert!(action.is_valid());
        }
    }

    #[test]
    fn action_new_rejects_out_of_range() {
        let err = KArmedBanditAction::<K>::new(K).expect_err("expected InvalidAction");
        matches!(err, EnvironmentError::InvalidAction(_));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn action_from_index_panics_out_of_range() {
        let _ = KArmedBanditAction::<K>::from_index(K);
    }

    #[test]
    fn action_index_round_trips_on_every_arm() {
        for i in 0..K {
            assert_eq!(KArmedBanditAction::<K>::from_index(i).to_index(), i);
        }
    }

    #[test]
    fn environment_new_constructs() {
        let env = KArmedBandit::<K>::default();
        assert_eq!(env.steps, 0);
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "a freshly constructed bandit must be steppable"
        );
    }

    #[test]
    fn environment_reset_yields_running_snapshot_with_zero_reward() {
        let mut env =
            KArmedBandit::<K>::with_config(KArmedBanditConfig::default()).expect("valid config");
        let snap = <KArmedBandit<K> as Environment>::reset(&mut env).expect("reset");
        assert!(!snap.status.is_done());
        assert_eq!(f32::from(snap.reward), 0.0);
    }

    #[test]
    fn environment_step_truncates_at_max_steps() {
        let mut env = KArmedBandit::<K>::with_config(KArmedBanditConfig {
            max_steps: 3,
            seed: 1,
        })
        .expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let s1 = <KArmedBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s1.status.is_done());
        let s2 = <KArmedBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s2.status.is_done());
        let s3 = <KArmedBandit<K> as Environment>::step(&mut env, action).unwrap();
        assert!(s3.status.is_truncated());
    }

    // ── post-terminal step guard ──────────────────────────────────────────
    //
    // This bandit used to carry a `done: bool` field that was written but
    // never read by `step()`: nothing consulted it, so a `step()` call made
    // after the episode had already terminated just kept incrementing
    // `self.steps`, sailed past the `steps >= max_steps` check, sampled a
    // *fresh* random reward, and emitted a *new* `Terminated` snapshot on
    // every extra call — an episode that looked like it kept generating
    // distinct terminal transitions after it was already over. Worse,
    // `KArmedBandit` also exposed a public inherent `is_done()` that acted
    // as a second, independent source of truth for done-ness, in violation
    // of `docs/rules.md` §10 ("`EpisodeStatus` is the single source of
    // truth for episode termination; never check done-ness by any other
    // means"); `is_done()` and the backing `done` field were exactly the
    // "other means" that rule forbids.
    //
    // Both are gone now (ADR 0044): `done: bool` was replaced by the
    // `guard: EpisodeGuard` field above, and the public inherent
    // `KArmedBandit::is_done()` was removed outright (a breaking public API
    // change, noted in the changelog) — callers read done-ness from the
    // snapshot's status, per rules §10. `Environment::step`
    // now calls `self.guard.check()?` before any RNG draw, since this env
    // samples rewards on every step: a rejected post-terminal call must not
    // advance the RNG stream. The tests below exercise that contract via
    // `crate::episode::assert_rejects_post_terminal_step`.

    /// Step budget for the guard tests: small enough to burn through quickly.
    const GUARD_MAX_STEPS: usize = 3;

    fn guard_env() -> KArmedBandit<K> {
        KArmedBandit::<K>::with_config(KArmedBanditConfig {
            max_steps: GUARD_MAX_STEPS,
            seed: 7,
        })
        .expect("valid config")
    }

    /// Resets, then steps arm 0 until the step budget truncates the episode.
    fn drive_to_end(env: &mut KArmedBandit<K>) -> Snapshot<KArmedBanditObservation> {
        <KArmedBandit<K> as Environment>::reset(env).expect("reset must succeed");
        let action = KArmedBanditAction::<K>::from_index(0);
        let mut snap =
            <KArmedBandit<K> as Environment>::step(env, action).expect("first step must succeed");
        while !snap.status.is_done() {
            snap = <KArmedBandit<K> as Environment>::step(env, action)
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
        // Being past the end of the episode is a call-sequence fact that does
        // not depend on the action being well-formed: replaying a malformed
        // action past a terminal must report StepAfterEpisodeEnd, not
        // InvalidAction.
        let mut env = guard_env();
        let terminal = drive_to_end(&mut env);

        let malformed = KArmedBanditAction::<K>::out_of_range_for_tests();
        assert!(!malformed.is_valid(), "the replayed action is out of range");

        let err = <KArmedBandit<K> as Environment>::step(&mut env, malformed)
            .expect_err("a step after the episode ended must be rejected");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, terminal.status,
                "the call-sequence error wins over the action's own validity"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    #[test]
    fn post_terminal_step_does_not_advance_the_step_counter() {
        let mut env = guard_env();
        drive_to_end(&mut env);
        let steps_at_end = env.steps;

        let _ = <KArmedBandit<K> as Environment>::step(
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
    fn rejected_step_does_not_advance_the_rng_stream() {
        // ADR 0029: the env's RNG is persistent, observable state. A rejected
        // step must draw no randomness, so the next episode's rewards must be
        // exactly those of a same-seed env that never made the illegal call.
        let mut rejected = guard_env();
        let mut untouched = guard_env();
        drive_to_end(&mut rejected);
        drive_to_end(&mut untouched);

        let _ = <KArmedBandit<K> as Environment>::step(
            &mut rejected,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        let after: Vec<f32> = {
            <KArmedBandit<K> as Environment>::reset(&mut rejected).unwrap();
            (0..GUARD_MAX_STEPS).map(|_| rejected.pull(0)).collect()
        };
        let baseline: Vec<f32> = {
            <KArmedBandit<K> as Environment>::reset(&mut untouched).unwrap();
            (0..GUARD_MAX_STEPS).map(|_| untouched.pull(0)).collect()
        };
        assert_eq!(
            after, baseline,
            "a rejected step must draw no randomness; the next episode must replay identically"
        );
    }

    #[test]
    fn reset_reopens_an_ended_episode() {
        let mut env = guard_env();
        drive_to_end(&mut env);
        let action = KArmedBanditAction::<K>::from_index(0);
        assert!(
            <KArmedBandit<K> as Environment>::step(&mut env, action).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        <KArmedBandit<K> as Environment>::reset(&mut env).expect("reset must succeed");
        assert!(
            !<KArmedBandit<K> as Environment>::step(&mut env, action)
                .expect("reset() must re-open the environment")
                .status
                .is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    fn pull_records_the_same_status_the_trait_step_would() {
        // `pull` is unguarded on entry but shares `advance`, so it closes the
        // episode at exactly the same step count the trait `step` does.
        let mut env = guard_env();
        for _ in 0..GUARD_MAX_STEPS - 1 {
            let _ = env.pull(0);
            assert_eq!(
                env.guard.status(),
                EpisodeStatus::Running,
                "the episode is still inside its step budget"
            );
        }
        let _ = env.pull(0);
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Truncated,
            "pulling to max_steps must truncate the episode for the trait step too"
        );
        assert!(
            <KArmedBandit<K> as Environment>::step(
                &mut env,
                KArmedBanditAction::<K>::from_index(0)
            )
            .is_err(),
            "the guard and the step counter must not disagree across the two entry points"
        );
    }

    #[test]
    fn same_seed_produces_identical_trajectories() {
        let cfg = KArmedBanditConfig {
            max_steps: 64,
            seed: 7,
        };
        let mut a = KArmedBandit::<K>::with_config(cfg.clone()).expect("valid config");
        let mut b = KArmedBandit::<K>::with_config(cfg).expect("valid config");
        <KArmedBandit<K> as Environment>::reset(&mut a).unwrap();
        <KArmedBandit<K> as Environment>::reset(&mut b).unwrap();
        assert_eq!(a.arm_means(), b.arm_means());

        for step in 0..64 {
            let action = KArmedBanditAction::<K>::from_index(step % K);
            let snap_a = <KArmedBandit<K> as Environment>::step(&mut a, action).unwrap();
            let snap_b = <KArmedBandit<K> as Environment>::step(&mut b, action).unwrap();
            assert_eq!(f32::from(snap_a.reward), f32::from(snap_b.reward));
            assert_eq!(snap_a.status, snap_b.status);
        }
    }

    #[test]
    fn reset_keeps_stable_arm_means() {
        // The bandit problem (arm means) is sampled once at construction and
        // preserved across resets — reset() clears only episode state.
        let cfg = KArmedBanditConfig {
            max_steps: 10,
            seed: 99,
        };
        let mut env = KArmedBandit::<K>::with_config(cfg).expect("valid config");
        let means_before = *env.arm_means();
        for _ in 0..5 {
            let _ = env.pull(0);
        }
        <KArmedBandit<K> as Environment>::reset(&mut env).unwrap();
        let means_after = *env.arm_means();
        assert_eq!(means_before, means_after);
        assert_eq!(env.steps, 0);
    }

    #[test]
    fn successive_episodes_draw_independent_rewards() {
        // The persistent RNG advances across resets, so pulling the same arm
        // after a reset yields a different reward realisation — the same fixed
        // problem, independent noise per episode (not bit-identical replay).
        let cfg = KArmedBanditConfig {
            max_steps: 100,
            seed: 7,
        };
        let mut env = KArmedBandit::<K>::with_config(cfg).expect("valid config");
        let episode1: Vec<f32> = (0..16).map(|_| env.pull(0)).collect();
        <KArmedBandit<K> as Environment>::reset(&mut env).unwrap();
        let episode2: Vec<f32> = (0..16).map(|_| env.pull(0)).collect();
        assert_ne!(
            episode1, episode2,
            "reward realisations must differ across episodes"
        );
    }

    #[test]
    fn alias_ten_armed_bandit_resolves_to_k_equals_10() {
        // Confirms the `pub type TenArmedBandit = KArmedBandit<10>` alias in
        // `super::mod` produces an equivalent environment.
        use crate::classic::{TenArmedBandit, TenArmedBanditAction};
        let mut env =
            TenArmedBandit::with_config(KArmedBanditConfig::default()).expect("valid config");
        <TenArmedBandit as Environment>::reset(&mut env).unwrap();
        let action = TenArmedBanditAction::from_index(0);
        let snap = <TenArmedBandit as Environment>::step(&mut env, action).unwrap();
        assert!(!snap.status.is_done());
        assert_eq!(env.arm_means().len(), 10);
    }

    #[test]
    fn k_other_than_10_constructs_and_steps() {
        // Smoke-test the genericity: a 4-armed bandit walks through reset/step.
        let mut env =
            KArmedBandit::<4>::with_config(KArmedBanditConfig::default()).expect("valid config");
        <KArmedBandit<4> as Environment>::reset(&mut env).unwrap();
        assert_eq!(env.arm_means().len(), 4);
        let action = KArmedBanditAction::<4>::from_index(3);
        let _ = <KArmedBandit<4> as Environment>::step(&mut env, action).unwrap();
    }

    #[test]
    fn fromstr_simple_number_sets_max_steps() {
        let c: KArmedBanditConfig = "500".parse().unwrap();
        assert_eq!(c.max_steps, 500);
        assert_eq!(c.seed, 42);
    }

    #[test]
    fn fromstr_with_whitespace() {
        let c: KArmedBanditConfig = "  750  ".parse().unwrap();
        assert_eq!(c.max_steps, 750);
    }

    #[test]
    fn fromstr_key_value_max_steps() {
        let c: KArmedBanditConfig = "max_steps=1000".parse().unwrap();
        assert_eq!(c.max_steps, 1000);
    }

    #[test]
    fn fromstr_key_value_seed() {
        let c: KArmedBanditConfig = "seed=17".parse().unwrap();
        assert_eq!(c.seed, 17);
        assert_eq!(c.max_steps, 500);
    }

    #[test]
    fn fromstr_two_keys() {
        let c: KArmedBanditConfig = "max_steps=50,seed=3".parse().unwrap();
        assert_eq!(c.max_steps, 50);
        assert_eq!(c.seed, 3);
    }

    #[test]
    fn fromstr_key_value_with_whitespace() {
        let c: KArmedBanditConfig = "max_steps = 2000".parse().unwrap();
        assert_eq!(c.max_steps, 2000);
    }

    #[test]
    fn fromstr_zero_steps() {
        let c: KArmedBanditConfig = "0".parse().unwrap();
        assert_eq!(c.max_steps, 0);
    }

    #[test]
    fn fromstr_large_number() {
        let c: KArmedBanditConfig = "999999999".parse().unwrap();
        assert_eq!(c.max_steps, 999_999_999);
    }

    #[test]
    fn fromstr_invalid_format_errors() {
        // A bare value is `max_steps`, so the error names that field.
        let err: String = "invalid".parse::<KArmedBanditConfig>().unwrap_err();
        assert!(err.starts_with("max_steps: "), "{err}");
    }

    #[test]
    fn fromstr_non_numeric_errors() {
        let err = "not_a_number".parse::<KArmedBanditConfig>();
        assert!(err.is_err());
    }

    #[test]
    fn fromstr_invalid_kv_number_errors() {
        let err: String = "max_steps=invalid"
            .parse::<KArmedBanditConfig>()
            .unwrap_err();
        assert!(err.starts_with("max_steps: "), "{err}");
    }

    #[test]
    fn fromstr_unknown_key_errors() {
        let err: String = "wrong_key=500".parse::<KArmedBanditConfig>().unwrap_err();
        assert!(err.contains("unknown key `wrong_key`"), "{err}");
    }

    #[test]
    fn fromstr_refuses_a_field_given_twice() {
        for s in [
            "max_steps=1,max_steps=2",
            "seed=1,seed=2,seed=3",
            "5,max_steps=6",
        ] {
            let err: String = s.parse::<KArmedBanditConfig>().unwrap_err();
            assert!(err.contains("given twice"), "{s:?} gave {err}");
        }
    }

    #[test]
    fn fromstr_takes_only_max_steps_by_position() {
        let c: KArmedBanditConfig = "500,seed=7".parse().unwrap();
        assert_eq!((c.max_steps, c.seed), (500, 7));
        let err: String = "500,7".parse::<KArmedBanditConfig>().unwrap_err();
        assert!(err.contains("unexpected positional value `7`"), "{err}");
    }

    #[test]
    fn fromstr_reads_an_empty_string_as_the_default() {
        let c: KArmedBanditConfig = "".parse().unwrap();
        let default = KArmedBanditConfig::default();
        assert_eq!((c.max_steps, c.seed), (default.max_steps, default.seed));
    }

    #[test]
    fn config_default_has_expected_values() {
        let c = KArmedBanditConfig::default();
        assert_eq!(c.max_steps, 500);
        assert_eq!(c.seed, 42);
    }
}
