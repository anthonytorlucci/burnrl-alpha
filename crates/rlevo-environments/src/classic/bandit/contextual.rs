//! Contextual k-armed bandit — tabular discrete-context formulation.
//!
//! At each step the environment reveals a discrete context `$c \in \{0, \ldots, C-1\}$`
//! (drawn uniformly from the seeded RNG) and the agent picks an arm
//! `$a \in \{0, \ldots, K-1\}$`. The reward is sampled from `N(q*(c, a), 1)` where the
//! per-context, per-arm means `q*(c, a)` are drawn once from `N(0, 1)` at
//! construction and **preserved** across [`Environment::reset`] — the problem
//! is fixed for the lifetime of the environment; only the revealed context and
//! the reward realisations advance with the persistent RNG.
//!
//! This is the simplest contextual-bandit testbed — a `$C \times K$` table of Gaussian means —
//! which exercises algorithms that must learn a separate policy per context (e.g. tabular
//! contextual `$\epsilon$`-greedy, contextual Thompson sampling). For continuous-feature contextual
//! bandits (`LinUCB` et al.) a separate environment with a vector-valued context is appropriate; it
//! is intentionally out of scope for this module.
//!
//! # Example
//!
//! ```rust
//! use rlevo_core::environment::{Environment, Snapshot};
//! use rlevo_environments::classic::{ContextualBandit, ContextualBanditConfig, KArmedBanditAction};
//!
//! let mut env = ContextualBandit::<4, 10>::with_config(ContextualBanditConfig::default())
//!     .expect("valid config");
//! let _ = <ContextualBandit<4, 10> as Environment>::reset(&mut env)
//!     .expect("reset succeeds");
//! let action = KArmedBanditAction::<10>::new(2).expect("arm in range");
//! let snap = <ContextualBandit<4, 10> as Environment>::step(&mut env, action)
//!     .expect("step");
//! assert!(!snap.status.is_done());
//! ```

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use rlevo_core::base::{Action, HostRow, Observation};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use rlevo_core::state::StateError;
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use crate::config_str::{parse_fields, parse_value};

use super::k_armed::KArmedBanditAction;
use rlevo_core::episode::EpisodeGuard;

// ---------------------------------------------------------------------------
// State / Observation
// ---------------------------------------------------------------------------

/// Contextual-bandit state: the index of the currently-presented context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ContextualBanditState<const C: usize> {
    context: usize,
}

impl<const C: usize> ContextualBanditState<C> {
    /// The currently-presented context index in `0..C`.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }
}

impl<const C: usize> Display for ContextualBanditState<C> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "ContextualBanditState<{C}>(context={})", self.context)
    }
}

/// Observation for the contextual bandit — the index of the context revealed
/// to the agent before it acts.
///
/// The raw struct holds the context index as a `usize`. Its host row
/// ([`HostRow::write_host_row`]) encodes the index as a one-hot vector of
/// length `C` for use with neural-network policies.
///
/// # Invariants
///
/// `context < C` always. The field is private and every construction path
/// reachable from outside this module — [`ContextualBanditObservation::new`]
/// and `Deserialize` — validates the index
/// against `C`, so an observation that would index past the end of its own
/// one-hot encoding is unrepresentable. The type deliberately does **not**
/// implement `Default`: a defaulted `context: 0` is the one index that cannot
/// be validated at construction, and it is out of range for the degenerate
/// `C == 0`.
///
/// The single in-module struct-literal path, the `observe` method of
/// [`ContextualBandit`], copies a context the environment sampled from `0..C`,
/// so it upholds the invariant by construction;
/// [`HostRow::write_host_row`] carries a `debug_assert!` as
/// defence-in-depth against that path ever regressing.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::classic::ContextualBanditObservation;
///
/// let obs = ContextualBanditObservation::<4>::new(2).expect("2 < 4");
/// assert_eq!(obs.context(), 2);
/// assert!(ContextualBanditObservation::<4>::new(4).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ContextualBanditObservation<const C: usize> {
    context: usize,
}

/// Hand-written `Deserialize` — **do not replace this with `#[derive(Deserialize)]`.**
///
/// This impl is *not* boilerplate left over from a trait bound: it is the
/// validation boundary for the `context < C` invariant. `Observation` no longer
/// requires serde at all (ADR 0064), so nothing forces this impl to exist — it is
/// retained deliberately, because it routes an incoming index through
/// [`ContextualBanditObservation::new`] and yields `Err` for an out-of-range
/// `context` from an untrusted payload (`docs/rules.md` §4: deserialized data is
/// user-supplied runtime data and must never panic).
///
/// Deriving `Deserialize` instead would accept `context >= C` silently and defer
/// the failure to a later out-of-bounds panic inside
/// [`HostRow::write_host_row`]'s one-hot encoder — far from the payload that
/// caused it. That is precisely the regression this impl prevents.
impl<'de, const C: usize> Deserialize<'de> for ContextualBanditObservation<C> {
    /// Deserializes an observation, validating the context index against the
    /// type-level context count `C`.
    ///
    /// The wire form is the single field `context` — identical to what the
    /// derived [`Serialize`] emits — but an index arriving from an untrusted
    /// payload is checked by [`ContextualBanditObservation::new`] before it can
    /// reach the one-hot encoder (`docs/rules.md` §4: deserialized data must
    /// yield an `Err`, never a panic).
    ///
    /// # Errors
    ///
    /// Returns a deserializer error if the payload does not have the expected
    /// shape, or if the decoded index is `>= C`.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        /// Unvalidated wire form of [`ContextualBanditObservation`]: same field
        /// layout, so the serialized representation is unchanged.
        #[derive(Deserialize)]
        struct Repr {
            context: usize,
        }

        let repr = Repr::deserialize(deserializer)?;
        Self::new(repr.context).map_err(serde::de::Error::custom)
    }
}

impl<const C: usize> ContextualBanditObservation<C> {
    /// Constructs an observation revealing `context`.
    ///
    /// This is the only public construction path; it upholds the `context < C`
    /// invariant that [`HostRow::write_host_row`] relies on.
    ///
    /// # Errors
    ///
    /// Returns [`StateError::InvalidData`] if `context >= C`.
    pub fn new(context: usize) -> Result<Self, StateError> {
        if context < C {
            Ok(Self { context })
        } else {
            Err(StateError::InvalidData(format!(
                "context index {context} out of range [0, {C})"
            )))
        }
    }

    /// The index of the revealed context, in `0..C`.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }
}

impl<const C: usize> Observation for ContextualBanditObservation<C> {
    const SHAPE: &'static [usize] = &[C];
}

impl<const C: usize> HostRow for ContextualBanditObservation<C> {
    /// One-hot encoding of the current context, length `C`.
    ///
    /// The write goes through `get_mut` rather than `[]`, so the encoder is
    /// total in release builds: an out-of-range index would yield an all-zero
    /// row rather than an out-of-bounds panic.
    ///
    /// # Panics
    ///
    /// Debug builds only, and unreachable through the public API: the
    /// `debug_assert!` fires if `context >= C`. `context < C` is a construction
    /// invariant of [`ContextualBanditObservation`] — every public constructor
    /// validates it — so the assert only guards the in-module struct-literal
    /// path in [`ContextualBandit`]'s `observe` method against a future
    /// regression.
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        debug_assert!(
            self.context < C,
            "context {} out of range [0, {C})",
            self.context
        );
        let mut one_hot = [0.0_f32; C];
        if let Some(slot) = one_hot.get_mut(self.context) {
            *slot = 1.0;
        }
        buf.extend_from_slice(&one_hot);
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`ContextualBandit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextualBanditConfig {
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// RNG seed driving both the per-`(context, arm)` mean draw and the
    /// per-step context sampling. Default: `42`.
    pub seed: u64,
}

impl Default for ContextualBanditConfig {
    fn default() -> Self {
        Self {
            max_steps: 500,
            seed: 42,
        }
    }
}

impl Validate for ContextualBanditConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "ContextualBanditConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

/// Parses the same `"N"` / `"max_steps=N,seed=S"` formats as
/// [`super::k_armed::KArmedBanditConfig`].
///
/// # Errors
///
/// Returns a `String` error for a key other than `max_steps` or `seed`, a
/// value that does not parse, a second bare value, or a field given twice,
/// which would otherwise overwrite the first silently.
impl FromStr for ContextualBanditConfig {
    type Err = String;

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

/// Tabular contextual bandit with `C` discrete contexts and `K` arms.
///
/// On each step the environment draws the current context uniformly from `$\{0, \ldots, C-1\}$` and
/// the agent selects an arm `$\{0, \ldots, K-1\}$`. Reward is sampled from `N(q*(context, arm), 1)`
/// using a `$C \times K$` table of means fixed at construction and reset by [`Environment::reset`].
///
/// The snapshot returned by [`Environment::step`] carries the *next* context
/// in its observation (the one the agent will act on in the following step),
/// not the context that produced the current reward. This matches the standard
/// contextual-bandit loop where the context is revealed before each decision.
#[derive(Debug)]
pub struct ContextualBandit<const C: usize, const K: usize> {
    state: ContextualBanditState<C>,
    steps: usize,
    /// Episode-lifecycle guard: rejects a [`Environment::step`] taken after the
    /// episode ended (ADR 0044). `EpisodeStatus` is the single source of truth
    /// for done-ness (`docs/rules.md` §10).
    guard: EpisodeGuard,
    config: ContextualBanditConfig,
    rng: StdRng,
    arm_means: [[f32; K]; C],
}

impl<const C: usize, const K: usize> Display for ContextualBandit<C, K> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ContextualBandit<{C},{K}>(step={}/{}, context={}, status={:?})",
            self.steps,
            self.config.max_steps,
            self.state.context,
            self.guard.status()
        )
    }
}

impl<const C: usize, const K: usize> ContextualBandit<C, K> {
    /// Construct with a specific seed (other config fields default).
    ///
    /// # Panics
    ///
    /// Panics if the default configuration fails validation. This cannot happen
    /// for the shipped defaults; it would indicate a bug in
    /// `ContextualBanditConfig::default`, not misuse by the caller.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let config = ContextualBanditConfig {
            seed,
            ..ContextualBanditConfig::default()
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
    /// `C`, the number of contexts, and `K`, the number of arms, must each be
    /// at least 1. A bandit with no context has none to observe, and one
    /// with no arm has no action to take, so either is an error when the
    /// crate is built, naming the instantiation; `cargo check` does not
    /// report it:
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::bandit::{ContextualBandit, ContextualBanditConfig};
    ///
    /// let _ = ContextualBandit::<0, 3>::with_config(ContextualBanditConfig::default());
    /// ```
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::bandit::{ContextualBandit, ContextualBanditConfig};
    ///
    /// let _ = ContextualBandit::<3, 0>::with_config(ContextualBanditConfig::default());
    /// ```
    pub fn with_config(config: ContextualBanditConfig) -> Result<Self, ConfigError> {
        const {
            assert!(
                K > 0,
                "a bandit needs at least one arm: K must be at least 1"
            );
        };
        const {
            assert!(
                C > 0,
                "a contextual bandit needs at least one context: C must be at least 1"
            );
        };
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let arm_means = sample_arm_means::<C, K>(&mut rng);
        let context = rng.random_range(0..C);
        Ok(Self {
            state: ContextualBanditState { context },
            steps: 0,
            guard: EpisodeGuard::new(),
            config,
            rng,
            arm_means,
        })
    }

    /// Read-only view of the per-context, per-arm means.
    #[must_use]
    pub fn arm_means(&self) -> &[[f32; K]; C] {
        &self.arm_means
    }

    /// The context currently revealed to the agent (`0..C`).
    #[must_use]
    pub fn current_context(&self) -> usize {
        self.state.context
    }

    fn sample_reward(&mut self, context: usize, arm: usize) -> f32 {
        let mean = self.arm_means[context][arm];
        Normal::new(mean, 1.0)
            .expect("N(mean, 1) is always valid")
            .sample(&mut self.rng)
    }
}

fn sample_arm_means<const C: usize, const K: usize>(rng: &mut StdRng) -> [[f32; K]; C] {
    let normal = Normal::new(0.0_f32, 1.0).expect("N(0, 1) is always valid");
    let mut means = [[0.0_f32; K]; C];
    for context_row in &mut means {
        for mean in context_row.iter_mut() {
            *mean = normal.sample(rng);
        }
    }
    means
}

impl<const C: usize, const K: usize> Default for ContextualBandit<C, K> {
    fn default() -> Self {
        Self::with_config(ContextualBanditConfig::default()).expect("default config must validate")
    }
}

impl<const C: usize, const K: usize> ContextualBandit<C, K> {
    /// Reveals the context of the current state. The context the environment
    /// sampled is always in `0..C`, so this upholds the
    /// `ContextualBanditObservation` `context < C` invariant by construction.
    fn observe(&self) -> ContextualBanditObservation<C> {
        ContextualBanditObservation {
            context: self.state.context,
        }
    }
}

impl<const C: usize, const K: usize> Environment for ContextualBandit<C, K> {
    type ObservationType = ContextualBanditObservation<C>;
    type ActionType = KArmedBanditAction<K>;

    /// Reset episode state and reveal a fresh first context.
    ///
    /// The fixed per-context arm means (the problem) are sampled once at
    /// construction and **preserved** across resets; the persistent RNG is
    /// **not** re-seeded, so the revealed context and the reward realisations
    /// vary independently each episode (host-RNG seeding convention,
    /// `docs/rules.md` §8). For a reproducible problem, construct with a fixed
    /// seed.
    fn reset(&mut self) -> Result<Snapshot<ContextualBanditObservation<C>>, EnvironmentError> {
        self.guard.reset();
        self.state.context = self.rng.random_range(0..C);
        self.steps = 0;
        Ok(Snapshot::running(self.observe(), ScalarReward::default()))
    }

    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] when the episode has
    /// already ended — checked **first**, before the action is validated and
    /// before the reward draw or the next-context draw, so a rejected call
    /// advances neither the environment nor its RNG stream. Returns
    /// [`EnvironmentError::InvalidAction`] when the arm index is out of range.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<ContextualBanditObservation<C>>, EnvironmentError> {
        self.guard.check()?;
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "arm index {} out of range [0, {K})",
                action.arm(),
            )));
        }
        let context = self.state.context;
        let reward = ScalarReward(self.sample_reward(context, action.arm()));
        self.steps += 1;
        // Reveal the next context after computing reward for the current one.
        self.state.context = self.rng.random_range(0..C);
        let obs = self.observe();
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

/// Draws the arm means of the context now shown, as the k-armed bandit draws
/// its means, and the context's index as the scalar part `context`.
impl<const C: usize, const K: usize> rlevo_core::render::SceneSource for ContextualBandit<C, K> {
    fn scene(&self) -> rlevo_core::render::Scene {
        let context = self.state.context();
        let means = self.arm_means.get(context).map_or(&[][..], |row| &row[..]);
        super::k_armed::arm_scene("arm_mean", means).with_scalar(
            "context",
            f64::from(u32::try_from(context).unwrap_or(u32::MAX)),
        )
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

    #[test]
    fn default_config_validates() {
        assert!(ContextualBanditConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_max_steps() {
        let bad = ContextualBanditConfig {
            max_steps: 0,
            seed: 0,
        };
        assert!(ContextualBandit::<4, 10>::with_config(bad).is_err());
    }

    const C: usize = 4;
    const K: usize = 10;

    /// The row is one-hot at the context, for every context.
    #[test]
    fn observation_row_is_one_hot_at_the_context() {
        for ctx in 0..C {
            let obs = ContextualBanditObservation::<C>::new(ctx).expect("ctx < C");
            let mut row = Vec::new();
            obs.write_host_row(&mut row);
            assert_eq!(
                row.len(),
                ContextualBanditObservation::<C>::SHAPE
                    .iter()
                    .product::<usize>()
            );
            let expected: Vec<f32> = (0..C).map(|i| if i == ctx { 1.0 } else { 0.0 }).collect();
            assert_eq!(row, expected, "context {ctx}");
        }
    }

    /// Raw, unvalidated wire form of `ContextualBanditObservation` — the same
    /// single `context` field the derived `Serialize` emits. Used to forge the
    /// payloads an untrusted peer could send.
    #[derive(Serialize)]
    struct RawObservation {
        context: usize,
    }

    #[test]
    fn observation_new_boundaries() {
        assert!(
            ContextualBanditObservation::<4>::new(0).is_ok(),
            "0 is the lower in-range boundary for C=4"
        );
        assert!(
            ContextualBanditObservation::<4>::new(3).is_ok(),
            "C - 1 is the upper in-range boundary for C=4"
        );
        assert!(
            ContextualBanditObservation::<4>::new(4).is_err(),
            "C itself is the first out-of-range index for C=4"
        );
        assert!(
            ContextualBanditObservation::<4>::new(99).is_err(),
            "99 must be rejected rather than panicking in write_host_row"
        );
    }

    #[test]
    fn single_context_observation_works_end_to_end() {
        // C = 1: the degenerate-but-supported single-context bandit.
        let obs = ContextualBanditObservation::<1>::new(0).expect("0 < 1");
        assert_eq!(obs.context(), 0);
        assert!(
            ContextualBanditObservation::<1>::new(1).is_err(),
            "context 1 is out of range for C=1"
        );

        let mut row = Vec::new();
        obs.write_host_row(&mut row);
        assert_eq!(
            row,
            vec![1.0_f32],
            "one-hot row for C=1 is the single hot index"
        );
    }

    #[test]
    fn observation_deserialize_rejects_out_of_range_context() {
        // An out-of-range context arriving from an untrusted payload must be
        // an `Err`, not a panic in the one-hot encoder (rules.md §4). `C` is
        // the boundary case: the first index that is one past the end.
        let cfg = bincode::config::standard();
        for context in [C, 99] {
            let bytes = bincode::serde::encode_to_vec(RawObservation { context }, cfg)
                .expect("encoding the raw wire form succeeds");
            let decoded: Result<(ContextualBanditObservation<C>, usize), _> =
                bincode::serde::decode_from_slice(&bytes, cfg);
            assert!(
                decoded.is_err(),
                "deserializing context={context} into C={C} must fail validation"
            );
        }
    }

    #[test]
    fn observation_serde_round_trips_valid_context() {
        let cfg = bincode::config::standard();
        let obs = ContextualBanditObservation::<C>::new(2).expect("2 < C");
        let bytes = bincode::serde::encode_to_vec(obs, cfg).expect("encode");
        let (back, _): (ContextualBanditObservation<C>, usize) =
            bincode::serde::decode_from_slice(&bytes, cfg).expect("decode");
        assert_eq!(back, obs, "serde round-trip must preserve the observation");

        // The validating `Deserialize` must not change the wire format: the
        // bytes are exactly those of a bare `{ context }` payload.
        let raw =
            bincode::serde::encode_to_vec(RawObservation { context: 2 }, cfg).expect("encode");
        assert_eq!(bytes, raw, "wire format must stay a single `context` field");
    }

    #[test]
    fn environment_reset_yields_running_snapshot_with_zero_reward() {
        let mut env = ContextualBandit::<C, K>::with_config(ContextualBanditConfig::default())
            .expect("valid config");
        let snap = <ContextualBandit<C, K> as Environment>::reset(&mut env).expect("reset");
        assert!(!snap.status.is_done());
        assert_eq!(f32::from(snap.reward), 0.0);
        assert!(
            snap.observation.context() < C,
            "revealed context must be in range"
        );
    }

    #[test]
    fn step_observation_matches_revealed_context_after_step() {
        let mut env = ContextualBandit::<C, K>::with_config(ContextualBanditConfig::default())
            .expect("valid config");
        <ContextualBandit<C, K> as Environment>::reset(&mut env).unwrap();
        let action = KArmedBanditAction::<K>::from_index(0);
        let snap = <ContextualBandit<C, K> as Environment>::step(&mut env, action).unwrap();
        // After `step`, the observation reflects the *next* context that the
        // env has just sampled.
        assert_eq!(snap.observation.context(), env.current_context());
    }

    #[test]
    fn environment_step_truncates_at_max_steps() {
        let mut env = ContextualBandit::<C, K>::with_config(ContextualBanditConfig {
            max_steps: 3,
            seed: 1,
        })
        .expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let s1 = <ContextualBandit<C, K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s1.status.is_done());
        let s2 = <ContextualBandit<C, K> as Environment>::step(&mut env, action).unwrap();
        assert!(!s2.status.is_done());
        let s3 = <ContextualBandit<C, K> as Environment>::step(&mut env, action).unwrap();
        assert!(s3.status.is_truncated());
    }

    // ── post-terminal step guard ──────────────────────────────────────────────
    //
    // This env used to carry a `done: bool` field that `step()` wrote but
    // never read back. Nothing stopped a caller from stepping past
    // termination: `self.steps` kept incrementing, `steps >= max_steps`
    // stayed true, and every extra call sampled a *fresh random reward* and
    // returned a *new* `Terminated` snapshot instead of rejecting the call.
    // `guard: EpisodeGuard` (ADR 0044) replaces that dead field as the single
    // source of truth for episode status. `step()` calls `guard.check()?`
    // first, before validating the action or drawing the reward/next-context
    // — bandits sample from `self.rng`, so a rejected step must not consume
    // any RNG stream state. The tests below drive an episode to its end and
    // then assert the guard rejects further steps.

    /// Step budget for the guard tests: small enough to burn through quickly.
    const GUARD_MAX_STEPS: usize = 3;

    fn guard_env() -> ContextualBandit<C, K> {
        ContextualBandit::<C, K>::with_config(ContextualBanditConfig {
            max_steps: GUARD_MAX_STEPS,
            seed: 7,
        })
        .expect("valid config")
    }

    /// Resets, then steps arm 0 until the step budget truncates the episode.
    fn drive_to_end(env: &mut ContextualBandit<C, K>) -> Snapshot<ContextualBanditObservation<C>> {
        <ContextualBandit<C, K> as Environment>::reset(env).expect("reset must succeed");
        let action = KArmedBanditAction::<K>::from_index(0);
        let mut snap = <ContextualBandit<C, K> as Environment>::step(env, action)
            .expect("first step must succeed");
        while !snap.status.is_done() {
            snap = <ContextualBandit<C, K> as Environment>::step(env, action)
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

        let err = <ContextualBandit<C, K> as Environment>::step(&mut env, malformed)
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
    fn post_terminal_step_does_not_advance_the_step_counter() {
        let mut env = guard_env();
        let terminal = drive_to_end(&mut env);
        let steps_at_end = env.steps;
        let context_at_end = env.current_context();

        let _ = <ContextualBandit<C, K> as Environment>::step(
            &mut env,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        assert_eq!(
            env.steps, steps_at_end,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            env.current_context(),
            context_at_end,
            "a rejected step must not reveal a fresh context"
        );
        assert_eq!(
            env.guard.status(),
            terminal.status,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    fn rejected_step_does_not_advance_the_rng_stream() {
        // ADR 0029: the env's RNG is persistent, observable state and drives
        // both the reward draw and the context draw. A rejected step must draw
        // no randomness, so the next episode must replay identically to a
        // same-seed env that never made the illegal call.
        let mut rejected = guard_env();
        let mut untouched = guard_env();
        drive_to_end(&mut rejected);
        drive_to_end(&mut untouched);

        let _ = <ContextualBandit<C, K> as Environment>::step(
            &mut rejected,
            KArmedBanditAction::<K>::from_index(0),
        )
        .expect_err("a step after the episode ended must be rejected");

        let replay = |env: &mut ContextualBandit<C, K>| -> Vec<(f32, usize)> {
            <ContextualBandit<C, K> as Environment>::reset(env).unwrap();
            let action = KArmedBanditAction::<K>::from_index(0);
            (0..GUARD_MAX_STEPS)
                .map(|_| {
                    let snap = <ContextualBandit<C, K> as Environment>::step(env, action).unwrap();
                    (f32::from(snap.reward), snap.observation.context())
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
            <ContextualBandit<C, K> as Environment>::step(&mut env, action).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        <ContextualBandit<C, K> as Environment>::reset(&mut env).expect("reset must succeed");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );
        assert!(
            !<ContextualBandit<C, K> as Environment>::step(&mut env, action)
                .expect("reset() must re-open the environment")
                .status
                .is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    fn same_seed_produces_identical_trajectories() {
        let cfg = ContextualBanditConfig {
            max_steps: 32,
            seed: 11,
        };
        let mut a = ContextualBandit::<C, K>::with_config(cfg.clone()).expect("valid config");
        let mut b = ContextualBandit::<C, K>::with_config(cfg).expect("valid config");
        <ContextualBandit<C, K> as Environment>::reset(&mut a).unwrap();
        <ContextualBandit<C, K> as Environment>::reset(&mut b).unwrap();
        assert_eq!(a.arm_means(), b.arm_means());
        assert_eq!(a.current_context(), b.current_context());

        for step in 0..32 {
            let action = KArmedBanditAction::<K>::from_index(step % K);
            let snap_a = <ContextualBandit<C, K> as Environment>::step(&mut a, action).unwrap();
            let snap_b = <ContextualBandit<C, K> as Environment>::step(&mut b, action).unwrap();
            assert_eq!(f32::from(snap_a.reward), f32::from(snap_b.reward));
            assert_eq!(snap_a.observation.context(), snap_b.observation.context());
            assert_eq!(snap_a.status, snap_b.status);
        }
    }

    #[test]
    fn reset_keeps_stable_arm_means() {
        // The per-context arm means (the problem) are sampled once at
        // construction and preserved across resets.
        let mut env = ContextualBandit::<C, K>::with_config(ContextualBanditConfig {
            max_steps: 32,
            seed: 5,
        })
        .expect("valid config");
        let before = *env.arm_means();
        let action = KArmedBanditAction::<K>::from_index(0);
        for _ in 0..5 {
            let _ = <ContextualBandit<C, K> as Environment>::step(&mut env, action);
        }
        <ContextualBandit<C, K> as Environment>::reset(&mut env).unwrap();
        assert_eq!(before, *env.arm_means());
    }

    #[test]
    fn successive_episodes_draw_independent_rewards() {
        // The persistent RNG advances across resets, so the revealed contexts
        // and reward realisations differ between episodes on the same problem.
        let cfg = ContextualBanditConfig {
            max_steps: 100,
            seed: 5,
        };
        let mut env = ContextualBandit::<C, K>::with_config(cfg).expect("valid config");
        let action = KArmedBanditAction::<K>::from_index(0);
        let episode = |env: &mut ContextualBandit<C, K>| -> Vec<f32> {
            (0..16)
                .map(|_| {
                    f32::from(
                        <ContextualBandit<C, K> as Environment>::step(env, action)
                            .unwrap()
                            .reward,
                    )
                })
                .collect()
        };
        let episode1 = episode(&mut env);
        <ContextualBandit<C, K> as Environment>::reset(&mut env).unwrap();
        let episode2 = episode(&mut env);
        assert_ne!(
            episode1, episode2,
            "reward realisations must differ across episodes"
        );
    }

    #[test]
    fn arm_means_dimensions_match_const_generics() {
        let env = ContextualBandit::<C, K>::with_config(ContextualBanditConfig::default())
            .expect("valid config");
        assert_eq!(env.arm_means().len(), C);
        for row in env.arm_means() {
            assert_eq!(row.len(), K);
        }
    }

    #[test]
    fn fromstr_simple_number_sets_max_steps() {
        let c: ContextualBanditConfig = "300".parse().unwrap();
        assert_eq!(c.max_steps, 300);
        assert_eq!(c.seed, 42);
    }

    #[test]
    fn fromstr_two_keys() {
        let c: ContextualBanditConfig = "max_steps=50,seed=3".parse().unwrap();
        assert_eq!(c.max_steps, 50);
        assert_eq!(c.seed, 3);
    }

    #[test]
    fn fromstr_unknown_key_errors() {
        let err: String = "wrong=1".parse::<ContextualBanditConfig>().unwrap_err();
        assert!(err.contains("unknown key `wrong`"), "{err}");
    }

    #[test]
    fn fromstr_refuses_a_field_given_twice() {
        for s in ["max_steps=1,max_steps=2", "seed=1,seed=2"] {
            let err: String = s.parse::<ContextualBanditConfig>().unwrap_err();
            assert!(err.contains("given twice"), "{s:?} gave {err}");
        }
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Primitive, Scene, SceneSource};

    use super::ContextualBandit;
    use crate::classic::bandit::KArmedBanditAction;

    fn scalar(scene: &Scene, name: &str) -> Vec<f64> {
        match scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p) {
            Some(Primitive::Scalar { values, .. }) => values.clone(),
            other => panic!("{name}: {other:?}"),
        }
    }

    /// The bars are the means of the context shown, and the context is its
    /// own scalar part; when the context changes, so do the bars.
    #[test]
    fn the_bars_follow_the_context() {
        let mut env: ContextualBandit<4, 3> = ContextualBandit::with_seed(11);
        env.reset().expect("reset");
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..40 {
            let scene = env.scene();
            let context = env.state.context();
            seen.insert(context);
            let row: Vec<f64> = env.arm_means[context]
                .iter()
                .map(|&m| f64::from(m))
                .collect();
            assert_eq!(scalar(&scene, "arm_mean"), row);
            assert_eq!(
                scalar(&scene, "context"),
                [f64::from(u8::try_from(context).expect("small"))]
            );
            let snap = env
                .step(KArmedBanditAction::new(0).expect("arm"))
                .expect("step");
            if snap.status.is_done() {
                break;
            }
        }
        assert!(seen.len() > 1, "the context changed: {seen:?}");
    }
}
