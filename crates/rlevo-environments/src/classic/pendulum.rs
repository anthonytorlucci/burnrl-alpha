//! Pendulum-v1 environment.
//!
//! Swing an under-actuated pendulum to the upright position and keep it
//! there. The episode never terminates intrinsically — compose with
//! [`crate::wrappers::TimeLimit::new(env, 200)`] for the standard 200-step
//! limit. Equations of motion match the Gymnasium `Pendulum-v1` reference
//! implementation exactly.
//!
//! ## Physical model
//!
//! A rigid pendulum of mass `$m$` ([`PendulumConfig::m`]) and length `$l$`
//! ([`PendulumConfig::l`]) swings about a fixed frictionless pivot under gravity
//! `$g$` ([`PendulumConfig::g`]). The angle `$\theta$` is measured from the
//! **upward** vertical, so `$\theta = 0$` is upright (the unstable equilibrium
//! to balance at) and `$\theta = \pm\pi$` hangs straight down. A continuous
//! torque `$u \in [-u_\text{max}, u_\text{max}]$` is applied at the pivot, with
//! `$u_\text{max} = 2$` fixed, as in Gymnasium. The state is the 2-vector
//!
//! ```math
//! \mathbf{s} = \left(\theta,\; \frac{d\theta}{dt}\right).
//! ```
//!
//! ## Equations of motion
//!
//! Modelling the pendulum as a point mass on a massless rod, the angular
//! acceleration is
//!
//! ```math
//! \frac{d^2\theta}{dt^2} = \frac{3 g}{2 l}\sin\theta + \frac{3}{m l^2}\,u,
//! ```
//!
//! where `$u$` is the applied torque. The `$\tfrac{3}{m l^2}$` factor is the
//! reciprocal of the rod's moment of inertia about the pivot,
//! `$I = \tfrac{1}{3} m l^2$`, and the gravitational term carries the matching
//! `$\tfrac{3}{2}$`. This is evaluated each step in `Pendulum::step_dynamics`.
//!
//! ## Discrete-time integration
//!
//! The dynamics are advanced by one fixed step `$\Delta t$`
//! ([`PendulumConfig::dt`]) with **semi-implicit** (symplectic) Euler — the
//! angular velocity is updated first and then drives the angle update:
//!
//! ```math
//! \begin{aligned}
//! \frac{d\theta}{dt}\bigg|_{t+1}
//!   &= \operatorname{clip}\!\left(
//!        \frac{d\theta}{dt}\bigg|_t + \Delta t\,\frac{d^2\theta}{dt^2}\bigg|_t,\;
//!        -\omega_\text{max},\; \omega_\text{max}\right), \\[4pt]
//! \theta_{t+1} &= \theta_t + \Delta t\,\frac{d\theta}{dt}\bigg|_{t+1},
//! \end{aligned}
//! ```
//!
//! with the angular velocity clamped to `$\omega_\text{max}$`
//! ([`PendulumConfig::max_speed`]). The stored angle is wrapped to `$(-\pi, \pi]$`
//! via [`angle_normalize`]; this is observationally inert because the
//! observation `$(\cos\theta, \sin\theta, \tfrac{d\theta}{dt})$` and the cost
//! below depend on `$\theta$` only through periodic functions.
//!
//! ## Reward
//!
//! Each step yields `$\text{reward} = -\text{cost}$` with
//!
//! ```math
//! \text{cost} = \big(\operatorname{wrap}(\theta)\big)^2
//!   + 0.1\left(\frac{d\theta}{dt}\right)^{\!2} + 0.001\, u^2,
//! ```
//!
//! where `$\operatorname{wrap}(\theta) \in (-\pi, \pi]$` is [`angle_normalize`].
//! The cost penalises deviation from upright, angular speed, and torque effort.
//! The minimum per-step reward is `$-(\pi^2 + 0.1\,\omega_\text{max}^2 + 0.001\,u_\text{max}^2) \approx -16.27$`
//! (hanging down, max speed, max torque); the maximum is `$0$` (perfectly
//! upright, stationary, no torque).
//!
//! ## Invalid actions
//!
//! [`Pendulum::step`](Environment::step) returns
//! [`EnvironmentError::InvalidAction`] for a torque that is non-finite or
//! outside `$[-u_\text{max}, u_\text{max}]$`, and leaves the environment as it
//! was. Gymnasium clips such a torque and carries on; here the range belongs
//! to [`PendulumAction`] alone, and a `NaN` torque, which no clip removes,
//! cannot reach the state.
//!
//! ## References
//!
//! - Gymnasium `Pendulum-v1` — source of the `$\tfrac{3}{ml^2}$` / `$\tfrac{3g}{2l}$`
//!   point-mass-on-rod formulation and the quadratic cost.
//!
//! ## Quick start
//!
//! ```no_run,ignore
//! use rlevo_environments::classic::{Pendulum, PendulumConfig, PendulumAction};
//! use rlevo_environments::wrappers::TimeLimit;
//! use rlevo_core::environment::Environment;
//!
//! let env = Pendulum::with_config(PendulumConfig::default()).expect("valid config");
//! let mut timed = TimeLimit::new(env, 200);
//! let mut snap = timed.reset().unwrap();
//! while !snap.status.is_done() {
//!     snap = timed.step(PendulumAction::new(1.0).unwrap()).unwrap();
//! }
//! ```
use std::fmt;

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Uniform};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::{
    action::{BoundedAction, ContinuousAction, InvalidActionError},
    base::{Action, HostRow, Observation},
    config::{self, ConfigError, Validate},
    environment::{Environment, EnvironmentError, Snapshot},
    reward::ScalarReward,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`Pendulum`].
///
/// All defaults match Gymnasium `Pendulum-v1`. Override individual fields with
/// struct update syntax or construct the whole struct directly.
///
/// The torque range is not configurable: it is `[-2, 2]`, the range of
/// [`PendulumAction`].
///
/// # Examples
///
/// ```
/// use rlevo_environments::classic::pendulum::PendulumConfig;
///
/// let cfg = PendulumConfig { g: 9.81, seed: 42, ..PendulumConfig::default() };
/// assert!((cfg.g - 9.81).abs() < 1e-5);
/// assert_eq!(cfg.seed, 42);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PendulumConfig {
    /// Maximum angular velocity (rad/s). Default: `8.0`.
    pub max_speed: f32,
    /// Integration time step (s). Default: `0.05`.
    pub dt: f32,
    /// Gravitational acceleration (`$\text{m/s}^2$`). Default: `10.0` (Gymnasium default).
    pub g: f32,
    /// Pendulum mass (kg). Default: `1.0`.
    pub m: f32,
    /// Pendulum length (m). Default: `1.0`.
    pub l: f32,
    /// RNG seed; `reset()` re-seeds from this value. Default: `0`.
    pub seed: u64,
}

impl Default for PendulumConfig {
    fn default() -> Self {
        Self {
            max_speed: 8.0,
            dt: 0.05,
            g: 10.0,
            m: 1.0,
            l: 1.0,
            seed: 0,
        }
    }
}

impl Validate for PendulumConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "PendulumConfig";
        config::positive(C, "max_speed", f64::from(self.max_speed))?;
        config::positive(C, "dt", f64::from(self.dt))?;
        config::positive(C, "m", f64::from(self.m))?;
        config::positive(C, "l", f64::from(self.l))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Action (newtype with invariant — spec B2)
// ---------------------------------------------------------------------------

/// Largest torque magnitude (`$\text{N}\cdot\text{m}$`) a [`PendulumAction`] may carry.
const MAX_TORQUE: f32 = 2.0;

/// Continuous torque action for [`Pendulum`].
///
/// A valid torque is finite and within `[-2, 2]`. [`PendulumAction::new`]
/// checks that; [`ContinuousAction::from_slice`] does not, so
/// [`Pendulum::step`](Environment::step) checks it again and rejects an
/// invalid action.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PendulumAction(f32);

impl PendulumAction {
    /// Construct, returning an error if `torque` is outside `[-2, 2]` or non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `torque` is non-finite or its magnitude
    /// exceeds `2.0`.
    pub fn new(torque: f32) -> Result<Self, InvalidActionError> {
        if torque.is_finite() && torque.abs() <= MAX_TORQUE {
            Ok(Self(torque))
        } else {
            Err(InvalidActionError {
                message: format!("torque {torque} outside [-2.0, 2.0] or non-finite"),
            })
        }
    }

    /// The raw torque value.
    #[must_use]
    pub fn torque(&self) -> f32 {
        self.0
    }

    fn unchecked(v: f32) -> Self {
        Self(v)
    }
}

impl Action for PendulumAction {
    fn is_valid(&self) -> bool {
        self.0.is_finite() && self.0.abs() <= MAX_TORQUE
    }
}

impl ContinuousAction for PendulumAction {
    const COMPONENTS: usize = 1;

    fn as_slice(&self) -> &[f32] {
        std::slice::from_ref(&self.0)
    }

    /// Constructs a [`PendulumAction`] from a one-element slice.
    ///
    /// The value is not checked: the result may fail
    /// [`is_valid`](Action::is_valid), and [`Pendulum::step`](Environment::step)
    /// rejects it if it does.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != 1`.
    fn from_slice(values: &[f32]) -> Self {
        assert_eq!(values.len(), 1, "PendulumAction expects a 1-element slice");
        Self::unchecked(values[0])
    }
}

impl BoundedAction for PendulumAction {
    fn low() -> &'static [f32] {
        &[-MAX_TORQUE]
    }

    fn high() -> &'static [f32] {
        &[MAX_TORQUE]
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Internal state of the [`Pendulum`] (angles in radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendulumState {
    /// Angle (rad); 0 = upright, `$\pm\pi$` = hanging down.
    pub theta: f32,
    /// Angular velocity (rad/s).
    pub theta_dot: f32,
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

/// Observation returned by [`Pendulum`] at each step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PendulumObservation {
    /// Cosine of the pole angle.
    pub cos_theta: f32,
    /// Sine of the pole angle.
    pub sin_theta: f32,
    /// Angular velocity (rad/s).
    pub theta_dot: f32,
}

impl PendulumObservation {
    /// Flatten to a `[f32; 3]` array.
    #[must_use]
    pub fn to_array(&self) -> [f32; 3] {
        [self.cos_theta, self.sin_theta, self.theta_dot]
    }
}

impl Observation for PendulumObservation {
    const SHAPE: &'static [usize] = &[3];
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Map angle to `$(-\pi, \pi]$`.
///
/// Uses `rem_euclid` to handle negative inputs correctly.
#[inline]
#[must_use]
pub fn angle_normalize(x: f32) -> f32 {
    (x + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI) - std::f32::consts::PI
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Pendulum-v1: swing up and balance a pendulum.
///
/// Never terminates — use [`crate::wrappers::TimeLimit`] to cap episodes.
#[derive(Debug)]
pub struct Pendulum {
    state: PendulumState,
    config: PendulumConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the episode ended — **inert in practice**,
    /// because Pendulum has no terminal condition: every `step` emits `Running`,
    /// so the guard never closes and never rejects anything. It is carried
    /// anyway so the classic-control family is uniform (ADR 0044), and so that
    /// a future termination rule (an upright-and-settled success criterion, say)
    /// cannot silently reintroduce the post-terminal resurrection bug: whoever
    /// adds a `terminated` branch gets the rejection for free from the existing
    /// `check()`/`record()` pair rather than having to remember it.
    ///
    /// Episode capping lives in [`TimeLimit`](crate::wrappers::TimeLimit), which
    /// carries its own guard; this one does not observe the wrapper's truncation.
    guard: EpisodeGuard,
}

impl Pendulum {
    /// Construct with an explicit config.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `max_speed`, `dt`, mass, or length).
    pub fn with_config(config: PendulumConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        Ok(Self {
            state: PendulumState {
                theta: 0.0,
                theta_dot: 0.0,
            },
            config,
            rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        })
    }

    /// Re-seed the persistent RNG to `seed`, then [`reset`](Environment::reset).
    ///
    /// Ordinary [`reset`](Environment::reset) advances the persistent stream so
    /// successive episodes differ; use this when you need a *specific* episode
    /// to reproduce bit-for-bit (e.g. replaying a failure). Run-level
    /// reproducibility is already guaranteed by the construction seed.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<PendulumObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    fn sample_init_state(&mut self) -> PendulumState {
        let theta = Uniform::new_inclusive(-std::f32::consts::PI, std::f32::consts::PI)
            .unwrap()
            .sample(&mut self.rng);
        let theta_dot = Uniform::new_inclusive(-1.0_f32, 1.0_f32)
            .unwrap()
            .sample(&mut self.rng);
        PendulumState { theta, theta_dot }
    }

    /// One step of the dynamics for a torque `u` that is already known to be
    /// valid: nothing here clips it.
    fn step_dynamics(state: PendulumState, u: f32, cfg: &PendulumConfig) -> (PendulumState, f32) {
        let theta_ddot =
            (3.0 * cfg.g / (2.0 * cfg.l)) * state.theta.sin() + (3.0 / (cfg.m * cfg.l * cfg.l)) * u;

        let new_theta_dot =
            (state.theta_dot + theta_ddot * cfg.dt).clamp(-cfg.max_speed, cfg.max_speed);
        let new_theta = angle_normalize(state.theta + new_theta_dot * cfg.dt);

        let cost = angle_normalize(state.theta).powi(2)
            + 0.1 * state.theta_dot.powi(2)
            + 0.001 * u.powi(2);
        let reward = -cost;

        (
            PendulumState {
                theta: new_theta,
                theta_dot: new_theta_dot,
            },
            reward,
        )
    }
}

impl fmt::Display for Pendulum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Pendulum(step={}, θ={:.3}°, θ̇={:.3})",
            self.steps,
            self.state.theta.to_degrees(),
            self.state.theta_dot,
        )
    }
}

impl Default for Pendulum {
    fn default() -> Self {
        Self::with_config(PendulumConfig::default()).expect("default config must validate")
    }
}

impl Pendulum {
    /// Projects the current state to the 3-D `$[\cos\theta, \sin\theta, \dot\theta]$` observation,
    /// a pure function of the state.
    fn observe(&self) -> PendulumObservation {
        pendulum_observation(self.state)
    }
}

/// Builds the 3-D Pendulum observation `$[\cos\theta, \sin\theta, \dot\theta]$` from a state.
fn pendulum_observation(state: PendulumState) -> PendulumObservation {
    PendulumObservation {
        cos_theta: state.theta.cos(),
        sin_theta: state.theta.sin(),
        theta_dot: state.theta_dot,
    }
}

impl Environment for Pendulum {
    type ObservationType = PendulumObservation;
    type ActionType = PendulumAction;

    /// Resets the environment to a random initial state and returns the first snapshot.
    ///
    /// The initial angle and angular velocity are drawn from the environment's
    /// persistent RNG. The stream **advances** across resets, so successive
    /// episodes see independent initial states. For deterministic replay of a
    /// specific initial state, use [`Pendulum::reset_with_seed`].
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<PendulumObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = self.sample_init_state();
        self.steps = 0;
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    /// Advances the simulation by one time step and returns the resulting snapshot.
    ///
    /// Integrates the equations of motion with semi-implicit (symplectic)
    /// Euler and clamps angular velocity to `[-max_speed, max_speed]`. The
    /// episode never terminates; the snapshot is always `Running`.
    ///
    /// # Errors
    ///
    /// - [`EnvironmentError::InvalidAction`] if the torque is non-finite or
    ///   outside `[-2, 2]`, which only an action built with
    ///   [`ContinuousAction::from_slice`] can be. The environment is left as
    ///   it was.
    /// - [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already
    ///   ended — unreachable today, since Pendulum has no terminal condition
    ///   and the [`EpisodeGuard`] therefore never closes. The variant is
    ///   documented because it is the family-wide contract a future
    ///   termination rule would activate without touching this signature.
    fn step(
        &mut self,
        action: PendulumAction,
    ) -> Result<Snapshot<PendulumObservation>, EnvironmentError> {
        // Guard first: before the integration step and before `steps` advances.
        // Pendulum's dynamics draw no randomness, but `reset` does, so keeping
        // the check ahead of every mutation is what makes a rejected call a true
        // no-op on both the state and the RNG stream (ADR 0029).
        self.guard.check()?;

        // The range is the action type's alone. `from_slice` checks nothing, and
        // a `NaN` torque would pass through any clamp into the state for good,
        // so an invalid action stops here, before anything changes.
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "Pendulum torque must be finite and in [-{MAX_TORQUE}, {MAX_TORQUE}], got {}",
                action.torque()
            )));
        }

        let (next_state, reward_f) = Self::step_dynamics(self.state, action.torque(), &self.config);
        self.state = next_state;
        self.steps += 1;

        // Single exit: the only status Pendulum can emit is `Running`, so the
        // guard stays open — recording it regardless keeps the guard and the
        // emitted snapshot in agreement no matter what branches appear later.
        let snapshot = Snapshot::running(self.observe(), ScalarReward(reward_f));

        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

// ---------------------------------------------------------------------------
// Host rows
// ---------------------------------------------------------------------------

impl HostRow for PendulumObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.to_array());
    }
}

/// Draws the pole from its hinge at the origin, `+y` up: upright at
/// `theta = 0`, leaning right for `theta > 0`.
impl rlevo_core::render::SceneSource for Pendulum {
    fn scene(&self) -> rlevo_core::render::Scene {
        use rlevo_core::render::{Point2, Rect, Scene};
        let l = self.config.l;
        let theta = self.state.theta;
        let hinge = Point2::new(0.0, 0.0);
        let tip = Point2::new(l * theta.sin(), l * theta.cos());
        let m = l + 0.2;
        Scene::new()
            .with_line_strips("pole", [[hinge, tip]])
            .with_points("hinge", [hinge])
            .with_bounds(Rect::new(Point2::new(-m, -m), Point2::new(m, m)))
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

    //! Unit tests for [`Pendulum`] covering observation shape, action validation,
    //! reward at boundary states, `angle_normalize` correctness, non-termination,
    //! and determinism.

    use super::*;

    fn default_env() -> Pendulum {
        Pendulum::with_config(PendulumConfig::default()).expect("valid config")
    }

    #[test]
    fn default_config_validates() {
        assert!(PendulumConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_non_positive_dt() {
        let bad = PendulumConfig {
            dt: 0.0,
            ..Default::default()
        };
        assert!(Pendulum::with_config(bad).is_err());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(PendulumObservation::SHAPE, &[3]);
    }

    #[test]
    fn action_validation() {
        assert!(PendulumAction::new(2.0).is_ok());
        assert!(PendulumAction::new(-2.0).is_ok());
        assert!(PendulumAction::new(2.1).is_err());
        assert!(PendulumAction::new(f32::INFINITY).is_err());
    }

    #[test]
    fn upright_zero_reward() {
        let state = PendulumState {
            theta: 0.0,
            theta_dot: 0.0,
        };
        let cfg = PendulumConfig::default();
        let (_, reward) = Pendulum::step_dynamics(state, 0.0, &cfg);
        assert!((reward - 0.0).abs() < 1e-6, "reward={reward}");
    }

    #[test]
    fn worst_case_reward_approx_minus_16() {
        let cfg = PendulumConfig::default();
        let state = PendulumState {
            theta: std::f32::consts::PI,
            theta_dot: cfg.max_speed,
        };
        let (_, reward) = Pendulum::step_dynamics(state, MAX_TORQUE, &cfg);
        assert!(reward < -15.0, "expected ≈ -16.27, got {reward}");
    }

    #[test]
    // Justified: standard pendulum state names mirror the reference equations.
    #[allow(clippy::similar_names)]
    fn angle_normalize_examples() {
        let pi = std::f32::consts::PI;
        // `$3\pi$` and `$-3\pi$` are both `$\equiv \pi \pmod{2\pi}$`. The formula maps them to
        // `$-\pi$` (same angle).
        let n3pi = angle_normalize(3.0 * pi);
        assert!(
            n3pi.abs() - pi < 1e-4,
            "angle_normalize(3π)={n3pi} should be ±π"
        );
        let nm3pi = angle_normalize(-3.0 * pi);
        assert!(
            nm3pi.abs() - pi < 1e-4,
            "angle_normalize(-3π)={nm3pi} should be ±π"
        );
        // `$2\pi \to 0$`; `$-2\pi \to 0$`
        assert!(angle_normalize(2.0 * pi).abs() < 1e-4);
        assert!(angle_normalize(0.0).abs() < 1e-4);
        // Result always in `$(-\pi, \pi]$`
        for x in [-5.0_f32, -pi, -0.5, 0.0, 0.5, pi, 5.0, 7.0] {
            let n = angle_normalize(x);
            assert!(
                n >= -pi - 1e-4 && n <= pi + 1e-4,
                "normalize({x}) = {n} out of range"
            );
        }
    }

    #[test]
    fn never_terminates() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        env.reset().unwrap();
        let action = PendulumAction::new(1.0).unwrap();
        for _ in 0..500 {
            let snap = env.step(action).unwrap();
            assert!(!snap.status.is_terminated(), "should never terminate");
            assert_eq!(snap.status, EpisodeStatus::Running);
        }
    }

    #[test]
    /// Pendulum has no terminal condition, so the shared
    /// `assert_rejects_post_terminal_step` conformance helper is inapplicable here —
    /// there is no way to drive the env to a done snapshot without faking one. What
    /// *is* checkable is the guard's other half: it must stay open forever, so
    /// stepping never starts failing and the episode is never silently cut short.
    /// If a termination rule is ever added, this test flips to the conformance
    /// helper and the guard begins doing real work with no other change.
    fn test_pendulum_guard_stays_running() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        env.reset().expect("reset must succeed");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "a reset episode must start Running"
        );

        let action = PendulumAction::new(1.0).expect("torque within [-2, 2]");
        for i in 0..1_000 {
            let snap = env
                .step(action)
                .unwrap_or_else(|e| panic!("step {i} must succeed; Pendulum never ends: {e:?}"));
            assert_eq!(
                snap.status,
                EpisodeStatus::Running,
                "snapshot at step {i} must be Running"
            );
            assert_eq!(
                env.guard.status(),
                EpisodeStatus::Running,
                "the guard must agree with the snapshot at step {i}"
            );
        }

        env.reset()
            .expect("reset must succeed on a still-running episode");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must leave the guard open"
        );
        assert!(
            env.step(action).is_ok(),
            "stepping after reset must still succeed"
        );
    }

    /// `from_slice` checks nothing, so `step` is where an invalid torque
    /// stops. Each of these poisoned or mis-scaled the step before.
    #[test]
    fn step_rejects_an_invalid_torque() {
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.000_000_2,
            -2.000_000_2,
            1e30,
        ] {
            let mut env = default_env();
            env.reset().unwrap();
            let action = PendulumAction::from_slice(&[bad]);
            assert!(!action.is_valid(), "{bad} must not be a valid torque");
            match env.step(action) {
                Err(EnvironmentError::InvalidAction(message)) => {
                    assert!(message.contains("Pendulum"), "{message}");
                }
                other => panic!("torque {bad}: expected InvalidAction, got {other:?}"),
            }
        }
    }

    /// The bounds `BoundedAction` reports are themselves valid actions, so an
    /// agent that scales its output to `low()..=high()` is never rejected.
    #[test]
    fn step_accepts_the_reported_bounds() {
        for bound in [PendulumAction::low(), PendulumAction::high()] {
            let mut env = default_env();
            env.reset().unwrap();
            let snap = env
                .step(PendulumAction::from_slice(bound))
                .expect("a bound is a valid torque");
            assert!(snap.reward.value().is_finite());
        }
    }

    /// A rejected step changes nothing: the step after it is the step a twin
    /// that never saw the bad action takes, and so is the reset after that,
    /// which draws from the RNG stream.
    #[test]
    fn a_rejected_step_leaves_the_environment_untouched() {
        let mut env = default_env();
        let mut twin = default_env();
        env.reset().unwrap();
        twin.reset().unwrap();
        let action = PendulumAction::new(0.5).unwrap();
        env.step(action).unwrap();
        twin.step(action).unwrap();

        assert!(env.step(PendulumAction::from_slice(&[f32::NAN])).is_err());
        assert_eq!(env.state, twin.state);
        assert_eq!(env.steps, twin.steps);

        let after = env.step(action).unwrap();
        let expected = twin.step(action).unwrap();
        assert_eq!(after.observation, expected.observation);
        assert_eq!(after.reward.value(), expected.reward.value());
        assert_eq!(
            env.reset().unwrap().observation,
            twin.reset().unwrap().observation
        );
    }

    #[test]
    fn determinism() {
        let mut a = Pendulum::with_config(PendulumConfig {
            seed: 11,
            ..Default::default()
        })
        .expect("valid config");
        let mut b = Pendulum::with_config(PendulumConfig {
            seed: 11,
            ..Default::default()
        })
        .expect("valid config");
        a.reset().unwrap();
        b.reset().unwrap();
        let action = PendulumAction::unchecked(0.5);
        for _ in 0..10 {
            let sa = a.step(action).unwrap();
            let sb = b.step(action).unwrap();
            assert_eq!(sa.observation.to_array(), sb.observation.to_array());
        }
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (reset draws the initial
        // angle and angular velocity), so back-to-back resets must sample
        // independent initial states.
        let mut env = default_env();
        let first = env.reset().unwrap().observation.to_array();
        let second = env.reset().unwrap().observation.to_array();
        assert_ne!(
            first, second,
            "successive resets must draw independent initial states"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = default_env();
        let a = env.reset_with_seed(999).unwrap().observation.to_array();
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation.to_array();
        assert_eq!(
            a, b,
            "reset_with_seed must reproduce the same initial state"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, SceneSource};

    use super::{Pendulum, PendulumConfig};

    fn tip(env: &Pendulum) -> Point2 {
        match env
            .scene()
            .parts()
            .find(|(n, _)| *n == "pole")
            .map(|(_, p)| p)
        {
            Some(Primitive::LineStrips { strips, .. }) => strips[0][1],
            other => panic!("pole: {other:?}"),
        }
    }

    /// Upright, the tip is straight above the hinge; at a quarter turn
    /// clockwise it is to the right.
    #[test]
    fn the_tip_is_above_the_hinge_when_upright() {
        let mut env = Pendulum::with_config(PendulumConfig::default()).expect("valid config");
        env.reset().expect("reset");
        env.state.theta = 0.0;
        let t = tip(&env);
        assert!(
            t.x.abs() < 1e-6 && (t.y - env.config.l).abs() < 1e-6,
            "{t:?}"
        );
        env.state.theta = std::f32::consts::FRAC_PI_2;
        let t = tip(&env);
        assert!(
            (t.x - env.config.l).abs() < 1e-5 && t.y.abs() < 1e-5,
            "{t:?}"
        );
    }
}
