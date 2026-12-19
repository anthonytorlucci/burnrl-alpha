//! MountainCarContinuous-v0 environment.
//!
//! Continuous-action variant of [`crate::classic::mountain_car::MountainCar`].
//! The agent applies a scalar force in `[-1, 1]` at each step; it must swing
//! left to build momentum before cresting the right hill. The valley/momentum
//! problem originates with Moore (1990) and Sutton & Barto §10.1, but both
//! describe only the classic discrete-action task; the continuous-force
//! control scheme is a later Gymnasium/OpenAI Gym addition, and it is that
//! Gymnasium `MountainCarContinuous-v0` reference implementation the update
//! rule below matches exactly.
//!
//! ## Physical model
//!
//! The car moves along a one-dimensional track whose height profile is the
//! sinusoidal hill `$y(x) = \sin(3x)$`, with the position `$x$` confined to
//! `$[x_{\min}, x_{\max}] = [-1.2,\, 0.6]$` (the position bounds
//! [`MountainCarContinuousConfig::pos_bounds`]). The goal flag is at
//! `$x_\text{goal} = 0.45$`. The state is the 2-vector
//!
//! ```math
//! \mathbf{s} = \left(x,\; \frac{dx}{dt}\right),
//! ```
//!
//! the car's position and velocity. Unlike the discrete variant, the agent
//! supplies a **continuous** force `$a \in [-1, 1]$` (a fixed range, as in
//! Gymnasium, and the range of [`MountainCarContinuousAction`]) scaled by a
//! power coefficient `$P$` ([`MountainCarContinuousConfig::power`]).
//!
//! ## Equations of motion
//!
//! This is a discrete-time map (no sub-step integrator). Writing the velocity at
//! step `$t$` as `$v_t = \tfrac{dx}{dt}\big|_t$` and the gravity coefficient as
//! `$g = 0.0025$` (fixed, as in Gymnasium), each step updates velocity then
//! position:
//!
//! ```math
//! \begin{aligned}
//! v_{t+1} &= \operatorname{clip}\!\Big(
//!            v_t + P\,a - g\cos(3 x_t),\;
//!            -v_{\max},\; v_{\max} \Big), \\[4pt]
//! x_{t+1} &= \operatorname{clip}\!\big( x_t + v_{t+1},\; x_{\min},\; x_{\max} \big).
//! \end{aligned}
//! ```
//!
//! The `$-g\cos(3 x_t)$` term is the gravitational pull along the track (the
//! hill slope is `$\tfrac{dy}{dx} = 3\cos(3x)$`, with the factor of `$3$`
//! absorbed into `$g$`). The speed is capped at `$v_{\max} = 0.07$`
//! ([`MountainCarContinuousConfig::max_speed`]). The left wall at `$x_{\min}$`
//! is fully inelastic: if the position update clamps against it, the velocity is
//! reset to `$0$`. These are evaluated each step in
//! `MountainCarContinuous::apply_physics`.
//!
//! ## Reward and termination
//!
//! An episode **terminates** when `$x \ge x_\text{goal}$` **and**
//! `$v \ge v_\text{goal}$` ([`MountainCarContinuousConfig::goal_velocity`],
//! default `$0$`). The reward shapes a quadratic control cost against a large
//! goal bonus:
//!
//! ```math
//! \text{reward} = -0.1\, a^2 + 100 \cdot \big[\, x \ge x_\text{goal} \;\wedge\; v \ge v_\text{goal} \,\big],
//! ```
//!
//! where `$[\cdot]$` is the Iverson bracket (`$1$` if the goal condition holds,
//! else `$0$`) and `$a$` is the action. So a non-terminal step scores
//! `$-0.1\,a^2 \in [-0.1, 0]$` and the
//! terminal step adds `$+100$`. A zero-force policy scores `$0$` every step; the
//! agent must accept temporary control cost to earn the goal bonus. The two
//! components are also exposed by the keys [`REWARD_CTRL`] and [`REWARD_GOAL`].
//!
//! Termination ends the episode: a further [`Environment::step`] returns
//! [`EnvironmentError::StepAfterEpisodeEnd`] rather than paying the `$+100$`
//! bonus a second time — call [`Environment::reset`] first.
//!
//! ## Invalid actions
//!
//! [`Environment::step`] returns [`EnvironmentError::InvalidAction`] for a
//! force that is non-finite or outside `$[-1, 1]$`, and leaves the environment
//! as it was. Gymnasium clips such a force for the physics and charges the
//! control cost on the unclipped value; here the range belongs to
//! [`MountainCarContinuousAction`] alone, so the force that moves the car is
//! the force that is charged, and a `NaN` force, which no clip removes, cannot
//! reach the state.
//!
//! ## Step limit
//!
//! This environment has **no intrinsic episode limit**. The standard
//! Gymnasium cap of 999 steps should be added externally:
//!
//! ```no_run,ignore
//! use rlevo_environments::{classic::mountain_car_continuous::MountainCarContinuous, wrappers::TimeLimit};
//!
//! let env = TimeLimit::new(MountainCarContinuous::default(), 999);
//! ```
//!
//! ## Quick start
//!
//! ```rust
//! use rlevo_core::environment::Environment;
//! use rlevo_environments::classic::mountain_car_continuous::{
//!     MountainCarContinuous, MountainCarContinuousAction,
//! };
//!
//! let mut env = MountainCarContinuous::default();
//! let _snap = env.reset().unwrap();
//! let action = MountainCarContinuousAction::new(0.5).unwrap();
//! let snap = env.step(action).unwrap();
//! println!("{snap:?}");
//! ```
use std::fmt;

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Uniform};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::{
    action::{BoundedAction, ContinuousAction, InvalidActionError},
    base::{Action, HostRow, Observation},
    bounds::Bounds,
    config::{self, ConfigError, Validate},
    environment::{Environment, EnvironmentError, Snapshot},
    reward::ScalarReward,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Named reward-component keys (spec A4)
// ---------------------------------------------------------------------------

/// Named component key for the per-step control cost (`$-0.1 \cdot \text{force}^2$`).
pub const REWARD_CTRL: &str = "ctrl";
/// Named component key for the goal-reaching bonus (`+100`).
pub const REWARD_GOAL: &str = "goal";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`MountainCarContinuous`].
///
/// All fields are public so they can be set with struct-update syntax.
/// Use `MountainCarContinuousConfig::default()` for Gymnasium-compatible
/// defaults.
///
/// # Examples
///
/// ```
/// use rlevo_environments::classic::mountain_car_continuous::MountainCarContinuousConfig;
///
/// let cfg = MountainCarContinuousConfig { seed: 42, ..MountainCarContinuousConfig::default() };
/// assert_eq!(cfg.seed, 42);
/// assert!((cfg.power - 0.0015).abs() < 1e-7);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MountainCarContinuousConfig {
    /// Power multiplier applied to the force. Default: `0.0015`.
    pub power: f32,
    /// Goal position (m). Default: `0.45`.
    pub goal_position: f32,
    /// Minimum velocity at goal for termination. Default: `0.0`.
    pub goal_velocity: f32,
    /// Inclusive position bounds `[min, max]` (m). Default: `[-1.2, 0.6]`.
    pub pos_bounds: Bounds,
    /// Maximum absolute velocity (m/s). Default: `0.07`.
    pub max_speed: f32,
    /// RNG seed; `reset()` re-seeds from this value. Default: `0`.
    pub seed: u64,
}

impl Default for MountainCarContinuousConfig {
    fn default() -> Self {
        Self {
            power: 0.0015,
            goal_position: 0.45,
            goal_velocity: 0.0,
            pos_bounds: Bounds::new(-1.2, 0.6),
            max_speed: 0.07,
            seed: 0,
        }
    }
}

impl Validate for MountainCarContinuousConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "MountainCarContinuousConfig";
        config::in_range(
            C,
            "goal_position",
            f64::from(self.pos_bounds.lo()),
            f64::from(self.pos_bounds.hi()),
            f64::from(self.goal_position),
        )?;
        config::positive(C, "max_speed", f64::from(self.max_speed))?;
        config::positive(C, "power", f64::from(self.power))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Action (newtype with invariant — spec B2)
// ---------------------------------------------------------------------------

/// Largest force magnitude a [`MountainCarContinuousAction`] may carry.
const MAX_FORCE: f32 = 1.0;

/// Continuous action for [`MountainCarContinuous`].
///
/// A valid force is finite and within `[-1, 1]`.
/// [`MountainCarContinuousAction::new`] checks that;
/// [`ContinuousAction::from_slice`] does not, so
/// [`MountainCarContinuous::step`](Environment::step) checks it again and
/// rejects an invalid action.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MountainCarContinuousAction(f32);

impl MountainCarContinuousAction {
    /// Constructs an action, returning an error if `force` is out of range or non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `force` is outside `[-1.0, 1.0]` or is
    /// `NaN` / infinite.
    pub fn new(force: f32) -> Result<Self, InvalidActionError> {
        if force.is_finite() && force.abs() <= MAX_FORCE {
            Ok(Self(force))
        } else {
            Err(InvalidActionError {
                message: format!("force {force} not in [-1.0, 1.0] or non-finite"),
            })
        }
    }

    /// The raw force value.
    #[must_use]
    pub fn force(&self) -> f32 {
        self.0
    }

    /// Unchecked construction: the result may fail [`Action::is_valid`].
    fn unchecked(force: f32) -> Self {
        Self(force)
    }
}

impl Action for MountainCarContinuousAction {
    fn is_valid(&self) -> bool {
        self.0.is_finite() && self.0.abs() <= MAX_FORCE
    }
}

impl ContinuousAction for MountainCarContinuousAction {
    const COMPONENTS: usize = 1;

    fn as_slice(&self) -> &[f32] {
        std::slice::from_ref(&self.0)
    }

    /// Constructs a [`MountainCarContinuousAction`] from a one-element slice.
    ///
    /// The value is not checked: the result may fail
    /// [`is_valid`](Action::is_valid), and
    /// [`MountainCarContinuous::step`](Environment::step) rejects it if it
    /// does.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != 1`.
    fn from_slice(values: &[f32]) -> Self {
        assert_eq!(
            values.len(),
            1,
            "MountainCarContinuousAction expects a 1-element slice"
        );
        Self::unchecked(values[0])
    }
}

impl BoundedAction for MountainCarContinuousAction {
    fn low() -> &'static [f32] {
        &[-MAX_FORCE]
    }

    fn high() -> &'static [f32] {
        &[MAX_FORCE]
    }
}

// ---------------------------------------------------------------------------
// State & observation (shared layout with MountainCar)
// ---------------------------------------------------------------------------

/// Internal state of [`MountainCarContinuous`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainCarContinuousState {
    position: f32,
    velocity: f32,
}

/// Observation returned by [`MountainCarContinuous`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MountainCarContinuousObservation {
    /// Horizontal position (m).
    pub position: f32,
    /// Velocity (m/s).
    pub velocity: f32,
}

impl MountainCarContinuousObservation {
    /// Flatten to a `[f32; 2]` array.
    #[must_use]
    pub fn to_array(&self) -> [f32; 2] {
        [self.position, self.velocity]
    }
}

impl Observation for MountainCarContinuousObservation {
    const SHAPE: &'static [usize] = &[2];
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// MountainCarContinuous-v0: escape the valley with a continuous force.
///
/// Reaching the flag terminates the episode; a [`step`](Environment::step) taken
/// afterwards is rejected with [`EnvironmentError::StepAfterEpisodeEnd`] — see
/// the [`EpisodeGuard`] field.
#[derive(Debug)]
pub struct MountainCarContinuous {
    state: MountainCarContinuousState,
    config: MountainCarContinuousConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the car crested the hill. The goal
    /// predicate is a position/velocity *test*, not a latch, so past the flag it
    /// keeps holding: an unguarded post-terminal step pays the `+100` bonus
    /// again, and again, letting a caller farm unbounded return out of a single
    /// solved episode.
    guard: EpisodeGuard,
}

impl MountainCarContinuous {
    /// Construct with an explicit config.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g. a
    /// `goal_position` outside `pos_bounds`, or non-positive `max_speed` /
    /// `power`).
    pub fn with_config(config: MountainCarContinuousConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        Ok(Self {
            state: MountainCarContinuousState {
                position: -0.5,
                velocity: 0.0,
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
    ) -> Result<Snapshot<MountainCarContinuousObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    fn sample_init_state(&mut self) -> MountainCarContinuousState {
        let pos = Uniform::new_inclusive(-0.6_f32, -0.4_f32)
            .unwrap()
            .sample(&mut self.rng);
        MountainCarContinuousState {
            position: pos,
            velocity: 0.0,
        }
    }

    /// One step of the physics for a `force` that is already known to be
    /// valid: nothing here clips it.
    fn apply_physics(
        state: MountainCarContinuousState,
        force: f32,
        cfg: &MountainCarContinuousConfig,
    ) -> MountainCarContinuousState {
        let mut vel = state.velocity + force * cfg.power - 0.0025 * (3.0 * state.position).cos();
        vel = vel.clamp(-cfg.max_speed, cfg.max_speed);
        let mut pos = state.position + vel;
        pos = cfg.pos_bounds.clamp(pos);
        if pos <= cfg.pos_bounds.lo() {
            vel = 0.0;
        }
        MountainCarContinuousState {
            position: pos,
            velocity: vel,
        }
    }

    fn is_terminal(state: MountainCarContinuousState, cfg: &MountainCarContinuousConfig) -> bool {
        state.position >= cfg.goal_position && state.velocity >= cfg.goal_velocity
    }
}

impl fmt::Display for MountainCarContinuous {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MountainCarContinuous(step={}, pos={:.3})",
            self.steps, self.state.position
        )
    }
}

impl Default for MountainCarContinuous {
    fn default() -> Self {
        Self::with_config(MountainCarContinuousConfig::default())
            .expect("default config must validate")
    }
}

impl MountainCarContinuous {
    /// Projects the current state directly onto the 2-D `[position, velocity]`
    /// observation.
    fn observe(&self) -> MountainCarContinuousObservation {
        mountain_car_continuous_observation(self.state)
    }
}

/// Builds the 2-D `MountainCarContinuous` observation `[position, velocity]` from a
/// state.
fn mountain_car_continuous_observation(
    state: MountainCarContinuousState,
) -> MountainCarContinuousObservation {
    MountainCarContinuousObservation {
        position: state.position,
        velocity: state.velocity,
    }
}

impl Environment for MountainCarContinuous {
    type ObservationType = MountainCarContinuousObservation;
    type ActionType = MountainCarContinuousAction;

    /// Resets the environment to a random initial state and returns the first snapshot.
    ///
    /// The initial position in `[-0.6, -0.4]` is drawn from the environment's
    /// persistent RNG. The stream **advances** across resets, so successive
    /// episodes see independent initial positions. For deterministic replay of
    /// a specific initial state, use [`MountainCarContinuous::reset_with_seed`].
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<MountainCarContinuousObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = self.sample_init_state();
        self.steps = 0;
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    /// Advances the simulation by one time step and returns the resulting snapshot.
    ///
    /// Integrates physics
    /// (velocity → clamp → position → left-wall inelastic collision), then
    /// computes `$\text{reward} = -0.1 \cdot \text{force}^2 + 100 \cdot \text{goal\_reached}$`. The episode
    /// terminates when `$\text{position} \geq \text{goal\_position}$` and `$\text{velocity} \geq \text{goal\_velocity}$`.
    ///
    /// # Errors
    ///
    /// - [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already
    ///   ended; call [`reset`](Environment::reset) first. It is reported ahead
    ///   of an invalid action.
    /// - [`EnvironmentError::InvalidAction`] if the force is non-finite or
    ///   outside `[-1, 1]`, which only an action built with
    ///   [`ContinuousAction::from_slice`] can be. The environment is left as
    ///   it was.
    fn step(
        &mut self,
        action: MountainCarContinuousAction,
    ) -> Result<Snapshot<MountainCarContinuousObservation>, EnvironmentError> {
        // Guard first: before the physics update and before `steps` advances, so
        // a rejected call leaves position, velocity, step count and the RNG
        // stream exactly as the terminal step left them (ADR 0029).
        self.guard.check()?;

        // The range is the action type's alone. `from_slice` checks nothing; a
        // `NaN` force would pass through any clamp into the state for good, and
        // a large one would overflow the control cost to `-inf`. An invalid
        // action stops here, before anything changes.
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "MountainCarContinuous force must be finite and in [-{MAX_FORCE}, {MAX_FORCE}], got {}",
                action.force()
            )));
        }

        let force = action.force();
        self.state = Self::apply_physics(self.state, force, &self.config);
        self.steps += 1;

        let terminated = Self::is_terminal(self.state, &self.config);
        let ctrl_cost = -0.1 * force * force;
        let goal_bonus = if terminated { 100.0 } else { 0.0 };
        let reward = ScalarReward(ctrl_cost + goal_bonus);

        // Single exit: both branches build exactly one snapshot, and the guard is
        // fed that snapshot's own status, so no branch can forget to record.
        let obs = self.observe();
        let snap = if terminated {
            Snapshot::terminated(obs, reward)
        } else {
            Snapshot::running(obs, reward)
        };

        self.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// Host rows
// ---------------------------------------------------------------------------

impl HostRow for MountainCarContinuousObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.to_array());
    }
}

/// Draws the hill, the car on it and the goal, as `MountainCar` does.
impl rlevo_core::render::SceneSource for MountainCarContinuous {
    fn scene(&self) -> rlevo_core::render::Scene {
        #[allow(deprecated)]
        super::mountain_car::mountain_scene(
            self.config.pos_bounds.lo(),
            self.config.pos_bounds.hi(),
            self.state.position,
            self.config.goal_position,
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

    //! Unit tests for [`MountainCarContinuous`] covering observation shape,
    //! action boundary validation, control-cost formula, goal-reaching bonus,
    //! and determinism.

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::environment::EpisodeStatus;

    fn default_env() -> MountainCarContinuous {
        MountainCarContinuous::with_config(MountainCarContinuousConfig::default())
            .expect("valid config")
    }

    /// Maximum steps the energy-pumping policy may take before the test calls it
    /// a regression. Full-throttle bang-bang crests the hill in a few hundred
    /// steps (`power` here is 0.0015, below Gymnasium's 999-step cap); the slack
    /// is generous so a legitimate physics tweak does not turn the test flaky,
    /// but bounded so a broken termination check fails loudly instead of hanging.
    const PUMP_STEP_CAP: usize = 2_000;

    /// Drives the car to the flag with the classic energy-pumping policy — full
    /// throttle in the direction the car is already moving — and returns the
    /// terminal snapshot. This reaches the goal *legitimately*, through the real
    /// physics, rather than by writing `state` directly, so the guard is
    /// exercised on the same path an agent takes.
    fn drive_to_goal(
        env: &mut MountainCarContinuous,
    ) -> Snapshot<MountainCarContinuousObservation> {
        let push_right = MountainCarContinuousAction::new(1.0).expect("+1.0 is in [-1, 1]");
        let push_left = MountainCarContinuousAction::new(-1.0).expect("-1.0 is in [-1, 1]");

        let mut snap = env.reset().expect("reset must succeed");
        for _ in 0..PUMP_STEP_CAP {
            // Velocity 0 (the reset state) pumps right: any direction works, the
            // hill returns the car with more energy either way.
            let action = if snap.observation.velocity < 0.0 {
                push_left
            } else {
                push_right
            };
            snap = env
                .step(action)
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("energy pumping must crest the hill within {PUMP_STEP_CAP} steps");
    }

    #[test]
    fn default_config_validates() {
        assert!(MountainCarContinuousConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_goal_outside_pos_bounds() {
        let bad = MountainCarContinuousConfig {
            goal_position: 5.0,
            ..Default::default()
        };
        let err = bad.validate().unwrap_err();
        assert_eq!(err.field, "goal_position");
        assert!(MountainCarContinuous::with_config(bad).is_err());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(MountainCarContinuousObservation::SHAPE, &[2]);
    }

    #[test]
    fn action_validation_rejects_out_of_bounds() {
        assert!(MountainCarContinuousAction::new(1.5).is_err());
        assert!(MountainCarContinuousAction::new(-1.5).is_err());
        assert!(MountainCarContinuousAction::new(f32::NAN).is_err());
    }

    #[test]
    fn action_validation_accepts_boundary() {
        assert!(MountainCarContinuousAction::new(1.0).is_ok());
        assert!(MountainCarContinuousAction::new(-1.0).is_ok());
        assert!(MountainCarContinuousAction::new(0.0).is_ok());
    }

    #[test]
    fn zero_action_zero_ctrl_cost() {
        let mut env = default_env();
        env.reset().unwrap();
        let action = MountainCarContinuousAction::new(0.0).unwrap();
        let snap = env.step(action).unwrap();
        // ctrl cost `$= -0.1 \cdot 0^2 = 0$`; no goal bonus
        if !snap.status.is_done() {
            assert!((snap.reward.0 - 0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn max_action_has_correct_ctrl_cost() {
        let mut env = default_env();
        env.reset().unwrap();
        let action = MountainCarContinuousAction::new(1.0).unwrap();
        let snap = env.step(action).unwrap();
        if !snap.status.is_done() {
            let expected = -0.1_f32;
            assert!(
                (snap.reward.0 - expected).abs() < 1e-5,
                "reward={}",
                snap.reward.0
            );
        }
    }

    #[test]
    fn termination_adds_goal_bonus() {
        let mut env = default_env();
        env.reset().unwrap();
        // Force into goal position
        env.state = MountainCarContinuousState {
            position: 0.49,
            velocity: 0.05,
        };
        let action = MountainCarContinuousAction::new(1.0).unwrap();
        let snap = env.step(action).unwrap();
        assert!(
            snap.status.is_terminated(),
            "expected terminated, got {:?}",
            snap.status
        );
        // reward `$= -0.1 \cdot 1^2 + 100 = 99.9$`
        assert!(
            snap.reward.0 > 90.0,
            "expected large positive reward, got {}",
            snap.reward.0
        );
    }

    /// `from_slice` checks nothing, so `step` is where an invalid force
    /// stops. `NaN` poisoned the state before; `1e30` returned a reward of
    /// `-inf`; `1.5` moved the car as `1.0` and was charged as `1.5`.
    #[test]
    fn step_rejects_an_invalid_force() {
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.000_000_1,
            -1.000_000_1,
            1.5,
            1e30,
        ] {
            let mut env = default_env();
            env.reset().unwrap();
            let action = MountainCarContinuousAction::from_slice(&[bad]);
            assert!(!action.is_valid(), "{bad} must not be a valid force");
            match env.step(action) {
                Err(EnvironmentError::InvalidAction(message)) => {
                    assert!(message.contains("MountainCarContinuous"), "{message}");
                }
                other => panic!("force {bad}: expected InvalidAction, got {other:?}"),
            }
        }
    }

    /// The bounds `BoundedAction` reports are themselves valid actions, so an
    /// agent that scales its output to `low()..=high()` is never rejected.
    #[test]
    fn step_accepts_the_reported_bounds() {
        for bound in [
            MountainCarContinuousAction::low(),
            MountainCarContinuousAction::high(),
        ] {
            let mut env = default_env();
            env.reset().unwrap();
            let snap = env
                .step(MountainCarContinuousAction::from_slice(bound))
                .expect("a bound is a valid force");
            assert!((snap.reward.0 + 0.1).abs() < 1e-6, "{}", snap.reward.0);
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
        let action = MountainCarContinuousAction::new(0.5).unwrap();
        env.step(action).unwrap();
        twin.step(action).unwrap();

        assert!(
            env.step(MountainCarContinuousAction::from_slice(&[f32::NAN]))
                .is_err()
        );
        assert_eq!(env.state, twin.state);
        assert_eq!(env.steps, twin.steps);

        let after = env.step(action).unwrap();
        let expected = twin.step(action).unwrap();
        assert_eq!(after.observation, expected.observation);
        assert_eq!(after.reward.0, expected.reward.0);
        assert_eq!(
            env.reset().unwrap().observation,
            twin.reset().unwrap().observation
        );
    }

    /// The episode being over is a fact about the call sequence, so it is
    /// reported ahead of a malformed action.
    #[test]
    fn a_finished_episode_is_reported_ahead_of_an_invalid_force() {
        let mut env = default_env();
        let terminal = drive_to_goal(&mut env);
        assert!(terminal.status.is_terminated());
        assert!(matches!(
            env.step(MountainCarContinuousAction::from_slice(&[f32::NAN])),
            Err(EnvironmentError::StepAfterEpisodeEnd { .. })
        ));
    }

    #[test]
    fn determinism() {
        let mut a = MountainCarContinuous::with_config(MountainCarContinuousConfig {
            seed: 3,
            ..Default::default()
        })
        .expect("valid config");
        let mut b = MountainCarContinuous::with_config(MountainCarContinuousConfig {
            seed: 3,
            ..Default::default()
        })
        .expect("valid config");
        a.reset().unwrap();
        b.reset().unwrap();
        let act = MountainCarContinuousAction::new(0.5).unwrap();
        for _ in 0..5 {
            let sa = a.step(act).unwrap();
            let sb = b.step(act).unwrap();
            assert_eq!(sa.observation.to_array(), sb.observation.to_array());
        }
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (reset draws the initial
        // position from U(-0.6, -0.4)), so back-to-back resets must sample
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

    // ── post-terminal step guard (ADR 0044) ──────────────────────────────────

    #[test]
    /// Verifies `MountainCarContinuous` satisfies the shared post-terminal
    /// conformance check: once the car has crested the hill, a further step with
    /// a *legal* action fails with `StepAfterEpisodeEnd { status: Terminated }`.
    /// The replayed action is constructed through the checked
    /// [`MountainCarContinuousAction::new`], so the rejection can only be on
    /// call-sequence grounds, never on the action's own validity.
    fn test_mountain_car_continuous_rejects_post_terminal_step() {
        let mut env = default_env();
        let legal_action = MountainCarContinuousAction::new(0.5).expect("0.5 is in [-1, 1]");
        assert_rejects_post_terminal_step(&mut env, drive_to_goal, legal_action);
    }

    #[test]
    /// Regression for the payoff the guard removes: past the flag the goal
    /// predicate still holds, so an unguarded post-terminal step would pay the
    /// `+100` bonus a second time. The rejected step must instead leave the
    /// physics, the step counter and the guard untouched, and emit no reward.
    fn test_mountain_car_continuous_post_terminal_step_does_not_repay_goal_bonus() {
        let mut env = default_env();
        let terminal = drive_to_goal(&mut env);
        assert!(
            terminal.status.is_terminated(),
            "the flag must terminate the episode"
        );

        let state_before = env.state;
        let steps_before = env.steps;

        let err = env
            .step(MountainCarContinuousAction::new(1.0).expect("1.0 is in [-1, 1]"))
            .expect_err("a step after termination must return Err, not another +100 snapshot");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status,
                EpisodeStatus::Terminated,
                "the error must carry Terminated, the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.state, state_before,
            "a rejected step must not advance the physics"
        );
        assert_eq!(
            env.steps, steps_before,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Terminated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// Verifies `reset()` re-opens a terminated environment, so an agent can run
    /// a second episode without rebuilding the environment.
    fn test_mountain_car_continuous_reset_reopens_terminated_episode() {
        let mut env = default_env();
        let action = MountainCarContinuousAction::new(1.0).expect("1.0 is in [-1, 1]");
        drive_to_goal(&mut env);
        assert!(
            env.step(action).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        let snap = env
            .step(action)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Primitive, SceneSource};

    use super::{MountainCarContinuous, MountainCarContinuousConfig};

    /// The goal is drawn at this environment's own goal, 0.45 by default,
    /// and the car at its own position.
    #[test]
    fn the_goal_and_car_are_this_environments() {
        let mut env = MountainCarContinuous::with_config(MountainCarContinuousConfig::default())
            .expect("valid config");
        env.reset().expect("reset");
        env.state.position = 0.1;
        let scene = env.scene();
        let strip = |name: &str| match scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips[0].clone(),
            other => panic!("{name}: {other:?}"),
        };
        assert!((strip("goal")[0].x - env.config.goal_position).abs() < 1e-6);
        let car = strip("car");
        assert!(
            (f32::midpoint(car[0].x, car[1].x) - 0.1).abs() < 1e-5,
            "{car:?}"
        );
    }
}
