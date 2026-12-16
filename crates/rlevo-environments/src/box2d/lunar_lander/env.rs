//! `LunarLander` environment implementation — discrete and continuous variants.
//!
//! This module contains the two concrete environment types ([`LunarLanderDiscrete`]
//! and [`LunarLanderContinuous`]) and the shared `LunarLanderCore` physics driver
//! that both variants delegate to. Physics are simulated with `Rapier2D` at a fixed
//! timestep (`config.dt`, default 1/50 s).
//!
//! ## Reward formula
//!
//! Each step applies potential-based shaping plus a control cost. `$\Phi$` is the
//! **shaping potential** — an absolute scalar field over states, not a reward:
//!
//! ```math
//! \Phi(\text{obs}) = -100 \cdot \text{dist\_to\_helipad}
//!   - 100 \cdot \text{speed}
//!   - 100 \cdot |\text{angle}|
//!   + 10 \cdot \text{leg1\_contact}
//!   + 10 \cdot \text{leg2\_contact}
//! ```
//!
//! ```math
//! \text{reward} = \underbrace{\Phi(t) - \Phi(t-1)}_{\text{shaping reward}}
//!   - \underbrace{0.3 \cdot (|\text{main}| + |\text{lateral}|)}_{\text{control cost}}
//! ```
//!
//! On a terminal step the reward is **set to** +100 (soft landing) or `$-100$` (crash /
//! out-of-bounds), replacing that step's shaping delta and control cost — matching Gymnasium
//! `LunarLander`.
//!
//! The **absolute potential `$\Phi(t)$`** (not the difference that enters `reward`) is
//! surfaced through step metadata under
//! [`METADATA_KEY_SHAPING`](super::snapshot::METADATA_KEY_SHAPING); see that
//! constant's docs for the reconstruction rule and the terminal-step caveat.

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rapier2d::prelude::*;
use rlevo_core::base::Action;
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::reward::ScalarReward;

use crate::box2d::physics::RapierWorld;
use rlevo_core::episode::EpisodeGuard;

use super::action_continuous::LunarLanderContinuousAction;
use super::action_discrete::LunarLanderDiscreteAction;
use super::config::{LunarLanderConfig, WindMode};
use super::observation::LunarLanderObservation;
use super::snapshot::shaping_metadata;
use super::state::LunarLanderState;

// ─── Physical constants ───────────────────────────────────────────────────────

/// Scale: world units per screen pixel.
const SCALE: f32 = 30.0;
const VIEWPORT_W: f32 = 600.0;
const VIEWPORT_H: f32 = 400.0;
/// Width of the lander hull.
const LANDER_W: f32 = 14.0 / SCALE;
/// Height of the lander hull.
const LANDER_H: f32 = 17.0 / SCALE;
/// A leg's half-length: its foot is this far below its centre.
const LEG_HALF_H: f32 = 0.3;
/// Initial spawn y-position (world units).
const INITIAL_Y: f32 = VIEWPORT_H / SCALE / 2.0 + 1.0;
/// Helipad centre x.
const HELIPAD_X: f32 = VIEWPORT_W / SCALE / 2.0;
/// Helipad y-level (world units).
const HELIPAD_Y: f32 = 1.5;

/// Shared physics state factored out of the two lander variants.
#[derive(Debug)]
struct LunarLanderCore {
    world: RapierWorld,
    state: LunarLanderState,
    config: LunarLanderConfig,
    rng: StdRng,
    wind_rng: Option<StdRng>,
    steps: usize,
    /// Rejects a `step()` taken after the episode already ended.
    ///
    /// Both variants own their own `LunarLanderCore`, so one guard per
    /// environment instance covers `LunarLanderDiscrete` and
    /// `LunarLanderContinuous` without duplicating the field.
    ///
    /// The guard is load-bearing here because the terminal predicates in [`Self::step_common`] are
    /// *tests over the live world*, not latches: a crashed hull stays on the ground, so
    /// `hull_in_contact()` (and the out-of-bounds check) keeps holding, and every further step
    /// re-runs the Gym reward **overwrite** and re-emits a fresh `Terminated` snapshot paying
    /// another `$-100$`. Measured before this guard: a seed-0 free fall crashes at step 135 with
    /// `$-100$`, then re-emits `$-100$` on each of five further steps (running total `$-600$` for a
    /// single crash).
    guard: EpisodeGuard,
}

impl LunarLanderCore {
    fn new(config: LunarLanderConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        let wind_rng = if let WindMode::Stochastic { seed, .. } = config.wind_mode {
            Some(StdRng::seed_from_u64(seed))
        } else {
            None
        };
        let mut core = Self {
            world: RapierWorld::new(Vector::new(0.0, config.gravity), config.dt),
            state: LunarLanderState {
                lander_handle: RigidBodyHandle::invalid(),
                leg1_handle: RigidBodyHandle::invalid(),
                leg2_handle: RigidBodyHandle::invalid(),
                ground_handle: ColliderHandle::invalid(),
                leg1_contact: false,
                leg2_contact: false,
                prev_shaping: 0.0,
            },
            config,
            rng,
            wind_rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        };
        core.rebuild();
        Ok(core)
    }

    /// Tears down and rebuilds the physics world, starting a fresh episode.
    ///
    /// The [`EpisodeGuard`] is cleared **here** rather than in each variant's
    /// `Environment::reset`: `rebuild` is the single place the episode actually
    /// begins (both `reset` impls and `new` funnel through it), and it is
    /// infallible, so there is no partial-reset window in which the world is
    /// fresh but the guard still reads `Terminated`. Clearing it in the two
    /// `reset` impls instead would put the invariant one copy-paste away from
    /// being broken by a third variant.
    fn rebuild(&mut self) {
        self.guard.reset();
        self.world = RapierWorld::new(Vector::new(0.0, self.config.gravity), self.config.dt);

        // Ground
        let ground_rb = self.world.add_body(RigidBodyBuilder::fixed());
        self.state.ground_handle = self.world.add_collider(
            ColliderBuilder::cuboid(VIEWPORT_W / SCALE, 0.5)
                .translation(Vector::new(VIEWPORT_W / SCALE / 2.0, 0.0))
                .friction(0.1),
            ground_rb,
        );

        // Lander with random initial velocity
        let vx = self
            .rng
            .random_range(-self.config.initial_random..=self.config.initial_random);
        let vy = self
            .rng
            .random_range(-self.config.initial_random..=self.config.initial_random);

        let lander_rb = self.world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(HELIPAD_X, INITIAL_Y))
                .linvel(Vector::new(vx, vy))
                .linear_damping(0.5)
                .angular_damping(1.0),
        );
        self.world.add_collider(
            ColliderBuilder::cuboid(LANDER_W / 2.0, LANDER_H / 2.0)
                .density(self.config.lander_density)
                .friction(0.1),
            lander_rb,
        );
        self.state.lander_handle = lander_rb;

        // Landing legs (hinged below the hull)
        for sign in [-1.0_f32, 1.0_f32] {
            let leg_x = HELIPAD_X + sign * LANDER_W / 2.0;
            let leg_y = INITIAL_Y - LANDER_H / 2.0 - 0.2;
            let leg_rb = self
                .world
                .add_body(RigidBodyBuilder::dynamic().translation(Vector::new(leg_x, leg_y)));
            self.world.add_collider(
                ColliderBuilder::cuboid(0.05, LEG_HALF_H)
                    .density(1.0)
                    .friction(0.5),
                leg_rb,
            );
            // Joint between hull and leg
            let mut joint = RevoluteJoint::new();
            joint.set_local_anchor1(Vector::new(sign * LANDER_W / 2.0, -LANDER_H / 2.0));
            joint.set_local_anchor2(Vector::new(0.0, 0.3));
            joint.set_contacts_enabled(false);
            self.world.add_joint(joint, lander_rb, leg_rb, true);
            if sign < 0.0 {
                self.state.leg1_handle = leg_rb;
            } else {
                self.state.leg2_handle = leg_rb;
            }
        }

        self.steps = 0;
        self.state.leg1_contact = false;
        self.state.leg2_contact = false;
        self.state.prev_shaping = 0.0;
        let obs = self.compute_obs();
        self.state.prev_shaping = Self::shaping(&obs);

        // Handles are now assigned and `prev_shaping` written; the state is
        // fully assembled, so the invariant must hold.
        debug_assert!(
            self.state.is_valid(),
            "LunarLanderState invariant violated after reset"
        );
    }

    fn apply_wind(&mut self) {
        let lander_rb = self.state.lander_handle;
        match &self.config.wind_mode {
            WindMode::Off => {}
            WindMode::Constant { force } => {
                let f = *force;
                self.world
                    .body_mut(lander_rb)
                    .add_force(Vector::new(f, 0.0), true);
            }
            WindMode::Stochastic { max_force, .. } => {
                let max = *max_force;
                if let Some(rng) = &mut self.wind_rng {
                    let fx = rng.random_range(-max..=max);
                    let fy = rng.random_range(-max * 0.5..=max * 0.5);
                    self.world
                        .body_mut(lander_rb)
                        .add_force(Vector::new(fx, fy), true);
                }
            }
        }
    }

    fn apply_engines(&mut self, main: f32, lateral: f32) {
        let (main_power, side_power) =
            (self.config.main_engine_power, self.config.side_engine_power);
        let body = self.world.body_mut(self.state.lander_handle);
        let angle = body.rotation().angle();
        // Main engine (fires downward in body-local frame)
        if main > 0.0 {
            let thrust = main * main_power;
            let fx = -angle.sin() * thrust;
            let fy = angle.cos() * thrust;
            body.add_force(Vector::new(fx, fy), true);
        }
        // Side engines
        if lateral.abs() > 0.01 {
            let thrust = lateral * side_power;
            let fx = angle.cos() * thrust;
            let fy = angle.sin() * thrust;
            body.add_force(Vector::new(fx, fy), true);
        }
    }

    fn update_contacts(&mut self) {
        self.state.leg1_contact = self.world.body_is_in_contact(self.state.leg1_handle);
        self.state.leg2_contact = self.world.body_is_in_contact(self.state.leg2_handle);
    }

    /// Returns `true` if the hull is touching the ground.
    ///
    /// Mirrors [`Self::update_contacts`]: the hull body has a single collider.
    /// Hull↔leg contacts are disabled at joint setup
    /// (`set_contacts_enabled(false)`), so the only thing the hull can contact
    /// is the ground. A hull that is not in the world is a bug in `rebuild`
    /// and panics (ADR 0108); it used to read as no contact.
    ///
    /// This is the physics basis for Gym's `game_over` flag: in Gymnasium's
    /// `LunarLander`, a crash is set the instant the hull body begins touching
    /// the ground, unconditionally (leg contact does not suppress it).
    fn hull_in_contact(&self) -> bool {
        self.world.body_is_in_contact(self.state.lander_handle)
    }

    fn compute_obs(&self) -> LunarLanderObservation {
        let lander = self.world.body(self.state.lander_handle);
        let (at, vel) = (lander.translation(), lander.linvel());
        let (x, y, vx, vy, angle, angvel) = (
            (at.x - HELIPAD_X) / (VIEWPORT_W / SCALE / 2.0),
            (at.y - HELIPAD_Y) / (VIEWPORT_H / SCALE / 2.0),
            vel.x * (VIEWPORT_W / SCALE / 2.0) / 20.0,
            vel.y * (VIEWPORT_H / SCALE / 2.0) / 20.0,
            lander.rotation().angle(),
            lander.angvel() * 20.0 / SCALE,
        );
        LunarLanderObservation::new([
            x,
            y,
            vx,
            vy,
            angle,
            angvel,
            f32::from(self.state.leg1_contact),
            f32::from(self.state.leg2_contact),
        ])
    }

    fn shaping(obs: &LunarLanderObservation) -> f32 {
        -100.0 * (obs.x() * obs.x() + obs.y() * obs.y()).sqrt()
            - 100.0 * (obs.vx() * obs.vx() + obs.vy() * obs.vy()).sqrt()
            - 100.0 * obs.angle().abs()
            + 10.0 * obs.leg1_contact()
            + 10.0 * obs.leg2_contact()
    }

    fn step_common(
        &mut self,
        main: f32,
        lateral: f32,
    ) -> (LunarLanderObservation, f32, EpisodeStatus) {
        self.apply_wind();
        self.apply_engines(main, lateral);
        self.world.step();
        self.steps += 1;
        self.update_contacts();

        let obs = self.compute_obs();
        let shaping = Self::shaping(&obs);
        let reward_shaping = shaping - self.state.prev_shaping;

        // A diverged step ends the episode with no reward (ADR 0107): a body,
        // the observation or the shaping delta is non-finite. The delta is
        // tested beside the observation because a finite state far enough out
        // overflows the shaping potential. `prev_shaping` keeps its last finite
        // value, so the state stays valid and the metadata stays finite.
        if !(self.world.motion_is_finite() && obs.is_finite() && reward_shaping.is_finite()) {
            debug_assert!(
                self.state.is_valid(),
                "LunarLanderState invariant violated after a diverged step"
            );
            return (obs, 0.0, EpisodeStatus::Terminated);
        }
        self.state.prev_shaping = shaping;

        let ctrl_cost = 0.3 * (main.abs() + lateral.abs());
        let mut reward = reward_shaping - ctrl_cost;

        let pos = self.world.body(self.state.lander_handle).translation();
        // A crash is a hull–ground contact, mirroring Gymnasium's `game_over`
        // flag (set unconditionally the instant the hull touches the ground;
        // leg contact does NOT suppress it). A clean landing keeps the hull off
        // the ground — the legs extend below the hull and take the load — so
        // crash and landing stay mutually exclusive. This replaces the old
        // positional proxy (`pos.y < 0.1`), which was physically unreachable:
        // a hull resting on the ground settles at `$\text{pos.y} \approx 0.78$`.
        let is_crashed = self.hull_in_contact();
        let is_out_of_bounds =
            pos.x < 0.0 || pos.x > VIEWPORT_W / SCALE || pos.y > VIEWPORT_H / SCALE;
        let is_landed = self.state.leg1_contact
            && self.state.leg2_contact
            && obs.vx().abs() < 0.1
            && obs.vy().abs() < 0.1
            && obs.angle().abs() < 0.1;

        let status = if is_crashed || is_out_of_bounds {
            // Gym overwrite: a terminal step's reward is set to exactly `$-100$`, discarding this
            // step's shaping delta and control cost.
            reward = -100.0;
            EpisodeStatus::Terminated
        } else if is_landed {
            // Gym overwrite: a successful landing's reward is exactly +100.
            reward = 100.0;
            EpisodeStatus::Terminated
        } else if self.steps >= self.config.max_steps {
            EpisodeStatus::Truncated
        } else {
            EpisodeStatus::Running
        };

        // `prev_shaping` is written and handles remain valid; the state is
        // fully assembled, so the invariant must hold.
        debug_assert!(
            self.state.is_valid(),
            "LunarLanderState invariant violated after step"
        );
        (obs, reward, status)
    }

    fn shaping_value(&self) -> f32 {
        self.state.prev_shaping
    }
}

// ─── LunarLanderDiscrete ──────────────────────────────────────────────────────

/// `LunarLander` with a 4-way discrete action space.
///
/// The step-limit is enforced internally (`config.max_steps`, default 1000).
/// Its [`Snapshot`] carries the shaping potential as metadata, so wrapping with
/// [`TimeLimit`](crate::wrappers::TimeLimit) composes and preserves that
/// metadata.
///
/// [`Snapshot`]: rlevo_core::environment::Snapshot
///
/// All four [`LunarLanderDiscreteAction`] variants are always valid, so the only
/// error [`step`](Environment::step) can return is
/// [`EnvironmentError::StepAfterEpisodeEnd`], raised once the episode has ended
/// — see the [`EpisodeGuard`] field on the shared core.
#[derive(Debug)]
pub struct LunarLanderDiscrete {
    core: LunarLanderCore,
}

impl LunarLanderDiscrete {
    /// Construct with the given configuration.
    ///
    /// The `Rapier2D` world is built immediately; the lander is placed at the spawn
    /// position and the initial shaping value is computed so that the first call
    /// to `reset` returns a valid snapshot without a prior physics step.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `main_engine_power`, `dt`, or `max_steps == 0`).
    pub fn with_config(config: LunarLanderConfig) -> Result<Self, ConfigError> {
        Ok(Self {
            core: LunarLanderCore::new(config)?,
        })
    }
}

impl Default for LunarLanderDiscrete {
    fn default() -> Self {
        Self::with_config(LunarLanderConfig::default()).expect("default config must validate")
    }
}

impl Environment for LunarLanderDiscrete {
    type ObservationType = LunarLanderObservation;
    type ActionType = LunarLanderDiscreteAction;

    /// Rebuild the physics world and return the initial observation.
    ///
    /// The reward in the returned snapshot is always `0.0`. The shaping potential
    /// is reset to the value computed from the spawn position so that the first
    /// `step` call produces a meaningful potential difference.
    fn reset(&mut self) -> Result<Snapshot<LunarLanderObservation>, EnvironmentError> {
        self.core.rebuild();
        let obs = self.core.compute_obs();
        Ok(Snapshot::running(obs, ScalarReward(0.0))
            .with_metadata(shaping_metadata(self.core.shaping_value())))
    }

    /// Advance the simulation by one timestep and return the resulting snapshot.
    ///
    /// The returned snapshot status is:
    /// - `Running` — episode continues.
    /// - `Terminated` — lander crashed (hull contacts the ground) or flew out
    ///   of bounds (reward `$-100$`), or landed softly (reward +100).
    ///   A step that diverges is `Terminated` with a reward of `0.0`
    ///   (ADR 0107): a body of the world, the observation or the shaping
    ///   delta is non-finite. Its shaping metadata is the last finite
    ///   potential, the one of the step before.
    /// - `Truncated` — `config.max_steps` reached without a terminal event.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended (crash, landing, or step-limit truncation); call
    /// [`reset`](Environment::reset) first. All four
    /// [`LunarLanderDiscreteAction`] variants are always valid, so this is the
    /// only error this variant can return.
    ///
    /// # Panics
    ///
    /// Panics if a handle the environment holds names nothing in its world.
    /// Only a bug in the function that builds the world can cause that
    /// (ADR 0108).
    fn step(
        &mut self,
        action: LunarLanderDiscreteAction,
    ) -> Result<Snapshot<LunarLanderObservation>, EnvironmentError> {
        // Guard first: before `step_common` touches the Rapier world, `steps`,
        // `prev_shaping`, or the stochastic-wind stream. `step_common` calls
        // `apply_wind` as its first act, which under `WindMode::Stochastic`
        // draws from `wind_rng` — and ADR 0029 requires a rejected step to
        // leave every seed stream where it was.
        self.core.guard.check()?;

        let (main, lateral) = match action {
            LunarLanderDiscreteAction::DoNothing => (0.0, 0.0),
            LunarLanderDiscreteAction::LeftEngine => (0.0, -1.0),
            LunarLanderDiscreteAction::MainEngine => (1.0, 0.0),
            LunarLanderDiscreteAction::RightEngine => (0.0, 1.0),
        };
        let (obs, reward, status) = self.core.step_common(main, lateral);
        let meta = shaping_metadata(self.core.shaping_value());
        // Single exit: every branch builds exactly one snapshot, and the guard
        // is fed that snapshot's own status, so no branch can forget to record.
        let snap = match status {
            EpisodeStatus::Running => Snapshot::running(obs, ScalarReward(reward)),
            EpisodeStatus::Terminated => Snapshot::terminated(obs, ScalarReward(reward)),
            EpisodeStatus::Truncated => Snapshot::truncated(obs, ScalarReward(reward)),
        }
        .with_metadata(meta);

        self.core.guard.record(snap.status);
        Ok(snap)
    }
}

// ─── LunarLanderContinuous ────────────────────────────────────────────────────

/// `LunarLander` with a 2-dimensional continuous action space.
///
/// Each action is a `[f32; 2]` vector wrapped in [`LunarLanderContinuousAction`].
/// Both components must lie in `[-1, 1]` and be finite; `step` returns
/// `Err(EnvironmentError::InvalidAction)` otherwise (design decision D5). Once
/// the episode has ended, `step` returns
/// [`EnvironmentError::StepAfterEpisodeEnd`] instead — that check precedes the
/// bounds check, since episode-over does not depend on the action.
///
/// The main-engine component maps as follows: values in `[-1, 0]` are treated as
/// off (no thrust); values in `(0, 1]` scale the main engine linearly. The lateral
/// component drives the side engines symmetrically.
///
/// The step-limit is enforced internally (`config.max_steps`, default 1000).
/// Its [`Snapshot`] carries the shaping potential as metadata, so wrapping with
/// [`TimeLimit`](crate::wrappers::TimeLimit) composes and preserves that
/// metadata.
///
/// [`Snapshot`]: rlevo_core::environment::Snapshot
#[derive(Debug)]
pub struct LunarLanderContinuous {
    core: LunarLanderCore,
}

impl LunarLanderContinuous {
    /// Construct with the given configuration.
    ///
    /// The `Rapier2D` world is built immediately; see [`LunarLanderDiscrete::with_config`]
    /// for notes that apply equally here.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `main_engine_power`, `dt`, or `max_steps == 0`).
    pub fn with_config(config: LunarLanderConfig) -> Result<Self, ConfigError> {
        Ok(Self {
            core: LunarLanderCore::new(config)?,
        })
    }
}

impl Default for LunarLanderContinuous {
    fn default() -> Self {
        Self::with_config(LunarLanderConfig::default()).expect("default config must validate")
    }
}

impl Environment for LunarLanderContinuous {
    type ObservationType = LunarLanderObservation;
    type ActionType = LunarLanderContinuousAction;

    /// Rebuild the physics world and return the initial observation.
    ///
    /// Identical in behaviour to [`LunarLanderDiscrete::reset`]: reward is `0.0`
    /// and the shaping potential is initialised from the spawn position.
    fn reset(&mut self) -> Result<Snapshot<LunarLanderObservation>, EnvironmentError> {
        self.core.rebuild();
        let obs = self.core.compute_obs();
        Ok(Snapshot::running(obs, ScalarReward(0.0))
            .with_metadata(shaping_metadata(self.core.shaping_value())))
    }

    /// Advance the simulation by one timestep and return the resulting snapshot.
    ///
    /// The status is as [`LunarLanderDiscrete`]'s `step` gives it, a diverged
    /// step included: `Terminated` with a reward of `0.0` (ADR 0107).
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended (crash, landing, or step-limit truncation); call
    /// [`reset`](Environment::reset) first. This check runs **before** the
    /// action check below, so a post-terminal step is rejected on
    /// call-sequence grounds even when the action is also out of range.
    ///
    /// Returns `Err(EnvironmentError::InvalidAction)` if either component of
    /// `action` is outside `[-1, 1]` or is non-finite (design decision D5).
    ///
    /// On success the snapshot status mirrors [`LunarLanderDiscrete::step`]:
    /// `Running`, `Terminated` (crash/landing), or `Truncated` (step limit).
    ///
    /// # Panics
    ///
    /// Panics if a handle the environment holds names nothing in its world.
    /// Only a bug in the function that builds the world can cause that
    /// (ADR 0108).
    fn step(
        &mut self,
        action: LunarLanderContinuousAction,
    ) -> Result<Snapshot<LunarLanderObservation>, EnvironmentError> {
        // Guard first — ahead of the D5 bounds check. Episode-over is a fact
        // about the call *sequence*, independent of whether this particular
        // action is well-formed, so it is the stronger and earlier rejection.
        // Placing it first also keeps a rejected step from touching the Rapier
        // world, `steps`, `prev_shaping`, or the stochastic-wind stream:
        // `step_common` calls `apply_wind` first thing, which under
        // `WindMode::Stochastic` draws from `wind_rng`, and ADR 0029 requires a
        // rejected step to leave every seed stream exactly where it was.
        self.core.guard.check()?;

        // D5: validate action bounds
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "LunarLanderContinuousAction components must be in [-1, 1], got {:?}",
                action.0
            )));
        }
        let [main_raw, lateral] = action.0;
        // main engine: [0, 1] throttle when > 0
        let main = main_raw.max(0.0);
        let (obs, reward, status) = self.core.step_common(main, lateral);
        let meta = shaping_metadata(self.core.shaping_value());
        // Single exit: every branch builds exactly one snapshot, and the guard
        // is fed that snapshot's own status, so no branch can forget to record.
        let snap = match status {
            EpisodeStatus::Running => Snapshot::running(obs, ScalarReward(reward)),
            EpisodeStatus::Terminated => Snapshot::terminated(obs, ScalarReward(reward)),
            EpisodeStatus::Truncated => Snapshot::truncated(obs, ScalarReward(reward)),
        }
        .with_metadata(meta);

        self.core.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// Scene rendering
// ---------------------------------------------------------------------------

impl LunarLanderCore {
    /// The lander's scene; see [`LunarLanderDiscrete`]'s `SceneSource`.
    fn scene(&self) -> rlevo_core::render::Scene {
        use crate::box2d::physics::{body_point, cuboid_outlines, fixed_outlines};
        use rlevo_core::render::{Point2, Rect, Scene};

        let world = &self.world;
        let s = &self.state;
        // The ground is drawn where its collider is: the box the lander lands
        // on, top face at y = 0.5.
        let ground = fixed_outlines(world)
            .into_iter()
            .map(|outline| Rect::new(outline[0], outline[2]));
        let legs = [s.leg1_handle, s.leg2_handle]
            .into_iter()
            .flat_map(|leg| cuboid_outlines(world, leg));
        // A leg in contact touches down at its foot, its bottom end.
        let contacts = [
            (s.leg1_contact, s.leg1_handle),
            (s.leg2_contact, s.leg2_handle),
        ]
        .into_iter()
        .filter(|(touching, _)| *touching)
        .filter_map(|(_, leg)| body_point(world, leg, (0.0, -LEG_HALF_H)));
        // Matches the world bounds the env uses for out-of-bounds termination.
        let bounds = Rect::new(Point2::new(0.0, 0.0), Point2::new(20.0, 13.3));
        Scene::new()
            .with_boxes("ground", ground)
            .with_points("target", [Point2::new(HELIPAD_X, HELIPAD_Y)])
            .with_line_strips("hull", cuboid_outlines(world, s.lander_handle))
            .with_line_strips("legs", legs)
            .with_points("contacts", contacts)
            .with_bounds(bounds)
    }
}

/// Draws the lander, `+y` up, in the world's units: `ground`, the box its
/// collider is (top face at `y = 0.5`); `target`, the point the shaping term
/// measures the distance to; `hull` and `legs`, each body's outline in its
/// own pose; and `contacts`, the foot of each leg touching the ground.
impl rlevo_core::render::SceneSource for LunarLanderDiscrete {
    fn scene(&self) -> rlevo_core::render::Scene {
        self.core.scene()
    }
}

/// Draws the lander as [`LunarLanderDiscrete`] does.
impl rlevo_core::render::SceneSource for LunarLanderContinuous {
    fn scene(&self) -> rlevo_core::render::Scene {
        self.core.scene()
    }
}

#[cfg(test)]
impl LunarLanderContinuous {
    /// Borrow the shared core's physics state (test-only introspection).
    pub(crate) fn core_state(&self) -> &LunarLanderState {
        &self.core.state
    }

    /// Mutably borrow the shared core's physics state (test-only introspection).
    pub(crate) fn core_state_mut(&mut self) -> &mut LunarLanderState {
        &mut self.core.state
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::super::snapshot::METADATA_KEY_SHAPING;
    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::action::DiscreteAction;
    use rlevo_core::base::Observation;

    #[test]
    fn test_discrete_action_count() {
        assert_eq!(LunarLanderDiscreteAction::ACTION_COUNT, 4);
    }

    #[test]
    fn test_obs_shape() {
        assert_eq!(LunarLanderObservation::SHAPE, [8]);
    }

    #[test]
    fn test_reset_returns_running() {
        let mut env =
            LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("valid config");
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
    }

    #[test]
    fn test_shaping_metadata_present() {
        let mut env =
            LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("valid config");
        env.reset().unwrap();
        let snap = env.step(LunarLanderDiscreteAction::MainEngine).unwrap();
        let meta = snap.metadata.as_ref().expect("metadata must be Some");
        assert!(
            meta.components.contains_key(METADATA_KEY_SHAPING),
            "shaping key must be in metadata"
        );
    }

    /// Every environment returns a [`Snapshot`], so [`TimeLimit`] wraps
    /// `LunarLander` like any other. The wrapper
    /// must truncate at its own cap *and* preserve the shaping metadata the
    /// inner env attached.
    #[test]
    fn test_time_limit_wraps_and_preserves_metadata() {
        use crate::wrappers::TimeLimit;

        let env =
            LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("valid config");
        // Inner env's own cap is 1000; TimeLimit's cap of 2 fires first.
        let mut timed = TimeLimit::new(env, 2);
        timed.reset().unwrap();

        let s1 = timed.step(LunarLanderDiscreteAction::DoNothing).unwrap();
        assert!(!s1.status.is_done(), "step 1 is below the TimeLimit cap");
        assert!(
            s1.metadata
                .as_ref()
                .expect("metadata must survive the wrapper")
                .components
                .contains_key(METADATA_KEY_SHAPING)
        );

        let s2 = timed.step(LunarLanderDiscreteAction::DoNothing).unwrap();
        assert!(
            s2.status.is_truncated(),
            "TimeLimit must truncate at its cap"
        );
        assert!(
            s2.metadata
                .as_ref()
                .expect("metadata must survive the truncation path")
                .components
                .contains_key(METADATA_KEY_SHAPING),
            "TimeLimit must not drop metadata when upgrading Running -> Truncated"
        );
    }

    #[test]
    fn test_d5_continuous_out_of_range() {
        let mut env =
            LunarLanderContinuous::with_config(LunarLanderConfig::default()).expect("valid config");
        env.reset().unwrap();
        let bad = LunarLanderContinuousAction([2.0, 0.0]);
        assert!(env.step(bad).is_err(), "D5: out-of-range action must error");
    }

    #[test]
    fn test_wind_constant_affects_obs() {
        let no_wind_cfg = LunarLanderConfig {
            seed: 1,
            ..Default::default()
        };
        let wind_cfg = LunarLanderConfig {
            seed: 1,
            wind_mode: WindMode::Constant { force: 5.0 },
            ..Default::default()
        };

        let mut env_no_wind = LunarLanderDiscrete::with_config(no_wind_cfg).expect("valid config");
        let mut env_wind = LunarLanderDiscrete::with_config(wind_cfg).expect("valid config");
        env_no_wind.reset().unwrap();
        env_wind.reset().unwrap();

        let mut obs_no_wind = [0.0f32; 8];
        let mut obs_wind = [0.0f32; 8];
        for _ in 0..20 {
            if let Ok(snap) = env_no_wind.step(LunarLanderDiscreteAction::DoNothing) {
                obs_no_wind = snap.observation.values;
            }
            if let Ok(snap) = env_wind.step(LunarLanderDiscreteAction::DoNothing) {
                obs_wind = snap.observation.values;
            }
        }
        assert_ne!(
            obs_no_wind, obs_wind,
            "constant wind should cause different trajectory"
        );
    }

    #[test]
    fn test_determinism_no_wind() {
        let cfg = LunarLanderConfig {
            seed: 99,
            ..Default::default()
        };
        let actions = vec![
            LunarLanderDiscreteAction::MainEngine,
            LunarLanderDiscreteAction::DoNothing,
            LunarLanderDiscreteAction::LeftEngine,
            LunarLanderDiscreteAction::RightEngine,
        ];

        let run = |acts: &[LunarLanderDiscreteAction]| {
            let mut env = LunarLanderDiscrete::with_config(cfg.clone()).expect("valid config");
            env.reset().unwrap();
            let mut last = [0.0f32; 8];
            for &a in acts {
                if let Ok(snap) = env.step(a) {
                    last = snap.observation.values;
                }
            }
            last
        };

        assert_eq!(run(&actions), run(&actions));
    }

    /// Regression (ADR 0037): firing the main engine at constant thrust each step must not
    /// integrate a monotonically growing force. Rapier's `user_force` accumulates across steps
    /// unless explicitly cleared; the vendored 0.32 doc comment claiming it is auto-cleared each
    /// step was false. The shared [`RapierWorld::step`] now calls `reset_forces`/ `reset_torques`
    /// after integrating, so the net (`$\text{thrust} - \text{gravity}$`) force stays constant and
    /// the per-step `$\Delta v_y$` stays bounded/decaying under damping. Before the fix, uncleared
    /// force accumulated every step the main engine fired, so the *effective* thrust grew step over
    /// step and `$\Delta v_y$` grew ~linearly, causing runaway acceleration unrelated to the
    /// commanded throttle.
    #[test]
    fn test_constant_main_engine_delta_vy_does_not_grow() {
        let cfg = LunarLanderConfig {
            seed: 7,
            ..Default::default()
        };
        let mut env = LunarLanderDiscrete::with_config(cfg).expect("valid config");
        env.reset().unwrap();

        let vy = |e: &LunarLanderDiscrete| -> f32 {
            e.core
                .world
                .bodies()
                .get(e.core.state.lander_handle)
                .map_or(0.0, |b| b.linvel().y)
        };

        let mut prev: f32 = vy(&env);
        let mut deltas: Vec<f32> = Vec::new();
        for _ in 0..40 {
            env.step(LunarLanderDiscreteAction::MainEngine).unwrap();
            let v: f32 = vy(&env);
            deltas.push(v - prev);
            prev = v;
        }

        // Under correct (non-accumulating) physics the net force is constant, so
        // `$\lvert\Delta v_y\rvert$` is stationary and decays under damping: the second half's mean
        // magnitude must not exceed the first half's. Under the accumulation bug the second half
        // dwarfs the first.
        let mid: usize = deltas.len() / 2;
        let mean_abs = |slice: &[f32]| -> f32 {
            slice.iter().map(|d| d.abs()).sum::<f32>() / slice.len() as f32
        };
        let first_half: f32 = mean_abs(&deltas[..mid]);
        let second_half: f32 = mean_abs(&deltas[mid..]);
        assert!(
            second_half <= first_half + 1e-3,
            "mean |Δvy| grew: first half {first_half}, second half {second_half} \
             (force accumulating?)"
        );
    }

    /// Terminal transition: reaching `max_steps` without a terminal event must
    /// `Truncated`, not `Terminated`. Three `DoNothing` steps under `max_steps
    /// == 3` leave the lander mid-air (it spawns high and falls under gravity),
    /// so the third snapshot truncates.
    #[test]
    fn test_step_truncates_at_max_steps() {
        let cfg = LunarLanderConfig {
            seed: 0,
            max_steps: 3,
            ..Default::default()
        };
        let mut env = LunarLanderDiscrete::with_config(cfg).expect("valid config");
        env.reset().unwrap();

        let snap1 = env.step(LunarLanderDiscreteAction::DoNothing).unwrap();
        assert!(!snap1.status.is_done(), "step 1 should still be running");
        let snap2 = env.step(LunarLanderDiscreteAction::DoNothing).unwrap();
        assert!(!snap2.status.is_done(), "step 2 should still be running");
        let snap3 = env.step(LunarLanderDiscreteAction::DoNothing).unwrap();

        assert!(
            snap3.status.is_truncated(),
            "3rd step at max_steps=3 must truncate"
        );
        assert!(
            !snap3.status.is_terminated(),
            "step-limit truncation must not report terminated"
        );
    }

    /// Terminal transition: dropping the lander under gravity with no thrust crashes the hull into
    /// the ground, which must `Terminated` (not truncate) before `max_steps` and apply the `$-100$`
    /// crash penalty.
    ///
    /// This is a regression test for a fixed crash-termination bug: the crash
    /// branch was previously gated on `pos.y < 0.1`, which the solid ground
    /// collider makes physically unreachable — Rapier's solver never lets a
    /// resting hull settle below `$\text{pos.y} \approx 0.78$` — so the branch
    /// was dead and every crash silently ran to `Truncated`, changing the MDP
    /// and its reward signal. The fix replaced the positional check with a
    /// contact-query check mirroring `update_contacts`. Against the old code
    /// this test fails (free-fall never terminates, so `terminal` stays `None`
    /// and the `expect` panics); with the hull-contact check it passes.
    ///
    /// The terminal reward is exactly `$-100.0$`: rlevo matches Gymnasium's **overwrite**
    /// semantics, where a terminal step's reward is *set to* `$\mp 100$`, discarding that step's
    /// shaping delta and control cost.
    #[test]
    fn test_step_terminates_on_hull_crash() {
        let cfg = LunarLanderConfig {
            seed: 0,
            ..Default::default()
        };
        let max_steps = cfg.max_steps;
        let mut env = LunarLanderDiscrete::with_config(cfg).expect("valid config");
        env.reset().unwrap();

        // Capture (steps_taken, terminal_reward).
        let mut terminal: Option<(usize, f32)> = None;
        for i in 0..max_steps {
            let snap = env.step(LunarLanderDiscreteAction::DoNothing).unwrap();
            if snap.status.is_terminated() {
                terminal = Some((i + 1, snap.reward.0));
                break;
            }
            assert!(
                !snap.status.is_truncated(),
                "must terminate (crash) before truncating at step {i}"
            );
        }

        let (steps_taken, reward) =
            terminal.expect("free-fall must terminate via hull crash (dead branch under old code)");
        assert!(
            steps_taken < max_steps,
            "crash must terminate before max_steps ({steps_taken} < {max_steps})"
        );
        // Gym overwrite semantics: a crash terminal step's reward is exactly `$-100$`.
        approx::assert_relative_eq!(reward, -100.0, epsilon = 1e-4);
    }

    // Landing test intentionally omitted: the crash-termination fix above is scoped to reachability
    // of the crash branch, not landing-success behaviour, so a soft landing that reports
    // `is_terminated()` with reward `$\approx +100$` is not covered here. It requires a control
    // policy to null out velocity/angle and let the legs settle at rest (leg1_contact &&
    // leg2_contact && |vx|,|vy|,|angle| < 0.1). The discrete actions cannot deterministically
    // achieve this within a fixed, hand-written script without flakiness, so the landing branch is
    // left to integration-level policy tests. Tests 1 and 2 above are deterministic and directly
    // exercise the truncation and (newly live) hull-crash branches.

    // ── post-terminal step guard (ADR 0044) ───────────────────────────────
    //
    // lunar_lander needs extra care here: the crash terminal reward is overwritten (not
    // accumulated) to exactly `$-100$`, and `hull_in_contact()` is a live physics read rather than
    // a latch, so a crashed hull stays in contact and an unguarded post-terminal step re-emitted a
    // fresh `$-100$` on every further call. The guard below closes that path.

    /// Deterministic config shared by the guard tests: seed 0 free-falls into
    /// the hull-crash terminal at step 135, well inside `max_steps` (1000).
    fn guard_cfg() -> LunarLanderConfig {
        LunarLanderConfig {
            seed: 0,
            ..Default::default()
        }
    }

    /// Upper bound on the free-fall drive; `guard_cfg`'s own `max_steps` is
    /// 1000 and the crash lands at 135, so this only fires if termination
    /// regressed.
    const FREE_FALL_CAP: usize = 1_000;

    /// Drives a discrete lander to its terminal snapshot by free fall (no thrust) and returns it.
    /// The terminal is a *crash*: the hull contacts the ground and the reward is overwritten to
    /// `$-100$`.
    ///
    /// The `+100` **landing** terminal is not driven here. As the note above
    /// records, a soft landing needs a control
    /// policy that nulls out velocity and angle and lets both legs settle, and
    /// no fixed hand-written action script achieves it without flakiness. The
    /// guard is status-based, not reward-based — it records
    /// `snap.status`, which is `Terminated` on both paths — so covering the
    /// crash terminal covers the landing terminal's guard behaviour too.
    fn crash_discrete(env: &mut LunarLanderDiscrete) -> Snapshot<LunarLanderObservation> {
        env.reset().expect("reset must succeed");
        for _ in 0..FREE_FALL_CAP {
            let snap = env
                .step(LunarLanderDiscreteAction::DoNothing)
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("free fall must reach the hull-crash terminal within {FREE_FALL_CAP} steps");
    }

    /// Continuous counterpart of [`crash_discrete`]; a zero action is the
    /// continuous no-op, so the trajectory is the same free fall.
    fn crash_continuous(env: &mut LunarLanderContinuous) -> Snapshot<LunarLanderObservation> {
        env.reset().expect("reset must succeed");
        for _ in 0..FREE_FALL_CAP {
            let snap = env
                .step(LunarLanderContinuousAction([0.0, 0.0]))
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("free fall must reach the hull-crash terminal within {FREE_FALL_CAP} steps");
    }

    /// Conformance: once the lander has crashed, a further step with an always
    /// valid action fails with `StepAfterEpisodeEnd { status: Terminated }`.
    #[test]
    fn test_lunar_lander_discrete_rejects_post_terminal_step() {
        let mut env = LunarLanderDiscrete::with_config(guard_cfg()).expect("valid config");
        assert_rejects_post_terminal_step(
            &mut env,
            crash_discrete,
            LunarLanderDiscreteAction::DoNothing,
        );
    }

    /// Conformance for the continuous variant. The replayed action is `[0, 0]`,
    /// squarely inside the D5 bounds, so the rejection can only be on
    /// call-sequence grounds — never on the action's own validity.
    #[test]
    fn test_lunar_lander_continuous_rejects_post_terminal_step() {
        let mut env = LunarLanderContinuous::with_config(guard_cfg()).expect("valid config");
        assert_rejects_post_terminal_step(
            &mut env,
            crash_continuous,
            LunarLanderContinuousAction([0.0, 0.0]),
        );
    }

    /// Regression test for the "reward pump" that the crash-termination fix
    /// above introduced as a second-order defect.
    ///
    /// `step_common` **overwrites** a terminal step's reward with `$-100$`, discarding the shaping
    /// delta — correct overwrite semantics, unchanged here. But the crash predicate is a live test
    /// — `hull_in_contact()` — not a latch, and a crashed hull stays on the ground, so before the
    /// `EpisodeGuard` (ADR 0044) every further step re-ran the physics, re-satisfied the predicate
    /// and re-emitted a fresh `Terminated` snapshot paying another `$-100$`. Measured against the
    /// pre-guard code (seed 0, free fall, both variants): terminal at step 135 with reward
    /// `$-100$`, then `$-100$` on each of five further steps — running total `$-600$` for a single
    /// crash.
    ///
    /// The guard closes it: each of those five calls is now an `Err`, and no
    /// further reward is emitted at all.
    #[test]
    fn test_lunar_lander_discrete_post_terminal_step_does_not_repay_crash_penalty() {
        let mut env = LunarLanderDiscrete::with_config(guard_cfg()).expect("valid config");
        let terminal = crash_discrete(&mut env);
        assert!(
            terminal.status.is_terminated(),
            "free fall must crash the hull, got {:?}",
            terminal.status
        );
        approx::assert_relative_eq!(terminal.reward.0, -100.0, epsilon = 1e-4);

        for i in 1..=5 {
            let err = env
                .step(LunarLanderDiscreteAction::DoNothing)
                .expect_err("post-terminal step must Err, not re-emit another -100 snapshot");
            match err {
                EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                    status,
                    EpisodeStatus::Terminated,
                    "post-terminal step {i} must carry the status that ended the episode"
                ),
                other => {
                    panic!("post-terminal step {i}: expected StepAfterEpisodeEnd, got {other:?}")
                }
            }
        }
    }

    /// Continuous counterpart of
    /// `test_lunar_lander_discrete_post_terminal_step_does_not_repay_crash_penalty` above: same
    /// defect (a crashed hull stays in contact, so an unguarded post-terminal `step()` re-emitted a
    /// fresh `$-100$` every call) and the same pre-guard numbers (`$-100$` at step 135, then
    /// `$-100$` per post-terminal step, total `$-600$` over five).
    #[test]
    fn test_lunar_lander_continuous_post_terminal_step_does_not_repay_crash_penalty() {
        let mut env = LunarLanderContinuous::with_config(guard_cfg()).expect("valid config");
        let terminal = crash_continuous(&mut env);
        assert!(
            terminal.status.is_terminated(),
            "free fall must crash the hull"
        );
        approx::assert_relative_eq!(terminal.reward.0, -100.0, epsilon = 1e-4);

        for i in 1..=5 {
            let err = env
                .step(LunarLanderContinuousAction([0.0, 0.0]))
                .expect_err("post-terminal step must Err, not re-emit another -100 snapshot");
            assert!(
                matches!(
                    err,
                    EnvironmentError::StepAfterEpisodeEnd {
                        status: EpisodeStatus::Terminated
                    }
                ),
                "post-terminal step {i}: expected StepAfterEpisodeEnd(Terminated), got {err:?}"
            );
        }
    }

    /// A rejected post-terminal step must be a true no-op: the physics world,
    /// the step counter, the shaping potential (and hence the snapshot
    /// metadata) and the guard itself all read exactly as the terminal step
    /// left them.
    #[test]
    fn test_lunar_lander_rejected_post_terminal_step_leaves_state_untouched() {
        let mut env = LunarLanderDiscrete::with_config(guard_cfg()).expect("valid config");
        let terminal = crash_discrete(&mut env);
        let terminal_shaping = terminal
            .metadata
            .as_ref()
            .expect("the terminal snapshot carries shaping metadata")
            .components[METADATA_KEY_SHAPING];

        let obs_before = env.core.compute_obs().values;
        let steps_before = env.core.steps;

        env.step(LunarLanderDiscreteAction::MainEngine)
            .expect_err("the episode has ended; this step must be rejected");

        assert_eq!(
            env.core.compute_obs().values,
            obs_before,
            "a rejected step must not advance the Rapier world"
        );
        assert_eq!(
            env.core.steps, steps_before,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            shaping_metadata(env.core.shaping_value()).components[METADATA_KEY_SHAPING],
            terminal_shaping,
            "a rejected step must not move the shaping potential"
        );
        assert_eq!(
            env.core.guard.status(),
            EpisodeStatus::Terminated,
            "a rejected step must not reopen the episode"
        );
    }

    /// `reset()` re-opens a terminated environment for a second episode —
    /// `LunarLanderCore::rebuild` clears the guard, so both variants inherit
    /// this without their own `reset` remembering to do anything.
    #[test]
    fn test_lunar_lander_reset_reopens_terminated_episode() {
        let mut env = LunarLanderDiscrete::with_config(guard_cfg()).expect("valid config");
        crash_discrete(&mut env);
        assert!(
            env.step(LunarLanderDiscreteAction::DoNothing).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        let snap = env
            .step(LunarLanderDiscreteAction::DoNothing)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );

        let mut env = LunarLanderContinuous::with_config(guard_cfg()).expect("valid config");
        crash_continuous(&mut env);
        env.reset().expect("reset must succeed after termination");
        assert!(
            env.step(LunarLanderContinuousAction([0.0, 0.0])).is_ok(),
            "reset() must re-open the continuous variant too"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    // The target and the ground's faces are literals read back: exact.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, Scene, SceneSource};

    use rlevo_core::action::DiscreteAction;

    use super::super::action_discrete::LunarLanderDiscreteAction;
    use super::super::config::LunarLanderConfig;
    use super::{HELIPAD_X, HELIPAD_Y, LunarLanderContinuous, LunarLanderDiscrete};

    fn part<'a>(scene: &'a Scene, name: &str) -> &'a Primitive {
        scene
            .parts()
            .find(|(n, _)| *n == name)
            .map_or_else(|| panic!("no {name}"), |(_, p)| p)
    }

    fn points(scene: &Scene, name: &str) -> Vec<Point2> {
        match part(scene, name) {
            Primitive::Points { positions, .. } => positions.clone(),
            other => panic!("{name}: {other:?}"),
        }
    }

    /// The ground is drawn where its collider is, its top face at 0.5 (the
    /// payload's slab topped out at 0.1), and the target where the shaping
    /// term measures from.
    #[test]
    fn the_ground_is_drawn_where_the_lander_lands() {
        let mut env = LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
        env.reset().expect("reset");
        let scene = env.scene();
        let Primitive::Boxes { boxes, .. } = part(&scene, "ground") else {
            panic!("ground is not boxes")
        };
        assert_eq!(boxes.len(), 1);
        assert!((boxes[0].max().y - 0.5).abs() < 1e-5, "{:?}", boxes[0]);
        assert!((boxes[0].min().y + 0.5).abs() < 1e-5, "{:?}", boxes[0]);
        assert_eq!(
            points(&scene, "target"),
            [Point2::new(HELIPAD_X, HELIPAD_Y)]
        );
        let Primitive::LineStrips { strips, .. } = part(&scene, "legs") else {
            panic!("legs are not line strips")
        };
        assert_eq!(strips.len(), 2);
        assert!(strips.iter().all(|s| s.len() == 5 && s[0] == s[4]));
    }

    /// In the air no contact is drawn; once a leg touches down its foot is
    /// drawn, on the ground's top face.
    #[test]
    fn a_leg_in_contact_draws_its_foot() {
        let mut env = LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
        env.reset().expect("reset");
        assert_eq!(points(&env.scene(), "contacts"), Vec::<Point2>::new());
        for _ in 0..1000 {
            let snap = env
                .step(LunarLanderDiscreteAction::DoNothing)
                .expect("step");
            if env.core.state.leg1_contact || env.core.state.leg2_contact || snap.status.is_done() {
                break;
            }
        }
        let touching =
            usize::from(env.core.state.leg1_contact) + usize::from(env.core.state.leg2_contact);
        assert!(touching > 0, "a leg touched down");
        let feet = points(&env.scene(), "contacts");
        assert_eq!(feet.len(), touching);
        // Contact allows some penetration: the foot is near the top face
        // (0.5), far above the payload's slab (0.1).
        for foot in feet {
            assert!(
                (0.3..0.6).contains(&foot.y),
                "a foot on the ground: {foot:?}"
            );
        }
    }

    /// The continuous lander is drawn as the discrete one is: from the same
    /// configuration, the two start in the same state and draw the same scene.
    #[test]
    fn the_continuous_lander_draws_as_the_discrete_one() {
        let mut discrete =
            LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
        let mut continuous =
            LunarLanderContinuous::with_config(LunarLanderConfig::default()).expect("ok");
        discrete.reset().expect("reset");
        continuous.reset().expect("reset");
        let scene = continuous.scene();
        assert!(scene.parts().count() >= 5);
        assert_eq!(scene, discrete.scene());
    }

    /// Drawing every step leaves the trajectory bit for bit the same.
    #[test]
    fn drawing_does_not_change_the_dynamics() {
        let run = |draw: bool| {
            let mut env =
                LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
            env.reset().expect("reset");
            let mut rewards = Vec::new();
            for i in 0..200 {
                if draw {
                    let _ = env.scene();
                }
                let action = LunarLanderDiscreteAction::from_index(i % 4);
                let snap = env.step(action).expect("step");
                rewards.push(snap.reward.0.to_bits());
                if snap.status.is_done() {
                    break;
                }
            }
            rewards
        };
        assert_eq!(run(false), run(true));
    }
}

#[cfg(test)]
mod diverged_step_tests {
    //! A diverged step ends the episode (ADR 0107). Every config here
    //! validates: its values are finite, and too large for the solver.
    // Exact comparison is intentional throughout this test module: a diverged
    // step's reward is the literal `0.0`, assigned and read back without
    // arithmetic. A tolerance would let a small non-zero reward pass.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};

    use super::{LunarLanderContinuous, LunarLanderDiscrete};
    use crate::box2d::lunar_lander::{
        LunarLanderConfig, LunarLanderContinuousAction, LunarLanderDiscreteAction,
        METADATA_KEY_SHAPING,
    };

    /// The step after a diverged one is refused as a step after a
    /// `Terminated` episode, so the guard recorded the divergence.
    fn assert_refused_as_terminated<O: std::fmt::Debug>(
        next: Result<Snapshot<O>, EnvironmentError>,
    ) {
        match next {
            Err(EnvironmentError::StepAfterEpisodeEnd { status }) => {
                assert_eq!(
                    status,
                    EpisodeStatus::Terminated,
                    "the refusal names the status that ended the episode"
                );
            }
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    /// An engine no step survives: the thrust overflows `f32` and every body
    /// comes back non-finite.
    fn diverging() -> LunarLanderConfig {
        LunarLanderConfig {
            main_engine_power: 1e30,
            ..LunarLanderConfig::default()
        }
    }

    /// The first full-thrust step diverges: `Terminated`, reward `0.0`, the
    /// observation as read, and a finite shaping potential in the metadata.
    #[test]
    fn test_diverged_step_terminates_with_zero_reward() {
        let mut env = LunarLanderContinuous::with_config(diverging()).unwrap();
        env.reset().unwrap();

        let snap = env.step(LunarLanderContinuousAction([1.0, 1.0])).unwrap();
        assert!(
            !snap.observation.is_finite(),
            "the engine must diverge the step, got {:?}",
            snap.observation
        );
        assert_eq!(
            snap.status,
            EpisodeStatus::Terminated,
            "a diverged step ends the episode"
        );
        assert_eq!(snap.reward.0, 0.0, "a diverged step earns nothing");
        let shaping = snap.metadata.as_ref().unwrap().components[METADATA_KEY_SHAPING];
        assert!(shaping.is_finite(), "shaping = {shaping}");
        assert_refused_as_terminated(env.step(LunarLanderContinuousAction([0.0, 0.0])));
    }

    /// The discrete lander shares the step, and the rule with it.
    #[test]
    fn test_diverged_step_terminates_the_discrete_lander() {
        let mut env = LunarLanderDiscrete::with_config(diverging()).unwrap();
        env.reset().unwrap();

        let snap = env.step(LunarLanderDiscreteAction::MainEngine).unwrap();
        assert!(
            !snap.observation.is_finite(),
            "the engine must diverge the step, got {:?}",
            snap.observation
        );
        assert_eq!(
            snap.status,
            EpisodeStatus::Terminated,
            "a diverged step ends the episode"
        );
        assert_eq!(snap.reward.0, 0.0, "a diverged step earns nothing");
        assert_refused_as_terminated(env.step(LunarLanderDiscreteAction::DoNothing));
    }

    /// A step can diverge with every observed value finite: under a gravity
    /// of `-1e38` the lander's speed is finite and its square is not, so the
    /// shaping potential overflows. The reward is what gives it away.
    #[test]
    fn test_a_finite_observation_with_a_non_finite_reward_is_a_diverged_step() {
        let mut env = LunarLanderContinuous::with_config(LunarLanderConfig {
            gravity: -1e38,
            ..LunarLanderConfig::default()
        })
        .unwrap();
        env.reset().unwrap();

        let snap = env.step(LunarLanderContinuousAction([0.0, 0.0])).unwrap();
        assert!(
            snap.observation.is_finite(),
            "this case needs a finite observation, got {:?}",
            snap.observation
        );
        assert_eq!(
            snap.status,
            EpisodeStatus::Terminated,
            "a non-finite reward alone is a diverged step"
        );
        assert_eq!(snap.reward.0, 0.0, "a diverged step earns nothing");
    }

    /// `reset` after a diverged step rebuilds the world: the next episode
    /// starts finite and running.
    #[test]
    fn test_reset_after_a_diverged_step_starts_a_finite_episode() {
        let mut env = LunarLanderContinuous::with_config(diverging()).unwrap();
        env.reset().unwrap();
        let diverged = env.step(LunarLanderContinuousAction([1.0, 1.0])).unwrap();
        assert_eq!(
            diverged.status,
            EpisodeStatus::Terminated,
            "a diverged step ends the episode"
        );

        let fresh = env.reset().unwrap();
        assert!(
            fresh.observation.is_finite(),
            "the rebuilt world reads finite, got {:?}",
            fresh.observation
        );
        assert_eq!(
            fresh.status,
            EpisodeStatus::Running,
            "a reset opens a running episode"
        );
        // No thrust, so this step is an ordinary one.
        let snap = env.step(LunarLanderContinuousAction([0.0, 0.0])).unwrap();
        assert!(
            snap.observation.is_finite() && snap.reward.0.is_finite(),
            "an unpowered step after the reset is finite, reward {}",
            snap.reward.0
        );
        assert_eq!(
            snap.status,
            EpisodeStatus::Running,
            "an unpowered step after the reset runs on"
        );
    }
}

#[cfg(test)]
mod missing_handle_tests {
    //! A handle the environment holds that names nothing is a bug in the
    //! function that built the world, and the step panics on it (ADR 0108).
    //! It used to read as a zero, as no contact, or as nothing to do.
    //!
    //! The handle each test plants is a stale one, not `invalid()`: the
    //! state's own `debug_assert!` sees `invalid()`, and only in a debug
    //! build.
    use rapier2d::prelude::*;
    use rlevo_core::environment::Environment;

    use super::{LunarLanderContinuous, LunarLanderDiscrete};
    use crate::box2d::lunar_lander::{LunarLanderContinuousAction, LunarLanderDiscreteAction};

    /// A lander that was not in the world used to read as a lander at the
    /// origin, at rest.
    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_lunar_lander_discrete_step_panics_on_a_lander_that_is_not_in_the_world() {
        let mut env = LunarLanderDiscrete::default();
        env.reset().expect("reset");
        env.core.state.lander_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(LunarLanderDiscreteAction::DoNothing);
    }

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_lunar_lander_continuous_step_panics_on_a_leg_that_is_not_in_the_world() {
        let mut env = LunarLanderContinuous::default();
        env.reset().expect("reset");
        env.core.state.leg2_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(LunarLanderContinuousAction([0.0, 0.0]));
    }
}

#[cfg(test)]
mod which_body_tests {
    //! Each read of the world uses the body it is about. The tests read the
    //! same quantity straight from the body, by its handle, and compare; each
    //! also shows that another body would have given a different answer, so
    //! that a read moved to the wrong handle fails here.
    // Exact comparison is intentional throughout this test module: each
    // expected value is the same arithmetic on the same `f32`s the
    // environment used, so it is reproduced bit for bit, and a tolerance
    // would let a read from a nearby body pass.
    #![allow(clippy::float_cmp)]

    use rapier2d::prelude::*;
    use rlevo_core::environment::{Environment, EpisodeStatus};

    use crate::box2d::physics::RapierWorld;

    /// Whether the one collider of `body` touches anything, asked of the
    /// world directly.
    fn touching(world: &RapierWorld, body: RigidBodyHandle) -> bool {
        let rb = world.bodies().get(body).expect("the body is in the world");
        world.is_in_contact(rb.colliders()[0])
    }

    fn at(world: &RapierWorld, body: RigidBodyHandle) -> Vector {
        world
            .bodies()
            .get(body)
            .expect("the body is in the world")
            .translation()
    }

    use super::{HELIPAD_X, HELIPAD_Y, LunarLanderContinuous, SCALE, VIEWPORT_H, VIEWPORT_W};
    use crate::box2d::lunar_lander::{LunarLanderConfig, LunarLanderContinuousAction, WindMode};

    const STEP_CAP: usize = 1000;

    /// What an episode showed, for the tests to require.
    #[derive(Default)]
    struct Seen {
        legs_differed: usize,
        leg_down_hull_up: usize,
        ended_out_of_bounds: bool,
        ended_by_hull_contact: bool,
    }

    /// Runs one episode and checks, on every step, each read of the world
    /// against the body it is about.
    fn check_episode(config: LunarLanderConfig, action: [f32; 2]) -> Seen {
        let mut env = LunarLanderContinuous::with_config(config).expect("the config validates");
        env.reset().expect("reset");
        let mut seen = Seen::default();
        for step in 1..=STEP_CAP {
            let snap = env.step(LunarLanderContinuousAction(action)).expect("step");
            let (world, state) = (&env.core.world, &env.core.state);
            let hull = at(world, state.lander_handle);
            let obs = snap.observation.values;

            // The pose in the observation is the hull's.
            assert_eq!(
                obs[0],
                (hull.x - HELIPAD_X) / (VIEWPORT_W / SCALE / 2.0),
                "step {step}: x is the hull's"
            );
            assert_eq!(
                obs[1],
                (hull.y - HELIPAD_Y) / (VIEWPORT_H / SCALE / 2.0),
                "step {step}: y is the hull's"
            );
            // The comparisons above are exact, so a leg need only be
            // somewhere else at all for a pose read from it to fail them.
            for leg in [state.leg1_handle, state.leg2_handle] {
                let leg = at(world, leg);
                assert!(
                    leg.x != hull.x && leg.y != hull.y,
                    "step {step}: a leg is where the hull is, so this tests nothing: \
                     leg {leg:?}, hull {hull:?}"
                );
            }

            // Each leg's flag is that leg's own contact.
            let leg1 = touching(world, state.leg1_handle);
            let leg2 = touching(world, state.leg2_handle);
            assert_eq!(obs[6], f32::from(leg1), "step {step}: leg 1's flag");
            assert_eq!(obs[7], f32::from(leg2), "step {step}: leg 2's flag");
            seen.legs_differed += usize::from(leg1 != leg2);

            // A crash is the hull touching, and out of bounds is where the
            // hull is. A leg touching is neither.
            let hull_down = touching(world, state.lander_handle);
            let hull_out =
                hull.x < 0.0 || hull.x > VIEWPORT_W / SCALE || hull.y > VIEWPORT_H / SCALE;
            seen.leg_down_hull_up += usize::from(leg1 && !hull_down);
            let lost = snap.status == EpisodeStatus::Terminated && snap.reward.0 == -100.0;
            assert_eq!(
                lost,
                hull_down || hull_out,
                "step {step}: the episode is lost exactly when the hull touches the ground \
                 or leaves the world (touching: {hull_down}, out: {hull_out}, leg 1: {leg1})"
            );
            if snap.status != EpisodeStatus::Running {
                seen.ended_out_of_bounds = hull_out;
                seen.ended_by_hull_contact = hull_down;
                break;
            }
        }
        seen
    }

    fn config(wind: WindMode, seed: u64) -> LunarLanderConfig {
        LunarLanderConfig {
            wind_mode: wind,
            seed,
            ..LunarLanderConfig::default()
        }
    }

    /// The observation's pose and contact flags, and the crash, each read
    /// the body they are about, through descents in which the legs touch
    /// down one before the other and before the hull.
    #[test]
    fn test_lunar_lander_reads_the_hull_and_each_leg_as_its_own() {
        let mut total = Seen::default();
        for seed in 0..6 {
            for action in [[0.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.4, 0.6]] {
                let seen = check_episode(config(WindMode::Off, seed), action);
                total.legs_differed += seen.legs_differed;
                total.leg_down_hull_up += seen.leg_down_hull_up;
                total.ended_by_hull_contact |= seen.ended_by_hull_contact;
            }
        }
        assert!(
            total.legs_differed > 0,
            "one leg must touch without the other on some step, or this tests nothing"
        );
        assert!(
            total.leg_down_hull_up > 0,
            "leg 1 must touch while the hull does not on some step, or this tests nothing"
        );
        assert!(
            total.ended_by_hull_contact,
            "some descent must end with the hull on the ground"
        );
    }

    /// The world's edge is tested against the hull's position: an episode
    /// blown sideways is lost on the step the hull crosses, and not on the
    /// step a leg does.
    #[test]
    fn test_lunar_lander_leaves_the_world_where_its_hull_does() {
        for force in [40.0, -40.0] {
            let seen = check_episode(config(WindMode::Constant { force }, 0), [0.6, 0.0]);
            assert!(
                seen.ended_out_of_bounds,
                "a wind of {force} must carry the lander out of the world"
            );
        }
    }
}
