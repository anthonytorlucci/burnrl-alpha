//! `CarRacing` environment: its `Environment` and `Default` implementations.
//!
//! This module wires the `Rapier2D` physics world, the [`Track`] generator, the
//! [`Rasterizer`], and the tile-visit logic into the [`CarRacing`] struct that
//! implements [`Environment`].
//!
//! Physics is integrated at a fixed timestep of `config.dt` (default 1/50 s)
//! via [`RapierWorld::step`](crate::box2d::physics::RapierWorld). Car dynamics
//! are approximated by direct force application:
//!
//! - **Gas**: forward force proportional to `$\text{gas} \times 500 \times \text{car\_density}$`.
//! - **Brake**: opposing force proportional to the current linear velocity scaled
//!   by `$\text{brake} \times 200 \times \text{car\_density}$`.
//! - **Steer**: torque impulse proportional to `$\text{steer} \times \text{speed} \times 2$`, so steering
//!   authority grows with speed.
//! - **Lateral friction**: velocity component perpendicular to the car heading is
//!   damped to prevent unrealistic sliding.
//!
//! Tile visits are detected by a nearest-centre scan on every step, not by
//! physics collision callbacks. A tile can only be counted once per episode.
//!
//! ## Tile-visit sweep proxy
//!
//! Canonical Gymnasium `CarRacing` marks *every* tile a wheel physically touches
//! via a `Box2D` contact stream. rlevo has no cheap contact stream, so a fast car
//! that skips several tiles between steps would leave gaps that a closed loop
//! never revisits — undercounting `tiles_visited` and making completion
//! unreachable. The proxy is a bounded contiguous **sweep**: on each step the
//! tile-index range from the previous `current_tile` to the new nearest tile is
//! marked (see `sweep_visits`), reconstructing "every tile between here and
//! there" including across the start/finish seam. `BOUND` caps the sweep to the
//! maximum plausible per-step tile advance given the physics speed ceiling, so a
//! spurious nearest-jump (self-intersection) or backward motion cannot mark the
//! whole track.
//!
//! rlevo keeps its own coverage-threshold termination
//! (`$\text{tiles\_visited} \geq \text{lap\_complete\_percent} \times \text{total\_tiles}$`) rather than gym's
//! re-cross-tile-0 rule. In canonical Gymnasium, `CarRacing` resets a few
//! physics steps *before* the agent re-crosses the start/finish tile whenever
//! not every tile has been visited, so the lap-completion check races the
//! reset and rarely gets a chance to evaluate true — a known upstream
//! limitation (Gymnasium issue #1269) that makes `lap_complete_percent` a
//! near-no-op in practice. rlevo's threshold check runs every step against
//! `tiles_visited` directly, so it isn't subject to that race. The
//! sweep makes laps *reachable in principle*; it does not make them *easy*:
//! a lap at full gas takes about ten seconds, and a policy must steer the
//! car round the track to cover it.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rapier2d::prelude::*;
use rlevo_core::base::Action;
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::reward::ScalarReward;

use crate::box2d::physics::RapierWorld;
use rlevo_core::episode::EpisodeGuard;

use super::action::CarRacingAction;
use super::config::CarRacingConfig;
use super::observation::CarRacingObservation;
use super::rasterizer::{FRAME_SIZE, Rasterizer};
use super::state::CarRacingState;
use super::track::{Track, TrackTile};

/// Viewport width in world units.
const VIEWPORT_W: f32 = 600.0 / 30.0;
/// Car half-width.
const CAR_W: f32 = 2.0 / 30.0;
/// Car half-height.
const CAR_H: f32 = 4.0 / 30.0;
/// The car body's linear damping, per second.
const LINEAR_DAMPING: f32 = 0.3;
/// The speed full gas settles at, in world units per second: about a lap of
/// the default track (radius about 30 units) in ten seconds, half an
/// episode of 1,000 steps at `dt = 1/50`.
const TOP_SPEED: f32 = 20.0;
/// The tightest turn, at full lock, as a radius in world units: about two
/// road widths, tighter than the track's curves.
const MIN_TURN_RADIUS: f32 = 3.0;
/// Where the four wheels are mounted, in the car body's frame: front left,
/// front right, rear left, rear right.
const WHEEL_MOUNTS: [[f32; 2]; 4] = [
    [-CAR_W - 0.05, CAR_H * 0.7],
    [CAR_W + 0.05, CAR_H * 0.7],
    [-CAR_W - 0.05, -CAR_H * 0.7],
    [CAR_W + 0.05, -CAR_H * 0.7],
];
/// A wheel's density as a fraction of the body's: 0.0001 at the default
/// `car_density` of 0.001. Tied to the body's so that the wheels weigh the
/// same share of the car at any density; the controls push the body alone,
/// and wheels that outweighed it would be thrown about by those pushes.
const WHEEL_DENSITY_RATIO: f32 = 0.1;

/// `CarRacing` reinforcement learning environment.
///
/// A top-down 2D car racing environment. The agent receives a `$96 \times 96$` RGB pixel
/// observation and outputs steering, gas, and brake controls.
///
/// # Episode lifecycle
///
/// - `reset()` generates a new procedural track.
/// - `step(action)` applies car controls and advances physics.
/// - `Terminated` when the car visits `$\geq 95\%$` of track tiles.
/// - `Truncated` after `config.max_steps` steps.
/// - Either ending closes the episode: a further [`step`](Environment::step)
///   returns [`EnvironmentError::StepAfterEpisodeEnd`] until [`reset`](Environment::reset)
///   is called — see the [`EpisodeGuard`] field.
///
/// # Observation (`$96 \times 96 \times 3$`)
///
/// Pixel rendering of the track from a top-down view centred on the car.
///
/// # Action (3 dims, D5: asymmetric bounds)
///
/// `$\text{steer} \in [-1, 1]$`, `$\text{gas} \in [0, 1]$`, `$\text{brake} \in [0, 1]$`.
#[derive(Debug)]
pub struct CarRacing {
    world: RapierWorld,
    state: CarRacingState,
    track: Track,
    config: CarRacingConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the episode ended. Neither ending is
    /// self-limiting: `lap_complete` is a latched flag that stays set, so an
    /// unguarded post-terminal step keeps re-emitting `Terminated`, and
    /// `steps >= max_steps` keeps holding, so past the cap every further step
    /// re-emits `Truncated` while still advancing the physics world and the step
    /// counter past the budget the caller asked for.
    guard: EpisodeGuard,
}

impl CarRacing {
    /// Create with an explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g. fewer
    /// than three `track_n_checkpoints`, a non-positive `track_width`,
    /// `lap_complete_percent` outside `(0, 1]`, or a non-negative
    /// `frame_penalty`).
    pub fn with_config(config: CarRacingConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let track = Track::generate(&config, &mut rng);
        let mut env = Self {
            world: RapierWorld::new(Vector::new(0.0, 0.0), config.dt),
            state: CarRacingState {
                car_handle: RigidBodyHandle::invalid(),
                wheel_handles: [RigidBodyHandle::invalid(); 4],
                current_tile: None,
                tiles_visited: 0,
                total_tiles: track.tiles.len(),
                lap_complete: false,
            },
            track,
            config,
            rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        };
        env.build_world();
        Ok(env)
    }

    fn build_world(&mut self) {
        self.world = RapierWorld::new(Vector::new(0.0, self.config.gravity), self.config.dt);

        let [sx, sy] = self.track.start_pos;
        let angle = self.track.start_angle;

        // Car body
        let car_rb = self.world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(sx, sy))
                .rotation(angle)
                .linear_damping(LINEAR_DAMPING)
                .angular_damping(1.0),
        );
        self.world.add_collider(
            ColliderBuilder::cuboid(CAR_W, CAR_H)
                .density(self.config.car_density)
                .friction(self.config.friction),
            car_rb,
        );
        self.state.car_handle = car_rb;

        // 4 wheels (simplified as small boxes attached to car)
        for (i, off) in WHEEL_MOUNTS.iter().enumerate() {
            let wx = sx + off[0] * angle.cos() - off[1] * angle.sin();
            let wy = sy + off[0] * angle.sin() + off[1] * angle.cos();
            let wheel_rb = self.world.add_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(wx, wy))
                    .rotation(angle),
            );
            self.world.add_collider(
                ColliderBuilder::cuboid(0.02, 0.04)
                    .density(self.config.car_density * WHEEL_DENSITY_RATIO)
                    .friction(self.config.friction),
                wheel_rb,
            );
            // Fixed joint to car body
            let joint = FixedJointBuilder::new()
                .local_anchor1(Vector::new(off[0], off[1]))
                .local_anchor2(Vector::ZERO);
            self.world.add_joint(joint, car_rb, wheel_rb, true);
            self.state.wheel_handles[i] = wheel_rb;
        }

        // Tile visits are detected via nearest_tile() position query, not physics contacts.
        self.state.current_tile = None;
        self.state.tiles_visited = 0;
        self.state.lap_complete = false;
        self.steps = 0;
    }

    /// Applies one step's controls to the car body.
    ///
    /// Each control is stated as what it does to the car's motion, and the
    /// push it takes is worked out from the car's real mass and rotational
    /// inertia (the body and the four wheels it carries), so the controls do
    /// not depend on the car's density:
    ///
    /// - **gas** accelerates the car forward, so that full gas settles at
    ///   [`TOP_SPEED`] against the body's linear damping (the wheels have
    ///   none, so the thrust is sized by the body's mass alone);
    /// - **steer** sets the rate the car turns at, `steer` times its forward
    ///   speed over [`MIN_TURN_RADIUS`]: a bicycle turning at a radius no
    ///   tighter than that;
    /// - **brake** and the **lateral grip** that keeps the car from drifting
    ///   decay the velocity, the brake all of it and the grip its sideways
    ///   part.
    ///
    /// The two decays are velocity-proportional. A gain `k` on a mass `m`
    /// decays the velocity at the rate `k / m`, and applied as a force `-k v`
    /// an explicit step multiplies the velocity by `1 - (k / m) dt`. For this
    /// car the grip's `(k / m) dt` is about 160, so the velocity would flip
    /// sign and grow a hundredfold every step, from rounding noise even with
    /// no action, until the world was non-finite. So each is applied as its
    /// exact decay over the step, an impulse that takes the velocity to
    /// `v exp(-(k / m) dt)`: the same rate, stable for any value.
    ///
    /// Thrust and steering are sized from the mass and inertia for the same
    /// reason. Sized as fixed forces they would be fixed accelerations of
    /// tens of thousands of units per second squared on a body this light,
    /// and a steering torque that spins it faster than its wheel joints can
    /// follow.
    fn apply_controls(&mut self, action: &CarRacingAction) {
        let dt = self.config.dt;
        let density = self.config.car_density;
        // The assembly the controls move: the body and its four wheels, the
        // wheels' inertia taken about the body's centre.
        let wheels: Vec<(f32, f32)> = self
            .state
            .wheel_handles
            .iter()
            .zip(WHEEL_MOUNTS)
            .map(|(handle, [mx, my])| {
                let wheel = self.world.body(*handle);
                let m = wheel.mass();
                let own = wheel.mass_properties().local_mprops.principal_inertia();
                (m, own + m * (mx * mx + my * my))
            })
            .collect();
        let car = self.world.body_mut(self.state.car_handle);
        let mass = car.mass() + wheels.iter().map(|(m, _)| m).sum::<f32>();
        let inertia = car.mass_properties().local_mprops.principal_inertia()
            + wheels.iter().map(|(_, i)| i).sum::<f32>();
        let angle = car.rotation().angle();
        let forward = Vector::new(-angle.sin(), angle.cos());
        let right = Vector::new(angle.cos(), angle.sin());
        // The fraction of a velocity a decay at gain `gain` removes over
        // the step, as a negative factor.
        let removed = |gain: f32| {
            if mass > 0.0 {
                (-(gain / mass) * dt).exp() - 1.0
            } else {
                0.0
            }
        };

        // Gas → forward acceleration, settling at `TOP_SPEED` at full gas:
        // the damping that balances it acts on the body alone, so the
        // thrust is sized by the body's mass, not the assembly's.
        car.add_force(
            forward * (action.gas() * TOP_SPEED * LINEAR_DAMPING * car.mass()),
            true,
        );

        // Brake → opposing velocity
        let vel = car.linvel();
        car.apply_impulse(
            vel * (removed(action.brake() * 200.0 * density) * mass),
            true,
        );

        // Steer → turn rate, set for the step: the angular impulse that
        // takes the car from its turn rate to the one steering asks for.
        let target = action.steer() * vel.dot(forward) / MIN_TURN_RADIUS;
        car.apply_torque_impulse(inertia * (target - car.angvel()), true);

        // Lateral grip (prevent drifting), on the velocity the brake left
        let lateral_vel = car.linvel().dot(right);
        car.apply_impulse(
            right * (lateral_vel * removed(300.0 * density) * mass),
            true,
        );
    }

    fn update_tile_visits(&mut self) -> f32 {
        let at = self.world.body(self.state.car_handle).translation();
        let pos = [at.x, at.y];

        let Some(nearest) = self.track.nearest_tile(pos) else {
            return 0.0;
        };

        let total = self.state.total_tiles;
        // Max plausible per-step tile advance given the physics speed ceiling: an eighth of the
        // loop, clamped to a sane [3, 16] band. The final `.min((total-1)/2)` enforces
        // `bound < total/2`, on which the forward/backward disambiguation relies: a backward move
        // has `$\text{forward\_gap} \approx \text{total}$`, so it must never fall inside
        // `1..=bound`. Without this cap a tiny loop (e.g.
        // `$\text{total}=5 \Rightarrow \text{bound}=3 > 2.5$`) would let a reverse step be scored
        // as forward progress.
        let bound = (total / 8).clamp(3, 16).min(total.saturating_sub(1) / 2);
        let prev = self.state.current_tile;

        // `sweep_visits` is the single source of truth for both the newly-marked
        // count and whether a genuine forward step (or first acquisition)
        // occurred; `current_tile` advances only when it did.
        let (newly, advanced) = sweep_visits(prev, nearest, total, bound, &mut self.track.tiles);
        self.state.tiles_visited += newly;
        if advanced {
            self.state.current_tile = Some(nearest);
        }

        // validate() guarantees total_tiles >= 5, so this only documents the
        // reliance; total_tiles is refreshed in reset() after regeneration.
        debug_assert!(total > 0, "total_tiles must be positive");
        let per_tile = self.config.lap_reward / total as f32;
        let tile_reward = newly as f32 * per_tile;

        let lap_threshold = (self.config.lap_complete_percent * total as f32) as usize;
        if self.state.tiles_visited >= lap_threshold {
            self.state.lap_complete = true;
        }
        tile_reward
    }

    /// Rasterize the `$96 \times 96 \times 3$` pixel observation for `state` from the live world.
    ///
    /// This is the environment's emission model: it reads the
    /// car pose from `state` and the world it indexes into, draws the track
    /// tiles and the car into a fresh per-frame [`Rasterizer`], and moves the
    /// buffer out into the observation. It is recomputed on demand each
    /// `reset()` / `step()`, not cached on the state.
    fn render_frame(&self, state: &CarRacingState) -> CarRacingObservation {
        let car = self.world.body(state.car_handle);
        let car_pos = [car.translation().x, car.translation().y];
        let car_angle = car.rotation().angle();

        // The rasterizer is a per-frame scratch buffer, so it lives as a local
        // here rather than as env state — this keeps the sensor `&self`.
        let mut rasterizer = Rasterizer::new();

        // Background: green grass
        rasterizer.clear([102, 204, 102]);

        let scale = FRAME_SIZE as f32 / VIEWPORT_W;
        let cx = FRAME_SIZE as f32 / 2.0;
        let cy = FRAME_SIZE as f32 / 2.0;

        // Helper: transform world coords to pixel coords (camera follows car)
        let to_pixel = |wx: f32, wy: f32| -> [f32; 2] {
            let dx = wx - car_pos[0];
            let dy = wy - car_pos[1];
            [cx + dx * scale, cy + dy * scale]
        };

        // Draw road tiles
        for tile in &self.track.tiles {
            let px_verts: Vec<[f32; 2]> =
                tile.vertices.iter().map(|v| to_pixel(v[0], v[1])).collect();
            rasterizer.fill_polygon(&px_verts, tile.color);
        }

        // Draw car (white rectangle)
        let car_corners_world = [
            [-CAR_W, -CAR_H],
            [CAR_W, -CAR_H],
            [CAR_W, CAR_H],
            [-CAR_W, CAR_H],
        ];
        let car_px: Vec<[f32; 2]> = car_corners_world
            .iter()
            .map(|&[lx, ly]| {
                let wx = car_pos[0] + lx * car_angle.cos() - ly * car_angle.sin();
                let wy = car_pos[1] + lx * car_angle.sin() + ly * car_angle.cos();
                to_pixel(wx, wy)
            })
            .collect();
        rasterizer.fill_polygon(&car_px, [255, 255, 255]);

        // PERF(#115): zero-copy hand-off — move the rasterizer's buffer into the
        // observation instead of copying it. The residual cost is one Box->Arc
        // header-prepend copy in `from_boxed` (an `Arc` must prepend a refcount
        // header, so the box allocation cannot be reused).
        CarRacingObservation::from_boxed(rasterizer.take_pixels())
    }

    /// Borrow the internal physics state for in-crate invariant tests.
    #[cfg(test)]
    pub(crate) fn state_for_test(&self) -> &CarRacingState {
        &self.state
    }

    /// Mutably borrow the internal physics state for in-crate invariant tests.
    #[cfg(test)]
    pub(crate) fn state_for_test_mut(&mut self) -> &mut CarRacingState {
        &mut self.state
    }
}

impl Default for CarRacing {
    /// Construct a `CarRacing` environment with default configuration and seed 0.
    ///
    /// Use [`CarRacing::with_config`] to control the seed and other parameters.
    fn default() -> Self {
        Self::with_config(CarRacingConfig::default()).expect("default config must validate")
    }
}

impl CarRacing {
    /// Emit the `$96 \times 96 \times 3$` pixel frame of the current state by
    /// rasterizing the live world.
    fn observe(&self) -> CarRacingObservation {
        self.render_frame(&self.state)
    }
}

impl Environment for CarRacing {
    type ObservationType = CarRacingObservation;
    type ActionType = CarRacingAction;

    /// Generates a fresh procedural track, rebuilds the physics world, and
    /// returns the first snapshot of a new episode.
    ///
    /// The track is drawn from the environment's persistent RNG, so the stream
    /// **advances** across resets and successive episodes race different tracks.
    /// Tile-visit bookkeeping, the step counter and the episode guard are all
    /// cleared, so a terminated or truncated environment becomes steppable again.
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`. Track generation and world
    /// construction cannot fail once the config has validated.
    fn reset(&mut self) -> Result<Snapshot<CarRacingObservation>, EnvironmentError> {
        self.guard.reset();
        self.track = Track::generate(&self.config, &mut self.rng);
        self.state.total_tiles = self.track.tiles.len();
        self.build_world();
        let obs = self.observe();
        debug_assert!(
            self.state.is_valid(),
            "CarRacingState invariant violated after reset"
        );
        debug_assert!(
            std::iter::once(self.state.car_handle)
                .chain(self.state.wheel_handles)
                .all(|handle| self.world.bodies().get(handle).is_some()),
            "CarRacing's car or a wheel is not in the world after reset"
        );
        debug_assert!(
            self.world.motion_is_finite(),
            "CarRacing's car is not finite after reset"
        );
        Ok(Snapshot::running(obs, ScalarReward(0.0)))
    }

    /// Applies the car controls, advances the physics world by one fixed
    /// timestep, and returns the resulting snapshot.
    ///
    /// Gas, brake, steer and lateral friction are turned into forces on the car
    /// body, the world is integrated by `config.dt`, then the tile-visit sweep
    /// marks newly covered tiles and pays `lap_reward / total_tiles` for each.
    /// The step reward is that tile reward plus the constant `frame_penalty`.
    /// The episode is `Terminated` once `tiles_visited` reaches
    /// `$\text{lap\_complete\_percent} \times \text{total\_tiles}$`, and `Truncated` once `steps`
    /// reaches `config.max_steps`. A step that leaves a body of the world
    /// non-finite is `Terminated` with a reward of `0.0` (ADR 0107).
    ///
    /// # Errors
    ///
    /// - [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already
    ///   ended (lap completed or step budget exhausted); call
    ///   [`reset`](Environment::reset) first.
    /// - [`EnvironmentError::InvalidAction`] if `action` violates the asymmetric
    ///   bounds `$\text{steer} \in [-1, 1]$`, `$\text{gas} \in [0, 1]$`, `$\text{brake} \in [0, 1]$`.
    ///
    /// # Panics
    ///
    /// Panics if a handle the environment holds names nothing in its world.
    /// Only a bug in the function that builds the world can cause that
    /// (ADR 0108).
    fn step(
        &mut self,
        action: CarRacingAction,
    ) -> Result<Snapshot<CarRacingObservation>, EnvironmentError> {
        // Guard first — ahead of the action check, the force application, the
        // world integration, the step counter and the tile-visit sweep. Whether
        // the episode is over is a call-sequence fact independent of the action's
        // validity, and a rejected step must leave the physics world, `steps` and
        // the tile bookkeeping exactly as the terminal step left them.
        self.guard.check()?;

        // D5: validate asymmetric bounds
        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "CarRacingAction invalid: steer={}, gas={}, brake={}",
                action.steer(),
                action.gas(),
                action.brake()
            )));
        }

        self.apply_controls(&action);
        self.world.step();
        self.steps += 1;

        // A diverged step ends the episode with no reward (ADR 0107). The
        // frame is bytes and cannot show it, so the world is asked: a car
        // with no finite pose would be drawn as an empty frame and stepped on.
        // The tile sweep is skipped, since the car is nowhere.
        let diverged = !self.world.motion_is_finite();
        let reward = if diverged {
            0.0
        } else {
            self.update_tile_visits() + self.config.frame_penalty
        };

        let status = if diverged || self.state.lap_complete {
            EpisodeStatus::Terminated
        } else if self.steps >= self.config.max_steps {
            EpisodeStatus::Truncated
        } else {
            EpisodeStatus::Running
        };

        let obs = self.observe();
        debug_assert!(
            self.state.is_valid(),
            "CarRacingState invariant violated after step"
        );
        // Single exit: one snapshot is built, and the guard is fed that
        // snapshot's own status, so the two cannot disagree.
        let snap = Snapshot {
            observation: obs,
            reward: ScalarReward(reward),
            status,
            metadata: None,
        };
        self.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// Scene rendering
// ---------------------------------------------------------------------------

/// Draws the observation the agent receives: the `$96 \times 96$` RGB frame,
/// rasterized again from the live world through `&self`, row 0 at the top.
/// It costs one rasterization per drawn frame, since the environment keeps no
/// copy of its last observation.
impl rlevo_core::render::SceneSource for CarRacing {
    fn scene(&self) -> rlevo_core::render::Scene {
        let frame = self.observe();
        let side = u32::try_from(FRAME_SIZE).expect("the frame side fits a u32");
        let image = rlevo_core::render::Image::rgb24(side, side, frame.pixels.to_vec())
            .expect("an observation holds FRAME_SIZE × FRAME_SIZE × 3 bytes");
        rlevo_core::render::Scene::new().with_image("frame", image)
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Image, Primitive, SceneSource};

    use super::{CarRacing, CarRacingConfig, FRAME_SIZE};
    use crate::box2d::car_racing::CarRacingAction;

    fn image(env: &CarRacing) -> Image {
        match env.scene().parts().next() {
            Some(("frame", Primitive::Image { image, .. })) => image.clone(),
            other => panic!("expected one image part, got {other:?}"),
        }
    }

    /// The scene is the observation of the step it follows, byte for byte.
    #[test]
    fn the_frame_is_the_observation_at_each_step() {
        let mut env = CarRacing::with_config(CarRacingConfig::default()).expect("valid config");
        let snap = env.reset().expect("reset");
        let frame = image(&env);
        let side = u32::try_from(FRAME_SIZE).expect("small");
        assert_eq!((frame.width(), frame.height()), (side, side));
        assert_eq!(frame.rgb(), &snap.observation.pixels[..]);
        for _ in 0..20 {
            let snap = env.step(CarRacingAction::new(0.3, 1.0, 0.0)).expect("step");
            assert_eq!(image(&env).rgb(), &snap.observation.pixels[..]);
        }
    }

    /// Drawing every step leaves the trajectory as it is.
    #[test]
    fn drawing_does_not_change_the_dynamics() {
        let config = CarRacingConfig::default();
        let mut drawn = CarRacing::with_config(config.clone()).expect("valid config");
        let mut plain = CarRacing::with_config(config).expect("valid config");
        drawn.reset().expect("reset");
        plain.reset().expect("reset");
        for _ in 0..20 {
            let _ = drawn.scene();
            let action = CarRacingAction::new(-0.2, 0.8, 0.0);
            let a = drawn.step(action.clone()).expect("step");
            let b = plain.step(action).expect("step");
            assert_eq!(a.observation.pixels, b.observation.pixels);
            assert_eq!(a.reward.value().to_bits(), b.reward.value().to_bits());
        }
    }
}

/// Marks the tiles newly covered by a forward step from `prev` to `nearest`
/// along the closed tile loop.
///
/// Returns `(newly_marked, advanced)`: the number of tiles flipped from
/// unvisited to visited on this call, and whether a genuine forward step (or
/// first acquisition) occurred — the caller advances `current_tile` iff
/// `advanced`. This makes the function the single source of truth for both the
/// count and the advancement decision.
///
/// This is rlevo's proxy for gym's per-contact tile marking: because the
/// physics layer exposes no cheap contact stream, a step that carries the car
/// across several ordered tiles is reconstructed as the contiguous index range
/// `prev+1 ..= nearest` (modulo `total`, so it spans the start/finish seam).
///
/// Marking is bounded to genuine forward progress:
/// - `prev == None` (first acquisition): mark `nearest` alone; `advanced`.
/// - `forward_gap == 0` (same tile / stationary): mark nothing; not advanced.
/// - `1 <= forward_gap <= bound`: mark the whole contiguous range once;
///   `advanced`.
/// - `forward_gap > bound`: mark nothing, not advanced — either a spurious
///   nearest-jump across a self-intersection, or backward motion (where
///   `$\text{forward\_gap} \approx \text{total}$`); neither is real forward coverage. This
///   disambiguation relies on the caller's `bound < total/2`.
///
/// Pure: integer/flag math only, no RNG and no physics, so it is unit-testable
/// on synthetic index sequences. Each tile flips at most once, preserving the
/// `tiles_visited <= total_tiles` invariant when the caller adds the count.
fn sweep_visits(
    prev: Option<usize>,
    nearest: usize,
    total: usize,
    bound: usize,
    tiles: &mut [TrackTile],
) -> (usize, bool) {
    let Some(prev) = prev else {
        // First acquisition: mark the single nearest tile.
        let newly = usize::from(!tiles[nearest].visited);
        tiles[nearest].visited = true;
        return (newly, true);
    };

    let forward_gap = (nearest + total - prev) % total;
    if forward_gap == 0 || forward_gap > bound {
        return (0, false);
    }

    let mut newly = 0;
    for step in 1..=forward_gap {
        let k = (prev + step) % total;
        if !tiles[k].visited {
            tiles[k].visited = true;
            newly += 1;
        }
    }
    (newly, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::base::Observation;
    use std::sync::Arc;

    /// Creates a default seeded `CarRacing` environment for use in tests.
    fn make_env() -> CarRacing {
        CarRacing::with_config(CarRacingConfig::default()).expect("valid config")
    }

    // ── post-terminal step guard (ADR 0044) ──────────────────────────────────

    /// Step budget for the guard tests. Each step rasterizes a `$96 \times 96 \times 3$` frame, so
    /// the budget is kept tiny; truncation is a pure step-counter fact and does not depend on how
    /// far the car actually gets.
    const GUARD_MAX_STEPS: usize = 3;

    /// A legal no-op action: `steer = 0`, `gas = 0`, `brake = 0` all sit inside
    /// the D5 asymmetric bounds, so any rejection of it is on call-sequence
    /// grounds alone.
    fn coast() -> CarRacingAction {
        CarRacingAction::new(0.0, 0.0, 0.0)
    }

    /// Environment whose episodes truncate after [`GUARD_MAX_STEPS`] steps.
    ///
    /// Truncation is the terminal these tests drive to: `Terminated` needs
    /// `lap_complete`, which a constant-control policy does not reach, since
    /// it cannot follow the track's curves. The lap-complete path is covered
    /// separately by
    /// [`lap_completes_via_scripted_contiguous_sweep`], which teleports rather
    /// than drives.
    fn truncating_env() -> CarRacing {
        let config = CarRacingConfig {
            max_steps: GUARD_MAX_STEPS,
            ..Default::default()
        };
        CarRacing::with_config(config).expect("valid config")
    }

    /// Coasts until the step budget runs out and returns the truncated snapshot.
    fn drive_to_truncation(env: &mut CarRacing) -> Snapshot<CarRacingObservation> {
        env.reset().expect("reset must succeed");
        let mut snap = env.step(coast()).expect("first step must succeed");
        while !snap.status.is_done() {
            snap = env
                .step(coast())
                .expect("step must succeed while the episode is running");
        }
        snap
    }

    #[test]
    /// `CarRacing` satisfies the shared post-terminal conformance check: once the
    /// step budget is exhausted, a further `step()` with a *legal* action fails
    /// with `StepAfterEpisodeEnd` carrying the status that ended the episode.
    fn rejects_post_terminal_step() {
        let mut env = truncating_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_truncation, coast());
    }

    #[test]
    /// The same contract on the other terminal: a completed lap latches
    /// `lap_complete`, so an unguarded post-terminal step would keep re-emitting
    /// `Terminated`. The lap is reached by teleporting the car across the tile
    /// centres in order — the physics cannot carry it round — and the sweep runs
    /// through the real `update_tile_visits`.
    fn rejects_post_terminal_step_after_lap_completion() {
        let mut env = make_env();
        assert_rejects_post_terminal_step(
            &mut env,
            |env| {
                env.reset().expect("reset must succeed");
                let total = env.state_for_test().total_tiles();
                let car = env.state_for_test().car_handle();
                for i in 0..total {
                    let centre = env.track.tiles[i].centre;
                    if let Some(body) = env.world.bodies_mut().get_mut(car) {
                        body.set_translation(Vector::new(centre[0], centre[1]), true);
                    }
                    env.update_tile_visits();
                }
                env.step(coast())
                    .expect("the lap-closing step must succeed")
            },
            coast(),
        );
    }

    #[test]
    /// Regression for what the guard removes: past `max_steps` the truncation predicate keeps
    /// holding, so an unguarded post-terminal step would advance the physics world and the step
    /// counter past the budget the caller asked for while re-emitting `Truncated`. A rejected step
    /// must mutate nothing — the step counter, the tile bookkeeping, the guard, and the rendered
    /// frame (all `$96 \times 96 \times 3$` bytes of it) must be exactly as the terminal step left
    /// them.
    fn post_terminal_step_does_not_mutate_state() {
        let mut env = truncating_env();
        let terminal = drive_to_truncation(&mut env);
        let ended = terminal.status;
        assert_eq!(
            ended,
            EpisodeStatus::Truncated,
            "the step budget must truncate the episode"
        );

        let steps_at_end = env.steps;
        let visited_at_end = env.state_for_test().tiles_visited();
        let tile_at_end = env.state_for_test().current_tile();
        let frame_at_end = Arc::clone(&terminal.observation.pixels);

        let err = env
            .step(coast())
            .expect_err("a step after truncation must return Err, not another snapshot");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, ended,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.steps, steps_at_end,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            env.state_for_test().tiles_visited(),
            visited_at_end,
            "a rejected step must not mark further tiles"
        );
        assert_eq!(
            env.state_for_test().current_tile(),
            tile_at_end,
            "a rejected step must not advance the current tile"
        );
        assert_eq!(
            env.guard.status(),
            ended,
            "a rejected step must not reopen the episode"
        );
        // The frame is a pure function of the world pose and the tile colours, so
        // an unchanged frame is direct evidence the physics world did not step.
        let frame_after = env.observe();
        assert!(
            *frame_after.pixels == *frame_at_end,
            "a rejected step must not advance the physics world (frame changed)"
        );
    }

    #[test]
    /// `reset()` re-opens a finished episode, so a latched guard cannot strand
    /// the environment for the rest of the run.
    fn reset_reopens_finished_episode() {
        let mut env = truncating_env();
        drive_to_truncation(&mut env);
        assert!(
            env.step(coast()).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        let first = env.reset().expect("reset must succeed after truncation");
        assert!(
            !first.status.is_done(),
            "a fresh episode must not start done"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );

        let snap = env
            .step(coast())
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    fn test_obs_shape() {
        assert_eq!(CarRacingObservation::SHAPE, [96, 96, 3]);
    }

    #[test]
    fn test_reset_returns_running() {
        let mut env = make_env();
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
    }

    #[test]
    fn test_d5_negative_gas() {
        let mut env = make_env();
        env.reset().unwrap();
        let bad = CarRacingAction::new(0.0, -0.1, 0.0);
        assert!(env.step(bad).is_err(), "D5: negative gas must error");
    }

    #[test]
    fn test_frame_penalty_every_step() {
        let mut env = make_env();
        env.reset().unwrap();
        let total = env.state_for_test().total_tiles();
        let before = env.state_for_test().tiles_visited();
        let snap = env.step(CarRacingAction::new(0.0, 0.0, 0.0)).unwrap();
        let reward: f32 = (snap.reward).into();
        let newly = env.state_for_test().tiles_visited() - before;

        // Reward decomposes exactly as: newly-marked tiles `$\times$` per-tile reward (lap_reward /
        // total_tiles) plus the constant frame penalty.
        let config = CarRacingConfig::default();
        let per_tile = config.lap_reward / total as f32;
        let expected = newly as f32 * per_tile + config.frame_penalty;
        assert!(
            (reward - expected).abs() < 1e-4,
            "reward must equal newly * per_tile + frame_penalty; \
             got {reward}, expected {expected} (newly={newly})"
        );
    }

    #[test]
    fn test_track_tile_count() {
        let env = make_env();
        assert!(
            env.track.tiles.len() >= 50,
            "track must have at least 50 tiles"
        );
    }

    #[test]
    fn test_determinism() {
        let cfg = CarRacingConfig {
            seed: 5,
            ..Default::default()
        };
        let action = CarRacingAction::new(0.1, 0.5, 0.0);

        let run = |a: &CarRacingAction| {
            let mut env = CarRacing::with_config(cfg.clone()).expect("valid config");
            env.reset().unwrap();
            let mut reward_sum = 0.0f32;
            for _ in 0..5 {
                if let Ok(snap) = env.step(a.clone()) {
                    let r: f32 = (snap.reward).into();
                    reward_sum += r;
                }
            }
            reward_sum
        };

        let a = run(&action);
        let b = run(&action);
        assert!(
            (a - b).abs() < 1e-4,
            "determinism: same seed + actions must give same reward sum"
        );
    }

    /// Regression (ADR 0037): the gas force applied by `apply_controls` via
    /// `car.add_force(forward * thrust, true)` must live exactly one step.
    /// Rapier accumulates forces added through `add_force`/`add_torque` in a
    /// `user_force`/`user_torque` term; Rapier 0.32's own doc comment claims
    /// this is auto-cleared each step, but checking against Rapier's actual
    /// source showed it is not — every env that steers this way, including
    /// this one, was integrating a monotonically growing force step over
    /// step. A single gas kick followed by an idle step (gas = 0) must not
    /// keep accelerating the car — with the accumulation bug the forward
    /// `user_force` persisted, so the idle step re-applied the full gas
    /// thrust and roughly doubled the speed; with `RapierWorld::step()` now
    /// clearing forces and torques every step (fixed once in the shared step
    /// loop, paired with re-tuned per-env force constants), the idle step
    /// only shows small joint-settling drift.
    ///
    /// The window is two steps, which is all the check needs.
    #[test]
    fn test_gas_force_does_not_persist_into_idle_step() {
        let mut env = make_env();
        env.reset().unwrap();

        let speed = |e: &CarRacing| -> f32 {
            e.world
                .bodies()
                .get(e.state.car_handle)
                .map_or(0.0, |b| b.linvel().length())
        };

        // One-shot gas kick → forward motion occurs.
        env.step(CarRacingAction::new(0.0, 0.01, 0.0)).unwrap();
        let kicked: f32 = speed(&env);
        assert!(kicked > 0.0, "gas kick should move the car");

        // One idle step (no gas). The velocity change must be far smaller than
        // the kick itself: with the bug the persisted force would add another
        // ~kicked, roughly doubling speed. Correct physics shows only settling.
        env.step(CarRacingAction::new(0.0, 0.0, 0.0)).unwrap();
        let idle: f32 = speed(&env);
        assert!(
            idle < kicked * 1.5,
            "speed jumped from {kicked} to {idle} on an unactuated step \
             (gas force persisted?)"
        );
    }

    // -- sweep_visits: pure, synthetic index sequences (no physics) ----------

    /// Builds `n` unvisited placeholder tiles (geometry irrelevant to the sweep).
    fn dummy_tiles(n: usize) -> Vec<TrackTile> {
        (0..n)
            .map(|_| TrackTile {
                vertices: [[0.0; 2]; 4],
                centre: [0.0; 2],
                color: [0, 0, 0],
                visited: false,
            })
            .collect()
    }

    #[test]
    fn sweep_first_acquisition_marks_nearest() {
        let mut tiles = dummy_tiles(10);
        assert_eq!(sweep_visits(None, 4, 10, 4, &mut tiles), (1, true));
        assert!(tiles[4].visited);
        // Re-acquiring an already-visited tile counts zero but still advances.
        assert_eq!(sweep_visits(None, 4, 10, 4, &mut tiles), (0, true));
    }

    #[test]
    fn sweep_forward_run_crosses_seam() {
        let mut tiles = dummy_tiles(10);
        tiles[8].visited = true; // prior position
        // prev=8, nearest=1 → forward_gap = (1 + 10 - 8) % 10 = 3 → mark 9, 0, 1.
        assert_eq!(sweep_visits(Some(8), 1, 10, 4, &mut tiles), (3, true));
        assert!(tiles[9].visited && tiles[0].visited && tiles[1].visited);
    }

    #[test]
    fn sweep_marks_contiguous_range_once() {
        let mut tiles = dummy_tiles(10);
        // prev=2, nearest=5, gap=3 → mark 3, 4, 5.
        assert_eq!(sweep_visits(Some(2), 5, 10, 4, &mut tiles), (3, true));
        assert!(tiles[3].visited && tiles[4].visited && tiles[5].visited);
        // Sweeping the same range again marks nothing new but still advances.
        assert_eq!(sweep_visits(Some(2), 5, 10, 4, &mut tiles), (0, true));
    }

    #[test]
    fn sweep_far_jump_beyond_bound_marks_nothing() {
        let mut tiles = dummy_tiles(10);
        // prev=0, nearest=7, gap=7 > bound=3 → spurious jump, mark nothing.
        assert_eq!(sweep_visits(Some(0), 7, 10, 3, &mut tiles), (0, false));
        assert!(tiles.iter().all(|t| !t.visited));
    }

    #[test]
    fn sweep_backward_step_marks_nothing() {
        let mut tiles = dummy_tiles(10);
        // prev=5, nearest=3 → forward_gap = (3 + 10 - 5) % 10 = 8 > bound → none.
        assert_eq!(sweep_visits(Some(5), 3, 10, 4, &mut tiles), (0, false));
        assert!(tiles.iter().all(|t| !t.visited));
    }

    #[test]
    fn sweep_stationary_marks_nothing() {
        let mut tiles = dummy_tiles(10);
        // prev == nearest → forward_gap == 0 → mark nothing, no advance.
        assert_eq!(sweep_visits(Some(4), 4, 10, 4, &mut tiles), (0, false));
        assert!(tiles.iter().all(|t| !t.visited));
    }

    #[test]
    fn sweep_gap_equal_to_bound_marks() {
        let mut tiles = dummy_tiles(20);
        // prev=2, nearest=6, forward_gap=4 == bound=4 → mark 3, 4, 5, 6.
        assert_eq!(sweep_visits(Some(2), 6, 20, 4, &mut tiles), (4, true));
        assert!((3..=6).all(|i| tiles[i].visited));
    }

    #[test]
    fn sweep_gap_one_beyond_bound_marks_nothing() {
        let mut tiles = dummy_tiles(20);
        // prev=2, nearest=7, forward_gap=5 == bound+1 → mark nothing, no advance.
        assert_eq!(sweep_visits(Some(2), 7, 20, 4, &mut tiles), (0, false));
        assert!(tiles.iter().all(|t| !t.visited));
    }

    /// Reachability: driving a scripted contiguous forward sequence through the
    /// real `update_tile_visits` (via teleport, not a fragile high-speed
    /// rollout) marks every tile, sets `lap_complete`, and a subsequent step
    /// returns `Terminated` — closing the previously-untested branch.
    #[test]
    fn lap_completes_via_scripted_contiguous_sweep() {
        let mut env = make_env();
        env.reset().unwrap();
        let total = env.state_for_test().total_tiles();
        let car = env.state_for_test().car_handle();

        // Teleport the car onto each tile centre in order. Each move is a single
        // forward step (gap == 1, within bound), so the sweep marks tiles
        // contiguously with no reliance on physics stability.
        for i in 0..total {
            let centre = env.track.tiles[i].centre;
            if let Some(body) = env.world.bodies_mut().get_mut(car) {
                body.set_translation(Vector::new(centre[0], centre[1]), true);
            }
            env.update_tile_visits();
        }

        assert_eq!(
            env.state_for_test().tiles_visited(),
            total,
            "scripted contiguous sweep must visit every tile"
        );
        assert!(
            env.state_for_test().lap_complete(),
            "visiting every tile must satisfy the lap-complete threshold"
        );
        assert!(
            env.state_for_test().is_valid(),
            "tiles_visited <= total_tiles invariant must hold"
        );

        let snap = env.step(CarRacingAction::new(0.0, 0.0, 0.0)).unwrap();
        assert!(
            matches!(snap.status, EpisodeStatus::Terminated),
            "a completed lap must report Terminated"
        );
    }

    /// Headline acceptance invariant `reward_per_tile_sums_to_1000`: driving a
    /// full contiguous traversal, the tile-reward component summed across the
    /// lap must equal `config.lap_reward` (per-tile = `lap_reward/total_tiles`,
    /// every tile counted exactly once).
    #[test]
    fn full_lap_tile_reward_sums_to_lap_reward() {
        let mut env = make_env();
        env.reset().unwrap();
        let total = env.state_for_test().total_tiles();
        let car = env.state_for_test().car_handle();
        let lap_reward = env.config.lap_reward;

        let mut tile_reward_sum = 0.0f32;
        for i in 0..total {
            let centre = env.track.tiles[i].centre;
            if let Some(body) = env.world.bodies_mut().get_mut(car) {
                body.set_translation(Vector::new(centre[0], centre[1]), true);
            }
            tile_reward_sum += env.update_tile_visits();
        }

        assert!(
            (tile_reward_sum - lap_reward).abs() < 1e-3,
            "full-lap tile reward must sum to lap_reward ({lap_reward}), \
             got {tile_reward_sum}"
        );
    }
}

#[cfg(test)]
mod divergence_tests {
    //! The car's motion stays finite and within its designed limits for a
    //! whole episode under any fixed action.

    use rlevo_core::environment::Environment;

    use super::{CarRacing, CarRacingConfig, MIN_TURN_RADIUS, TOP_SPEED, WHEEL_MOUNTS};
    use crate::box2d::car_racing::CarRacingAction;

    fn env() -> CarRacing {
        env_with(CarRacingConfig::default().car_density)
    }

    fn env_with(car_density: f32) -> CarRacing {
        CarRacing::with_config(CarRacingConfig {
            max_steps: 1000,
            car_density,
            // The lap would end the episode early; these tests want all of
            // it.
            lap_complete_percent: 1.0,
            ..CarRacingConfig::default()
        })
        .expect("valid config")
    }

    /// The car's speed and turn rate, and how far the furthest wheel is from
    /// its mount.
    fn motion(env: &CarRacing) -> (f32, f32, f32) {
        let bodies = env.world.bodies();
        let car = bodies.get(env.state.car_handle).expect("the car");
        let worst_mount = env
            .state
            .wheel_handles
            .iter()
            .zip(WHEEL_MOUNTS)
            .map(|(handle, mount)| {
                let wheel = bodies.get(*handle).expect("a wheel");
                let expected = car
                    .position()
                    .transform_point(rapier2d::math::Vector::new(mount[0], mount[1]));
                (wheel.translation() - expected).length()
            })
            .fold(0.0_f32, f32::max);
        (car.linvel().length(), car.angvel().abs(), worst_mount)
    }

    /// A whole episode under each of seven actions, from a no-op to full
    /// gas with full lock and a brake at speed, at densities from far
    /// lighter to far heavier than the default: the motion stays finite,
    /// the speed under [`TOP_SPEED`], the turn rate under what
    /// [`MIN_TURN_RADIUS`] allows at that speed, and every wheel on its
    /// mount. Before the controls were sized from the car's mass, every one
    /// of these went non-finite within 18 steps, and steering at speed threw
    /// the wheels off by step 3; before the wheels' density followed the
    /// body's, a light car went non-finite under a brake at speed.
    #[test]
    fn the_car_stays_finite_and_within_its_limits_for_a_whole_episode() {
        let lock = CarRacingAction::new(1.0, 1.0, 0.0);
        // Each case drives its first action for half the episode, then its
        // second.
        let cases = [
            ("no-op", CarRacingAction::new(0.0, 0.0, 0.0), None),
            ("gas", CarRacingAction::new(0.0, 0.3, 0.0), None),
            ("full gas", CarRacingAction::new(0.0, 1.0, 0.0), None),
            ("full gas, full lock", lock.clone(), None),
            ("brake", CarRacingAction::new(0.0, 0.0, 1.0), None),
            (
                "gas, brake, steer",
                CarRacingAction::new(-0.5, 1.0, 0.5),
                None,
            ),
            (
                "full lock, then brake",
                lock,
                Some(CarRacingAction::new(1.0, 0.0, 1.0)),
            ),
        ];
        let turn_limit = TOP_SPEED / MIN_TURN_RADIUS;
        for density in [1e-6, CarRacingConfig::default().car_density, 1.0] {
            for (case, first, then) in &cases {
                let name = format!("{case} at density {density}");
                let mut env = env_with(density);
                env.reset().expect("reset");
                for step in 1..=1000 {
                    let action = match then {
                        Some(then) if step > 500 => then.clone(),
                        _ => first.clone(),
                    };
                    let snap = env.step(action).expect("step");
                    assert!(
                        env.world.motion_is_finite(),
                        "{name}: non-finite at step {step}"
                    );
                    let (speed, turn, mount) = motion(&env);
                    assert!(
                        speed <= TOP_SPEED * 1.01,
                        "{name}: speed {speed} at step {step}"
                    );
                    assert!(
                        turn <= turn_limit * 1.01,
                        "{name}: turn rate {turn} at step {step}"
                    );
                    assert!(
                        mount < 0.01,
                        "{name}: a wheel {mount} off its mount at step {step}"
                    );
                    if snap.status.is_done() {
                        assert_eq!(step, 1000, "{name}: truncated at max_steps, not before");
                        break;
                    }
                }
            }
        }
    }

    /// Gas moves the car, settling near [`TOP_SPEED`] at full gas, and
    /// steering turns it: the controls still do what they say.
    #[test]
    fn gas_reaches_top_speed_and_steering_turns() {
        let mut straight = env();
        straight.reset().expect("reset");
        for _ in 0..1000 {
            straight
                .step(CarRacingAction::new(0.0, 1.0, 0.0))
                .expect("step");
        }
        let (speed, ..) = motion(&straight);
        assert!(
            speed > TOP_SPEED * 0.95,
            "full gas for 20 s reaches {speed}"
        );

        let mut turning = env();
        turning.reset().expect("reset");
        let heading = |env: &CarRacing| {
            env.world
                .bodies()
                .get(env.state.car_handle)
                .expect("the car")
                .rotation()
                .angle()
        };
        let start = heading(&turning);
        for _ in 0..100 {
            turning
                .step(CarRacingAction::new(1.0, 1.0, 0.0))
                .expect("step");
        }
        let (_, turn, _) = motion(&turning);
        assert!(turn > 0.1, "full lock at speed turns the car: {turn} rad/s");
        assert!(
            (heading(&turning) - start).abs() > 1e-3,
            "the heading changed"
        );

        let mut braking = env();
        braking.reset().expect("reset");
        for _ in 0..200 {
            braking
                .step(CarRacingAction::new(0.0, 1.0, 0.0))
                .expect("step");
        }
        for _ in 0..50 {
            braking
                .step(CarRacingAction::new(0.0, 0.0, 1.0))
                .expect("step");
        }
        let (speed, ..) = motion(&braking);
        assert!(speed < 0.1, "a second of full brake stops the car: {speed}");
    }

    /// The finiteness check sees a non-finite body.
    #[test]
    fn a_non_finite_body_is_seen() {
        let mut env = env();
        env.reset().expect("reset");
        assert!(env.world.motion_is_finite(), "a reset car is finite");
        let wheel = env.state.wheel_handles[2];
        env.world
            .bodies_mut()
            .get_mut(wheel)
            .expect("a wheel")
            .set_linvel(rapier2d::math::Vector::new(f32::NAN, 0.0), false);
        assert!(
            !env.world.motion_is_finite(),
            "a wheel with a non-finite velocity is seen"
        );
    }
}

#[cfg(test)]
mod diverged_step_tests {
    //! A diverged step ends the episode (ADR 0107). `CarRacing`'s frame is
    //! bytes and its reward a tile count, so only the world can show it.
    // Exact comparison is intentional throughout this test module: a diverged
    // step's reward is the literal `0.0`, assigned and read back without
    // arithmetic. A tolerance would let a small non-zero reward pass.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};

    use super::{CarRacing, CarRacingConfig};
    use crate::box2d::car_racing::CarRacingAction;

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

    fn env() -> CarRacing {
        let mut env = CarRacing::with_config(CarRacingConfig::default()).unwrap();
        env.reset().unwrap();
        env
    }

    /// One wheel with a non-finite velocity diverges the next step:
    /// `Terminated`, reward `0.0` and not the frame penalty, and no tile
    /// visited by a car that is nowhere.
    #[test]
    fn test_diverged_step_terminates_with_zero_reward() {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut env = env();
            let ordinary = env.step(CarRacingAction::new(0.0, 1.0, 0.0)).unwrap();
            assert_eq!(
                ordinary.status,
                EpisodeStatus::Running,
                "the step before the corruption is an ordinary one"
            );
            let visited = env.state.tiles_visited();

            let wheel = env.state.wheel_handles[1];
            env.world
                .bodies_mut()
                .get_mut(wheel)
                .expect("a wheel")
                .set_linvel(rapier2d::math::Vector::new(bad, 0.0), true);

            let snap = env.step(CarRacingAction::new(0.0, 1.0, 0.0)).unwrap();
            assert!(!env.world.motion_is_finite(), "{bad}: the world diverged");
            assert_eq!(
                snap.status,
                EpisodeStatus::Terminated,
                "{bad}: a diverged step ends the episode"
            );
            assert_eq!(
                snap.reward.0, 0.0,
                "{bad}: a diverged step earns nothing, not the frame penalty"
            );
            assert_eq!(
                env.state.tiles_visited(),
                visited,
                "{bad}: a diverged step visits no tile"
            );
            assert_refused_as_terminated(env.step(CarRacingAction::new(0.0, 0.0, 0.0)));
        }
    }

    /// `reset` after a diverged step rebuilds the world: the next episode
    /// runs, and an ordinary step is paid again.
    #[test]
    fn test_reset_after_a_diverged_step_starts_a_finite_episode() {
        let mut env = env();
        let car = env.state.car_handle;
        env.world
            .bodies_mut()
            .get_mut(car)
            .expect("the car")
            .set_angvel(f32::NAN, true);
        let diverged = env.step(CarRacingAction::new(0.0, 0.0, 0.0)).unwrap();
        assert_eq!(
            diverged.status,
            EpisodeStatus::Terminated,
            "a diverged step ends the episode"
        );

        env.reset().unwrap();
        assert!(env.world.motion_is_finite(), "the rebuilt world is finite");
        let snap = env.step(CarRacingAction::new(0.0, 0.0, 0.0)).unwrap();
        assert_eq!(
            snap.status,
            EpisodeStatus::Running,
            "a step after the reset runs on"
        );
        assert!(
            snap.reward.0 != 0.0,
            "an ordinary step pays: {}",
            snap.reward.0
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

    use super::CarRacing;
    use crate::box2d::car_racing::CarRacingAction;

    /// A car that was not in the world used to be drawn, and scored, at the
    /// origin.
    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_car_racing_step_panics_on_a_car_that_is_not_in_the_world() {
        let mut env = CarRacing::default();
        env.reset().expect("reset");
        env.state.car_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(CarRacingAction::new(0.0, 0.0, 0.0));
    }

    /// A wheel that was not in the world used to be left out of the mass the
    /// controls move.
    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_car_racing_step_panics_on_a_wheel_that_is_not_in_the_world() {
        let mut env = CarRacing::default();
        env.reset().expect("reset");
        env.state.wheel_handles[3] = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(CarRacingAction::new(0.0, 0.0, 0.0));
    }
}

#[cfg(test)]
mod which_body_tests {
    //! The frame is drawn from the car's pose and from no wheel's.
    use rapier2d::prelude::*;
    use rlevo_core::environment::Environment;

    use super::CarRacing;
    use crate::box2d::car_racing::CarRacingAction;

    /// Moving a wheel alone leaves the frame as it was, and moving the car
    /// changes it. No step is taken in between, so the joints move nothing.
    #[test]
    fn test_car_racing_frame_follows_the_car_and_no_wheel() {
        let mut env = CarRacing::default();
        env.reset().expect("reset");
        for _ in 0..20 {
            env.step(CarRacingAction::new(0.5, 1.0, 0.0)).expect("step");
        }
        let before = env.observe();

        for wheel in env.state.wheel_handles {
            let body = env
                .world
                .bodies_mut()
                .get_mut(wheel)
                .expect("the wheel is in the world");
            body.set_translation(body.translation() + Vector::new(7.0, -5.0), true);
            body.set_rotation(Rotation::new(1.0), true);
        }
        assert!(
            env.observe().pixels == before.pixels,
            "moving the wheels alone leaves the frame as it was"
        );

        let car = env.state.car_handle;
        let body = env
            .world
            .bodies_mut()
            .get_mut(car)
            .expect("the car is in the world");
        body.set_translation(body.translation() + Vector::new(7.0, -5.0), true);
        assert!(
            env.observe().pixels != before.pixels,
            "moving the car changes the frame"
        );
    }
}
