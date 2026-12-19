//! Core [`BipedalWalker`] environment implementation.
//!
//! This module wires together the `Rapier2D` physics world, terrain generation,
//! motor control, observation computation, and reward shaping into a type that
//! implements [`rlevo_core::environment::Environment`].
//!
//! The walker body is assembled from five rigid bodies (hull + two upper legs +
//! two lower legs) connected by four revolute joints (two hips, two knees).
//! Each joint has a velocity motor whose target speed is set by the action
//! and whose torque is capped by `motors_torque`. How hard the motor pulls
//! toward its target is a fixed gain and no part of the config. Physics
//! advances one step of `dt` seconds per `step()` call.
//!
//! ## Reward shaping
//!
//! Each step the reward is `$\frac{130}{30} \Delta x - 0.028 \sum_i |a_i|$`, where `$\Delta x$` is
//! how far the hull moved forward over the step, in world units, and `$a_i$` are the four action
//! components. A fall takes a further `$100$` from its step's reward and ends the episode: the hull
//! touches the ground, or passes behind the start of the terrain.
//!
//! Each snapshot records these three signed additive terms in
//! [`SnapshotMetadata::components`] under [`METADATA_KEY_PROGRESS`],
//! [`METADATA_KEY_CONTROL`], and [`METADATA_KEY_FALL`] (`0.0` on `reset()` and
//! on a diverged step).

use std::f32::consts::{PI, TAU};

use rand::SeedableRng;
use rand::rngs::StdRng;
use rapier2d::prelude::*;
use rlevo_core::base::Action;
use rlevo_core::config::{ConfigError, ConstraintKind, Validate};
use rlevo_core::environment::{
    Environment, EnvironmentError, EpisodeStatus, Snapshot, SnapshotMetadata,
};
use rlevo_core::reward::ScalarReward;

use crate::box2d::physics::RapierWorld;
use rlevo_core::episode::EpisodeGuard;

use super::action::BipedalWalkerAction;
use super::config::{BipedalTerrain, BipedalWalkerConfig};
use super::observation::{BipedalWalkerObservation, LEN, LIDAR_RAYS, slot};
use super::state::BipedalWalkerState;
use super::terrain::{FlatTerrain, HardcoreTerrain, RoughTerrain, TerrainGenerator};

// ─── Physical constants matching Gymnasium BipedalWalker-v3 ──────────────────

// The five sizes below are in the reference environment's pixels. Divide
// one by `SCALE` for world units.
//
// Each is half a size, written as the whole size over two. A body's
// position is its centre, and `ColliderBuilder::cuboid` takes half-extents,
// so the half is what the code uses as it is: for a collider, and for the
// distance from a body's centre to the edge a joint is anchored on. A whole
// size is the constant times two, as in the spawn height.

/// Half-width of the hull (torso).
const HULL_W: f32 = 24.0 / 2.0;
/// Half-height of the hull.
const HULL_H: f32 = 14.0 / 2.0;
/// Half-length of the upper leg (thigh).
const LEG_H: f32 = 34.0 / 2.0;
/// Half-width of a leg segment.
const LEG_W: f32 = 8.0 / 2.0;
/// Half-length of the lower leg (shin).
const LOWER_H: f32 = 34.0 / 2.0;
/// Pixels of the reference environment per world unit.
const SCALE: f32 = 30.0;
/// Density of the hull's collider, the reference environment's.
const HULL_DENSITY: f32 = 5.0;
/// Density of a leg segment's collider, the reference environment's.
const LEG_DENSITY: f32 = 1.0;
/// Ground y-level (world units).
const GROUND_Y: f32 = -1.0;
/// How hard a joint motor pulls toward its target speed: the damping of
/// rapier's acceleration-based motor, in 1/s. At this value the motor
/// reaches its target speed within a step unless the torque cap stops it,
/// which is what the reference environment's motor does. A soft motor
/// cannot hold a joint against the walker's weight: at a gain of 80 the
/// knees of a walker commanded to stand still folded under it (ADR 0112).
///
/// It is a constant and not `motors_torque`, which is the cap and nothing
/// else.
const MOTOR_GAIN: f32 = 1.0e5;
/// The terrain's friction coefficient. Rapier takes the mean of two
/// coefficients, so a foot of the default `leg_friction` grips the ground
/// at 0.7, as the reference environment's does (ADR 0112).
const GROUND_FRICTION: f32 = 1.2;
/// The range of a hip's angle, the upper leg's relative to the hull, in
/// radians.
const HIP_LIMITS: [f32; 2] = [-0.8, 1.1];
/// The range of a knee's angle, the lower leg's relative to the upper, in
/// radians. A knee bends one way only and never quite straightens.
const KNEE_LIMITS: [f32; 2] = [-1.6, -0.1];
/// What a world unit of forward progress pays.
const PROGRESS_WEIGHT: f32 = 130.0 / SCALE;
/// What a motor commanded at full strength costs a step.
const CONTROL_WEIGHT: f32 = 0.028;
/// What a fall takes from its step's reward.
const FALL_PENALTY: f32 = 100.0;

/// Key in [`SnapshotMetadata::components`] for the per-step forward-progress
/// reward (`$\frac{130}{30}\Delta x$`). Zero on `reset()` and on a diverged
/// step.
pub const METADATA_KEY_PROGRESS: &str = "progress";
/// Key in [`SnapshotMetadata::components`] for the per-step motor control
/// cost (`$-0.028 \sum_i |a_i|$`, non-positive). Zero on `reset()` and on a
/// diverged step.
pub const METADATA_KEY_CONTROL: &str = "control";
/// Key in [`SnapshotMetadata::components`] for the fall penalty (`$-100.0$` on
/// the step of a fall; `0.0` otherwise, on `reset()`, and on a diverged step).
pub const METADATA_KEY_FALL: &str = "fall";
/// Half the thickness of a terrain segment's collider, in world units. A
/// segment is centred on the terrain line, so the surface the walker stands
/// on is this far above it.
const TERRAIN_HALF_THICKNESS: f32 = 0.05;
/// The gap between the walker's feet and the spawn pad as the world is built,
/// in world units: enough that no part of it starts inside the ground.
const SPAWN_CLEARANCE: f32 = 0.05;
/// Half the width of a drawn frame, in world units: the frame is centred on
/// the hull.
const SCENE_HALF_WIDTH: f32 = 5.0;
/// How far above `GROUND_Y` a drawn frame reaches, in world units: clear of
/// the hull of a standing walker.
const SCENE_HEADROOM: f32 = 3.5;
/// How far below `GROUND_Y` a drawn frame reaches at the least, in world
/// units.
const SCENE_FLOOR: f32 = 0.5;
/// The margin a drawn frame keeps under the walker's lowest point, in world
/// units.
const SCENE_MARGIN: f32 = 0.2;
/// The collision groups of every part of the walker: it is in a group of its
/// own and collides with the first group only. Terrain keeps the default
/// groups, which are every group, so the walker meets the terrain and no part
/// of the walker meets another. Its two legs are built on top of one another
/// and would otherwise push each other apart and hold both contact flags set.
const WALKER_GROUPS: InteractionGroups =
    InteractionGroups::new(Group::GROUP_2, Group::GROUP_1, InteractionTestMode::And);

/// The span of the terrain along x, in world units: the first and last
/// points the generator returned. There is ground between them and none
/// outside them.
#[derive(Debug, Clone, Copy, Default)]
struct Course {
    start_x: f32,
    end_x: f32,
}

/// `BipedalWalker` reinforcement learning environment.
///
/// A 2D bipedal robot that learns to walk forward using hip and knee motor
/// targets. Physics are simulated with `Rapier2D` (enhanced-determinism).
///
/// # Episode lifecycle
///
/// - `reset()` rebuilds the rapier world with fresh terrain.
/// - `step(action)` applies 4 motor targets, advances physics, computes reward.
/// - Terminates when the hull contacts the ground or passes either end of
///   the terrain.
/// - Truncated after `config.max_steps` steps (default: 1600).
///
/// # Observation (24 dims)
///
/// See [`BipedalWalkerObservation`] for the full field mapping.
///
/// # Action (4 dims, must be in `$[-1, 1]$`)
///
/// `[hip1, knee1, hip2, knee2]` motor velocity targets. Components outside
/// the valid range or containing non-finite values cause `step()` to return
/// `Err(InvalidAction)`.
///
/// A [`step`](Environment::step) taken after the episode ended is rejected with
/// [`EnvironmentError::StepAfterEpisodeEnd`] — see the [`EpisodeGuard`] field.
///
/// # Thread safety
///
/// The environment is `Send + Sync`, which a build checks: it holds no
/// shared state, so a parallel rollout builds one per thread.
#[derive(Debug)]
pub struct BipedalWalker {
    world: RapierWorld,
    state: BipedalWalkerState,
    /// Where the terrain of the current world begins and ends.
    course: Course,
    config: BipedalWalkerConfig,
    terrain: Box<dyn TerrainGenerator>,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the walker fell (or the episode was truncated). Neither
    /// termination condition is a latch the physics enforces: the fallen hull stays in contact with
    /// the ground, so an unguarded post-terminal step keeps re-applying the `$-100$` fall penalty,
    /// while the world, the step counter and the motors advance past the episode the agent
    /// actually ran.
    guard: EpisodeGuard,
}

// A field that is not `Send + Sync` fails the build here, and not in the
// caller that moves an environment to another thread.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BipedalWalker>();
};

impl BipedalWalker {
    /// Create a new environment from a [`BipedalWalkerConfig`].
    ///
    /// The terrain generator is selected by dispatching on `config.terrain`:
    /// [`BipedalTerrain::Flat`] uses [`FlatTerrain`], [`BipedalTerrain::Rough`]
    /// uses [`RoughTerrain`], and [`BipedalTerrain::Hardcore`] uses
    /// [`HardcoreTerrain`], each with its default parameters. To supply a
    /// custom generator, use [`BipedalWalker::with_terrain`] instead.
    ///
    /// The physics world is fully built and warm-started during construction,
    /// so the environment is ready to receive `reset()` immediately.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `motors_torque`, `dt`, or `max_steps == 0`), or if the
    /// world diverges in its warm-start step (ADR 0107).
    pub fn with_config(config: BipedalWalkerConfig) -> Result<Self, ConfigError> {
        let terrain: Box<dyn TerrainGenerator> = match config.terrain {
            BipedalTerrain::Flat => Box::new(FlatTerrain),
            BipedalTerrain::Rough => Box::new(RoughTerrain::default()),
            BipedalTerrain::Hardcore => Box::new(HardcoreTerrain::default()),
        };
        Self::build(config, terrain)
    }

    /// Create with a custom [`TerrainGenerator`], overriding the terrain preset
    /// stored in `config.terrain`.
    ///
    /// Use this to supply a custom terrain implementation or to inject a
    /// seeded generator for reproducible test scenarios.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`], if `terrain`
    /// violates its output contract (ADR 0040), or if the world diverges in
    /// its warm-start step (ADR 0107).
    pub fn with_terrain(
        config: BipedalWalkerConfig,
        terrain: Box<dyn TerrainGenerator>,
    ) -> Result<Self, ConfigError> {
        Self::build(config, terrain)
    }

    fn build(
        config: BipedalWalkerConfig,
        terrain: Box<dyn TerrainGenerator>,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        let mut env = Self {
            world: RapierWorld::new(Vector::new(0.0, config.gravity), config.dt),
            state: BipedalWalkerState {
                hull_handle: RigidBodyHandle::invalid(),
                leg1_upper_handle: RigidBodyHandle::invalid(),
                leg1_lower_handle: RigidBodyHandle::invalid(),
                leg2_upper_handle: RigidBodyHandle::invalid(),
                leg2_lower_handle: RigidBodyHandle::invalid(),
                hip1_joint: ImpulseJointHandle::invalid(),
                knee1_joint: ImpulseJointHandle::invalid(),
                hip2_joint: ImpulseJointHandle::invalid(),
                knee2_joint: ImpulseJointHandle::invalid(),
                leg1_contact: false,
                leg2_contact: false,
                last_obs: BipedalWalkerObservation::default(),
            },
            course: Course::default(),
            config,
            terrain,
            rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        };
        env.rebuild_world()?;
        Ok(env)
    }

    /// Tear down and rebuild the rapier world with fresh terrain and walker bodies.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the active [`TerrainGenerator`] violates its
    /// output contract (ADR 0040): fewer than two points, a point that is not
    /// finite, or a decreasing x step. The error's message says which. This is
    /// the single chokepoint that enforces the terrain-output invariant before
    /// any collider is built.
    ///
    /// Returns a [`ConfigError`] naming `gravity` if the warm-start step
    /// leaves a body non-finite (ADR 0107).
    fn rebuild_world(&mut self) -> Result<(), ConfigError> {
        self.world = RapierWorld::new(Vector::new(0.0, self.config.gravity), self.config.dt);
        let pts: Vec<[f32; 2]> = self.terrain.generate(&mut self.rng);
        // Validate the generator output contract (ADR 0040), one rule at a
        // time so that the refusal says which was broken: at least two
        // points, every coordinate finite, x non-decreasing left-to-right.
        // Hardcore terrain generation can backtrack its final point for some
        // seeds, producing a non-monotonic x-sequence; building a ground
        // collider straight from those points would yield a backwards or
        // zero-length segment. This check is the chokepoint that catches that
        // before any collider is built.
        //
        // Finiteness is checked before order. No comparison with a `NaN` is
        // true, so a `NaN` x passes the order check, and a non-finite point
        // would become a ground collider that `motion_is_finite` does not
        // read, a fixed body being one it skips.
        let broken = if pts.len() < 2 {
            Some("terrain generator produced fewer than 2 points")
        } else if pts.iter().flatten().any(|c| !c.is_finite()) {
            Some("terrain generator produced a point that is not finite")
        } else if pts.windows(2).any(|w| w[0][0] > w[1][0]) {
            Some("terrain generator produced a point whose x decreases from the one before")
        } else {
            None
        };
        if let Some(rule) = broken {
            return Err(ConfigError {
                config: "BipedalWalker",
                field: "terrain",
                kind: ConstraintKind::Custom(rule),
            });
        }
        self.build_ground(&pts);
        self.build_walker();
        self.warm_start()
    }

    /// Takes the one step that lets the joints settle, and refuses a world
    /// that step has diverged.
    ///
    /// A diverged world cannot open an episode: `reset` has no status to say
    /// so with, and stepping it on panics in the broad phase (ADR 0107). No
    /// config is known to reach this. The one that did, a large gravity, did
    /// it by throwing the walker out of the ground it was then built inside.
    /// `gravity` is still the field the error names, as the likeliest cause
    /// of another.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] naming `gravity` if a body is non-finite
    /// after the step.
    fn warm_start(&mut self) -> Result<(), ConfigError> {
        self.world.step();
        if !self.world.motion_is_finite() {
            return Err(ConfigError {
                config: "BipedalWalker",
                field: "gravity",
                kind: ConstraintKind::Custom("the world diverged in its warm-start step"),
            });
        }
        Ok(())
    }

    /// Builds the ground from the terrain line and nothing else: one thin
    /// box per pair of points, centred on the line between them. A terrain
    /// point is in world units, so it is used as it is, with `GROUND_Y` added
    /// to its height.
    ///
    /// There is nothing under the line and nothing past its ends. A pit is
    /// as deep as its points say, and a walker that leaves the course ends
    /// the episode in `step`, which reads the [`Course`] recorded here.
    ///
    /// `pts` holds at least two finite points with non-decreasing x: the
    /// `rebuild_world` chokepoint has checked it (ADR 0040).
    fn build_ground(&mut self, pts: &[[f32; 2]]) {
        self.course = Course {
            start_x: pts[0][0],
            end_x: pts[pts.len() - 1][0],
        };
        for w in pts.windows(2) {
            let [x0, y0] = w[0];
            let [x1, y1] = w[1];
            let mx = f32::midpoint(x0, x1);
            let my = f32::midpoint(y0, y1);
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy).sqrt() / 2.0;
            // A repeated point is a segment of no length: a box with no
            // width, which is no ground and no valid shape.
            if len <= 0.0 {
                continue;
            }
            let angle = dy.atan2(dx);
            let seg_rb = self.world.add_body(RigidBodyBuilder::fixed());
            self.world.add_collider(
                ColliderBuilder::cuboid(len, TERRAIN_HALF_THICKNESS)
                    .rotation(angle)
                    .translation(Vector::new(mx, my + GROUND_Y))
                    .friction(GROUND_FRICTION),
                seg_rb,
            );
        }
    }

    /// Builds the walker over the spawn pad and records its handles on the
    /// state: the hull, two legs of two segments each hanging straight below
    /// it, and the four joints that hold them together.
    ///
    /// It is called once per world, by `rebuild_world`, and is the only
    /// writer of the state's handles. Every handle is live when it returns.
    fn build_walker(&mut self) {
        let spawn_x = 0.0;
        // The hull's centre, with both segments of a leg hanging straight
        // below it and the feet just clear of the spawn pad's surface.
        let spawn_y = GROUND_Y
            + TERRAIN_HALF_THICKNESS
            + SPAWN_CLEARANCE
            + LOWER_H * 2.0 / SCALE
            + LEG_H * 2.0 / SCALE
            + HULL_H / SCALE;

        // Hull
        let hull_rb = self.world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(spawn_x, spawn_y))
                .linear_damping(0.0)
                .angular_damping(0.0),
        );
        self.world.add_collider(
            ColliderBuilder::cuboid(HULL_W / SCALE, HULL_H / SCALE)
                .density(HULL_DENSITY)
                .friction(self.config.hull_friction)
                .collision_groups(WALKER_GROUPS),
            hull_rb,
        );
        self.state.hull_handle = hull_rb;

        // Legs (offsets from hull centre)
        self.state.leg1_upper_handle = self.build_leg_segment(
            spawn_x - LEG_W / SCALE / 2.0,
            spawn_y - HULL_H / SCALE - LEG_H / SCALE,
            LEG_W / SCALE,
            LEG_H / SCALE,
        );
        self.state.leg1_lower_handle = self.build_leg_segment(
            spawn_x - LEG_W / SCALE / 2.0,
            spawn_y - HULL_H / SCALE - LEG_H * 2.0 / SCALE - LOWER_H / SCALE,
            LEG_W / SCALE,
            LOWER_H / SCALE,
        );
        self.state.leg2_upper_handle = self.build_leg_segment(
            spawn_x + LEG_W / SCALE / 2.0,
            spawn_y - HULL_H / SCALE - LEG_H / SCALE,
            LEG_W / SCALE,
            LEG_H / SCALE,
        );
        self.state.leg2_lower_handle = self.build_leg_segment(
            spawn_x + LEG_W / SCALE / 2.0,
            spawn_y - HULL_H / SCALE - LEG_H * 2.0 / SCALE - LOWER_H / SCALE,
            LEG_W / SCALE,
            LOWER_H / SCALE,
        );

        // Joints
        self.state.hip1_joint = self.attach_revolute(
            hull_rb,
            self.state.leg1_upper_handle,
            Vector::new(-LEG_W / SCALE / 2.0, -HULL_H / SCALE),
            Vector::new(0.0, LEG_H / SCALE),
            self.config.motors_torque,
            HIP_LIMITS,
        );
        self.state.knee1_joint = self.attach_revolute(
            self.state.leg1_upper_handle,
            self.state.leg1_lower_handle,
            Vector::new(0.0, -LEG_H / SCALE),
            Vector::new(0.0, LOWER_H / SCALE),
            self.config.motors_torque,
            KNEE_LIMITS,
        );
        self.state.hip2_joint = self.attach_revolute(
            hull_rb,
            self.state.leg2_upper_handle,
            Vector::new(LEG_W / SCALE / 2.0, -HULL_H / SCALE),
            Vector::new(0.0, LEG_H / SCALE),
            self.config.motors_torque,
            HIP_LIMITS,
        );
        self.state.knee2_joint = self.attach_revolute(
            self.state.leg2_upper_handle,
            self.state.leg2_lower_handle,
            Vector::new(0.0, -LEG_H / SCALE),
            Vector::new(0.0, LOWER_H / SCALE),
            self.config.motors_torque,
            KNEE_LIMITS,
        );
    }

    /// Adds one leg segment to the world: a dynamic box of half-extents
    /// `hw` by `hh` centred on (`cx`, `cy`), in world units, in the walker's
    /// collision groups, so it meets the terrain and no other part of the
    /// walker.
    fn build_leg_segment(&mut self, cx: f32, cy: f32, hw: f32, hh: f32) -> RigidBodyHandle {
        let rb = self.world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(cx, cy))
                .linear_damping(0.0)
                .angular_damping(0.0),
        );
        self.world.add_collider(
            ColliderBuilder::cuboid(hw, hh)
                .density(LEG_DENSITY)
                .friction(self.config.leg_friction)
                .collision_groups(WALKER_GROUPS),
            rb,
        );
        rb
    }

    /// Joins `child` to `parent` with a revolute joint whose motor can
    /// deliver at most `max_torque`. The motor's target speed is set each
    /// step, by `apply_motors`.
    fn attach_revolute(
        &mut self,
        parent: RigidBodyHandle,
        child: RigidBodyHandle,
        anchor1: Vector,
        anchor2: Vector,
        max_torque: f32,
        limits: [f32; 2],
    ) -> ImpulseJointHandle {
        let mut joint = RevoluteJoint::new();
        joint.set_local_anchor1(anchor1);
        joint.set_local_anchor2(anchor2);
        joint.set_contacts_enabled(false);
        joint.set_motor_max_force(max_torque);
        joint.set_limits(limits);
        self.world.add_joint(joint, parent, child, true)
    }

    /// Sets each joint motor's target speed from `action`, in the order
    /// `[hip1, knee1, hip2, knee2]`: a component of `1.0` asks for
    /// `speed_hip` or `speed_knee`.
    ///
    /// It changes the targets and nothing else. The torque cap was set when
    /// the joint was built, and `action` is taken as valid: `step` has
    /// checked it.
    fn apply_motors(&mut self, action: &BipedalWalkerAction) {
        let [h1, k1, h2, k2] = action.0;
        let speed_hip = self.config.speed_hip;
        let speed_knee = self.config.speed_knee;

        for (handle, target, speed) in [
            (self.state.hip1_joint, h1, speed_hip),
            (self.state.knee1_joint, k1, speed_knee),
            (self.state.hip2_joint, h2, speed_hip),
            (self.state.knee2_joint, k2, speed_knee),
        ] {
            self.world.joint_mut(handle).data.set_motor_velocity(
                JointAxis::AngX,
                target * speed,
                MOTOR_GAIN,
            );
        }
    }

    /// Build the 24-dim observation by reading the live physics world.
    ///
    /// This is the environment's emission model: hull and
    /// joint kinematics and the leg-contact flags are read from `state` and the
    /// world it indexes into, and the 10 lidar rays are cast against the live
    /// physics geometry via [`cast_lidar`](Self::cast_lidar). It is not cached on
    /// the state; it is recomputed on demand each `reset()` / `step()`.
    fn compute_observation(&self, state: &BipedalWalkerState) -> BipedalWalkerObservation {
        let mut v = [0.0f32; LEN];

        let hull = self.world.body(state.hull_handle);
        v[slot::HULL_ANGLE] = hull.rotation().angle();
        v[slot::HULL_ANGULAR_VELOCITY] = hull.angvel();
        v[slot::HULL_VELOCITY_X] = (hull.linvel().x / 10.0).clamp(-1.0, 1.0);
        v[slot::HULL_VELOCITY_Y] = (hull.linvel().y / 10.0).clamp(-1.0, 1.0);

        // Joint observations: relative angle and speed-normalized relative
        // angular velocity between each joint's parent (body1) and child (body2).
        // Mirrors Gymnasium `joints[i].angle` / `joints[i].speed / SPEED_x`, but
        // WITHOUT the +1.0 knee offset — rlevo builds knees at 0 relative
        // rotation, so that constant would be an unphysical bias (deliberate,
        // documented deviation).
        let joints = [
            (state.hip1_joint, self.config.speed_hip),
            (state.knee1_joint, self.config.speed_knee),
            (state.hip2_joint, self.config.speed_hip),
            (state.knee2_joint, self.config.speed_knee),
        ];
        for ((jhandle, speed), base) in joints.into_iter().zip(slot::JOINT_ANGLES) {
            let joint = self.world.joint(jhandle);
            let (p, c) = (self.world.body(joint.body1), self.world.body(joint.body2));
            // Each body's angle is in (-pi, pi], so their difference jumps
            // by a turn when either body crosses the back of the circle.
            // The joint's angle is that difference taken back into range.
            let apart = c.rotation().angle() - p.rotation().angle();
            v[base] = (apart + PI).rem_euclid(TAU) - PI;
            v[base + 1] = (c.angvel() - p.angvel()) / speed;
        }
        let [leg1, leg2] = slot::LEG_CONTACTS;
        v[leg1] = f32::from(state.leg1_contact);
        v[leg2] = f32::from(state.leg2_contact);

        // Lidar rays
        v[slot::LIDAR].copy_from_slice(&self.cast_lidar(state));

        BipedalWalkerObservation::new(v)
    }

    /// Casts the 10 lidar rays from the hull's centre and returns how far
    /// each travelled, as a fraction of `lidar_range`.
    ///
    /// The rays are fixed in the world and do not turn with the hull: see
    /// [`lidar_direction`]. Every reading is in `$[0, 1]$`, and `1.0` is a
    /// ray that met no terrain within range. It reads the world and changes
    /// nothing.
    fn cast_lidar(&self, state: &BipedalWalkerState) -> [f32; LIDAR_RAYS] {
        let mut readings = [1.0f32; LIDAR_RAYS];
        let origin = self.world.body(state.hull_handle).translation();
        for (i, reading) in readings.iter_mut().enumerate() {
            let dir = lidar_direction(i);
            // The rays start inside the hull, and they are solid, so they
            // are cast at the terrain alone: its bodies are the fixed ones.
            // Any filter that let the walker in would read the hull at
            // distance zero on every ray.
            if let Some(toi) = self.world.cast_ray(
                Vector::new(origin.x, origin.y),
                dir,
                self.config.lidar_range,
                QueryFilter::only_fixed(),
            ) {
                *reading = (toi / self.config.lidar_range).clamp(0.0, 1.0);
            }
        }
        readings
    }

    /// Sets each leg's contact flag from the world: whether its lower
    /// segment touches anything. A leg collides with the terrain alone, so
    /// that is the ground.
    ///
    /// The flags describe the world as the last physics step left it, so
    /// `step` calls this after the world steps and before it observes.
    fn update_contact_flags(&mut self) {
        self.state.leg1_contact = self.world.body_is_in_contact(self.state.leg1_lower_handle);
        self.state.leg2_contact = self.world.body_is_in_contact(self.state.leg2_lower_handle);
    }

    /// Whether the hull touches the ground, which is one of the two ways the
    /// walker falls. The hull collides with the terrain alone, so any
    /// contact of the hull is one with the ground.
    fn hull_touching_ground(&self) -> bool {
        self.world.body_is_in_contact(self.state.hull_handle)
    }

    /// Split the pre-fall per-step reward into its signed `(progress, control)`
    /// components: `progress = PROGRESS_WEIGHT * moved` and
    /// `control = -(CONTROL_WEIGHT * effort)`.
    ///
    /// Their sum is:
    ///
    /// ```math
    /// \text{reward} = \frac{130}{30} \Delta x - 0.028 \times (|a_0| + |a_1| + |a_2| + |a_3|)
    /// ```
    ///
    /// where `$\Delta x$` is the distance the hull moved forward over the
    /// step, in world units, and `$a_i$` are the four action components. The
    /// weights are the reference environment's (ADR 0112): a unit of
    /// progress pays 4.33, and four motors at full strength cost 0.112 a
    /// step.
    ///
    /// The progress terms of an episode add up to the distance the hull has
    /// covered, whatever path it took. The hull's velocity at the end of a
    /// step is not that: where a contact moves the hull, the two differ, and
    /// a walker could be paid for speed it did not travel at.
    ///
    /// On the step of a fall the caller in `step()` takes `100` from the sum
    /// of the two components returned here: what 23 units of progress pay.
    fn reward_components(action: &BipedalWalkerAction, moved: f32) -> (f32, f32) {
        let effort = action.0.iter().map(|a| a.abs()).sum::<f32>();
        let progress = PROGRESS_WEIGHT * moved;
        let control = if effort == 0.0 {
            0.0
        } else {
            -(CONTROL_WEIGHT * effort)
        };
        (progress, control)
    }

    #[cfg(test)]
    fn compute_reward(action: &BipedalWalkerAction, moved: f32) -> f32 {
        let (progress, control) = Self::reward_components(action, moved);
        progress + control
    }

    /// The hull's forward position.
    fn hull_x(&self) -> f32 {
        self.world.body(self.state.hull_handle).translation().x
    }

    /// Borrow the internal physics state for in-crate invariant tests.
    #[cfg(test)]
    pub(crate) fn state_for_test(&self) -> &BipedalWalkerState {
        &self.state
    }

    /// Debug representation of the active terrain generator, for dispatch tests.
    #[cfg(test)]
    pub(crate) fn terrain_debug(&self) -> String {
        format!("{:?}", self.terrain)
    }
}

impl Default for BipedalWalker {
    fn default() -> Self {
        Self::with_config(BipedalWalkerConfig::default()).expect("default config must validate")
    }
}

impl BipedalWalker {
    /// Emit the 24-dim observation of the current state by reading the live
    /// physics world (hull/joint kinematics, contact flags, and lidar raycasts).
    fn observe(&self) -> BipedalWalkerObservation {
        self.compute_observation(&self.state)
    }
}

impl Environment for BipedalWalker {
    type ObservationType = BipedalWalkerObservation;
    type ActionType = BipedalWalkerAction;

    /// Rebuild the physics world, reset counters, and return the initial
    /// observation with reward 0, status `Running`, and zeroed
    /// [`SnapshotMetadata`] components ([`METADATA_KEY_PROGRESS`],
    /// [`METADATA_KEY_CONTROL`], [`METADATA_KEY_FALL`]).
    ///
    /// Re-opens the [`EpisodeGuard`], so an environment whose walker fell (or
    /// whose episode was truncated) becomes steppable again.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::Config`] if the active terrain generator
    /// violates its output contract (ADR 0040) when the world is rebuilt, or
    /// if the rebuilt world diverges in its warm-start step (ADR 0107). On
    /// that path the guard is deliberately left **latched**: the sole fallible
    /// call runs first, and the guard is cleared only once a whole new world is
    /// in hand. Clearing it first would re-open a finished episode over the
    /// *old* physics world — the environment would happily step a state it never
    /// returned to its initial condition (ADR 0044 §6, the same rule
    /// `TimeLimit::reset` follows).
    fn reset(&mut self) -> Result<Snapshot<BipedalWalkerObservation>, EnvironmentError> {
        self.rebuild_world()?;
        self.guard.reset();
        self.steps = 0;
        self.state.leg1_contact = false;
        self.state.leg2_contact = false;
        let obs = self.observe();
        // Mirror the observation onto the state so `is_valid` can check its
        // finiteness (physics-divergence detector); see `BipedalWalkerState`.
        self.state.last_obs = obs.clone();
        debug_assert!(
            self.state.is_valid(),
            "BipedalWalkerState invariant violated after reset"
        );
        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_PROGRESS, 0.0)
            .with(METADATA_KEY_CONTROL, 0.0)
            .with(METADATA_KEY_FALL, 0.0);
        Ok(Snapshot::running(obs, ScalarReward(0.0)).with_metadata(meta))
    }

    /// Advance the simulation by one timestep and return the resulting snapshot.
    ///
    /// The episode is `Terminated` when the walker falls, with `-100` added
    /// to that step's reward: its hull touches the ground, or passes behind
    /// the first terrain point, where there is no ground. It is `Terminated`
    /// with no penalty when the hull passes the last terrain point, the end
    /// of the course; and `Truncated` once `steps` reaches
    /// `config.max_steps`. A step that diverges is `Terminated` with a reward
    /// of `0.0` (ADR 0107): a body of the world, the observation or the
    /// reward is non-finite. Every snapshot carries the three signed additive
    /// reward components in [`SnapshotMetadata::components`] under
    /// [`METADATA_KEY_PROGRESS`], [`METADATA_KEY_CONTROL`], and
    /// [`METADATA_KEY_FALL`] (all `0.0` on a diverged step).
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended; call [`reset`](Environment::reset) first. Returns
    /// [`EnvironmentError::InvalidAction`] if any component of `action` is
    /// outside `[-1, 1]` or is non-finite.
    ///
    /// # Panics
    ///
    /// Panics if a handle the environment holds names nothing in its world.
    /// Only a bug in the function that builds the world can cause that
    /// (ADR 0108).
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<BipedalWalkerObservation>, EnvironmentError> {
        // Guard first — ahead of even the action-validity check: the episode
        // being over is a fact about the *call sequence*, independent of whether
        // the action itself is well-formed, so the caller must hear about the
        // finished episode first. It also runs before `apply_motors`,
        // `world.step()` and the `steps` tick, so a rejected call leaves the
        // physics world, the step counter and the RNG stream exactly as the
        // terminal step left them (ADR 0029).
        self.guard.check()?;

        if !action.is_valid() {
            return Err(EnvironmentError::InvalidAction(format!(
                "BipedalWalkerAction components must be in [-1, 1], got {:?}",
                action.0
            )));
        }

        let x_before = self.hull_x();
        self.apply_motors(&action);
        self.world.step();
        self.steps += 1;
        self.update_contact_flags();

        let (progress, control) = Self::reward_components(&action, self.hull_x() - x_before);
        let reward = progress + control;

        let obs = self.observe();
        // Mirror the observation onto the state; see `BipedalWalkerState`.
        self.state.last_obs = obs.clone();

        // A diverged step ends the episode with no reward (ADR 0107): a body,
        // the observation or the reward is non-finite. It is a rule of the
        // step and not an assertion, so the state invariant, which includes a
        // finite `last_obs`, is asserted for every other step. The rest of
        // the invariant is the handles, which only `rebuild_world` writes, so
        // nothing a step can break goes unasserted on a diverged one.
        let diverged = !(self.world.motion_is_finite()
            && obs.is_finite()
            && progress.is_finite()
            && control.is_finite()
            && reward.is_finite());
        debug_assert!(
            diverged || self.state.is_valid(),
            "BipedalWalkerState invariant violated after step"
        );
        // The terrain is the only ground there is, so a hull past either end
        // of it has nothing under it. Behind the start is a fall, as the
        // reference environment scores it. Past the end the walker has
        // covered the course, which ends the episode with no penalty.
        let hull_x = self.hull_x();
        let fell = self.hull_touching_ground() || hull_x < self.course.start_x;
        let finished = hull_x > self.course.end_x;
        // The reward the step returns, fall penalty included, and its signed
        // additive components (`progress + control + fall_penalty == final_reward`).
        let (progress, control, fall_penalty, final_reward) = if diverged {
            (0.0, 0.0, 0.0, 0.0)
        } else if fell {
            (progress, control, -FALL_PENALTY, reward - FALL_PENALTY)
        } else {
            (progress, control, 0.0, reward)
        };
        let terminated = diverged || fell || finished;
        let status = if terminated {
            EpisodeStatus::Terminated
        } else if self.steps >= self.config.max_steps {
            EpisodeStatus::Truncated
        } else {
            EpisodeStatus::Running
        };

        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_PROGRESS, progress)
            .with(METADATA_KEY_CONTROL, control)
            .with(METADATA_KEY_FALL, fall_penalty);
        // Single exit: exactly one snapshot is built, and the guard is fed that
        // snapshot's own status, so no branch can forget to record.
        let snapshot = Snapshot {
            observation: obs,
            reward: ScalarReward(final_reward),
            status,
            metadata: Some(meta),
        };
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

// ---------------------------------------------------------------------------
// Scene rendering
// ---------------------------------------------------------------------------

/// The unit direction of lidar ray `i` of 10, from straight down (`i = 0`)
/// to straight up (`i = 9`) through straight ahead.
fn lidar_direction(i: usize) -> Vector {
    let step = f32::from(u8::try_from(i).unwrap_or(u8::MAX));
    let angle = PI * (step / 9.0 - 0.5);
    Vector::new(angle.cos(), angle.sin())
}

/// Lidar ray `i` as drawn: from `origin` along [`lidar_direction`] for
/// `reading` (the fraction of `range` the ray travelled before a hit).
fn lidar_ray(
    origin: rlevo_core::render::Point2,
    i: usize,
    reading: f32,
    range: f32,
) -> [rlevo_core::render::Point2; 2] {
    let reach = lidar_direction(i) * (reading * range);
    [
        origin,
        rlevo_core::render::Point2::new(origin.x + reach.x, origin.y + reach.y),
    ]
}

/// Draws the walker, `+y` up, in the world's units: `ground`, the outline of
/// every fixed collider (one per terrain segment); `hull` and
/// `legs`, each body's outline in its own pose; `lidar`, each ray from the
/// hull to what it hits, or to its full range; and `contacts`, the foot of
/// each lower leg touching the ground. Each frame's bounds are 10 units wide
/// around the hull and reach down past the lowest leg; a sink that keeps the
/// first frame's bounds, as the rerun sink does, opens on where the walker
/// starts.
impl rlevo_core::render::SceneSource for BipedalWalker {
    fn scene(&self) -> rlevo_core::render::Scene {
        use crate::box2d::physics::{body_point, cuboid_outlines, fixed_outlines};
        use rlevo_core::render::{Point2, Rect, Scene};

        let world = &self.world;
        let s = &self.state;
        let ground = fixed_outlines(world);
        let legs: Vec<_> = [
            s.leg1_upper_handle,
            s.leg1_lower_handle,
            s.leg2_upper_handle,
            s.leg2_lower_handle,
        ]
        .into_iter()
        .flat_map(|leg| cuboid_outlines(world, leg))
        .collect();
        let hull = cuboid_outlines(world, s.hull_handle);
        let hull_at = world.body(s.hull_handle).translation();
        let origin = Point2::new(hull_at.x, hull_at.y);
        let range = self.config.lidar_range;
        let lidar: Vec<[Point2; 2]> = self
            .cast_lidar(s)
            .iter()
            .enumerate()
            .map(|(i, &reading)| lidar_ray(origin, i, reading, range))
            .collect();
        let foot = (0.0, -LOWER_H / SCALE);
        let contacts = [
            (s.leg1_contact, s.leg1_lower_handle),
            (s.leg2_contact, s.leg2_lower_handle),
        ]
        .into_iter()
        .filter(|(touching, _)| *touching)
        .filter_map(|(_, leg)| body_point(world, leg, foot));
        let hull_x = hull_at.x;
        let lowest = hull
            .iter()
            .chain(&legs)
            .flatten()
            .fold(GROUND_Y - SCENE_FLOOR, |low, p| low.min(p.y - SCENE_MARGIN));
        Scene::new()
            .with_line_strips("ground", ground)
            .with_line_strips("hull", hull)
            .with_line_strips("legs", legs)
            .with_line_strips("lidar", lidar)
            .with_points("contacts", contacts)
            .with_bounds(Rect::new(
                Point2::new(hull_x - SCENE_HALF_WIDTH, lowest),
                Point2::new(hull_x + SCENE_HALF_WIDTH, GROUND_Y + SCENE_HEADROOM),
            ))
    }
}

#[cfg(test)]
mod tests {
    // These assert bit-exact determinism: two identically seeded runs must
    // produce byte-identical trajectories, which a tolerance would not test.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::base::Observation;

    /// Creates a default flat-terrain environment for use in tests.
    fn make_env() -> BipedalWalker {
        BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("valid config")
    }

    #[test]
    fn test_obs_shape() {
        assert_eq!(BipedalWalkerObservation::SHAPE, [24]);
    }

    #[test]
    fn test_reset_returns_running() {
        let mut env = make_env();
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
    }

    #[test]
    fn test_step_obs_all_finite() {
        let mut env = make_env();
        env.reset().unwrap();
        for _ in 0..10 {
            let action = BipedalWalkerAction([0.0; 4]);
            let snap = env.step(action).unwrap();
            assert!(
                snap.observation.is_finite(),
                "observation must be all-finite after every step"
            );
        }
    }

    #[test]
    fn test_d5_action_out_of_range() {
        let mut env = make_env();
        env.reset().unwrap();
        let bad_action = BipedalWalkerAction([2.0, 0.0, 0.0, 0.0]);
        assert!(
            env.step(bad_action).is_err(),
            "D5: out-of-range action must error"
        );
    }

    #[test]
    fn test_determinism() {
        let cfg = BipedalWalkerConfig {
            seed: 42,
            ..Default::default()
        };
        let actions: Vec<BipedalWalkerAction> = (0..20)
            .map(|i| BipedalWalkerAction([(i as f32 * 0.1).sin(); 4]))
            .collect();

        let run = |actions: &[BipedalWalkerAction]| {
            let mut env = BipedalWalker::with_config(cfg.clone()).expect("valid config");
            env.reset().unwrap();
            let mut last_obs = BipedalWalkerObservation::default();
            for a in actions {
                if let Ok(snap) = env.step(*a) {
                    last_obs = snap.observation.clone();
                }
            }
            last_obs.values
        };

        let a = run(&actions);
        let b = run(&actions);
        assert_eq!(
            a, b,
            "D5 determinism: identical seed + actions must give identical observations"
        );
    }

    #[test]
    fn test_terrain_generator_pluggable() {
        use crate::box2d::bipedal_walker::terrain::FlatTerrain;
        let cfg = BipedalWalkerConfig::default();
        let mut env =
            BipedalWalker::with_terrain(cfg, Box::new(FlatTerrain)).expect("valid config");
        let snap = env.reset().unwrap();
        assert!(snap.observation.is_finite());
    }

    #[test]
    fn test_joint_obs_not_dead() {
        // Regression: joint angle/speed observations used to be hardcoded
        // constants unrelated to the actual physics state; this test pins
        // them as live. Dims [4,6,9,11] are joint angles; [5,7,10,12] are
        // joint speeds.
        let mut env = make_env();
        let reset_snap = env.reset().unwrap();
        let reset_obs = reset_snap.observation.values;

        // Drive asymmetric motor targets so joints move differently. The
        // asymmetric drive topples the walker well inside 30 steps, and since
        // ADR 0044 a step past that terminal is rejected — so stop at the
        // terminal snapshot and assert on it. The joints have already moved by
        // then; the invariant under test is "the dims are live", not "the walker
        // survived 30 steps".
        let mut moved_obs = reset_obs;
        for _ in 0..30 {
            let action = BipedalWalkerAction([1.0, -1.0, -1.0, 1.0]);
            let snap = env.step(action).unwrap();
            moved_obs = snap.observation.values;
            if snap.status.is_done() {
                break;
            }
        }

        let joint_dims = [4usize, 5, 6, 7, 9, 10, 11, 12];

        // At least one joint-speed dim must be non-zero — proving speeds are
        // read from the physics world rather than hardcoded to 0.0.
        let speed_dims = [5usize, 7, 10, 12];
        assert!(
            speed_dims.iter().any(|&d| moved_obs[d] != 0.0),
            "all joint-speed dims are zero: {:?}",
            speed_dims.map(|d| moved_obs[d])
        );

        // The joint sub-vector must change from its reset-time values —
        // proving angles track posture rather than a fixed anchor constant.
        let reset_joints: Vec<f32> = joint_dims.iter().map(|&d| reset_obs[d]).collect();
        let moved_joints: Vec<f32> = joint_dims.iter().map(|&d| moved_obs[d]).collect();
        assert_ne!(
            reset_joints, moved_joints,
            "joint observation dims did not change after motion (dead obs)"
        );
    }

    #[test]
    fn test_hip_speed_obs_normalized_by_speed_const() {
        // Regression: joint-speed observations used to be dead/constant
        // rather than derived from real physics state; this test pins the
        // requirement that the reported dims divide the raw relative
        // angular velocity by the joint's speed constant.
        //
        // `speed_hip` appears in BOTH `apply_motors` (motor target = action *
        // speed) and `compute_observation` (divisor). To isolate the divisor we
        // drive the ZERO action: the motor target becomes `0 * speed = 0`
        // regardless of `speed_hip`, so the physics is byte-identical between two
        // envs that differ only in `speed_hip`. Gravity/settling still induces a
        // non-zero hip relative angvel, and that RAW angvel is identical in both
        // envs. Only the observation divisor differs, so the reported hip-speed
        // dims (v[5], v[10]) must scale as 1/speed_hip: doubling speed_hip halves
        // the reported speed. This fails if the `/speed` division is dropped.
        let run_settle = |speed_hip: f32| -> (f32, f32) {
            let cfg = BipedalWalkerConfig {
                speed_hip,
                seed: 123,
                ..Default::default()
            };
            let mut env = BipedalWalker::with_config(cfg).expect("valid config");
            env.reset().unwrap();
            // Zero action -> motor target 0 for all joints (speed-independent).
            // A few steps of gravity-driven settling build up hip angvel.
            let mut v = [0.0f32; 24];
            for _ in 0..8 {
                let snap = env.step(BipedalWalkerAction([0.0; 4])).unwrap();
                v = snap.observation.values;
            }
            (v[5], v[10])
        };

        let (slow_h1, slow_h2) = run_settle(4.0);
        let (fast_h1, fast_h2) = run_settle(8.0);

        // Guard against the near-zero case: the hips must have moved for the
        // ratio to be meaningful.
        assert!(
            fast_h1.abs() > 1e-4 && fast_h2.abs() > 1e-4,
            "hips did not move; cannot test normalization: {fast_h1}, {fast_h2}"
        );

        // speed_hip doubled -> reported hip speed halved (raw angvel identical).
        approx::assert_relative_eq!(slow_h1 / fast_h1, 2.0, epsilon = 1e-3);
        approx::assert_relative_eq!(slow_h2 / fast_h2, 2.0, epsilon = 1e-3);
    }

    #[test]
    fn test_with_config_dispatches_terrain() {
        use crate::box2d::bipedal_walker::config::BipedalTerrain;

        // Build one env per terrain preset via with_config; each must construct
        // successfully and reset to a finite observation, AND select the matching
        // generator. Asserting the active generator's debug string regression-
        // guards the dispatch: the pre-fix code hardcoded FlatTerrain for every
        // preset, so the Rough/Hardcore expectations below fail against it.
        for (terrain, expected) in [
            (BipedalTerrain::Flat, "FlatTerrain"),
            (BipedalTerrain::Rough, "RoughTerrain"),
            (BipedalTerrain::Hardcore, "HardcoreTerrain"),
        ] {
            let cfg = BipedalWalkerConfig {
                terrain,
                seed: 7,
                ..Default::default()
            };
            let mut env = BipedalWalker::with_config(cfg).expect("valid config");
            assert!(
                env.terrain_debug().contains(expected),
                "with_config({terrain:?}) selected {:?}, expected {expected}",
                env.terrain_debug()
            );
            let snap = env.reset().unwrap();
            assert!(
                snap.observation.is_finite(),
                "reset obs must be finite for terrain {terrain:?}"
            );
        }
    }

    /// Test-only generator: returns a decreasing-x polyline (violates the
    /// non-decreasing-x output contract).
    #[derive(Debug)]
    struct DecreasingXTerrain;

    impl TerrainGenerator for DecreasingXTerrain {
        fn generate(&self, _rng: &mut dyn rand::Rng) -> Vec<[f32; 2]> {
            // 5.0 -> 1.0 is a backwards step.
            vec![[-10.0, 0.0], [5.0, 0.0], [1.0, 0.0]]
        }
    }

    /// Test-only generator: returns fewer than two points.
    #[derive(Debug)]
    struct TooFewPointsTerrain;

    impl TerrainGenerator for TooFewPointsTerrain {
        fn generate(&self, _rng: &mut dyn rand::Rng) -> Vec<[f32; 2]> {
            vec![[-10.0, 0.0]]
        }
    }

    /// Test-only generator: valid on the first call (construction), invalid on
    /// every subsequent call (reset) — so the `reset()` chokepoint reject branch
    /// and the `EnvironmentError::Config` conversion are exercised end-to-end.
    #[derive(Debug)]
    struct ValidThenInvalidTerrain {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl TerrainGenerator for ValidThenInvalidTerrain {
        fn generate(&self, _rng: &mut dyn rand::Rng) -> Vec<[f32; 2]> {
            let n: usize = self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n == 0 {
                // Valid flat polyline for construction.
                (0..=200).map(|i| [i as f32 - 10.0, 0.0]).collect()
            } else {
                // Invalid (decreasing x) for the reset rebuild.
                vec![[-10.0, 0.0], [5.0, 0.0], [1.0, 0.0]]
            }
        }
    }

    /// Test-only generator: every point but one is sound, and that one has
    /// the given x and y.
    #[derive(Debug)]
    struct OneBadPointTerrain([f32; 2]);

    impl TerrainGenerator for OneBadPointTerrain {
        fn generate(&self, _rng: &mut dyn rand::Rng) -> Vec<[f32; 2]> {
            vec![[-10.0, 0.0], self.0, [190.0, 0.0]]
        }
    }

    /// The message of the `Custom` kind a terrain refusal carries.
    fn terrain_refusal(terrain: Box<dyn TerrainGenerator>) -> &'static str {
        let err = BipedalWalker::with_terrain(BipedalWalkerConfig::default(), terrain)
            .expect_err("the terrain breaks its output contract");
        assert_eq!(
            err.field, "terrain",
            "the refusal names the terrain: {err:?}"
        );
        match err.kind {
            ConstraintKind::Custom(message) => message,
            other => panic!("a terrain refusal is a Custom kind, got {other:?}"),
        }
    }

    /// Each way a generator can break its contract is refused with a message
    /// of its own. One message used to stand for both.
    #[test]
    fn test_rebuild_world_says_which_terrain_rule_was_broken() {
        let too_few = terrain_refusal(Box::new(TooFewPointsTerrain));
        let backwards = terrain_refusal(Box::new(DecreasingXTerrain));
        assert!(too_few.contains("fewer than 2"), "got: {too_few}");
        assert!(backwards.contains("decreases"), "got: {backwards}");
        assert_ne!(too_few, backwards, "the two refusals read differently");
    }

    /// A point with a `NaN` or an infinite coordinate is refused. A `NaN` x
    /// used to pass, since no comparison with it is true, and the ground was
    /// then built from it.
    #[test]
    fn test_rebuild_world_rejects_a_non_finite_terrain_point() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for point in [[bad, 0.0], [50.0, bad]] {
                let message = terrain_refusal(Box::new(OneBadPointTerrain(point)));
                assert!(
                    message.contains("not finite"),
                    "{point:?} is refused as non-finite, got: {message}"
                );
            }
        }
        assert!(
            BipedalWalker::with_terrain(
                BipedalWalkerConfig::default(),
                Box::new(OneBadPointTerrain([50.0, 3.0]))
            )
            .is_ok(),
            "the same terrain with a finite point builds"
        );
    }

    #[test]
    fn test_rebuild_world_rejects_invalid_terrain() {
        // Regression / ADR 0040: the rebuild_world chokepoint rejects a
        // generator that violates the output contract (guarding against the
        // non-monotonic-terrain defect that could otherwise produce a
        // backwards ground collider). Construction routes through build ->
        // rebuild_world, so both sub-cases surface as Err(ConfigError) at
        // with_terrain time.
        let cfg_a: BipedalWalkerConfig = BipedalWalkerConfig::default();
        let err_a: ConfigError =
            BipedalWalker::with_terrain(cfg_a, Box::new(DecreasingXTerrain)).unwrap_err();
        assert_eq!(
            err_a.field, "terrain",
            "decreasing-x terrain must be rejected on the `terrain` field"
        );

        let cfg_b: BipedalWalkerConfig = BipedalWalkerConfig::default();
        let err_b: ConfigError =
            BipedalWalker::with_terrain(cfg_b, Box::new(TooFewPointsTerrain)).unwrap_err();
        assert_eq!(
            err_b.field, "terrain",
            "<2-point terrain must be rejected on the `terrain` field"
        );
    }

    #[test]
    fn test_reset_maps_invalid_terrain_to_config_error() {
        // Regression / ADR 0040: a generator valid at construction but invalid
        // on the reset rebuild must surface as EnvironmentError::Config(_) —
        // exercising the `#[from] ConfigError` conversion in `reset()`.
        let cfg: BipedalWalkerConfig = BipedalWalkerConfig::default();
        let terrain = Box::new(ValidThenInvalidTerrain {
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut env: BipedalWalker =
            BipedalWalker::with_terrain(cfg, terrain).expect("first build must be valid");
        let err: EnvironmentError = env.reset().unwrap_err();
        assert!(
            matches!(err, EnvironmentError::Config(_)),
            "reset must map an invalid-terrain ConfigError to EnvironmentError::Config, got {err:?}"
        );
    }

    #[test]
    fn test_reset_finite_obs_all_terrains() {
        // Regression: reset() must succeed and yield finite observations for
        // every terrain preset. Hardcore is swept over several seeds because
        // its procedural geometry (and the old backwards-collider bug) is
        // seed-dependent.
        use crate::box2d::bipedal_walker::config::BipedalTerrain;

        for terrain in [BipedalTerrain::Flat, BipedalTerrain::Rough] {
            let cfg = BipedalWalkerConfig {
                terrain,
                seed: 1,
                ..Default::default()
            };
            let mut env = BipedalWalker::with_config(cfg).expect("valid config");
            let snap = env.reset().expect("reset must succeed");
            assert!(
                snap.observation.is_finite(),
                "reset obs must be finite for {terrain:?}"
            );
        }

        for seed in 0..16u64 {
            let cfg = BipedalWalkerConfig {
                terrain: BipedalTerrain::Hardcore,
                seed,
                ..Default::default()
            };
            let mut env = BipedalWalker::with_config(cfg).expect("valid config");
            let snap = env.reset().expect("hardcore reset must succeed");
            assert!(
                snap.observation.is_finite(),
                "hardcore reset obs must be finite for seed {seed}"
            );
        }
    }

    // ── post-terminal step guard (ADR 0044) ───────────────────────────────────

    /// Upper bound on the steps the zero-action walker may take before the test calls it a
    /// regression. Measured on the default flat-terrain config: the unactuated walker's hull hits
    /// the ground long before it (`Terminated`, via hull contact; the 1600-step truncation
    /// never comes into play). The slack is generous so a legitimate physics
    /// tweak does not turn the test flaky, but bounded so a broken termination check fails loudly
    /// instead of hanging.
    const FALL_STEP_CAP: usize = 800;

    /// Drives a fresh episode to a real terminal by doing nothing: an
    /// unactuated walker topples and the hull contacts the ground. The episode
    /// ends through the genuine physics path an agent would hit, not by writing
    /// state directly.
    fn drive_to_fall(env: &mut BipedalWalker) -> Snapshot<BipedalWalkerObservation> {
        env.reset().expect("reset must succeed");
        for _ in 0..FALL_STEP_CAP {
            let snap = env
                .step(BipedalWalkerAction([0.0; 4]))
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("an unactuated walker must fall within {FALL_STEP_CAP} steps");
    }

    #[test]
    /// `BipedalWalker` satisfies the shared post-terminal conformance check:
    /// once the walker has fallen, a further step with a *legal* action fails
    /// with `StepAfterEpisodeEnd` carrying the status that ended the episode.
    /// The replayed action is all-zeros — squarely inside `[-1, 1]` — so the
    /// rejection can only be on call-sequence grounds, never on the action's own
    /// validity.
    fn test_bipedal_walker_rejects_post_terminal_step() {
        let mut env = make_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_fall, BipedalWalkerAction([0.0; 4]));
    }

    #[test]
    /// A rejected post-terminal step must mutate nothing observable. The fallen hull stays in
    /// contact with the ground, so before the guard a further step advanced the physics world and
    /// the step counter.
    fn test_bipedal_walker_post_terminal_step_does_not_mutate_state() {
        let mut env = make_env();
        let terminal = drive_to_fall(&mut env);
        assert!(terminal.status.is_done(), "the fall must end the episode");
        let ended = terminal.status;

        let obs_at_end = terminal.observation.values;
        let steps_at_end = env.steps;

        let err = env
            .step(BipedalWalkerAction([0.0; 4]))
            .expect_err("a step after the fall must return Err, not another snapshot");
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
        // Recomputed from the *live* physics world, so equality here proves the
        // rejected call never ran `world.step()`.
        assert_eq!(
            env.compute_observation(env.state_for_test()).values,
            obs_at_end,
            "a rejected step must leave the observation byte-identical"
        );
        assert_eq!(
            env.guard.status(),
            ended,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// `reset()` re-opens a finished episode, so a latched guard cannot strand
    /// the environment for the rest of the run.
    fn test_bipedal_walker_reset_reopens_terminated_episode() {
        let mut env = make_env();
        drive_to_fall(&mut env);
        assert!(
            env.step(BipedalWalkerAction([0.0; 4])).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        let first = env.reset().expect("reset must succeed after termination");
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
            .step(BipedalWalkerAction([0.0; 4]))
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
    use rlevo_core::render::{Point2, Primitive, Scene, SceneSource};

    use super::{BipedalWalker, PI};
    use crate::box2d::bipedal_walker::action::BipedalWalkerAction;
    use crate::box2d::bipedal_walker::config::{BipedalTerrain, BipedalWalkerConfig};

    fn strips(scene: &Scene, name: &str) -> Vec<Vec<Point2>> {
        match scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips.clone(),
            other => panic!("{name}: {other:?}"),
        }
    }

    fn walker(terrain: BipedalTerrain, seed: u64) -> BipedalWalker {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            terrain,
            seed,
            ..BipedalWalkerConfig::default()
        })
        .expect("valid config");
        env.reset().expect("reset");
        env
    }

    /// The ground is one segment per pair of terrain points, and a reset
    /// with rough terrain draws a different ground.
    #[test]
    fn the_ground_is_every_fixed_collider_and_changes_with_the_terrain() {
        let env = walker(BipedalTerrain::Rough, 1);
        let ground = strips(&env.scene(), "ground");
        assert_eq!(ground.len(), 200, "one segment per pair of 201 points");
        assert!(ground.iter().all(|s| s.len() == 5 && s[0] == s[4]));
        let mut again = env;
        again.reset().expect("reset");
        assert_ne!(strips(&again.scene(), "ground"), ground);
    }

    /// The lidar is one ray per reading the observation holds, from the
    /// hull's centre, as long as its reading times the range.
    #[test]
    fn the_lidar_rays_are_as_long_as_their_readings() {
        let env = walker(BipedalTerrain::Flat, 0);
        let rays = strips(&env.scene(), "lidar");
        assert_eq!(rays.len(), 10);
        let hull = env.world.bodies().get(env.state.hull_handle).expect("hull");
        let origin = Point2::new(hull.translation().x, hull.translation().y);
        let readings = env.cast_lidar(&env.state);
        for (ray, reading) in rays.iter().zip(readings) {
            assert_eq!(ray[0], origin);
            let length = (ray[1].x - ray[0].x).hypot(ray[1].y - ray[0].y);
            assert!((length - reading * env.config.lidar_range).abs() < 1e-4);
        }
    }

    /// A ray is drawn from its origin, as long as its reading times the
    /// range, at its own angle: ray 0 straight down, ray 9 straight up, the
    /// rays between sweeping forward through straight ahead, 20 degrees apart.
    #[test]
    fn a_ray_is_drawn_at_its_angle_and_length() {
        let origin = Point2::new(1.0, 2.0);
        for i in 0..10_u8 {
            let [from, to] = super::lidar_ray(origin, usize::from(i), 0.5, 10.0);
            assert_eq!(from, origin);
            let (dx, dy) = (to.x - origin.x, to.y - origin.y);
            assert!((dx.hypot(dy) - 5.0).abs() < 1e-4, "ray {i}: length");
            let angle = PI * (f32::from(i) / 9.0 - 0.5);
            assert!((dy.atan2(dx) - angle).abs() < 1e-5, "ray {i}: angle");
            assert!(dx > -1e-4, "ray {i} points forward");
        }
        let [_, down] = super::lidar_ray(origin, 0, 0.5, 10.0);
        assert!(
            (down.x - 1.0).abs() < 1e-5 && (down.y + 3.0).abs() < 1e-5,
            "{down:?}"
        );
    }

    /// Every point of the hull and the legs is inside the frame's bounds,
    /// at reset and after the walker has settled.
    #[test]
    fn the_bounds_hold_the_whole_walker() {
        let mut env = walker(BipedalTerrain::Flat, 0);
        for step in 0..=30 {
            if step > 0 {
                env.step(BipedalWalkerAction([0.0; 4])).expect("step");
            }
            let scene = env.scene();
            let bounds = scene.bounds().expect("bounds");
            for part in ["hull", "legs"] {
                for p in strips(&scene, part).iter().flatten() {
                    assert!(
                        p.x >= bounds.min().x
                            && p.x <= bounds.max().x
                            && p.y >= bounds.min().y
                            && p.y <= bounds.max().y,
                        "step {step}: {part} point {p:?} outside {bounds:?}"
                    );
                }
            }
        }
    }

    /// Drawing every step, lidar cast again included, leaves the trajectory
    /// bit for bit the same.
    #[test]
    fn drawing_does_not_change_the_dynamics() {
        let run = |draw: bool| {
            let mut env = walker(BipedalTerrain::Rough, 3);
            let mut rewards = Vec::new();
            for i in 0..150_u16 {
                if draw {
                    let _ = env.scene();
                }
                let a = f32::from(i % 7) / 7.0 - 0.5;
                let snap = env
                    .step(BipedalWalkerAction([a, -a, 0.5 * a, 0.0]))
                    .expect("step");
                rewards.push(snap.reward.0.to_bits());
                if snap.status.is_done() {
                    break;
                }
            }
            rewards
        };
        assert_eq!(run(false), run(true));
    }

    /// A lower leg in contact draws its foot; with neither in contact,
    /// nothing is drawn.
    #[test]
    fn contacts_follow_the_flags() {
        let mut env = walker(BipedalTerrain::Flat, 0);
        for _ in 0..50 {
            env.step(BipedalWalkerAction([0.0; 4])).expect("step");
        }
        let count = |env: &BipedalWalker| match env
            .scene()
            .parts()
            .find(|(n, _)| *n == "contacts")
            .map(|(_, p)| p)
        {
            Some(Primitive::Points { positions, .. }) => positions.len(),
            other => panic!("contacts: {other:?}"),
        };
        let flags = usize::from(env.state.leg1_contact) + usize::from(env.state.leg2_contact);
        assert!(flags > 0, "standing, a leg touches");
        assert_eq!(count(&env), flags);
        // Each contact is the middle of its lower leg's bottom edge, the
        // edge the outline draws first.
        let scene = env.scene();
        let feet = match scene
            .parts()
            .find(|(n, _)| *n == "contacts")
            .map(|(_, p)| p)
        {
            Some(Primitive::Points { positions, .. }) => positions.clone(),
            other => panic!("contacts: {other:?}"),
        };
        let lowers = [
            (env.state.leg1_contact, env.state.leg1_lower_handle),
            (env.state.leg2_contact, env.state.leg2_lower_handle),
        ];
        let expected: Vec<Point2> = lowers
            .iter()
            .filter(|(touching, _)| *touching)
            .map(|&(_, leg)| {
                let o = crate::box2d::physics::cuboid_outlines(&env.world, leg)[0];
                Point2::new(f32::midpoint(o[0].x, o[1].x), f32::midpoint(o[0].y, o[1].y))
            })
            .collect();
        assert_eq!(feet.len(), expected.len());
        for (foot, want) in feet.iter().zip(&expected) {
            assert!(
                (foot.x - want.x).abs() < 1e-4 && (foot.y - want.y).abs() < 1e-4,
                "{foot:?} is not the foot {want:?}"
            );
        }
        env.state.leg1_contact = false;
        env.state.leg2_contact = false;
        assert_eq!(count(&env), 0);
    }
}

#[cfg(test)]
mod diverged_step_tests {
    //! A diverged step ends the episode (ADR 0107). The config here
    //! validates: its values are finite, and too large for the solver.
    // Exact comparison is intentional throughout this test module: a diverged
    // step's reward is the literal `0.0`, assigned and read back without
    // arithmetic. A tolerance would let a small non-zero reward pass.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};

    use super::{BipedalWalker, METADATA_KEY_CONTROL, METADATA_KEY_FALL, METADATA_KEY_PROGRESS};
    use rlevo_core::config::{ConstraintKind, Validate};

    use crate::box2d::bipedal_walker::{BipedalWalkerAction, BipedalWalkerConfig};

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

    /// Motors no step survives.
    fn diverging() -> BipedalWalker {
        BipedalWalker::with_config(BipedalWalkerConfig {
            motors_torque: 1e30,
            speed_hip: 1e30,
            speed_knee: 1e30,
            ..BipedalWalkerConfig::default()
        })
        .unwrap()
    }

    const FULL: BipedalWalkerAction = BipedalWalkerAction([1.0, -1.0, 1.0, -1.0]);

    /// The first full-torque step diverges: `Terminated` with reward `0.0`,
    /// and not the `-100` of a fall, with the observation as read.
    #[test]
    fn test_diverged_step_terminates_with_zero_reward() {
        let mut env = diverging();
        let reset = env.reset().unwrap();
        assert!(
            reset.observation.is_finite(),
            "the reset is an ordinary one"
        );

        let snap = env.step(FULL).unwrap();
        assert!(
            !snap.observation.is_finite(),
            "the motors must diverge the step, got {:?}",
            snap.observation
        );
        assert_eq!(
            snap.status,
            EpisodeStatus::Terminated,
            "a diverged step ends the episode"
        );
        assert_eq!(
            snap.reward.0, 0.0,
            "a diverged step earns nothing, and not the -100 of a fall"
        );
        let meta = snap.metadata.as_ref().expect("diverged step metadata");
        assert_eq!(
            meta.components[METADATA_KEY_PROGRESS], 0.0,
            "diverged step progress component must be 0.0"
        );
        assert_eq!(
            meta.components[METADATA_KEY_CONTROL], 0.0,
            "diverged step control component must be 0.0"
        );
        assert_eq!(
            meta.components[METADATA_KEY_FALL], 0.0,
            "diverged step fall component must be 0.0"
        );
        assert_refused_as_terminated(env.step(FULL));
    }

    /// Stepping a non-finite world on makes the broad phase index out of
    /// bounds within twenty steps. Ending the episode on the first diverged
    /// step is what keeps the walker from reaching that, episode after
    /// episode.
    #[test]
    fn test_diverged_episodes_never_reach_the_broad_phase_panic() {
        let mut env = diverging();
        for episode in 0..30 {
            let reset = env.reset().unwrap();
            assert!(reset.observation.is_finite(), "episode {episode}");
            let mut steps = 0;
            loop {
                steps += 1;
                assert!(steps <= 3, "episode {episode} ran past its diverged step");
                if env.step(FULL).unwrap().status.is_done() {
                    break;
                }
            }
        }
    }

    /// A world that diverges in its warm-start step is refused. No config
    /// is known to diverge it, so a body is corrupted before the step is
    /// taken again.
    #[test]
    fn test_bipedal_walker_warm_start_refuses_a_diverged_world() {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig::default()).unwrap();
        assert!(
            env.warm_start().is_ok(),
            "a second warm-start step on a sound world is accepted"
        );
        let hull = env.state.hull_handle;
        env.world
            .bodies_mut()
            .get_mut(hull)
            .unwrap()
            .set_linvel(rapier2d::math::Vector::new(f32::NAN, 0.0), true);
        let err = env
            .warm_start()
            .expect_err("a non-finite body after the step is refused");
        assert_eq!(err.field, "gravity", "the refusal names a field: {err:?}");
        assert!(
            matches!(err.kind, ConstraintKind::Custom(_)),
            "it is no range or sign rule that was broken: {:?}",
            err.kind
        );
    }

    /// Every finite gravity builds a walker whose reset reads finite. Before
    /// the walker was built clear of the ground, gravities of `1e28` and of
    /// `1e35` and beyond threw it out of the ground it started inside, and
    /// its reset read `NaN`.
    #[test]
    fn test_bipedal_walker_builds_and_resets_finite_under_any_finite_gravity() {
        for gravity in [
            -1e38, -1e35, -1e30, -1e28, -1e20, -1e6, -9.8, 0.0, 9.8, 1e28, 1e38,
        ] {
            let config = BipedalWalkerConfig {
                gravity,
                ..BipedalWalkerConfig::default()
            };
            assert!(config.validate().is_ok(), "gravity = {gravity} validates");
            let mut env = BipedalWalker::with_config(config)
                .unwrap_or_else(|err| panic!("gravity = {gravity} must build: {err:?}"));
            let reset = env.reset().unwrap();
            assert!(
                reset.observation.is_finite(),
                "gravity = {gravity}: the reset reads finite, got {:?}",
                reset.observation
            );
        }
    }
}

#[cfg(test)]
mod spawn_and_lidar_tests {
    use rlevo_core::environment::{Environment, EpisodeStatus};

    use super::{BipedalWalker, GROUND_Y, TERRAIN_HALF_THICKNESS, WALKER_GROUPS, lidar_direction};
    use crate::box2d::bipedal_walker::{BipedalTerrain, BipedalWalkerAction, BipedalWalkerConfig};

    /// The height of the surface the walker stands on at its spawn point.
    const SURFACE_Y: f32 = GROUND_Y + TERRAIN_HALF_THICKNESS;
    const IDLE: BipedalWalkerAction = BipedalWalkerAction([0.0; 4]);
    const TERRAINS: [BipedalTerrain; 3] = [
        BipedalTerrain::Flat,
        BipedalTerrain::Rough,
        BipedalTerrain::Hardcore,
    ];

    fn walker(terrain: BipedalTerrain) -> BipedalWalker {
        BipedalWalker::with_config(BipedalWalkerConfig {
            terrain,
            ..BipedalWalkerConfig::default()
        })
        .unwrap()
    }

    /// The lowest point of each of the walker's five colliders.
    fn lowest_points(env: &BipedalWalker) -> [f32; 5] {
        let s = &env.state;
        [
            s.hull_handle,
            s.leg1_upper_handle,
            s.leg1_lower_handle,
            s.leg2_upper_handle,
            s.leg2_lower_handle,
        ]
        .map(|body| {
            let collider = env.world.bodies().get(body).unwrap().colliders()[0];
            env.world
                .colliders()
                .get(collider)
                .unwrap()
                .compute_aabb()
                .mins
                .y
        })
    }

    /// Every part of the walker is in the walker's collision groups, the hull
    /// with the legs: a hull left out would meet a lower leg as a knee bends,
    /// and a hull that touches anything ends the episode as a fall.
    #[test]
    fn test_bipedal_walker_parts_collide_with_the_terrain_alone() {
        let env = walker(BipedalTerrain::Flat);
        let s = &env.state;
        for (part, body) in [
            ("hull", s.hull_handle),
            ("leg 1 upper", s.leg1_upper_handle),
            ("leg 1 lower", s.leg1_lower_handle),
            ("leg 2 upper", s.leg2_upper_handle),
            ("leg 2 lower", s.leg2_lower_handle),
        ] {
            let collider = env.world.bodies().get(body).unwrap().colliders()[0];
            let groups = env
                .world
                .colliders()
                .get(collider)
                .unwrap()
                .collision_groups();
            assert_eq!(
                groups, WALKER_GROUPS,
                "the {part} is in the walker's groups"
            );
            assert!(
                !groups.test(WALKER_GROUPS),
                "the {part} does not collide with another part of the walker"
            );
        }
        let ground: Vec<_> = env
            .world
            .bodies()
            .iter()
            .filter(|(_, body)| body.is_fixed())
            .flat_map(|(_, body)| body.colliders())
            .collect();
        assert!(!ground.is_empty(), "the terrain is fixed colliders");
        for collider in ground {
            let groups = env.world.colliders().get(*collider).unwrap();
            assert!(
                groups.collision_groups().test(WALKER_GROUPS),
                "every terrain segment collides with the walker"
            );
        }
    }

    /// No part of the walker starts inside the ground, and its feet start
    /// close above it. The lower legs used to reach 1.2 units below the
    /// surface.
    #[test]
    fn test_bipedal_walker_spawns_with_its_feet_above_the_ground() {
        for terrain in TERRAINS {
            let mut env = walker(terrain);
            env.reset().unwrap();
            let lowest = lowest_points(&env);
            for (part, y) in lowest.iter().enumerate() {
                assert!(
                    *y > SURFACE_Y,
                    "{terrain:?}: part {part} reaches {y}, the surface is at {SURFACE_Y}"
                );
            }
            for foot in [lowest[2], lowest[4]] {
                assert!(
                    foot - SURFACE_Y < 0.1,
                    "{terrain:?}: a foot starts {} above the surface, which is a drop",
                    foot - SURFACE_Y
                );
            }
        }
    }

    /// The contact flags say whether a foot is on the ground. A walker in
    /// the air reads neither, and one that has landed reads both. While its
    /// legs collided with each other, both flags were set from the first
    /// step whatever the ground did.
    #[test]
    fn test_bipedal_walker_contact_flags_follow_the_ground() {
        for terrain in TERRAINS {
            let mut env = walker(terrain);
            let reset = env.reset().unwrap();
            assert_eq!(
                reset.observation.leg_contacts(),
                [false, false],
                "{terrain:?}: no foot touches at reset"
            );
            let first = env.step(IDLE).unwrap();
            assert_eq!(
                first.observation.leg_contacts(),
                [false, false],
                "{terrain:?}: one step on, the walker is still in the air"
            );
            let mut landed = first;
            for _ in 0..20 {
                landed = env.step(IDLE).unwrap();
            }
            assert_eq!(
                landed.observation.leg_contacts(),
                [true, true],
                "{terrain:?}: both feet are on the ground once it has landed"
            );
        }
    }

    /// An idle walker lands on its feet: half a second in, its feet rest on
    /// the surface, its hull is level and clear of the ground, and the
    /// episode runs on. Its legs used to hang through the ground.
    ///
    /// It does not stay up. Its knees settle against their stops, which
    /// leaves it off balance, and nothing but a policy balances it.
    #[test]
    fn test_bipedal_walker_stands_on_the_ground_after_it_lands() {
        for terrain in TERRAINS {
            let mut env = walker(terrain);
            env.reset().unwrap();
            let mut snap = env.step(IDLE).unwrap();
            for _ in 0..24 {
                snap = env.step(IDLE).unwrap();
            }
            assert_eq!(
                snap.status,
                EpisodeStatus::Running,
                "{terrain:?}: landing does not end the episode"
            );
            assert!(
                snap.observation.hull_angle().abs() < 0.05,
                "{terrain:?}: the hull is level, angle {}",
                snap.observation.hull_angle()
            );
            assert!(
                !env.hull_touching_ground(),
                "{terrain:?}: the hull touches nothing while the walker stands"
            );
            let lowest = lowest_points(&env);
            for foot in [lowest[2], lowest[4]] {
                assert!(
                    (foot - SURFACE_Y).abs() < 0.02,
                    "{terrain:?}: a foot rests at {foot}, the surface is at {SURFACE_Y}"
                );
            }
        }
    }

    /// The lidar reads the terrain and not the walker. Its rays start inside
    /// the hull, and every one of them used to read the hull at zero.
    ///
    /// On flat ground at reset the hull is level, so the rays that point
    /// below the horizon meet the ground at the distance geometry gives, if
    /// that is within `lidar_range`, and the other rays meet nothing.
    #[test]
    fn test_bipedal_walker_lidar_reads_the_terrain_and_not_the_walker() {
        let mut env = walker(BipedalTerrain::Flat);
        let reset = env.reset().unwrap();
        let lidar = reset.observation.lidar();
        let hull = env.world.bodies().get(env.state.hull_handle).unwrap();
        let height = hull.translation().y - SURFACE_Y;
        assert!(height > 2.0, "the hull is a leg's length up, got {height}");
        let mut in_range = 0;

        for (ray, reading) in lidar.iter().enumerate() {
            let direction = lidar_direction(ray);
            let down = -direction.y;
            if down > 0.0 && height / down < env.config.lidar_range {
                let distance = height / down;
                in_range += 1;
                let expected = distance / env.config.lidar_range;
                assert!(
                    (reading - expected).abs() < 1e-4,
                    "ray {ray} points down and meets the surface at {expected}, read {reading}"
                );
                assert!(
                    *reading > 0.0 && *reading < 1.0,
                    "ray {ray} reads a hit within range, got {reading}"
                );
            } else {
                assert!(
                    (reading - 1.0).abs() < f32::EPSILON,
                    "ray {ray} meets nothing within range, read {reading}"
                );
            }
        }
        assert_eq!(
            lidar.iter().filter(|r| **r < 1.0).count(),
            in_range,
            "the rays that read a hit are the ones the ground is in range of: {lidar:?}"
        );
        assert!(
            (3..5).contains(&in_range),
            "the steep rays reach the ground and the shallowest one below the horizon does not: {in_range}"
        );
    }

    /// The readings stay the terrain's while the walker moves: a ray that
    /// read the hull or a leg would read zero.
    #[test]
    fn test_bipedal_walker_lidar_never_reads_zero_while_it_stands() {
        for terrain in TERRAINS {
            let mut env = walker(terrain);
            env.reset().unwrap();
            for step in 0..60 {
                let snap = env.step(IDLE).unwrap();
                let lidar = snap.observation.lidar();
                assert!(
                    lidar.iter().all(|r| *r > 0.0),
                    "{terrain:?}, step {step}: a ray read the walker: {lidar:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod motor_and_reward_tests {
    // Exact comparison is intentional where this module uses it: two walkers
    // that differ only in a value the motion must not depend on are compared
    // bit for bit, and a running sum is compared with the same additions made
    // in the same order. A tolerance would let a real dependence pass.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::{Environment, EpisodeStatus};

    use super::{BipedalWalker, CONTROL_WEIGHT, FALL_PENALTY, PROGRESS_WEIGHT};
    use crate::box2d::bipedal_walker::{BipedalWalkerAction, BipedalWalkerConfig};

    const IDLE: BipedalWalkerAction = BipedalWalkerAction([0.0; 4]);
    const DRIVE: BipedalWalkerAction = BipedalWalkerAction([1.0, -1.0, -1.0, 1.0]);
    /// A bound on every loop below, so that a walker that never falls fails a
    /// test and does not hang it.
    const STEP_CAP: usize = 400;

    fn walker(motors_torque: f32) -> BipedalWalker {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            motors_torque,
            ..BipedalWalkerConfig::default()
        })
        .unwrap();
        env.reset().unwrap();
        env
    }

    /// The first hip's speed relative to the hull, in rad/s, over four steps
    /// of a full command on that joint alone.
    fn hip_speeds(env: &mut BipedalWalker) -> [f32; 4] {
        let speed_hip = env.config.speed_hip;
        std::array::from_fn(|_| {
            let snap = env.step(BipedalWalkerAction([1.0, 0.0, 0.0, 0.0])).unwrap();
            snap.observation.joint_speeds()[0] * speed_hip
        })
    }

    /// `motors_torque` is the motor's torque cap and nothing else. A leg that
    /// swings free needs less than the default cap, so raising the cap
    /// changes nothing. It used to be the motor's gain as well, and a cap of
    /// 8000 swung the leg half as fast again on the first step.
    #[test]
    fn test_bipedal_walker_motors_torque_does_not_change_an_unloaded_motor() {
        let default_cap = hip_speeds(&mut walker(80.0));
        for cap in [800.0, 8000.0, 8e6] {
            assert_eq!(
                hip_speeds(&mut walker(cap)),
                default_cap,
                "a cap of {cap} moves a free leg as a cap of 80 does"
            );
        }
        assert!(
            default_cap[0] > 1.5 && default_cap[3] > 3.0 && default_cap[3] < 4.0,
            "the motor closes on 4 rad/s over a few steps: {default_cap:?}"
        );
        assert!(
            default_cap.windows(2).all(|w| w[1] > w[0]),
            "and keeps closing on it: {default_cap:?}"
        );
    }

    /// The first hip's speed over four steps of no command at all. The leg
    /// still moves: the walker is landing, and its knees settle against
    /// their stops.
    fn idle_hip_speeds(env: &mut BipedalWalker) -> [f32; 4] {
        let speed_hip = env.config.speed_hip;
        std::array::from_fn(|_| env.step(IDLE).unwrap().observation.joint_speeds()[0] * speed_hip)
    }

    /// The cap still caps: a motor allowed almost no torque moves the leg
    /// no differently from no command, where the default motor drives it.
    #[test]
    fn test_bipedal_walker_motors_torque_limits_the_motor() {
        let starved = hip_speeds(&mut walker(0.01))[3] - idle_hip_speeds(&mut walker(0.01))[3];
        let driven = hip_speeds(&mut walker(80.0))[3] - idle_hip_speeds(&mut walker(80.0))[3];
        assert!(driven > 3.0, "the default motor drives the hip: {driven}");
        assert!(
            starved.abs() < 0.05 * driven,
            "a cap of 0.01 changes the hip's speed by {starved}, the default cap by {driven}"
        );
    }

    /// The progress term of the reward is the distance the hull moved over
    /// the step, at its weight, on every step and on the last.
    /// It used to be the hull's velocity at the end of the step, which
    /// differs from it by up to 0.16 in this episode.
    #[test]
    fn test_bipedal_walker_reward_pays_for_distance_covered() {
        let mut env = walker(80.0);
        let dt = env.config.dt;
        let control = CONTROL_WEIGHT * DRIVE.0.iter().map(|a| a.abs()).sum::<f32>();
        let mut widest_gap = 0.0_f32;
        for step in 1..=STEP_CAP {
            let before = env.hull_x();
            let snap = env.step(DRIVE).unwrap();
            let moved = env.hull_x() - before;
            let hull = env.world.bodies().get(env.state.hull_handle).unwrap();
            widest_gap = widest_gap.max((hull.linvel().x - moved / dt).abs());
            if snap.status == EpisodeStatus::Running {
                assert_eq!(
                    snap.reward.0,
                    PROGRESS_WEIGHT * moved - control,
                    "step {step}: the distance moved at its weight, less the control cost"
                );
                continue;
            }
            // The episode ends by a fall, and its last step is paid as any
            // other, less the fall's penalty.
            assert!(env.hull_touching_ground(), "the driven walker fell");
            assert_eq!(
                snap.reward.0,
                PROGRESS_WEIGHT * moved - control - FALL_PENALTY,
                "step {step}: the last step is paid the same way, less the penalty"
            );
            assert!(
                widest_gap > 0.05,
                "velocity and distance moved must differ somewhere, or this tests nothing: {widest_gap}"
            );
            return;
        }
        panic!("a driven walker's episode ends within {STEP_CAP} steps");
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

    use super::BipedalWalker;
    use crate::box2d::bipedal_walker::BipedalWalkerAction;

    const IDLE: [f32; 4] = [0.0; 4];

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_bipedal_walker_step_panics_on_a_hull_that_is_not_in_the_world() {
        let mut env = BipedalWalker::default();
        env.reset().expect("reset");
        env.state.hull_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(BipedalWalkerAction(IDLE));
    }

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_bipedal_walker_step_panics_on_a_leg_that_is_not_in_the_world() {
        let mut env = BipedalWalker::default();
        env.reset().expect("reset");
        env.state.leg2_lower_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.step(BipedalWalkerAction(IDLE));
    }

    #[test]
    #[should_panic(expected = "a joint handle an environment holds names a joint in its world")]
    fn test_bipedal_walker_step_panics_on_a_joint_that_is_not_in_the_world() {
        let mut env = BipedalWalker::default();
        env.reset().expect("reset");
        env.state.knee2_joint = ImpulseJointHandle::from_raw_parts(9_999, 0);
        let _ = env.step(BipedalWalkerAction(IDLE));
    }

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_bipedal_walker_scene_panics_on_a_hull_that_is_not_in_the_world() {
        use rlevo_core::render::SceneSource;
        let mut env = BipedalWalker::default();
        env.reset().expect("reset");
        env.state.hull_handle = RigidBodyHandle::from_raw_parts(9_999, 0);
        let _ = env.scene();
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

    use super::{BipedalWalker, CONTROL_WEIGHT, PROGRESS_WEIGHT};
    use crate::box2d::bipedal_walker::BipedalWalkerAction;

    const STEP_CAP: usize = 400;

    /// Each leg's contact flag is that leg's own lower segment touching the
    /// ground, on steps where the two legs differ.
    #[test]
    fn test_bipedal_walker_contact_flags_are_each_legs_own() {
        let mut differed = 0;
        for action in [[0.0; 4], [1.0, -1.0, -1.0, 1.0], [1.0, 1.0, -1.0, -1.0]] {
            let mut env = BipedalWalker::default();
            env.reset().expect("reset");
            for step in 1..=STEP_CAP {
                let snap = env.step(BipedalWalkerAction(action)).expect("step");
                let leg1 = touching(&env.world, env.state.leg1_lower_handle);
                let leg2 = touching(&env.world, env.state.leg2_lower_handle);
                assert_eq!(
                    snap.observation.values[8],
                    f32::from(leg1),
                    "{action:?} step {step}: leg 1's flag is leg 1's contact"
                );
                assert_eq!(
                    snap.observation.values[13],
                    f32::from(leg2),
                    "{action:?} step {step}: leg 2's flag is leg 2's contact"
                );
                differed += usize::from(leg1 != leg2);
                if snap.status != EpisodeStatus::Running {
                    break;
                }
            }
        }
        assert!(
            differed > 0,
            "one leg must touch without the other on some step, or this tests nothing"
        );
    }

    /// The reward's progress is the hull's displacement, and not a leg's.
    #[test]
    fn test_bipedal_walker_reward_measures_the_hull() {
        let drive = [1.0_f32, -1.0, -1.0, 1.0];
        let control = CONTROL_WEIGHT * drive.iter().map(|a| a.abs()).sum::<f32>();
        let mut env = BipedalWalker::default();
        env.reset().expect("reset");
        let mut widest_gap = 0.0_f32;
        let mut checked = 0;
        for step in 1..=STEP_CAP {
            let hull_before = at(&env.world, env.state.hull_handle).x;
            let leg_before = at(&env.world, env.state.leg1_lower_handle).x;
            let snap = env.step(BipedalWalkerAction(drive)).expect("step");
            if snap.status != EpisodeStatus::Running {
                break;
            }
            let hull_moved = at(&env.world, env.state.hull_handle).x - hull_before;
            let leg_moved = at(&env.world, env.state.leg1_lower_handle).x - leg_before;
            assert_eq!(
                snap.reward.0,
                PROGRESS_WEIGHT * hull_moved - control,
                "step {step}: the hull's displacement at its weight, less the control cost"
            );
            widest_gap = widest_gap.max((hull_moved - leg_moved).abs());
            checked += 1;
        }
        assert!(
            checked > 10,
            "the driven walker runs for a while: {checked}"
        );
        assert!(
            widest_gap > 0.002,
            "a leg must move differently from the hull somewhere: {widest_gap}"
        );
    }
}

#[cfg(test)]
mod gait_tests {
    //! What a walker needs before it can learn to walk (ADR 0112): feet
    //! that grip, joints that stop where a leg's do, a reward in which a
    //! fall costs more than a lunge pays, and an episode that effort alone
    //! does not end.
    use rlevo_core::environment::{Environment, EpisodeStatus};

    use super::{BipedalWalker, CONTROL_WEIGHT, FALL_PENALTY, GROUND_FRICTION, PROGRESS_WEIGHT};
    use crate::box2d::bipedal_walker::{BipedalWalkerAction, BipedalWalkerConfig};

    /// The slack a joint stop is held to: the solver lets a motor at full
    /// strength press a joint some way into its stop.
    const STOP_SLACK: f32 = 0.25;
    /// The stops, as the reference environment sets them.
    const HIP_STOPS: [f32; 2] = [-0.8, 1.1];
    const KNEE_STOPS: [f32; 2] = [-1.6, -0.1];

    /// Every terrain collider has the ground's friction, and a foot on it
    /// grips at the mean of the two coefficients, 0.7. The terrain used to
    /// take the hull's coefficient, 0.1, and a foot slid at 0.15.
    #[test]
    fn test_bipedal_walker_feet_grip_the_ground() {
        let mut env = BipedalWalker::default();
        env.reset().unwrap();
        let mut segments = 0;
        for (_, collider) in env.world.colliders().iter() {
            let fixed = env.world.bodies().get(collider.parent().unwrap()).unwrap();
            if fixed.is_fixed() {
                assert_eq!(collider.friction(), GROUND_FRICTION);
                segments += 1;
            }
        }
        assert!(segments > 0, "the world has terrain");
        let grip = f32::midpoint(GROUND_FRICTION, env.config.leg_friction);
        assert!((grip - 0.7).abs() < 1e-6, "a foot grips at {grip}");
    }

    /// No command drives a joint past its stops, as the observation reports
    /// the joint. With no stops a knee folded through three radians either
    /// way; and the observation was the difference of two body angles, which
    /// read a hip at its stop of 1.1 as -5.18 once the hull had tipped past
    /// the back of the circle.
    #[test]
    fn test_bipedal_walker_joints_stay_within_their_stops() {
        let commands = [
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0, -1.0],
        ];
        let mut widest_knee = 0.0_f32;
        let mut widest_hip = 0.0_f32;
        for command in commands {
            let mut env = BipedalWalker::default();
            env.reset().unwrap();
            // The walker is built with straight knees, past the stop, and
            // the first steps bring them inside it.
            for _ in 0..5 {
                env.step(BipedalWalkerAction([0.0; 4])).unwrap();
            }
            for step in 0..300 {
                let snap = env.step(BipedalWalkerAction(command)).unwrap();
                let v = snap.observation.values;
                for hip in [v[4], v[9]] {
                    assert!(
                        hip > HIP_STOPS[0] - STOP_SLACK && hip < HIP_STOPS[1] + STOP_SLACK,
                        "{command:?} step {step}: a hip is at {hip}"
                    );
                    widest_hip = widest_hip.max(hip);
                }
                for knee in [v[6], v[11]] {
                    assert!(
                        knee > KNEE_STOPS[0] - STOP_SLACK && knee < KNEE_STOPS[1] + STOP_SLACK,
                        "{command:?} step {step}: a knee is at {knee}"
                    );
                    widest_knee = widest_knee.max(knee.abs());
                }
                if snap.status != EpisodeStatus::Running {
                    break;
                }
            }
        }
        assert!(
            widest_knee > 1.4,
            "some command must bend a knee to its stop, or this tests nothing: {widest_knee}"
        );
        assert!(
            widest_hip > 1.0,
            "and some command must swing a hip to its stop: {widest_hip}"
        );
    }

    /// The weights are the reference environment's: 130/30 a unit of
    /// progress, 0.028 a motor at full strength, and 100 for a fall, which
    /// is what 23 units of progress pay. A fall used to cost what 2 units
    /// paid, and a lunge that ended in one came out ahead.
    #[test]
    fn test_bipedal_walker_reward_weights_are_the_reference_ones() {
        let action = BipedalWalkerAction([1.0, -1.0, 0.5, 0.0]);
        let reward = BipedalWalker::compute_reward(&action, 3.0);
        assert!(
            (reward - (13.0 - 0.07)).abs() < 1e-5,
            "3 units at 130/30, less 2.5 of effort at 0.028: {reward}"
        );
        assert!((PROGRESS_WEIGHT - 130.0 / 30.0).abs() < 1e-6);
        assert!((CONTROL_WEIGHT - 0.028).abs() < 1e-9);
        assert!((FALL_PENALTY - 100.0).abs() < f32::EPSILON);
        let twenty_units = BipedalWalker::compute_reward(&BipedalWalkerAction([0.0; 4]), 20.0);
        assert!(
            twenty_units < FALL_PENALTY,
            "a fall costs more than 20 units of progress pay: {twenty_units}"
        );
    }

    /// Effort alone does not end an episode. A total below -100 used to,
    /// which a walker at full effort reached in 84 steps, before it could
    /// learn anything. This walker floats, so it cannot fall, and it is
    /// charged for 1000 steps of full effort.
    #[test]
    fn test_bipedal_walker_a_low_total_does_not_end_the_episode() {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            gravity: -1e-3,
            ..BipedalWalkerConfig::default()
        })
        .unwrap();
        env.reset().unwrap();
        let mut total = 0.0_f32;
        for step in 1..=1000 {
            let snap = env
                .step(BipedalWalkerAction([1.0, -1.0, -1.0, 1.0]))
                .unwrap();
            total += snap.reward.0;
            assert_eq!(
                snap.status,
                EpisodeStatus::Running,
                "step {step}: a total of {total} does not end the episode"
            );
        }
        assert!(total < -100.0, "the total fell below -100: {total}");
    }
}

#[cfg(test)]
mod ground_tests {
    //! The ground is the terrain line and nothing else, at the terrain's own
    //! scale. A flat slab once lay under the whole course, level with the
    //! spawn pad, and every terrain point was divided by 30 before it was
    //! built: a pit was 0.07 deep with the slab for a floor, and the course
    //! ended 6 units from the spawn point with the slab running on to 100.
    use rapier2d::prelude::*;
    use rlevo_core::environment::{Environment, EpisodeStatus};

    use super::{BipedalWalker, GROUND_Y, TERRAIN_HALF_THICKNESS};
    use crate::box2d::bipedal_walker::{
        BipedalTerrain, BipedalWalkerAction, BipedalWalkerConfig, TerrainGenerator,
    };

    const IDLE: BipedalWalkerAction = BipedalWalkerAction([0.0; 4]);

    /// A pad, a pit 2 deep, a stump 1.5 tall, and a point given twice.
    #[derive(Debug)]
    struct PitAndStump;

    impl TerrainGenerator for PitAndStump {
        fn generate(&self, _rng: &mut dyn rand::Rng) -> Vec<[f32; 2]> {
            vec![
                [-10.0, 0.0],
                [30.0, 0.0],
                [30.1, -2.0],
                [34.9, -2.0],
                [35.0, 0.0],
                [60.0, 0.0],
                [60.0, 0.0],
                [60.1, 1.5],
                [60.4, 1.5],
                [60.5, 0.0],
                [90.0, 0.0],
            ]
        }
    }

    fn pit_and_stump() -> BipedalWalker {
        BipedalWalker::with_terrain(BipedalWalkerConfig::default(), Box::new(PitAndStump))
            .expect("a valid terrain")
    }

    /// The height of the first fixed surface under `x`, if there is one.
    fn surface_under(env: &BipedalWalker, x: f32) -> Option<f32> {
        const FROM: f32 = 50.0;
        env.world
            .cast_ray(
                Vector::new(x, FROM),
                Vector::new(0.0, -1.0),
                1000.0,
                QueryFilter::only_fixed(),
            )
            .map(|travelled| FROM - travelled)
    }

    /// The surface a terrain height of `y` is built at.
    fn built(y: f32) -> f32 {
        GROUND_Y + y + TERRAIN_HALF_THICKNESS
    }

    fn assert_surface(env: &BipedalWalker, x: f32, y: f32, what: &str) {
        let surface = surface_under(env, x).unwrap_or_else(|| panic!("no ground under {what}"));
        assert!(
            (surface - built(y)).abs() < 1e-3,
            "{what} at x = {x}: the surface is at {surface}, the terrain says {}",
            built(y)
        );
    }

    /// A terrain point is a world point: the pit's floor is 2 below the pad
    /// and 4.8 wide, and the stump's top 1.5 above it.
    #[test]
    fn test_the_ground_is_built_where_the_terrain_points_are() {
        let env = pit_and_stump();
        assert_surface(&env, 0.0, 0.0, "the spawn pad");
        assert_surface(&env, 20.0, 0.0, "flat ground");
        assert_surface(&env, 30.5, -2.0, "the pit's near side");
        assert_surface(&env, 32.5, -2.0, "the pit's middle");
        assert_surface(&env, 34.5, -2.0, "the pit's far side");
        assert_surface(&env, 60.25, 1.5, "the stump");
        assert_surface(&env, 80.0, 0.0, "flat ground past the stump");
    }

    /// Nothing is under the terrain line and nothing is past its ends.
    #[test]
    fn test_there_is_no_ground_but_the_terrain() {
        let env = pit_and_stump();
        for x in [-99.0, -50.0, -10.5, 90.5, 99.0, 150.0] {
            assert_eq!(
                surface_under(&env, x),
                None,
                "x = {x} is off the terrain, which runs from -10 to 90"
            );
        }
        // Under the pit's floor: a ray from just below it meets nothing.
        let below = env.world.cast_ray(
            Vector::new(32.5, GROUND_Y - 2.0 - 2.0 * TERRAIN_HALF_THICKNESS),
            Vector::new(0.0, -1.0),
            1000.0,
            QueryFilter::only_fixed(),
        );
        assert_eq!(below, None, "nothing lies under the pit's floor");
    }

    /// One collider per pair of distinct points: ten pairs, one of them a
    /// point given twice, which is no segment.
    #[test]
    fn test_each_distinct_pair_of_points_is_one_segment() {
        let env = pit_and_stump();
        let fixed = env
            .world
            .bodies()
            .iter()
            .filter(|(_, body)| body.is_fixed())
            .map(|(_, body)| body.colliders().len())
            .sum::<usize>();
        assert_eq!(fixed, 9);
    }

    /// The shipped hardcore terrain has pits a walker can fall into: across
    /// seeds, the lowest ground is the pit depth and the highest the stump
    /// height, in world units.
    #[test]
    fn test_hardcore_pits_and_stumps_are_built_at_full_size() {
        let (mut lowest, mut highest) = (f32::INFINITY, f32::NEG_INFINITY);
        for seed in 0..4 {
            let env = BipedalWalker::with_config(BipedalWalkerConfig {
                terrain: BipedalTerrain::Hardcore,
                seed,
                ..BipedalWalkerConfig::default()
            })
            .expect("a valid config");
            let mut x = -9.5;
            while x < 189.5 {
                let surface = surface_under(&env, x)
                    .unwrap_or_else(|| panic!("seed {seed}: no ground at x = {x}"));
                lowest = lowest.min(surface);
                highest = highest.max(surface);
                x += 0.05;
            }
        }
        assert!(
            (lowest - built(-2.0)).abs() < 1e-3,
            "the lowest ground is a pit floor, got {lowest}"
        );
        assert!(
            (highest - built(1.5)).abs() < 0.06,
            "the highest ground is a stump top, got {highest}"
        );
    }

    /// Where a ball of radius 0.2 dropped from above `x` is after four
    /// seconds.
    fn drop_a_ball(env: &mut BipedalWalker, x: f32) -> f32 {
        let ball = env
            .world
            .add_body(RigidBodyBuilder::dynamic().translation(Vector::new(x, GROUND_Y + 1.0)));
        env.world.add_collider(ColliderBuilder::ball(0.2), ball);
        for _ in 0..200 {
            env.world.step();
        }
        env.world.body(ball).translation().y
    }

    /// What the slab prevented: a body over a pit falls to the pit's floor,
    /// 2 below the pad, and a body past the end of the terrain keeps falling.
    #[test]
    fn test_a_body_falls_into_a_pit_and_off_the_end_of_the_terrain() {
        let mut env = pit_and_stump();
        let on_pad = drop_a_ball(&mut env, 20.0);
        assert!(
            (on_pad - (built(0.0) + 0.2)).abs() < 0.02,
            "a ball over flat ground rests on it, at {on_pad}"
        );
        let in_pit = drop_a_ball(&mut env, 32.5);
        assert!(
            (in_pit - (built(-2.0) + 0.2)).abs() < 0.02,
            "a ball over the pit rests on its floor, at {in_pit}"
        );
        let off_the_end = drop_a_ball(&mut env, 95.0);
        assert!(
            off_the_end < GROUND_Y - 50.0,
            "a ball past the last point has nothing to land on, at {off_the_end}"
        );
    }

    /// The course is the terrain's first and last points, and a reset
    /// records it again.
    #[test]
    fn test_the_course_is_the_span_of_the_terrain() {
        let mut env = pit_and_stump();
        assert_eq!((env.course.start_x, env.course.end_x), (-10.0, 90.0));
        env.course.end_x = 0.0;
        env.reset().expect("reset");
        assert_eq!((env.course.start_x, env.course.end_x), (-10.0, 90.0));

        let flat = BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("valid");
        assert_eq!((flat.course.start_x, flat.course.end_x), (-10.0, 190.0));
    }

    /// A hull past the last terrain point has covered the course: the
    /// episode ends, with no fall penalty.
    #[test]
    fn test_passing_the_end_of_the_course_ends_the_episode_without_a_penalty() {
        let mut env = pit_and_stump();
        env.reset().expect("reset");
        assert_eq!(env.step(IDLE).expect("step").status, EpisodeStatus::Running);
        env.course.end_x = env.hull_x() - 0.5;
        let snap = env.step(IDLE).expect("step");
        assert_eq!(snap.status, EpisodeStatus::Terminated);
        assert!(
            snap.reward.0 > -50.0,
            "finishing is not a fall, got {}",
            snap.reward.0
        );
        assert!(env.step(IDLE).is_err(), "the episode is over");
    }

    /// A hull behind the first terrain point has no ground under it: a
    /// fall, with the fall's penalty.
    #[test]
    fn test_passing_behind_the_start_of_the_course_is_a_fall() {
        let mut env = pit_and_stump();
        env.reset().expect("reset");
        assert_eq!(env.step(IDLE).expect("step").status, EpisodeStatus::Running);
        env.course.start_x = env.hull_x() + 0.5;
        let snap = env.step(IDLE).expect("step");
        assert_eq!(snap.status, EpisodeStatus::Terminated);
        assert!(
            snap.reward.0 < -99.0,
            "leaving backwards carries the penalty, got {}",
            snap.reward.0
        );
        assert!(env.step(IDLE).is_err(), "the episode is over");
    }

    /// A hull exactly over an end point is still on the course.
    #[test]
    fn test_a_hull_over_an_end_point_is_on_the_course() {
        for end in [true, false] {
            let mut env = pit_and_stump();
            env.reset().expect("reset");
            // An idle walker's hull does not move in x on its first steps
            // by more than a hair; find where it is, then put the end there.
            let snap = env.step(IDLE).expect("step");
            assert_eq!(snap.status, EpisodeStatus::Running);
            let mut probe = pit_and_stump();
            probe.reset().expect("reset");
            probe.step(IDLE).expect("step");
            probe.step(IDLE).expect("step");
            let next_x = probe.hull_x();
            if end {
                env.course.end_x = next_x;
            } else {
                env.course.start_x = next_x;
            }
            assert_eq!(
                env.step(IDLE).expect("step").status,
                EpisodeStatus::Running,
                "a hull at the {} point itself",
                if end { "last" } else { "first" }
            );
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    //! How an episode ends: a fall is `Terminated`, the step limit is
    //! `Truncated`, and a step that is both is `Terminated`.

    use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus};

    use super::{BipedalWalker, FALL_PENALTY};
    use crate::box2d::bipedal_walker::{BipedalWalkerAction, BipedalWalkerConfig};

    const IDLE: BipedalWalkerAction = BipedalWalkerAction([0.0; 4]);
    /// An unactuated walker falls well inside this many steps.
    const FALL_STEP_CAP: usize = 800;

    fn walker(max_steps: usize) -> BipedalWalker {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            max_steps,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset");
        env
    }

    /// The status and reward of each step of an idle walker, to the step
    /// that ends the episode.
    fn idle_episode(env: &mut BipedalWalker) -> Vec<(EpisodeStatus, f32)> {
        let mut steps = Vec::new();
        for _ in 0..FALL_STEP_CAP {
            let snap = env.step(IDLE).expect("step");
            steps.push((snap.status, snap.reward.0));
            if snap.status.is_done() {
                return steps;
            }
        }
        panic!("the episode did not end within {FALL_STEP_CAP} steps");
    }

    #[test]
    fn test_bipedal_walker_a_fall_is_terminated_on_the_step_of_the_fall() {
        let steps = idle_episode(&mut walker(FALL_STEP_CAP * 2));
        let (&(last, reward), before) = steps.split_last().expect("at least one step");
        assert_eq!(last, EpisodeStatus::Terminated);
        assert!(
            before.iter().all(|(s, _)| *s == EpisodeStatus::Running),
            "every step before the fall is Running"
        );
        // An idle walker pays nothing for control, so its reward on that
        // step is the penalty and what the hull moved.
        assert!(
            (reward + FALL_PENALTY).abs() < 5.0,
            "the fall's step carries the penalty: {reward}"
        );
    }

    #[test]
    fn test_bipedal_walker_the_step_limit_is_truncated_on_its_last_step() {
        const LIMIT: usize = 5;
        let mut env = walker(LIMIT);
        let steps = idle_episode(&mut env);
        assert_eq!(steps.len(), LIMIT, "the episode is as long as the limit");
        let (&(last, reward), before) = steps.split_last().expect("at least one step");
        assert_eq!(last, EpisodeStatus::Truncated);
        assert!(
            before.iter().all(|(s, _)| *s == EpisodeStatus::Running),
            "every step before the limit is Running"
        );
        assert!(reward.abs() < 5.0, "a truncation is not a fall: {reward}");

        match env.step(IDLE) {
            Err(EnvironmentError::StepAfterEpisodeEnd { status }) => {
                assert_eq!(status, EpisodeStatus::Truncated);
            }
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
        let first = env.reset().expect("reset after a truncation");
        assert_eq!(first.status, EpisodeStatus::Running);
        assert_eq!(env.step(IDLE).expect("step").status, EpisodeStatus::Running);
    }

    #[test]
    fn test_bipedal_walker_a_fall_on_the_last_step_is_terminated() {
        let fell_at = idle_episode(&mut walker(FALL_STEP_CAP * 2)).len();
        assert!(fell_at > 1, "the walker does not fall on its first step");

        // The same episode with the limit on the step of the fall: both
        // rules hold on that step, and the fall is the one reported.
        let steps = idle_episode(&mut walker(fell_at));
        assert_eq!(steps.len(), fell_at);
        assert_eq!(steps[fell_at - 1].0, EpisodeStatus::Terminated);

        // One step shorter and the limit ends it first.
        let steps = idle_episode(&mut walker(fell_at - 1));
        assert_eq!(steps.len(), fell_at - 1);
        assert_eq!(steps[fell_at - 2].0, EpisodeStatus::Truncated);
    }
}

#[cfg(test)]
mod seeded_run_tests {
    //! What holds for every seed and terrain: a run repeats bit for bit, the
    //! seed chooses the terrain, and each observation slot stays in its
    //! documented range.

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rlevo_core::environment::{Environment, EpisodeStatus};
    use rlevo_core::render::{Point2, Primitive, SceneSource};

    use super::{
        BipedalWalker, CONTROL_WEIGHT, FALL_PENALTY, METADATA_KEY_CONTROL, METADATA_KEY_FALL,
        METADATA_KEY_PROGRESS, PI,
    };
    use crate::box2d::bipedal_walker::{BipedalTerrain, BipedalWalkerAction, BipedalWalkerConfig};

    const SEEDS: [u64; 5] = [0, 1, 7, 42, 0xDEAD_BEEF];
    const TERRAINS: [BipedalTerrain; 3] = [
        BipedalTerrain::Flat,
        BipedalTerrain::Rough,
        BipedalTerrain::Hardcore,
    ];
    const STEPS: usize = 120;

    /// One step of a run, as bits: the 24 observation slots, the reward and
    /// the status.
    type Step = ([u32; 24], u32, EpisodeStatus);

    /// Runs an episode under actions drawn from `action_seed`, for `STEPS`
    /// steps or until it ends.
    fn run(terrain: BipedalTerrain, seed: u64, action_seed: u64) -> Vec<Step> {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            terrain,
            seed,
            ..Default::default()
        })
        .expect("valid config");
        let mut actions = StdRng::seed_from_u64(action_seed);
        let first = env.reset().expect("reset");
        let mut steps = vec![(
            first.observation.values.map(f32::to_bits),
            first.reward.0.to_bits(),
            first.status,
        )];
        for _ in 0..STEPS {
            let action =
                BipedalWalkerAction(std::array::from_fn(|_| actions.random_range(-1.0..=1.0)));
            let snap = env.step(action).expect("a valid action steps");
            steps.push((
                snap.observation.values.map(f32::to_bits),
                snap.reward.0.to_bits(),
                snap.status,
            ));
            if snap.status.is_done() {
                break;
            }
        }
        steps
    }

    #[test]
    fn test_bipedal_walker_a_seeded_run_repeats_bit_for_bit() {
        for terrain in TERRAINS {
            for seed in SEEDS {
                let first = run(terrain, seed, seed);
                let second = run(terrain, seed, seed);
                assert!(first.len() > 10, "{terrain:?} seed {seed}: a run of steps");
                assert_eq!(first, second, "{terrain:?} seed {seed}");
            }
        }
    }

    /// The ground of a freshly reset world, as its drawn outlines.
    fn ground(terrain: BipedalTerrain, seed: u64) -> Vec<Vec<Point2>> {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig {
            terrain,
            seed,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset");
        let scene = env.scene();
        match scene.parts().find(|(n, _)| *n == "ground").map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips.clone(),
            other => panic!("ground: {other:?}"),
        }
    }

    #[test]
    fn test_bipedal_walker_the_seed_chooses_the_terrain() {
        // The ground is compared and not a run: the spawn pad is flat for
        // 10 units either side of the walker, further than its lidar reads,
        // so a short run is the same over any terrain.
        for terrain in [BipedalTerrain::Rough, BipedalTerrain::Hardcore] {
            assert_eq!(ground(terrain, 1), ground(terrain, 1), "{terrain:?}");
            assert_ne!(ground(terrain, 1), ground(terrain, 2), "{terrain:?}");
        }
        // Flat terrain draws nothing, so its seed changes nothing.
        assert_eq!(
            ground(BipedalTerrain::Flat, 1),
            ground(BipedalTerrain::Flat, 2)
        );
    }

    #[test]
    fn test_bipedal_walker_every_observation_slot_stays_in_its_range() {
        for terrain in TERRAINS {
            for seed in SEEDS {
                for (t, (obs, reward, _)) in run(terrain, seed, seed).iter().enumerate() {
                    let at = format!("{terrain:?} seed {seed} step {t}");
                    let v = obs.map(f32::from_bits);
                    assert!(v.iter().all(|x| x.is_finite()), "{at}: finite");
                    assert!(f32::from_bits(*reward).is_finite(), "{at}: reward");
                    // Hull angle and the four joint angles.
                    for i in [0, 4, 6, 9, 11] {
                        assert!((-PI..=PI).contains(&v[i]), "{at}: angle {i} = {}", v[i]);
                    }
                    // Hull velocity, clipped.
                    for i in [2, 3] {
                        assert!((-1.0..=1.0).contains(&v[i]), "{at}: slot {i} = {}", v[i]);
                    }
                    // Leg contact flags.
                    for i in [8, 13] {
                        let flag = v[i].to_bits();
                        assert!(
                            flag == 0.0_f32.to_bits() || flag == 1.0_f32.to_bits(),
                            "{at}: flag {i} = {}",
                            v[i]
                        );
                    }
                    // Lidar readings.
                    for (i, ray) in v.iter().enumerate().skip(14) {
                        assert!((0.0..=1.0).contains(ray), "{at}: lidar {i} = {ray}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_bipedal_walker_snapshot_metadata_sums_to_reward() {
        let mut env = BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("valid");
        let reset_snap = env.reset().expect("reset");
        let reset_meta = reset_snap.metadata.as_ref().expect("reset metadata");
        assert_eq!(
            reset_meta.components[METADATA_KEY_PROGRESS], 0.0,
            "reset progress component must be 0.0"
        );
        assert_eq!(
            reset_meta.components[METADATA_KEY_CONTROL], 0.0,
            "reset control component must be 0.0"
        );
        assert_eq!(
            reset_meta.components[METADATA_KEY_FALL], 0.0,
            "reset fall component must be 0.0"
        );

        // Zero action produces positive-zero control cost (not -0.0).
        let idle = env.step(BipedalWalkerAction([0.0; 4])).expect("step");
        let idle_meta = idle.metadata.as_ref().expect("step metadata");
        assert_eq!(
            idle_meta.components[METADATA_KEY_CONTROL].to_bits(),
            0.0_f32.to_bits(),
            "zero action must produce +0.0 control cost (not -0.0)"
        );

        // Non-zero action runs until the walker falls, checking component sum
        // on every step and `-FALL_PENALTY` on the terminal fall step.
        let mut saw_fall = false;
        let action = BipedalWalkerAction([0.5, -0.5, 0.25, -0.25]);
        let expected_control = -(CONTROL_WEIGHT * 1.5);
        for _ in 0..300 {
            let snap = env.step(action).expect("step");
            let meta = snap.metadata.as_ref().expect("step metadata");
            let progress = meta.components[METADATA_KEY_PROGRESS];
            let control = meta.components[METADATA_KEY_CONTROL];
            let fall = meta.components[METADATA_KEY_FALL];
            assert!(
                (control - expected_control).abs() < 1e-6,
                "control component ({control}) must match expected ({expected_control})"
            );
            assert!(
                ((progress + control + fall) - snap.reward.0).abs() < 1e-5,
                "components ({progress} + {control} + {fall}) != reward ({})",
                snap.reward.0
            );
            if snap.status.is_done() {
                assert_eq!(
                    fall, -FALL_PENALTY,
                    "terminal fall step must record -FALL_PENALTY"
                );
                saw_fall = true;
                break;
            }
            assert_eq!(fall, 0.0, "non-fall step must record 0.0 fall penalty");
        }
        assert!(
            saw_fall,
            "expected walker to fall within 300 constant-action steps"
        );
    }
}
