//! Shared `Rapier2D` physics backend for Box2D-style environments.
//!
//! [`RapierWorld`] wraps the full rapier2d pipeline and exposes a minimal
//! public surface: `step`, body/collider/joint insertion, and ray-casting for
//! lidar. All rapier2d sets are private (design decision D4).
//!
//! **Note**: rapier2d 0.32 uses glam (`Vec2`) for math types, not nalgebra.
//! Use [`rapier2d::math::Vector`] (= `glam::Vec2`) for vectors.

use rapier2d::parry::query::DefaultQueryDispatcher;
use rapier2d::prelude::*;

/// Encapsulated `Rapier2D` simulation world.
///
/// Create one per environment via [`RapierWorld::new`], add bodies and
/// colliders, then call [`RapierWorld::step`] each environment step.
pub struct RapierWorld {
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    pipeline: PhysicsPipeline,
    ccd_solver: CCDSolver,
    gravity: Vector,
    params: IntegrationParameters,
}

impl std::fmt::Debug for RapierWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RapierWorld")
            .field("num_bodies", &self.bodies.len())
            .field("num_colliders", &self.colliders.len())
            .field("gravity", &[self.gravity.x, self.gravity.y])
            .field("dt", &self.params.dt)
            .finish_non_exhaustive()
    }
}

impl RapierWorld {
    /// Create a new world with the given gravity vector and physics timestep.
    ///
    /// Typical gravity for a 2D side-view: `Vector::new(0.0, -9.8)`.
    ///
    /// `gravity` must be finite, and `dt` finite and positive. Neither is
    /// checked in a release build: a non-finite value there leaves every
    /// dynamic body non-finite after its first step, a `dt` of zero gives a
    /// world that never moves, and a negative one a world that runs
    /// backwards. The three environments validate both in their configs
    /// before they build a world.
    ///
    /// # Panics
    ///
    /// In a debug build, if `gravity` is not finite or `dt` is not finite
    /// and positive.
    #[must_use]
    pub fn new(gravity: Vector, dt: f32) -> Self {
        debug_assert!(
            gravity.is_finite(),
            "gravity must be finite, got {gravity:?}"
        );
        debug_assert!(
            dt.is_finite() && dt > 0.0,
            "dt must be finite and positive, got {dt}"
        );
        let params = IntegrationParameters {
            dt,
            ..IntegrationParameters::default()
        };
        Self {
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            pipeline: PhysicsPipeline::new(),
            ccd_solver: CCDSolver::new(),
            gravity,
            params,
        }
    }

    /// Advance the simulation by one timestep.
    ///
    /// External forces/torques applied via [`bodies_mut`](Self::bodies_mut)
    /// (`add_force` / `add_torque`) affect exactly the next `step()` and are
    /// then cleared — re-apply control every step. rapier2d 0.32 accumulates
    /// `add_force` into `user_force` and never clears it on its own, so this
    /// wrapper resets external forces after integrating (ADR 0037). Impulses
    /// (`apply_impulse` / `apply_torque_impulse`) are instantaneous and are not
    /// affected.
    pub fn step(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.ccd_solver,
            &(),
            &(),
        );
        self.reset_external_forces();
    }

    /// Clear accumulated external forces/torques on every rigid body.
    ///
    /// Called at the end of [`step`](Self::step) so a force applied via
    /// `add_force` lives for exactly one integration step (ADR 0037). Uses
    /// `wake_up = false`: zeroing forces must not wake sleeping bodies —
    /// actuated bodies are already woken by their own `add_force(.., true)`.
    fn reset_external_forces(&mut self) {
        for (_, body) in self.bodies.iter_mut() {
            body.reset_forces(false);
            body.reset_torques(false);
        }
    }

    // ─── Insertion helpers ────────────────────────────────────────────────────

    /// Insert a rigid body and return its handle.
    pub fn add_body(&mut self, desc: RigidBodyBuilder) -> RigidBodyHandle {
        self.bodies.insert(desc)
    }

    /// Insert a collider attached to `parent` and return its handle.
    pub fn add_collider(
        &mut self,
        desc: ColliderBuilder,
        parent: RigidBodyHandle,
    ) -> ColliderHandle {
        self.colliders
            .insert_with_parent(desc, parent, &mut self.bodies)
    }

    /// Insert a free-floating ground collider (not attached to any body).
    pub fn add_ground_collider(&mut self, desc: ColliderBuilder) -> ColliderHandle {
        self.colliders.insert(desc)
    }

    /// Insert an impulse joint between two bodies and return its handle.
    pub fn add_joint(
        &mut self,
        joint: impl Into<GenericJoint>,
        b1: RigidBodyHandle,
        b2: RigidBodyHandle,
        wake_up: bool,
    ) -> ImpulseJointHandle {
        self.impulse_joints.insert(b1, b2, joint, wake_up)
    }

    // ─── Read-only accessors ──────────────────────────────────────────────────

    /// Read-only access to all rigid bodies (for observation extraction).
    #[must_use]
    pub fn bodies(&self) -> &RigidBodySet {
        &self.bodies
    }

    /// Whether every body that can move has a finite pose and velocity:
    /// translation, rotation, linear velocity and angular velocity.
    ///
    /// A step that diverges leaves a `NaN` or an infinity in one of them. The
    /// three environments ask after every step and end the episode on `false`
    /// (ADR 0107). Stepping a non-finite world again is not safe: `BipedalWalker`
    /// was measured to panic, with an index out of bounds in the broad phase,
    /// ten to nineteen steps later.
    ///
    /// A fixed body is not read. The solver never moves one, and
    /// `BipedalWalker` builds one for every segment of its terrain.
    #[must_use]
    pub(crate) fn motion_is_finite(&self) -> bool {
        self.bodies.iter().all(|(_, body)| {
            body.is_fixed()
                || (body.translation().is_finite()
                    && body.rotation().angle().is_finite()
                    && body.linvel().is_finite()
                    && body.angvel().is_finite())
        })
    }

    /// Read-only access to all colliders.
    #[must_use]
    pub fn colliders(&self) -> &ColliderSet {
        &self.colliders
    }

    /// Mutable access to all rigid bodies (for applying impulses / motor targets).
    pub fn bodies_mut(&mut self) -> &mut RigidBodySet {
        &mut self.bodies
    }

    /// Read-only access to all impulse joints (for observation extraction).
    #[must_use]
    pub fn joints(&self) -> &ImpulseJointSet {
        &self.impulse_joints
    }

    /// Mutable access to impulse joints (for setting motor targets / velocities).
    pub fn joints_mut(&mut self) -> &mut ImpulseJointSet {
        &mut self.impulse_joints
    }

    // ─── Lookups by a handle the environment holds ────────────────────────────
    //
    // An environment builds its bodies and joints in one function and keeps
    // their handles, and nothing removes one before the next rebuild. A handle
    // that names nothing is therefore a bug in that function, and these say so
    // (ADR 0108). They replace lookups that returned a zero, a `false` or
    // nothing at all, each of which reads as a state the simulation can be in.

    /// The body `handle` names.
    ///
    /// # Panics
    ///
    /// Panics if no body in this world has that handle.
    #[must_use]
    pub(crate) fn body(&self, handle: RigidBodyHandle) -> &RigidBody {
        self.bodies.get(handle).expect(MISSING_BODY)
    }

    /// The body `handle` names, to apply a force or an impulse to.
    ///
    /// # Panics
    ///
    /// Panics if no body in this world has that handle.
    pub(crate) fn body_mut(&mut self, handle: RigidBodyHandle) -> &mut RigidBody {
        self.bodies.get_mut(handle).expect(MISSING_BODY)
    }

    /// The joint `handle` names.
    ///
    /// # Panics
    ///
    /// Panics if no joint in this world has that handle.
    #[must_use]
    pub(crate) fn joint(&self, handle: ImpulseJointHandle) -> &ImpulseJoint {
        self.impulse_joints.get(handle).expect(MISSING_JOINT)
    }

    /// The joint `handle` names, to set its motor. Wakes the bodies it joins.
    ///
    /// # Panics
    ///
    /// Panics if no joint in this world has that handle.
    pub(crate) fn joint_mut(&mut self, handle: ImpulseJointHandle) -> &mut ImpulseJoint {
        self.impulse_joints
            .get_mut(handle, true)
            .expect(MISSING_JOINT)
    }

    /// Whether the first collider of the body `handle` names is in contact
    /// with any other collider. Each body these environments ask about has
    /// one collider.
    ///
    /// # Panics
    ///
    /// Panics if no body in this world has that handle, or if the body has no
    /// collider.
    #[must_use]
    pub(crate) fn body_is_in_contact(&self, handle: RigidBodyHandle) -> bool {
        let collider = *self
            .body(handle)
            .colliders()
            .first()
            .expect("a body an environment asks about for contact has a collider");
        self.is_in_contact(collider)
    }

    // ─── Contact queries ──────────────────────────────────────────────────────

    /// Returns `true` if `collider` is currently in contact with any other collider.
    #[must_use]
    pub fn is_in_contact(&self, collider: rapier2d::geometry::ColliderHandle) -> bool {
        self.narrow_phase
            .contact_pairs_with(collider)
            .any(rapier2d::geometry::ContactPair::has_any_active_contact)
    }

    // ─── Ray casting ─────────────────────────────────────────────────────────

    /// Cast a ray from `origin` in `dir`, returning the distance to the
    /// first collider `filter` lets it hit, or `None` if there is none within
    /// `max_toi`.
    ///
    /// The ray is solid: one that starts inside a collider it may hit reports
    /// that collider at distance zero. A sensor mounted on a body therefore
    /// passes a filter that leaves that body out, or it reads nothing else.
    #[must_use]
    pub fn cast_ray(
        &self,
        origin: Vector,
        dir: Vector,
        max_toi: f32,
        filter: QueryFilter<'_>,
    ) -> Option<f32> {
        let dispatcher = DefaultQueryDispatcher;
        let qp =
            self.broad_phase
                .as_query_pipeline(&dispatcher, &self.bodies, &self.colliders, filter);
        let ray = Ray::new(origin, dir);
        qp.cast_ray(&ray, max_toi, true).map(|(_, toi)| toi)
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;

    /// Creates a standard-gravity world at 60 Hz for use in tests.
    fn make_world() -> RapierWorld {
        RapierWorld::new(Vector::new(0.0, -9.8), 1.0 / 60.0)
    }

    #[test]
    fn test_gravity_body_falls() {
        let mut world = make_world();
        let handle = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 10.0))
                .additional_mass(1.0),
        );
        let y0 = world.bodies().get(handle).unwrap().translation().y;
        for _ in 0..30 {
            world.step();
        }
        let y1 = world.bodies().get(handle).unwrap().translation().y;
        assert!(y1 < y0, "body should fall under gravity");
    }

    #[test]
    fn test_determinism() {
        let run = |steps: usize| {
            let mut world = make_world();
            let handle =
                world.add_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 10.0)));
            for _ in 0..steps {
                world.step();
            }
            let t = world.bodies().get(handle).unwrap().translation();
            [t.x, t.y]
        };
        let a = run(50);
        let b = run(50);
        assert_eq!(
            a, b,
            "same initial conditions must produce identical results"
        );
    }

    #[test]
    fn test_debug_impl() {
        let world = make_world();
        let s = format!("{world:?}");
        assert!(s.contains("RapierWorld"));
    }

    /// Regression test for the force-accumulation defect closed by ADR 0037.
    ///
    /// rapier2d 0.32's own doc comment for `add_force` claims the force is
    /// cleared automatically each step; it is not — `user_force` persists on
    /// the body until something explicitly zeroes it. Before
    /// [`RapierWorld::step`] started clearing external forces after
    /// integrating, a constant `add_force` re-applied every step accumulated
    /// instead of staying constant, so `$\Delta v$` grew ~linearly with the step count
    /// — silent, deterministic corruption of every env that steers via
    /// `add_force`/`add_torque`. This test asserts a constant per-step force
    /// now produces a stationary per-step velocity change.
    #[test]
    fn test_constant_force_gives_stationary_delta_v() {
        // Zero gravity so linvel change comes only from the applied force.
        let mut world = RapierWorld::new(Vector::new(0.0, 0.0), 1.0 / 60.0);
        let handle = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 0.0))
                .additional_mass(1.0),
        );
        let force = Vector::new(10.0, 0.0);

        let mut prev_v: f32 = world.bodies().get(handle).unwrap().linvel().x;
        let mut deltas: Vec<f32> = Vec::new();
        for _ in 0..60 {
            world
                .bodies_mut()
                .get_mut(handle)
                .unwrap()
                .add_force(force, true);
            world.step();
            let v: f32 = world.bodies().get(handle).unwrap().linvel().x;
            deltas.push(v - prev_v);
            prev_v = v;
        }

        // Every per-step `$\Delta v$` must match the first within a tight tolerance. With the
        // accumulation bug the last `$\Delta v$` would be `$\sim 60\times$` the first.
        let first: f32 = deltas[0];
        assert!(first > 0.0, "force should accelerate the body");
        for (i, &d) in deltas.iter().enumerate() {
            assert!(
                (d - first).abs() < 1e-4,
                "Δv drifted at step {i}: {d} vs first {first} (force accumulating?)"
            );
        }
    }

    /// Regression test for the force-accumulation defect closed by ADR 0037.
    ///
    /// A one-shot `add_force` must not persist past the step it was applied
    /// on. [`RapierWorld::step`] clears external forces/torques after
    /// integrating each step (see `reset_external_forces`), so the step
    /// after a one-shot force — with no new force applied — must show ~zero
    /// velocity change.
    #[test]
    fn test_one_shot_force_does_not_persist() {
        let mut world = RapierWorld::new(Vector::new(0.0, 0.0), 1.0 / 60.0);
        let handle = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 0.0))
                .additional_mass(1.0),
        );

        // Step 1: apply a force, integrate.
        world
            .bodies_mut()
            .get_mut(handle)
            .unwrap()
            .add_force(Vector::new(10.0, 0.0), true);
        world.step();
        let v_after_force: f32 = world.bodies().get(handle).unwrap().linvel().x;
        assert!(v_after_force > 0.0, "one-shot force should accelerate body");

        // Step 2: no force applied — velocity must be unchanged (force cleared).
        world.step();
        let v_after_idle: f32 = world.bodies().get(handle).unwrap().linvel().x;
        assert!(
            (v_after_idle - v_after_force).abs() < 1e-4,
            "force persisted into idle step: {v_after_force} -> {v_after_idle}"
        );
    }

    /// `motion_is_finite` reads all four quantities of a body: a non-finite
    /// value in any one of them, and no other, is seen.
    #[test]
    fn test_motion_is_finite_sees_each_quantity() {
        type Corrupt = fn(&mut RigidBody, f32);
        let cases: [(&str, Corrupt); 4] = [
            ("translation", |b, bad| {
                b.set_translation(Vector::new(0.0, bad), false);
            }),
            ("rotation", |b, bad| {
                b.set_rotation(Rotation::new(bad), false);
            }),
            ("linvel", |b, bad| {
                b.set_linvel(Vector::new(bad, 0.0), false);
            }),
            ("angvel", |b, bad| b.set_angvel(bad, false)),
        ];
        for (name, corrupt) in cases {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut world = make_world();
                world.add_body(RigidBodyBuilder::fixed());
                let handle = world.add_body(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(0.0, 10.0))
                        .additional_mass(1.0),
                );
                world.step();
                assert!(world.motion_is_finite(), "a falling body is finite");

                corrupt(world.bodies_mut().get_mut(handle).unwrap(), bad);
                assert!(!world.motion_is_finite(), "{name} = {bad}");
            }
        }
    }

    /// `new` refuses a gravity or a timestep no world can be stepped with.
    /// The refusal is a `debug_assert!`, so this test exists in a debug build
    /// only; each case is caught on its own so that one panic cannot stand in
    /// for the rest.
    #[cfg(debug_assertions)]
    #[test]
    fn test_rapier_world_new_refuses_a_bad_gravity_or_dt_in_debug() {
        const DT: f32 = 1.0 / 60.0;
        let refused = |gravity: Vector, dt: f32| {
            std::panic::catch_unwind(|| {
                let _ = RapierWorld::new(gravity, dt);
            })
            .is_err()
        };
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(refused(Vector::new(0.0, bad), DT), "gravity.y = {bad}");
            assert!(refused(Vector::new(bad, 0.0), DT), "gravity.x = {bad}");
            assert!(refused(Vector::new(0.0, -9.8), bad), "dt = {bad}");
        }
        for bad in [0.0, -0.02] {
            assert!(refused(Vector::new(0.0, -9.8), bad), "dt = {bad}");
        }
        for gravity in [0.0, -9.8, 9.8, -1e30] {
            assert!(
                !refused(Vector::new(0.0, gravity), DT),
                "a finite gravity of {gravity} builds a world"
            );
        }
    }

    /// A ray is solid, so one that starts inside a body reads that body at
    /// zero unless the filter leaves it out. This is what a sensor mounted
    /// on a body has to do to read anything else.
    #[test]
    fn test_cast_ray_reads_what_its_filter_lets_it_hit() {
        let mut world = make_world();
        let ground = world.add_body(RigidBodyBuilder::fixed());
        world.add_collider(
            ColliderBuilder::cuboid(10.0, 0.5).translation(Vector::new(0.0, -0.5)),
            ground,
        );
        let sensor = world.add_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 3.0)));
        world.add_collider(ColliderBuilder::cuboid(0.5, 0.5), sensor);
        world.step();
        let origin = world.bodies().get(sensor).unwrap().translation();
        let down = Vector::new(0.0, -1.0);

        let any = world.cast_ray(origin, down, 100.0, QueryFilter::default());
        assert_eq!(
            any,
            Some(0.0),
            "the ray starts inside the sensor's own body"
        );

        let terrain = world
            .cast_ray(origin, down, 100.0, QueryFilter::only_fixed())
            .expect("the ground is below the sensor");
        assert!(
            (terrain - origin.y).abs() < 1e-4,
            "the ground's surface is at y = 0, {} below the sensor; read {terrain}",
            origin.y
        );
        assert_eq!(
            world.cast_ray(origin, down, 1.0, QueryFilter::only_fixed()),
            None,
            "the ground is out of a range of 1"
        );
        assert_eq!(
            world.cast_ray(
                origin,
                Vector::new(0.0, 1.0),
                100.0,
                QueryFilter::only_fixed()
            ),
            None,
            "nothing fixed is above the sensor"
        );
    }

    /// A fixed body is not read: the solver never moves it, so a value there
    /// is no sign of a diverged step.
    #[test]
    fn test_motion_is_finite_skips_a_fixed_body() {
        let mut world = make_world();
        let fixed = world.add_body(RigidBodyBuilder::fixed());
        world
            .bodies_mut()
            .get_mut(fixed)
            .unwrap()
            .set_translation(Vector::new(f32::NAN, 0.0), false);
        assert!(
            world.motion_is_finite(),
            "a fixed body's pose is not part of the check"
        );
    }
}

/// What [`RapierWorld::body`] and [`RapierWorld::body_mut`] panic with.
const MISSING_BODY: &str = "a body handle an environment holds names a body in its world";

/// What [`RapierWorld::joint`] and [`RapierWorld::joint_mut`] panic with.
const MISSING_JOINT: &str = "a joint handle an environment holds names a joint in its world";

/// The outline of every cuboid collider attached to `body`, in world
/// coordinates, `+y` up: each a closed line strip of five points (the first
/// repeated), in the collider's own pose, so a rotated body is drawn rotated.
/// A body that is gone, and a collider that is not a cuboid, draw nothing.
pub(crate) fn cuboid_outlines(
    world: &RapierWorld,
    body: RigidBodyHandle,
) -> Vec<[rlevo_core::render::Point2; 5]> {
    use rlevo_core::render::Point2;
    let Some(rb) = world.bodies().get(body) else {
        return Vec::new();
    };
    rb.colliders()
        .iter()
        .filter_map(|&handle| {
            let collider = world.colliders().get(handle)?;
            let half = collider.shape().as_cuboid()?.half_extents;
            let (t, angle) = (collider.translation(), collider.rotation().angle());
            let (sin, cos) = angle.sin_cos();
            let corner =
                |x: f32, y: f32| Point2::new(t.x + x * cos - y * sin, t.y + x * sin + y * cos);
            let first = corner(-half.x, -half.y);
            Some([
                first,
                corner(half.x, -half.y),
                corner(half.x, half.y),
                corner(-half.x, half.y),
                first,
            ])
        })
        .collect()
}

/// The outline of every cuboid collider on every fixed body: the ground and
/// any terrain, in the order the bodies were added.
pub(crate) fn fixed_outlines(world: &RapierWorld) -> Vec<[rlevo_core::render::Point2; 5]> {
    world
        .bodies()
        .iter()
        .filter(|(_, rb)| rb.is_fixed())
        .flat_map(|(handle, _)| cuboid_outlines(world, handle))
        .collect()
}

/// A point fixed to `body`, at `local` in the body's frame, in world
/// coordinates; `None` if the body is gone.
pub(crate) fn body_point(
    world: &RapierWorld,
    body: RigidBodyHandle,
    local: (f32, f32),
) -> Option<rlevo_core::render::Point2> {
    let rb = world.bodies().get(body)?;
    let (t, (sin, cos)) = (rb.translation(), rb.rotation().angle().sin_cos());
    Some(rlevo_core::render::Point2::new(
        t.x + local.0 * cos - local.1 * sin,
        t.y + local.0 * sin + local.1 * cos,
    ))
}

#[cfg(test)]
mod outline_tests {
    use rapier2d::prelude::*;

    use super::{RapierWorld, body_point, cuboid_outlines};

    /// A body turned a quarter turn draws its 2 × 1 half-extent box standing
    /// on end: its outline spans 2 in x and 4 in y, closed, and a point fixed
    /// to it turns with it.
    #[test]
    fn a_turned_body_is_drawn_turned() {
        let mut world = RapierWorld::new(Vector::new(0.0, 0.0), 1.0 / 50.0);
        let body = world.add_body(
            RigidBodyBuilder::fixed()
                .translation(Vector::new(3.0, 5.0))
                .rotation(std::f32::consts::FRAC_PI_2),
        );
        world.add_collider(ColliderBuilder::cuboid(2.0, 1.0), body);
        let outlines = cuboid_outlines(&world, body);
        assert_eq!(outlines.len(), 1);
        let o = outlines[0];
        assert_eq!(o[0], o[4]);
        let span = |f: fn(&rlevo_core::render::Point2) -> f32| {
            let v: Vec<f32> = o.iter().map(f).collect();
            v.iter().copied().fold(f32::MIN, f32::max) - v.iter().copied().fold(f32::MAX, f32::min)
        };
        assert!((span(|p| p.x) - 2.0).abs() < 1e-5, "{o:?}");
        assert!((span(|p| p.y) - 4.0).abs() < 1e-5, "{o:?}");
        let tip = body_point(&world, body, (1.0, 0.0)).expect("the body");
        assert!(
            (tip.x - 3.0).abs() < 1e-5 && (tip.y - 6.0).abs() < 1e-5,
            "{tip:?}"
        );
    }
}

#[cfg(test)]
mod handle_lookup_tests {
    //! The lookups by a handle an environment holds (ADR 0108).
    use rapier2d::prelude::*;

    use super::RapierWorld;

    /// A handle no body or joint in a small world has.
    const STALE: u32 = 9_999;

    fn world() -> RapierWorld {
        RapierWorld::new(Vector::new(0.0, -9.8), 1.0 / 60.0)
    }

    #[test]
    fn test_rapier_world_body_returns_the_body_its_handle_names() {
        let mut world = world();
        let _other = world.add_body(RigidBodyBuilder::dynamic());
        let body = world.add_body(RigidBodyBuilder::dynamic().translation(Vector::new(3.0, 4.0)));
        assert!(
            (world.body(body).translation().x - 3.0).abs() < f32::EPSILON,
            "the body read is the one the handle names"
        );
        world.body_mut(body).set_linvel(Vector::new(2.0, 0.0), true);
        assert!(
            (world.body(body).linvel().x - 2.0).abs() < f32::EPSILON,
            "the body written is the one the handle names"
        );
    }

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_rapier_world_body_panics_on_a_handle_that_names_nothing() {
        let _ = world().body(RigidBodyHandle::from_raw_parts(STALE, 0));
    }

    #[test]
    #[should_panic(expected = "a body handle an environment holds names a body in its world")]
    fn test_rapier_world_body_mut_panics_on_a_handle_that_names_nothing() {
        let _ = world().body_mut(RigidBodyHandle::from_raw_parts(STALE, 0));
    }

    #[test]
    #[should_panic(expected = "a joint handle an environment holds names a joint in its world")]
    fn test_rapier_world_joint_panics_on_a_handle_that_names_nothing() {
        let _ = world().joint(ImpulseJointHandle::from_raw_parts(STALE, 0));
    }

    #[test]
    #[should_panic(expected = "a joint handle an environment holds names a joint in its world")]
    fn test_rapier_world_joint_mut_panics_on_a_handle_that_names_nothing() {
        let _ = world().joint_mut(ImpulseJointHandle::from_raw_parts(STALE, 0));
    }

    #[test]
    fn test_rapier_world_joint_returns_the_joint_its_handle_names() {
        let mut world = world();
        let a = world.add_body(RigidBodyBuilder::dynamic());
        let b = world.add_body(RigidBodyBuilder::dynamic());
        let joint = world.add_joint(RevoluteJointBuilder::new(), a, b, true);
        assert_eq!(world.joint(joint).body1, a, "the joint's first body");
        assert_eq!(world.joint_mut(joint).body2, b, "the joint's second body");
    }

    /// A box resting on the ground is in contact and one far above it is
    /// not, each asked by its body.
    #[test]
    fn test_rapier_world_body_is_in_contact_follows_the_body_asked_about() {
        let mut world = world();
        let ground = world.add_body(RigidBodyBuilder::fixed());
        world.add_collider(ColliderBuilder::cuboid(10.0, 0.5), ground);
        let resting =
            world.add_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 1.0)));
        world.add_collider(ColliderBuilder::cuboid(0.5, 0.5), resting);
        let aloft = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(5.0, 500.0))
                .gravity_scale(0.0),
        );
        world.add_collider(ColliderBuilder::cuboid(0.5, 0.5), aloft);
        for _ in 0..30 {
            world.step();
        }
        assert!(
            world.body_is_in_contact(resting),
            "the resting box touches the ground"
        );
        assert!(
            !world.body_is_in_contact(aloft),
            "the box held aloft touches nothing"
        );
    }

    #[test]
    #[should_panic(expected = "a body an environment asks about for contact has a collider")]
    fn test_rapier_world_body_is_in_contact_panics_on_a_body_with_no_collider() {
        let mut world = world();
        let bare = world.add_body(RigidBodyBuilder::dynamic());
        let _ = world.body_is_in_contact(bare);
    }
}
