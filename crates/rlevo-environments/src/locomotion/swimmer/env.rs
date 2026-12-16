//! [`Swimmer`] environment implementation.
//!
//! This module contains the [`Swimmer`] struct and its [`Environment`] and
//! `Default` impls. Physics setup, drag application, and action
//! integration are kept private; the public surface is the two trait methods
//! [`Environment::reset`] and [`Environment::step`].

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rapier3d::prelude::*;
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot, SnapshotMetadata};
use rlevo_core::reward::ScalarReward;

use crate::locomotion::backend::{Rapier3DBackend, Rapier3DWorld};
use crate::locomotion::common::{TerminationMode, ctrl_cost, wrap_to_pi};
use rlevo_core::episode::EpisodeGuard;

use super::action::SwimmerAction;
use super::config::SwimmerConfig;
use super::observation::SwimmerObservation;
use super::state::SwimmerState;

/// Reward-component key: `$\text{forward\_reward\_weight} \cdot \Delta x / \Delta t$`, where
/// `$\Delta x$` is how far the front segment moved along world-x over the step
/// and `$\Delta t$` is the step's duration, `dt` times `frame_skip` (`$\geq 0$`
/// when swimming forward, `$\leq 0$` when drifting backward).
pub const METADATA_KEY_FORWARD: &str = "forward";
/// Reward-component key: `$-\text{ctrl\_cost\_weight} \cdot \|\text{action}\|^2$` (`$\leq 0$`).
pub const METADATA_KEY_CTRL: &str = "ctrl";

/// A 3-segment planar swimmer with viscous drag, simulated on `Rapier3D`.
///
/// The swimmer chain is described in detail in the
/// [`crate::locomotion::swimmer`] module doc.
///
/// Construct with [`Default`] (uses [`SwimmerConfig::default`])
/// or with [`Swimmer::with_config`] for a custom configuration.
///
/// # Episode lifecycle
///
/// There is no health condition and no goal, so the episode has a single
/// ending: `Truncated` once `steps` reaches `config.max_steps`. That ending
/// closes the episode — a further [`step`](Environment::step) returns
/// [`EnvironmentError::StepAfterEpisodeEnd`] until [`reset`](Environment::reset)
/// is called (see the [`EpisodeGuard`] field).
#[derive(Debug)]
pub struct Swimmer {
    world: Rapier3DWorld,
    state: SwimmerState,
    config: SwimmerConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the episode ended. The truncation
    /// predicate `steps >= max_steps` is not self-limiting: past the cap it
    /// keeps holding, so an unguarded post-terminal step would run another
    /// `frame_skip` substeps of actuation and drag, tick `steps` past the
    /// budget the caller asked for, and re-emit `Truncated` with a fresh
    /// forward/ctrl reward — for as many calls as the caller makes.
    guard: EpisodeGuard,
}

impl Swimmer {
    /// Create with an explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `dt`, inverted `action_clip`, or non-positive segment
    /// geometry).
    pub fn with_config(config: SwimmerConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let (world, state) = Self::build_world(&config, &mut rng);
        Ok(Self {
            world,
            state,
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
    /// This delegates to [`reset`](Environment::reset), so it also re-opens a
    /// truncated episode: the episode guard is cleared there, not here.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<SwimmerObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    // Justified: paired per-axis/per-joint initial values differ only by axis or index.
    #[allow(clippy::similar_names)]
    fn build_world(config: &SwimmerConfig, rng: &mut StdRng) -> (Rapier3DWorld, SwimmerState) {
        // Zero gravity — swimmer floats in open water.
        // The world owns the `frame_skip` substep loop; `step_physics` drives it
        // via `step_actuated`, re-applying actuator torque and drag before each
        // substep (see `step_physics`).
        let mut world =
            Rapier3DWorld::new(Vector::new(0.0, 0.0, 0.0), config.dt, config.frame_skip);

        // Reset-noise sampling: qpos and qvel all ~ U(-s, s).
        let n = config.reset_noise_scale;
        let p0_x: f32 = rng.random_range(-n..=n);
        let p0_y: f32 = rng.random_range(-n..=n);
        let theta_body: f32 = rng.random_range(-n..=n);
        let joint1_init: f32 = rng.random_range(-n..=n);
        let joint2_init: f32 = rng.random_range(-n..=n);
        let vx_init: f32 = rng.random_range(-n..=n);
        let vy_init: f32 = rng.random_range(-n..=n);
        let omega_body_init: f32 = rng.random_range(-n..=n);
        let joint1_dot_init: f32 = rng.random_range(-n..=n);
        let joint2_dot_init: f32 = rng.random_range(-n..=n);

        let half_l = config.segment_length * 0.5;
        let r = config.segment_radius;

        // Capsule volume: cylinder of length `$2 \cdot \text{half\_l}$` plus two hemispherical
        // caps. Density drives the inertia tensor (using `additional_mass` instead would leave
        // angular inertia zero → segments wouldn't rotate).
        let capsule_volume = std::f32::consts::PI * r.powi(2) * (2.0 * half_l + (4.0 / 3.0) * r);
        let density = config.segment_mass / capsule_volume.max(f32::EPSILON);

        // Segment absolute angles: joint angles are relative (`$\text{child} - \text{parent}$`).
        let angle0 = theta_body;
        let angle1 = theta_body + joint1_init;
        let angle2 = theta_body + joint1_init + joint2_init;

        // Chain centres: successive links are placed so anchor1 on the parent back
        // `$(+\text{half\_l}, 0)$` matches anchor2 on the child front `$(-\text{half\_l}, 0)$`.
        //   `$p_1 = p_0 + \text{half\_l} \cdot \mathrm{dir}(\text{angle0}) + \text{half\_l} \cdot \mathrm{dir}(\text{angle1})$`
        //   `$p_2 = p_1 + \text{half\_l} \cdot \mathrm{dir}(\text{angle1}) + \text{half\_l} \cdot \mathrm{dir}(\text{angle2})$`
        let p1_x = p0_x + half_l * angle0.cos() + half_l * angle1.cos();
        let p1_y = p0_y + half_l * angle0.sin() + half_l * angle1.sin();
        let p2_x = p1_x + half_l * angle1.cos() + half_l * angle2.cos();
        let p2_y = p1_y + half_l * angle1.sin() + half_l * angle2.sin();

        // Segment absolute angular velocities: joint_dots are relative rates.
        let w0 = omega_body_init;
        let w1 = omega_body_init + joint1_dot_init;
        let w2 = omega_body_init + joint1_dot_init + joint2_dot_init;

        // Root (segment0) carries the full-system DOF gates so motion stays in
        // the xy-plane and rotation only about z. Children are parameterised
        // by the multibody joints; gating their DOFs directly is redundant
        // (and would over-constrain the reduced-coordinate solver).
        let segment0 = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(p0_x, p0_y, 0.0))
                .rotation(Vector::new(0.0, 0.0, angle0))
                .linvel(Vector::new(vx_init, vy_init, 0.0))
                .angvel(Vector::new(0.0, 0.0, w0))
                .enabled_translations(true, true, false)
                .enabled_rotations(false, false, true),
        );
        world.add_collider(
            ColliderBuilder::capsule_x(half_l, r).density(density),
            segment0,
        );

        let segment1 = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(p1_x, p1_y, 0.0))
                .rotation(Vector::new(0.0, 0.0, angle1))
                .angvel(Vector::new(0.0, 0.0, w1)),
        );
        world.add_collider(
            ColliderBuilder::capsule_x(half_l, r).density(density),
            segment1,
        );

        let segment2 = world.add_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(p2_x, p2_y, 0.0))
                .rotation(Vector::new(0.0, 0.0, angle2))
                .angvel(Vector::new(0.0, 0.0, w2)),
        );
        world.add_collider(
            ColliderBuilder::capsule_x(half_l, r).density(density),
            segment2,
        );

        let z_axis: Vector = Vector::new(0.0, 0.0, 1.0);
        // Disable jointed-neighbour contacts: adjacent segment caps overlap at
        // the shared anchor. The narrow phase honours the per-joint flag for
        // multibody joints too (MuJoCo parent–child filter parity, ADR 0041).
        let joint1 = RevoluteJointBuilder::new(z_axis)
            .local_anchor1(Vector::new(half_l, 0.0, 0.0))
            .local_anchor2(Vector::new(-half_l, 0.0, 0.0))
            .contacts_enabled(false)
            .build();
        let joint1_handle = world
            .add_multibody_joint(segment0, segment1, joint1)
            .expect("joint1 must form a tree — segment0 is the multibody root");

        // Disable jointed-neighbour contacts: segment1's and segment2's caps
        // overlap at the shared anchor (MuJoCo parent–child filter parity, ADR 0041).
        let joint2 = RevoluteJointBuilder::new(z_axis)
            .local_anchor1(Vector::new(half_l, 0.0, 0.0))
            .local_anchor2(Vector::new(-half_l, 0.0, 0.0))
            .contacts_enabled(false)
            .build();
        let joint2_handle = world
            .add_multibody_joint(segment1, segment2, joint2)
            .expect("joint2 must form a tree — segment1 is already segment0's child");

        let state = SwimmerState {
            segment0,
            segment1,
            segment2,
            joint1: joint1_handle,
            joint2: joint2_handle,
            last_obs: SwimmerObservation::default(),
        };
        (world, state)
    }

    fn extract_observation(&self) -> SwimmerObservation {
        let p0 = Rapier3DBackend::get_pose(&self.world, self.state.segment0);
        let p1 = Rapier3DBackend::get_pose(&self.world, self.state.segment1);
        let p2 = Rapier3DBackend::get_pose(&self.world, self.state.segment2);
        let v0 = Rapier3DBackend::get_vel(&self.world, self.state.segment0);
        let v1 = Rapier3DBackend::get_vel(&self.world, self.state.segment1);
        let v2 = Rapier3DBackend::get_vel(&self.world, self.state.segment2);

        // Pure rotation about world-z `$\Rightarrow$` quaternion
        // `$= (\cos(\theta/2), 0, 0, \sin(\theta/2))$` in [w, x, y, z] order.
        // `$\theta = 2\,\mathrm{atan2}(q_z, q_w)$`.
        let a0 = segment_z_angle(p0.orientation);
        let a1 = segment_z_angle(p1.orientation);
        let a2 = segment_z_angle(p2.orientation);

        let body_angle = wrap_to_pi(a0);
        let joint1_angle = wrap_to_pi(a1 - a0);
        let joint2_angle = wrap_to_pi(a2 - a1);

        SwimmerObservation([
            body_angle,
            joint1_angle,
            joint2_angle,
            v0.linear[0],
            v0.linear[1],
            v0.angular[2],
            v1.angular[2] - v0.angular[2],
            v2.angular[2] - v1.angular[2],
        ])
    }

    /// `action` clipped to `config.action_clip`. The torques and the control
    /// cost are both computed from this one value.
    fn clipped(&self, action: SwimmerAction) -> [f32; 2] {
        let (lo, hi): (f32, f32) = self.config.action_clip.into();
        [action.0[0].clamp(lo, hi), action.0[1].clamp(lo, hi)]
    }

    /// The front segment's position along world-x.
    fn front_x(&self) -> f32 {
        Rapier3DBackend::get_pose(&self.world, self.state.segment0).position[0]
    }

    /// The time one `step` advances the world by: `dt` times `frame_skip`.
    // Justified: `frame_skip` is a small substep count, far below the 2^24 an
    // `f32` holds exactly.
    #[allow(clippy::cast_precision_loss)]
    fn step_duration(&self) -> f32 {
        self.config.dt * self.config.frame_skip as f32
    }

    /// Run the `frame_skip` physics substeps, re-applying the constant actuator
    /// torque **and** recomputing viscous drag before every substep.
    ///
    /// Force lifetime (ADR 0037): rapier3d 0.32 does **not** auto-clear external
    /// forces — the accumulator would otherwise grow monotonically across
    /// substeps and env steps. `Rapier3DWorld::step_once` now clears it after
    /// integrating, so control that must persist has to be re-applied every
    /// substep. Accordingly:
    ///   * the actuator torque (`torques`) is held **constant** across the
    ///     frame skip — the same magnitude re-applied each substep, matching
    ///     `MuJoCo`'s `ctrl`-held-across-substeps semantics;
    ///   * viscous drag is recomputed each substep from the segments' **current**
    ///     velocity, so it tracks the chain as it accelerates within the step.
    ///
    /// Under `MultibodyJointSet`, torquing a child body produces an equal-and-opposite reaction on
    /// the parent through the joint (the reduced-coordinate solver handles this), so only the child
    /// of each joint is torqued: seg1 for joint1, seg2 for joint2. Double-torquing (also applying
    /// `$-\tau$` to the parent, as impulse-joint envs like Reacher do) would inject spurious net
    /// torque on the free-floating chain.
    fn step_physics(&mut self, torques: [f32; 2]) {
        let seg0 = self.state.segment0;
        let seg1 = self.state.segment1;
        let seg2 = self.state.segment2;
        let k = self.config.drag_coefficient;
        let k_ang = self.config.angular_drag_coefficient;
        self.world.step_actuated(|w| {
            w.body_mut(seg1)
                .add_torque(Vector::new(0.0, 0.0, torques[0]), true);
            w.body_mut(seg2)
                .add_torque(Vector::new(0.0, 0.0, torques[1]), true);
            apply_drag_to(w, [seg0, seg1, seg2], k, k_ang);
        });
    }
}

impl Swimmer {
    /// Emission model: reads the 8-element observation directly from the physics
    /// world through the state's body handles; the world is the source of truth.
    fn observe(&self) -> SwimmerObservation {
        self.extract_observation()
    }
}

impl Default for Swimmer {
    /// Create a [`Swimmer`] with [`SwimmerConfig::default`].
    ///
    /// The `render` parameter is accepted for trait compatibility but has no
    /// effect; this environment has no visual output.
    fn default() -> Self {
        Self::with_config(SwimmerConfig::default()).expect("default config must validate")
    }
}

impl Environment for Swimmer {
    type ObservationType = SwimmerObservation;
    type ActionType = SwimmerAction;

    /// Reset the episode to a freshly sampled initial state.
    ///
    /// All generalised positions and velocities are sampled independently
    /// from `U(-reset_noise_scale, reset_noise_scale)`, drawn from the
    /// environment's persistent RNG. The stream **advances** across resets, so
    /// successive episodes see independent initial states. For deterministic
    /// replay of a specific initial state, use [`Swimmer::reset_with_seed`].
    ///
    /// The returned snapshot has `EpisodeStatus::Running`, reward `0.0`, and
    /// metadata components `forward = 0.0` and `ctrl = 0.0`.
    ///
    /// The step counter and the episode guard are cleared, so a truncated
    /// environment becomes steppable again.
    ///
    /// # Errors
    ///
    /// This implementation does not currently return an error; the signature
    /// reflects the `Environment` trait contract.
    fn reset(&mut self) -> Result<Snapshot<SwimmerObservation>, EnvironmentError> {
        // The rebuild below is infallible, so there is no partial-reset window
        // in which clearing the guard would re-open an episode over a world
        // that never returned to its initial state (ADR 0044 §6).
        self.guard.reset();
        let (world, mut state) = Self::build_world(&self.config, &mut self.rng);
        self.world = world;
        state.last_obs = SwimmerObservation::default();
        self.state = state;
        self.steps = 0;

        let obs = self.observe();
        self.state.last_obs = obs;

        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_FORWARD, 0.0)
            .with(METADATA_KEY_CTRL, 0.0);
        Ok(Snapshot::running(obs, ScalarReward(0.0)).with_metadata(meta))
    }

    /// Advance the simulation by one env step.
    ///
    /// Sequence: clip action → apply gear-scaled torques to joint children →
    /// run `frame_skip` physics substeps (each preceded by viscous drag) →
    /// extract observation → compute reward.
    ///
    /// Reward = `$\text{forward\_reward\_weight} \times \Delta x / \Delta t - \text{ctrl\_cost\_weight} \times \|\text{clipped\_action}\|^2$`,
    /// `$\Delta x$` being the front segment's displacement along world-x over
    /// the step and `$\Delta t$` the step's duration.
    /// Both components are stored in snapshot metadata under
    /// [`METADATA_KEY_FORWARD`] and [`METADATA_KEY_CTRL`].
    ///
    /// The episode is never terminated on a health condition. Once `$\text{steps} \geq
    /// \text{max\_steps}$` the status becomes `EpisodeStatus::Truncated`.
    ///
    /// A step that diverges is `EpisodeStatus::Terminated` (ADR 0106): an
    /// element of the observation or a reward term is non-finite. Its reward
    /// and both components are `0.0`, and the observation is returned as read.
    ///
    /// # Errors
    ///
    /// - [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already
    ///   ended (`steps` reached `config.max_steps`, so the last snapshot was
    ///   `Truncated`, or a step diverged); call [`reset`](Environment::reset) first. Checked before
    ///   the action itself, so a post-terminal call is diagnosed as the
    ///   call-sequence bug it is even when the replayed action is malformed.
    /// - [`EnvironmentError::InvalidAction`] if any element of `action` is
    ///   non-finite (`NaN` or `$\pm\infty$`).
    ///
    /// # Panics
    ///
    /// Panics if a body handle the environment holds names no body in its
    /// world. No public call reaches that state: it takes a programming
    /// error in this crate (ADR 0109).
    fn step(
        &mut self,
        action: SwimmerAction,
    ) -> Result<Snapshot<SwimmerObservation>, EnvironmentError> {
        // Guard first — ahead of the action check, the torque application and
        // the physics substeps. Whether the episode is over is a call-sequence
        // fact independent of the action's validity, and a rejected step must
        // leave the world, `steps` and the cached observation exactly as the
        // terminal step left them.
        self.guard.check()?;

        if !action.0.iter().copied().all(f32::is_finite) {
            return Err(EnvironmentError::InvalidAction(format!(
                "Swimmer action must be finite, got {:?}",
                action.0
            )));
        }

        // The torques are *applied* inside the `step_physics` substep hook so
        // they are re-applied fresh each substep (ADR 0037 force-lifetime
        // contract). `gear` is the config's as it stands: re-tuning it toward
        // the canonical Swimmer-v5 `[150, 150]` is a separate change.
        let clipped = self.clipped(action);
        let torques = self.config.gear.apply(&clipped);
        let x_before = self.front_x();
        self.step_physics(torques);
        self.steps += 1;

        let obs = self.observe();
        self.state.last_obs = obs;

        // Forward progress is the distance the front segment covered over
        // the step, per unit time, as Gymnasium measures it. The velocity at
        // the step's end is a different number while the chain undulates.
        let forward =
            self.config.forward_reward_weight * (self.front_x() - x_before) / self.step_duration();
        // The cost is of the clipped action, the one the torques came from,
        // so an out-of-range input cannot inflate it.
        let ctrl = -ctrl_cost(self.config.ctrl_cost_weight, &clipped);

        // A diverged step (a non-finite observation or reward term) earns
        // nothing and ends the episode, though Swimmer has no health
        // condition (ADR 0106).
        let diverged = !(obs.is_finite() && forward.is_finite() && ctrl.is_finite());
        let (forward, ctrl) = if diverged {
            (0.0, 0.0)
        } else {
            (forward, ctrl)
        };
        let total = forward + ctrl;
        let status =
            TerminationMode::Never.status(diverged, true, self.steps, self.config.max_steps);

        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_FORWARD, forward)
            .with(METADATA_KEY_CTRL, ctrl);
        // Single exit: one snapshot is built, and the guard is fed that
        // snapshot's own status, so the two cannot disagree.
        let snapshot = Snapshot {
            observation: obs,
            reward: ScalarReward(total),
            status,
            metadata: Some(meta),
        };
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

/// Extract the z-axis rotation angle from a pose whose body is DOF-gated to
/// revolute-z. Quaternion stored as `[w, x, y, z]`.
fn segment_z_angle(orientation: [f32; 4]) -> f32 {
    let [w, _, _, z] = orientation;
    2.0 * z.atan2(w)
}

/// Apply per-segment viscous drag to each handle in `handles`:
/// quadratic linear drag `$F = -k \cdot v \cdot \|v\|$` plus **linear** angular drag
/// `$\tau = -k_{\text{ang}} \cdot \omega$`, read from each body's current velocity.
///
/// The angular term is linear (not quadratic) because Rapier integrates forces
/// with explicit Euler, and the overshoot threshold of an explicit step for
/// quadratic drag is `$k_{\text{ang}} \cdot |\omega| \cdot \text{dt} / I < 1$`: at gear=150 the chain reaches
/// `$|\omega|$` in the 100s of rad/s, which drives quadratic drag unstable and diverges
/// to NaN in one substep. Linear drag is unconditionally stable as long as
/// `$k_{\text{ang}} \cdot \text{dt} / I < 2$`. `MuJoCo`'s own swimmer uses quadratic drag but with an
/// implicit integrator; our linear variant is a Rapier-compatibility divergence.
///
/// Free function (not a `&mut self` method) so it can be invoked from inside a
/// `step_actuated` closure that borrows only the world (ADR 0037).
fn apply_drag_to(world: &mut Rapier3DWorld, handles: [RigidBodyHandle; 3], k: f32, k_ang: f32) {
    for handle in handles {
        let twist = Rapier3DBackend::get_vel(world, handle);
        let v = twist.linear;
        let speed = (v[0] * v[0] + v[1] * v[1]).sqrt();
        let fx = -k * v[0] * speed;
        let fy = -k * v[1] * speed;
        let wz = twist.angular[2];
        let tau_z = -k_ang * wz;
        let body = world.body_mut(handle);
        body.add_force(Vector::new(fx, fy, 0.0), true);
        body.add_torque(Vector::new(0.0, 0.0, tau_z), true);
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
    use crate::episode::assert_rejects_post_terminal_step;
    use crate::locomotion::common::Gear;
    use rlevo_core::base::Action;
    use rlevo_core::base::Observation;
    use rlevo_core::environment::EpisodeStatus;

    fn cfg(seed: u64) -> SwimmerConfig {
        SwimmerConfig {
            seed,
            ..Default::default()
        }
    }

    fn deterministic_cfg() -> SwimmerConfig {
        SwimmerConfig {
            seed: 7,
            reset_noise_scale: 0.0,
            ..Default::default()
        }
    }

    // ── post-terminal step guard (ADR 0044) ──────────────────────
    //
    // Before this guard, `step` only checked
    // `action.0.iter().copied().all(f32::is_finite)` — nothing rejected a call
    // made after the episode had already ended. Since `steps >= max_steps`
    // keeps holding past the cap, an unguarded post-terminal step kept
    // integrating the Rapier physics sim for another `dt * frame_skip`, so the
    // observation drifted further with every extra call instead of staying
    // pinned at the terminal state. The fix: `self.guard.check()?` runs first
    // in `step`, ahead of the action-finiteness check and the physics substeps
    // (see `step`'s doc comment); `self.guard.record(status)` is called on the
    // single snapshot-producing return path; and `reset` clears the guard
    // (ADR 0044 §6) so a truncated episode becomes steppable again.
    //
    // Swimmer has NO `Terminated` path: there is no health condition and no
    // goal, and `step` only ever emits `Running` or `Truncated`. Truncation at
    // `steps >= max_steps` is therefore the only ending, and the guard tests
    // drive to it with a deliberately tiny `max_steps` (the default is 1000
    // physics steps, which is slow to burn through repeatedly).

    /// Step budget for the guard tests.
    const GUARD_MAX_STEPS: usize = 3;

    /// A legal no-op action: both elements are finite, which is the only
    /// admission test `step` applies, so any rejection of it is on
    /// call-sequence grounds alone.
    fn idle() -> SwimmerAction {
        SwimmerAction::new(0.0, 0.0)
    }

    /// Environment whose episodes truncate after [`GUARD_MAX_STEPS`] steps.
    fn truncating_env() -> Swimmer {
        Swimmer::with_config(SwimmerConfig {
            max_steps: GUARD_MAX_STEPS,
            ..deterministic_cfg()
        })
        .expect("valid config")
    }

    /// Idles until the step budget runs out and returns the truncated snapshot.
    fn drive_to_truncation(env: &mut Swimmer) -> Snapshot<SwimmerObservation> {
        env.reset().expect("reset must succeed");
        let mut snap = env.step(idle()).expect("first step must succeed");
        while !snap.status.is_done() {
            snap = env
                .step(idle())
                .expect("step must succeed while the episode is running");
        }
        snap
    }

    /// `Swimmer` satisfies the shared post-terminal conformance check: once the
    /// step budget is exhausted, a further `step()` with a *legal* action fails
    /// with `StepAfterEpisodeEnd` carrying the status that ended the episode.
    #[test]
    fn rejects_post_terminal_step() {
        let mut env = truncating_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_truncation, idle());
    }

    /// Regression for what the guard removes: past `max_steps` the truncation
    /// predicate keeps holding, so an unguarded post-terminal step would run
    /// another `frame_skip` substeps, tick `steps` past the caller's budget and
    /// re-emit `Truncated` with a fresh reward. A rejected step must mutate
    /// nothing — the step counter, the cached observation and the guard must be
    /// exactly as the terminal step left them.
    #[test]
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
        let obs_at_end = env.state.last_obs.0;
        let world_obs_at_end = env.extract_observation().0;

        let err = env
            .step(idle())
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
            env.state.last_obs.0, obs_at_end,
            "a rejected step must not overwrite the cached observation"
        );
        // The observation is read straight out of the physics world, so an
        // unchanged reading is direct evidence the world did not integrate.
        assert_eq!(
            env.extract_observation().0,
            world_obs_at_end,
            "a rejected step must not advance the physics world"
        );
        assert_eq!(
            env.guard.status(),
            ended,
            "a rejected step must not reopen the episode"
        );
    }

    /// The guard rejects on call-sequence grounds *before* the action's own
    /// validity is examined: replaying a malformed action past the terminal
    /// must still be diagnosed as `StepAfterEpisodeEnd`, not `InvalidAction`.
    #[test]
    fn post_terminal_step_outranks_the_action_check() {
        let mut env = truncating_env();
        drive_to_truncation(&mut env);

        let err = env
            .step(SwimmerAction::new(f32::NAN, 0.0))
            .expect_err("a step after truncation must return Err");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Truncated
                }
            ),
            "the call-sequence fault outranks the action fault, got {err:?}"
        );
    }

    /// `reset()` re-opens a finished episode, so a latched guard cannot strand
    /// the environment for the rest of the run.
    #[test]
    fn reset_reopens_finished_episode() {
        let mut env = truncating_env();
        drive_to_truncation(&mut env);
        assert!(
            env.step(idle()).is_err(),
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
        assert!(
            env.step(idle()).is_ok(),
            "reset() must re-open the environment for a new episode"
        );
    }

    /// `reset_with_seed` delegates to `reset`, so it must clear the guard too.
    #[test]
    fn reset_with_seed_reopens_finished_episode() {
        let mut env = truncating_env();
        drive_to_truncation(&mut env);

        env.reset_with_seed(999)
            .expect("reset_with_seed must succeed after truncation");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset_with_seed() must return the guard to Running"
        );
        assert!(
            env.step(idle()).is_ok(),
            "reset_with_seed() must re-open the environment for a new episode"
        );
    }

    #[test]
    fn action_validity() {
        assert!(SwimmerAction::new(0.0, 0.0).is_valid());
        assert!(SwimmerAction::new(1.0, -1.0).is_valid());
        assert!(!SwimmerAction::new(1.5, 0.0).is_valid());
        assert!(!SwimmerAction::new(f32::NAN, 0.0).is_valid());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(SwimmerObservation::SHAPE, [8]);
    }

    /// A **narrowed** `action_clip` must still accept a boundary action of the
    /// static [`BoundedAction`] space, and must saturate it at the narrower
    /// limit.
    ///
    /// This is the direction that matters for ADR 0053 §3's argument that
    /// `low()`/`high()` may be `&'static` even though `action_clip` is a
    /// runtime field. `step` gates only on finiteness — it never consults
    /// `is_valid()` or `action_clip` for admission — and `SwimmerConfig::validate`
    /// does not bound `action_clip` at all, so a narrowed clip can never turn
    /// an in-space action into an error. It only saturates earlier, which is
    /// what the three assertions below pin: accepted, equal to the
    /// hand-saturated command, and genuinely different from the default clip.
    ///
    /// The pre-existing `bounds_agree_with_the_default_action_clip` test pins
    /// only the *default* config, where the two intervals coincide and nothing
    /// can be distinguished.
    #[test]
    fn narrowed_action_clip_accepts_a_boundary_action_and_saturates_early() {
        fn cfg_with(action_clip: rlevo_core::bounds::Bounds) -> SwimmerConfig {
            SwimmerConfig {
                seed: 11,
                reset_noise_scale: 0.0,
                action_clip,
                ..Default::default()
            }
        }
        fn rollout(config: SwimmerConfig, action: SwimmerAction) -> [f32; 8] {
            let mut env = Swimmer::with_config(config).expect("valid config");
            env.reset().expect("reset");
            env.step(action)
                .expect("a boundary action of the static space must be accepted")
                .observation
                .0
        }

        let narrow = rlevo_core::bounds::Bounds::new(-0.5, 0.5);

        // The static space's corner, under the narrowed clip.
        let at_boundary = rollout(cfg_with(narrow), SwimmerAction::new(-1.0, 1.0));
        // The same command already saturated by hand.
        let hand_saturated = rollout(cfg_with(narrow), SwimmerAction::new(-0.5, 0.5));
        // The same corner under the default (wider) clip.
        let unclipped = rollout(
            cfg_with(SwimmerConfig::default().action_clip),
            SwimmerAction::new(-1.0, 1.0),
        );

        for (i, (a, b)) in at_boundary.iter().zip(&hand_saturated).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "a narrowed action_clip must saturate the boundary action: \
                 observation[{i}] was {a} but hand-saturating gave {b}"
            );
        }
        assert!(
            at_boundary
                .iter()
                .zip(&unclipped)
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "the narrowed clip must actually bind: it produced the same physics \
             as the default clip ({at_boundary:?} vs {unclipped:?})"
        );
    }

    #[test]
    fn reset_returns_running() {
        let mut env = Swimmer::with_config(cfg(7)).expect("valid config");
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
        assert!(snap.observation.is_finite());
    }

    #[test]
    fn reset_with_zero_noise_is_upright() {
        let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
        let snap = env.reset().unwrap();
        let obs = snap.observation;
        assert!(obs.body_angle().abs() < 1e-5);
        assert!(obs.joint1_angle().abs() < 1e-5);
        assert!(obs.joint2_angle().abs() < 1e-5);
        assert!(obs.vx_front().abs() < 1e-5);
        assert!(obs.vy_front().abs() < 1e-5);
        assert!(obs.omega_body().abs() < 1e-5);
        assert!(obs.joint1_dot().abs() < 1e-5);
        assert!(obs.joint2_dot().abs() < 1e-5);
    }

    #[test]
    fn reward_decomposition_sums_to_total() {
        let mut env = Swimmer::with_config(cfg(11)).expect("valid config");
        env.reset().unwrap();
        for i in 0..100 {
            let a =
                SwimmerAction::new(0.5 * (i as f32 * 0.17).sin(), 0.5 * (i as f32 * 0.23).cos());
            let snap = env.step(a).unwrap();
            let meta = snap.metadata.as_ref().unwrap();
            let sum: f32 = meta.components.values().sum();
            assert!(
                (sum - snap.reward.0).abs() < 1e-5,
                "Σ components ({sum}) must equal reward ({}) at step {i}",
                snap.reward.0
            );
            if snap.status.is_done() {
                break;
            }
        }
    }

    #[test]
    fn ctrl_cost_scales_quadratically() {
        let a = [0.3f32, -0.5];
        let a2 = [0.6f32, -1.0];
        let c1 = ctrl_cost(1e-4, &a);
        let c2 = ctrl_cost(1e-4, &a2);
        assert!((c2 - 4.0 * c1).abs() < 1e-8);
    }

    #[test]
    fn ctrl_component_nonpositive() {
        let mut env = Swimmer::with_config(cfg(13)).expect("valid config");
        env.reset().unwrap();
        for i in 0..50 {
            let a =
                SwimmerAction::new(0.6 * (i as f32 * 0.31).cos(), 0.9 * (i as f32 * 0.11).sin());
            let snap = env.step(a).unwrap();
            let c = snap.metadata.as_ref().unwrap().components[METADATA_KEY_CTRL];
            assert!(c <= 0.0, "ctrl must be ≤ 0, got {c} at step {i}");
        }
    }

    #[test]
    fn determinism_across_reset() {
        let rollout = |actions: &[[f32; 2]]| {
            let mut env = Swimmer::with_config(cfg(123)).expect("valid config");
            env.reset().unwrap();
            let mut last = SwimmerObservation::default();
            for a in actions {
                if let Ok(snap) = env.step(SwimmerAction(*a)) {
                    last = snap.observation;
                    if snap.status.is_done() {
                        break;
                    }
                }
            }
            last
        };
        let actions = [[0.1, -0.2], [0.5, 0.3], [-0.4, 0.2], [0.0, 0.0]];
        assert_eq!(rollout(&actions), rollout(&actions));
    }

    /// Observation fingerprint used by the RNG-diversity tests.
    fn obs_key(o: &SwimmerObservation) -> [f32; 6] {
        [
            o.body_angle(),
            o.joint1_angle(),
            o.joint2_angle(),
            o.omega_body(),
            o.joint1_dot(),
            o.joint2_dot(),
        ]
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (default reset noise > 0),
        // so back-to-back resets must sample independent initial states.
        let mut env = Swimmer::with_config(cfg(7)).expect("valid config");
        let first = env.reset().unwrap().observation;
        let second = env.reset().unwrap().observation;
        assert_ne!(
            obs_key(&first),
            obs_key(&second),
            "successive resets must draw independent initial states"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = Swimmer::with_config(cfg(7)).expect("valid config");
        let a = env.reset_with_seed(999).unwrap().observation;
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation;
        assert_eq!(
            obs_key(&a),
            obs_key(&b),
            "reset_with_seed must reproduce the same initial state"
        );
    }

    #[test]
    fn init_noise_bounded() {
        for seed in 0..50 {
            let env = Swimmer::with_config(cfg(seed)).expect("valid config");
            let obs = env.state.last_obs;
            assert!(obs.is_finite(), "seed {seed} produced non-finite obs");
            // Reset noise is `$\pm 0.1$`; body_angle and joint angles are pulled directly from the
            // sampled range.
            assert!(
                obs.body_angle().abs() <= 0.1 + 1e-5,
                "seed {seed}: |body_angle|={} > 0.1",
                obs.body_angle().abs()
            );
            assert!(
                obs.joint1_angle().abs() <= 0.1 + 1e-5,
                "seed {seed}: |joint1_angle|={} > 0.1",
                obs.joint1_angle().abs()
            );
            assert!(
                obs.joint2_angle().abs() <= 0.1 + 1e-5,
                "seed {seed}: |joint2_angle|={} > 0.1",
                obs.joint2_angle().abs()
            );
        }
    }

    #[test]
    fn truncates_at_max_steps() {
        let mut env = Swimmer::with_config(SwimmerConfig {
            max_steps: 5,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();
        let mut status = EpisodeStatus::Running;
        for step in 0..5 {
            let snap = env.step(SwimmerAction::new(0.0, 0.0)).unwrap();
            status = snap.status;
            if step < 4 {
                assert_eq!(
                    status,
                    EpisodeStatus::Running,
                    "early status at step {step}"
                );
            }
        }
        assert_eq!(status, EpisodeStatus::Truncated);
    }

    #[test]
    fn invalid_action_is_error() {
        let mut env = Swimmer::with_config(SwimmerConfig::default()).expect("valid config");
        env.reset().unwrap();
        let bad = SwimmerAction::new(f32::NAN, 0.0);
        assert!(env.step(bad).is_err());
        let bad = SwimmerAction::new(0.0, f32::INFINITY);
        assert!(env.step(bad).is_err());
    }

    #[test]
    fn obs_is_finite_after_rollout() {
        let mut env = Swimmer::with_config(cfg(42)).expect("valid config");
        env.reset().unwrap();
        for i in 0..100 {
            let a = SwimmerAction::new(0.5 * (i as f32 * 0.3).sin(), 0.5 * (i as f32 * 0.4).cos());
            let snap = env.step(a).unwrap();
            assert!(snap.observation.is_finite(), "non-finite obs at step {i}");
            if snap.status.is_done() {
                break;
            }
        }
    }

    #[test]
    fn obs_layout_matches_spec() {
        // With zero reset noise then a deliberate angular velocity on each
        // segment, every observation slot is a named function of the state
        // that we can verify independently.
        let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
        env.reset().unwrap();
        // Forcibly set angular velocities on the three segments.
        env.world
            .body_mut(env.state.segment0)
            .set_angvel(Vector::new(0.0, 0.0, 1.0), true);
        env.world
            .body_mut(env.state.segment1)
            .set_angvel(Vector::new(0.0, 0.0, 1.5), true);
        env.world
            .body_mut(env.state.segment2)
            .set_angvel(Vector::new(0.0, 0.0, 1.2), true);
        // Read observation directly; no step, so no constraint reactions.
        let obs = env.extract_observation();
        // body_angle and joint angles: near zero (deterministic_cfg has
        // zero reset noise and we haven't stepped).
        assert!(obs.body_angle().abs() < 1e-5);
        assert!(obs.joint1_angle().abs() < 1e-5);
        assert!(obs.joint2_angle().abs() < 1e-5);
        // Linear velocities: also zero.
        assert!(obs.vx_front().abs() < 1e-5);
        assert!(obs.vy_front().abs() < 1e-5);
        // Angular velocities: `$\omega_{\text{body}}$` = segment0,
        // `$\text{joint1\_dot} = \omega_1 - \omega_0 = 0.5$`,
        // `$\text{joint2\_dot} = \omega_2 - \omega_1 = -0.3$`.
        assert!((obs.omega_body() - 1.0).abs() < 1e-5);
        assert!((obs.joint1_dot() - 0.5).abs() < 1e-5);
        assert!((obs.joint2_dot() + 0.3).abs() < 1e-5);
    }

    #[test]
    fn drag_damps_passive_motion() {
        // Drive the chain forward with a short sinusoidal stroke, snapshot the
        // peak vx_front, then cut the actuator and verify the velocity magnitude
        // decays over the next 100 no-action env steps. (We build up motion
        // through actuation rather than `set_linvel` because Rapier's
        // multibody solver tracks the chain's state in reduced coordinates
        // and overrides direct body-level velocity writes.)
        use std::f32::consts::TAU;
        let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
        env.reset().unwrap();
        let mut peak_vx_mag = 0.0f32;
        for i in 0..60 {
            let t = i as f32 * TAU / 10.0;
            let a = SwimmerAction::new(t.sin(), (t - std::f32::consts::FRAC_PI_2).sin());
            let snap = env.step(a).unwrap();
            peak_vx_mag = peak_vx_mag.max(snap.observation.vx_front().abs());
        }
        assert!(
            peak_vx_mag > 0.1,
            "drive stroke must build up measurable |vx|, got {peak_vx_mag}"
        );
        let mut decayed = false;
        let mut final_vx_mag = 0.0f32;
        for _ in 0..100 {
            let snap = env.step(SwimmerAction::new(0.0, 0.0)).unwrap();
            final_vx_mag = snap.observation.vx_front().abs();
            if final_vx_mag < 0.5 * peak_vx_mag {
                decayed = true;
                break;
            }
        }
        assert!(
            decayed,
            "drag must damp vx to < 0.5 of peak {peak_vx_mag}; final |vx| = {final_vx_mag}"
        );
    }

    #[test]
    fn constant_action_does_not_accumulate() {
        // Regression test (ADR 0037): a constant actuator torque must live
        // exactly ONE integration step and must not accumulate across
        // substeps or env steps.
        //
        // Rapier's vendored 0.32 doc comment claimed applied forces/torques
        // are auto-cleared each step; that claim is false (verified against
        // Rapier's actual source). An unguarded `add_torque` call was instead
        // integrating a monotonically growing torque each substep — a
        // silent, deterministic corruption of the control dynamics that the
        // existing tests couldn't catch, since they only checked qualitative
        // movement, never whether the applied torque itself stayed bounded.
        // Fixed once in the shared `RapierWorld::step()` (which now calls
        // `reset_forces`/`reset_torques` after integrating), paired with
        // re-tuned per-env force/torque constants.
        //
        // We assert the invariant *directly* via the residual `user_torque` accumulator rather than
        // through the chain's emergent angular velocity. The 3-segment swimmer is a driven
        // multi-body chain integrated over many substeps; a hard bound on its emergent
        // `$\lvert\omega\rvert$` sits only ~`$1.24\times$` above the measured value (40.4 vs a 50
        // cap) and depends on nonlinear trajectory details that diverge across CPU architectures
        // (aarch64 vs x86_64 libm/SIMD rounding). The applied torque
        // (`$\text{gear} \times \text{action}$`) and its running sum are plain IEEE-754 adds, so
        // the residual probe is bit-identical everywhere.
        //
        //   * With the fix, `step_once` calls `reset_external_forces` after the
        //     final substep, so every body's accumulator is exactly 0.
        //   * With the pre-fix bug the accumulator is never cleared and grows
        //     unbounded as `$\text{steps} \times \text{frame\_skip} \times \tau$` is summed (net of the
        //     opposing angular drag torque) — failing the `< 1e-3` bound.
        //     (Confirmed: reverting `reset_external_forces` leaves segment1 with
        //     a residual of ~`$86\ \text{N}\cdot\text{m}$`.)
        const STEPS: usize = 3;
        const RESIDUAL_TOL: f32 = 1e-3;

        let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
        env.reset().unwrap();

        // Clipped action `$\pm 1.0 \times$` gear 5 `$\Rightarrow \pm 5\ \text{N}\cdot\text{m}$`
        // joint torque per substep.
        let mut moved = false;
        for i in 0..STEPS {
            let snap = env.step(SwimmerAction::new(1.0, -1.0)).unwrap();
            let obs = snap.observation;
            assert!(obs.is_finite(), "obs must stay finite at step {i}");
            moved |= obs.joint1_dot().abs() > 0.0 || obs.joint2_dot().abs() > 0.0;
        }

        // segment1/segment2 are the joint children that carry the actuator
        // torque (and per-substep drag); both accumulators must be zeroed after
        // `step`. `user_torque`/`user_force` return glam `Vec3`s, so magnitude
        // is `.length()`.
        let residual = |body: RigidBodyHandle| -> (f32, f32) {
            let rb = env.world.body(body);
            (rb.user_torque().length(), rb.user_force().length())
        };
        for (name, handle) in [
            ("segment1", env.state.segment1),
            ("segment2", env.state.segment2),
        ] {
            let (torque, force): (f32, f32) = residual(handle);
            assert!(
                torque < RESIDUAL_TOL && force < RESIDUAL_TOL,
                "{name} accumulators must be cleared after each step (ADR 0037); \
                 residual |τ| = {torque} N·m, |F| = {force} N (the accumulation \
                 bug leaves |τ| ~86)"
            );
        }
        assert!(
            moved,
            "constant action should have moved the joints at least once"
        );
    }

    #[test]
    fn forward_reward_positive_for_forward_motion() {
        // A quarter-phase-lagged sinusoidal stroke propagates a travelling
        // wave down the chain — the canonical swimmer gait. Over a 300-step
        // rollout the net forward-reward component must be strictly
        // positive. (A bare alternating-every-env-step gait works too over
        // ~300 steps but the sinusoidal version converges faster and gives
        // the test tighter tolerance.)
        use std::f32::consts::{FRAC_PI_2, TAU};
        let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
        env.reset().unwrap();
        let mut total_forward = 0.0f32;
        for i in 0..300 {
            let t = i as f32 * TAU / 10.0;
            let a = SwimmerAction::new(t.sin(), (t - FRAC_PI_2).sin());
            let snap = env.step(a).unwrap();
            total_forward += snap.metadata.as_ref().unwrap().components[METADATA_KEY_FORWARD];
        }
        assert!(
            total_forward > 0.0,
            "sinusoidal swim stroke should generate net forward reward, got {total_forward}"
        );
    }

    // ── a diverged step ends the episode (ADR 0106) ──────────────────────────

    /// A gear no step survives: the force overflows `f32` inside the solver
    /// and every read of the world comes back non-finite. The ratio itself is
    /// finite, so the config validates.
    const DIVERGING_GEAR: f32 = 1e30;

    /// The step after a diverged one is refused as a step after a
    /// `Terminated` episode, so the guard recorded the divergence.
    fn assert_refused_as_terminated<O: std::fmt::Debug>(
        next: Result<Snapshot<O>, EnvironmentError>,
    ) {
        match next {
            Err(EnvironmentError::StepAfterEpisodeEnd { status }) => {
                assert_eq!(status, EpisodeStatus::Terminated);
            }
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    /// Swimmer has no health condition, and a step that diverges ends the
    /// episode all the same: `Terminated`, with a finite reward of `0.0`, both
    /// components `0.0`, and the observation returned as it was read.
    #[test]
    fn test_diverged_step_terminates_with_zero_reward() {
        let mut env = Swimmer::with_config(SwimmerConfig {
            gear: Gear::new([DIVERGING_GEAR; 2]),
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .unwrap();
        env.reset().unwrap();

        let snap = env.step(SwimmerAction([1.0, -1.0])).unwrap();
        assert!(
            !snap.observation.is_finite(),
            "the gear must diverge the step, got {:?}",
            snap.observation
        );
        assert_eq!(snap.status, EpisodeStatus::Terminated);
        assert_eq!(snap.reward.0, 0.0);
        let components = &snap.metadata.as_ref().unwrap().components;
        assert!(components.values().all(|v| *v == 0.0), "{components:?}");
        assert_refused_as_terminated(env.step(SwimmerAction([0.0, 0.0])));
    }

    // ── the forward reward ───────────────────────────────────────────────────

    /// The canonical gait of `forward_reward_positive_for_forward_motion`.
    fn stroke(i: u16) -> SwimmerAction {
        use std::f32::consts::{FRAC_PI_2, TAU};
        let t = f32::from(i) * TAU / 10.0;
        SwimmerAction::new(t.sin(), (t - FRAC_PI_2).sin())
    }

    /// Forward progress is the distance the front segment covered along x
    /// over the step, divided by the step's 0.04 s, times the weight: what
    /// Gymnasium computes from `qpos[0]` before and after. The front
    /// segment's velocity at the step's end is a different number while the
    /// chain undulates.
    #[test]
    fn test_step_forward_reward_is_front_displacement_per_unit_time() {
        const WEIGHT: f32 = 2.0;
        let mut env = Swimmer::with_config(SwimmerConfig {
            forward_reward_weight: WEIGHT,
            ..deterministic_cfg()
        })
        .expect("valid config");
        env.reset().unwrap();
        let start = env.front_x();
        let (mut paid, mut largest_gap) = (0.0f32, 0.0f32);
        for i in 0..100 {
            let before = env.front_x();
            let snap = env.step(stroke(i)).unwrap();
            let forward = snap.metadata.as_ref().unwrap().components[METADATA_KEY_FORWARD];
            let expected = WEIGHT * (env.front_x() - before) / 0.04;
            assert!(
                (forward - expected).abs() < 1e-5,
                "step {i}: forward {forward}, displacement over the step gives {expected}"
            );
            paid += forward;
            largest_gap = largest_gap.max((forward - WEIGHT * snap.observation.vx_front()).abs());
        }
        // Summed over the rollout, the reward is the distance covered.
        let covered = env.front_x() - start;
        assert!(
            (paid * 0.04 / WEIGHT - covered).abs() < 1e-4,
            "paid {paid} over 100 steps, front segment covered {covered}"
        );
        assert!(
            largest_gap > 1e-2,
            "the gait must separate the step's mean velocity from its last, \
             or this test cannot tell them apart (largest gap {largest_gap})"
        );
    }

    /// The cost is of the action the torques came from: an input outside
    /// `action_clip` is charged as the clipped action is.
    #[test]
    fn test_step_control_cost_charges_the_clipped_action() {
        let ctrl_of = |action: SwimmerAction| {
            let mut env = Swimmer::with_config(deterministic_cfg()).expect("valid config");
            env.reset().unwrap();
            let snap = env.step(action).unwrap();
            snap.metadata.as_ref().unwrap().components[METADATA_KEY_CTRL]
        };
        let outside = ctrl_of(SwimmerAction::new(3.0, -4.0));
        assert_eq!(
            outside,
            ctrl_of(SwimmerAction::new(1.0, -1.0)),
            "an out-of-range action costs what its clipped form costs"
        );
        assert!(
            (outside + 2e-4).abs() < 1e-9,
            "1e-4 * (1^2 + 1^2), got {outside}"
        );
    }

    // ── a handle that names nothing (ADR 0109) ───────────────────────────────

    /// With any one body handle naming nothing, `step` panics and names the
    /// invariant. It once read a body at the origin, at rest, and went on.
    #[test]
    fn test_step_panics_on_a_body_handle_that_names_nothing() {
        use rapier3d::prelude::RigidBodyHandle;
        let cases = [
            ("segment0", {
                let mut env = Swimmer::default();
                env.reset().expect("reset");
                env.state.segment0 = RigidBodyHandle::invalid();
                env
            }),
            ("segment1", {
                let mut env = Swimmer::default();
                env.reset().expect("reset");
                env.state.segment1 = RigidBodyHandle::invalid();
                env
            }),
            ("segment2", {
                let mut env = Swimmer::default();
                env.reset().expect("reset");
                env.state.segment2 = RigidBodyHandle::invalid();
                env
            }),
        ];
        for (handle, mut env) in cases {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = env.step(SwimmerAction::new(0.1, 0.1));
            }));
            let payload = outcome.expect_err(&format!("step must panic with `{handle}` stale"));
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("a body handle names a body in the world"),
                "`{handle}` stale: the panic must name the invariant, got {message:?}"
            );
        }
    }
}
