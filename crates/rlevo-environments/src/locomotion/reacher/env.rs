//! [`Reacher`] environment — `Environment` implementation and world builder.
//!
//! This module wires the `Rapier3D` physics backend to the `rlevo-core`
//! `Environment` trait. The public entry-points are:
//!
//! - [`Reacher::with_config`] — construct from an explicit [`ReacherConfig`].
//! - [`Default`] — construct with the default config.
//! - [`METADATA_KEY_REWARD_DISTANCE`] / [`METADATA_KEY_REWARD_CONTROL`] — keys
//!   for per-step reward components stored in `SnapshotMetadata`.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rapier3d::prelude::*;
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot, SnapshotMetadata};
use rlevo_core::reward::ScalarReward;

use crate::locomotion::backend::{Rapier3DBackend, Rapier3DJointHandle, Rapier3DWorld};
use crate::locomotion::common::{TerminationMode, ctrl_cost, wrap_to_pi};
use rlevo_core::episode::EpisodeGuard;

use super::action::ReacherAction;
use super::config::ReacherConfig;
use super::observation::ReacherObservation;
use super::state::ReacherState;

/// Reward-component key: `$-\|\text{finger} - \text{target}\|$` (`$\leq 0$`).
pub const METADATA_KEY_REWARD_DISTANCE: &str = "reward_distance";
/// Reward-component key: `$-w \cdot \|\text{action}\|^2$` (`$\leq 0$`), `$w$` being
/// `ctrl_cost_weight`, 1 by default.
pub const METADATA_KEY_REWARD_CONTROL: &str = "reward_control";

/// Reacher — a 2-link planar arm whose fingertip must reach a randomly
/// placed target, simulated on `Rapier3D`.
///
/// # Episode lifecycle
///
/// The arm has no goal or failure predicate, so the episode has a single
/// ending: `Truncated` once `steps` reaches `config.max_steps`. That ending
/// closes the episode — a further [`step`](Environment::step) returns
/// [`EnvironmentError::StepAfterEpisodeEnd`] until [`reset`](Environment::reset)
/// is called (see the [`EpisodeGuard`] field).
#[derive(Debug)]
pub struct Reacher {
    world: Rapier3DWorld,
    state: ReacherState,
    config: ReacherConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the episode ended. The truncation
    /// predicate `steps >= max_steps` is not self-limiting: past the cap it
    /// keeps holding, so an unguarded post-terminal step would integrate the
    /// arm for another `dt * frame_skip`, tick `steps` past the budget the
    /// caller asked for, and re-emit `Truncated` with a fresh distance/control
    /// reward — for as many calls as the caller makes.
    guard: EpisodeGuard,
}

impl Reacher {
    /// Create with an explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `dt`, inverted `action_clip`, or non-positive link
    /// geometry).
    pub fn with_config(config: ReacherConfig) -> Result<Self, ConfigError> {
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
    ) -> Result<Snapshot<ReacherObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    fn build_world(config: &ReacherConfig, rng: &mut StdRng) -> (Rapier3DWorld, ReacherState) {
        // Zero gravity — the arm is planar and must not droop in z.
        let mut world =
            Rapier3DWorld::new(Vector::new(0.0, 0.0, 0.0), config.dt, config.frame_skip);

        let n = config.reset_noise_scale;
        let theta1_init: f32 = rng.random_range(-n..=n);
        let theta2_init: f32 = rng.random_range(-n..=n);
        let theta1_dot_init: f32 = rng.random_range(-n..=n);
        let theta2_dot_init: f32 = rng.random_range(-n..=n);

        // Rejection-sample target position in a disk of radius `target_disk_radius`.
        let r = config.target_disk_radius;
        let (tx, ty) = loop {
            let x: f32 = rng.random_range(-r..=r);
            let y: f32 = rng.random_range(-r..=r);
            if x * x + y * y <= r * r {
                break (x, y);
            }
        };

        let half1 = config.link1_length * 0.5;
        let half2 = config.link2_length * 0.5;

        // Density from mass / capsule-volume so each body has a valid inertia
        // tensor (using `additional_mass` instead would leave angular inertia zero).
        let capsule_volume = |half_len: f32, radius: f32| {
            std::f32::consts::PI * radius.powi(2) * (2.0 * half_len + (4.0 / 3.0) * radius)
        };
        let link1_density =
            config.link_mass / capsule_volume(half1, config.link_radius).max(f32::EPSILON);
        let link2_density =
            config.link_mass / capsule_volume(half2, config.link_radius).max(f32::EPSILON);

        // Root anchor — fixed body at the world origin serves as the shoulder pivot.
        let root =
            world.add_body(RigidBodyBuilder::fixed().translation(Vector::new(0.0, 0.0, 0.0)));

        // link1 position: body origin sits at the capsule midpoint, i.e.
        // `$\text{shoulder} + \text{link1\_rotation} \cdot (\text{half1}, 0, 0)$` in world frame.
        let c1 = theta1_init.cos();
        let s1 = theta1_init.sin();
        let link1_pos = Vector::new(half1 * c1, half1 * s1, 0.0);
        let link1_builder = RigidBodyBuilder::dynamic()
            .translation(link1_pos)
            .rotation(Vector::new(0.0, 0.0, theta1_init))
            .angvel(Vector::new(0.0, 0.0, theta1_dot_init))
            .enabled_translations(true, true, false)
            .enabled_rotations(false, false, true);
        let link1 = world.add_body(link1_builder);
        world.add_collider(
            ColliderBuilder::capsule_x(half1, config.link_radius).density(link1_density),
            link1,
        );

        // Shoulder revolute joint (impulse), axis = world-z. Disable
        // jointed-neighbour contacts: root and link1's inner cap overlap at the
        // shoulder anchor (MuJoCo parent–child filter parity, ADR 0041).
        let z_axis: Vector = Vector::new(0.0, 0.0, 1.0);
        let shoulder_joint = RevoluteJointBuilder::new(z_axis)
            .local_anchor1(Vector::new(0.0, 0.0, 0.0))
            .local_anchor2(Vector::new(-half1, 0.0, 0.0))
            .contacts_enabled(false)
            .build();
        let shoulder = world.add_impulse_joint(root, link1, shoulder_joint);

        // link2: absolute orientation is `$\theta_1 + \theta_2$` (`$\theta_2$` is the relative
        // elbow angle). Elbow world position
        // `$= \text{link1\_body} + \text{link1\_rot} \cdot (\text{half1}, 0, 0)$`.
        let theta2_abs = theta1_init + theta2_init;
        let c12 = theta2_abs.cos();
        let s12 = theta2_abs.sin();
        let elbow_world = Vector::new(2.0 * half1 * c1, 2.0 * half1 * s1, 0.0);
        let link2_pos = Vector::new(
            elbow_world.x + half2 * c12,
            elbow_world.y + half2 * s12,
            0.0,
        );
        let link2_builder = RigidBodyBuilder::dynamic()
            .translation(link2_pos)
            .rotation(Vector::new(0.0, 0.0, theta2_abs))
            .angvel(Vector::new(0.0, 0.0, theta1_dot_init + theta2_dot_init))
            .enabled_translations(true, true, false)
            .enabled_rotations(false, false, true);
        let link2 = world.add_body(link2_builder);
        world.add_collider(
            ColliderBuilder::capsule_x(half2, config.link_radius).density(link2_density),
            link2,
        );

        // Elbow revolute joint (impulse), axis = world-z. Disable
        // jointed-neighbour contacts: link1's outer cap and link2's inner cap
        // overlap at the elbow anchor (MuJoCo parent–child filter parity, ADR 0041).
        let elbow_joint = RevoluteJointBuilder::new(z_axis)
            .local_anchor1(Vector::new(half1, 0.0, 0.0))
            .local_anchor2(Vector::new(-half2, 0.0, 0.0))
            .contacts_enabled(false)
            .build();
        let elbow = world.add_impulse_joint(link1, link2, elbow_joint);

        // Target body — fixed, small ball at the sampled position.
        let target =
            world.add_body(RigidBodyBuilder::fixed().translation(Vector::new(tx, ty, 0.0)));
        world.add_collider(ColliderBuilder::ball(0.01), target);

        let state = ReacherState {
            link1,
            link2,
            target,
            shoulder,
            elbow,
            target_xy: [tx, ty],
            last_obs: ReacherObservation::default(),
        };
        (world, state)
    }

    fn extract_observation(&self) -> ReacherObservation {
        let p1 = Rapier3DBackend::get_pose(&self.world, self.state.link1);
        let p2 = Rapier3DBackend::get_pose(&self.world, self.state.link2);
        let v1 = Rapier3DBackend::get_vel(&self.world, self.state.link1);
        let v2 = Rapier3DBackend::get_vel(&self.world, self.state.link2);

        // Pure rotation about world-z `$\Rightarrow$` quaternion
        // `$= (\cos(\theta/2), 0, 0, \sin(\theta/2))$` in [w, x, y, z] order.
        // `$\theta = 2\,\mathrm{atan2}(q_z, q_w)$`.
        let [w1, _, _, z1] = p1.orientation;
        let [w2, _, _, z2] = p2.orientation;
        let theta1 = wrap_to_pi(2.0 * z1.atan2(w1));
        let theta2_world = wrap_to_pi(2.0 * z2.atan2(w2));
        let theta2 = wrap_to_pi(theta2_world - theta1); // relative elbow angle

        // Fingertip in world frame: link2 body origin is the capsule midpoint;
        // the tip sits at body-local (+half2, 0, 0).
        let half2 = self.config.link2_length * 0.5;
        let fx = p2.position[0] + half2 * theta2_world.cos();
        let fy = p2.position[1] + half2 * theta2_world.sin();

        let [tx, ty] = self.state.target_xy;
        ReacherObservation([
            theta1.cos(),
            theta2.cos(),
            theta1.sin(),
            theta2.sin(),
            tx,
            ty,
            v1.angular[2],
            v2.angular[2] - v1.angular[2],
            fx - tx,
            fy - ty,
        ])
    }

    /// `action` clipped to `config.action_clip`. The torques and the control
    /// cost are both computed from this one value.
    fn clipped(&self, action: ReacherAction) -> [f32; 2] {
        let (lo, hi): (f32, f32) = self.config.action_clip.into();
        [action.0[0].clamp(lo, hi), action.0[1].clamp(lo, hi)]
    }
}

impl Reacher {
    /// Emission model: reads the 10-element observation directly from the
    /// physics world through the state's body handles and cached target; the
    /// world is the source of truth.
    fn observe(&self) -> ReacherObservation {
        self.extract_observation()
    }
}

impl Default for Reacher {
    fn default() -> Self {
        Self::with_config(ReacherConfig::default()).expect("default config must validate")
    }
}

impl Environment for Reacher {
    type ObservationType = ReacherObservation;
    type ActionType = ReacherAction;

    /// Reset the environment to a freshly sampled initial state.
    ///
    /// Reset noise and the target position are drawn from the environment's persistent RNG. The
    /// stream **advances** across resets, so successive episodes see independent initial states and
    /// targets. For deterministic replay of a specific initial state, use
    /// [`Reacher::reset_with_seed`]. The returned snapshot has reward `0.0` and
    /// `EpisodeStatus::Running`; both reward-component metadata keys are set to `0.0` to satisfy
    /// the invariant that `$\sum$` components = total reward.
    ///
    /// The step counter and the episode guard are cleared, so a truncated
    /// environment becomes steppable again.
    ///
    /// # Errors
    ///
    /// This implementation never returns `Err`; the signature is required by
    /// the `Environment` trait.
    fn reset(&mut self) -> Result<Snapshot<ReacherObservation>, EnvironmentError> {
        // The rebuild below is infallible, so there is no partial-reset window
        // in which clearing the guard would re-open an episode over a world
        // that never returned to its initial state (ADR 0044 §6).
        self.guard.reset();
        let (world, mut state) = Self::build_world(&self.config, &mut self.rng);
        self.world = world;
        state.last_obs = ReacherObservation::default();
        self.state = state;
        self.steps = 0;

        let obs = self.observe();
        self.state.last_obs = obs;
        // Zero-reward initial snapshot; emit both reward components at 0.0 so the
        // `$\sum$`-components = reward invariant holds at step 0 (no action taken).
        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_REWARD_DISTANCE, 0.0)
            .with(METADATA_KEY_REWARD_CONTROL, 0.0);
        Ok(Snapshot::running(obs, ScalarReward(0.0)).with_metadata(meta))
    }

    /// Advance the simulation by one environment timestep (`dt * frame_skip`).
    ///
    /// The action is clipped to `config.action_clip` before the gear ratio is
    /// applied. The snapshot metadata carries the two reward components under
    /// [`METADATA_KEY_REWARD_DISTANCE`] and [`METADATA_KEY_REWARD_CONTROL`].
    ///
    /// Reacher has no health condition: the status is `Truncated` once
    /// `steps` reaches `config.max_steps`. A step that diverges is
    /// `Terminated` (ADR 0106): an element of the observation or a reward
    /// term is non-finite. Its reward and both components are `0.0`, and the
    /// observation is returned as read.
    ///
    /// # Errors
    ///
    /// - [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already
    ///   ended (`steps` reached `config.max_steps`, so the last snapshot was
    ///   `Truncated`, or a step diverged); call [`reset`](Environment::reset) first. Checked before
    ///   the action itself, so a post-terminal call is diagnosed as the
    ///   call-sequence bug it is even when the replayed action is malformed.
    /// - [`EnvironmentError::InvalidAction`] if either action element is
    ///   non-finite (`NaN` or `$\pm\infty$`).
    ///
    /// # Panics
    ///
    /// Panics if a body handle the environment holds names no body in its
    /// world. No public call reaches that state: it takes a programming
    /// error in this crate (ADR 0109).
    ///
    /// Panics too if `shoulder` or `elbow` names no revolute joint: the
    /// environment builds both, so `apply_joint_torque` refusing one is the
    /// same kind of error.
    fn step(
        &mut self,
        action: ReacherAction,
    ) -> Result<Snapshot<ReacherObservation>, EnvironmentError> {
        // Guard first — ahead of the action check, the torque application and
        // the physics substeps. Whether the episode is over is a call-sequence
        // fact independent of the action's validity, and a rejected step must
        // leave the world, `steps` and the cached observation exactly as the
        // terminal step left them.
        self.guard.check()?;

        if !action.0.iter().copied().all(f32::is_finite) {
            return Err(EnvironmentError::InvalidAction(format!(
                "Reacher action must be finite, got {:?}",
                action.0
            )));
        }

        // Re-apply the constant joint torques before every substep so they are
        // held across the frame skip and cannot accumulate (ADR 0037). Handles
        // are `Copy` and `torques` is precomputed, so the closure borrows only
        // the world — not `self`.
        //
        // Drive the two revolute (impulse) joints through the backend seam instead of hand-rolling
        // body torques. For an `Impulse` joint, `$\text{apply\_joint\_torque}(j, \tau)$` applies
        // `$+\tau\hat{a}$` to body2 and `$-\tau\hat{a}$` to body1 about the joint's world hinge
        // axis `$\hat{a}$` (here `+Z`, since both joints are built with a `+Z` axis and every
        // dynamic link rotates only about `Z`, so `$\hat{a}$` stays `+Z`). This reproduces the
        // previous manual torques *exactly* by construction:
        //   * Shoulder (root→link1): body1 = root is FIXED, so its `$-\tau[0]$`
        //     reaction is inert; link1 receives `$+\tau[0]$`.
        //   * Elbow (link1→link2): link1 receives the `$-\tau[1]$` reaction and link2
        //     receives `$+\tau[1]$`.
        // Net per body: `$\text{link1} = \tau[0] - \tau[1]$`, `$\text{link2} = \tau[1]$` —
        // identical to the old `add_torque` code, modulo floating-point summation order (link1's
        // two reaction adds vs one fused subtraction). Positive action `$\Rightarrow$` `+Z` torque
        // `$\Rightarrow$` counterclockwise, unchanged. The env owns and constructed both joints as
        // `+Z` revolute impulse joints, so a non-revolute/stale-handle error would be a programming
        // error (docs/rules.md §4) — hence `expect`.
        // The torques are *applied* inside the `step_actuated` closure so they
        // are re-applied fresh each substep (ADR 0037 force-lifetime contract).
        let clipped = self.clipped(action);
        let torques = self.config.gear.apply(&clipped);
        let shoulder: Rapier3DJointHandle = self.state.shoulder.into();
        let elbow: Rapier3DJointHandle = self.state.elbow.into();
        self.world.step_actuated(|w| {
            Rapier3DBackend::apply_joint_torque(w, shoulder, torques[0])
                .expect("reacher shoulder is a revolute impulse joint");
            Rapier3DBackend::apply_joint_torque(w, elbow, torques[1])
                .expect("reacher elbow is a revolute impulse joint");
        });
        self.steps += 1;

        let obs = self.observe();
        self.state.last_obs = obs;

        let [dx, dy] = obs.finger_minus_target_xy();
        let reward_distance: f32 = -(dx * dx + dy * dy).sqrt();
        // The cost is of the clipped action, the one the torques came from, so
        // an out-of-range input cannot inflate it.
        let reward_control: f32 = -ctrl_cost(self.config.ctrl_cost_weight, &clipped);

        // A diverged step (a non-finite observation or reward term) earns
        // nothing and ends the episode, though Reacher has no health
        // condition (ADR 0106).
        let diverged =
            !(obs.is_finite() && reward_distance.is_finite() && reward_control.is_finite());
        let (reward_distance, reward_control) = if diverged {
            (0.0, 0.0)
        } else {
            (reward_distance, reward_control)
        };
        let total = reward_distance + reward_control;
        let status =
            TerminationMode::Never.status(diverged, true, self.steps, self.config.max_steps);

        let meta = SnapshotMetadata::new()
            .with(METADATA_KEY_REWARD_DISTANCE, reward_distance)
            .with(METADATA_KEY_REWARD_CONTROL, reward_control);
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

    fn cfg(seed: u64) -> ReacherConfig {
        ReacherConfig {
            seed,
            ..Default::default()
        }
    }

    // ── post-terminal step guard (ADR 0044) ──────────────────────
    //
    // Before this guard, `step` only checked `action.0.iter().all(f32::is_finite)`
    // — nothing rejected a call made after the episode had already ended. Since
    // `steps >= max_steps` keeps holding past the cap, an unguarded post-terminal
    // step kept integrating the Rapier physics sim for another `dt * frame_skip`,
    // so the observation drifted further with every extra call instead of
    // staying pinned at the terminal state. The fix: `self.guard.check()?` runs
    // first in `step`, ahead of the action-finiteness check and the physics
    // substeps (see `step`'s doc comment); `self.guard.record(status)` is called
    // on the single snapshot-producing return path; and `reset` clears the guard
    // (ADR 0044 §6) so a truncated episode becomes steppable again.
    //
    // Reacher has NO `Terminated` path: the arm has neither a goal nor a
    // failure predicate, and `step` only ever emits `Running` or `Truncated`.
    // Truncation at `steps >= max_steps` is therefore the only ending, and the
    // guard tests drive to it with a deliberately tiny `max_steps` (the default
    // is 50 physics steps, which is slow to burn through repeatedly). The tests
    // below combine the shared conformance check
    // (`crate::episode::assert_rejects_post_terminal_step`) with Reacher-specific
    // regressions pinning exactly what an unguarded step would have mutated.

    /// Step budget for the guard tests.
    const GUARD_MAX_STEPS: usize = 3;

    /// A legal no-op action: both elements are finite, which is the only
    /// admission test `step` applies, so any rejection of it is on
    /// call-sequence grounds alone.
    fn idle() -> ReacherAction {
        ReacherAction::new(0.0, 0.0)
    }

    /// Environment whose episodes truncate after [`GUARD_MAX_STEPS`] steps.
    fn truncating_env() -> Reacher {
        Reacher::with_config(ReacherConfig {
            seed: 7,
            reset_noise_scale: 0.0,
            max_steps: GUARD_MAX_STEPS,
            ..Default::default()
        })
        .expect("valid config")
    }

    /// Idles until the step budget runs out and returns the truncated snapshot.
    fn drive_to_truncation(env: &mut Reacher) -> Snapshot<ReacherObservation> {
        env.reset().expect("reset must succeed");
        let mut snap = env.step(idle()).expect("first step must succeed");
        while !snap.status.is_done() {
            snap = env
                .step(idle())
                .expect("step must succeed while the episode is running");
        }
        snap
    }

    /// `Reacher` satisfies the shared post-terminal conformance check: once the
    /// step budget is exhausted, a further `step()` with a *legal* action fails
    /// with `StepAfterEpisodeEnd` carrying the status that ended the episode.
    #[test]
    fn rejects_post_terminal_step() {
        let mut env = truncating_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_truncation, idle());
    }

    /// Regression for what the guard removes: past `max_steps` the truncation
    /// predicate keeps holding, so an unguarded post-terminal step would
    /// integrate the arm for another frame, tick `steps` past the caller's
    /// budget and re-emit `Truncated` with a fresh reward. A rejected step must
    /// mutate nothing — the step counter, the cached observation and the guard
    /// must be exactly as the terminal step left them.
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
            .step(ReacherAction::new(f32::NAN, 0.0))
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
        assert!(ReacherAction::new(0.0, 0.0).is_valid());
        assert!(ReacherAction::new(1.0, -1.0).is_valid());
        assert!(!ReacherAction::new(1.5, 0.0).is_valid());
        assert!(!ReacherAction::new(f32::NAN, 0.0).is_valid());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(ReacherObservation::SHAPE, [10]);
    }

    /// A **narrowed** `action_clip` must still accept a boundary action of the
    /// static [`BoundedAction`] space, and must saturate it at the narrower
    /// limit.
    ///
    /// This is the direction that matters for ADR 0053 §3's argument that
    /// `low()`/`high()` may be `&'static` even though `action_clip` is a
    /// runtime field. `step` gates only on finiteness — it never consults
    /// `is_valid()` or `action_clip` for admission — and `ReacherConfig::validate`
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
        fn cfg_with(action_clip: rlevo_core::bounds::Bounds) -> ReacherConfig {
            ReacherConfig {
                seed: 11,
                reset_noise_scale: 0.0,
                action_clip,
                ..Default::default()
            }
        }
        fn rollout(config: ReacherConfig, action: ReacherAction) -> [f32; 10] {
            let mut env = Reacher::with_config(config).expect("valid config");
            env.reset().expect("reset");
            env.step(action)
                .expect("a boundary action of the static space must be accepted")
                .observation
                .0
        }

        let narrow = rlevo_core::bounds::Bounds::new(-0.5, 0.5);

        // The static space's corner, under the narrowed clip.
        let at_boundary = rollout(cfg_with(narrow), ReacherAction::new(-1.0, 1.0));
        // The same command already saturated by hand.
        let hand_saturated = rollout(cfg_with(narrow), ReacherAction::new(-0.5, 0.5));
        // The same corner under the default (wider) clip.
        let unclipped = rollout(
            cfg_with(ReacherConfig::default().action_clip),
            ReacherAction::new(-1.0, 1.0),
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
        let mut env = Reacher::with_config(cfg(7)).expect("valid config");
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
        assert!(snap.observation.is_finite());
    }

    #[test]
    fn reward_decomposition_sums_to_total() {
        let mut env = Reacher::with_config(cfg(1)).expect("valid config");
        env.reset().unwrap();
        for i in 0..20 {
            let a = ReacherAction::new(0.3 * (i as f32).sin(), -0.2);
            let snap = env.step(a).unwrap();
            let meta = snap.metadata.as_ref().unwrap();
            let sum: f32 = meta.components.values().sum();
            assert!(
                (sum - snap.reward.0).abs() < 1e-5,
                "Σ components ({sum}) must equal reward ({}) at step {i}",
                snap.reward.0
            );
        }
    }

    #[test]
    fn ctrl_cost_scales_quadratically() {
        let a = [0.3f32, -0.5];
        let a2 = [0.6f32, -1.0];
        let c1 = ctrl_cost(0.1, &a);
        let c2 = ctrl_cost(0.1, &a2);
        assert!((c2 - 4.0 * c1).abs() < 1e-5);
    }

    #[test]
    fn determinism_across_reset() {
        let rollout = |actions: &[[f32; 2]]| {
            let mut env = Reacher::with_config(cfg(123)).expect("valid config");
            env.reset().unwrap();
            let mut last = ReacherObservation::default();
            for a in actions {
                if let Ok(snap) = env.step(ReacherAction(*a)) {
                    last = snap.observation;
                }
            }
            last
        };
        let actions = [[0.1, -0.2], [0.5, 0.3], [-0.4, 0.2], [0.0, 0.0]];
        assert_eq!(rollout(&actions), rollout(&actions));
    }

    #[test]
    fn init_noise_bounded() {
        for seed in 0..50 {
            let env = Reacher::with_config(cfg(seed)).expect("valid config");
            let obs = env.state.last_obs;
            assert!(obs.is_finite(), "seed {seed} produced non-finite obs");
            let theta1 = obs.theta1_sin().atan2(obs.theta1_cos());
            let theta2 = obs.theta2_sin().atan2(obs.theta2_cos());
            // Reset noise is `$\pm 0.1$`; allow small float slack.
            assert!(
                theta1.abs() <= 0.1 + 1e-5,
                "seed {seed}: |θ1|={} > 0.1",
                theta1.abs()
            );
            assert!(
                theta2.abs() <= 0.1 + 1e-5,
                "seed {seed}: |θ2|={} > 0.1",
                theta2.abs()
            );
        }
    }

    #[test]
    fn truncates_at_max_steps() {
        let mut env = Reacher::with_config(ReacherConfig {
            max_steps: 5,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();
        let mut status = EpisodeStatus::Running;
        for _ in 0..5 {
            let snap = env.step(ReacherAction::new(0.0, 0.0)).unwrap();
            status = snap.status;
        }
        assert_eq!(status, EpisodeStatus::Truncated);
    }

    #[test]
    fn invalid_action_is_error() {
        let mut env = Reacher::with_config(ReacherConfig::default()).expect("valid config");
        env.reset().unwrap();
        let bad = ReacherAction::new(f32::NAN, 0.0);
        assert!(env.step(bad).is_err());
    }

    #[test]
    fn obs_is_finite_after_rollout() {
        let mut env = Reacher::with_config(cfg(42)).expect("valid config");
        env.reset().unwrap();
        for i in 0..50 {
            let a = ReacherAction::new(0.5 * (i as f32 * 0.3).sin(), 0.5 * (i as f32 * 0.4).cos());
            let snap = env.step(a).unwrap();
            assert!(snap.observation.is_finite(), "non-finite obs at step {i}");
            if snap.status.is_done() {
                break;
            }
        }
    }

    #[test]
    fn obs_layout_matches_spec() {
        let mut env = Reacher::with_config(cfg(3)).expect("valid config");
        env.reset().unwrap();
        let snap = env.step(ReacherAction::new(0.2, -0.1)).unwrap();
        let obs = snap.observation.0;
        // `$\cos^2 + \sin^2 \approx 1$` for each joint
        assert!((obs[0].powi(2) + obs[2].powi(2) - 1.0).abs() < 1e-4);
        assert!((obs[1].powi(2) + obs[3].powi(2) - 1.0).abs() < 1e-4);
        // target_x/y == state cache
        assert!((obs[4] - env.state.target_xy[0]).abs() < 1e-6);
        assert!((obs[5] - env.state.target_xy[1]).abs() < 1e-6);
    }

    #[test]
    fn target_within_disk_on_reset() {
        for seed in 0..200 {
            let env = Reacher::with_config(cfg(seed)).expect("valid config");
            let [tx, ty] = env.state.target_xy;
            let r2 = tx * tx + ty * ty;
            assert!(
                r2 <= env.config.target_disk_radius.powi(2) + 1e-6,
                "seed {seed}: target ({tx}, {ty}) outside disk radius {}",
                env.config.target_disk_radius
            );
        }
    }

    #[test]
    fn finger_minus_target_matches_positions() {
        let mut env = Reacher::with_config(cfg(5)).expect("valid config");
        env.reset().unwrap();
        let snap = env.step(ReacherAction::new(0.1, -0.1)).unwrap();
        let obs = snap.observation;

        // Re-derive fingertip from link2's pose and the half-length offset.
        let p2 = Rapier3DBackend::get_pose(&env.world, env.state.link2);
        let theta2_world = wrap_to_pi(2.0 * p2.orientation[3].atan2(p2.orientation[0]));
        let half2 = env.config.link2_length * 0.5;
        let fx = p2.position[0] + half2 * theta2_world.cos();
        let fy = p2.position[1] + half2 * theta2_world.sin();
        let [tx, ty] = env.state.target_xy;

        let [dx, dy] = obs.finger_minus_target_xy();
        assert!(
            (dx - (fx - tx)).abs() < 1e-5,
            "dx mismatch: obs {dx} vs computed {}",
            fx - tx
        );
        assert!(
            (dy - (fy - ty)).abs() < 1e-5,
            "dy mismatch: obs {dy} vs computed {}",
            fy - ty
        );
    }

    #[test]
    fn reward_distance_is_nonpositive() {
        let mut env = Reacher::with_config(cfg(11)).expect("valid config");
        env.reset().unwrap();
        for i in 0..50 {
            let a = ReacherAction::new(
                0.4 * (i as f32 * 0.17).sin(),
                -0.3 * (i as f32 * 0.23).cos(),
            );
            let snap = env.step(a).unwrap();
            let d = snap.metadata.as_ref().unwrap().components[METADATA_KEY_REWARD_DISTANCE];
            assert!(d <= 0.0, "reward_distance must be ≤ 0, got {d} at step {i}");
        }
    }

    #[test]
    fn reward_control_is_nonpositive() {
        let mut env = Reacher::with_config(cfg(13)).expect("valid config");
        env.reset().unwrap();
        for i in 0..50 {
            let a =
                ReacherAction::new(0.6 * (i as f32 * 0.31).cos(), 0.9 * (i as f32 * 0.11).sin());
            let snap = env.step(a).unwrap();
            let c = snap.metadata.as_ref().unwrap().components[METADATA_KEY_REWARD_CONTROL];
            assert!(c <= 0.0, "reward_control must be ≤ 0, got {c} at step {i}");
        }
    }

    #[test]
    fn constant_torque_does_not_accumulate() {
        // Regression test (ADR 0037): a constant actuator torque must live
        // exactly ONE integration step and must not accumulate across env steps.
        //
        // Rapier's vendored 0.32 doc comment claimed applied forces/torques are
        // auto-cleared each step; that claim is false (verified against Rapier's
        // actual source). Every env that steers via `add_force`/`add_torque` was
        // instead integrating a monotonically growing torque, a silent,
        // deterministic corruption of the control dynamics that the existing
        // tests couldn't catch because they only checked qualitative movement,
        // never whether the applied torque itself stayed bounded. `reacher`
        // wasn't in the original bug report's file list, but it shares the same
        // Rapier torque-application path as `swimmer` and was affected
        // identically, so it was fixed and re-tuned alongside the others. The
        // fix landed once, in the shared Rapier backend's `step_once` (which
        // now calls `reset_external_forces` after the pipeline step, see
        // below), paired with re-tuned per-env force/torque constants since
        // the old constants were implicitly tuned around the accumulation
        // bug.
        //
        // We assert the invariant *directly* rather than through emergent dynamics. The reacher is
        // a chaotic, numerically stiff double pendulum: its shoulder velocity `$\dot{\theta}_1$`
        // diverges across CPU architectures (aarch64 vs x86_64 libm/SIMD rounding), so any absolute
        // bound on `$\dot{\theta}_1$` is platform-dependent and was observed to hold locally yet
        // blow past a 1 000 `$\text{rad s}^{-1}$` cap on x86_64 CI (peak 175 local vs 2 659 CI).
        // Instead we read the actuated link's residual `user_torque` accumulator after the rollout:
        // the applied torque (`$\text{gear} \times \text{action}$`) and its running sum are plain
        // IEEE-754 adds, so this probe is bit-identical everywhere.
        //
        //   * With the fix, `step_once` calls `reset_external_forces` after the
        //     final substep, so the accumulator is ~0 (`< 1e-3`).
        //   * With the pre-fix bug the accumulator is never cleared and grows to
        //     `$\text{steps} \times \text{frame\_skip} \times \tau$` — here `$3 \times 2 \times 100 = 600\ \text{N}\cdot\text{m}$` — failing the
        //     bound. (Confirmed: reverting `reset_external_forces` leaves a
        //     residual of ~600.)
        //
        // `reset_noise_scale = 0.0` fixes the initial arm configuration so the
        // rollout is deterministic.
        const STEPS: usize = 3;
        const RESIDUAL_TOL: f32 = 1e-3;

        let mut env = Reacher::with_config(ReacherConfig {
            seed: 5,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();

        // Clipped action `$0.5 \times$` gear 200 `$\Rightarrow 100\ \text{N}\cdot\text{m}$`
        // shoulder torque per substep.
        let mut moved = false;
        for i in 0..STEPS {
            let snap = env.step(ReacherAction::new(0.5, 0.0)).unwrap();
            assert!(
                snap.observation.is_finite(),
                "obs must stay finite at step {i}"
            );
            moved |= snap.observation.theta1_dot().abs() > 0.0;
        }

        // link1 (shoulder) carries the actuated torque
        // `$\tau[0] - \tau[1] = 100\ \text{N}\cdot\text{m}$`; its residual accumulator must be
        // zeroed after `step`. `user_torque` returns a glam `Vec3`, so magnitude is `.length()`.
        let residual: f32 = env.world.body(env.state.link1).user_torque().length();

        assert!(
            residual < RESIDUAL_TOL,
            "applied torque must be cleared after each step (ADR 0037); residual \
             |τ| = {residual} N·m (the accumulation bug leaves ~600)"
        );
        assert!(
            moved,
            "constant torque should have moved the shoulder at least once"
        );
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (default reset noise > 0),
        // so back-to-back resets must sample independent initial states.
        let mut env = Reacher::with_config(cfg(7)).expect("valid config");
        let first = env.reset().unwrap().observation.0;
        let second = env.reset().unwrap().observation.0;
        assert_ne!(
            first, second,
            "successive resets must draw independent initial states"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = Reacher::with_config(cfg(7)).expect("valid config");
        let a = env.reset_with_seed(999).unwrap().observation.0;
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation.0;
        assert_eq!(
            a, b,
            "reset_with_seed must reproduce the same initial state"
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

    /// Reacher has no health condition, and a step that diverges ends the
    /// episode all the same: `Terminated`, with a finite reward of `0.0`, both
    /// components `0.0`, and the observation returned as it was read.
    #[test]
    fn test_diverged_step_terminates_with_zero_reward() {
        let mut env = Reacher::with_config(ReacherConfig {
            gear: Gear::new([DIVERGING_GEAR; 2]),
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .unwrap();
        env.reset().unwrap();

        let snap = env.step(ReacherAction([1.0, -1.0])).unwrap();
        assert!(
            !snap.observation.is_finite(),
            "the gear must diverge the step, got {:?}",
            snap.observation
        );
        assert_eq!(snap.status, EpisodeStatus::Terminated);
        assert_eq!(snap.reward.0, 0.0);
        let components = &snap.metadata.as_ref().unwrap().components;
        assert!(components.values().all(|v| *v == 0.0), "{components:?}");
        assert_refused_as_terminated(env.step(ReacherAction([0.0, 0.0])));
    }

    // ── the control cost ─────────────────────────────────────────────────────

    /// Gymnasium's `Reacher-v5` weighs the control cost by 1
    /// (`reward_control_weight`), so a unit-norm action costs exactly 1.
    #[test]
    fn test_step_control_cost_uses_the_gymnasium_weight_by_default() {
        assert_eq!(
            ReacherConfig::default().ctrl_cost_weight,
            1.0,
            "the default weight is Gymnasium's reward_control_weight"
        );
        let mut env = Reacher::with_config(cfg(3)).expect("valid config");
        env.reset().unwrap();
        let snap = env.step(ReacherAction::new(0.6, -0.8)).unwrap();
        let control = snap.metadata.as_ref().unwrap().components[METADATA_KEY_REWARD_CONTROL];
        assert!(
            (control + 1.0).abs() < 1e-6,
            "0.6^2 + 0.8^2 = 1 at weight 1, got {control}"
        );
    }

    /// The cost is of the action the torques came from: an input outside
    /// `action_clip` is charged as the clipped action is.
    #[test]
    fn test_step_control_cost_charges_the_clipped_action() {
        let control_of = |action: ReacherAction| {
            let mut env = Reacher::with_config(cfg(3)).expect("valid config");
            env.reset().unwrap();
            let snap = env.step(action).unwrap();
            snap.metadata.as_ref().unwrap().components[METADATA_KEY_REWARD_CONTROL]
        };
        let outside = control_of(ReacherAction::new(3.0, -4.0));
        assert_eq!(
            outside,
            control_of(ReacherAction::new(1.0, -1.0)),
            "an out-of-range action costs what its clipped form costs"
        );
        assert!(
            (outside + 2.0).abs() < 1e-6,
            "1^2 + 1^2 = 2 at weight 1, got {outside}"
        );
    }

    // ── a handle that names nothing (ADR 0109) ───────────────────────────────

    /// With any one body handle naming nothing, `step` panics and names the
    /// invariant. It once read a body at the origin, at rest, and went on.
    /// The target's handle is left out: a step reads the target's position
    /// from the state and never looks its body up.
    #[test]
    fn test_step_panics_on_a_body_handle_that_names_nothing() {
        use rapier3d::prelude::RigidBodyHandle;
        let cases = [
            ("link1", {
                let mut env = Reacher::default();
                env.reset().expect("reset");
                env.state.link1 = RigidBodyHandle::invalid();
                env
            }),
            ("link2", {
                let mut env = Reacher::default();
                env.reset().expect("reset");
                env.state.link2 = RigidBodyHandle::invalid();
                env
            }),
        ];
        for (handle, mut env) in cases {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = env.step(ReacherAction::new(0.1, 0.1));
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
