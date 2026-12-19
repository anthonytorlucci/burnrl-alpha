//! Physics state for the `BipedalWalker` environment.
//!
//! [`BipedalWalkerState`] holds all `Rapier2D` handles required to read body
//! kinematics and drive joints each step, plus cached contact flags and the
//! most recent observation. The observation's 24-element layout is on
//! [`BipedalWalkerObservation`].

use rapier2d::dynamics::{ImpulseJointHandle, RigidBodyHandle};

use super::observation::BipedalWalkerObservation;

/// Physics state for `BipedalWalker`.
///
/// Stores rapier2d handles for all bodies and joints, plus cached
/// contact flags.
///
/// # Handle-lifetime caveat
///
/// Every handle field is an *arena index* into the [`RapierWorld`] owned by the
/// enclosing `BipedalWalker` environment — not an owned value capturing state at
/// time *t*. A handle is a reference into a mutable world, not a value at time
/// *t*, so storing only handles here is a Markov-property violation: the actual
/// degrees of freedom (hull pose + twist, per-joint angle/speed, the two
/// leg-contact flags) live *behind* these handles in that world rather than as
/// fields on this struct. The lidar portion of the observation is produced on
/// demand by the environment's emission model reading
/// the world (raycasting against the live physics geometry) — it is a
/// world-projection, not stored state, and is not part of this violation. The
/// most recent observation is retained in `last_obs` purely so
/// `is_valid()` can detect physics divergence (a non-finite
/// pose/velocity/lidar ray) without re-querying the world — the same role it
/// plays on the locomotion states.
///
/// Consequently a [`Clone`] of this state is a **non-portable view**: the cloned
/// handles are only meaningful alongside the exact world they were taken from and
/// **dangle** once the environment calls `reset()` and rebuilds that world. This
/// is a deliberate, contained state model (ADR 0039 Scope A: encapsulation +
/// `is_valid()`).
///
/// # Deferred: owned Markov DOFs (ADR 0039)
///
/// The canonical 24-dim Gymnasium observation is hull pose + twist, the four
/// `(angle, speed)` joint pairs, and the two leg-contact flags (14 body scalars
/// in all) plus 10 lidar rays. The 14 body scalars are genuinely state-like and
/// are the target for relocation onto this struct as owned fields; the 10 lidar
/// values stay a per-step world-projection recomputed by the
/// environment's emission model and are not meant to live on the
/// state. Landing that refactor means no [`RigidBodyHandle`] or
/// [`ImpulseJointHandle`] field on the exported state — the handles move to
/// the env's "core" struct — and `is_valid()` checking DOF
/// finiteness/ranges directly instead of handle validity. Until then,
/// `is_valid()` keeps its existing `last_obs.is_finite()`
/// check unchanged, so there is no interim finiteness gap.
///
/// [`RapierWorld`]: crate::box2d::physics::RapierWorld
#[derive(Debug, Clone)]
pub struct BipedalWalkerState {
    /// Hull (torso) rigid body.
    pub(crate) hull_handle: RigidBodyHandle,
    /// Upper leg 1 (thigh).
    pub(crate) leg1_upper_handle: RigidBodyHandle,
    /// Lower leg 1 (shin).
    pub(crate) leg1_lower_handle: RigidBodyHandle,
    /// Upper leg 2 (thigh).
    pub(crate) leg2_upper_handle: RigidBodyHandle,
    /// Lower leg 2 (shin).
    pub(crate) leg2_lower_handle: RigidBodyHandle,
    /// Hip 1 revolute joint (hull ↔ upper leg 1).
    pub(crate) hip1_joint: ImpulseJointHandle,
    /// Knee 1 revolute joint (upper leg 1 ↔ lower leg 1).
    pub(crate) knee1_joint: ImpulseJointHandle,
    /// Hip 2 revolute joint (hull ↔ upper leg 2).
    pub(crate) hip2_joint: ImpulseJointHandle,
    /// Knee 2 revolute joint (upper leg 2 ↔ lower leg 2).
    pub(crate) knee2_joint: ImpulseJointHandle,
    /// Whether leg 1 is in contact with the ground.
    ///
    /// This flag and `leg2_contact` are where the contacts are kept. The
    /// environment sets them from the world after each physics step, and
    /// the observation's two contact slots are written from them. The
    /// observation's copy is the reference environment's layout and not a
    /// second source, so the flags are not redundant with it.
    pub(crate) leg1_contact: bool,
    /// Whether leg 2 is in contact with the ground. See `leg1_contact`.
    pub(crate) leg2_contact: bool,
    /// Most recent observation, updated after every `step()` and `reset()`.
    ///
    /// Read by `is_valid` to detect physics divergence (a non-finite
    /// pose/velocity/lidar ray) without an extra world query. The observation is
    /// produced by the environment's emission model
    /// (ADR 0047); this field only mirrors the last one so the state can validate
    /// its own finiteness, matching the locomotion states.
    pub(crate) last_obs: BipedalWalkerObservation,
}

impl BipedalWalkerState {
    /// Handle to the hull (torso) rigid body.
    #[must_use]
    pub fn hull_handle(&self) -> RigidBodyHandle {
        self.hull_handle
    }

    /// Handle to the upper leg 1 (thigh) rigid body.
    #[must_use]
    pub fn leg1_upper_handle(&self) -> RigidBodyHandle {
        self.leg1_upper_handle
    }

    /// Handle to the lower leg 1 (shin) rigid body.
    #[must_use]
    pub fn leg1_lower_handle(&self) -> RigidBodyHandle {
        self.leg1_lower_handle
    }

    /// Handle to the upper leg 2 (thigh) rigid body.
    #[must_use]
    pub fn leg2_upper_handle(&self) -> RigidBodyHandle {
        self.leg2_upper_handle
    }

    /// Handle to the lower leg 2 (shin) rigid body.
    #[must_use]
    pub fn leg2_lower_handle(&self) -> RigidBodyHandle {
        self.leg2_lower_handle
    }

    /// Handle to the hip 1 revolute joint (hull ↔ upper leg 1).
    #[must_use]
    pub fn hip1_joint(&self) -> ImpulseJointHandle {
        self.hip1_joint
    }

    /// Handle to the knee 1 revolute joint (upper leg 1 ↔ lower leg 1).
    #[must_use]
    pub fn knee1_joint(&self) -> ImpulseJointHandle {
        self.knee1_joint
    }

    /// Handle to the hip 2 revolute joint (hull ↔ upper leg 2).
    #[must_use]
    pub fn hip2_joint(&self) -> ImpulseJointHandle {
        self.hip2_joint
    }

    /// Handle to the knee 2 revolute joint (upper leg 2 ↔ lower leg 2).
    #[must_use]
    pub fn knee2_joint(&self) -> ImpulseJointHandle {
        self.knee2_joint
    }

    /// Whether leg 1 is in contact with the ground.
    #[must_use]
    pub fn leg1_contact(&self) -> bool {
        self.leg1_contact
    }

    /// Whether leg 2 is in contact with the ground.
    #[must_use]
    pub fn leg2_contact(&self) -> bool {
        self.leg2_contact
    }
}

impl BipedalWalkerState {
    /// Returns `true` when every handle is live and the last observation is
    /// finite.
    ///
    /// All five [`RigidBodyHandle`]s and all four [`ImpulseJointHandle`]s must
    /// differ from their `::invalid()` sentinels (they are `::invalid()`
    /// placeholders during the incremental world build); a `false` here signals a
    /// partially-assembled state. The final `last_obs.is_finite()`
    /// clause additionally catches physics divergence — an exploded pose,
    /// velocity, or lidar ray turning `NaN`/`inf` — mirroring the locomotion
    /// states. Either failure means the environment should be reset.
    pub(crate) fn is_valid(&self) -> bool {
        self.hull_handle != RigidBodyHandle::invalid()
            && self.leg1_upper_handle != RigidBodyHandle::invalid()
            && self.leg1_lower_handle != RigidBodyHandle::invalid()
            && self.leg2_upper_handle != RigidBodyHandle::invalid()
            && self.leg2_lower_handle != RigidBodyHandle::invalid()
            && self.hip1_joint != ImpulseJointHandle::invalid()
            && self.knee1_joint != ImpulseJointHandle::invalid()
            && self.hip2_joint != ImpulseJointHandle::invalid()
            && self.knee2_joint != ImpulseJointHandle::invalid()
            && self.last_obs.is_finite()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box2d::bipedal_walker::env::BipedalWalker;
    use rlevo_core::environment::Environment;

    /// Builds a valid, fully-assembled state by driving a real `reset()`.
    fn reset_state() -> BipedalWalkerState {
        let mut env = BipedalWalker::default();
        env.reset().expect("reset must succeed");
        env.state_for_test().clone()
    }

    #[test]
    fn is_valid_true_after_reset() {
        let state = reset_state();
        assert!(
            state.is_valid(),
            "a freshly-reset BipedalWalker state must be valid"
        );
    }

    #[test]
    fn is_valid_false_on_invalid_body_handle() {
        let mut state = reset_state();
        state.hull_handle = RigidBodyHandle::invalid();
        assert!(
            !state.is_valid(),
            "an invalid body handle must invalidate the state"
        );
    }

    #[test]
    fn is_valid_false_on_invalid_joint_handle() {
        let mut state = reset_state();
        state.hip1_joint = ImpulseJointHandle::invalid();
        assert!(
            !state.is_valid(),
            "an invalid joint handle must invalidate the state"
        );
    }

    #[test]
    fn is_valid_false_on_non_finite_obs() {
        let mut state = reset_state();
        // Simulate physics divergence: a NaN component in the cached observation.
        state.last_obs = BipedalWalkerObservation::new([f32::NAN; 24]);
        assert!(
            !state.is_valid(),
            "a non-finite cached observation must invalidate the state"
        );
    }

    /// Every slot of the cached observation is read, and each of the three
    /// non-finite values is refused in each: a check narrowed to some slots,
    /// or to `NaN` alone, fails here.
    #[test]
    fn is_valid_false_on_a_non_finite_value_in_any_slot() {
        let state = reset_state();
        let finite = state.last_obs.values;
        for slot in 0..finite.len() {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut values = finite;
                values[slot] = bad;
                let mut state = state.clone();
                state.last_obs = BipedalWalkerObservation::new(values);
                assert!(!state.is_valid(), "slot {slot} holding {bad}");
            }
            // The largest finite values are finite.
            for extreme in [f32::MAX, f32::MIN] {
                let mut values = finite;
                values[slot] = extreme;
                let mut state = state.clone();
                state.last_obs = BipedalWalkerObservation::new(values);
                assert!(state.is_valid(), "slot {slot} holding {extreme}");
            }
        }
    }

    /// Each of the nine handles is read: one left as the placeholder the
    /// build starts from makes the state invalid.
    #[test]
    fn is_valid_false_on_any_one_invalid_handle() {
        let bodies: [fn(&mut BipedalWalkerState) -> &mut RigidBodyHandle; 5] = [
            |s| &mut s.hull_handle,
            |s| &mut s.leg1_upper_handle,
            |s| &mut s.leg1_lower_handle,
            |s| &mut s.leg2_upper_handle,
            |s| &mut s.leg2_lower_handle,
        ];
        let joints: [fn(&mut BipedalWalkerState) -> &mut ImpulseJointHandle; 4] = [
            |s| &mut s.hip1_joint,
            |s| &mut s.knee1_joint,
            |s| &mut s.hip2_joint,
            |s| &mut s.knee2_joint,
        ];
        for (i, body) in bodies.iter().enumerate() {
            let mut state = reset_state();
            *body(&mut state) = RigidBodyHandle::invalid();
            assert!(!state.is_valid(), "body {i}");
        }
        for (i, joint) in joints.iter().enumerate() {
            let mut state = reset_state();
            *joint(&mut state) = ImpulseJointHandle::invalid();
            assert!(!state.is_valid(), "joint {i}");
        }
    }
}
