//! Observation type for the `BipedalWalker` environment.
//!
//! [`BipedalWalkerObservation`] is a 24-element `f32` vector produced after every `reset()` and
//! `step()`. The first 14 elements capture hull and joint kinematics; elements `[14..24]` contain
//! 10 lidar range readings, normalised to `[0, 1]` by `lidar_range`.
//!
//! The lidar rays are fixed in the world and do not turn with the hull. They
//! fan from straight down, through straight ahead, to straight up: ray `i`
//! points `$-90^\circ + 20^\circ i$` from the horizontal. The reference
//! environment's rays are fixed in the world too, over a narrower fan: from
//! straight down to about `$77^\circ$` forward of it, short of the
//! horizontal.

use rlevo_core::base::{HostRow, Observation};
use serde::{Deserialize, Serialize};

/// How many values an observation holds.
pub(crate) const LEN: usize = 24;
/// How many lidar rays an observation holds, in its last slots.
pub(crate) const LIDAR_RAYS: usize = 10;

/// Where each quantity sits in [`BipedalWalkerObservation::values`]. The
/// environment writes through these and the accessors read through them, so
/// the layout is stated once.
pub(crate) mod slot {
    use std::ops::Range;

    use super::{LEN, LIDAR_RAYS};

    pub(crate) const HULL_ANGLE: usize = 0;
    pub(crate) const HULL_ANGULAR_VELOCITY: usize = 1;
    pub(crate) const HULL_VELOCITY_X: usize = 2;
    pub(crate) const HULL_VELOCITY_Y: usize = 3;
    /// The angle of each joint, in the action's order: hip 1, knee 1, hip 2,
    /// knee 2. A joint's speed is in the slot after its angle.
    pub(crate) const JOINT_ANGLES: [usize; 4] = [4, 6, 9, 11];
    /// The contact flag of leg 1, then of leg 2.
    pub(crate) const LEG_CONTACTS: [usize; 2] = [8, 13];
    pub(crate) const LIDAR: Range<usize> = LEN - LIDAR_RAYS..LEN;
}

/// 24-dimensional observation for `BipedalWalker`.
///
/// Layout:
/// * `[0]`  hull angle (rad)
/// * `[1]`  hull angular velocity (rad/s)
/// * `[2]`  horizontal velocity (clipped to `[-1, 1]`)
/// * `[3]`  vertical velocity (clipped to `[-1, 1]`)
/// * `[4]`  hip1 joint angle
/// * `[5]`  hip1 joint speed
/// * `[6]`  knee1 joint angle
/// * `[7]`  knee1 joint speed
/// * `[8]`  leg1 ground contact (0 or 1)
/// * `[9]`  hip2 joint angle
/// * `[10]` hip2 joint speed
/// * `[11]` knee2 joint angle
/// * `[12]` knee2 joint speed
/// * `[13]` leg2 ground contact (0 or 1)
/// * `[14..24]` 10 lidar ray distances (normalised to `[0, 1]`)
///
/// The accessors read the same slots by name, so a reader need not count:
/// [`hull_angle`](Self::hull_angle), [`joint_angles`](Self::joint_angles),
/// [`leg_contacts`](Self::leg_contacts), [`lidar`](Self::lidar) and the
/// rest. `values` is the whole vector, in the order a network is fed it.
///
/// # Invariants
///
/// The type holds any 24 floats: `values` is public and [`new`](Self::new)
/// checks nothing. An observation is a value its holder owns. Changing one
/// changes nothing in the environment that returned it, which reads its own
/// world at every step.
///
/// Finiteness is what the environment promises and not what the type does.
/// Every observation `BipedalWalker` returns with a `Running` status is
/// finite. A step whose observation is not finite ends the episode
/// (ADR 0107), and that last observation is returned as it is:
/// [`is_finite`](Self::is_finite) tells the two apart.
///
/// # Examples
///
/// ```
/// use rlevo_core::base::Observation;
/// use rlevo_core::environment::Environment;
/// use rlevo_environments::box2d::bipedal_walker::{BipedalWalker, BipedalWalkerObservation};
///
/// assert_eq!(BipedalWalkerObservation::SHAPE, [24]);
///
/// let mut env = BipedalWalker::default();
/// let obs = env.reset().expect("default config").observation;
/// assert!(obs.is_finite());
/// assert_eq!(obs.lidar().len(), 10);
/// // The walker is built just above the ground, with neither foot on it.
/// assert_eq!(obs.leg_contacts(), [false, false]);
/// assert_eq!(obs.joint_angles()[0], obs.values[4]);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BipedalWalkerObservation {
    /// Raw 24-float observation vector.
    pub values: [f32; LEN],
}

impl BipedalWalkerObservation {
    /// Construct an observation from a pre-filled 24-element array.
    #[must_use]
    pub fn new(values: [f32; LEN]) -> Self {
        Self { values }
    }

    /// Returns `true` if every element is finite (not NaN or infinite).
    ///
    /// Used by tests and callers to assert a physics step did not diverge into
    /// NaN / infinite observations.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }

    /// The hull's angle, in radians: zero is level.
    #[must_use]
    pub fn hull_angle(&self) -> f32 {
        self.values[slot::HULL_ANGLE]
    }

    /// The hull's angular velocity, in radians per second.
    #[must_use]
    pub fn hull_angular_velocity(&self) -> f32 {
        self.values[slot::HULL_ANGULAR_VELOCITY]
    }

    /// The hull's velocity as `[x, y]`, each a tenth of the speed in world
    /// units per second and clipped to `[-1, 1]`.
    #[must_use]
    pub fn hull_velocity(&self) -> [f32; 2] {
        [
            self.values[slot::HULL_VELOCITY_X],
            self.values[slot::HULL_VELOCITY_Y],
        ]
    }

    /// The four joint angles in the action's order, `[hip1, knee1, hip2,
    /// knee2]`, in radians: the child segment's angle relative to its
    /// parent's.
    #[must_use]
    pub fn joint_angles(&self) -> [f32; 4] {
        slot::JOINT_ANGLES.map(|i| self.values[i])
    }

    /// The four joint speeds in the action's order, `[hip1, knee1, hip2,
    /// knee2]`, each as a fraction of the joint's full motor speed
    /// (`speed_hip` or `speed_knee`).
    #[must_use]
    pub fn joint_speeds(&self) -> [f32; 4] {
        slot::JOINT_ANGLES.map(|i| self.values[i + 1])
    }

    /// Whether each leg touches the ground: leg 1, then leg 2.
    #[must_use]
    pub fn leg_contacts(&self) -> [bool; 2] {
        slot::LEG_CONTACTS.map(|i| self.values[i] != 0.0)
    }

    /// The 10 lidar readings, from the ray pointing straight down to the
    /// one pointing straight up. A reading is the fraction of `lidar_range`
    /// the ray travelled, and `1.0` is a ray that met nothing.
    #[must_use]
    pub fn lidar(&self) -> &[f32] {
        &self.values[slot::LIDAR]
    }
}

impl Default for BipedalWalkerObservation {
    /// Returns a placeholder observation of a walker at rest with nothing in
    /// range: the kinematics and contact flags are zero and every lidar ray
    /// reads `1.0`, the value of a ray that meets nothing.
    ///
    /// It is not all zeros. A lidar reading of zero is an obstacle touching
    /// the hull on every ray, which is the opposite of an empty scene.
    fn default() -> Self {
        let mut values = [0.0; LEN];
        values[slot::LIDAR].fill(1.0);
        Self { values }
    }
}

impl Observation for BipedalWalkerObservation {
    const SHAPE: &'static [usize] = &[LEN];
}

impl HostRow for BipedalWalkerObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.values);
    }
}

#[cfg(test)]
mod tests {
    // The accessors move values without arithmetic, so what they return is
    // bit-exact; a tolerance would let a neighbouring slot pass.
    #![allow(clippy::float_cmp)]

    use super::*;

    /// An observation whose every value is its own index.
    fn indexed() -> BipedalWalkerObservation {
        let mut values = [0.0_f32; LEN];
        for (i, v) in (0_u8..).zip(&mut values) {
            *v = f32::from(i);
        }
        BipedalWalkerObservation::new(values)
    }

    #[test]
    fn test_shape() {
        assert_eq!(BipedalWalkerObservation::SHAPE, [24]);
        assert_eq!(LEN, 24);
        assert_eq!(LIDAR_RAYS, 10);
        assert_eq!(slot::LIDAR, 14..24);
    }

    /// Each accessor reads the slots the layout gives it.
    #[test]
    fn test_accessors_read_the_documented_slots() {
        let obs = indexed();
        assert_eq!(obs.hull_angle(), 0.0);
        assert_eq!(obs.hull_angular_velocity(), 1.0);
        assert_eq!(obs.hull_velocity(), [2.0, 3.0]);
        assert_eq!(obs.joint_angles(), [4.0, 6.0, 9.0, 11.0]);
        assert_eq!(obs.joint_speeds(), [5.0, 7.0, 10.0, 12.0]);
        assert_eq!(
            obs.lidar(),
            [14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
        );
    }

    /// The accessors cover the vector: every slot is read by one of them
    /// and none by two.
    #[test]
    fn test_accessors_read_every_slot_once() {
        let obs = indexed();
        let mut read = vec![obs.hull_angle(), obs.hull_angular_velocity()];
        read.extend(obs.hull_velocity());
        read.extend(obs.joint_angles());
        read.extend(obs.joint_speeds());
        read.extend(obs.lidar());
        // A contact is a flag, so its two slots are named and not read back.
        read.extend(slot::LEG_CONTACTS.map(|i| obs.values[i]));
        read.sort_by(f32::total_cmp);
        assert_eq!(read, indexed().values);
    }

    /// A contact is its own leg's slot, and any value but zero is contact.
    #[test]
    fn test_leg_contacts_read_each_legs_own_slot() {
        let mut values = [0.0; LEN];
        assert_eq!(
            BipedalWalkerObservation::new(values).leg_contacts(),
            [false, false]
        );
        values[8] = 1.0;
        assert_eq!(
            BipedalWalkerObservation::new(values).leg_contacts(),
            [true, false]
        );
        values[8] = 0.0;
        values[13] = 1.0;
        assert_eq!(
            BipedalWalkerObservation::new(values).leg_contacts(),
            [false, true]
        );
        // No other slot is a contact.
        let mut all_but = [1.0; LEN];
        all_but[8] = 0.0;
        all_but[13] = 0.0;
        assert_eq!(
            BipedalWalkerObservation::new(all_but).leg_contacts(),
            [false, false]
        );
    }

    /// One non-finite value in any slot makes the observation non-finite;
    /// the largest finite values do not.
    #[test]
    fn test_is_finite_refuses_a_non_finite_value_in_any_slot() {
        let finite = indexed();
        assert!(finite.is_finite());
        for slot in 0..LEN {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut obs = finite.clone();
                obs.values[slot] = bad;
                assert!(!obs.is_finite(), "slot {slot} holding {bad}");
            }
            for extreme in [f32::MAX, f32::MIN] {
                let mut obs = finite.clone();
                obs.values[slot] = extreme;
                assert!(obs.is_finite(), "slot {slot} holding {extreme}");
            }
        }
    }

    /// An observation survives a round trip through serde, in a text format
    /// and a binary one.
    #[test]
    fn test_observation_round_trips_through_serde() {
        let mut obs = indexed();
        // Values a decimal text format must not round.
        obs.values[0] = 0.1;
        obs.values[1] = -1.0e-7;
        obs.values[2] = f32::MAX;
        let json = serde_json::to_string(&obs).expect("serialize");
        let back: BipedalWalkerObservation = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, obs);

        let bytes =
            bincode::serde::encode_to_vec(&obs, bincode::config::standard()).expect("encode");
        let (back, read): (BipedalWalkerObservation, usize) =
            bincode::serde::decode_from_slice(&bytes, bincode::config::standard()).expect("decode");
        assert_eq!(back, obs);
        assert_eq!(read, bytes.len());
    }

    #[test]
    fn test_default_is_finite() {
        assert!(BipedalWalkerObservation::default().is_finite());
    }

    /// The default reads as an empty scene: no motion, no contact, and no
    /// lidar ray meeting anything. Its lidar block used to be zero, an
    /// obstacle against the hull on every ray.
    #[test]
    fn test_default_is_a_walker_at_rest_with_nothing_in_range() {
        let default = BipedalWalkerObservation::default();
        assert!(
            default.values[..14].iter().all(|v| *v == 0.0),
            "kinematics and contact flags are zero: {:?}",
            &default.values[..14]
        );
        assert!(
            default.values[14..]
                .iter()
                .all(|v| (*v - 1.0).abs() < f32::EPSILON),
            "every lidar ray reads no hit: {:?}",
            &default.values[14..]
        );
        assert_eq!(
            default.values[14..].len(),
            10,
            "the lidar block is ten rays"
        );
    }

    /// The row is the 24 stored values in order, leg-contact flags at 8 and 13
    /// included.
    #[test]
    fn host_row_is_the_stored_values() {
        let values = [
            0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.07, -0.08, 1.0, -0.10, 0.11, -0.12, 0.13, 0.0,
            0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24,
        ];
        let obs = BipedalWalkerObservation::new(values);
        let mut row = Vec::new();
        obs.write_host_row(&mut row);

        assert_eq!(
            row.len(),
            BipedalWalkerObservation::SHAPE.iter().product::<usize>()
        );
        assert_eq!(row, values);
    }
}
