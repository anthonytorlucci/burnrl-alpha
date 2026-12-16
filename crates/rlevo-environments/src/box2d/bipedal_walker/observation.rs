//! Observation type for the `BipedalWalker` environment.
//!
//! [`BipedalWalkerObservation`] is a 24-element `f32` vector produced after every `reset()` and
//! `step()`. The first 14 elements capture hull and joint kinematics; elements `[14..24]` contain
//! 10 lidar range readings swept from `$-90^\circ$` to `$+90^\circ$` relative to the hull,
//! normalised to `[0, 1]` by `lidar_range`.

use rlevo_core::base::{HostRow, Observation};
use serde::{Deserialize, Serialize};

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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BipedalWalkerObservation {
    /// Raw 24-float observation vector.
    pub values: [f32; 24],
}

impl BipedalWalkerObservation {
    /// Construct an observation from a pre-filled 24-element array.
    #[must_use]
    pub fn new(values: [f32; 24]) -> Self {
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
}

impl Default for BipedalWalkerObservation {
    /// Returns a placeholder observation of a walker at rest with nothing in
    /// range: the kinematics and contact flags are zero and every lidar ray
    /// reads `1.0`, the value of a ray that meets nothing.
    ///
    /// It is not all zeros. A lidar reading of zero is an obstacle touching
    /// the hull on every ray, which is the opposite of an empty scene.
    fn default() -> Self {
        let mut values = [0.0; 24];
        values[14..24].fill(1.0);
        Self { values }
    }
}

impl Observation for BipedalWalkerObservation {
    const SHAPE: &'static [usize] = &[24];
}

impl HostRow for BipedalWalkerObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.values);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape() {
        assert_eq!(BipedalWalkerObservation::SHAPE, [24]);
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
