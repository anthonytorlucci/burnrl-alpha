//! Observation type for [`super::Swimmer`].

use rlevo_core::base::{HostRow, Observation};
use serde::{Deserialize, Serialize};

/// 8-dim observation. Layout matches Gymnasium's `qpos[2:5]` + `qvel`:
/// `[body_angle, joint1_angle, joint2_angle, vx_front, vy_front,
///   omega_body, joint1_dot, joint2_dot]`.
///
/// * `body_angle` — absolute z-rotation of segment0 (wrapped to `$(-\pi, \pi]$`).
/// * `joint{1,2}_angle` — **relative** angle between adjacent segments
///   (`$\text{child} - \text{parent}$` in world-z), wrapped.
/// * `vx_front, vy_front, omega_body` — the linear and angular velocity of
///   segment0, the front segment. It is not the chain's centre of mass:
///   Gymnasium's `qvel[0:2]` is the front tip's velocity too.
/// * `joint{k}_dot` — relative angular rate `$\omega_{\text{child}} - \omega_{\text{parent}}$`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwimmerObservation(pub [f32; 8]);

impl SwimmerObservation {
    /// Absolute z-rotation of segment0 (front body), wrapped to `$(-\pi, \pi]$`.
    #[must_use]
    pub const fn body_angle(&self) -> f32 {
        self.0[0]
    }

    /// Relative angle of segment1 with respect to segment0 (`$a_1 - a_0$`),
    /// wrapped to `$(-\pi, \pi]$`.
    #[must_use]
    pub const fn joint1_angle(&self) -> f32 {
        self.0[1]
    }

    /// Relative angle of segment2 with respect to segment1 (`$a_2 - a_1$`),
    /// wrapped to `$(-\pi, \pi]$`.
    #[must_use]
    pub const fn joint2_angle(&self) -> f32 {
        self.0[2]
    }

    /// X-component of segment0's linear velocity in world coordinates.
    /// Positive values correspond to forward (world-x) motion.
    #[must_use]
    pub const fn vx_front(&self) -> f32 {
        self.0[3]
    }

    /// Y-component of segment0's linear velocity in world coordinates.
    #[must_use]
    pub const fn vy_front(&self) -> f32 {
        self.0[4]
    }

    /// Angular velocity of segment0 about the world z-axis (rad/s).
    #[must_use]
    pub const fn omega_body(&self) -> f32 {
        self.0[5]
    }

    /// Relative angular rate of joint1: `$\omega_{\text{segment1}} - \omega_{\text{segment0}}$` (rad/s).
    #[must_use]
    pub const fn joint1_dot(&self) -> f32 {
        self.0[6]
    }

    /// Relative angular rate of joint2: `$\omega_{\text{segment2}} - \omega_{\text{segment1}}$` (rad/s).
    #[must_use]
    pub const fn joint2_dot(&self) -> f32 {
        self.0[7]
    }

    /// Returns `true` if all eight observation elements are finite (not NaN
    /// and not `$\pm\infty$`).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }
}

impl Default for SwimmerObservation {
    fn default() -> Self {
        Self([0.0; 8])
    }
}

impl Observation for SwimmerObservation {
    const SHAPE: &'static [usize] = &[8];
}

impl HostRow for SwimmerObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.0);
    }
}
