//! Shared primitives for MuJoCo-style locomotion environments.
//!
//! * [`HealthyCheck`] and [`TerminationMode`] centralise the healthy-state
//!   termination logic (Hopper's torso z + angle, Walker2d's z + angle, Ant's
//!   z, ...).
//! * [`Gear`] is a type-level gear-ratio vector, size-checked against the
//!   per-env actuator count.
//! * Small helpers: [`ctrl_cost`] for the quadratic control cost that every
//!   locomotion env pays, and [`wrap_to_pi`] for a unique angle branch cut.

use rlevo_core::bounds::Bounds;
use rlevo_core::environment::EpisodeStatus;

/// Healthy-state check for envs with an "unhealthy → terminate" condition.
///
/// Each range is an `Option`; when `None`, that dimension is not checked.
/// Hopper sets all three (z + angle + state); Ant only sets `z_range`;
/// `HalfCheetah` / Swimmer / Reacher / Pusher / `HumanoidStandup` set none
/// (they never terminate on unhealthy).
///
/// A health check judges a state. It is not the guard against a diverged
/// simulation: [`TerminationMode`] holds that rule.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HealthyCheck {
    /// Inclusive `[lo, hi]` range for the torso's world-frame z (height).
    pub z_range: Option<Bounds>,
    /// Inclusive `[lo, hi]` range for the torso's pitch angle (radians).
    pub angle_range: Option<Bounds>,
    /// Inclusive `[lo, hi]` range applied to every element of the packed
    /// state vector (qpos+qvel). Gymnasium uses `[-100, 100]` for Hopper.
    pub state_range: Option<Bounds>,
}

impl HealthyCheck {
    /// Default: no constraints (env is always healthy).
    #[must_use]
    pub const fn none() -> Self {
        Self {
            z_range: None,
            angle_range: None,
            state_range: None,
        }
    }

    /// Evaluate healthiness against the current torso height, pitch, and
    /// packed state. Any range that is `None` is skipped.
    #[must_use]
    pub fn is_healthy(self, torso_z: f32, torso_angle: f32, state: &[f32]) -> bool {
        if !torso_z.is_finite() || !torso_angle.is_finite() {
            return false;
        }
        if let Some(b) = self.z_range
            && (torso_z < b.lo() || torso_z > b.hi())
        {
            return false;
        }
        if let Some(b) = self.angle_range
            && (torso_angle < b.lo() || torso_angle > b.hi())
        {
            return false;
        }
        if let Some(b) = self.state_range
            && !state
                .iter()
                .all(|v| v.is_finite() && *v >= b.lo() && *v <= b.hi())
        {
            return false;
        }
        true
    }
}

impl Default for HealthyCheck {
    fn default() -> Self {
        Self::none()
    }
}

/// How the env handles an unhealthy state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum TerminationMode {
    /// Terminate the episode when [`HealthyCheck::is_healthy`] returns false.
    #[default]
    OnUnhealthy,
    /// Never terminate for health reasons (`HalfCheetah`, Swimmer, Reacher, ...).
    ///
    /// A step whose read of the world is non-finite still ends the episode:
    /// that is not a health condition (ADR 0106).
    Never,
}

impl TerminationMode {
    /// The status of a step, by the one rule the locomotion environments
    /// share (ADR 0106). In order:
    ///
    /// 1. `diverged`, a step whose observation or reward is non-finite, is
    ///    `Terminated` in **either** mode. There is no state left to continue
    ///    from, and `Terminated` is the one status no learner bootstraps
    ///    through.
    /// 2. An unhealthy step is `Terminated` under
    ///    [`OnUnhealthy`](Self::OnUnhealthy) and ignored under
    ///    [`Never`](Self::Never).
    /// 3. Otherwise the step is `Truncated` once `steps` reaches `max_steps`,
    ///    and `Running` before that.
    ///
    /// An environment with no health condition passes `healthy: true`.
    #[must_use]
    pub(crate) fn status(
        self,
        diverged: bool,
        healthy: bool,
        steps: usize,
        max_steps: usize,
    ) -> EpisodeStatus {
        if diverged || (!healthy && matches!(self, Self::OnUnhealthy)) {
            EpisodeStatus::Terminated
        } else if steps >= max_steps {
            EpisodeStatus::Truncated
        } else {
            EpisodeStatus::Running
        }
    }
}

/// Gear ratios for an N-actuator env: `torque_i = action_i * gear_i`.
///
/// The const generic `N` pins the actuator count at the type level, so
/// swapping a 6-gear `HalfCheetah` vector for an 8-gear Ant vector is a compile
/// error rather than a runtime mismatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gear<const N: usize>([f32; N]);

/// A sequence of `N` ratios: serde derives arrays only up to a fixed length,
/// not for a const-generic `N`.
impl<const N: usize> serde::Serialize for Gear<N> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter())
    }
}

impl<'de, const N: usize> serde::Deserialize<'de> for Gear<N> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let values = Vec::<f32>::deserialize(deserializer)?;
        let len = values.len();
        <[f32; N]>::try_from(values).map(Self).map_err(|_| {
            serde::de::Error::invalid_length(len, &format!("{N} gear ratios").as_str())
        })
    }
}

impl<const N: usize> Gear<N> {
    /// Construct a `Gear` from a fixed-size array of per-actuator ratios.
    #[must_use]
    pub const fn new(values: [f32; N]) -> Self {
        Self(values)
    }

    /// Return a reference to the underlying ratio array.
    #[must_use]
    pub const fn values(&self) -> &[f32; N] {
        &self.0
    }

    /// Multiply a normalised action by per-actuator gear; returns torques.
    #[must_use]
    pub fn apply(&self, action: &[f32; N]) -> [f32; N] {
        let mut torque = [0.0f32; N];
        for i in 0..N {
            torque[i] = action[i] * self.0[i];
        }
        torque
    }
}

/// Quadratic control cost `$\text{weight} \cdot \|\text{action}\|^2$`.
#[must_use]
pub fn ctrl_cost<const N: usize>(weight: f32, action: &[f32; N]) -> f32 {
    let mut sum = 0.0f32;
    for a in action {
        sum += a * a;
    }
    weight * sum
}

/// Normalise an angle (radians) to the half-open interval `$(-\pi, \pi]$`.
///
/// Used by any env that extracts a joint angle from a quaternion and needs a
/// unique branch cut (e.g. `InvertedPendulum`'s pole angle, `Reacher`'s
/// relative elbow angle).
#[must_use]
pub fn wrap_to_pi(angle: f32) -> f32 {
    let two_pi = std::f32::consts::TAU;
    let mut a = angle % two_pi;
    if a > std::f32::consts::PI {
        a -= two_pi;
    } else if a <= -std::f32::consts::PI {
        a += two_pi;
    }
    a
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn healthy_check_none_is_always_healthy() {
        let check = HealthyCheck::none();
        assert!(check.is_healthy(1e9, 1e9, &[1e9]));
    }

    #[test]
    fn healthy_check_z_range_gates_height() {
        let check = HealthyCheck {
            z_range: Some(Bounds::new(0.2, 1.0)),
            ..HealthyCheck::none()
        };
        assert!(check.is_healthy(0.5, 0.0, &[]));
        assert!(!check.is_healthy(0.1, 0.0, &[]));
        assert!(!check.is_healthy(1.5, 0.0, &[]));
    }

    #[test]
    fn healthy_check_hopper_style_all_three_ranges() {
        let check = HealthyCheck {
            z_range: Some(Bounds::new(0.7, f32::INFINITY)),
            angle_range: Some(Bounds::new(-0.2, 0.2)),
            state_range: Some(Bounds::new(-100.0, 100.0)),
        };
        assert!(check.is_healthy(1.25, 0.0, &[1.0, -2.0, 3.0]));
        assert!(!check.is_healthy(0.5, 0.0, &[1.0])); // z too low
        assert!(!check.is_healthy(1.25, 0.5, &[1.0])); // angle too large
        assert!(!check.is_healthy(1.25, 0.0, &[150.0])); // state out of range
        assert!(!check.is_healthy(f32::NAN, 0.0, &[]));
    }

    #[test]
    fn gear_apply_scales_quadratically_compatible() {
        let gear = Gear::<3>::new([2.0, 3.0, 4.0]);
        let torque = gear.apply(&[1.0, 2.0, -0.5]);
        assert_eq!(torque, [2.0, 6.0, -2.0]);
    }

    #[test]
    fn ctrl_cost_is_quadratic() {
        let a = [1.0, 2.0, 3.0];
        let c1 = ctrl_cost(0.5, &a);
        let a2 = [2.0, 4.0, 6.0];
        let c2 = ctrl_cost(0.5, &a2);
        assert!(
            (c2 - 4.0 * c1).abs() < 1e-5,
            "ctrl_cost(2a) must equal 4·ctrl_cost(a); got {c1} vs {c2}"
        );
    }

    #[test]
    fn termination_mode_default_is_on_unhealthy() {
        assert_eq!(TerminationMode::default(), TerminationMode::OnUnhealthy);
    }

    #[test]
    fn wrap_to_pi_canonical_values() {
        use std::f32::consts::PI;
        assert!((wrap_to_pi(0.0) - 0.0).abs() < 1e-6);
        assert!((wrap_to_pi(PI) - PI).abs() < 1e-6); // π maps to itself (half-open)
        assert!((wrap_to_pi(-PI) - PI).abs() < 1e-6); // -π → π (excluded below)
        assert!((wrap_to_pi(3.0 * PI / 2.0) - (-PI / 2.0)).abs() < 1e-5);
        assert!((wrap_to_pi(-3.0 * PI / 2.0) - (PI / 2.0)).abs() < 1e-5);
        assert!((wrap_to_pi(4.0 * PI) - 0.0).abs() < 1e-5);
    }

    /// The whole table of [`TerminationMode::status`] (ADR 0106). The row the
    /// rule exists for is `diverged` under `Never`: it terminates, where an
    /// unhealthy step under `Never` does not.
    #[test]
    fn termination_mode_status_table() {
        use EpisodeStatus::{Running, Terminated, Truncated};
        use TerminationMode::{Never, OnUnhealthy};
        // (mode, diverged, healthy, before the cap, at the cap)
        let table = [
            (OnUnhealthy, false, true, Running, Truncated),
            (OnUnhealthy, false, false, Terminated, Terminated),
            (OnUnhealthy, true, true, Terminated, Terminated),
            (OnUnhealthy, true, false, Terminated, Terminated),
            (Never, false, true, Running, Truncated),
            (Never, false, false, Running, Truncated),
            (Never, true, true, Terminated, Terminated),
            (Never, true, false, Terminated, Terminated),
        ];
        for (mode, diverged, healthy, before, at) in table {
            let case = format!("{mode:?}, diverged={diverged}, healthy={healthy}");
            assert_eq!(mode.status(diverged, healthy, 9, 10), before, "{case}");
            assert_eq!(mode.status(diverged, healthy, 10, 10), at, "{case}");
            assert_eq!(mode.status(diverged, healthy, 11, 10), at, "{case}");
        }
    }
}
