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
///
/// The cost is finite for a finite action whose squares do not overflow. A
/// non-finite component gives a non-finite cost at any weight, zero included
/// (`0 * inf` is `NaN`): the environments pass a clipped, finite action, and
/// end the episode on a non-finite reward term (ADR 0106).
#[must_use]
pub fn ctrl_cost<const N: usize>(weight: f32, action: &[f32; N]) -> f32 {
    weight * action.iter().map(|a| a * a).sum::<f32>()
}

/// Normalise an angle (radians) to the half-open interval `$(-\pi, \pi]$`.
///
/// Used by any env that extracts a joint angle from a quaternion and needs a
/// unique branch cut (e.g. `InvertedPendulum`'s pole angle, `Reacher`'s
/// relative elbow angle).
///
/// An angle already in the interval is returned bit for bit. That is why the
/// remainder is the truncated `%` and not `rem_euclid`: the Euclidean form
/// carries a small negative angle up to just below `$2\pi$` and back, and
/// rounds it on the way. A non-finite angle gives `NaN`.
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

    #[test]
    fn test_ctrl_cost_is_zero_at_zero_weight_or_zero_action() {
        assert_eq!(
            ctrl_cost(0.0, &[1.0, 2.0]),
            0.0,
            "a zero weight charges nothing for a finite action"
        );
        assert_eq!(
            ctrl_cost(1.0, &[0.0; 3]),
            0.0,
            "a zero action costs nothing"
        );
        assert_eq!(ctrl_cost(0.5, &[1.0, -2.0, 3.0]), 7.0, "0.5 * (1 + 4 + 9)");
    }

    /// What the function's docs say of a non-finite component: the cost is
    /// non-finite at any weight, so a caller's finiteness check sees it.
    #[test]
    fn test_ctrl_cost_is_non_finite_for_a_non_finite_action() {
        for weight in [0.0, 1.0] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(
                    !ctrl_cost(weight, &[0.5, bad]).is_finite(),
                    "weight {weight}, component {bad}"
                );
            }
        }
    }

    #[test]
    fn test_wrap_to_pi_gives_nan_for_a_non_finite_angle() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(wrap_to_pi(bad).is_nan(), "wrap_to_pi({bad})");
        }
    }

    /// Over a sweep of angles out to forty turns: the result is in
    /// `$(-\pi, \pi]$`, differs from the input by a whole number of turns,
    /// and wrapping it again changes nothing.
    #[test]
    fn test_wrap_to_pi_lands_in_the_interval_and_is_idempotent() {
        use std::f32::consts::{PI, TAU};
        for i in -40_000_i32..=40_000 {
            // Justified: `i` is far below the 2^24 an `f32` holds exactly.
            #[allow(clippy::cast_precision_loss)]
            let angle = i as f32 * 6.283e-3;
            let wrapped = wrap_to_pi(angle);
            assert!(
                wrapped > -PI && wrapped <= PI,
                "wrap_to_pi({angle}) = {wrapped} is outside (-pi, pi]"
            );
            let turns = (angle - wrapped) / TAU;
            assert!(
                (turns - turns.round()).abs() < 1e-3,
                "wrap_to_pi({angle}) = {wrapped} is {turns} turns away"
            );
            assert_eq!(
                wrap_to_pi(wrapped).to_bits(),
                wrapped.to_bits(),
                "wrapping {wrapped} again must change nothing"
            );
        }
    }

    /// An angle already in the interval comes back bit for bit. The Euclidean
    /// remainder does not manage this: it rounds a small negative angle on
    /// its way up to `$2\pi$` and back.
    #[test]
    fn test_wrap_to_pi_returns_an_in_range_angle_unchanged() {
        use std::f32::consts::{PI, TAU};
        for angle in [-3.0_f32, -1e-3, -1e-7, -0.0, 0.0, 1e-7, 1e-3, 3.0, PI] {
            assert_eq!(
                wrap_to_pi(angle).to_bits(),
                angle.to_bits(),
                "wrap_to_pi({angle})"
            );
        }
        let euclid = (-1e-3_f32).rem_euclid(TAU) - TAU;
        assert_ne!(
            euclid.to_bits(),
            (-1e-3_f32).to_bits(),
            "the Euclidean form is expected to round -1e-3; if it no longer \
             does, the reason wrap_to_pi gives for `%` is gone"
        );
    }
}
