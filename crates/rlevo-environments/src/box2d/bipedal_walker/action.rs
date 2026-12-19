//! Action type for the `BipedalWalker` environment.
//!
//! [`BipedalWalkerAction`] wraps four motor velocity targets — one per joint —
//! each in `[-1, 1]`. A target outside that range is refused by `step` and
//! not clamped. The targets are scaled by the per-joint speed constants
//! (`speed_hip`, `speed_knee`) inside `apply_motors` before being passed to
//! the `Rapier2D` impulse-joint motor.

use rlevo_core::action::{BoundedAction, ContinuousAction};
use rlevo_core::base::Action;
use serde::{Deserialize, Serialize};

/// 4-dimensional continuous action for `BipedalWalker`.
///
/// Components (all in `[-1, 1]`):
/// * `[0]` hip1 motor target (positive = forward)
/// * `[1]` knee1 motor target (positive = extend)
/// * `[2]` hip2 motor target
/// * `[3]` knee2 motor target
///
/// `BipedalWalker::step` returns `Err(InvalidAction)` if any component is
/// outside `[-1, 1]` or is non-finite.
///
/// # Invariants
///
/// The type holds any four floats. The tuple literal,
/// [`from_slice`](ContinuousAction::from_slice) and `Deserialize` all build
/// an action without looking at its values, so one read from a file or
/// produced by a policy may be out of range or non-finite.
/// [`is_valid`](Action::is_valid) is the check, and `step` makes it before
/// it moves anything.
///
/// # Examples
///
/// ```
/// use rlevo_core::action::{BoundedAction, ContinuousAction};
/// use rlevo_core::base::Action;
/// use rlevo_environments::box2d::bipedal_walker::BipedalWalkerAction;
///
/// let action = BipedalWalkerAction([0.5, -0.3, 1.0, -1.0]);
/// assert!(action.is_valid());
/// assert_eq!(action.as_slice(), [0.5, -0.3, 1.0, -1.0]);
/// assert_eq!(BipedalWalkerAction::from_slice(action.as_slice()), action);
///
/// // Nothing is clamped: a component past the bound makes the action invalid.
/// assert_eq!(BipedalWalkerAction::high(), [1.0; 4]);
/// assert!(!BipedalWalkerAction([1.5, 0.0, 0.0, 0.0]).is_valid());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BipedalWalkerAction(pub [f32; 4]);

impl BipedalWalkerAction {
    /// Valid range for all motor targets.
    pub const BOUND: f32 = 1.0;

    /// Returns `true` if all components are finite and in `[-1, 1]`.
    fn all_valid(v: &[f32; 4]) -> bool {
        v.iter()
            .copied()
            .all(|x| x.is_finite() && x.abs() <= Self::BOUND)
    }
}

impl Action for BipedalWalkerAction {
    fn is_valid(&self) -> bool {
        Self::all_valid(&self.0)
    }
}

impl ContinuousAction for BipedalWalkerAction {
    const COMPONENTS: usize = 4;

    /// Returns the four motor targets as a contiguous `f32` slice.
    fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Constructs an action from exactly `COMPONENTS` motor targets.
    ///
    /// It is the inverse of [`as_slice`](ContinuousAction::as_slice) and
    /// checks the length alone: the values are taken as they are, so that
    /// any action round-trips. Call [`is_valid`](Action::is_valid) on the
    /// result where the values are not known to be in range.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != Self::COMPONENTS`.
    fn from_slice(values: &[f32]) -> Self {
        assert_eq!(
            values.len(),
            Self::COMPONENTS,
            "BipedalWalkerAction needs exactly {} components, got {}",
            Self::COMPONENTS,
            values.len(),
        );
        let mut arr = [0.0f32; 4];
        arr.copy_from_slice(values);
        Self(arr)
    }
}

/// Per-component bounds `[-1; 4] .. [1; 4]`.
///
/// Source: Gymnasium `BipedalWalker-v3` declares
/// `Box(-1.0, 1.0, (4,), float32)`, and this crate's `all_valid` rejects any
/// component with `abs() > BOUND` where `BOUND == 1.0`. Spec and in-repo
/// dynamics agree.
///
/// The bound is on the **pre-gear** motor target: `apply_motors` scales each
/// component by `speed_hip` / `speed_knee` afterwards, so the torque limits
/// live in the environment config, not here.
impl BoundedAction for BipedalWalkerAction {
    fn low() -> &'static [f32] {
        &[-1.0, -1.0, -1.0, -1.0]
    }

    fn high() -> &'static [f32] {
        &[1.0, 1.0, 1.0, 1.0]
    }
}

#[cfg(test)]
mod tests {
    // Clipping and slice round-trips move values without arithmetic, so the
    // asserted results are bit-exact by construction; a tolerance would let a
    // genuinely wrong clip pass.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn test_bipedal_walker_action_bounds_match_components_and_is_valid() {
        assert_eq!(
            BipedalWalkerAction::low().len(),
            BipedalWalkerAction::COMPONENTS
        );
        assert_eq!(
            BipedalWalkerAction::high().len(),
            BipedalWalkerAction::COMPONENTS
        );
        for i in 0..BipedalWalkerAction::COMPONENTS {
            assert!(BipedalWalkerAction::low()[i] < BipedalWalkerAction::high()[i]);
            assert!(
                (BipedalWalkerAction::low()[i] + BipedalWalkerAction::BOUND).abs() < f32::EPSILON
            );
            assert!(
                (BipedalWalkerAction::high()[i] - BipedalWalkerAction::BOUND).abs() < f32::EPSILON
            );
        }
        assert!(BipedalWalkerAction::from_slice(BipedalWalkerAction::low()).is_valid());
        assert!(BipedalWalkerAction::from_slice(BipedalWalkerAction::high()).is_valid());
    }

    #[test]
    fn test_bipedal_walker_action_is_valid_inside_and_on_the_bound() {
        for a in [[0.5, -0.3, 1.0, -1.0], [0.0; 4], [1.0; 4], [-1.0; 4]] {
            assert!(BipedalWalkerAction(a).is_valid(), "{a:?} is in range");
        }
    }

    /// One bad component in any position makes the action invalid: a value
    /// past either bound, however slightly, and each non-finite value.
    #[test]
    fn test_bipedal_walker_action_is_invalid_with_one_bad_component() {
        let just_past = 1.0 + f32::EPSILON;
        for slot in 0..BipedalWalkerAction::COMPONENTS {
            for bad in [
                2.0,
                -2.0,
                just_past,
                -just_past,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                let mut a = [0.5, -0.5, 1.0, -1.0];
                a[slot] = bad;
                assert!(
                    !BipedalWalkerAction(a).is_valid(),
                    "component {slot} holding {bad} must be refused"
                );
            }
        }
    }

    #[test]
    fn test_bipedal_walker_action_from_slice_keeps_the_order() {
        let a = BipedalWalkerAction::from_slice(&[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(a.0, [0.1, 0.2, 0.3, 0.4], "components in slice order");
    }

    /// `as_slice` and `from_slice` are inverses for any values, valid or
    /// not: `from_slice` checks nothing but the length.
    #[test]
    fn test_bipedal_walker_action_round_trips_through_a_slice() {
        for a in [[0.1, -0.2, 0.3, -0.4], [5.0, -5.0, f32::INFINITY, 0.0]] {
            let action = BipedalWalkerAction(a);
            assert_eq!(action.as_slice(), a, "as_slice is the components");
            assert_eq!(
                BipedalWalkerAction::from_slice(action.as_slice()),
                action,
                "{a:?} round-trips"
            );
        }
    }

    /// An action is copied, not moved: the original is still usable.
    #[test]
    fn test_bipedal_walker_action_is_copy() {
        let action = BipedalWalkerAction([0.1, 0.2, 0.3, 0.4]);
        let copy = action;
        assert_eq!(action, copy);
    }

    /// Deserializing checks nothing, so `is_valid` is still the check on an
    /// action read from a file.
    #[test]
    fn test_bipedal_walker_action_deserializes_without_validating() {
        let action = BipedalWalkerAction([0.25, -0.5, 1.0, -1.0]);
        let json = serde_json::to_string(&action).expect("serialize");
        let back: BipedalWalkerAction = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, action);

        let out_of_range: BipedalWalkerAction =
            serde_json::from_str("[2.0,0.0,0.0,0.0]").expect("deserialize");
        assert!(!out_of_range.is_valid(), "read, and still invalid");
    }

    #[test]
    #[should_panic(expected = "needs exactly 4 components, got 5")]
    fn test_bipedal_walker_action_from_slice_rejects_an_over_long_slice() {
        // `ContinuousAction::from_slice` accepts *exactly* `COMPONENTS` values:
        // a longer slice is refused and not truncated.
        let _ = BipedalWalkerAction::from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5]);
    }

    #[test]
    #[should_panic(expected = "needs exactly 4 components, got 3")]
    fn test_bipedal_walker_action_from_slice_rejects_a_short_slice() {
        let _ = BipedalWalkerAction::from_slice(&[0.1, 0.2, 0.3]);
    }

    #[test]
    fn test_bipedal_walker_action_components_matches_as_slice() {
        let a = BipedalWalkerAction([0.0; 4]);
        assert_eq!(
            BipedalWalkerAction::COMPONENTS,
            a.as_slice().len(),
            "COMPONENTS is the length of the slice"
        );
    }
}
