//! Action type for [`super::InvertedPendulum`].

use rlevo_core::action::ContinuousAction;
use rlevo_core::base::Action;
use serde::{Deserialize, Serialize};

/// 1D continuous action — horizontal force target on the cart, in Gymnasium's
/// pre-gear units. Bounds: `[-3.0, 3.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InvertedPendulumAction(pub [f32; 1]);

impl InvertedPendulumAction {
    /// Construct from a scalar convenience.
    #[must_use]
    pub const fn new(force: f32) -> Self {
        Self([force])
    }
}

impl Action for InvertedPendulumAction {
    fn is_valid(&self) -> bool {
        self.0[0].is_finite() && self.0[0].abs() <= 3.0
    }
}

impl ContinuousAction for InvertedPendulumAction {
    const COMPONENTS: usize = 1;

    /// Returns the raw force value as a single-element slice.
    fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Construct from a slice of exactly `COMPONENTS` values, the one force.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != Self::COMPONENTS`.
    fn from_slice(values: &[f32]) -> Self {
        assert_eq!(
            values.len(),
            Self::COMPONENTS,
            "InvertedPendulumAction needs exactly {} component, got {}",
            Self::COMPONENTS,
            values.len(),
        );
        Self([values[0]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_slice_round_trips_as_slice() {
        let action = InvertedPendulumAction::new(0.25);
        assert_eq!(
            InvertedPendulumAction::from_slice(action.as_slice()),
            action,
            "from_slice must invert as_slice"
        );
    }

    #[test]
    #[should_panic(expected = "needs exactly 1 component, got 0")]
    fn test_from_slice_panics_on_an_empty_slice() {
        let _ = InvertedPendulumAction::from_slice(&[]);
    }

    /// A longer slice was once cut to its first value without a word.
    #[test]
    #[should_panic(expected = "needs exactly 1 component, got 2")]
    fn test_from_slice_panics_on_an_over_long_slice() {
        let _ = InvertedPendulumAction::from_slice(&[0.1, 0.2]);
    }
}
