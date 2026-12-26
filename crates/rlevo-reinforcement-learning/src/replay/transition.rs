//! The stored replay item: [`Transition`], the one step type of
//! `rlevo_core::agent`, with its action erased to the payload a buffer keeps.
//!
//! Before ADR 0050 each of the six off-policy agents carried its own private
//! `Transition` struct — six definitions of one concept, differing only in the
//! action field (`usize` for the value-based three, `Vec<f32>` for the
//! continuous three). [`Transition<O, P>`] is that one concept, with the action
//! payload lifted into a type parameter and the two shipped payloads named by
//! [`DiscreteTransition`] and [`ContinuousTransition`]. It is the core crate's
//! `Transition`, so an agent stores what a driver shows it: the episode's
//! `status`, not a `bool` that would merge termination with truncation.
//!
//! # The erased action payload
//!
//! The payload is deliberately erased from the domain action type. Storing
//! the action itself would impose `Clone + 'static` on every action type in
//! the workspace purely so a buffer could hold it; the agents' staging paths
//! need `usize` / `&[f32]` anyway and would immediately erase a typed
//! action again (ADR 0050).

pub(crate) use rlevo_core::agent::Transition;

/// Erased continuous-action payload stored inside a [`ContinuousTransition`].
///
/// Stores actions with up to [`Self::INLINE_CAP`] components inline without a
/// heap allocation, falling back to a `Vec<f32>` for wider continuous spaces.
/// Preserves ADR 0050's type-erased transition layout without requiring
/// `generic_const_exprs` on `A::COMPONENTS` (ADR 0100).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ActionVec {
    Inline {
        data: [f32; Self::INLINE_CAP],
        len: u8,
    },
    Heap(Vec<f32>),
}

impl ActionVec {
    /// Maximum action width stored inline without heap allocation.
    pub(crate) const INLINE_CAP: usize = 8;

    /// Copies `slice` inline when `slice.len() <= Self::INLINE_CAP`, or into
    /// a `Vec<f32>` otherwise.
    #[must_use]
    pub(crate) fn from_slice(slice: &[f32]) -> Self {
        if let Ok(len) = u8::try_from(slice.len())
            && slice.len() <= Self::INLINE_CAP
        {
            let mut data = [0.0_f32; Self::INLINE_CAP];
            data[..slice.len()].copy_from_slice(slice);
            Self::Inline { data, len }
        } else {
            Self::Heap(slice.to_vec())
        }
    }

    /// Borrows the stored action components as a slice.
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Inline { data, len } => &data[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl std::ops::Deref for ActionVec {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// A transition whose action is an index into a discrete action space.
///
/// Stored by the value-based agents (DQN, C51, QR-DQN), which stage the index
/// into a rank-2 `Int` tensor for `gather`.
pub(crate) type DiscreteTransition<O> = Transition<O, usize>;

/// A transition whose action is a continuous component vector.
///
/// Stored by the continuous-control agents (DDPG, TD3, SAC), which stage the
/// vector into a rank-2 float tensor fed to the critic alongside the
/// observation.
pub(crate) type ContinuousTransition<O> = Transition<O, ActionVec>;

#[cfg(test)]
mod tests {
    use super::ActionVec;

    #[test]
    fn test_action_vec_stores_up_to_inline_cap_without_heap_and_spills_above() {
        let cap = u8::try_from(ActionVec::INLINE_CAP).expect("INLINE_CAP fits in u8");
        for len in [0_u8, 1, 4, cap] {
            let input: Vec<f32> = (0..len).map(|i| f32::from(i) * 0.5 - 1.0).collect();
            let v = ActionVec::from_slice(&input);
            assert!(
                matches!(v, ActionVec::Inline { .. }),
                "len {len} <= INLINE_CAP ({}) must store inline",
                ActionVec::INLINE_CAP
            );
            assert_eq!(
                &*v,
                input.as_slice(),
                "inline ActionVec must deref to exact input slice for len {len}"
            );
        }

        let wide: Vec<f32> = (0..=cap).map(|i| f32::from(i) + 0.25).collect();
        let spilled = ActionVec::from_slice(&wide);
        assert!(
            matches!(spilled, ActionVec::Heap(_)),
            "len {} > INLINE_CAP must spill to heap",
            wide.len()
        );
        assert_eq!(
            spilled.as_slice(),
            wide.as_slice(),
            "heap ActionVec must preserve exact slice values"
        );
    }
}
