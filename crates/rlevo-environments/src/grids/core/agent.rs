//! Mutable per-episode agent state: position, facing, and carried item.

use super::entity::Entity;
use crate::direction::Direction;

/// The agent's mutable state within a single episode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgentState {
    /// World x coordinate.
    pub x: i32,
    /// World y coordinate.
    pub y: i32,
    /// Direction the agent is currently facing.
    pub direction: Direction,
    /// Item the agent is holding, if any. Only a pickable entity is ever held:
    /// the field is private and [`pick_up`](Self::pick_up) is its one writer.
    ///
    /// This field reaches the policy: `grid::stamp_carried` writes it into the
    /// agent's own observation cell (`view[VIEW_SIZE - 1][VIEW_SIZE / 2]`) after
    /// the visibility mask has been applied, so a policy can tell "holding the
    /// key" from "empty-handed" — the state `dynamics::toggle` and
    /// `UnlockPickupEnv` gate on. An empty hand encodes as
    /// [`Entity::Empty`], never as an unseen cell.
    carrying: Option<Entity>,
}

impl AgentState {
    /// Construct an agent at `(x, y)` facing `direction` with an empty hand.
    #[must_use]
    pub const fn new(x: i32, y: i32, direction: Direction) -> Self {
        Self {
            x,
            y,
            direction,
            carrying: None,
        }
    }

    /// The item the agent is holding, if any. It is always
    /// [pickable](Entity::is_pickable).
    #[must_use]
    pub const fn carrying(&self) -> Option<Entity> {
        self.carrying
    }

    /// Takes `item` into the agent's hand.
    ///
    /// Returns `false` and changes nothing if `item` is not
    /// [pickable](Entity::is_pickable) or the hand is already full.
    pub const fn pick_up(&mut self, item: Entity) -> bool {
        if self.carrying.is_none() && item.is_pickable() {
            self.carrying = Some(item);
            true
        } else {
            false
        }
    }

    /// Empties the agent's hand and returns what it held.
    pub const fn put_down(&mut self) -> Option<Entity> {
        self.carrying.take()
    }

    /// World coordinates of the cell immediately in front of the agent.
    ///
    /// The addition saturates: at the edge of `i32` the result is the agent's
    /// own coordinate, which no grid contains, so a caller's bounds check
    /// rejects it as it would any cell outside the grid.
    #[must_use]
    pub const fn front(&self) -> (i32, i32) {
        let (dx, dy) = self.direction.delta();
        (self.x.saturating_add(dx), self.y.saturating_add(dy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_empty_hand() {
        let a = AgentState::new(3, 4, Direction::North);
        assert_eq!(a.x, 3);
        assert_eq!(a.y, 4);
        assert_eq!(a.direction, Direction::North);
        assert_eq!(a.carrying(), None);
    }

    #[test]
    fn front_follows_direction() {
        let a = AgentState::new(5, 5, Direction::East);
        assert_eq!(a.front(), (6, 5));

        let a = AgentState::new(5, 5, Direction::North);
        assert_eq!(a.front(), (5, 4));

        let a = AgentState::new(5, 5, Direction::South);
        assert_eq!(a.front(), (5, 6));

        let a = AgentState::new(5, 5, Direction::West);
        assert_eq!(a.front(), (4, 5));
    }

    /// At the edge of `i32` the sum saturates. A plain `+` panics here in a
    /// debug build and wraps to the opposite edge in a release build.
    #[test]
    fn front_saturates_at_the_edge_of_i32() {
        let east = AgentState::new(i32::MAX, 7, Direction::East);
        assert_eq!(east.front(), (i32::MAX, 7));
        let west = AgentState::new(i32::MIN, 7, Direction::West);
        assert_eq!(west.front(), (i32::MIN, 7));
        let south = AgentState::new(7, i32::MAX, Direction::South);
        assert_eq!(south.front(), (7, i32::MAX));
        let north = AgentState::new(7, i32::MIN, Direction::North);
        assert_eq!(north.front(), (7, i32::MIN));
    }

    #[test]
    fn pick_up_takes_every_pickable_entity() {
        use super::super::color::Color;
        for item in [
            Entity::Key(Color::Red),
            Entity::Ball(Color::Green),
            Entity::Box(Color::Blue),
        ] {
            let mut a = AgentState::new(0, 0, Direction::North);
            assert!(a.pick_up(item));
            assert_eq!(a.carrying(), Some(item));
        }
    }

    /// The hand never holds what `is_pickable` refuses: a carried wall could
    /// be dropped into the grid, and a carried goal placed anywhere.
    #[test]
    fn pick_up_refuses_what_is_not_pickable() {
        use super::super::color::Color;
        use super::super::entity::DoorState;
        for item in [
            Entity::Empty,
            Entity::Wall,
            Entity::Floor,
            Entity::Goal,
            Entity::Lava,
            Entity::Door(Color::Red, DoorState::Open),
        ] {
            let mut a = AgentState::new(0, 0, Direction::North);
            assert!(!a.pick_up(item), "{item:?} must not be picked up");
            assert_eq!(a.carrying(), None);
        }
    }

    #[test]
    fn pick_up_refuses_a_second_item() {
        use super::super::color::Color;
        let mut a = AgentState::new(0, 0, Direction::North);
        assert!(a.pick_up(Entity::Key(Color::Red)));
        assert!(!a.pick_up(Entity::Ball(Color::Green)));
        assert_eq!(a.carrying(), Some(Entity::Key(Color::Red)));
    }

    #[test]
    fn put_down_empties_the_hand_and_returns_the_item() {
        use super::super::color::Color;
        let mut a = AgentState::new(0, 0, Direction::North);
        assert_eq!(a.put_down(), None);
        assert!(a.pick_up(Entity::Box(Color::Yellow)));
        assert_eq!(a.put_down(), Some(Entity::Box(Color::Yellow)));
        assert_eq!(a.carrying(), None);
    }
}
