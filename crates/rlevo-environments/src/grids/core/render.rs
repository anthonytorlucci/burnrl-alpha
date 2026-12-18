//! Scene projection and internal ASCII helpers for grid environments.
//!
//! Pure functions: callers pass a `(Grid, AgentState)` pair and receive a
//! [`Scene`](rlevo_core::render::Scene) or a debug `String`. No terminal
//! control sequences, no curses, no blocking IO — printing is the caller's
//! responsibility.

use super::agent::AgentState;
use super::color::Color as GridEntityColor;
use super::entity::{DoorState, Entity};
use super::grid::Grid;
use crate::direction::Direction;

/// Half the side of a drawn tile, in cells. A 2-D box is drawn as an
/// outline, so tiles inset from the cell edge keep their own edges instead of
/// sharing them with their neighbours.
const TILE_HALF: f32 = 0.45;

/// How far the agent's heading line reaches from its centre, in cells.
const HEADING_REACH: f32 = 0.4;

/// A grid size or coordinate in drawing units. Exact below 2^24, far past
/// any grid this crate builds, and never wraps.
#[allow(clippy::cast_precision_loss)]
fn coord(v: i64) -> f32 {
    v as f32
}

/// The centre of cell `(x, y)` with `+y` up: row 0, the grid's top row, is
/// drawn at the top. Cells outside the grid are placed by the same rule, so
/// an off-grid agent is drawn where it is.
pub(crate) fn cell_centre(height: usize, x: i32, y: i32) -> rlevo_core::render::Point2 {
    let height = i64::try_from(height).unwrap_or(i64::MAX);
    rlevo_core::render::Point2::new(
        coord(i64::from(x)) + 0.5,
        coord(height - i64::from(y)) - 0.5,
    )
}

/// The tile drawn for cell `(x, y)` of a grid `height` cells tall: a box
/// inset to a half-size of 0.45 around the cell's centre.
pub(crate) fn cell_tile(height: usize, x: i32, y: i32) -> rlevo_core::render::Rect {
    use rlevo_core::render::{Point2, Rect};
    let c = cell_centre(height, x, y);
    Rect::new(
        Point2::new(c.x - TILE_HALF, c.y - TILE_HALF),
        Point2::new(c.x + TILE_HALF, c.y + TILE_HALF),
    )
}

/// The part a non-empty entity is drawn in, by kind and, for a door, state.
/// `None` for empty cells, which are not drawn.
const fn tile_part(entity: Entity) -> Option<&'static str> {
    match entity {
        Entity::Empty => None,
        Entity::Floor => Some("tiles/floor"),
        Entity::Wall => Some("tiles/wall"),
        Entity::Goal => Some("tiles/goal"),
        Entity::Lava => Some("tiles/lava"),
        Entity::Door(_, DoorState::Open) => Some("tiles/door/open"),
        Entity::Door(_, DoorState::Closed) => Some("tiles/door/closed"),
        Entity::Door(_, DoorState::Locked) => Some("tiles/door/locked"),
        Entity::Key(_) => Some("tiles/key"),
        Entity::Ball(_) => Some("tiles/ball"),
        Entity::Box(_) => Some("tiles/box"),
    }
}

/// The colour name of a coloured entity, its label in a scene, or `""`.
const fn color_name(c: GridEntityColor) -> &'static str {
    match c {
        GridEntityColor::Red => "red",
        GridEntityColor::Green => "green",
        GridEntityColor::Blue => "blue",
        GridEntityColor::Purple => "purple",
        GridEntityColor::Yellow => "yellow",
        GridEntityColor::Grey => "grey",
    }
}

/// The label an entity carries in a scene: its colour, for the entities that
/// have one.
const fn tile_label(entity: Entity) -> &'static str {
    match entity {
        Entity::Door(c, _) | Entity::Key(c) | Entity::Ball(c) | Entity::Box(c) => color_name(c),
        Entity::Empty | Entity::Wall | Entity::Floor | Entity::Goal | Entity::Lava => "",
    }
}

/// What the agent carries, as a label: kind then colour (`key red`).
fn carried_label(entity: Entity) -> String {
    let kind = match entity {
        Entity::Key(_) => "key",
        Entity::Ball(_) => "ball",
        Entity::Box(_) => "box",
        Entity::Door(..) => "door",
        Entity::Empty | Entity::Wall | Entity::Floor | Entity::Goal | Entity::Lava => "item",
    };
    match tile_label(entity) {
        "" => kind.to_string(),
        color => format!("{kind} {color}"),
    }
}

/// The unit step a direction points along, `+y` up.
const fn heading(d: Direction) -> (f32, f32) {
    match d {
        Direction::East => (1.0, 0.0),
        Direction::South => (0.0, -1.0),
        Direction::West => (-1.0, 0.0),
        Direction::North => (0.0, 1.0),
    }
}

/// Adds an agent at cell `(x, y)` of a grid `height` cells tall: the point
/// `agent` and its facing, the line strip `agent/heading`.
pub(crate) fn with_agent(
    scene: rlevo_core::render::Scene,
    height: usize,
    x: i32,
    y: i32,
    direction: Direction,
) -> rlevo_core::render::Scene {
    use rlevo_core::render::Point2;
    let at = cell_centre(height, x, y);
    let (dx, dy) = heading(direction);
    scene.with_points("agent", [at]).with_line_strips(
        "agent/heading",
        [[
            at,
            Point2::new(at.x + dx * HEADING_REACH, at.y + dy * HEADING_REACH),
        ]],
    )
}

/// Draws a grid and its agent as a [`Scene`](rlevo_core::render::Scene), `+y`
/// up, one unit per cell, row 0 at the top.
///
/// Each non-empty cell is a box inset to a half-size of 0.45, in a part named
/// by its kind and, for a door, its state (`tiles/wall`, `tiles/door/locked`).
/// A door, key, ball or box is labelled with its colour, which the task
/// depends on and a scene does not otherwise carry. The agent is the point
/// `agent`, its facing the line strip `agent/heading`, and what it carries the
/// labelled point `agent/carrying`. An agent off the grid is drawn where it
/// is, not moved onto it. The bounds are the whole grid.
pub(crate) fn grid_scene(grid: &Grid, agent: &AgentState) -> rlevo_core::render::Scene {
    use rlevo_core::render::{Point2, Rect, Scene};
    use std::collections::BTreeMap;

    let (width, height) = (grid.width(), grid.height());
    let mut parts: BTreeMap<&'static str, Vec<(Rect, &'static str)>> = BTreeMap::new();
    for y in 0..i32::try_from(height).unwrap_or(i32::MAX) {
        for x in 0..i32::try_from(width).unwrap_or(i32::MAX) {
            let entity = grid.get(x, y);
            if let Some(part) = tile_part(entity) {
                let tile = cell_tile(height, x, y);
                parts
                    .entry(part)
                    .or_default()
                    .push((tile, tile_label(entity)));
            }
        }
    }

    let mut scene = Scene::new();
    for (part, tiles) in parts {
        scene = if tiles.iter().any(|(_, label)| !label.is_empty()) {
            scene.with_labeled_boxes(part, tiles)
        } else {
            scene.with_boxes(part, tiles.into_iter().map(|(tile, _)| tile))
        };
    }

    scene = with_agent(scene, height, agent.x, agent.y, agent.direction);
    if let Some(carried) = agent.carrying() {
        let at = cell_centre(height, agent.x, agent.y);
        scene = scene.with_labeled_points("agent/carrying", [(at, carried_label(carried))]);
    }
    let extent = |n: usize| coord(i64::try_from(n).unwrap_or(i64::MAX));
    scene.with_bounds(Rect::new(
        Point2::new(0.0, 0.0),
        Point2::new(extent(width), extent(height)),
    ))
}

/// Render the grid and the agent's position to a multi-line ASCII string.
///
/// Each cell is two characters wide (glyph + space) and each row ends with
/// `'\n'`. The agent's position overrides the underlying entity glyph.
/// Glyph mapping:
///
/// | Glyph | Entity |
/// |-------|--------|
/// | `#`   | Wall |
/// | `.`   | Empty or Floor |
/// | `G`   | Goal |
/// | `L`   | Lava |
/// | `/`   | Door (open) |
/// | `+`   | Door (closed) |
/// | `*`   | Door (locked) |
/// | `k`   | Key |
/// | `o`   | Ball |
/// | `[`   | Box |
/// | `>` `v` `<` `^` | Agent facing East / South / West / North |
#[must_use]
pub(crate) fn render_ascii(grid: &Grid, agent: &AgentState) -> String {
    let mut out = String::with_capacity(grid.width() * grid.height() * 2);
    #[allow(clippy::cast_possible_wrap)]
    let height = grid.height() as i32;
    #[allow(clippy::cast_possible_wrap)]
    let width = grid.width() as i32;
    for y in 0..height {
        for x in 0..width {
            let ch = if x == agent.x && y == agent.y {
                agent_char(agent)
            } else {
                entity_char(grid.get(x, y))
            };
            out.push(ch);
            out.push(' ');
        }
        out.push('\n');
    }
    out
}

const fn agent_char(agent: &AgentState) -> char {
    match agent.direction {
        Direction::East => '>',
        Direction::South => 'v',
        Direction::West => '<',
        Direction::North => '^',
    }
}

const fn entity_char(e: Entity) -> char {
    match e {
        Entity::Empty | Entity::Floor => '.',
        Entity::Wall => '#',
        Entity::Goal => 'G',
        Entity::Lava => 'L',
        Entity::Door(_, DoorState::Open) => '/',
        Entity::Door(_, DoorState::Closed) => '+',
        Entity::Door(_, DoorState::Locked) => '*',
        Entity::Key(_) => 'k',
        Entity::Ball(_) => 'o',
        Entity::Box(_) => '[',
    }
}

#[cfg(test)]
mod tests {
    use super::super::color::Color;
    use super::*;

    #[test]
    fn renders_walls_and_agent() {
        let mut g = Grid::new(3, 3);
        g.draw_walls();
        let a = AgentState::new(1, 1, Direction::East);
        let s = render_ascii(&g, &a);
        // Expected rows: "# # # \n", "# > # \n", "# # # \n"
        assert!(s.contains('>'));
        assert!(s.contains('#'));
        assert_eq!(s.lines().count(), 3);
    }

    #[test]
    fn distinct_chars_for_distinct_entities() {
        let mut g = Grid::new(5, 1);
        g.set(0, 0, Entity::Wall);
        g.set(1, 0, Entity::Goal);
        g.set(2, 0, Entity::Lava);
        g.set(3, 0, Entity::Key(Color::Red));
        g.set(4, 0, Entity::Door(Color::Blue, DoorState::Locked));
        let agent = AgentState::new(100, 100, Direction::East); // off-grid so not drawn
        let s = render_ascii(&g, &agent);
        assert!(s.contains('#'));
        assert!(s.contains('G'));
        assert!(s.contains('L'));
        assert!(s.contains('k'));
        assert!(s.contains('*'));
    }
}

#[cfg(test)]
mod scene_tests {
    // Cell centres are integers plus 0.5 and inset edges add or subtract
    // 0.45 to them: equal inputs give bit-equal outputs.
    #![allow(clippy::float_cmp)]

    use super::super::color::Color;
    use super::*;
    use rlevo_core::render::{Point2, Primitive, Rect, Scene};

    /// The boxes and labels of the part `name`, or `None` if absent.
    fn boxes<'a>(scene: &'a Scene, name: &str) -> Option<(&'a [Rect], &'a [String])> {
        scene
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, part)| match part {
                Primitive::Boxes { boxes, labels, .. } => (boxes.as_slice(), labels.as_slice()),
                _ => panic!("{name} is not boxes"),
            })
    }

    /// The points and labels of the part `name`, or `None` if absent.
    fn points<'a>(scene: &'a Scene, name: &str) -> Option<(&'a [Point2], &'a [String])> {
        scene
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, part)| match part {
                Primitive::Points {
                    positions, labels, ..
                } => (positions.as_slice(), labels.as_slice()),
                _ => panic!("{name} is not points"),
            })
    }

    /// The strips of the part `name`.
    fn strips<'a>(scene: &'a Scene, name: &str) -> &'a [Vec<Point2>] {
        match scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips,
            other => panic!("{name} is not line strips: {other:?}"),
        }
    }

    fn centre(rect: &Rect) -> Point2 {
        Point2::new(
            f32::midpoint(rect.min().x, rect.max().x),
            f32::midpoint(rect.min().y, rect.max().y),
        )
    }

    /// Every door state is its own part, and every direction points its
    /// own way: a wrong arm in either mapping fails here.
    #[test]
    fn door_states_and_directions_map_one_to_one() {
        let states = [
            (DoorState::Open, "tiles/door/open"),
            (DoorState::Closed, "tiles/door/closed"),
            (DoorState::Locked, "tiles/door/locked"),
        ];
        for (state, part) in states {
            let mut g = Grid::new(1, 1);
            g.set(0, 0, Entity::Door(Color::Blue, state));
            let scene = grid_scene(&g, &AgentState::new(0, 0, Direction::East));
            let (tiles, labels) = boxes(&scene, part).unwrap_or_else(|| panic!("{part} drawn"));
            assert_eq!(tiles.len(), 1, "{state:?}");
            assert_eq!(labels, ["blue"], "{state:?}");
            let others = states.iter().filter(|(_, p)| *p != part);
            for (_, other) in others {
                assert!(
                    boxes(&scene, other).is_none(),
                    "{state:?} also drawn as {other}"
                );
            }
        }
        let headings = [
            (Direction::East, (0.4, 0.0)),
            (Direction::South, (0.0, -0.4)),
            (Direction::West, (-0.4, 0.0)),
            (Direction::North, (0.0, 0.4)),
        ];
        for (direction, (dx, dy)) in headings {
            let g = Grid::new(3, 3);
            let scene = grid_scene(&g, &AgentState::new(1, 1, direction));
            let line = &strips(&scene, "agent/heading")[0];
            assert_eq!(line[0], Point2::new(1.5, 1.5), "{direction:?}");
            assert_eq!(line[1], Point2::new(1.5 + dx, 1.5 + dy), "{direction:?}");
        }
    }

    /// Row 0 is drawn at the top, `+y` up, and a tile is inset from its
    /// cell's edges.
    #[test]
    fn the_top_row_is_drawn_at_the_top_and_tiles_are_inset() {
        let mut g = Grid::new(3, 4);
        g.set(2, 0, Entity::Wall);
        g.set(0, 3, Entity::Goal);
        let scene = grid_scene(&g, &AgentState::new(1, 1, Direction::East));
        let (wall, _) = boxes(&scene, "tiles/wall").expect("a wall");
        assert_eq!(centre(&wall[0]), Point2::new(2.5, 3.5));
        let side = wall[0].max().x - wall[0].min().x;
        assert!((side - 0.9).abs() < 1e-5, "a tile is 0.9 wide, not {side}");
        let (goal, _) = boxes(&scene, "tiles/goal").expect("a goal");
        assert_eq!(centre(&goal[0]), Point2::new(0.5, 0.5));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(1.5, 2.5)]
        );
        assert_eq!(
            scene.bounds(),
            Some(Rect::new(Point2::new(0.0, 0.0), Point2::new(3.0, 4.0)))
        );
    }

    /// An agent off the grid is drawn where it is, not moved onto the grid,
    /// and a grid wider than `u16::MAX` cells is drawn at its full width.
    #[test]
    fn an_off_grid_agent_and_a_wide_grid_are_drawn_where_they_are() {
        let g = Grid::new(5, 5);
        let scene = grid_scene(&g, &AgentState::new(100, 100, Direction::East));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(100.5, -95.5)]
        );
        let scene = grid_scene(&g, &AgentState::new(-3, -1, Direction::East));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(-2.5, 5.5)]
        );

        let width = 70_000;
        let mut wide = Grid::new(width, 1);
        wide.set(69_999, 0, Entity::Wall);
        let scene = grid_scene(&wide, &AgentState::new(0, 0, Direction::East));
        let (wall, _) = boxes(&scene, "tiles/wall").expect("a wall");
        assert_eq!(centre(&wall[0]), Point2::new(69_999.5, 0.5));
        assert_eq!(
            scene.bounds().map(|b| b.max()),
            Some(Point2::new(70_000.0, 1.0))
        );
    }

    /// Coloured things are labelled with their colour; walls are not; what
    /// the agent carries is a labelled point at the agent, and only then.
    #[test]
    fn colours_are_labels_and_carrying_is_drawn() {
        let mut g = Grid::new(4, 1);
        g.set(0, 0, Entity::Wall);
        g.set(1, 0, Entity::Key(Color::Red));
        g.set(2, 0, Entity::Ball(Color::Green));
        g.set(3, 0, Entity::Box(Color::Purple));
        let mut agent = AgentState::new(1, 0, Direction::East);
        let scene = grid_scene(&g, &agent);
        assert_eq!(boxes(&scene, "tiles/key").expect("a key").1, ["red"]);
        assert_eq!(boxes(&scene, "tiles/ball").expect("a ball").1, ["green"]);
        assert_eq!(boxes(&scene, "tiles/box").expect("a box").1, ["purple"]);
        assert_eq!(
            boxes(&scene, "tiles/wall").expect("a wall").1,
            [] as [String; 0]
        );
        assert!(points(&scene, "agent/carrying").is_none());

        assert!(agent.pick_up(Entity::Key(Color::Yellow)));
        let scene = grid_scene(&g, &agent);
        let (at, label) = points(&scene, "agent/carrying").expect("carrying");
        assert_eq!(at, [Point2::new(1.5, 0.5)]);
        assert_eq!(label, ["key yellow"]);
    }

    /// Empty cells are not drawn.
    #[test]
    fn empty_cells_are_not_drawn() {
        let g = Grid::new(4, 4);
        let scene = grid_scene(&g, &AgentState::new(0, 0, Direction::East));
        let names: Vec<&str> = scene.parts().map(|(n, _)| n).collect();
        assert_eq!(names, ["agent", "agent/heading"]);
    }
}
