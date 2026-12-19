//! Toy-text tabular RL environments.
//!
//! Faithful Rust implementations of the canonical Sutton & Barto tabular testbeds:
//! [`frozen_lake`], plus deprecated [`blackjack`], [`cliff_walking`], and [`taxi`]
//! (planned for removal in `0.8.0`).
//! All environments are discrete MDPs with no physics.

#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `toy_text::frozen_lake` for a tabular discrete MDP"
)]
pub mod blackjack;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `toy_text::frozen_lake` for a tabular discrete MDP"
)]
pub mod cliff_walking;
pub mod frozen_lake;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `toy_text::frozen_lake` for a tabular discrete MDP"
)]
pub mod taxi;

/// Error returned when a custom [`frozen_lake::FrozenMapSpec::Custom`] map fails validation,
/// or when random map generation exhausts its retry budget.
#[derive(Debug, thiserror::Error)]
pub enum MapError {
    /// A row has a different number of tiles than the first row.
    #[error("row {row} has length {got}, expected {expected}")]
    RowLengthMismatch {
        row: usize,
        got: usize,
        expected: usize,
    },
    /// The map does not contain exactly one `'S'` start tile.
    #[error("map must contain exactly one 'S' tile, found {0}")]
    WrongStartCount(usize),
    /// The map contains no `'G'` goal tiles.
    #[error("map must contain at least one 'G' tile, found {0}")]
    NoGoal(usize),
    /// BFS from start cannot reach any goal tile.
    #[error("goal is unreachable from start under BFS")]
    GoalUnreachable,
    /// A tile character is not one of `'S'`, `'F'`, `'H'`, `'G'`.
    #[error("invalid tile {ch:?} at ({row}, {col})")]
    InvalidTile { row: usize, col: usize, ch: char },
    /// The map has more cells than the observation's fixed shape can index.
    #[error("map has {cells} cells, more than the {max} an observation can index")]
    MapTooLarge { cells: usize, max: usize },
    /// Random map generation failed to produce a solvable map within the retry budget.
    #[error("failed to generate solvable random map within retry limit")]
    MaxRetriesExceeded,
    /// The supplied configuration failed [`Validate`](rlevo_core::config::Validate).
    #[error(transparent)]
    InvalidConfig(#[from] rlevo_core::config::ConfigError),
}
