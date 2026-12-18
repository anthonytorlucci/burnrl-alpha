//! FrozenLake-v1 environment.
//!
//! A grid-world where the agent walks across a frozen lake to reach a goal without falling into
//! holes. Supports `$4 \times 4$` and `$8 \times 8$` preset maps as well as custom or procedurally
//! generated layouts. Random maps are validated by BFS to ensure the goal is always reachable.
//!
//! ## Tile types
//!
//! | Char | Name   | Effect                                      |
//! |------|--------|---------------------------------------------|
//! | `S`  | Start  | Initial agent position (treated as frozen)  |
//! | `F`  | Frozen | Safe tile; episode continues                |
//! | `H`  | Hole   | Episode terminates with `reward_schedule.hole` |
//! | `G`  | Goal   | Episode terminates with `reward_schedule.goal` |
//!
//! ## Observation space
//!
//! Integer state id `$\text{row} \times \text{ncol} + \text{col}$` in
//! `$[0, \text{nrow} \times \text{ncol})$`.
//!
//! ## Action space
//!
//! Four discrete directions via [`FrozenLakeAction`]: `Left` (0), `Down` (1), `Right` (2), `Up` (3).
//!
//! ## Slippery mode
//!
//! When enabled, the intended direction succeeds with probability `success_rate` (default 1/3);
//! each perpendicular direction occurs with probability `$(1 - \text{success\_rate})/2$`.

use std::collections::VecDeque;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rlevo_core::action::{DiscreteAction, InvalidActionError};
use rlevo_core::base::{Action, Observation};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use rlevo_core::state::StateError;
use serde::{Deserialize, Serialize};

use crate::toy_text::MapError;
use rlevo_core::episode::EpisodeGuard;

// ── tile ──────────────────────────────────────────────────────────────────────

/// A single cell on the frozen-lake grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tile {
    /// Starting cell — treated as frozen during simulation.
    Start,
    /// Safe frozen surface — episode continues with the configured step reward.
    Frozen,
    /// Open hole — episode terminates on entry.
    Hole,
    /// Goal cell — episode terminates on entry with the goal reward.
    Goal,
}

impl TryFrom<char> for Tile {
    type Error = ();
    fn try_from(c: char) -> Result<Self, ()> {
        match c {
            'S' => Ok(Tile::Start),
            'F' => Ok(Tile::Frozen),
            'H' => Ok(Tile::Hole),
            'G' => Ok(Tile::Goal),
            _ => Err(()),
        }
    }
}

// ── preset maps ───────────────────────────────────────────────────────────────

/// Built-in preset map sizes for [`FrozenMapSpec::Preset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FrozenPreset {
    /// The classic `$4 \times 4$` map: `"SFFF" / "FHFH" / "FFFH" / "HFFG"`.
    Four4x4,
    /// The classic `$8 \times 8$` map with a longer path and more holes.
    Eight8x8,
}

const MAP_4X4: &[&str] = &["SFFF", "FHFH", "FFFH", "HFFG"];
const MAP_8X8: &[&str] = &[
    "SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG",
];

/// The most cells a map may have: the size [`FrozenLakeObservation::SHAPE`]
/// states, which a constant cannot vary by instance. Every `state_id` is
/// below it, and every row and column index fits the `u8` the state holds.
const MAX_CELLS: usize = 64;

// ── map spec (C2) ─────────────────────────────────────────────────────────────

/// Source specification for the frozen-lake grid.
///
/// Controls whether the environment uses a built-in preset, a user-supplied layout, or a
/// procedurally generated map. Random maps are regenerated on every call to `reset()`.
///
/// A map has at most 64 cells, the 8 by 8 of the larger preset, in any
/// arrangement of rows and columns. A larger `Custom` or `Random` map is
/// refused with [`MapError::MapTooLarge`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum FrozenMapSpec {
    /// One of the two canonical preset maps.
    Preset(FrozenPreset),
    /// A user-defined grid supplied as a `Vec` of row strings using `S`, `F`, `H`, `G`.
    Custom(Vec<String>),
    /// Procedurally generated map with BFS-guaranteed goal reachability.
    Random {
        /// Number of rows. With `ncol`, at least two cells: the start and
        /// the goal are different corners.
        nrow: usize,
        /// Number of columns.
        ncol: usize,
        /// Probability that an interior cell is frozen (not a hole). Range: `[0.0, 1.0]`.
        /// At `0.0` only a map of two cells, which has no interior, can be solved.
        frozen_prob: f32,
    },
}

impl Default for FrozenMapSpec {
    fn default() -> Self {
        FrozenMapSpec::Random {
            nrow: 8,
            ncol: 8,
            frozen_prob: 0.8,
        }
    }
}

// ── reward schedule ───────────────────────────────────────────────────────────

/// Per-tile reward values for [`FrozenLake`].
///
/// The default schedule matches Gymnasium: `+1.0` on goal, `0.0` on hole, `0.0` on frozen.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RewardSchedule {
    /// Reward issued when the agent reaches the goal tile.
    pub goal: f32,
    /// Reward issued when the agent falls into a hole.
    pub hole: f32,
    /// Reward issued for each step on a frozen tile.
    pub frozen: f32,
}

impl Default for RewardSchedule {
    fn default() -> Self {
        Self {
            goal: 1.0,
            hole: 0.0,
            frozen: 0.0,
        }
    }
}

// ── config ────────────────────────────────────────────────────────────────────

/// Configuration for the [`FrozenLake`] environment.
///
/// [`FrozenLakeConfig::default`] is the standard random `$8 \times 8$` slippery variant;
/// override fields with struct-update syntax.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::toy_text::frozen_lake::{FrozenLakeConfig, FrozenMapSpec, FrozenPreset};
///
/// let cfg = FrozenLakeConfig {
///     map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
///     is_slippery: false,
///     seed: 0,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FrozenLakeConfig {
    /// Grid source: preset, custom, or randomly generated.
    pub map: FrozenMapSpec,
    /// When `true`, slip transitions are applied using `success_rate`.
    pub is_slippery: bool,
    /// Probability of moving in the intended direction when `is_slippery` is `true`; the two
    /// perpendicular directions each receive `$(1 - \text{rate})/2$`. Default: `1/3`.
    pub success_rate: f32,
    /// Tile-specific reward values.
    pub reward_schedule: RewardSchedule,
    /// Seed used to initialise the RNG when the environment is created. Default: `0`.
    pub seed: u64,
}

impl Default for FrozenLakeConfig {
    fn default() -> Self {
        Self {
            map: FrozenMapSpec::default(),
            is_slippery: true,
            success_rate: 1.0 / 3.0,
            reward_schedule: RewardSchedule::default(),
            seed: 0,
        }
    }
}

impl Validate for FrozenLakeConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "FrozenLakeConfig";
        config::in_range(C, "success_rate", 0.0, 1.0, f64::from(self.success_rate))?;
        if let FrozenMapSpec::Random {
            nrow,
            ncol,
            frozen_prob,
        } = self.map
        {
            // The start is the first cell and the goal the last, so one cell
            // cannot hold both and no cell holds neither. The upper bound is
            // `MapError::MapTooLarge`, which a `Custom` map shares.
            config::at_least(C, "map", nrow.saturating_mul(ncol), 2)?;
            config::in_range(C, "map.frozen_prob", 0.0, 1.0, f64::from(frozen_prob))?;
        }
        Ok(())
    }
}

// ── resolved map ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct ResolvedMap {
    tiles: Vec<Tile>,
    nrow: usize,
    ncol: usize,
    start_pos: usize,
}

fn parse_map(rows: &[&str]) -> Result<ResolvedMap, MapError> {
    let nrow = rows.len();
    if nrow == 0 {
        return Err(MapError::WrongStartCount(0));
    }
    let ncol = rows[0].len();
    check_cell_count(nrow, ncol)?;
    let mut tiles = Vec::with_capacity(nrow * ncol);
    let mut starts = 0usize;
    let mut goals = 0usize;

    for (ri, row) in rows.iter().enumerate() {
        if row.len() != ncol {
            return Err(MapError::RowLengthMismatch {
                row: ri,
                got: row.len(),
                expected: ncol,
            });
        }
        for (ci, ch) in row.chars().enumerate() {
            match Tile::try_from(ch) {
                Ok(t) => {
                    if t == Tile::Start {
                        starts += 1;
                    }
                    if t == Tile::Goal {
                        goals += 1;
                    }
                    tiles.push(t);
                }
                Err(()) => {
                    return Err(MapError::InvalidTile {
                        row: ri,
                        col: ci,
                        ch,
                    });
                }
            }
        }
    }

    if starts != 1 {
        return Err(MapError::WrongStartCount(starts));
    }
    if goals == 0 {
        return Err(MapError::NoGoal(goals));
    }

    let start_pos = tiles.iter().position(|&t| t == Tile::Start).unwrap();
    bfs_reachable(&tiles, nrow, ncol, start_pos)?;

    Ok(ResolvedMap {
        tiles,
        nrow,
        ncol,
        start_pos,
    })
}

fn bfs_reachable(tiles: &[Tile], nrow: usize, ncol: usize, start: usize) -> Result<(), MapError> {
    let mut visited = vec![false; tiles.len()];
    let mut queue = VecDeque::new();
    queue.push_back(start);
    visited[start] = true;
    let mut goal_found = false;

    while let Some(idx) = queue.pop_front() {
        if tiles[idx] == Tile::Goal {
            goal_found = true;
        }
        if tiles[idx] == Tile::Hole {
            continue; // holes are passable in BFS but blocked in simulation
        }
        let row = idx / ncol;
        let col = idx % ncol;
        for (dr, dc) in [(!0usize, 0usize), (1, 0), (0, !0), (0, 1)] {
            let nr = row.wrapping_add(dr);
            let nc = col.wrapping_add(dc);
            if nr < nrow && nc < ncol {
                let ni = nr * ncol + nc;
                if !visited[ni] && tiles[ni] != Tile::Hole {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
        }
    }

    if goal_found {
        Ok(())
    } else {
        Err(MapError::GoalUnreachable)
    }
}

/// Refuses a map of more than [`MAX_CELLS`] cells, before anything of its
/// size is allocated. A product that overflows is reported as `usize::MAX`.
fn check_cell_count(nrow: usize, ncol: usize) -> Result<(), MapError> {
    let cells = nrow.saturating_mul(ncol);
    if cells > MAX_CELLS {
        return Err(MapError::MapTooLarge {
            cells,
            max: MAX_CELLS,
        });
    }
    Ok(())
}

/// Draws maps until one has a path from the start to the goal.
///
/// The caller has validated the config: at least two cells, and a
/// `frozen_prob` in `[0, 1]`.
fn generate_random_map(
    nrow: usize,
    ncol: usize,
    frozen_prob: f32,
    rng: &mut StdRng,
) -> Result<ResolvedMap, MapError> {
    const MAX_RETRIES: usize = 1000;
    check_cell_count(nrow, ncol)?;
    for _ in 0..MAX_RETRIES {
        let mut tiles = vec![Tile::Frozen; nrow * ncol];
        tiles[0] = Tile::Start;
        tiles[nrow * ncol - 1] = Tile::Goal;
        for tile in &mut tiles[1..nrow * ncol - 1] {
            if rng.random_range(0.0f32..1.0) >= frozen_prob {
                *tile = Tile::Hole;
            }
        }
        let start = 0;
        if bfs_reachable(&tiles, nrow, ncol, start).is_ok() {
            return Ok(ResolvedMap {
                tiles,
                nrow,
                ncol,
                start_pos: start,
            });
        }
    }
    Err(MapError::MaxRetriesExceeded)
}

// ── state / observation / action ──────────────────────────────────────────────

/// Full state: agent position plus the map dimensions needed for id encoding.
#[derive(Debug, Clone)]
pub struct FrozenLakeState {
    /// Current row index in `[0, nrow)`.
    pub row: u8,
    /// Current column index in `[0, ncol)`.
    pub col: u8,
    /// Total number of rows in the active map.
    pub nrow: u8,
    /// Total number of columns in the active map.
    pub ncol: u8,
}

impl FrozenLakeState {
    fn state_id(&self) -> u16 {
        u16::from(self.row) * u16::from(self.ncol) + u16::from(self.col)
    }
}

impl TryFrom<(u16, u8, u8)> for FrozenLakeState {
    type Error = StateError;
    fn try_from((id, nrow, ncol): (u16, u8, u8)) -> Result<Self, Self::Error> {
        let n = u16::from(nrow) * u16::from(ncol);
        if id >= n {
            return Err(StateError::InvalidData(format!(
                "FrozenLakeState id {id} out of [0,{n})"
            )));
        }
        Ok(FrozenLakeState {
            row: (id / u16::from(ncol)) as u8,
            col: (id % u16::from(ncol)) as u8,
            nrow,
            ncol,
        })
    }
}

/// Agent-visible observation: integer state id `$\text{row} \times \text{ncol} + \text{col}$`.
///
/// The shape constant is fixed at 64, even for smaller maps. No map has more
/// cells than that, so `state_id` is always below it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenLakeObservation {
    /// Linear index: `$\text{row} \times \text{ncol} + \text{col}$`.
    pub state_id: u16,
}

impl Observation for FrozenLakeObservation {
    const SHAPE: &'static [usize] = &[MAX_CELLS];
}

/// Four-direction action space matching Gymnasium's `FrozenLake` ordering.
///
/// Movements are clamped at grid boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrozenLakeAction {
    /// Move one column toward col 0 (west).
    Left = 0,
    /// Move one row toward the last row (south).
    Down = 1,
    /// Move one column toward the last column (east).
    Right = 2,
    /// Move one row toward row 0 (north).
    Up = 3,
}

impl Action for FrozenLakeAction {
    fn is_valid(&self) -> bool {
        true
    }
}

impl DiscreteAction for FrozenLakeAction {
    const ACTION_COUNT: usize = 4;

    /// Constructs an action from its zero-based index.
    ///
    /// Use [`Self::try_from_index`] (or the equivalent [`TryFrom<usize>`]
    /// implementation) when the index originates from data — a replay log, a
    /// deserialized trajectory, a mis-sized policy head — rather than from a
    /// trusted in-range computation such as an argmax over `ACTION_COUNT`
    /// logits.
    ///
    /// # Panics
    ///
    /// Panics if `index >= ACTION_COUNT`, per the
    /// [`DiscreteAction::from_index`] contract.
    fn from_index(index: usize) -> Self {
        Self::try_from_index(index).unwrap_or_else(|_| {
            panic!(
                "FrozenLakeAction index {index} out of range [0, {})",
                Self::ACTION_COUNT
            )
        })
    }

    fn to_index(&self) -> usize {
        *self as usize
    }
}

impl FrozenLakeAction {
    /// Constructs an action from its zero-based index, returning an error if
    /// `index` is out of range.
    ///
    /// This is the fallible counterpart to [`DiscreteAction::from_index`], for
    /// callers whose index comes from data (a replay log, a deserialized
    /// trajectory, a mis-sized policy head) rather than from a trusted
    /// in-range computation.
    ///
    /// The index order is Gymnasium's `FrozenLake` wire format — `Left` (0),
    /// `Down` (1), `Right` (2), `Up` (3) — which deliberately differs from the
    /// ordering used by sibling toy-text environments.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `index >= ACTION_COUNT`; the message
    /// names the offending index and the valid range.
    pub fn try_from_index(index: usize) -> Result<Self, InvalidActionError> {
        match index {
            0 => Ok(FrozenLakeAction::Left),
            1 => Ok(FrozenLakeAction::Down),
            2 => Ok(FrozenLakeAction::Right),
            3 => Ok(FrozenLakeAction::Up),
            _ => Err(InvalidActionError {
                message: format!(
                    "FrozenLakeAction index {index} out of range [0, {})",
                    Self::ACTION_COUNT
                ),
            }),
        }
    }

    fn perpendiculars(self) -> [FrozenLakeAction; 2] {
        match self {
            FrozenLakeAction::Left | FrozenLakeAction::Right => {
                [FrozenLakeAction::Down, FrozenLakeAction::Up]
            }
            FrozenLakeAction::Down | FrozenLakeAction::Up => {
                [FrozenLakeAction::Left, FrozenLakeAction::Right]
            }
        }
    }
}

impl TryFrom<usize> for FrozenLakeAction {
    type Error = InvalidActionError;

    /// Delegates to [`FrozenLakeAction::try_from_index`].
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `index >= ACTION_COUNT`.
    fn try_from(index: usize) -> Result<Self, Self::Error> {
        Self::try_from_index(index)
    }
}

fn apply_action(row: u8, col: u8, action: FrozenLakeAction, nrow: u8, ncol: u8) -> (u8, u8) {
    let (nr, nc) = match action {
        FrozenLakeAction::Left => (row, col.saturating_sub(1)),
        FrozenLakeAction::Right => (row, (col + 1).min(ncol - 1)),
        FrozenLakeAction::Down => ((row + 1).min(nrow - 1), col),
        FrozenLakeAction::Up => (row.saturating_sub(1), col),
    };
    (nr, nc)
}

// ── environment ───────────────────────────────────────────────────────────────

/// FrozenLake-v1 environment.
///
/// Construction is infallible via `new()` (uses default random `$8 \times 8$` map). For custom
/// maps, use `with_config(config)` which may return a [`MapError`].
///
/// # Episode lifecycle
///
/// Entering a `Hole` or `Goal` tile terminates the episode. The agent remains on
/// that tile, so an unguarded `step()` would walk it back onto a frozen
/// neighbour and report `Running` — resurrecting a finished episode. An
/// [`EpisodeGuard`] therefore rejects any `step()` taken after a done snapshot
/// with [`EnvironmentError::StepAfterEpisodeEnd`]; call
/// [`reset`](Environment::reset) to begin a new episode.
#[derive(Debug)]
pub struct FrozenLake {
    state: FrozenLakeState,
    map: ResolvedMap,
    config: FrozenLakeConfig,
    rng: StdRng,
    guard: EpisodeGuard,
}

impl FrozenLake {
    /// Creates a [`FrozenLake`] environment with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns [`MapError`] if the map cannot be constructed:
    ///
    /// - `Custom` maps: [`MapError::RowLengthMismatch`], [`MapError::WrongStartCount`],
    ///   [`MapError::NoGoal`], [`MapError::GoalUnreachable`], or [`MapError::InvalidTile`].
    /// - `Custom` and `Random` maps: [`MapError::MapTooLarge`] for more than 64 cells.
    /// - `Random` maps: [`MapError::MaxRetriesExceeded`] if 1000 attempts all produce
    ///   unreachable goals (unlikely at the default `frozen_prob = 0.8`).
    /// - Any map: [`MapError::InvalidConfig`] if `config` fails [`Validate`]
    ///   (`success_rate` outside `[0, 1]`; for a `Random` map, fewer than two
    ///   cells or a `frozen_prob` outside `[0, 1]`).
    pub fn with_config(config: FrozenLakeConfig) -> Result<Self, MapError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let map = Self::resolve_map(&config.map, &mut rng)?;
        let state = FrozenLakeState {
            row: (map.start_pos / map.ncol) as u8,
            col: (map.start_pos % map.ncol) as u8,
            nrow: map.nrow as u8,
            ncol: map.ncol as u8,
        };
        Ok(Self {
            state,
            map,
            config,
            rng,
            guard: EpisodeGuard::new(),
        })
    }

    fn resolve_map(spec: &FrozenMapSpec, rng: &mut StdRng) -> Result<ResolvedMap, MapError> {
        match spec {
            FrozenMapSpec::Preset(FrozenPreset::Four4x4) => parse_map(MAP_4X4),
            FrozenMapSpec::Preset(FrozenPreset::Eight8x8) => parse_map(MAP_8X8),
            FrozenMapSpec::Custom(rows) => {
                let refs: Vec<&str> = rows.iter().map(std::string::String::as_str).collect();
                parse_map(&refs)
            }
            FrozenMapSpec::Random {
                nrow,
                ncol,
                frozen_prob,
            } => generate_random_map(*nrow, *ncol, *frozen_prob, rng),
        }
    }

    fn tile_at(&self, row: u8, col: u8) -> Tile {
        self.map.tiles[row as usize * self.map.ncol + col as usize]
    }

    fn resolve_action(&mut self, action: FrozenLakeAction) -> FrozenLakeAction {
        if !self.config.is_slippery {
            return action;
        }
        let r = self.rng.random_range(0.0f32..1.0);
        let sr = self.config.success_rate;
        let perp_each = (1.0 - sr) / 2.0;
        if r < sr {
            action
        } else if r < sr + perp_each {
            action.perpendiculars()[0]
        } else {
            action.perpendiculars()[1]
        }
    }
}

impl Default for FrozenLake {
    fn default() -> Self {
        Self::with_config(FrozenLakeConfig::default()).expect("default random map must succeed")
    }
}

impl FrozenLake {
    /// Projects the current state onto its linear grid id, a pure function of
    /// the `(row, col)` position.
    fn observe(&self) -> FrozenLakeObservation {
        FrozenLakeObservation {
            state_id: self.state.state_id(),
        }
    }
}

impl Environment for FrozenLake {
    type ObservationType = FrozenLakeObservation;
    type ActionType = FrozenLakeAction;

    /// Starts a new episode: rebuilds the map (random specs only), places the
    /// agent on the start tile, and re-opens the [`EpisodeGuard`].
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::RenderFailed`] wrapping a [`MapError`] when a
    /// [`FrozenMapSpec::Random`] map cannot be regenerated. The guard is *not*
    /// re-opened in that case: the environment still holds the previous episode's
    /// map and agent position, so re-opening it would let a `step()` walk the
    /// agent off the terminal tile it is standing on — the very defect the guard
    /// exists to prevent. A failed reset leaves the episode closed; the caller
    /// must reset successfully before stepping again.
    fn reset(&mut self) -> Result<Snapshot<FrozenLakeObservation>, EnvironmentError> {
        // Regenerate map for random spec; reuse preset/custom maps.
        if let FrozenMapSpec::Random {
            nrow,
            ncol,
            frozen_prob,
        } = &self.config.map.clone()
        {
            self.map = generate_random_map(*nrow, *ncol, *frozen_prob, &mut self.rng)
                .map_err(|e| EnvironmentError::RenderFailed(e.to_string()))?;
        }
        self.state = FrozenLakeState {
            row: (self.map.start_pos / self.map.ncol) as u8,
            col: (self.map.start_pos % self.map.ncol) as u8,
            nrow: self.map.nrow as u8,
            ncol: self.map.ncol as u8,
        };
        // Only after the reset has actually succeeded.
        self.guard.reset();
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    /// Moves the agent one tile, terminating on a `Hole` or `Goal`.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode already
    /// ended. The check is the first statement, before any state mutation and
    /// before `resolve_action` draws from the RNG,
    /// so a rejected call leaves both the agent position and the slip stream
    /// untouched — a rejected step must not perturb a seeded run.
    fn step(
        &mut self,
        action: FrozenLakeAction,
    ) -> Result<Snapshot<FrozenLakeObservation>, EnvironmentError> {
        self.guard.check()?;

        let effective = self.resolve_action(action);
        let (nr, nc) = apply_action(
            self.state.row,
            self.state.col,
            effective,
            self.state.nrow,
            self.state.ncol,
        );
        self.state.row = nr;
        self.state.col = nc;

        let tile = self.tile_at(nr, nc);
        let obs = self.observe();
        // Build the snapshot once, then record its own status — no `match` arm
        // can return without the guard seeing what it emitted.
        let snapshot = match tile {
            Tile::Hole => Snapshot::terminated(obs, ScalarReward(self.config.reward_schedule.hole)),
            Tile::Goal => Snapshot::terminated(obs, ScalarReward(self.config.reward_schedule.goal)),
            _ => Snapshot::running(obs, ScalarReward(self.config.reward_schedule.frozen)),
        };
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

/// Draws the lake, `+y` up, one unit per cell, row 0 at the top: a tile per
/// cell in a part per kind (`tiles/start`, `tiles/frozen`, `tiles/hole`,
/// `tiles/goal`), and the agent as the point `agent`.
impl rlevo_core::render::SceneSource for FrozenLake {
    fn scene(&self) -> rlevo_core::render::Scene {
        use crate::grids::core::render::{cell_centre, cell_tile};
        use rlevo_core::render::{Point2, Rect, Scene};

        let (nrow, ncol) = (self.map.nrow, self.map.ncol);
        let index = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
        let mut kinds: [(&str, Vec<Rect>); 4] = [
            ("tiles/start", Vec::new()),
            ("tiles/frozen", Vec::new()),
            ("tiles/hole", Vec::new()),
            ("tiles/goal", Vec::new()),
        ];
        for (i, tile) in self.map.tiles.iter().enumerate() {
            let kind = match tile {
                Tile::Start => 0,
                Tile::Frozen => 1,
                Tile::Hole => 2,
                Tile::Goal => 3,
            };
            kinds[kind]
                .1
                .push(cell_tile(nrow, index(i % ncol), index(i / ncol)));
        }
        let mut scene = Scene::new();
        for (part, tiles) in kinds {
            if !tiles.is_empty() {
                scene = scene.with_boxes(part, tiles);
            }
        }
        let side = |n: usize| f32::from(u16::try_from(n).unwrap_or(u16::MAX));
        scene
            .with_points(
                "agent",
                [cell_centre(
                    nrow,
                    i32::from(self.state.col),
                    i32::from(self.state.row),
                )],
            )
            .with_bounds(Rect::new(
                Point2::new(0.0, 0.0),
                Point2::new(side(ncol), side(nrow)),
            ))
    }
}

#[cfg(test)]
/// Unit tests for [`FrozenLake`], covering map validation, tile transitions,
/// reward customisation, slippery distributions, random map generation, and determinism.
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn default_config_validates() {
        assert!(FrozenLakeConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_out_of_range_success_rate() {
        let bad = FrozenLakeConfig {
            success_rate: 1.5,
            ..Default::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "success_rate");
    }

    fn random(nrow: usize, ncol: usize, frozen_prob: f32) -> FrozenLakeConfig {
        FrozenLakeConfig {
            map: FrozenMapSpec::Random {
                nrow,
                ncol,
                frozen_prob,
            },
            is_slippery: false,
            ..Default::default()
        }
    }

    /// A random map needs a cell for the start and another for the goal.
    /// Fewer used to panic on a slice or an index.
    #[test]
    fn a_random_map_of_fewer_than_two_cells_is_refused() {
        for (nrow, ncol) in [(1, 1), (0, 0), (0, 3), (3, 0)] {
            let cfg = random(nrow, ncol, 0.8);
            assert_eq!(cfg.validate().unwrap_err().field, "map", "{nrow}x{ncol}");
            assert!(
                matches!(
                    FrozenLake::with_config(cfg),
                    Err(MapError::InvalidConfig(_))
                ),
                "{nrow}x{ncol}"
            );
        }
    }

    #[test]
    fn a_random_map_of_two_cells_builds() {
        for (nrow, ncol) in [(1, 2), (2, 1)] {
            // No interior cell, so even `frozen_prob = 0` is solvable.
            let mut env = FrozenLake::with_config(random(nrow, ncol, 0.0)).unwrap();
            assert_eq!(env.reset().unwrap().observation.state_id, 0);
        }
    }

    #[test]
    fn frozen_prob_outside_the_unit_interval_is_refused() {
        for p in [-0.5, 1.5, -f32::EPSILON, f32::NAN, f32::INFINITY] {
            let cfg = random(4, 4, p);
            assert_eq!(cfg.validate().unwrap_err().field, "map.frozen_prob", "{p}");
            assert!(matches!(
                FrozenLake::with_config(cfg),
                Err(MapError::InvalidConfig(_))
            ));
        }
        for p in [0.0, 0.5, 1.0] {
            assert!(random(4, 4, p).validate().is_ok(), "{p}");
        }
    }

    #[test]
    fn a_map_of_more_than_64_cells_is_refused() {
        for (nrow, ncol) in [(10, 10), (1, 65), (65, 1), (5, 13), (usize::MAX, 2)] {
            let cells = nrow.saturating_mul(ncol);
            match FrozenLake::with_config(random(nrow, ncol, 1.0)) {
                Err(MapError::MapTooLarge {
                    cells: got,
                    max: 64,
                }) => assert_eq!(got, cells),
                other => panic!("{nrow}x{ncol}: expected MapTooLarge, got {other:?}"),
            }
        }
        // A custom map goes through `parse_map`, with its own check.
        let mut rows = vec!["F".repeat(13); 5];
        rows[0].replace_range(0..1, "S");
        rows[4].replace_range(12..13, "G");
        let cfg = FrozenLakeConfig {
            map: FrozenMapSpec::Custom(rows),
            ..Default::default()
        };
        assert!(matches!(
            FrozenLake::with_config(cfg),
            Err(MapError::MapTooLarge { cells: 65, max: 64 })
        ));
    }

    /// 64 cells in any arrangement build, and every `state_id` on the way to
    /// the far corner is below the shape the observation states.
    #[test]
    fn a_map_of_64_cells_keeps_every_state_id_below_the_shape() {
        for (nrow, ncol) in [(8, 8), (1, 64), (64, 1), (4, 16), (16, 4)] {
            let mut env = FrozenLake::with_config(random(nrow, ncol, 1.0)).unwrap();
            let mut last = env.reset().unwrap();
            for _ in 1..nrow {
                last = env.step(FrozenLakeAction::Down).unwrap();
                assert!(usize::from(last.observation.state_id) < FrozenLakeObservation::SHAPE[0]);
            }
            for _ in 1..ncol {
                last = env.step(FrozenLakeAction::Right).unwrap();
                assert!(usize::from(last.observation.state_id) < FrozenLakeObservation::SHAPE[0]);
            }
            assert_eq!(last.observation.state_id, 63, "{nrow}x{ncol}");
            assert!(last.status.is_done(), "{nrow}x{ncol} must end on the goal");
        }
    }

    fn four_env() -> FrozenLake {
        FrozenLake::with_config(FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
            is_slippery: false,
            seed: 0,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    /// Verifies the discrete action count matches the four-direction action space.
    fn action_count() {
        assert_eq!(FrozenLakeAction::ACTION_COUNT, 4);
    }

    #[test]
    /// Verifies `from_index` and `to_index` are inverses for all valid action indices.
    fn action_roundtrip() {
        for i in 0..FrozenLakeAction::ACTION_COUNT {
            assert_eq!(FrozenLakeAction::from_index(i).to_index(), i);
        }
    }

    #[test]
    fn index_bindings_are_canonical() {
        // Literal, not a loop: `action_roundtrip` is self-referential and still
        // passes if the variant order is shuffled. These pin each index to a
        // named variant — and this enum's Gymnasium order (Left, Down, Right,
        // Up) deliberately differs from its CliffWalking sibling's, so a
        // "harmonizing" reorder is a live hazard.
        assert_eq!(FrozenLakeAction::from_index(0), FrozenLakeAction::Left);
        assert_eq!(FrozenLakeAction::from_index(1), FrozenLakeAction::Down);
        assert_eq!(FrozenLakeAction::from_index(2), FrozenLakeAction::Right);
        assert_eq!(FrozenLakeAction::from_index(3), FrozenLakeAction::Up);
    }

    #[test]
    fn to_index_values_are_canonical() {
        assert_eq!(FrozenLakeAction::Left.to_index(), 0);
        assert_eq!(FrozenLakeAction::Down.to_index(), 1);
        assert_eq!(FrozenLakeAction::Right.to_index(), 2);
        assert_eq!(FrozenLakeAction::Up.to_index(), 3);
    }

    #[test]
    #[should_panic(expected = "FrozenLakeAction index 4 out of range [0, 4)")]
    fn from_index_out_of_range_panics() {
        let _ = FrozenLakeAction::from_index(4);
    }

    // A separate test from the one above: a `#[should_panic]` body unwinds at
    // the first panic, so one body cannot exercise both inputs.
    #[test]
    #[should_panic(expected = "out of range [0, 4)")]
    fn from_index_usize_max_panics() {
        let _ = FrozenLakeAction::from_index(usize::MAX);
    }

    #[test]
    fn try_from_index_accepts_every_valid_index() {
        for i in 0..FrozenLakeAction::ACTION_COUNT {
            assert_eq!(
                FrozenLakeAction::try_from_index(i),
                Ok(FrozenLakeAction::from_index(i))
            );
        }
    }

    #[test]
    fn try_from_index_rejects_out_of_range() {
        let err = FrozenLakeAction::try_from_index(4).expect_err("index 4 is out of range");
        assert!(err.to_string().contains("index 4"), "message was {err}");

        let err =
            FrozenLakeAction::try_from_index(usize::MAX).expect_err("usize::MAX is out of range");
        assert!(
            err.to_string().contains(&usize::MAX.to_string()),
            "message was {err}"
        );
    }

    #[test]
    fn try_from_matches_inherent_method() {
        assert_eq!(
            FrozenLakeAction::try_from(1usize),
            FrozenLakeAction::try_from_index(1)
        );
        assert_eq!(
            FrozenLakeAction::try_from(1usize),
            Ok(FrozenLakeAction::Down)
        );
        assert_eq!(
            FrozenLakeAction::try_from(usize::MAX),
            FrozenLakeAction::try_from_index(usize::MAX)
        );
        assert!(FrozenLakeAction::try_from(4usize).is_err());
    }

    #[test]
    /// Verifies the `$4 \times 4$` preset map has exactly 16 cells.
    fn four_by_four_has_16_states() {
        let env = four_env();
        assert_eq!(env.map.nrow * env.map.ncol, 16);
    }

    #[test]
    /// Verifies the `$4 \times 4$` preset has start at index 0 and goal at index 15.
    fn default_start_is_0_goal_is_15() {
        let env = four_env();
        assert_eq!(env.map.start_pos, 0);
        assert_eq!(env.map.tiles[15], Tile::Goal);
    }

    #[test]
    /// Verifies the observation shape is fixed at 64 (`$8 \times 8$` max).
    fn obs_shape() {
        assert_eq!(FrozenLakeObservation::SHAPE, [64]);
    }

    #[test]
    /// Verifies that navigating to the goal terminates the episode with reward +1.
    fn reached_goal_terminates() {
        let mut env = four_env();
        env.reset().unwrap();
        // Navigate to (3,3) from (0,0) in the 4x4 map deterministically. Path:
        // `$\text{Down}\times 3$`, `$\text{Right}\times 3$` (avoiding holes at
        // (1,1),(1,3),(2,3),(3,0)). A safe route in SFFF/FHFH/FFFH/HFFG:
        // (0,0)→(1,0)→(2,0)→(2,1)→(2,2)→(3,2)→(3,3)
        let path = [
            FrozenLakeAction::Down,
            FrozenLakeAction::Down,
            FrozenLakeAction::Right,
            FrozenLakeAction::Right,
            FrozenLakeAction::Down,
            FrozenLakeAction::Right,
        ];
        let mut last_snap = None;
        for &a in &path {
            let snap = env.step(a).unwrap();
            if snap.status.is_done() {
                last_snap = Some(snap);
                break;
            }
            last_snap = Some(snap);
        }
        let snap = last_snap.unwrap();
        assert!(snap.status.is_terminated(), "goal must terminate");
        let r: f32 = (snap.reward).into();
        assert!((r - 1.0).abs() < 1e-6, "goal reward must be 1.0, got {r}");
    }

    #[test]
    /// Verifies that stepping into a hole terminates the episode with the default hole reward.
    fn stepped_into_hole_terminates() {
        let mut env = four_env();
        env.reset().unwrap();
        // (0,0) → Down → (1,0). (1,0) is 'F'. → Right → (1,1) is 'H'.
        env.step(FrozenLakeAction::Down).unwrap();
        let snap = env.step(FrozenLakeAction::Right).unwrap();
        assert!(snap.status.is_terminated(), "hole must terminate");
        let r: f32 = (snap.reward).into();
        assert_eq!(r, 0.0, "default hole reward is 0.0");
    }

    #[test]
    /// Verifies that a custom [`RewardSchedule`] is applied correctly on hole entry.
    fn reward_schedule_customisable() {
        let cfg = FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
            is_slippery: false,
            reward_schedule: RewardSchedule {
                goal: 100.0,
                hole: -10.0,
                frozen: 0.0,
            },
            seed: 0,
            ..Default::default()
        };
        let mut env = FrozenLake::with_config(cfg).unwrap();
        env.reset().unwrap();
        // Step into hole at (1,1): Down then Right.
        env.step(FrozenLakeAction::Down).unwrap();
        let snap = env.step(FrozenLakeAction::Right).unwrap();
        let r: f32 = (snap.reward).into();
        assert!(
            (r - (-10.0)).abs() < 1e-6,
            "custom hole reward -10.0, got {r}"
        );
    }

    #[test]
    /// Verifies that 100 randomly generated `$8 \times 8$` maps all contain a reachable goal.
    fn generate_random_map_is_solvable() {
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..100 {
            let m = generate_random_map(8, 8, 0.8, &mut rng).unwrap();
            assert_eq!(m.nrow * m.ncol, 64);
        }
    }

    #[test]
    /// Verifies that slippery-mode movement frequency matches `success_rate = 1/3`.
    fn slippery_mean_direction_differs_from_action() {
        let cfg = FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Eight8x8),
            is_slippery: true,
            success_rate: 1.0 / 3.0,
            seed: 7,
            ..Default::default()
        };
        let mut env = FrozenLake::with_config(cfg).unwrap();
        env.reset().unwrap();

        let n = 10_000u32;
        let mut right_count = 0u32;
        for _ in 0..n {
            // This is a slip-distribution harness, not an episode: it places the
            // agent by hand, so it must re-open the episode by hand too. The
            // intended Right lands on the hole at (2,3), which ends the episode
            // — without this the guard would (correctly) reject the next step.
            // `guard.reset()` rather than `reset()` because the latter would also
            // move the agent back to the start tile we are about to overwrite.
            env.guard.reset();
            env.state = FrozenLakeState {
                row: 2,
                col: 2,
                nrow: 8,
                ncol: 8,
            };
            env.step(FrozenLakeAction::Right).unwrap();
            if env.state.col == 3 {
                right_count += 1;
            }
        }
        let p = right_count as f32 / n as f32;
        // With success_rate = 1/3, expected p `$\approx 1/3$`.
        let tol = 3.0 * ((1.0f32 / 3.0) * (2.0 / 3.0) / n as f32).sqrt();
        assert!((p - 1.0 / 3.0).abs() < tol, "slippery p={p}, expected ≈1/3");
    }

    #[test]
    /// Verifies the slip distribution at `success_rate = 0.75` (75% intended, 12.5% each perpendicular).
    fn success_rate_distribution_at_0_75() {
        let cfg = FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Eight8x8),
            is_slippery: true,
            success_rate: 0.75,
            seed: 13,
            ..Default::default()
        };
        let mut env = FrozenLake::with_config(cfg).unwrap();
        env.reset().unwrap();

        let n = 10_000u32;
        let (mut intended, mut perp1, mut perp2) = (0u32, 0u32, 0u32);
        for _ in 0..n {
            // Same hand-placed harness as above; (4,4)'s neighbours happen to be
            // all frozen, but re-opening the episode keeps the harness correct
            // independently of the tiles it lands on.
            env.guard.reset();
            env.state = FrozenLakeState {
                row: 4,
                col: 4,
                nrow: 8,
                ncol: 8,
            };
            env.step(FrozenLakeAction::Right).unwrap();
            match (env.state.row, env.state.col) {
                (4, 5) => intended += 1,
                (3, 4) => perp1 += 1,
                (5, 4) => perp2 += 1,
                _ => {}
            }
        }
        let p_int = intended as f32 / n as f32;
        let p_p1 = perp1 as f32 / n as f32;
        let p_p2 = perp2 as f32 / n as f32;
        let tol = 4.0 * (0.125f32 * 0.875 / n as f32).sqrt();
        assert!((p_int - 0.75).abs() < tol * 2.0, "intended p={p_int}");
        assert!((p_p1 - 0.125).abs() < tol, "perp1 p={p_p1}");
        assert!((p_p2 - 0.125).abs() < tol, "perp2 p={p_p2}");
    }

    #[test]
    /// Verifies that two slippery environments seeded identically produce the same cumulative reward.
    fn determinism() {
        let cfg = FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
            is_slippery: true,
            seed: 21,
            ..Default::default()
        };
        let run = || {
            let mut env = FrozenLake::with_config(cfg.clone()).unwrap();
            let mut total = 0.0_f32;
            for _ in 0..5 {
                env.reset().unwrap();
                for _ in 0..20 {
                    let snap = env.step(FrozenLakeAction::Right).unwrap();
                    let r: f32 = (snap.reward).into();
                    total += r;
                    if snap.status.is_done() {
                        break;
                    }
                }
            }
            total
        };
        assert!((run() - run()).abs() < 1e-5, "determinism check failed");
    }

    // ── post-terminal step guard ─────────────────────────────────────────────
    //
    // Before this guard, `FrozenLake` tracked no `done` state at all: on termination the agent is
    // left standing *on* the Hole/Goal tile, and an unguarded `step()` would walk it back off onto
    // a frozen neighbour, report `Running`, and keep paying out rewards — resurrecting a finished
    // episode, including the possibility of re-triggering a fresh "fell in a hole" or "reached
    // goal" transition on a later step. `EpisodeGuard` closes that hole — `step()` calls
    // `guard.check()` first and short-circuits with `StepAfterEpisodeEnd` once terminated, then
    // `guard.record(status)` from the emitted snapshot so the guard and the snapshot can never
    // disagree (see `EpisodeGuard`, ADR 0044). All of these use the non-slippery `$4 \times 4$`
    // preset so the terminal tile is reached deterministically.

    #[test]
    /// Verifies a `step()` after falling into a hole is rejected, and that the
    /// rejected step leaves the agent on the hole tile.
    fn test_frozen_lake_step_after_hole_is_rejected() {
        use crate::episode::assert_rejects_post_terminal_step;

        let mut env = four_env();
        assert_rejects_post_terminal_step(
            &mut env,
            |env| {
                env.reset().expect("reset on the 4x4 preset must succeed");
                env.step(FrozenLakeAction::Down)
                    .expect("(0,0) → Down → (1,0) is frozen");
                env.step(FrozenLakeAction::Right)
                    .expect("(1,0) → Right → (1,1) is a hole")
            },
            // Legal action, illegal call sequence: Up would walk the agent out of
            // the hole to the frozen (0,1) were the episode not already over.
            FrozenLakeAction::Up,
        );

        assert_eq!(
            (env.state.row, env.state.col),
            (1, 1),
            "the rejected step must leave the agent in the hole, not walk it out"
        );
    }

    #[test]
    /// Verifies a `step()` after reaching the goal is rejected, and that the
    /// rejected step leaves the agent on the goal tile.
    fn test_frozen_lake_step_after_goal_is_rejected() {
        use crate::episode::assert_rejects_post_terminal_step;

        let mut env = four_env();
        assert_rejects_post_terminal_step(
            &mut env,
            |env| {
                env.reset().expect("reset on the 4x4 preset must succeed");
                // (0,0)→(1,0)→(2,0)→(2,1)→(2,2)→(3,2)→(3,3), the goal.
                let path = [
                    FrozenLakeAction::Down,
                    FrozenLakeAction::Down,
                    FrozenLakeAction::Right,
                    FrozenLakeAction::Right,
                    FrozenLakeAction::Down,
                ];
                for &a in &path {
                    let snap = env.step(a).expect("the route to the goal is all frozen");
                    assert!(
                        !snap.status.is_done(),
                        "the route to the goal must not terminate"
                    );
                }
                env.step(FrozenLakeAction::Right)
                    .expect("(3,2) → Right → (3,3) is the goal")
            },
            // Legal action, illegal call sequence: Left would walk the agent off
            // the goal back to the frozen (3,2).
            FrozenLakeAction::Left,
        );

        assert_eq!(
            (env.state.row, env.state.col),
            (3, 3),
            "the rejected step must leave the agent on the goal, not walk it off"
        );
    }

    #[test]
    /// Verifies `reset()` re-opens an environment whose episode has terminated.
    fn test_frozen_lake_reset_reopens_terminated_episode() {
        let mut env = four_env();
        env.reset().expect("reset on the 4x4 preset must succeed");
        env.step(FrozenLakeAction::Down)
            .expect("(0,0) → Down → (1,0) is frozen");
        let snap = env
            .step(FrozenLakeAction::Right)
            .expect("(1,0) → Right → (1,1) is a hole");
        assert!(
            snap.status.is_terminated(),
            "falling into a hole must terminate"
        );
        assert!(
            env.step(FrozenLakeAction::Up).is_err(),
            "the episode has ended; a further step must be rejected"
        );

        env.reset().expect("reset must re-open the environment");
        let snap = env
            .step(FrozenLakeAction::Right)
            .expect("reset() must re-open the episode for stepping");
        assert!(
            !snap.status.is_done(),
            "a re-opened episode steps onto the frozen (0,1) and keeps running"
        );
        assert_eq!(
            (env.state.row, env.state.col),
            (0, 1),
            "the new episode must start from the start tile, not the hole"
        );
    }

    #[test]
    /// Verifies a rejected post-terminal `step()` draws nothing from the slip RNG.
    ///
    /// `guard.check()?` runs before `resolve_action`, so a rejected call cannot
    /// advance the RNG stream; were the check placed after the draw, a rejected
    /// step would silently desynchronise every subsequent episode of a seeded run.
    fn test_frozen_lake_rejected_step_does_not_advance_rng() {
        fn slippery_env() -> FrozenLake {
            FrozenLake::with_config(FrozenLakeConfig {
                map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
                is_slippery: true,
                seed: 21,
                ..Default::default()
            })
            .expect("the 4x4 preset must build")
        }

        /// Walks Right until the episode ends (slips make this terminate quickly).
        fn drive_to_done(env: &mut FrozenLake) {
            env.reset().expect("reset must succeed");
            for _ in 0..500 {
                let snap = env
                    .step(FrozenLakeAction::Right)
                    .expect("stepping a running episode must succeed");
                if snap.status.is_done() {
                    return;
                }
            }
            panic!("a slippery 4x4 walk must reach a hole or the goal within 500 steps");
        }

        /// Records the agent's path over one fresh episode.
        fn next_episode_path(env: &mut FrozenLake) -> Vec<(u8, u8)> {
            env.reset().expect("reset must succeed");
            let mut path = Vec::new();
            for _ in 0..500 {
                let snap = env
                    .step(FrozenLakeAction::Right)
                    .expect("stepping a running episode must succeed");
                path.push((env.state.row, env.state.col));
                if snap.status.is_done() {
                    break;
                }
            }
            path
        }

        // Identical seeds, identically driven to termination: the two RNG streams
        // are in the same position.
        let mut untouched = slippery_env();
        drive_to_done(&mut untouched);

        let mut rejected = slippery_env();
        drive_to_done(&mut rejected);
        assert!(
            rejected.step(FrozenLakeAction::Right).is_err(),
            "the episode has ended; a further step must be rejected"
        );

        // The rejected step is the only difference between the two environments.
        assert_eq!(
            next_episode_path(&mut untouched),
            next_episode_path(&mut rejected),
            "a rejected step must not consume a slip draw: the next episode must replay identically"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    // Cell centres are integers plus 0.5: exact.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, Rect, SceneSource};

    use super::{FrozenLake, FrozenLakeConfig, FrozenMapSpec, FrozenPreset};

    fn centres(env: &FrozenLake, part: &str) -> Vec<Point2> {
        match env
            .scene()
            .parts()
            .find(|(n, _)| *n == part)
            .map(|(_, p)| p)
        {
            Some(Primitive::Boxes { boxes, .. }) => boxes
                .iter()
                .map(|b: &Rect| {
                    Point2::new(
                        f32::midpoint(b.min().x, b.max().x),
                        f32::midpoint(b.min().y, b.max().y),
                    )
                })
                .collect(),
            Some(Primitive::Points { positions, .. }) => positions.clone(),
            other => panic!("{part}: {other:?}"),
        }
    }

    /// The 4 × 4 map `SFFF / FHFH / FFFH / HFFG` is drawn with its four holes
    /// where the map has them, row 0 at the top, and the agent on the start.
    #[test]
    fn holes_are_drawn_where_the_map_has_them() {
        let mut env = FrozenLake::with_config(FrozenLakeConfig {
            map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
            is_slippery: false,
            seed: 0,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset");
        let holes = centres(&env, "tiles/hole");
        let expected = [(1, 1), (1, 3), (2, 3), (3, 0)].map(|(row, col): (u8, u8)| {
            Point2::new(f32::from(col) + 0.5, 4.0 - f32::from(row) - 0.5)
        });
        assert_eq!(holes, expected);
        assert_eq!(centres(&env, "tiles/start"), [Point2::new(0.5, 3.5)]);
        assert_eq!(centres(&env, "tiles/goal"), [Point2::new(3.5, 0.5)]);
        assert_eq!(centres(&env, "tiles/frozen").len(), 10);
        assert_eq!(centres(&env, "agent"), [Point2::new(0.5, 3.5)]);
    }
}
