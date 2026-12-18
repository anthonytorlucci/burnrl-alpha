//! CliffWalking-v1 environment.
//!
//! A `$4 \times 12$` grid-world where the agent navigates from a fixed start to a fixed goal while
//! avoiding a cliff that lines the bottom row. The environment is deterministic by default; enable
//! `is_slippery` for stochastic transitions.
//!
//! ## Layout
//!
//! ```text
//! o o o o o o o o o o o o
//! o o o o o o o o o o o o
//! o o o o o o o o o o o o
//! S C C C C C C C C C C G   (row 3)
//! ```
//!
//! - **S** — start `(3, 0)`
//! - **G** — goal `(3, 11)`
//! - **C** — cliff `(3, 1..=10)`
//!
//! ## Reward
//!
//! | Event          | Reward |
//! |----------------|--------|
//! | Step onto cliff | `$-100$` (teleports to start; episode continues) |
//! | Any other step  | `$-1$`   |
//! | Goal step       | `$-1$` (terminates) |
//!
//! ## Episode lifecycle
//!
//! Only the goal terminates. Falling off the cliff is a *penalty*, not a terminal:
//! the agent is teleported back to the start and the episode continues. Once the goal
//! terminates the episode, a further [`Environment::step`] returns
//! [`EnvironmentError::StepAfterEpisodeEnd`] — call [`Environment::reset`] first.
//!
//! ## Observation space
//!
//! Integer state id in `[0, 48)` encoded as `$\text{row} \times 12 + \text{col}$`.
//!
//! ## Action space
//!
//! Four discrete directions via [`CliffWalkingAction`]: `Up` (0), `Right` (1), `Down` (2), `Left` (3).
//!
//! ## Slippery mode
//!
//! When enabled, intended direction succeeds with probability 1/3; each of the two
//! perpendicular directions occurs with probability 1/3.

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rlevo_core::action::{DiscreteAction, InvalidActionError};
use rlevo_core::base::{Action, Observation};
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::reward::ScalarReward;
use rlevo_core::state::StateError;
use serde::{Deserialize, Serialize};

const NROW: u8 = 4;
const NCOL: u8 = 12;
const START: (u8, u8) = (NROW - 1, 0);
const GOAL: (u8, u8) = (NROW - 1, NCOL - 1);

// ── config ────────────────────────────────────────────────────────────────────

/// Configuration for the [`CliffWalking`] environment.
///
/// Build with [`CliffWalkingConfig::default`] for the standard deterministic variant, or set
/// slipperiness and the RNG seed in a struct literal.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::toy_text::cliff_walking::CliffWalkingConfig;
///
/// let cfg = CliffWalkingConfig {
///     is_slippery: true,
///     seed: 7,
/// };
/// ```
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CliffWalkingConfig {
    /// When `true`, intended direction succeeds with probability 1/3; each perpendicular
    /// direction occurs with probability 1/3.
    pub is_slippery: bool,
    /// Seed used to initialise the RNG when the environment is created. Default: `0`.
    pub seed: u64,
}

impl Validate for CliffWalkingConfig {
    /// [`CliffWalkingConfig`] carries only a boolean toggle and a seed, so it
    /// has no numeric invariant to check; validation always succeeds.
    fn validate(&self) -> Result<(), ConfigError> {
        Ok(())
    }
}

// ── state ─────────────────────────────────────────────────────────────────────

/// Full state: grid position `(row, col)` in a `$4 \times 12$` grid.
#[derive(Debug, Clone)]
pub struct CliffWalkingState {
    /// Row index in `[0, 4)`, where row 3 contains the cliff and the goal.
    pub row: u8,
    /// Column index in `[0, 12)`.
    pub col: u8,
}

impl CliffWalkingState {
    fn state_id(&self) -> u16 {
        u16::from(self.row) * u16::from(NCOL) + u16::from(self.col)
    }
}

impl TryFrom<u16> for CliffWalkingState {
    type Error = StateError;
    fn try_from(id: u16) -> Result<Self, Self::Error> {
        let n = u16::from(NROW) * u16::from(NCOL);
        if id >= n {
            return Err(StateError::InvalidData(format!(
                "CliffWalkingState id {id} out of range [0, {n})"
            )));
        }
        Ok(CliffWalkingState {
            row: (id / u16::from(NCOL)) as u8,
            col: (id % u16::from(NCOL)) as u8,
        })
    }
}

impl From<CliffWalkingState> for u16 {
    fn from(s: CliffWalkingState) -> u16 {
        s.state_id()
    }
}

// ── observation ───────────────────────────────────────────────────────────────

/// Agent-visible observation: integer state id in `[0, 48)`.
///
/// Encoded as `$\text{row} \times 12 + \text{col}$`. Convertible to/from [`CliffWalkingState`] via
/// `TryFrom<u16>` / `From<CliffWalkingState>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliffWalkingObservation {
    /// Linear grid index: `$\text{row} \times \text{NCOL} + \text{col}$`.
    pub state_id: u16,
}

impl Observation for CliffWalkingObservation {
    const SHAPE: &'static [usize] = &[NROW as usize * NCOL as usize];
}

// ── action ────────────────────────────────────────────────────────────────────

/// Four-direction action space for grid navigation.
///
/// Movements are clamped at grid boundaries — attempting to leave the grid is a no-op that still
/// costs `$-1$`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliffWalkingAction {
    /// Move one row toward row 0 (north).
    Up = 0,
    /// Move one column toward col 11 (east).
    Right = 1,
    /// Move one row toward row 3 (south).
    Down = 2,
    /// Move one column toward col 0 (west).
    Left = 3,
}

impl Action for CliffWalkingAction {
    fn is_valid(&self) -> bool {
        true
    }
}

impl DiscreteAction for CliffWalkingAction {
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
        // The error's own `Display` prefixes "Invalid action:", which would
        // read as noise in a panic message; the wording is otherwise identical.
        Self::try_from_index(index).unwrap_or_else(|_| {
            panic!(
                "CliffWalkingAction index {index} out of range [0, {})",
                Self::ACTION_COUNT
            )
        })
    }

    fn to_index(&self) -> usize {
        *self as usize
    }
}

impl CliffWalkingAction {
    /// Constructs an action from its zero-based index, returning an error if
    /// `index` is out of range.
    ///
    /// This is the fallible counterpart to [`DiscreteAction::from_index`], for
    /// callers whose index comes from data (a replay log, a deserialized
    /// trajectory, a mis-sized policy head) rather than from a trusted in-range
    /// computation.
    ///
    /// The index order is the Gymnasium wire format — `Up` (0), `Right` (1),
    /// `Down` (2), `Left` (3) — and deliberately differs from the sibling
    /// `FrozenLakeAction` ordering.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `index >= ACTION_COUNT`; the message
    /// names the offending index and the valid range.
    pub fn try_from_index(index: usize) -> Result<Self, InvalidActionError> {
        match index {
            0 => Ok(CliffWalkingAction::Up),
            1 => Ok(CliffWalkingAction::Right),
            2 => Ok(CliffWalkingAction::Down),
            3 => Ok(CliffWalkingAction::Left),
            _ => Err(InvalidActionError {
                message: format!(
                    "CliffWalkingAction index {index} out of range [0, {})",
                    Self::ACTION_COUNT
                ),
            }),
        }
    }

    fn perpendiculars(self) -> [CliffWalkingAction; 2] {
        match self {
            CliffWalkingAction::Up | CliffWalkingAction::Down => {
                [CliffWalkingAction::Left, CliffWalkingAction::Right]
            }
            CliffWalkingAction::Left | CliffWalkingAction::Right => {
                [CliffWalkingAction::Up, CliffWalkingAction::Down]
            }
        }
    }
}

impl TryFrom<usize> for CliffWalkingAction {
    type Error = InvalidActionError;

    /// Delegates to [`CliffWalkingAction::try_from_index`].
    ///
    /// # Errors
    ///
    /// Returns [`InvalidActionError`] if `index >= ACTION_COUNT`.
    fn try_from(index: usize) -> Result<Self, Self::Error> {
        Self::try_from_index(index)
    }
}

// ── dynamics helpers ──────────────────────────────────────────────────────────

fn apply_action(row: u8, col: u8, action: CliffWalkingAction) -> (u8, u8) {
    match action {
        CliffWalkingAction::Up => (row.saturating_sub(1), col),
        CliffWalkingAction::Down => ((row + 1).min(NROW - 1), col),
        CliffWalkingAction::Right => (row, (col + 1).min(NCOL - 1)),
        CliffWalkingAction::Left => (row, col.saturating_sub(1)),
    }
}

/// The cliff is the bottom row between its corners, which are the start and
/// the goal.
fn is_cliff(row: u8, col: u8) -> bool {
    row == NROW - 1 && (1..=NCOL - 2).contains(&col)
}

// ── environment ───────────────────────────────────────────────────────────────

/// CliffWalking-v1 environment.
///
/// Deterministic by default. Use `TimeLimit` wrapper for a step cap since the
/// environment itself never truncates.
///
/// Reaching the goal terminates the episode; the cliff does not. A
/// [`step`](Environment::step) taken after the goal terminated is rejected with
/// [`EnvironmentError::StepAfterEpisodeEnd`] — see the [`EpisodeGuard`] field.
#[derive(Debug)]
pub struct CliffWalking {
    state: CliffWalkingState,
    config: CliffWalkingConfig,
    rng: StdRng,
    /// Rejects a `step()` taken after the goal ended the episode. Without it, the post-terminal
    /// `Left` from the goal `(3, 11)` lands on the cliff `(3, 10)`, teleporting the agent to the
    /// start and emitting `$-100$` on a `Running` snapshot — resurrecting a finished episode.
    guard: EpisodeGuard,
}

impl CliffWalking {
    /// Creates a [`CliffWalking`] environment with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`].
    /// [`CliffWalkingConfig`] currently has no numeric invariant, so this never
    /// fails in practice; the fallible signature keeps the construction
    /// contract uniform across environments.
    pub fn with_config(config: CliffWalkingConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        Ok(Self {
            state: CliffWalkingState {
                row: START.0,
                col: START.1,
            },
            config,
            rng,
            guard: EpisodeGuard::new(),
        })
    }

    fn resolve_action(&mut self, action: CliffWalkingAction) -> CliffWalkingAction {
        if !self.config.is_slippery {
            return action;
        }
        // 1/3 intended, 1/3 each perpendicular.
        let r = self.rng.random_range(0u32..3);
        if r == 0 {
            action
        } else {
            action.perpendiculars()[(r - 1) as usize]
        }
    }
}

impl Default for CliffWalking {
    fn default() -> Self {
        Self::with_config(CliffWalkingConfig::default()).expect("default config must validate")
    }
}

impl CliffWalking {
    /// Projects the current state onto its linear grid id, a pure function of
    /// the `(row, col)` position.
    fn observe(&self) -> CliffWalkingObservation {
        CliffWalkingObservation {
            state_id: self.state.state_id(),
        }
    }
}

impl Environment for CliffWalking {
    type ObservationType = CliffWalkingObservation;
    type ActionType = CliffWalkingAction;

    fn reset(&mut self) -> Result<Snapshot<CliffWalkingObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = CliffWalkingState {
            row: START.0,
            col: START.1,
        };
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    fn step(
        &mut self,
        action: CliffWalkingAction,
    ) -> Result<Snapshot<CliffWalkingObservation>, EnvironmentError> {
        // Guard first: before any state mutation and — critically — before
        // `resolve_action`, which draws from `self.rng` in slippery mode. A rejected
        // call must leave both the position and the RNG stream untouched, or the
        // stream would depend on how many illegal steps a caller made (ADR 0029).
        self.guard.check()?;

        let effective = self.resolve_action(action);
        let (nr, nc) = apply_action(self.state.row, self.state.col, effective);

        // Single exit: every path builds exactly one snapshot, and the guard is fed
        // that snapshot's own status, so no branch can forget to record.
        let snapshot = if is_cliff(nr, nc) {
            // The cliff is a penalty, not a terminal: teleport to the start and
            // keep the episode running.
            self.state.row = START.0;
            self.state.col = START.1;
            Snapshot::running(self.observe(), ScalarReward(-100.0))
        } else {
            self.state.row = nr;
            self.state.col = nc;

            if (nr, nc) == GOAL {
                Snapshot::terminated(self.observe(), ScalarReward(-1.0))
            } else {
                Snapshot::running(self.observe(), ScalarReward(-1.0))
            }
        };

        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

impl From<(u8, u8)> for CliffWalkingState {
    fn from((row, col): (u8, u8)) -> Self {
        CliffWalkingState { row, col }
    }
}

/// Draws the 4 × 12 board, `+y` up, one unit per cell, row 0 at the top: a
/// tile per cell in a part per kind (`tiles/start`, `tiles/floor`,
/// `tiles/cliff`, `tiles/goal`), and the agent as the point `agent`.
impl rlevo_core::render::SceneSource for CliffWalking {
    fn scene(&self) -> rlevo_core::render::Scene {
        use crate::grids::core::render::{cell_centre, cell_tile};
        use rlevo_core::render::{Point2, Rect, Scene};

        const NROW: u8 = 4;
        let height = usize::from(NROW);
        let (mut start, mut floor, mut cliff, mut goal) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for row in 0..NROW {
            for col in 0..NCOL {
                let tile = cell_tile(height, i32::from(col), i32::from(row));
                if (row, col) == START {
                    start.push(tile);
                } else if (row, col) == GOAL {
                    goal.push(tile);
                } else if is_cliff(row, col) {
                    cliff.push(tile);
                } else {
                    floor.push(tile);
                }
            }
        }
        Scene::new()
            .with_boxes("tiles/start", start)
            .with_boxes("tiles/floor", floor)
            .with_boxes("tiles/cliff", cliff)
            .with_boxes("tiles/goal", goal)
            .with_points(
                "agent",
                [cell_centre(
                    height,
                    i32::from(self.state.col),
                    i32::from(self.state.row),
                )],
            )
            .with_bounds(Rect::new(
                Point2::new(0.0, 0.0),
                Point2::new(f32::from(NCOL), f32::from(NROW)),
            ))
    }
}

#[cfg(test)]
/// Unit tests for [`CliffWalking`], covering state encoding, cliff/goal transitions,
/// boundary behaviour, slippery distributions, and RNG determinism.
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;

    /// The geometry is derived from `NROW` and `NCOL`; this pins what it
    /// derives to, cell by cell, in the literals of the canonical 4 by 12 grid.
    #[test]
    fn the_cliff_is_the_bottom_row_between_start_and_goal() {
        assert_eq!((NROW, NCOL), (4, 12));
        assert_eq!(START, (3, 0));
        assert_eq!(GOAL, (3, 11));
        for row in 0..NROW {
            for col in 0..NCOL {
                assert_eq!(
                    is_cliff(row, col),
                    row == 3 && (1..=10).contains(&col),
                    "cell ({row}, {col})"
                );
            }
        }
    }
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::environment::EpisodeStatus;

    fn make_env() -> CliffWalking {
        CliffWalking::with_config(CliffWalkingConfig::default()).expect("valid config")
    }

    /// Walks the optimal path `$\text{Up}, \text{Right}\times 11, \text{Down}$` from the start onto
    /// the goal and returns the terminal snapshot. Deterministic mode only.
    fn drive_to_goal(env: &mut CliffWalking) -> Snapshot<CliffWalkingObservation> {
        env.reset().expect("reset must succeed");
        env.step(CliffWalkingAction::Up)
            .expect("step off the cliff row must succeed");
        for _ in 0..11 {
            env.step(CliffWalkingAction::Right)
                .expect("step along row 2 must succeed");
        }
        env.step(CliffWalkingAction::Down)
            .expect("step onto the goal must succeed")
    }

    #[test]
    fn default_config_validates() {
        assert!(CliffWalkingConfig::default().validate().is_ok());
    }

    #[test]
    /// Verifies the discrete action count matches the four-direction action space.
    fn action_count() {
        assert_eq!(CliffWalkingAction::ACTION_COUNT, 4);
    }

    #[test]
    /// Pins each index to a named variant. Literal, not a loop: a
    /// `from_index`/`to_index` roundtrip is self-referential and still passes
    /// if the variants are shuffled. This enum uses the Gymnasium order
    /// (Up, Right, Down, Left), which differs from its `FrozenLake` sibling
    /// (Left, Down, Right, Up), so a "harmonizing" reorder is a live hazard.
    fn index_bindings_are_canonical() {
        assert_eq!(CliffWalkingAction::from_index(0), CliffWalkingAction::Up);
        assert_eq!(CliffWalkingAction::from_index(1), CliffWalkingAction::Right);
        assert_eq!(CliffWalkingAction::from_index(2), CliffWalkingAction::Down);
        assert_eq!(CliffWalkingAction::from_index(3), CliffWalkingAction::Left);
    }

    #[test]
    /// Pins the wire-format index each variant serialises to.
    fn to_index_values_are_canonical() {
        assert_eq!(CliffWalkingAction::Up.to_index(), 0);
        assert_eq!(CliffWalkingAction::Right.to_index(), 1);
        assert_eq!(CliffWalkingAction::Down.to_index(), 2);
        assert_eq!(CliffWalkingAction::Left.to_index(), 3);
    }

    #[test]
    #[should_panic(expected = "CliffWalkingAction index 4 out of range [0, 4)")]
    fn from_index_out_of_range_panics() {
        let _ = CliffWalkingAction::from_index(4);
    }

    // A separate test from the one above: a `#[should_panic]` body unwinds at
    // the first panic, so one body cannot exercise both inputs.
    #[test]
    #[should_panic(expected = "out of range [0, 4)")]
    fn from_index_usize_max_panics() {
        let _ = CliffWalkingAction::from_index(usize::MAX);
    }

    #[test]
    fn try_from_index_accepts_every_valid_index() {
        for i in 0..CliffWalkingAction::ACTION_COUNT {
            assert_eq!(
                CliffWalkingAction::try_from_index(i),
                Ok(CliffWalkingAction::from_index(i))
            );
        }
    }

    #[test]
    fn try_from_index_rejects_out_of_range() {
        let err = CliffWalkingAction::try_from_index(4).expect_err("index 4 is out of range");
        assert!(err.to_string().contains("index 4"), "message was {err}");

        let err =
            CliffWalkingAction::try_from_index(usize::MAX).expect_err("usize::MAX is out of range");
        assert!(
            err.to_string().contains(&usize::MAX.to_string()),
            "message was {err}"
        );
    }

    #[test]
    fn try_from_matches_inherent_method() {
        assert_eq!(
            CliffWalkingAction::try_from(1usize),
            CliffWalkingAction::try_from_index(1)
        );
        assert_eq!(
            CliffWalkingAction::try_from(1usize),
            Ok(CliffWalkingAction::Right)
        );
        assert_eq!(
            CliffWalkingAction::try_from(4usize),
            CliffWalkingAction::try_from_index(4)
        );
        assert!(CliffWalkingAction::try_from(4usize).is_err());
        assert_eq!(
            CliffWalkingAction::try_from(usize::MAX),
            CliffWalkingAction::try_from_index(usize::MAX)
        );
    }

    #[test]
    /// Verifies that state-id encoding and decoding are mutual inverses for all 48 states.
    fn state_id_encoding() {
        let total = u16::from(NROW) * u16::from(NCOL);
        for id in 0..total {
            let state = CliffWalkingState::try_from(id).unwrap();
            assert_eq!(u16::from(state), id, "round-trip failed for id {id}");
        }
    }

    #[test]
    /// Verifies the observation shape matches the 48-cell grid.
    fn obs_shape() {
        assert_eq!(CliffWalkingObservation::SHAPE, [48]);
    }

    #[test]
    /// Verifies a cliff step teleports to start, costs `$-100$`, and does not terminate the
    /// episode.
    fn cliff_step_teleports_and_costs_100() {
        let mut env = make_env();
        env.reset().unwrap();
        // Start (3,0): move right → (3,1) = cliff.
        let snap = env.step(CliffWalkingAction::Right).unwrap();
        let r: f32 = (snap.reward).into();
        assert_eq!(r, -100.0);
        assert!(!snap.status.is_done(), "cliff must not terminate episode");
        // Agent should be back at start.
        assert_eq!(
            env.state.state_id(),
            CliffWalkingState::from((3u8, 0u8)).state_id()
        );
    }

    #[test]
    /// Verifies stepping onto the goal terminates the episode with reward `$-1$`.
    fn goal_step_terminates_with_minus_one() {
        let mut env = make_env();
        env.reset().unwrap();
        // Place agent at (3,10) (one step left of goal, but that's cliff…)
        // Better: place at (2,11) and step down.
        env.state = CliffWalkingState { row: 2, col: 11 };
        let snap = env.step(CliffWalkingAction::Down).unwrap();
        let r: f32 = (snap.reward).into();
        assert_eq!(r, -1.0);
        assert!(snap.status.is_terminated());
    }

    #[test]
    /// Verifies that attempting to move off the grid boundary is a no-op.
    fn off_grid_stays_in_place() {
        let mut env = make_env();
        env.reset().unwrap();
        // Start at (3,0): move Up → (2,0); then move Left → stay (col already 0).
        env.step(CliffWalkingAction::Up).unwrap();
        let snap_before = env.state.state_id();
        env.step(CliffWalkingAction::Left).unwrap();
        assert_eq!(
            env.state.state_id(),
            snap_before,
            "off-grid move must be no-op"
        );
    }

    #[test]
    /// Verifies the optimal (13-step) path yields a total reward of `$-13$`.
    fn shortest_path_minus_13() {
        // Optimal: up (1 step) + `$\text{right}\times 11$` + down (1 step) = 13 steps at `$-1$`
        // each = `$-13$`.
        let mut env = make_env();
        env.reset().unwrap();
        let mut total = 0.0_f32;
        // One step up from (3,0) → (2,0)
        let snap = env.step(CliffWalkingAction::Up).unwrap();
        {
            let r: f32 = (snap.reward).into();
            total += r;
        }
        // Eleven steps right: (2,0) → … → (2,11)
        for _ in 0..11 {
            let snap = env.step(CliffWalkingAction::Right).unwrap();
            let r: f32 = (snap.reward).into();
            total += r;
        }
        // One step down (2,11) → (3,11) = GOAL
        let snap = env.step(CliffWalkingAction::Down).unwrap();
        {
            let r: f32 = (snap.reward).into();
            total += r;
        }
        assert!(snap.status.is_done(), "goal must terminate episode");
        assert!(
            (total - (-13.0)).abs() < 1e-5,
            "optimal path must yield -13, got {total}"
        );
    }

    #[test]
    /// Verifies the slippery-mode slip distribution is approximately uniform (1/3 each direction).
    fn slippery_distribution_matches_1_3() {
        let cfg = CliffWalkingConfig {
            is_slippery: true,
            seed: 7,
        };
        let mut env = CliffWalking::with_config(cfg).expect("valid config");
        env.reset().unwrap();
        // Place at (1, 6): move Right; count how often we end up at (1,7), (0,6), (2,6).
        let n = 12_000u32;
        let (mut right_count, mut up_count, mut down_count) = (0u32, 0u32, 0u32);
        for _ in 0..n {
            env.state = CliffWalkingState { row: 1, col: 6 };
            env.step(CliffWalkingAction::Right).unwrap();
            match (env.state.row, env.state.col) {
                (1, 7) => right_count += 1,
                (0, 6) => up_count += 1,
                (2, 6) => down_count += 1,
                _ => {}
            }
        }
        let p_right = right_count as f32 / n as f32;
        let p_up = up_count as f32 / n as f32;
        let p_down = down_count as f32 / n as f32;
        let tol = 3.0 * (1.0 / 3.0 * 2.0 / 3.0 / n as f32).sqrt();
        assert!(
            (p_right - 1.0 / 3.0).abs() < tol,
            "intended slip p={p_right}"
        );
        assert!((p_up - 1.0 / 3.0).abs() < tol, "perp-up p={p_up}");
        assert!((p_down - 1.0 / 3.0).abs() < tol, "perp-down p={p_down}");
    }

    #[test]
    /// Verifies that two slippery environments seeded identically produce the same cumulative reward.
    fn determinism() {
        let cfg = CliffWalkingConfig {
            is_slippery: true,
            seed: 3,
        };
        let run = || {
            let mut env = CliffWalking::with_config(cfg.clone()).expect("valid config");
            env.reset().unwrap();
            let mut total = 0.0_f32;
            for _ in 0..20 {
                let snap = env.step(CliffWalkingAction::Right).unwrap();
                let r: f32 = (snap.reward).into();
                total += r;
                if snap.status.is_done() {
                    break;
                }
            }
            total
        };
        assert!((run() - run()).abs() < 1e-5, "determinism check failed");
    }

    // ── post-terminal step guard ─────────────────────────────────────────────
    //
    // Before this guard, `CliffWalking` tracked no `done` state at all: a `step()` called after the
    // agent reached the goal would keep moving it, and because the goal `(3, 11)` sits directly
    // beside the cliff region `(3, 1..=10)`, a `Left` from the goal targets a cliff cell —
    // triggering the `$-100$` penalty and teleport-to-start rule on an already-finished episode.
    // `EpisodeGuard` closes that hole — `step()` calls `guard.check()` first and short-circuits
    // with `StepAfterEpisodeEnd` once terminated, then `guard.record(status)` from the emitted
    // snapshot so the guard and the snapshot can never disagree (see `EpisodeGuard`, ADR 0044).

    #[test]
    /// Verifies `CliffWalking` satisfies the shared post-terminal conformance check:
    /// once the goal has terminated the episode, a further legal `step()` fails with
    /// `StepAfterEpisodeEnd { status: Terminated }`.
    fn test_cliff_walking_rejects_post_terminal_step() {
        let mut env = make_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_goal, CliffWalkingAction::Left);
    }

    #[test]
    /// Regression for the cliff-teleport defect: the goal `(3, 11)` sits directly beside the cliff
    /// `(3, 10)`, so before the guard existed, a post-terminal `Left` taken after the agent had
    /// already reached the goal moved it onto the cliff and triggered the teleport-to-start rule,
    /// emitting `$-100$` on a *`Running`* snapshot — resurrecting and re-punishing an
    /// already-finished episode. The guard must reject the step instead, leave the agent standing
    /// on the goal, and emit no snapshot at all.
    fn test_cliff_walking_post_terminal_step_into_cliff_does_not_resurrect_episode() {
        let mut env = make_env();
        let terminal = drive_to_goal(&mut env);
        assert!(
            terminal.status.is_terminated(),
            "reaching the goal must terminate the episode"
        );
        let goal_id = CliffWalkingState::from(GOAL).state_id();
        assert_eq!(
            env.state.state_id(),
            goal_id,
            "the terminal snapshot must leave the agent on the goal"
        );

        // `Left` from the goal targets (3, 10) — cliff.
        let err = env
            .step(CliffWalkingAction::Left)
            .expect_err("a step after termination must return Err, not a -100 Running snapshot");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status,
                EpisodeStatus::Terminated,
                "the error must carry Terminated, the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.state.state_id(),
            goal_id,
            "a rejected step must not teleport the agent to the start; it must not mutate state at all"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Terminated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// Verifies `reset()` re-opens a terminated environment: the next `step()` succeeds
    /// and the agent is back at the start.
    fn test_cliff_walking_reset_reopens_terminated_episode() {
        let mut env = make_env();
        drive_to_goal(&mut env);
        assert!(
            env.step(CliffWalkingAction::Left).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );

        let snap = env
            .step(CliffWalkingAction::Up)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    /// Verifies the cliff is a penalty, not a terminal: falling in leaves the guard open,
    /// so the following step still succeeds. Only the goal terminates `CliffWalking`.
    fn test_cliff_walking_cliff_step_leaves_episode_steppable() {
        let mut env = make_env();
        env.reset().expect("reset must succeed");

        // Start (3,0): Right → (3,1) = cliff.
        let fall = env
            .step(CliffWalkingAction::Right)
            .expect("stepping into the cliff must succeed");
        assert!(!fall.status.is_done(), "cliff must not terminate episode");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "a cliff fall must leave the guard open"
        );

        let next = env
            .step(CliffWalkingAction::Up)
            .expect("the episode continues after a cliff fall");
        assert!(
            !next.status.is_done(),
            "a step following a cliff fall must still be running"
        );
    }

    #[test]
    /// Verifies a rejected post-terminal step draws no randomness: in slippery mode
    /// `resolve_action` samples from the persistent RNG, so checking the guard *after*
    /// it would let illegal calls advance the stream and desynchronise replay (ADR 0029).
    fn test_cliff_walking_rejected_step_does_not_advance_rng() {
        // Two envs on the same seed, driven identically to the goal, hold identical RNG
        // streams. Only one of them then takes a (rejected) post-terminal step.
        let slippery_env_at_goal = || {
            let cfg = CliffWalkingConfig {
                is_slippery: true,
                seed: 11,
            };
            let mut env = CliffWalking::with_config(cfg).expect("valid config");
            env.reset().expect("reset must succeed");
            // Slippery: re-place at (2,11) and press Down until the intended move lands.
            for _ in 0..1_000 {
                env.state = CliffWalkingState { row: 2, col: 11 };
                if env
                    .step(CliffWalkingAction::Down)
                    .expect("step must succeed while the episode is running")
                    .status
                    .is_done()
                {
                    return env;
                }
            }
            panic!("a slippery Down from (2,11) must reach the goal within 1000 attempts");
        };

        let mut rejected = slippery_env_at_goal();
        let mut untouched = slippery_env_at_goal();

        rejected
            .step(CliffWalkingAction::Left)
            .expect_err("a step after termination must be rejected");

        let after: Vec<u32> = (0..16)
            .map(|_| rejected.rng.random_range(0u32..3))
            .collect();
        let baseline: Vec<u32> = (0..16)
            .map(|_| untouched.rng.random_range(0u32..3))
            .collect();
        assert_eq!(
            after, baseline,
            "a rejected step must draw no randomness; the RNG stream must be identical to one that never saw the step"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    // Cell centres are integers plus 0.5: exact.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, SceneSource};

    use super::{CliffWalking, CliffWalkingConfig};

    /// The cliff is the bottom row's ten interior cells, drawn at the
    /// bottom, and the agent starts on the bottom-left corner.
    #[test]
    fn the_cliff_is_the_bottom_rows_interior() {
        let mut env = CliffWalking::with_config(CliffWalkingConfig::default()).expect("valid");
        env.reset().expect("reset");
        let scene = env.scene();
        let part = |name: &str| scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p);
        let Some(Primitive::Boxes { boxes, .. }) = part("tiles/cliff") else {
            panic!("no cliff")
        };
        assert_eq!(boxes.len(), 10);
        for (col, b) in (1_u8..=10).zip(boxes) {
            assert_eq!(f32::midpoint(b.min().x, b.max().x), f32::from(col) + 0.5);
            assert_eq!(f32::midpoint(b.min().y, b.max().y), 0.5);
        }
        let Some(Primitive::Points { positions, .. }) = part("agent") else {
            panic!("no agent")
        };
        assert_eq!(positions, &[Point2::new(0.5, 0.5)]);
    }
}
