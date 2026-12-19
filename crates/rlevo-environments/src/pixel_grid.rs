//! Synthetic pixel-over-grid navigation: a compact latent observed as an image.
//!
//! A compact allocentric grid task whose *true latent* is a pair of cell indices (agent, goal) on a
//! `$5 \times 5$` grid, but whose *observation* is a rendered `$20 \times 20 \times 3$` RGB image.
//! The agent must recover the latent `(agent, goal)` from pixels — the modality-changing POMDP
//! shape (a small RAM-like state observed as an image), with a rank-1 latent and a rank-3
//! observation.
//!
//! The rendering is [`PixelGridState::project`], a pure function of the latent, and the
//! environment builds every snapshot's observation through it. A projection like this is a
//! method of the state type, not a trait: it has one implementor and no generic consumer
//! (ADR 0090; ADR 0019 introduced it as the `Observable` trait). The module is the reference
//! for a modality change, chosen because it is cheap, dependency-free and fully reproducible
//! while still exercising the wiring a future Atari backend would need.
//!
//! ## Why not fold into [`grids`](crate::grids)
//!
//! The `grids` family shares an *egocentric* `$7 \times 7 \times 3$` observation core and
//! 7-action turn/forward dynamics. This task is *allocentric*, 4-way Cartesian, and
//! modality-changing — it reuses none of that core, so it lives in its own concept module.
//!
//! ## Dimensions (fixed for v1)
//!
//! | Const | Value | Meaning |
//! |-------|-------|---------|
//! | [`GRID_SIDE`] | `5` | grid is `$5 \times 5 = 25$` cells |
//! | [`CELL_PX`] | `4` | each cell renders as a `$4 \times 4$` pixel block |
//! | [`CHANNELS`] | `3` | RGB; image is `[20, 20, 3]` |
//!
//! RGB cell colors (distinct hues, recoverable per channel): background black
//! `[0, 0, 0]`, goal green `[0, 128, 0]`, agent white `[255, 255, 255]`.
//! Agent-on-goal renders white (the terminal frame). RGB rather than grayscale
//! so a future Atari backend differs only in resolution, not channel count.
//!
//! ## Layout (`$5 \times 5$` grid, fixed placement)
//!
//! ```text
//! @ . . . .   @ = agent (cell 0,  white)
//! . . . . .
//! . . . . .
//! . . . . .
//! . . . . *   * = goal  (cell 24, green)
//! ```
//!
//! ## Example
//!
//! ```rust
//! use rlevo_environments::pixel_grid::{PixelGridConfig, PixelGridEnv};
//! use rlevo_core::environment::Environment;
//!
//! let mut env = PixelGridEnv::with_config(PixelGridConfig::new(100, 0, false))
//!     .expect("valid config");
//! let snapshot = env.reset().unwrap();
//! # let _ = snapshot;
//! ```

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rlevo_core::base::{HostRow, Observation};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use rlevo_core::state::StateError;
use serde::{Deserialize, Serialize};
use std::fmt::{Display, Formatter};

use rlevo_core::action::DiscreteAction;
use rlevo_core::base::Action;
use rlevo_core::episode::EpisodeGuard;

/// Grid side length in cells; the grid is [`GRID_SIDE`]`$^2$` cells.
pub const GRID_SIDE: usize = 5;
/// Pixel side length of one rendered cell block.
pub const CELL_PX: usize = 4;
/// Number of color channels in the rendered image (RGB).
pub const CHANNELS: usize = 3;

/// Image side length in pixels (`GRID_SIDE * CELL_PX`).
pub const IMG_SIDE: usize = GRID_SIDE * CELL_PX;
/// Total number of cells in the grid (`$\text{GRID\_SIDE}^2$`).
pub const CELL_COUNT: usize = GRID_SIDE * GRID_SIDE;
/// [`CELL_COUNT`] as a `u32`, the width cell indices are stored in.
///
/// Exists so the range check on a cell index is a plain comparison rather than
/// a `u32::try_from(CELL_COUNT).expect(...)` evaluated at every call. The cast
/// is checked here once, at compile time: `GRID_SIDE` is a small literal, so
/// the product is far below `u32::MAX`.
#[allow(clippy::cast_possible_truncation)]
pub const CELL_COUNT_U32: u32 = CELL_COUNT as u32;
/// Total number of scalar elements in the rendered image
/// (`IMG_SIDE * IMG_SIDE * CHANNELS`).
pub const PIXEL_COUNT: usize = IMG_SIDE * IMG_SIDE * CHANNELS;

/// RGB color of the goal cell (green).
const GOAL_RGB: [u8; CHANNELS] = [0, 128, 0];
/// RGB color of the agent cell (white).
const AGENT_RGB: [u8; CHANNELS] = [255, 255, 255];

/// Minigrid's canonical success reward: `1 - 0.9 * (step / max_steps)`.
///
/// Reaching the goal early pays close to `1.0`; reaching it on the final legal
/// step pays `0.1`. Returns `0.0` when `max_steps == 0` so the formula is total.
/// Re-implemented locally to keep this module independent of the `grids` family.
///
/// The formula is only non-negative for `step <= max_steps`; past the budget it
/// crosses zero and a goal reach would pay a *penalty*. That branch is
/// unreachable by construction rather than by clamping: the episode is
/// [`Truncated`](rlevo_core::environment::EpisodeStatus::Truncated) the moment
/// `steps` reaches `max_steps`, and the [`EpisodeGuard`] on [`PixelGridEnv`]
/// rejects every further [`step`](Environment::step), so `step` can never
/// exceed `max_steps` when this is called.
#[must_use]
#[allow(clippy::cast_precision_loss)]
fn success_reward(step: usize, max_steps: usize) -> f32 {
    if max_steps == 0 {
        return 0.0;
    }
    1.0 - 0.9 * (step as f32 / max_steps as f32)
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Compact rank-1 latent: agent and goal cell indices on the
/// `$\text{GRID\_SIDE} \times \text{GRID\_SIDE}$` grid.
///
/// Cell indices are row-major flattened into `0..CELL_COUNT` (row `c / GRID_SIDE`,
/// column `c % GRID_SIDE`). This is the RAM analogue — small, fully known, and
/// exactly recoverable — that the rank-3 pixel observation is rendered from.
///
/// [`project`](Self::project) renders the compact rank-1 latent as the rank-3
/// pixel image.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::pixel_grid::PixelGridState;
///
/// let state = PixelGridState::new(0, 24).expect("both indices are in range");
/// assert_eq!(state.agent(), 0);
/// ```
#[derive(Debug, Clone)]
pub struct PixelGridState {
    agent: u32,
    goal: u32,
}

impl PixelGridState {
    /// Construct a state from agent and goal cell indices.
    ///
    /// This is the only public construction path; it upholds the
    /// `agent < CELL_COUNT && goal < CELL_COUNT` invariant that
    /// [`project`](Self::project) relies on to address the pixel buffer.
    ///
    /// # Errors
    ///
    /// Returns [`StateError::InvalidData`] if either index is `>= CELL_COUNT`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::pixel_grid::PixelGridState;
    ///
    /// let state = PixelGridState::new(0, 24).expect("both indices are in range");
    /// assert_eq!(state.agent(), 0);
    /// assert_eq!(state.goal(), 24);
    ///
    /// // `CELL_COUNT` is 25, so index 25 is one past the last cell.
    /// assert!(PixelGridState::new(25, 0).is_err());
    /// ```
    pub fn new(agent: u32, goal: u32) -> Result<Self, StateError> {
        if agent < CELL_COUNT_U32 && goal < CELL_COUNT_U32 {
            Ok(Self { agent, goal })
        } else {
            Err(StateError::InvalidData(format!(
                "cell index out of range [0, {CELL_COUNT}): agent {agent}, goal {goal}"
            )))
        }
    }

    /// Returns the agent's cell index.
    #[must_use]
    pub const fn agent(&self) -> u32 {
        self.agent
    }

    /// Returns the goal's cell index.
    #[must_use]
    pub const fn goal(&self) -> u32 {
        self.goal
    }

    /// `true` when the agent occupies the goal cell.
    #[must_use]
    pub const fn at_goal(&self) -> bool {
        self.agent == self.goal
    }

    /// Apply a 4-way move to the agent, clamping at the grid walls.
    ///
    /// Moving into a wall is a no-op (the agent holds position), matching the
    /// "bump and hold" convention of the grid environments.
    fn apply_move(&mut self, action: PixelGridAction) {
        let agent = self.agent as usize;
        let mut row = agent / GRID_SIDE;
        let mut col = agent % GRID_SIDE;
        match action {
            PixelGridAction::Up => row = row.saturating_sub(1),
            PixelGridAction::Down => row = (row + 1).min(GRID_SIDE - 1),
            PixelGridAction::Left => col = col.saturating_sub(1),
            PixelGridAction::Right => col = (col + 1).min(GRID_SIDE - 1),
        }
        let cell = row * GRID_SIDE + col;
        self.agent = u32::try_from(cell).expect("cell index fits in u32");
    }
}

impl PixelGridState {
    /// Renders the latent to the `[IMG_SIDE, IMG_SIDE, CHANNELS]` RGB frame.
    ///
    /// Total for every value of the fields, including ones the fallible
    /// [`PixelGridState::new`] would reject: an out-of-range cell index paints
    /// nothing, so its block stays background black (see `paint_cell`). The
    /// returned buffer always has `PIXEL_COUNT` elements.
    ///
    /// That degraded frame is an **absence marker, not a fabricated position**.
    /// The agent is painted last and unconditionally, so *every* frame produced
    /// from an in-range state contains an `AGENT_RGB` block; a frame with no
    /// agent block is therefore unreachable from any valid state and cannot be
    /// mistaken for one. A clamped or wrapped index, by contrast, would place
    /// the agent on a real cell and be indistinguishable from a legitimate
    /// observation.
    ///
    /// Note that the degraded frame is *finite* — every element is a `u8`
    /// scaled into `[0, 1]` — so it is **not** caught by ADR 0067's
    /// non-finite replay-ingestion drop. Nothing downstream rejects it; the
    /// failure is silent past this point, which is why the invariant is
    /// asserted at the [`Environment`] boundary in debug builds.
    #[must_use]
    pub fn project(&self) -> PixelObservation {
        let mut pixels = vec![0u8; PIXEL_COUNT];
        paint_cell(&mut pixels, self.goal as usize, GOAL_RGB);
        // Agent is painted last so agent-on-goal renders as the agent color.
        paint_cell(&mut pixels, self.agent as usize, AGENT_RGB);
        PixelObservation { pixels }
    }
}

/// Paint a single cell's `$\text{CELL\_PX} \times \text{CELL\_PX}$` block in a row-major
/// `[H, W, C]` pixel buffer with the given RGB color.
///
/// Total in `cell`: an index outside `0..CELL_COUNT` paints nothing and the
/// block is left as background. Callers should have upheld the range
/// invariant — a violation trips the `debug_assert!` — but a release build
/// renders the degraded frame rather than panicking on an out-of-bounds slice.
/// This guard is why: `new()` did not validate indices and `project()` never
/// checked `is_valid()`, so a state with `agent >= CELL_COUNT` drove this
/// function to compute a pixel offset past `PIXEL_COUNT`, panicking on the
/// slice write (also reachable through the environment, which builds every
/// observation with `project()`). `apply_move`
/// always clamps in-bounds, so the risk is external construction — a buggy
/// wrapper, a deserialized checkpoint, a hand-built state — crashing the
/// process instead of surfacing a normal error.
///
/// No arithmetic is done on `cell`. Its block's offset comes from
/// [`CELL_ORIGINS`] through a bounds-checked lookup, and an index with no
/// entry returns before anything is written. Computing the offset from `cell`
/// and then checking it would not be equivalent: on a target with 32-bit
/// `usize`, a `cell` near `usize::MAX` makes the row and offset products wrap,
/// which can land the offset back inside `0..PIXEL_COUNT` and silently corrupt
/// a pixel belonging to a valid cell. No test on a 64-bit target can show that
/// wrap, so the function is written to have no product that could.
fn paint_cell(pixels: &mut [u8], cell: usize, color: [u8; CHANNELS]) {
    debug_assert!(
        cell < CELL_COUNT,
        "cell {cell} out of range [0, {CELL_COUNT})"
    );
    let Some(&origin) = CELL_ORIGINS.get(cell) else {
        return; // total in release: leave the block unpainted
    };
    for dr in 0..CELL_PX {
        for dc in 0..CELL_PX {
            let base = origin + (dr * IMG_SIDE + dc) * CHANNELS;
            pixels[base..base + CHANNELS].copy_from_slice(&color);
        }
    }
}

/// Offset into a row-major `[H, W, C]` pixel buffer of each cell's top-left
/// pixel, indexed by cell.
///
/// Built at compile time from in-range cells only, so every entry, and every
/// offset [`paint_cell`] derives from one, is inside `0..PIXEL_COUNT`.
const CELL_ORIGINS: [usize; CELL_COUNT] = {
    let mut origins = [0; CELL_COUNT];
    let mut cell = 0;
    while cell < CELL_COUNT {
        let crow = cell / GRID_SIDE;
        let ccol = cell % GRID_SIDE;
        origins[cell] = (crow * CELL_PX * IMG_SIDE + ccol * CELL_PX) * CHANNELS;
        cell += 1;
    }
    origins
};

// ---------------------------------------------------------------------------
// Observations
// ---------------------------------------------------------------------------

/// Rank-3 pixel observation: the rendered `[IMG_SIDE, IMG_SIDE, CHANNELS]` RGB image.
///
/// The pixel buffer is row-major `[H, W, C]` with `PIXEL_COUNT` elements. This
/// is the modality the agent actually receives; it must recover the latent
/// `(agent, goal)` from these pixels.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::pixel_grid::{PixelGridState, PixelObservation, PIXEL_COUNT};
/// use rlevo_core::base::Observation;
///
/// assert_eq!(<PixelObservation as Observation>::SHAPE, [20, 20, 3]);
/// let state = PixelGridState::new(0, 24).expect("both indices are in range");
/// let obs = state.project();
/// assert_eq!(obs.pixels().len(), PIXEL_COUNT);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelObservation {
    pixels: Vec<u8>,
}

impl PixelObservation {
    /// Returns the row-major `[H, W, C]` pixel buffer.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

impl Observation for PixelObservation {
    const SHAPE: &'static [usize] = &[IMG_SIDE, IMG_SIDE, CHANNELS];
}

impl HostRow for PixelObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        // Normalize bytes to [0, 1] so a Burn policy can consume the frame directly.
        buf.extend(self.pixels.iter().map(|&b| f32::from(b) / 255.0));
    }

    /// Always `true`: this row is structurally incapable of carrying a
    /// non-finite value (ADR 0067 §Decision 2).
    ///
    /// This override is *both* a structural assertion and a performance
    /// decision, and the performance half is load-bearing: the default body
    /// would materialize `PIXEL_COUNT` `f32` from `u8` on every call, at every
    /// env step, to prove something the payload type already guarantees.
    fn row_is_finite(&self, _scratch: &mut Vec<f32>) -> bool {
        // Compile-time witness for the structural claim below. If the payload
        // type ever changes, THIS LINE fails to compile and the override must
        // be re-derived, not re-asserted.
        let _: &[u8] = &self.pixels;
        // `u8 -> f32` (and a divide by a finite non-zero constant) is total: no element of this row
        // can be `NaN` or `$\pm\infty$`.
        true
    }
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// A 4-way Cartesian move on the grid.
///
/// Indices: `0 = Up`, `1 = Down`, `2 = Left`, `3 = Right`. Moving into a wall is
/// a no-op (the agent holds position).
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::pixel_grid::PixelGridAction;
/// use rlevo_core::action::DiscreteAction;
///
/// assert_eq!(PixelGridAction::from_index(0), PixelGridAction::Up);
/// assert_eq!(PixelGridAction::Right.to_index(), 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelGridAction {
    /// Decrease the agent's row (clamped at the top wall).
    Up,
    /// Increase the agent's row (clamped at the bottom wall).
    Down,
    /// Decrease the agent's column (clamped at the left wall).
    Left,
    /// Increase the agent's column (clamped at the right wall).
    Right,
}

impl Action for PixelGridAction {
    fn is_valid(&self) -> bool {
        true
    }
}

impl DiscreteAction for PixelGridAction {
    const ACTION_COUNT: usize = 4;

    /// Construct an action from its index.
    ///
    /// # Panics
    ///
    /// Panics if `index >= ACTION_COUNT` (`4`), which indicates a programming
    /// error (out-of-bounds action selection).
    fn from_index(index: usize) -> Self {
        match index {
            0 => PixelGridAction::Up,
            1 => PixelGridAction::Down,
            2 => PixelGridAction::Left,
            3 => PixelGridAction::Right,
            _ => panic!("Index out of bounds: {index}"),
        }
    }

    fn to_index(&self) -> usize {
        match self {
            PixelGridAction::Up => 0,
            PixelGridAction::Down => 1,
            PixelGridAction::Left => 2,
            PixelGridAction::Right => 3,
        }
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`PixelGridEnv`].
///
/// The grid and image dimensions are fixed compile-time constants ([`GRID_SIDE`],
/// [`CELL_PX`], [`CHANNELS`]); the config carries only the per-episode knobs.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::pixel_grid::PixelGridConfig;
///
/// let cfg = PixelGridConfig::new(100, 0, false);
/// assert_eq!(cfg.max_steps, 100);
/// assert!(!cfg.random_placement);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelGridConfig {
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// Seed for the environment's RNG (used only when `random_placement`).
    pub seed: u64,
    /// When `true`, agent and goal are placed on random distinct cells each
    /// reset; when `false`, the agent starts at cell `0` and the goal sits at
    /// cell `CELL_COUNT - 1` (deterministic).
    pub random_placement: bool,
}

impl PixelGridConfig {
    /// Construct a config with explicit field values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::pixel_grid::PixelGridConfig;
    ///
    /// let cfg = PixelGridConfig::new(50, 7, true);
    /// assert_eq!(cfg.seed, 7);
    /// ```
    #[must_use]
    pub const fn new(max_steps: usize, seed: u64, random_placement: bool) -> Self {
        Self {
            max_steps,
            seed,
            random_placement,
        }
    }
}

impl Default for PixelGridConfig {
    fn default() -> Self {
        Self {
            max_steps: 4 * CELL_COUNT,
            seed: 0,
            random_placement: false,
        }
    }
}

impl Validate for PixelGridConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "PixelGridConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Synthetic pixel-over-grid environment: rank-1 latent, rank-3 pixel observation.
///
/// Every snapshot's observation is [`PixelGridState::project`] of the latent:
/// the rank-3 image, not the rank-1 state. Construct via
/// [`PixelGridEnv::with_config`] for full control or [`Default`] for defaults.
///
/// # Episode lifecycle
///
/// An episode has two endings: `Terminated` when the agent steps onto the goal
/// cell, and `Truncated` once `steps` reaches `config.max_steps`. Either ending
/// closes the episode — a further [`step`](Environment::step) returns
/// [`EnvironmentError::StepAfterEpisodeEnd`] until [`reset`](Environment::reset)
/// is called (see the [`EpisodeGuard`] field).
///
/// # Examples
///
/// ```no_run
/// use rlevo_environments::pixel_grid::{PixelGridConfig, PixelGridEnv};
/// use rlevo_core::environment::Environment;
///
/// let mut env = PixelGridEnv::with_config(PixelGridConfig::new(100, 0, false))
///     .expect("valid config");
/// env.reset().unwrap();
/// ```
#[derive(Debug)]
pub struct PixelGridEnv {
    state: PixelGridState,
    config: PixelGridConfig,
    steps: usize,
    rng: StdRng,
    /// Rejects a `step()` taken after the episode ended. Neither ending is
    /// self-limiting: an agent standing on the goal keeps satisfying
    /// `at_goal()`, so an unguarded post-terminal step re-emits `Terminated`
    /// with a fresh success reward, and past `max_steps` the truncation
    /// predicate keeps holding while `steps` climbs past the budget the caller
    /// asked for. The two compound — walking onto the goal after truncation
    /// calls [`success_reward`] with `step > max_steps`, where
    /// `1 - 0.9 * (step / max_steps)` is **negative** and a goal reach pays a
    /// penalty. The guard makes that branch unreachable.
    guard: EpisodeGuard,
}

impl PixelGridEnv {
    /// Construct an environment from an explicit configuration.
    ///
    /// Seeds the internal RNG and builds the initial state. Call
    /// [`Environment::reset`] before the first [`Environment::step`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::pixel_grid::{PixelGridConfig, PixelGridEnv};
    ///
    /// let env = PixelGridEnv::with_config(PixelGridConfig::new(100, 0, false))
    ///     .expect("valid config");
    /// assert_eq!(env.steps(), 0);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (zero
    /// `max_steps`).
    pub fn with_config(config: PixelGridConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let state = Self::initial_state(config, &mut rng);
        Ok(Self {
            state,
            config,
            steps: 0,
            rng,
            guard: EpisodeGuard::new(),
        })
    }

    /// Re-seed the persistent RNG to `seed`, then [`reset`](Environment::reset).
    ///
    /// Ordinary [`reset`](Environment::reset) advances the persistent stream so
    /// successive episodes differ; use this when you need a *specific* episode
    /// to reproduce bit-for-bit (e.g. replaying a failure). Run-level
    /// reproducibility is already guaranteed by the construction seed.
    ///
    /// This delegates to [`reset`](Environment::reset), so it also re-opens a
    /// finished episode: the episode guard is cleared there, not here.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<PixelObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    /// Returns a reference to the active configuration.
    #[must_use]
    pub const fn config(&self) -> &PixelGridConfig {
        &self.config
    }

    /// Returns the number of steps taken since the last reset.
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Returns a reference to the current latent state.
    #[must_use]
    pub const fn state(&self) -> &PixelGridState {
        &self.state
    }

    /// Build the initial state for an episode.
    ///
    /// Fixed placement puts the agent at cell `0` and the goal at the last
    /// cell; random placement samples distinct cells from `rng` (host-RNG
    /// convention — no backend/global RNG).
    ///
    /// Both branches build the state by struct literal rather than through the
    /// fallible [`PixelGridState::new`]: the indices are construction-provably
    /// in `0..CELL_COUNT` (sampled from that exact range, or the literals `0`
    /// and `CELL_COUNT - 1`), so re-checking them here would only add an
    /// unreachable error path for the caller to launder.
    fn initial_state(config: PixelGridConfig, rng: &mut StdRng) -> PixelGridState {
        if config.random_placement {
            let agent = rng.random_range(0..CELL_COUNT);
            let mut goal = rng.random_range(0..CELL_COUNT);
            while goal == agent {
                goal = rng.random_range(0..CELL_COUNT);
            }
            PixelGridState {
                agent: u32::try_from(agent).expect("cell index fits in u32"),
                goal: u32::try_from(goal).expect("cell index fits in u32"),
            }
        } else {
            PixelGridState {
                agent: 0,
                goal: CELL_COUNT_U32 - 1,
            }
        }
    }

    /// Build a snapshot from a pre-computed `observation`.
    ///
    /// The caller supplies the observation, which `reset` and `step` build
    /// with [`PixelGridState::project`].
    fn snapshot(
        observation: PixelObservation,
        reward: f32,
        status: SnapshotStatus,
    ) -> Snapshot<PixelObservation> {
        let reward = ScalarReward::new(reward);
        match status {
            SnapshotStatus::Running => Snapshot::running(observation, reward),
            SnapshotStatus::Terminated => Snapshot::terminated(observation, reward),
            SnapshotStatus::Truncated => Snapshot::truncated(observation, reward),
        }
    }
}

/// Internal snapshot lifecycle selector used by [`PixelGridEnv::snapshot`].
#[derive(Debug, Clone, Copy)]
enum SnapshotStatus {
    Running,
    Terminated,
    Truncated,
}

impl Display for PixelGridEnv {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PixelGridEnv(grid={GRID_SIDE}x{GRID_SIDE}, step={}/{})",
            self.steps, self.config.max_steps
        )
    }
}

impl Default for PixelGridEnv {
    fn default() -> Self {
        Self::with_config(PixelGridConfig::default()).expect("default config must validate")
    }
}

impl Environment for PixelGridEnv {
    type ObservationType = PixelObservation;
    type ActionType = PixelGridAction;

    /// Starts a new episode: re-places agent and goal, clears the step counter,
    /// and returns the initial `Running` snapshot with reward `0.0`.
    ///
    /// The episode guard is cleared too, so an environment whose last episode
    /// terminated or truncated becomes steppable again.
    ///
    /// # Errors
    ///
    /// This implementation does not currently return an error; the signature
    /// reflects the `Environment` trait contract.
    fn reset(&mut self) -> Result<Snapshot<PixelObservation>, EnvironmentError> {
        // The re-placement below is infallible, so there is no partial-reset
        // window in which clearing the guard would re-open an episode over a
        // state that never returned to its initial placement (ADR 0044 §6).
        self.guard.reset();
        self.state = Self::initial_state(self.config, &mut self.rng);
        self.steps = 0;
        // Assert *before* the projection, not at the end of the method: the
        // projection is the code that would trip over an out-of-range cell, and
        // its own `debug_assert!` fires first if this one runs after it —
        // reporting the failure at the wrong layer.
        debug_assert!(
            self.state.is_valid(),
            "PixelGridState invariant violated after reset: agent {}, goal {} (CELL_COUNT {CELL_COUNT})",
            self.state.agent,
            self.state.goal
        );
        let observation = self.state.project();
        Ok(Self::snapshot(observation, 0.0, SnapshotStatus::Running))
    }

    /// Applies a 4-way move, then emits the resulting rank-3 pixel snapshot.
    ///
    /// Stepping onto the goal cell `Terminated`s the episode and pays
    /// `success_reward`; exhausting `config.max_steps` `Truncated`s it with
    /// reward `0.0`; anything else is `Running` with reward `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended (the agent reached the goal, or `steps` reached
    /// `config.max_steps`); call [`reset`](Environment::reset) first.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<PixelObservation>, EnvironmentError> {
        // Guard first, ahead of every mutation. A rejected step must leave the
        // step counter and the latent placement exactly as the terminal step
        // left them — and, because the counter cannot climb past `max_steps`,
        // `success_reward` below is never called with `step > max_steps`, where
        // it would go negative.
        self.guard.check()?;

        self.steps += 1;
        self.state.apply_move(action);
        // Same placement rule as `reset`: ahead of the sensor call, so a broken
        // move lands here rather than inside `paint_cell`.
        debug_assert!(
            self.state.is_valid(),
            "PixelGridState invariant violated after step: agent {}, goal {} (CELL_COUNT {CELL_COUNT})",
            self.state.agent,
            self.state.goal
        );
        let observation = self.state.project();

        let snap = if self.state.at_goal() {
            Self::snapshot(
                observation,
                success_reward(self.steps, self.config.max_steps),
                SnapshotStatus::Terminated,
            )
        } else if self.steps >= self.config.max_steps {
            Self::snapshot(observation, 0.0, SnapshotStatus::Truncated)
        } else {
            Self::snapshot(observation, 0.0, SnapshotStatus::Running)
        };
        // Single exit: the guard is fed the emitted snapshot's *own*
        // `EpisodeStatus` — the single source of truth for done-ness — not the
        // private `SnapshotStatus` display selector, so the two cannot disagree.
        self.guard.record(snap.status);
        Ok(snap)
    }
}

impl PixelGridState {
    pub(crate) fn is_valid(&self) -> bool {
        self.agent < CELL_COUNT_U32 && self.goal < CELL_COUNT_U32
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::environment::EpisodeStatus;

    // ── post-terminal step guard (ADR 0044) ──────────────────────────────────
    //
    // `PixelGridEnv` has both done paths, and they fail differently, so both are
    // covered: `Terminated` when the agent stands on the goal (`at_goal()` is a
    // live read that keeps holding, so an unguarded step re-emits `Terminated`
    // with a fresh success reward), and `Truncated` at `steps >= max_steps`
    // (past the cap the predicate keeps holding while `steps` climbs).

    /// Step budget for the guard tests: small enough to burn through, large
    /// enough that a one-step solve from cell 23 lands inside it.
    const GUARD_MAX_STEPS: usize = 3;

    /// Environment with fixed placement and a [`GUARD_MAX_STEPS`] budget.
    fn guard_env() -> PixelGridEnv {
        PixelGridEnv::with_config(PixelGridConfig::new(GUARD_MAX_STEPS, 0, false))
            .expect("valid config")
    }

    /// Resets, places the agent one cell left of the goal, and steps onto it.
    fn drive_to_termination(env: &mut PixelGridEnv) -> Snapshot<PixelObservation> {
        env.reset().expect("reset must succeed");
        env.state = PixelGridState::new(23, 24).expect("valid cell indices");
        env.step(PixelGridAction::Right)
            .expect("stepping onto the goal must succeed")
    }

    /// Resets and bumps the top-left wall until the step budget runs out. `Up`
    /// from cell `0` is a no-op, so the goal is never reached.
    fn drive_to_truncation(env: &mut PixelGridEnv) -> Snapshot<PixelObservation> {
        env.reset().expect("reset must succeed");
        let mut snap = env
            .step(PixelGridAction::Up)
            .expect("first step must succeed");
        while !snap.status.is_done() {
            snap = env
                .step(PixelGridAction::Up)
                .expect("step must succeed while the episode is running");
        }
        snap
    }

    /// `PixelGridEnv` satisfies the shared post-terminal conformance check on
    /// the `Terminated` path: once the agent reaches the goal, a further
    /// `step()` with a *legal* action fails with `StepAfterEpisodeEnd` carrying
    /// the status that ended the episode.
    #[test]
    fn rejects_post_terminal_step_after_goal() {
        let mut env = guard_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_termination, PixelGridAction::Up);
    }

    /// The same conformance check on the `Truncated` path — the ending that made
    /// `success_reward` reachable with `step > max_steps`.
    #[test]
    fn rejects_post_terminal_step_after_truncation() {
        let mut env = guard_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_truncation, PixelGridAction::Up);
    }

    /// Regression for what the guard removes: `at_goal()` is a live read, not a
    /// latch, so an unguarded post-terminal step would move the agent, tick the
    /// counter and re-emit `Terminated` with a fresh reward. A rejected step
    /// must mutate nothing.
    #[test]
    fn post_terminal_step_does_not_mutate_state() {
        let mut env = guard_env();
        let terminal = drive_to_termination(&mut env);
        let ended = terminal.status;
        assert_eq!(
            ended,
            EpisodeStatus::Terminated,
            "reaching the goal must terminate the episode"
        );

        let steps_at_end = env.steps();
        let placement_at_end = (env.state().agent(), env.state().goal());

        let err = env
            .step(PixelGridAction::Up)
            .expect_err("a step after termination must return Err, not another snapshot");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, ended,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.steps(),
            steps_at_end,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            (env.state().agent(), env.state().goal()),
            placement_at_end,
            "a rejected step must not move the agent"
        );
        assert_eq!(
            env.guard.status(),
            ended,
            "a rejected step must not reopen the episode"
        );
    }

    /// `success_reward` can no longer be called with `step > max_steps`, where
    /// `1 - 0.9 * (step / max_steps)` is negative and a goal reach would pay a
    /// *penalty*. The guard closes that by construction, not by clamping: the
    /// episode truncates at `max_steps` and every further step is rejected, so
    /// the counter cannot climb into the negative region and a late goal reach
    /// is unreachable rather than mispriced.
    #[test]
    fn success_reward_cannot_be_reached_past_max_steps() {
        // Direct evidence that the formula is the hazard it is claimed to be.
        assert!(
            success_reward(GUARD_MAX_STEPS + 1, GUARD_MAX_STEPS) < 0.0,
            "the premise of this test: past max_steps the formula goes negative"
        );

        let mut env = guard_env();
        let terminal = drive_to_truncation(&mut env);
        assert_eq!(
            terminal.status,
            EpisodeStatus::Truncated,
            "the step budget must truncate the episode"
        );
        assert_eq!(
            env.steps(),
            GUARD_MAX_STEPS,
            "truncation must land exactly on the budget"
        );

        // Walking towards the goal past the truncation is the sequence that used
        // to reach `success_reward` with `step > max_steps`; every call is now
        // rejected and the counter never advances.
        for action in [PixelGridAction::Down, PixelGridAction::Right] {
            for _ in 0..GRID_SIDE {
                assert!(
                    matches!(
                        env.step(action),
                        Err(EnvironmentError::StepAfterEpisodeEnd { .. })
                    ),
                    "the episode is over; no step may advance past max_steps"
                );
            }
        }
        assert_eq!(
            env.steps(),
            GUARD_MAX_STEPS,
            "steps must never exceed max_steps, so success_reward stays non-negative"
        );
        assert!(
            !env.state().at_goal(),
            "the rejected walk must not have carried the agent onto the goal"
        );

        // And on the path that *is* reachable, the terminal reward is
        // non-negative: the goal reach happens at or before the budget.
        let mut env = guard_env();
        let snap = drive_to_termination(&mut env);
        let reward: f32 = (snap.reward).into();
        assert!(
            reward >= 0.0,
            "a reachable goal reward must be non-negative, got {reward}"
        );
    }

    /// `reset()` re-opens a finished episode, so a latched guard cannot strand
    /// the environment for the rest of the run.
    #[test]
    fn reset_reopens_finished_episode() {
        let mut env = guard_env();
        drive_to_termination(&mut env);
        assert!(
            env.step(PixelGridAction::Up).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        let first = env.reset().expect("reset must succeed after termination");
        assert!(
            !first.status.is_done(),
            "a fresh episode must not start done"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );
        assert!(
            env.step(PixelGridAction::Up).is_ok(),
            "reset() must re-open the environment for a new episode"
        );
    }

    /// `reset_with_seed` delegates to `reset`, so it must clear the guard too.
    #[test]
    fn reset_with_seed_reopens_finished_episode() {
        let mut env = guard_env();
        drive_to_truncation(&mut env);

        env.reset_with_seed(999)
            .expect("reset_with_seed must succeed after truncation");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset_with_seed() must return the guard to Running"
        );
        assert!(
            env.step(PixelGridAction::Up).is_ok(),
            "reset_with_seed() must re-open the environment for a new episode"
        );
    }

    #[test]
    fn default_config_validates() {
        assert!(PixelGridConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_max_steps() {
        let bad = PixelGridConfig {
            max_steps: 0,
            ..Default::default()
        };
        assert!(PixelGridEnv::with_config(bad).is_err());
    }

    // ── cell-index range invariant ───────────────────────────────────────────
    // `new()` used to skip index validation and `project()` never checked
    // `is_valid()`, so an out-of-range state reached `paint_cell` and panicked
    // on the slice write. The tests below pin both halves of the fix: `new`
    // now rejects out-of-range indices, and `is_valid` recognizes them.

    /// `new` is the only public construction path, so it is where the
    /// `0..CELL_COUNT` invariant is enforced. The accepting side of `is_valid`
    /// is asserted alongside it; the rejecting side needs a state `new` refuses
    /// to build and lives in [`is_valid_rejects_out_of_range`].
    #[test]
    fn new_rejects_out_of_range() {
        let good = PixelGridState::new(0, 24).expect("valid cell indices");
        assert!(good.is_valid());

        for (agent, goal) in [(25, 0), (0, 25)] {
            let err = PixelGridState::new(agent, goal)
                .expect_err("an index past the last cell must be rejected");
            let StateError::InvalidData(msg) = err;
            assert!(
                msg.contains("out of range"),
                "error must name the violated range, got {msg}"
            );
        }
    }

    /// The last legal cell is inside the range: the check is `<`, not `<=`.
    #[test]
    fn new_accepts_boundary_index() {
        let last = CELL_COUNT_U32 - 1;
        let state = PixelGridState::new(last, last).expect("the last cell is in range");
        assert_eq!(state.agent(), last);
        assert_eq!(state.goal(), last);
        assert!(state.is_valid());
    }

    /// The rejecting half of `is_valid`, on fixtures `new` would refuse to
    /// build. Both fields are exercised independently, since `project` paints
    /// goal and agent through two separate `paint_cell` call sites.
    ///
    /// **Build configuration:** deliberately *not* gated on
    /// `debug_assertions` — this runs in every build. The `project`-based
    /// out-of-range tests below are release-only because `paint_cell`'s
    /// `debug_assert!` fires first; asserting the predicate alone needs no such
    /// gate. `project` is therefore never called on these fixtures.
    #[test]
    fn is_valid_rejects_out_of_range() {
        let last = CELL_COUNT_U32 - 1;
        assert!(
            PixelGridState {
                agent: last,
                goal: last,
            }
            .is_valid(),
            "the last cell is in range on both fields"
        );

        for (agent, goal) in [
            (CELL_COUNT_U32, last),  // agent one past the last cell
            (last, CELL_COUNT_U32),  // goal one past the last cell
            (CELL_COUNT_U32 + 7, 0), // agent well past the end
            (0, CELL_COUNT_U32 + 7), // goal well past the end
            (u32::MAX, u32::MAX),    // both saturated
        ] {
            let state = PixelGridState { agent, goal };
            assert!(
                !state.is_valid(),
                "({agent}, {goal}) is outside [0, {CELL_COUNT}) and must be invalid"
            );
        }
    }

    /// Painting every cell covers the frame exactly once: each cell's block is
    /// `CELL_PX` square, starts where the cell sits in the grid, and overlaps
    /// no other. This pins `CELL_ORIGINS`, the only place a cell index becomes
    /// a pixel offset.
    #[test]
    fn painting_every_cell_tiles_the_frame() {
        let mut pixels = vec![0u8; PIXEL_COUNT];
        for cell in 0..CELL_COUNT {
            // A colour per cell, never the background's zero.
            let tag = u8::try_from(cell + 1).expect("CELL_COUNT fits in u8");
            paint_cell(&mut pixels, cell, [tag; CHANNELS]);
        }
        for h in 0..IMG_SIDE {
            for w in 0..IMG_SIDE {
                let cell = (h / CELL_PX) * GRID_SIDE + w / CELL_PX;
                let want = u8::try_from(cell + 1).expect("CELL_COUNT fits in u8");
                let base = (h * IMG_SIDE + w) * CHANNELS;
                assert_eq!(
                    pixels[base..base + CHANNELS],
                    [want; CHANNELS],
                    "pixel ({h}, {w}) belongs to cell {cell}"
                );
            }
        }
    }

    /// An index with no cell paints nothing, at any size up to `usize::MAX`.
    ///
    /// **Build configuration:** release only, like the `project` tests below:
    /// in debug, `paint_cell`'s `debug_assert!` fires first.
    #[cfg(not(debug_assertions))]
    #[test]
    fn paint_cell_writes_nothing_for_an_index_with_no_cell() {
        for cell in [
            CELL_COUNT,
            CELL_COUNT + 1,
            u32::MAX as usize,
            usize::MAX / 2,
            usize::MAX,
        ] {
            let mut pixels = vec![0u8; PIXEL_COUNT];
            paint_cell(&mut pixels, cell, AGENT_RGB);
            assert!(
                pixels.iter().all(|&p| p == 0),
                "cell {cell} must leave the frame untouched"
            );
        }
    }

    /// `true` when any pixel in the frame carries `color`.
    #[cfg(not(debug_assertions))]
    fn frame_contains_block(obs: &PixelObservation, color: [u8; CHANNELS]) -> bool {
        obs.pixels().as_chunks::<CHANNELS>().0.contains(&color)
    }

    /// `true` when any pixel in the frame carries the agent color.
    #[cfg(not(debug_assertions))]
    fn frame_contains_agent_block(obs: &PixelObservation) -> bool {
        frame_contains_block(obs, AGENT_RGB)
    }

    /// Reads the RGB triple at pixel `(h, w)` of a rendered frame.
    #[cfg(not(debug_assertions))]
    fn pixel_at(obs: &PixelObservation, h: usize, w: usize) -> [u8; CHANNELS] {
        let base = (h * IMG_SIDE + w) * CHANNELS;
        [
            obs.pixels()[base],
            obs.pixels()[base + 1],
            obs.pixels()[base + 2],
        ]
    }

    /// Confirmed reproducer for the out-of-range panic:
    /// `PixelGridState::new(25, 0).project()` used to panic with `range end
    /// index 1203 out of range for slice of length 1200`.
    ///
    /// `new` now rejects those indices, so the invalid state is built by
    /// in-module struct literal — the only remaining way to produce one.
    ///
    /// **Build configuration:** this test is compiled only when
    /// `debug_assertions` is OFF, i.e. it runs under `cargo test --release` and
    /// NOT under a plain `cargo test`. The release path is the one the guard
    /// exists for; in debug, `paint_cell`'s `debug_assert!` fires first and the
    /// test would fail by design. Debug `cargo test` does not cover this; the
    /// fast tier's release run of this crate does (`cargo xtask test-fast`).
    #[cfg(not(debug_assertions))]
    #[test]
    fn project_is_total_for_out_of_range_cell() {
        // Construction-provably out of range; `new` would reject this pair.
        let state = PixelGridState {
            agent: CELL_COUNT_U32,
            goal: CELL_COUNT_U32 - 1,
        };
        assert!(!state.is_valid(), "fixture must be the invalid state");

        let obs = state.project();
        assert_eq!(
            obs.pixels().len(),
            PIXEL_COUNT,
            "a degraded frame must still be a full-size frame"
        );
        // The in-range goal is painted normally: the out-of-range agent is
        // dropped, not clamped onto a real cell (which would overwrite the goal
        // block with AGENT_RGB), and the frame is not blanked wholesale.
        assert_eq!(pixel_at(&obs, 16, 16), GOAL_RGB);
        assert_eq!(pixel_at(&obs, 19, 19), GOAL_RGB);
        assert!(
            !frame_contains_agent_block(&obs),
            "an out-of-range agent must render as absent, not relocated"
        );

        // The mirror case: `project` paints goal and agent through two separate
        // `paint_cell` call sites, so the goal site needs its own coverage.
        let state = PixelGridState {
            agent: 0,
            goal: CELL_COUNT_U32,
        };
        assert!(!state.is_valid(), "fixture must be the invalid state");

        let obs = state.project();
        assert_eq!(
            obs.pixels().len(),
            PIXEL_COUNT,
            "a degraded frame must still be a full-size frame"
        );
        // The in-range agent is painted normally; the out-of-range goal is
        // dropped rather than clamped onto a real cell.
        assert_eq!(pixel_at(&obs, 0, 0), AGENT_RGB);
        assert_eq!(pixel_at(&obs, 3, 3), AGENT_RGB);
        assert!(
            !frame_contains_block(&obs, GOAL_RGB),
            "an out-of-range goal must render as absent, not relocated"
        );
    }

    /// The absence marker is sound: no valid state can render a frame without an
    /// agent block, so "no agent block" unambiguously means "the latent was out
    /// of range" rather than "the agent is at some position".
    ///
    /// **Build configuration:** release only (`cargo test --release`); the
    /// invalid half of the comparison trips `paint_cell`'s `debug_assert!` in a
    /// debug build. See [`project_is_total_for_out_of_range_cell`].
    #[cfg(not(debug_assertions))]
    #[test]
    fn degraded_frame_is_distinguishable_from_every_valid_frame() {
        // Every reachable latent renders an agent block.
        for agent in 0..CELL_COUNT_U32 {
            for goal in 0..CELL_COUNT_U32 {
                let state = PixelGridState::new(agent, goal).expect("valid cell indices");
                assert!(
                    frame_contains_agent_block(&state.project()),
                    "valid state ({agent}, {goal}) must render an agent block"
                );
            }
        }

        // The degraded frame has none, so it is outside the image of `project`
        // over the valid domain.
        let degraded = PixelGridState {
            agent: CELL_COUNT_U32 + 7,
            goal: 0,
        }
        .project();
        assert!(
            !frame_contains_agent_block(&degraded),
            "the degraded frame must be distinguishable from every valid frame"
        );
    }

    #[test]
    fn observation_ranks_and_shapes() {
        assert_eq!(<PixelObservation as Observation>::SHAPE, [20, 20, 3]);
    }

    #[test]
    fn project_paints_agent_and_goal_blocks() {
        // Agent at cell 0 (top-left block), goal at cell 24 (bottom-right block).
        let obs = PixelGridState::new(0, 24)
            .expect("valid cell indices")
            .project();
        assert_eq!(obs.pixels().len(), PIXEL_COUNT);

        let pixel = |h: usize, w: usize| {
            let base = (h * IMG_SIDE + w) * CHANNELS;
            [
                obs.pixels()[base],
                obs.pixels()[base + 1],
                obs.pixels()[base + 2],
            ]
        };
        // Agent block spans rows/cols 0..4.
        assert_eq!(pixel(0, 0), AGENT_RGB);
        assert_eq!(pixel(3, 3), AGENT_RGB);
        // Goal block spans rows/cols 16..20.
        assert_eq!(pixel(16, 16), GOAL_RGB);
        assert_eq!(pixel(19, 19), GOAL_RGB);
        // A middle cell is background (black).
        assert_eq!(pixel(10, 10), [0, 0, 0]);
    }

    #[test]
    fn agent_on_goal_renders_agent_color() {
        let obs = PixelGridState::new(12, 12)
            .expect("valid cell indices")
            .project();
        // Cell 12 = row 2, col 2 → pixel block rows/cols 8..12.
        let base = (8 * IMG_SIDE + 8) * CHANNELS;
        assert_eq!(
            [
                obs.pixels()[base],
                obs.pixels()[base + 1],
                obs.pixels()[base + 2]
            ],
            AGENT_RGB
        );
    }

    #[test]
    fn action_index_round_trip() {
        for i in 0..PixelGridAction::ACTION_COUNT {
            assert_eq!(PixelGridAction::from_index(i).to_index(), i);
        }
    }

    #[test]
    #[should_panic(expected = "Index out of bounds")]
    fn action_from_index_out_of_bounds_panics() {
        let _ = PixelGridAction::from_index(4);
    }

    /// The row is the HWC pixel buffer in order, `PIXEL_COUNT` long, each byte
    /// divided by 255.
    #[test]
    fn pixel_observation_host_row_normalises_each_byte_in_order() {
        let obs = PixelGridState::new(3, 21)
            .expect("valid cell indices")
            .project();
        let mut row = Vec::new();
        obs.write_host_row(&mut row);

        assert_eq!(row.len(), PixelObservation::SHAPE.iter().product::<usize>());
        assert_eq!(row.len(), PIXEL_COUNT);
        for (i, (&value, &byte)) in row.iter().zip(obs.pixels()).enumerate() {
            assert_eq!(value, f32::from(byte) / 255.0, "element {i}");
        }
    }

    #[test]
    fn reset_is_deterministic_for_fixed_placement() {
        let cfg = PixelGridConfig::new(100, 0, false);
        let mut env = PixelGridEnv::with_config(cfg).expect("valid config");
        let snap = env.reset().unwrap();
        assert_eq!(snap.status, EpisodeStatus::Running);
        assert_eq!(env.state().agent(), 0);
        assert_eq!(env.state().goal(), 24);
    }

    #[test]
    fn random_placement_is_distinct_and_seeded() {
        let cfg = PixelGridConfig::new(100, 42, true);
        let mut a = PixelGridEnv::with_config(cfg).expect("valid config");
        let mut b = PixelGridEnv::with_config(cfg).expect("valid config");
        a.reset().unwrap();
        b.reset().unwrap();
        assert_ne!(a.state().agent(), a.state().goal());
        // Same seed → same placement.
        assert_eq!(a.state().agent(), b.state().agent());
        assert_eq!(a.state().goal(), b.state().goal());
    }

    #[test]
    fn wall_clamping_holds_position_at_edges() {
        // Agent at cell 0 (top-left). Up and Left are no-ops.
        let mut state = PixelGridState::new(0, 24).expect("valid cell indices");
        state.apply_move(PixelGridAction::Up);
        assert_eq!(state.agent(), 0);
        state.apply_move(PixelGridAction::Left);
        assert_eq!(state.agent(), 0);
        // Down moves to row 1 (cell 5); Right moves to col 1 (cell 1).
        let mut state = PixelGridState::new(0, 24).expect("valid cell indices");
        state.apply_move(PixelGridAction::Down);
        assert_eq!(state.agent(), 5);
        let mut state = PixelGridState::new(0, 24).expect("valid cell indices");
        state.apply_move(PixelGridAction::Right);
        assert_eq!(state.agent(), 1);
        // Agent at cell 24 (bottom-right). Down and Right are no-ops.
        let mut state = PixelGridState::new(24, 0).expect("valid cell indices");
        state.apply_move(PixelGridAction::Down);
        assert_eq!(state.agent(), 24);
        state.apply_move(PixelGridAction::Right);
        assert_eq!(state.agent(), 24);
    }

    #[test]
    fn reaching_goal_terminates_with_positive_reward() {
        // Place agent adjacent to goal: agent cell 23, goal cell 24 → one Right.
        let cfg = PixelGridConfig::new(100, 0, false);
        let mut env = PixelGridEnv::with_config(cfg).expect("valid config");
        env.reset().unwrap();
        // Override placement for a one-step solve.
        env.state = PixelGridState::new(23, 24).expect("valid cell indices");
        let snap = env.step(PixelGridAction::Right).unwrap();
        assert!(snap.status.is_done());
        assert_eq!(snap.status, EpisodeStatus::Terminated);
        let reward: f32 = (snap.reward).into();
        assert!(reward > 0.0, "goal reward must be positive, got {reward}");
        // 1 step / 100 max → 1 - 0.9 * 0.01 = 0.991.
        assert!((reward - 0.991).abs() < 1e-4, "reward was {reward}");
    }

    #[test]
    fn step_limit_truncates_with_zero_reward() {
        // Goal unreachable in 3 steps from a fixed corner if we move away/idle.
        let cfg = PixelGridConfig::new(3, 0, false);
        let mut env = PixelGridEnv::with_config(cfg).expect("valid config");
        env.reset().unwrap();
        // Bump the top-left corner: Up is a no-op, never reaching the goal.
        env.step(PixelGridAction::Up).unwrap();
        env.step(PixelGridAction::Up).unwrap();
        let snap = env.step(PixelGridAction::Up).unwrap();
        assert!(snap.status.is_done());
        assert_eq!(snap.status, EpisodeStatus::Truncated);
        let reward: f32 = (snap.reward).into();
        assert_eq!(reward, 0.0);
    }

    #[test]
    fn snapshot_observation_is_rank3() {
        let cfg = PixelGridConfig::new(100, 0, false);
        let mut env = PixelGridEnv::with_config(cfg).expect("valid config");
        let snap = env.reset().unwrap();
        assert_eq!(snap.observation.pixels().len(), PIXEL_COUNT);
        assert_eq!(<PixelObservation as Observation>::SHAPE, &[20, 20, 3]);
    }

    #[test]
    fn display_contains_step_budget() {
        let env =
            PixelGridEnv::with_config(PixelGridConfig::new(50, 0, false)).expect("valid config");
        let s = env.to_string();
        assert!(s.contains("PixelGridEnv"));
        assert!(s.contains("50"));
    }

    #[test]
    fn two_successive_resets_differ() {
        // With random placement the persistent RNG advances across resets, so
        // successive episodes must place the agent/goal on varying cells.
        // The grid is discrete, so a single pair could coincide by chance;
        // assert that many resets yield more than one distinct placement.
        let mut env =
            PixelGridEnv::with_config(PixelGridConfig::new(100, 7, true)).expect("valid config");
        let mut placements = std::collections::HashSet::new();
        for _ in 0..20 {
            env.reset().unwrap();
            placements.insert((env.state().agent(), env.state().goal()));
        }
        assert!(
            placements.len() > 1,
            "random_placement resets must vary across episodes"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env =
            PixelGridEnv::with_config(PixelGridConfig::new(100, 7, true)).expect("valid config");
        env.reset_with_seed(999).unwrap();
        let a = (env.state().agent(), env.state().goal());
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        env.reset_with_seed(999).unwrap();
        let b = (env.state().agent(), env.state().goal());
        assert_eq!(a, b, "reset_with_seed must reproduce the same placement");
    }
}
