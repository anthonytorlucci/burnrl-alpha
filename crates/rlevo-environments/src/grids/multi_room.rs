//! `MultiRoom`: traverse a sequence of rooms connected by closed doors.
//!
//! Ports Farama Minigrid's [`MultiRoomEnv`]. The world is a horizontal
//! strip divided into `num_rooms` equal-width rooms by vertical walls.
//! Each dividing wall contains a closed (but unlocked) door at the
//! corridor row; the agent must toggle each door open in turn to reach
//! the goal in the last room.
//!
//! This is the first grid environment whose rollout length scales with
//! a configurable structural knob (`num_rooms`), giving it a long-horizon
//! planning flavor without depending on randomization.
//!
//! ## Known deviation from upstream `MultiRoom`
//!
//! **This is a simplified fixed layout, not a port of upstream's procedural
//! generator.** Farama's `MiniGrid-MultiRoom-*` resamples the room count, each
//! room's size and position (recursive placement with backtracking), each
//! door's wall, position and color, and the agent and goal placements — every
//! episode is a different board. rlevo builds one uniform horizontal strip of
//! equal-width rooms, every door at `height / 2`, every door [`Color::Grey`].
//! The board is identical on every reset, so a policy can memorize it instead
//! of learning to explore; treat results here as a probe of planning and credit
//! assignment, not as comparable to published `MultiRoom` numbers. Porting the
//! generator is a distinct, larger piece of work than randomizing an env that
//! already ignores its `seed` (the family of fixes that gave other grid envs a
//! working `_rng`): it needs recursive room placement with overlap-rejection
//! backtracking and a connectivity guarantee, plus a decision on which
//! upstream target to reproduce — `MiniGrid-MultiRoom-N4-S5-v0` is misconfigured
//! for 6 rooms per its own docstring, while `-v1` corrects it to 4.
//!
//! ## Layout (3 rooms, `room_width` = 5, height = 5 — default)
//!
//! ```text
//! # # # # # # # # # # # # # # # #
//! # . . . # . . . . # . . . . . #
//! # A . . D . . . . D . . . . G #   D = Door (grey, closed)
//! # . . . # . . . . # . . . . . #   A = agent, start (1, 2) facing East
//! # # # # # # # # # # # # # # # #   G = goal (14, 2);  # = wall
//! ```
//!
//! Dividing walls sit at `$x = i \times \text{room\_width}$` for `i` in `1..num_rooms`. Each wall
//! has a single closed door at the corridor row (`height / 2`).
//!
//! | Observation | `$7 \times 7$` egocentric grid encoded as `[type, color, state]` per cell |
//! |-------------|------------------------------------------------------------------|
//! | Action      | `TurnLeft`, `TurnRight`, `Forward`, `Toggle`                     |
//! | Reward      | `success_reward(steps, max_steps)` on goal; `0.0` on timeout     |
//!
//! # Examples
//!
//! ```rust
//! use rlevo_environments::grids::multi_room::{MultiRoomConfig, MultiRoomEnv};
//! use rlevo_core::environment::Environment;
//!
//! let cfg = MultiRoomConfig::new(3, 5, 5, 300, 0);
//! let mut env = MultiRoomEnv::with_config(cfg, false).expect("valid config");
//! let snap = env.reset().unwrap();
//! println!("walls: {:?}", env.wall_columns());
//! ```
//!
//! [`MultiRoomEnv`]: https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/

use super::core::config_str::{parse_fields, parse_value};
use super::core::{
    Visibility,
    action::GridAction,
    agent::AgentState,
    build_snapshot,
    color::Color,
    direction::Direction,
    dynamics::{StepOutcome, apply_action},
    entity::{DoorState, Entity},
    grid::Grid,
    observation::GridObservation,
    observe_grid,
    render::render_ascii,
    reward::success_reward,
    state::GridState,
};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::episode::EpisodeGuard;
use serde::{Deserialize, Serialize};
use std::fmt::{Display, Formatter};
use std::str::FromStr;

/// Minimum per-room width; needs at least one interior column in each room.
const MIN_ROOM_WIDTH: usize = 3;
/// Minimum number of rooms.
///
/// Below this the env has no dividing wall and therefore no door to toggle —
/// the task it exists to pose disappears.
const MIN_NUM_ROOMS: usize = 2;
/// Minimum strip height.
///
/// Was a bare `5` literal in [`FromStr`] before it became a [`Validate`] guard;
/// named so the floor is stated once and reachable from the field docs.
const MIN_HEIGHT: usize = 5;
const DOOR_COLOR: Color = Color::Grey;

/// Configuration for [`MultiRoomEnv`].
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::grids::multi_room::MultiRoomConfig;
///
/// let cfg = MultiRoomConfig::new(3, 5, 5, 300, 0);
/// assert_eq!(cfg.total_width(), 16);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiRoomConfig {
    /// Number of rooms along the horizontal axis; must be `$\geq$` `MIN_NUM_ROOMS` (2).
    pub num_rooms: usize,
    /// Width of each individual room, including its right-hand wall; must be `$\geq$`
    /// `MIN_ROOM_WIDTH` (3).
    pub room_width: usize,
    /// Height of the strip in cells; must be `$\geq$` `MIN_HEIGHT` (5).
    pub height: usize,
    /// Maximum steps before the episode times out with reward `0.0`.
    pub max_steps: usize,
    /// Accepted but unused: this environment makes no random draws.
    ///
    /// rlevo's `MultiRoom` is a **simplified fixed layout that deviates from
    /// upstream** `MiniGrid-MultiRoom-*`, which resamples the room count, every
    /// room's size and position, and every door's wall, position and color on
    /// each reset. Here the strip, the doors (all at `height / 2`, all
    /// [`Color::Grey`]), the agent and the goal are the same on every reset, so
    /// a policy can memorize a single board. The layout builder is a pure
    /// function of `num_rooms` / `room_width` / `height` and never reads this
    /// field; a future procedural generator (recursive room placement with
    /// backtracking, resampled door walls/positions/colors) would be what
    /// finally reads it to seed those draws. Until such a generator exists,
    /// this value cannot change any observation, reward, or transition.
    ///
    /// The field is kept so every grid env presents the same config surface.
    pub seed: u64,
}

impl MultiRoomConfig {
    /// Creates a [`MultiRoomConfig`] with the given parameters.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::grids::multi_room::MultiRoomConfig;
    ///
    /// let cfg = MultiRoomConfig::new(2, 4, 5, 160, 0);
    /// assert_eq!(cfg.total_width(), 9);
    /// ```
    #[must_use]
    pub const fn new(
        num_rooms: usize,
        room_width: usize,
        height: usize,
        max_steps: usize,
        seed: u64,
    ) -> Self {
        Self {
            num_rooms,
            room_width,
            height,
            max_steps,
            seed,
        }
    }

    /// Total grid width including the outer walls.
    #[must_use]
    pub const fn total_width(&self) -> usize {
        self.num_rooms * self.room_width + 1
    }
}

impl Default for MultiRoomConfig {
    fn default() -> Self {
        let num_rooms = 3;
        let room_width = 5;
        let height = 5;
        Self {
            num_rooms,
            room_width,
            height,
            max_steps: 4 * num_rooms * room_width * height,
            seed: 0,
        }
    }
}

impl Validate for MultiRoomConfig {
    /// Rejects `num_rooms` below `MIN_NUM_ROOMS` (2), `room_width` below
    /// `MIN_ROOM_WIDTH` (3), `height` below `MIN_HEIGHT` (5), and a zero
    /// `max_steps`.
    ///
    /// The three floors live **here**, not only in [`FromStr`]: `MultiRoomConfig`
    /// derives `Deserialize`, so a config loaded from a file is user-supplied
    /// runtime data that never passes through `from_str` (rules.md §4 — "if an
    /// invalid value can arrive via `Deserialize`, it must be an `Err`").
    /// Measured below the floors: `num_rooms = 1` silently built a
    /// **single-room** env with no dividing wall and no door at all
    /// (`wall_columns()` returned `[]`); `room_width = 2` built rooms of a single
    /// interior column; `height = 2` put the corridor row, its doors and the goal
    /// on the bottom border wall.
    ///
    /// `at_least` subsumes the previous `nonzero` checks — every floor is `>= 1`,
    /// so zeros are still rejected, now as
    /// [`ConstraintKind::TooSmall`](rlevo_core::config::ConstraintKind::TooSmall).
    /// `max_steps` keeps `nonzero`: it has no floor above 1.
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "MultiRoomConfig";
        config::at_least(C, "num_rooms", self.num_rooms, MIN_NUM_ROOMS)?;
        config::at_least(C, "room_width", self.room_width, MIN_ROOM_WIDTH)?;
        config::at_least(C, "height", self.height, MIN_HEIGHT)?;
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

impl FromStr for MultiRoomConfig {
    type Err = String;

    /// Parses `"num_rooms=3,room_width=5,height=5,max_steps=300,seed=0"` (keys in
    /// any order) or the positional form `"3,5,5,300,0"`.
    ///
    /// # Errors
    ///
    /// Returns the offending key/value, or the [`Validate`] rejection — the same
    /// guard [`MultiRoomEnv::with_config`] applies, so this parser cannot admit a
    /// config that construction would refuse.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut cfg = Self::default();
        parse_fields(
            s,
            &["num_rooms", "room_width", "height", "max_steps", "seed"],
            |key, value| {
                match key {
                    "num_rooms" => cfg.num_rooms = parse_value(key, value)?,
                    "room_width" => cfg.room_width = parse_value(key, value)?,
                    "height" => cfg.height = parse_value(key, value)?,
                    "max_steps" => cfg.max_steps = parse_value(key, value)?,
                    "seed" => cfg.seed = parse_value(key, value)?,
                    other => return Err(format!("unknown key `{other}`")),
                }
                Ok(())
            },
        )?;
        // Unlike the square-grid envs there is no single `size` worth appending:
        // `ConfigError`'s own `Display` already names the config, the field and
        // the offending count.
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// Minigrid's `MultiRoom` environment.
///
/// The world is a horizontal strip of rooms connected by closed (unlocked)
/// doors; the agent must toggle each door open in sequence to reach the goal
/// in the last room. Rollout length scales with [`MultiRoomConfig::num_rooms`],
/// making this suitable for testing long-horizon planning and credit assignment.
///
/// Implements [`Environment`] with [`GridObservation`] / [`GridAction`] /
/// [`ScalarReward`](rlevo_core::reward::ScalarReward).
///
/// Reaching the goal (or exhausting `max_steps`) ends the episode; a
/// [`step`](Environment::step) taken afterwards is rejected with
/// [`EnvironmentError::StepAfterEpisodeEnd`] — see the [`EpisodeGuard`] field.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::grids::multi_room::MultiRoomEnv;
/// use rlevo_core::environment::Environment;
///
/// let mut env = MultiRoomEnv::default();
/// let snap = env.reset().unwrap();
/// println!("wall cols: {:?}", env.wall_columns());
/// ```
#[derive(Debug)]
pub struct MultiRoomEnv {
    state: GridState,
    config: MultiRoomConfig,
    steps: usize,
    render: bool,
    /// Rejects a `step()` taken after the episode ended. Without it the strip
    /// keeps walking, and two things go wrong — both measured on the default
    /// 3-room board, whose optimal rollout terminates on step 15 with reward
    /// `0.955`:
    ///
    /// 1. **The goal is never consumed.** `step_forward` moves the agent *onto*
    ///    the `Entity::Goal` cell but leaves the entity in the grid, so
    ///    `TurnLeft, TurnLeft, Forward` (off the goal) then `TurnLeft, TurnLeft,
    ///    Forward` (back onto it) re-raises `StepOutcome::ReachedGoal` and pays
    ///    `success_reward` a second time — a further `0.934` at step 22, taking
    ///    the episode return to `1.889` for a task worth at most `1.0`. The goal
    ///    can be farmed indefinitely until `max_steps` drives the payout
    ///    negative.
    /// 2. **`steps` keeps advancing.** Every post-terminal call increments the
    ///    counter (15 → 22 above), so `steps()` no longer reports the true
    ///    episode length *and* it is the numerator of
    ///    `success_reward(steps, max_steps)`, discounting every later payout.
    ///
    /// The unguarded intermediate calls are worse than merely extra: they emit
    /// `Running` snapshots after a `Terminated` one, silently resurrecting the
    /// episode for any rollout loop that watches `is_done()`.
    guard: EpisodeGuard,
}

impl MultiRoomEnv {
    /// Emission-model visibility policy: does this environment's agent see
    /// through opaque cells?
    ///
    /// The rlevo spelling of canonical Minigrid's `see_through_walls`
    /// constructor argument. Read only by this environment's `observe` method,
    /// and an inherent const rather than a config field because it is part of
    /// the task definition, not a knob a caller tunes.
    ///
    /// [`Visibility::Occluded`], because canonical
    /// `minigrid/envs/multiroom.py` **omits** `see_through_walls` entirely and
    /// so inherits `MiniGridEnv.__init__`'s `see_through_walls=False` default:
    /// upstream, occlusion is on unless an env opts out, and this one does not.
    /// See ADR 0063 (`docs/adr/0063-grid-visibility-occlusion.md`) for the
    /// whole twelve-environment table.
    const VISIBILITY: Visibility = Visibility::Occluded;

    /// Constructs a [`MultiRoomEnv`] from an explicit configuration.
    ///
    /// Immediately builds the initial grid state. Call [`Environment::reset`]
    /// before the first [`Environment::step`] to obtain the first observation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::grids::multi_room::{MultiRoomConfig, MultiRoomEnv};
    ///
    /// let env = MultiRoomEnv::with_config(
    ///     MultiRoomConfig::new(3, 5, 5, 300, 0),
    ///     true, // render ASCII grid to stdout
    /// )
    /// .expect("valid config");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`]: `num_rooms`
    /// below `MIN_NUM_ROOMS` (2), `room_width` below `MIN_ROOM_WIDTH` (3),
    /// `height` below `MIN_HEIGHT` (5), or a zero `max_steps`. This is the
    /// construction chokepoint (rules.md §4), so it also rejects a config that
    /// arrived by `Deserialize` or struct-update syntax without passing through
    /// [`FromStr`].
    pub fn with_config(config: MultiRoomConfig, render: bool) -> Result<Self, ConfigError> {
        config.validate()?;
        let state = Self::build(&config);
        Ok(Self {
            state,
            config,
            steps: 0,
            render,
            guard: EpisodeGuard::new(),
        })
    }

    /// Returns the environment's active configuration.
    #[must_use]
    pub const fn config(&self) -> &MultiRoomConfig {
        &self.config
    }

    /// Returns the number of steps taken since the last reset.
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Returns a reference to the current grid state.
    #[must_use]
    pub const fn state(&self) -> &GridState {
        &self.state
    }

    /// Renders the current grid state as an ASCII string.
    #[must_use]
    pub fn ascii(&self) -> String {
        render_ascii(&self.state.grid, &self.state.agent)
    }

    /// World x coordinates of each interior dividing wall column.
    #[must_use]
    pub fn wall_columns(&self) -> Vec<i32> {
        #[allow(clippy::cast_possible_wrap)]
        let rw = self.config.room_width as i32;
        (1..self.config.num_rooms)
            .map(|i| {
                #[allow(clippy::cast_possible_wrap)]
                let ii = i as i32;
                ii * rw
            })
            .collect()
    }

    fn build(config: &MultiRoomConfig) -> GridState {
        let total_w = config.total_width();
        let mut grid = Grid::new(total_w, config.height);
        grid.draw_walls();

        #[allow(clippy::cast_possible_wrap)]
        let height = config.height as i32;
        #[allow(clippy::cast_possible_wrap)]
        let room_width = config.room_width as i32;
        let corridor_row = height / 2;

        // Interior vertical dividing walls at col i * room_width for
        // i in 1..num_rooms. Each wall has a single closed door at the
        // corridor row.
        for i in 1..config.num_rooms {
            #[allow(clippy::cast_possible_wrap)]
            let wall_col = (i as i32) * room_width;
            for y in 1..height - 1 {
                grid.set(wall_col, y, Entity::Wall);
            }
            grid.set(
                wall_col,
                corridor_row,
                Entity::Door(DOOR_COLOR, DoorState::Closed),
            );
        }

        // Goal in the right-most room, at the corridor row one cell west
        // of the outer wall.
        #[allow(clippy::cast_possible_wrap)]
        let goal_x = (total_w - 2) as i32;
        grid.set(goal_x, corridor_row, Entity::Goal);

        let agent = AgentState::new(1, corridor_row, Direction::East);
        GridState::new(grid, agent)
    }

    fn emit(
        &self,
        observation: GridObservation,
        reward: f32,
        status: EpisodeStatus,
    ) -> Snapshot<GridObservation> {
        if self.render {
            println!("{}", self.ascii());
        }
        build_snapshot(observation, reward, status)
    }
}

impl Display for MultiRoomEnv {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MultiRoomEnv(num_rooms={}, step={}/{})",
            self.config.num_rooms, self.steps, self.config.max_steps
        )
    }
}

impl Default for MultiRoomEnv {
    fn default() -> Self {
        Self::with_config(MultiRoomConfig::default(), false).expect("default config must validate")
    }
}

impl MultiRoomEnv {
    /// The emission model: the egocentric view of the current state.
    fn observe(&self) -> GridObservation {
        observe_grid(&self.state, Self::VISIBILITY)
    }
}

impl Environment for MultiRoomEnv {
    type ObservationType = super::core::GridObservation;
    type ActionType = GridAction;

    /// Rebuilds the fixed strip, re-closes every door, and re-opens the episode.
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<super::core::GridObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = Self::build(&self.config);
        self.steps = 0;
        let observation = self.observe();
        Ok(self.emit(observation, 0.0, EpisodeStatus::Running))
    }

    /// Applies one grid action and returns the resulting snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended; call [`reset`](Environment::reset) first.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<super::core::GridObservation>, EnvironmentError> {
        // Guard first: before `steps` advances and before `apply_action` touches
        // the grid or the agent. A rejected call must leave the environment
        // bit-identical — and it must precede any future random draw, or the
        // seed stream would depend on how many illegal steps a caller made
        // (ADR 0029).
        self.guard.check()?;

        self.steps += 1;
        let outcome = apply_action(&mut self.state.grid, &mut self.state.agent, action);
        let (reward, status) = match outcome {
            StepOutcome::ReachedGoal => (
                success_reward(self.steps, self.config.max_steps),
                EpisodeStatus::Terminated,
            ),
            StepOutcome::HitLava => (0.0, EpisodeStatus::Terminated),
            _ if self.steps >= self.config.max_steps => (0.0, EpisodeStatus::Truncated),
            _ => (0.0, EpisodeStatus::Running),
        };
        let observation = self.observe();
        // Single exit: the guard is fed the emitted snapshot's own status, so it
        // cannot disagree with what the caller received.
        let snapshot = self.emit(observation, reward, status);
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

/// Draws the grid and the agent, as every grid environment does.
impl rlevo_core::render::SceneSource for MultiRoomEnv {
    fn scene(&self) -> rlevo_core::render::Scene {
        crate::grids::core::render::grid_scene(&self.state.grid, &self.state.agent)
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
    // Test-only: the `Visibility` dispatch point and the byte a masked cell
    // carries, both read by
    // `test_multi_room_occlusion_hides_the_goal_behind_the_next_closed_door`.
    use super::super::core::{UNSEEN_TYPE, VIEW_SIZE, mask_view};
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::config::ConstraintKind;

    fn default_env() -> MultiRoomEnv {
        MultiRoomEnv::with_config(MultiRoomConfig::default(), false).expect("valid config")
    }

    /// The optimal rollout on the default 3-room board: open door one, cross,
    /// open door two, cross, step onto the goal at (14, 2).
    const OPTIMAL_ROLLOUT: [GridAction; 15] = [
        GridAction::Forward, // (2, 2)
        GridAction::Forward, // (3, 2)
        GridAction::Forward, // (4, 2)
        GridAction::Toggle,  // open door at (5, 2)
        GridAction::Forward, // (5, 2)
        GridAction::Forward, // (6, 2)
        GridAction::Forward, // (7, 2)
        GridAction::Forward, // (8, 2)
        GridAction::Forward, // (9, 2)
        GridAction::Toggle,  // open door at (10, 2)
        GridAction::Forward, // (10, 2)
        GridAction::Forward, // (11, 2)
        GridAction::Forward, // (12, 2)
        GridAction::Forward, // (13, 2)
        GridAction::Forward, // (14, 2) goal
    ];

    /// Drives `env` to termination **by reaching the goal**, through real
    /// `step()` calls only, and returns the terminal snapshot.
    ///
    /// Deliberately not the step-limit ending, whose `Truncated` ending has
    /// its own test, `timeout_truncates_with_zero_reward`.
    fn drive_to_goal(env: &mut MultiRoomEnv) -> Snapshot<GridObservation> {
        env.reset().expect("reset must succeed");
        let mut last = None;
        for action in OPTIMAL_ROLLOUT {
            last = Some(env.step(action).expect("the optimal rollout must succeed"));
        }
        last.expect("the rollout is non-empty")
    }

    #[test]
    fn default_config_validates() {
        assert!(MultiRoomConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_num_rooms() {
        let bad = MultiRoomConfig {
            num_rooms: 0,
            ..Default::default()
        };
        assert!(MultiRoomEnv::with_config(bad, false).is_err());
    }

    #[test]
    fn default_config() {
        let cfg = MultiRoomConfig::default();
        assert_eq!(cfg.num_rooms, 3);
        assert_eq!(cfg.room_width, 5);
        assert_eq!(cfg.total_width(), 16);
    }

    #[test]
    fn fromstr_rejects_too_few_rooms() {
        assert!("num_rooms=1".parse::<MultiRoomConfig>().is_err());
    }

    #[test]
    fn fromstr_rejects_narrow_rooms() {
        assert!(
            "num_rooms=3,room_width=2"
                .parse::<MultiRoomConfig>()
                .is_err()
        );
    }

    /// The three structural floors were enforced only in [`FromStr`], so a
    /// config built by `Deserialize` or struct-update syntax reached `build`.
    /// Measured: `num_rooms = 1` produced a silent single-room env whose
    /// `wall_columns()` was empty — no dividing wall, no door, the whole task
    /// gone. The guard now lives in [`Validate`], which `with_config` runs
    /// (ADR 0026 chokepoint).
    #[test]
    fn with_config_rejects_num_rooms_below_min() {
        let bad = MultiRoomConfig {
            num_rooms: MIN_NUM_ROOMS - 1,
            ..Default::default()
        };
        let err = MultiRoomEnv::with_config(bad, false).unwrap_err();
        assert_eq!(err.config, "MultiRoomConfig");
        assert_eq!(err.field, "num_rooms");
        assert_eq!(
            err.kind,
            ConstraintKind::TooSmall {
                min: MIN_NUM_ROOMS as u64,
                got: (MIN_NUM_ROOMS - 1) as u64,
            }
        );
    }

    /// `room_width = 2` used to build rooms with a single interior column.
    #[test]
    fn with_config_rejects_room_width_below_min() {
        let bad = MultiRoomConfig {
            room_width: MIN_ROOM_WIDTH - 1,
            ..Default::default()
        };
        let err = MultiRoomEnv::with_config(bad, false).unwrap_err();
        assert_eq!(err.config, "MultiRoomConfig");
        assert_eq!(err.field, "room_width");
        assert_eq!(
            err.kind,
            ConstraintKind::TooSmall {
                min: MIN_ROOM_WIDTH as u64,
                got: (MIN_ROOM_WIDTH - 1) as u64,
            }
        );
    }

    /// `height = 2` used to build a degenerate strip whose corridor row — agent,
    /// doors and goal — sat on the bottom border wall.
    #[test]
    fn with_config_rejects_height_below_min() {
        let bad = MultiRoomConfig {
            height: MIN_HEIGHT - 1,
            ..Default::default()
        };
        let err = MultiRoomEnv::with_config(bad, false).unwrap_err();
        assert_eq!(err.config, "MultiRoomConfig");
        assert_eq!(err.field, "height");
        assert_eq!(
            err.kind,
            ConstraintKind::TooSmall {
                min: MIN_HEIGHT as u64,
                got: (MIN_HEIGHT - 1) as u64,
            }
        );
    }

    #[test]
    fn build_places_doors_at_corridor_row() {
        let env = default_env();
        let grid = &env.state().grid;
        // num_rooms=3, room_width=5, height=5 → walls at cols 5, 10.
        // corridor_row = 5/2 = 2.
        assert_eq!(grid.get(5, 2), Entity::Door(DOOR_COLOR, DoorState::Closed));
        assert_eq!(grid.get(10, 2), Entity::Door(DOOR_COLOR, DoorState::Closed));
        // Walls above and below the door on each dividing column.
        assert_eq!(grid.get(5, 1), Entity::Wall);
        assert_eq!(grid.get(5, 3), Entity::Wall);
        assert_eq!(grid.get(10, 1), Entity::Wall);
        // Goal at (14, 2).
        assert_eq!(grid.get(14, 2), Entity::Goal);
        // Agent at (1, 2) facing east.
        assert_eq!(env.state().agent.x, 1);
        assert_eq!(env.state().agent.y, 2);
        assert_eq!(env.state().agent.direction, Direction::East);
    }

    #[test]
    fn closed_door_blocks_movement() {
        let mut env = default_env();
        env.reset().unwrap();
        // Walk east three steps then bump the closed door at (5, 2).
        env.step(GridAction::Forward).unwrap(); // (2, 2)
        env.step(GridAction::Forward).unwrap(); // (3, 2)
        env.step(GridAction::Forward).unwrap(); // (4, 2)
        let snap = env.step(GridAction::Forward).unwrap();
        assert!(!snap.status.is_done());
        assert_eq!(env.state().agent.x, 4);
    }

    #[test]
    fn optimal_rollout_opens_both_doors_and_reaches_goal() {
        let mut env = default_env();
        env.reset().unwrap();
        // Room 1 → Room 2 → Room 3 rollout.
        let script = [
            GridAction::Forward, // (2, 2)
            GridAction::Forward, // (3, 2)
            GridAction::Forward, // (4, 2)
            GridAction::Toggle,  // open door at (5, 2)
            GridAction::Forward, // (5, 2)
            GridAction::Forward, // (6, 2)
            GridAction::Forward, // (7, 2)
            GridAction::Forward, // (8, 2)
            GridAction::Forward, // (9, 2)
            GridAction::Toggle,  // open door at (10, 2)
            GridAction::Forward, // (10, 2)
            GridAction::Forward, // (11, 2)
            GridAction::Forward, // (12, 2)
            GridAction::Forward, // (13, 2)
            GridAction::Forward, // (14, 2) goal
        ];
        let mut last = None;
        for a in script {
            last = Some(env.step(a).unwrap());
        }
        let snap = last.unwrap();
        assert!(snap.status.is_done());
        let reward: f32 = (snap.reward).into();
        assert!(reward > 0.9, "reward was {reward}");
    }

    #[test]
    fn reset_is_deterministic() {
        let cfg = MultiRoomConfig::new(3, 5, 5, 300, 2);
        let mut a = MultiRoomEnv::with_config(cfg, false).expect("valid config");
        let mut b = MultiRoomEnv::with_config(cfg, false).expect("valid config");
        let sa = a.reset().unwrap();
        let sb = b.reset().unwrap();
        assert_eq!(sa.observation, sb.observation);
    }

    #[test]
    fn wall_columns_match_num_rooms() {
        let env = default_env();
        assert_eq!(env.wall_columns(), vec![5, 10]);
    }

    #[test]
    fn timeout_truncates_with_zero_reward() {
        let cfg = MultiRoomConfig::new(3, 5, 5, 3, 0);
        let mut env = MultiRoomEnv::with_config(cfg, false).expect("valid config");
        env.reset().unwrap();
        env.step(GridAction::TurnLeft).unwrap();
        env.step(GridAction::TurnLeft).unwrap();
        let snap = env.step(GridAction::TurnLeft).unwrap();
        assert_eq!(snap.status, EpisodeStatus::Truncated);
        let reward: f32 = (snap.reward).into();
        assert_eq!(reward, 0.0);
    }

    #[test]
    fn reset_clears_step_counter() {
        let mut env = default_env();
        env.reset().unwrap();
        env.step(GridAction::TurnLeft).unwrap();
        assert_eq!(env.steps(), 1);
        env.reset().unwrap();
        assert_eq!(env.steps(), 0);
    }

    /// Occlusion is not decoration here: a cell that encoded a real entity under
    /// the previous, unoccluded (see-through) emission model must now be able
    /// to encode as *unseen*.
    ///
    /// The pose is the one that decides the task. The agent is driven through
    /// the real dynamics — open door one, walk into room two, stop nose-to-nose
    /// with door two — and the assertion is on the observation the environment
    /// itself **emitted** on that step, not on a hand-built state. From there the
    /// goal is five cells straight ahead, inside the view window, and the closed
    /// door plus its wall column stand between: the whole reason to toggle is
    /// invisible until it is toggled.
    ///
    /// The occlusion here is structural rather than lucky: every dividing wall
    /// spans the full interior height with only the door punched through it, so
    /// unlike `FourRooms` — whose cross openings let the flood fill leak sideways
    /// into the next room, leaving its goal maskable from any pose in only 2 of
    /// 12 seeds — there is no route around it from any pose in this room.
    #[test]
    fn test_multi_room_occlusion_hides_the_goal_behind_the_next_closed_door() {
        let mut env = default_env();
        env.reset().expect("reset");
        assert_eq!(
            env.wall_columns(),
            vec![5, 10],
            "the default strip's dividers"
        );
        assert_eq!(env.state().grid.get(14, 2), Entity::Goal, "goal at (14, 2)");

        // Open door one, cross into room two, stop in front of door two.
        let script = [
            GridAction::Forward, // (2, 2)
            GridAction::Forward, // (3, 2)
            GridAction::Forward, // (4, 2)
            GridAction::Toggle,  // open the door at (5, 2)
            GridAction::Forward, // (5, 2)
            GridAction::Forward, // (6, 2)
            GridAction::Forward, // (7, 2)
            GridAction::Forward, // (8, 2)
            GridAction::Forward, // (9, 2) — nose to nose with the door at (10, 2)
        ];
        let mut last = None;
        for action in script {
            last = Some(env.step(action).expect("step"));
        }
        let snapshot = last.expect("the script is non-empty");
        let agent = env.state().agent;
        assert_eq!(
            (agent.x, agent.y, agent.direction),
            (9, 2, Direction::East),
            "the script must land the agent in front of the second door"
        );
        assert_eq!(
            env.state().grid.get(10, 2),
            Entity::Door(DOOR_COLOR, DoorState::Closed),
            "door two must still be shut — it is the occluder under test"
        );

        let masked = mask_view(&env.state().grid, &agent, MultiRoomEnv::VISIBILITY);
        let occluded = snapshot.observation;
        let see_through = observe_grid(env.state(), Visibility::SeeThrough);

        // (row 1, col 3) is the goal: five cells straight ahead.
        let (row, col) = (1, 3);
        assert_eq!(
            see_through.view[row][col][0],
            Entity::Goal.type_u8(),
            "the unoccluded (see-through) emission model reported the goal through two rooms of wall"
        );
        assert_eq!(
            occluded.view[row][col],
            [UNSEEN_TYPE, 0, 0],
            "the goal must now encode as unseen — this env inherits canonical's \
             see_through_walls=False default"
        );
        assert_eq!(
            masked[5][3],
            Some(Entity::Door(DOOR_COLOR, DoorState::Closed)),
            "the shut door one cell ahead is itself visible — the agent sees what blocks it"
        );

        // Differ *exactly* on the hidden set, in both directions: a bare
        // "something is masked" would also pass if occlusion leaked into cells it
        // must not touch.
        for (r, c) in (0..VIEW_SIZE).flat_map(|r| (0..VIEW_SIZE).map(move |c| (r, c))) {
            if masked[r][c].is_none() {
                assert_eq!(
                    occluded.view[r][c],
                    [UNSEEN_TYPE, 0, 0],
                    "hidden cell ({r}, {c}) must encode as the unseen triple"
                );
                assert_ne!(
                    occluded.view[r][c], see_through.view[r][c],
                    "hidden cell ({r}, {c}) must not encode the same as the seen one"
                );
            } else {
                assert_eq!(
                    occluded.view[r][c], see_through.view[r][c],
                    "visible cell ({r}, {c}) must be unaffected by occlusion"
                );
            }
        }

        assert_eq!(
            MultiRoomEnv::VISIBILITY,
            Visibility::Occluded,
            "multiroom.py omits see_through_walls, so MiniGridEnv's False default applies"
        );
    }

    // ── post-terminal step guard (ADR 0044) ──────────────────────────────────

    /// Verifies `MultiRoomEnv` satisfies the shared post-terminal conformance
    /// check: once the agent has stepped onto the goal, a further legal `step()`
    /// fails with `StepAfterEpisodeEnd` carrying the status that ended the
    /// episode.
    #[test]
    fn test_multi_room_rejects_post_terminal_step() {
        let mut env = default_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_goal, GridAction::Forward);
    }

    /// Regression for the concrete defect the guard prevents.
    ///
    /// `step_forward` moves the agent onto the goal cell but never clears
    /// `Entity::Goal`, so an unguarded rollout could turn around, step off, and
    /// step back on to re-raise `StepOutcome::ReachedGoal` and collect
    /// `success_reward` again — measured at `+0.934` on top of the terminal
    /// `0.955`, a return of `1.889` on a task worth at most `1.0`. Each of those
    /// calls also advanced `steps` (15 → 22), which is both the reported episode
    /// length and the numerator of `success_reward`. A rejected step must mutate
    /// nothing at all.
    #[test]
    fn test_multi_room_post_terminal_step_does_not_refarm_the_goal() {
        let mut env = default_env();
        let terminal = drive_to_goal(&mut env);
        assert!(
            terminal.status.is_done(),
            "reaching the goal must end the episode"
        );

        let steps_at_end = env.steps();
        let agent_at_end = env.state().agent;
        assert_eq!(
            env.state().grid.get(14, 2),
            Entity::Goal,
            "the goal entity survives arrival — that is what made re-farming possible"
        );

        // The first move of the off-and-back-on re-farm loop.
        let err = env
            .step(GridAction::TurnLeft)
            .expect_err("a step after the goal must return Err, not another payout");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, terminal.status,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.steps(),
            steps_at_end,
            "a rejected step must not advance the step counter"
        );
        assert_eq!(
            (
                env.state().agent.x,
                env.state().agent.y,
                env.state().agent.direction
            ),
            (agent_at_end.x, agent_at_end.y, agent_at_end.direction),
            "a rejected step must not move or turn the agent"
        );
        assert_eq!(
            env.guard.status(),
            terminal.status,
            "a rejected step must not reopen the episode"
        );
    }

    /// Verifies `reset()` re-opens a terminated episode, so a guard that has
    /// latched cannot strand the environment for the rest of the run.
    #[test]
    fn test_multi_room_reset_reopens_terminated_episode() {
        let mut env = default_env();
        drive_to_goal(&mut env);
        assert!(
            env.step(GridAction::TurnLeft).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );

        let snap = env
            .step(GridAction::Forward)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
        assert_eq!(env.steps(), 1, "reset() must restart the step counter");
        assert_eq!(
            (env.state().agent.x, env.state().agent.y),
            (2, 2),
            "the fresh episode starts back at (1, 2) and the first Forward advances one cell"
        );
    }
}
