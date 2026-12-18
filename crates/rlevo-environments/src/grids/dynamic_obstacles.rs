//! Reach the goal while randomly moving ball obstacles roam the room.
//!
//! Ports Farama Minigrid's [`DynamicObstaclesEnv`]. The grid is otherwise
//! empty, but a configurable number of [`Ball`] entities perform a
//! random-walk after every agent action. Balls are *not* passable — the agent
//! cannot step onto them — but a ball can move *onto the agent's cell*,
//! which yields a reward of `$-1.0$` and terminates the episode.
//!
//! Balls are spawned in random interior cells (excluding the agent start and
//! goal) during `reset`. The RNG is seeded, so resets are deterministic and
//! fully reproducible for tests and benchmarks.
//!
//! ## Layout (default `size = 6`, 1 obstacle — position random)
//!
//! ```text
//! # # # # # #
//! # A . . . #   A = agent (1, 1), facing East
//! # . . B . #   B = ball obstacle (random spawn)
//! # . . . . #
//! # . . . G #   G = goal (4, 4)
//! # # # # # #
//! ```
//!
//! - `A` — agent start (1, 1), facing East
//! - `B` — blue ball obstacle (exact position varies by seed)
//! - `G` — goal (`size - 2`, `size - 2`)
//! - `.` — empty passable cell
//!
//! ## Termination conditions
//!
//! | Condition | Reward | Status |
//! |---|---|---|
//! | Agent reaches goal | `success_reward(steps, max_steps)` | `Terminated` |
//! | Ball moves onto agent | `$-1.0$` | `Terminated` |
//! | Step budget reached first | `0.0` | `Truncated` |
//!
//! ## Observation and action spaces
//!
//! | | Dimension | Description |
//! |---|---|---|
//! | Observation | 3 | `[agent_x, agent_y, agent_dir]` |
//! | Action | 3 | `TurnLeft`, `TurnRight`, `Forward` (one-hot) |
//! | Reward | 1 | Scalar |
//!
//! ## Example
//!
//! ```rust
//! use rlevo_environments::grids::dynamic_obstacles::{DynamicObstaclesConfig, DynamicObstaclesEnv};
//! use rlevo_core::environment::Environment;
//!
//! let cfg = DynamicObstaclesConfig::new(6, 2, 144, 0);
//! let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
//! let _snapshot = env.reset().unwrap();
//! ```
//!
//! [`DynamicObstaclesEnv`]: https://minigrid.farama.org/environments/minigrid/DynamicObstaclesEnv/
//! [`Ball`]: super::core::entity::Entity::Ball

use super::core::config_str::{parse_fields, parse_value};
use super::core::{
    Visibility,
    action::GridAction,
    agent::AgentState,
    build_snapshot,
    color::Color,
    direction::Direction,
    dynamics::{StepOutcome, apply_action},
    entity::Entity,
    grid::Grid,
    observation::GridObservation,
    observe_grid,
    render::render_ascii,
    reward::success_reward,
    state::GridState,
};
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::episode::EpisodeGuard;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::{Display, Formatter};
use std::str::FromStr;

/// Minimum side length; we need empty cells to spawn obstacles in.
const MIN_SIZE: usize = 5;
/// Color used for every obstacle.
const OBSTACLE_COLOR: Color = Color::Blue;
/// Reward paid when an obstacle collides with the agent.
const COLLISION_REWARD: f32 = -1.0;

/// Configuration for [`DynamicObstaclesEnv`].
///
/// Controls the grid size, number of ball obstacles, episode length, and RNG
/// seed. Obstacle positions are random-sampled during `build`/`reset`.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::grids::dynamic_obstacles::DynamicObstaclesConfig;
///
/// let cfg = DynamicObstaclesConfig::new(8, 3, 256, 0);
/// assert_eq!(cfg.num_obstacles, 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicObstaclesConfig {
    /// Side length of the square grid in cells, including border walls.
    ///
    /// Must be at least `5`.
    pub size: usize,
    /// Number of ball obstacles to spawn in random interior cells.
    ///
    /// If there are fewer free interior cells than `num_obstacles`, as many
    /// balls as possible are placed and the rest are silently skipped.
    pub num_obstacles: usize,
    /// Maximum number of steps before the episode is truncated.
    pub max_steps: usize,
    /// Seed for the internal random-number generator.
    ///
    /// Controls both obstacle spawn positions and their random-walk motion.
    /// Using the same seed always produces identical episode trajectories.
    pub seed: u64,
}

impl DynamicObstaclesConfig {
    /// Constructs a `DynamicObstaclesConfig` with explicit field values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::grids::dynamic_obstacles::DynamicObstaclesConfig;
    ///
    /// let cfg = DynamicObstaclesConfig::new(6, 1, 144, 42);
    /// ```
    #[must_use]
    pub const fn new(size: usize, num_obstacles: usize, max_steps: usize, seed: u64) -> Self {
        Self {
            size,
            num_obstacles,
            max_steps,
            seed,
        }
    }
}

impl Default for DynamicObstaclesConfig {
    fn default() -> Self {
        let size = 6;
        Self {
            size,
            num_obstacles: 1,
            max_steps: 4 * size * size,
            seed: 0,
        }
    }
}

impl Validate for DynamicObstaclesConfig {
    /// Rejects any `size` below `MIN_SIZE` (5) and a zero `max_steps`.
    ///
    /// The `size` floor lives **here**, not only in [`FromStr`]:
    /// `DynamicObstaclesConfig` derives `Deserialize`, so a config loaded from a
    /// file is user-supplied runtime data that never passes through `from_str`
    /// (rules.md §4 — "if an invalid value can arrive via `Deserialize`, it must
    /// be an `Err`"). Struct-update syntax on [`Default`] bypasses `from_str`
    /// just as freely.
    ///
    /// [`config::at_least`] subsumes a `nonzero` check for `size`, so the zero
    /// case reports [`TooSmall`](rlevo_core::config::ConstraintKind::TooSmall)
    /// rather than [`Zero`](rlevo_core::config::ConstraintKind::Zero);
    /// `max_steps` keeps `nonzero` because its only floor is 1.
    ///
    /// `num_obstacles` is deliberately unchecked here: `0` is a supported
    /// configuration, and the cross-field ceiling relating it to `size` is
    /// tracked separately.
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "DynamicObstaclesConfig";
        config::at_least(C, "size", self.size, MIN_SIZE)?;
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

impl FromStr for DynamicObstaclesConfig {
    type Err = String;

    /// Parses `"size=8,num_obstacles=4,max_steps=256,seed=0"` (keys in any
    /// order) or the positional form `"8,4,256,0"`.
    ///
    /// # Errors
    ///
    /// Returns the offending key/value, or the [`Validate`] rejection — the same
    /// guard [`DynamicObstaclesEnv::with_config`] applies, so this parser cannot
    /// admit a config that construction would refuse.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut cfg = Self::default();
        parse_fields(
            s,
            &["size", "num_obstacles", "max_steps", "seed"],
            |key, value| {
                match key {
                    "size" => cfg.size = parse_value(key, value)?,
                    "num_obstacles" => cfg.num_obstacles = parse_value(key, value)?,
                    "max_steps" => cfg.max_steps = parse_value(key, value)?,
                    "seed" => cfg.seed = parse_value(key, value)?,
                    other => return Err(format!("unknown key `{other}`")),
                }
                Ok(())
            },
        )?;
        cfg.validate()
            .map_err(|e| format!("{e} (got size={})", cfg.size))?;
        Ok(cfg)
    }
}

/// Stochastic gridworld where ball obstacles random-walk after each agent step.
///
/// Implements [`Environment`]: a rank-3 observation and a discrete action;
/// the reward is a scalar.
///
/// This is the first grid environment with a genuinely stochastic post-step
/// dynamics: obstacle positions change every step regardless of the agent's
/// action. The internal RNG is seeded, so resets are fully reproducible.
///
/// Construct via [`DynamicObstaclesEnv::with_config`] for full control or via
/// [`Default`] for default settings (size 6, 1 obstacle, seed 0).
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::grids::dynamic_obstacles::{DynamicObstaclesConfig, DynamicObstaclesEnv};
/// use rlevo_core::environment::Environment;
///
/// let mut env = DynamicObstaclesEnv::with_config(
///     DynamicObstaclesConfig::new(6, 2, 144, 0),
///     false,
/// )
/// .expect("valid config");
/// env.reset().unwrap();
/// ```
#[derive(Debug)]
pub struct DynamicObstaclesEnv {
    state: GridState,
    config: DynamicObstaclesConfig,
    steps: usize,
    render: bool,
    obstacles: Vec<(i32, i32)>,
    rng: StdRng,
    /// Rejects a `step()` taken after the episode ended.
    ///
    /// Load-bearing for a correctness invariant here, not merely for step-count
    /// hygiene. On a collision-terminal step `move_obstacles` moves the winning
    /// obstacle's *tracked* position onto the agent's cell but deliberately
    /// draws no [`Ball`](Entity::Ball) there, so `self.obstacles` holds one
    /// entry the grid does not back with a ball. A further `step()` would run
    /// `move_obstacles` against that ghost entry, breaking its SOUNDNESS
    /// premise — every obstacle's old cell reads as `Ball` on entry — and
    /// obstacles then **duplicate**: with `size = 5`, `num_obstacles = 4`,
    /// `seed = 37`, one post-terminal step turns
    /// `[(2, 2), (2, 1), (1, 1), (1, 3)]` into
    /// `[(1, 2), (1, 1), (1, 1), (2, 3)]` — two obstacles on `(1, 1)`. The
    /// guard makes that call an error, which is what keeps
    /// [`obstacles`](Self::obstacles) unconditionally pairwise distinct.
    guard: EpisodeGuard,
}

impl DynamicObstaclesEnv {
    /// Emission-model visibility policy: does this environment's agent see
    /// through opaque cells?
    ///
    /// The rlevo spelling of canonical Minigrid's `see_through_walls`
    /// constructor argument. Read only by this environment's `observe` method,
    /// and an inherent const rather than a config field because it is part of
    /// the task definition, not a knob a caller tunes.
    ///
    /// [`Visibility::SeeThrough`], because canonical
    /// `minigrid/envs/dynamicobstacles.py` passes `see_through_walls=True`
    /// explicitly. That is an **opt-out**: `MiniGridEnv.__init__` defaults the
    /// flag to `False`, so an env is occluded unless it says otherwise, and
    /// `DynamicObstaclesEnv` says otherwise. See ADR 0063
    /// (`docs/adr/0063-grid-visibility-occlusion.md`) for the whole
    /// twelve-environment table.
    const VISIBILITY: Visibility = Visibility::SeeThrough;

    /// Constructs a `DynamicObstaclesEnv` from an explicit configuration.
    ///
    /// Immediately builds the initial grid state, spawns obstacles at random
    /// positions, and seeds the internal RNG. Call [`Environment::reset`]
    /// before the first [`Environment::step`] to obtain the first observation.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`]: a `size` below
    /// `MIN_SIZE` (5) — zero included — or a zero `max_steps`. This is the
    /// construction chokepoint (rules.md §4), so it also rejects a config that
    /// arrived by `Deserialize` or struct-update syntax without passing through
    /// [`FromStr`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rlevo_environments::grids::dynamic_obstacles::{DynamicObstaclesConfig, DynamicObstaclesEnv};
    ///
    /// let env = DynamicObstaclesEnv::with_config(
    ///     DynamicObstaclesConfig::new(8, 4, 256, 99),
    ///     true, // render ASCII grid to stdout
    /// )
    /// .expect("valid config");
    /// ```
    pub fn with_config(config: DynamicObstaclesConfig, render: bool) -> Result<Self, ConfigError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let (state, obstacles) = Self::build(&config, &mut rng);
        Ok(Self {
            state,
            config,
            steps: 0,
            render,
            obstacles,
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
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<GridObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    /// Returns a reference to the active configuration.
    #[must_use]
    pub const fn config(&self) -> &DynamicObstaclesConfig {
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

    /// Returns the current `(x, y)` positions of all ball obstacles.
    ///
    /// Positions are updated after every [`Environment::step`] call. The
    /// slice length equals `num_obstacles` (or fewer if there were not enough
    /// free cells at spawn time).
    ///
    /// The returned positions are **pairwise distinct** in every observable
    /// state — including on the terminal step where an obstacle collides with
    /// the agent. Obstacles that would otherwise merge are resolved by
    /// `move_obstacles`: the first claimant of a cell keeps it and the loser
    /// stays put. The invariant is unconditional because
    /// [`step`](Environment::step) cannot be called after a terminal snapshot:
    /// it returns [`EnvironmentError::StepAfterEpisodeEnd`] until
    /// [`reset`](Environment::reset) re-opens the episode.
    #[must_use]
    pub fn obstacles(&self) -> &[(i32, i32)] {
        &self.obstacles
    }

    /// Renders the current grid as an ASCII string.
    ///
    /// Useful for debugging; the same output is printed to stdout on each step
    /// when the environment was constructed with `render = true`.
    #[must_use]
    pub fn ascii(&self) -> String {
        render_ascii(&self.state.grid, &self.state.agent)
    }

    fn build<R: Rng + ?Sized>(
        config: &DynamicObstaclesConfig,
        rng: &mut R,
    ) -> (GridState, Vec<(i32, i32)>) {
        let mut grid = Grid::new(config.size, config.size);
        grid.draw_walls();

        #[allow(clippy::cast_possible_wrap)]
        let size = config.size as i32;
        let goal_xy = size - 2;
        grid.set(goal_xy, goal_xy, Entity::Goal);

        let agent = AgentState::new(1, 1, Direction::East);

        // Spawn obstacles in random empty interior cells, avoiding the
        // agent's starting square and the goal.
        let mut obstacles = Vec::with_capacity(config.num_obstacles);
        let mut candidates: Vec<(i32, i32)> = (1..size - 1)
            .flat_map(|x| (1..size - 1).map(move |y| (x, y)))
            .filter(|&(x, y)| (x, y) != (agent.x, agent.y) && (x, y) != (goal_xy, goal_xy))
            .collect();

        for _ in 0..config.num_obstacles {
            if candidates.is_empty() {
                break;
            }
            let idx = rng.random_range(0..candidates.len());
            let pos = candidates.swap_remove(idx);
            grid.set(pos.0, pos.1, Entity::Ball(OBSTACLE_COLOR));
            obstacles.push(pos);
        }

        (GridState::new(grid, agent), obstacles)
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

    /// Perform one random-walk step for each obstacle and return `true`
    /// if any obstacle landed on the agent's cell.
    ///
    /// Every obstacle picks its target against the same stable *pre-move*
    /// snapshot of the grid, so two obstacles adjacent to one free cell can
    /// independently draw it. Targets are therefore reconciled by a
    /// **claimed-set** pass in index order: the first obstacle to claim a cell
    /// wins, and any later obstacle whose draw lands on an already-claimed cell
    /// stays at its old position. The agent's cell is claimed like any other, so
    /// at most one obstacle can reach the agent on a given step. Obstacle
    /// positions are consequently pairwise distinct in every observable state.
    ///
    /// # Stepping past a terminal snapshot
    ///
    /// On a collision-terminal step the winning obstacle's tracked position is
    /// set to the agent's cell, but no [`Ball`](Entity::Ball) is *drawn* there —
    /// the episode is over. `self.obstacles` is therefore deliberately desynced
    /// from the grid for exactly as long as the terminal snapshot is the latest
    /// one. Re-entering this function with that stale entry would break the
    /// SOUNDNESS premise below (the entry's cell no longer reads as `Ball`) and
    /// obstacles could merge — so it cannot happen:
    /// [`step`](Environment::step) checks its [`EpisodeGuard`] first and returns
    /// [`EnvironmentError::StepAfterEpisodeEnd`] rather than calling this
    /// function again. [`reset`](Environment::reset) rebuilds the grid and the
    /// obstacle list together, so the next episode starts in sync.
    fn move_obstacles(&mut self) -> bool {
        let mut collision = false;
        let agent_pos = (self.state.agent.x, self.state.agent.y);

        // Decide each obstacle's new position before mutating the grid
        // so later obstacles see a stable snapshot.
        //
        // SOUNDNESS (why one resolution pass suffices, with no cascade):
        // reverting a rejected claimant to its *own* old position can never
        // create a new conflict, *provided* every obstacle's old cell holds
        // `Entity::Ball` on entry. `is_obstacle_target` only admits
        // `Empty | Floor` (or the agent's cell), so under that premise no
        // *other* obstacle can have that old cell among its candidates: each
        // old position is uniquely reserved for its own occupant.
        //
        // The premise holds in every state this function can be entered from:
        // `reset` draws the balls and the tracked list from one another, each
        // non-terminal pass below restores the correspondence, and the one pass
        // that does not — the collision-terminal step — is never followed by
        // another, because `step`'s `EpisodeGuard` rejects the call. See the
        // "Stepping past a terminal snapshot" section on this function.
        let mut claimed: HashSet<(i32, i32)> = HashSet::with_capacity(self.obstacles.len());
        let mut new_positions: Vec<(i32, i32)> = Vec::with_capacity(self.obstacles.len());
        for &pos in &self.obstacles {
            let candidates: Vec<(i32, i32)> = [
                (pos.0 + 1, pos.1),
                (pos.0 - 1, pos.1),
                (pos.0, pos.1 + 1),
                (pos.0, pos.1 - 1),
            ]
            .into_iter()
            .filter(|&p| Self::is_obstacle_target(&self.state.grid, p, agent_pos))
            .collect();

            // Draw first, resolve conflicts second: an obstacle with at least
            // one candidate consumes exactly one draw whether or not it later
            // loses the cell, which keeps seeded draw sequences stable.
            let target = if candidates.is_empty() {
                pos
            } else {
                let idx = self.rng.random_range(0..candidates.len());
                candidates[idx]
            };
            let resolved = if claimed.contains(&target) {
                pos
            } else {
                target
            };
            claimed.insert(resolved);
            new_positions.push(resolved);
        }

        // Clear old obstacle cells; place at new cells (unless collision).
        for &old in &self.obstacles {
            self.state.grid.set(old.0, old.1, Entity::Empty);
        }
        for (slot, &new_pos) in self.obstacles.iter_mut().zip(new_positions.iter()) {
            if new_pos == agent_pos {
                collision = true;
                // Don't place the ball on the agent's cell — episode ends.
            } else {
                self.state
                    .grid
                    .set(new_pos.0, new_pos.1, Entity::Ball(OBSTACLE_COLOR));
            }
            *slot = new_pos;
        }

        collision
    }

    fn is_obstacle_target(grid: &Grid, pos: (i32, i32), agent_pos: (i32, i32)) -> bool {
        if !grid.in_bounds(pos.0, pos.1) {
            return false;
        }
        if pos == agent_pos {
            return true;
        }
        matches!(grid.get(pos.0, pos.1), Entity::Empty | Entity::Floor)
    }
}

impl Display for DynamicObstaclesEnv {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DynamicObstaclesEnv(size={}, num_obstacles={}, step={}/{})",
            self.config.size, self.config.num_obstacles, self.steps, self.config.max_steps
        )
    }
}

impl Default for DynamicObstaclesEnv {
    fn default() -> Self {
        Self::with_config(DynamicObstaclesConfig::default(), false)
            .expect("default config must validate")
    }
}

impl DynamicObstaclesEnv {
    /// The emission model: the egocentric view of the current state.
    fn observe(&self) -> GridObservation {
        observe_grid(&self.state, Self::VISIBILITY)
    }
}

impl Environment for DynamicObstaclesEnv {
    type ObservationType = super::core::GridObservation;
    type ActionType = GridAction;

    /// Rebuilds the grid, respawns the obstacles, and re-opens the
    /// [`EpisodeGuard`] for a new episode.
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<super::core::GridObservation>, EnvironmentError> {
        self.guard.reset();
        let (state, obstacles) = Self::build(&self.config, &mut self.rng);
        self.state = state;
        self.obstacles = obstacles;
        self.steps = 0;
        let observation = self.observe();
        Ok(self.emit(observation, 0.0, EpisodeStatus::Running))
    }

    /// Applies the agent's action, then random-walks every obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended; call [`reset`](Self::reset) first.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<super::core::GridObservation>, EnvironmentError> {
        // Guard first — before the step counter, before `apply_action`, and
        // critically before `move_obstacles` draws from `self.rng`. ADR 0029
        // makes the persistent RNG an observable part of this environment's
        // state, so a rejected step must not advance the seed stream.
        self.guard.check()?;

        self.steps += 1;
        let outcome = apply_action(&mut self.state.grid, &mut self.state.agent, action);

        // A terminal outcome from the agent's own step takes priority over
        // obstacle motion: on those routes the obstacles do not move at all.
        let (reward, status) = match outcome {
            StepOutcome::ReachedGoal => (
                success_reward(self.steps, self.config.max_steps),
                EpisodeStatus::Terminated,
            ),
            StepOutcome::HitLava => (0.0, EpisodeStatus::Terminated),
            _ => {
                if self.move_obstacles() {
                    (COLLISION_REWARD, EpisodeStatus::Terminated)
                } else if self.steps >= self.config.max_steps {
                    (0.0, EpisodeStatus::Truncated)
                } else {
                    (0.0, EpisodeStatus::Running)
                }
            }
        };

        // Single exit: all three routes build exactly one snapshot, and the
        // guard is fed that snapshot's own status, so no branch can forget to
        // record — and the guard cannot disagree with what the caller was
        // handed.
        let observation = self.observe();
        let snapshot = self.emit(observation, reward, status);
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

/// Draws the grid and the agent, as every grid environment does.
impl rlevo_core::render::SceneSource for DynamicObstaclesEnv {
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
    use rlevo_core::config::ConstraintKind;

    /// `build` takes any RNG, sized or not: through `&mut dyn Rng` it builds
    /// what it builds from the same `StdRng` named directly. `Grid` has no
    /// `PartialEq`, so the two results are compared as they print.
    #[test]
    fn build_draws_from_an_unsized_rng_as_from_a_sized_one() {
        let config = DynamicObstaclesConfig::default();
        let direct = DynamicObstaclesEnv::build(&config, &mut StdRng::seed_from_u64(11));
        let mut rng = StdRng::seed_from_u64(11);
        let erased: &mut dyn Rng = &mut rng;
        assert_eq!(
            format!("{:?}", DynamicObstaclesEnv::build(&config, erased)),
            format!("{direct:?}")
        );
    }

    fn env_no_obstacles() -> DynamicObstaclesEnv {
        DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::new(5, 0, 100, 0), false)
            .expect("valid config")
    }

    #[test]
    fn default_config_validates() {
        assert!(DynamicObstaclesConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_size() {
        let bad = DynamicObstaclesConfig {
            size: 0,
            ..Default::default()
        };
        assert!(DynamicObstaclesEnv::with_config(bad, false).is_err());
    }

    #[test]
    fn with_config_rejects_size_below_min() {
        // The floor must be enforced at the construction chokepoint, not only in
        // `FromStr`. Before this guard, sizes 2 and 3 built a board on which
        // *none* of the requested obstacles were placed, silently turning a
        // stochastic env into a static one.
        let bad = DynamicObstaclesConfig {
            size: MIN_SIZE - 1,
            ..Default::default()
        };
        let err = DynamicObstaclesEnv::with_config(bad, false)
            .expect_err("a sub-MIN_SIZE grid must be refused at construction");
        assert_eq!(
            err.config, "DynamicObstaclesConfig",
            "the config must be named"
        );
        assert_eq!(err.field, "size", "the offending field must be named");
        assert_eq!(
            err.kind,
            ConstraintKind::TooSmall {
                min: MIN_SIZE as u64,
                got: (MIN_SIZE - 1) as u64,
            },
            "the structured kind carries the bound; assert it, not the message"
        );
    }

    #[test]
    fn default_config_has_one_obstacle() {
        let cfg = DynamicObstaclesConfig::default();
        assert_eq!(cfg.size, 6);
        assert_eq!(cfg.num_obstacles, 1);
    }

    #[test]
    fn fromstr_parses_num_obstacles() {
        let cfg: DynamicObstaclesConfig = "size=7,num_obstacles=3".parse().unwrap();
        assert_eq!(cfg.size, 7);
        assert_eq!(cfg.num_obstacles, 3);
    }

    #[test]
    fn fromstr_rejects_small_size() {
        assert!("3".parse::<DynamicObstaclesConfig>().is_err());
    }

    #[test]
    fn build_places_correct_number_of_obstacles() {
        let env =
            DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::new(8, 4, 200, 0), false)
                .expect("valid config");
        assert_eq!(env.obstacles().len(), 4);
        for &(x, y) in env.obstacles() {
            assert_eq!(env.state().grid.get(x, y), Entity::Ball(OBSTACLE_COLOR));
        }
    }

    #[test]
    fn zero_obstacles_degenerates_to_empty_env() {
        let mut env = env_no_obstacles();
        env.reset().unwrap();
        assert!(
            env.obstacles().is_empty(),
            "env.obstacles() must be empty, got {:?}",
            env.obstacles()
        );
        // Scripted rollout reaches the goal at (3, 3) from (1, 1).
        let script = [
            GridAction::Forward,   // (2, 1)
            GridAction::Forward,   // (3, 1)
            GridAction::TurnRight, // S
            GridAction::Forward,   // (3, 2)
            GridAction::Forward,   // (3, 3) goal
        ];
        let mut last = None;
        for a in script {
            last = Some(env.step(a).unwrap());
        }
        let snap = last.unwrap();
        assert!(snap.status.is_done());
        let reward: f32 = (snap.reward).into();
        assert!(reward > 0.9);
    }

    #[test]
    fn reset_is_deterministic() {
        let cfg = DynamicObstaclesConfig::new(6, 3, 200, 42);
        let mut a = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        let mut b = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        let _ = a.reset().unwrap();
        let _ = b.reset().unwrap();
        assert_eq!(a.obstacles(), b.obstacles());
    }

    #[test]
    fn ball_blocks_forward_step() {
        let mut env = env_no_obstacles();
        env.reset().unwrap();
        // Manually place a ball directly in front of the agent.
        env.state.grid.set(2, 1, Entity::Ball(OBSTACLE_COLOR));
        let snap = env.step(GridAction::Forward).unwrap();
        assert!(!snap.status.is_done());
        assert_eq!(env.state().agent.x, 1, "ball should have blocked movement");
    }

    #[test]
    fn episode_ends_within_budget_with_obstacles() {
        // Even with a small budget, the episode must cleanly end.
        let cfg = DynamicObstaclesConfig::new(6, 2, 50, 7);
        let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        env.reset().unwrap();
        let mut done = false;
        for _ in 0..60 {
            let snap = env.step(GridAction::TurnLeft).unwrap();
            if snap.status.is_done() {
                done = true;
                break;
            }
        }
        assert!(done, "episode must end within budget");
    }

    #[test]
    fn obstacle_move_can_collide_with_static_agent() {
        // Craft a configuration where a ball sits next to the agent and
        // has no legal move except onto the agent's cell.
        let cfg = DynamicObstaclesConfig::new(5, 0, 100, 0);
        let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        env.reset().unwrap();
        // Box the ball in with walls on 3 sides so the only legal move
        // is onto the agent.
        env.state.grid.set(2, 1, Entity::Ball(OBSTACLE_COLOR));
        env.state.grid.set(3, 1, Entity::Wall);
        env.state.grid.set(2, 2, Entity::Wall);
        env.obstacles = vec![(2, 1)];
        // Face the agent east so (1, 1) → front (2, 1) is the ball — but
        // for collision we need the ball to step west onto the agent at
        // (1, 1). The agent stays put with TurnLeft.
        let snap = env.step(GridAction::TurnLeft).unwrap();
        assert!(
            snap.status.is_done(),
            "collision should terminate the episode"
        );
        let reward: f32 = (snap.reward).into();
        assert_eq!(reward, COLLISION_REWARD);
    }

    #[test]
    fn reset_clears_step_counter_and_obstacles() {
        let cfg = DynamicObstaclesConfig::new(6, 2, 200, 5);
        let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        env.reset().unwrap();
        let initial = env.obstacles().to_vec();
        env.step(GridAction::TurnLeft).unwrap();
        assert_eq!(env.steps(), 1);
        env.reset().unwrap();
        assert_eq!(env.steps(), 0);
        // The persistent RNG advances across resets, so the fresh episode is
        // rebuilt with the same obstacle count but is not required to reproduce
        // the previous placement. Use `reset_with_seed` for deterministic replay.
        assert_eq!(env.obstacles().len(), initial.len());
    }

    #[test]
    fn display_contains_obstacle_count() {
        let env =
            DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::new(6, 3, 100, 0), false)
                .expect("valid config");
        let s = env.to_string();
        assert!(s.contains("num_obstacles=3"));
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets, so successive episodes
        // must spawn obstacles at varying positions. The grid is discrete, so
        // a single pair could coincide by chance; assert that many resets
        // yield more than one distinct spawn layout.
        let mut env =
            DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::new(8, 4, 100, 7), false)
                .expect("valid config");
        let mut layouts = std::collections::HashSet::new();
        for _ in 0..20 {
            env.reset().unwrap();
            layouts.insert(env.obstacles().to_vec());
        }
        assert!(
            layouts.len() > 1,
            "successive resets must spawn independent obstacle layouts"
        );
    }

    /// Counts the ball entities currently drawn on the grid.
    fn count_balls(env: &DynamicObstaclesEnv) -> usize {
        #[allow(clippy::cast_possible_wrap)]
        let size = env.config().size as i32;
        let mut n = 0;
        for x in 0..size {
            for y in 0..size {
                if env.state().grid.get(x, y) == Entity::Ball(OBSTACLE_COLOR) {
                    n += 1;
                }
            }
        }
        n
    }

    /// `(size, num_obstacles)` layouts swept to regress against obstacles
    /// merging into the same cell, spanning a range of obstacle densities.
    /// `(8, 4)` is the original repro.
    const REGRESSION_LAYOUTS: [(usize, usize); 4] = [(6, 3), (6, 5), (8, 4), (10, 8)];
    /// Seeds swept to regress against obstacles merging into the same cell.
    /// Seed 7 is the original repro and must stay pinned.
    const REGRESSION_SEEDS: [u64; 5] = [0, 1, 7, 42, 123];
    /// Episode budget per swept configuration — kept short so the sweep stays
    /// unit-test cheap.
    const REGRESSION_MAX_STEPS: usize = 200;

    /// Every `(layout, seed)` pair swept to regress against obstacles merging
    /// into the same cell.
    fn regression_configs() -> impl Iterator<Item = DynamicObstaclesConfig> {
        REGRESSION_LAYOUTS
            .into_iter()
            .flat_map(|(size, obstacles)| {
                REGRESSION_SEEDS.into_iter().map(move |seed| {
                    DynamicObstaclesConfig::new(size, obstacles, REGRESSION_MAX_STEPS, seed)
                })
            })
    }

    #[test]
    fn obstacles_stay_distinct_across_steps() {
        // Regression: two obstacles adjacent to the same free cell
        // could both claim it, merging into one cell and leaving duplicate
        // entries in `obstacles()`. Impossible at the default 1 obstacle, so
        // sweep several seeds and densities rather than a single repro.
        for cfg in regression_configs() {
            let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
            env.reset().unwrap();
            assert_distinct(&env, cfg, 0);
            for step in 1..=cfg.max_steps {
                let snap = env.step(GridAction::TurnLeft).unwrap();
                assert_distinct(&env, cfg, step);
                if snap.status.is_done() {
                    break;
                }
            }
        }
    }

    fn assert_distinct(env: &DynamicObstaclesEnv, cfg: DynamicObstaclesConfig, step: usize) {
        let unique: std::collections::HashSet<(i32, i32)> =
            env.obstacles().iter().copied().collect();
        assert_eq!(
            unique.len(),
            env.obstacles().len(),
            "obstacles must be pairwise distinct at step {step} of \
             size={}/num_obstacles={}/seed={}, got {:?}",
            cfg.size,
            cfg.num_obstacles,
            cfg.seed,
            env.obstacles()
        );
    }

    #[test]
    fn grid_ball_count_matches_tracked_obstacles() {
        // A merge used to draw fewer balls than `obstacles()` reported. Swept
        // over the same seeds and densities as the distinctness regression.
        for cfg in regression_configs() {
            let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
            env.reset().unwrap();
            for step in 1..=cfg.max_steps {
                let snap = env.step(GridAction::TurnLeft).unwrap();
                if snap.status.is_done() {
                    break;
                }
                assert_eq!(
                    count_balls(&env),
                    env.obstacles().len(),
                    "grid must draw one ball per tracked obstacle at step {step} of \
                     size={}/num_obstacles={}/seed={}",
                    cfg.size,
                    cfg.num_obstacles,
                    cfg.seed,
                );
            }
        }
    }

    #[test]
    fn conflicting_obstacle_loses_and_stays_put() {
        // Hand-built corridor on a `size = 7` grid: both balls have exactly one
        // legal target, and it is the same cell (3, 2), so `random_range(0..1)`
        // is forced and the outcome is deterministic. The lower-index obstacle
        // claims the shared cell; the loser must stay at its old cell rather
        // than merge.
        //
        // Grid is 7 wide so the goal at (size - 2, size - 2) = (5, 5) sits well
        // clear of the corridor — nothing below overwrites `Entity::Goal`.
        //
        //   x: 0 1 2 3 4 5 6
        // y=0:  # # # # # # #
        // y=1:  # A # B # . #   A = agent (1, 1); B = ball (3, 1)
        // y=2:  # . . * . . #   * = (3, 2), the single shared target
        // y=3:  # . # C # . #   C = ball (3, 3)
        // y=4:  # . . # . . #   wall at (3, 4) seals C from below
        // y=5:  # . . . . G #   G = goal (5, 5)
        // y=6:  # # # # # # #
        let cfg = DynamicObstaclesConfig::new(7, 0, 100, 0);
        let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        env.reset().unwrap();
        // B at (3, 1): walled at (2, 1) and (4, 1), border wall at (3, 0).
        env.state.grid.set(3, 1, Entity::Ball(OBSTACLE_COLOR));
        env.state.grid.set(2, 1, Entity::Wall);
        env.state.grid.set(4, 1, Entity::Wall);
        // C at (3, 3): walled at (2, 3), (4, 3) and (3, 4).
        env.state.grid.set(3, 3, Entity::Ball(OBSTACLE_COLOR));
        env.state.grid.set(2, 3, Entity::Wall);
        env.state.grid.set(4, 3, Entity::Wall);
        env.state.grid.set(3, 4, Entity::Wall);
        env.obstacles = vec![(3, 1), (3, 3)];
        // The crafted layout must leave the goal intact.
        assert_eq!(env.state().grid.get(5, 5), Entity::Goal);

        // TurnLeft leaves the agent at (1, 1), far from both balls.
        let snap = env.step(GridAction::TurnLeft).unwrap();
        assert!(!snap.status.is_done());
        assert_eq!(
            env.obstacles(),
            &[(3, 2), (3, 3)],
            "first claimant takes (3, 2); the loser stays at (3, 3)"
        );
        assert_eq!(env.state().grid.get(3, 2), Entity::Ball(OBSTACLE_COLOR));
        assert_eq!(env.state().grid.get(3, 3), Entity::Ball(OBSTACLE_COLOR));
        assert_eq!(env.state().grid.get(3, 1), Entity::Empty);
        assert_eq!(count_balls(&env), 2);
    }

    // -- Post-terminal step guard (ADR 0044) -------------------------------

    /// A configuration whose `TurnLeft` rollout ends in a **collision**, and
    /// whose very next (illegal) step used to duplicate an obstacle.
    ///
    /// Pinned deliberately: collision endings are the interesting terminal
    /// route here. The step budget's `Truncated` ending is checked in
    /// `tests/grids_solvable.rs`.
    const COLLISION_CFG: DynamicObstaclesConfig = DynamicObstaclesConfig::new(5, 4, 200, 37);

    /// Drives a fresh episode to its **collision**-terminal snapshot through
    /// real `step()` calls, and asserts the ending really was a collision (the
    /// `$-1.0$` reward) rather than the step budget running out.
    fn drive_to_collision(env: &mut DynamicObstaclesEnv) -> Snapshot<GridObservation> {
        let cfg = *env.config();
        env.reset().expect("reset must succeed");
        for _ in 1..=cfg.max_steps {
            let snapshot = env
                .step(GridAction::TurnLeft)
                .expect("step must succeed until the episode ends");
            if snapshot.status.is_done() {
                let reward: f32 = (snapshot.reward).into();
                assert_eq!(
                    reward, COLLISION_REWARD,
                    "this fixture must end by collision, not by exhausting the step budget"
                );
                return snapshot;
            }
        }
        panic!("the episode never ended within max_steps");
    }

    /// A collision on the cap step is still `Terminated`: the task ending wins
    /// over the cap. Finds the step `COLLISION_CFG`'s rollout collides on, then
    /// replays the same episode with that step as the cap.
    #[test]
    fn collision_on_the_cap_step_terminates() {
        let mut env = DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");
        drive_to_collision(&mut env);
        let collision_step = env.steps();

        let cfg = DynamicObstaclesConfig {
            max_steps: collision_step,
            ..COLLISION_CFG
        };
        let mut env = DynamicObstaclesEnv::with_config(cfg, false).expect("valid config");
        let snapshot = drive_to_collision(&mut env);
        assert_eq!(env.steps(), collision_step);
        assert_eq!(snapshot.status, EpisodeStatus::Terminated);
    }

    #[test]
    fn rejects_post_terminal_step() {
        // The shared conformance check: a collision-terminal snapshot reached
        // through real `step()` calls, then one more legal action.
        let mut env = DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");
        crate::episode::assert_rejects_post_terminal_step(
            &mut env,
            drive_to_collision,
            GridAction::TurnLeft,
        );
    }

    #[test]
    fn post_terminal_step_is_rejected_rather_than_duplicating_an_obstacle() {
        // Regression for the desync this guard was written to close. On a
        // collision-terminal step the winning obstacle's tracked position
        // moves onto the agent's cell with no ball drawn there, so a further
        // `move_obstacles` pass ran against a ghost entry and merged two
        // obstacles. With this exact config the pre-guard result of the
        // illegal step was `[(1, 2), (1, 1), (1, 1), (2, 3)]` — a duplicate
        // at (1, 1).
        let mut env = DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");
        let terminal = drive_to_collision(&mut env);
        assert!(terminal.status.is_done());
        let frozen = env.obstacles().to_vec();

        let err = env
            .step(GridAction::TurnLeft)
            .expect_err("a step after the collision must return Err, not move the obstacles");
        assert!(
            matches!(err, EnvironmentError::StepAfterEpisodeEnd { .. }),
            "expected StepAfterEpisodeEnd, got {err:?}"
        );

        assert_eq!(
            env.obstacles(),
            frozen.as_slice(),
            "a rejected step must not move any obstacle"
        );
        let unique: std::collections::HashSet<(i32, i32)> =
            env.obstacles().iter().copied().collect();
        assert_eq!(
            unique.len(),
            env.obstacles().len(),
            "obstacles must remain pairwise distinct after a rejected post-terminal step, got {:?}",
            env.obstacles()
        );
    }

    #[test]
    fn rejected_step_does_not_advance_the_rng_stream() {
        // ADR 0029: the persistent RNG is observable state, so a rejected step
        // must draw nothing. `move_obstacles` is the only RNG consumer inside
        // `step`, and `reset` re-draws the spawn layout from the same stream —
        // so an identical post-reset layout is the evidence that no draw
        // happened.
        let mut rejected =
            DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");
        let mut clean =
            DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");

        drive_to_collision(&mut rejected);
        drive_to_collision(&mut clean);
        assert_eq!(
            rejected.obstacles(),
            clean.obstacles(),
            "the two identically seeded runs must agree before the illegal call"
        );

        rejected
            .step(GridAction::TurnLeft)
            .expect_err("the post-terminal step must be rejected");

        rejected.reset().expect("reset must succeed");
        clean.reset().expect("reset must succeed");
        assert_eq!(
            rejected.obstacles(),
            clean.obstacles(),
            "the rejected step must not have consumed a draw from the seed stream"
        );

        for _ in 0..5 {
            let a = rejected.step(GridAction::TurnLeft).expect("step");
            let b = clean.step(GridAction::TurnLeft).expect("step");
            assert_eq!(a.status.is_done(), b.status.is_done());
            assert_eq!(
                rejected.obstacles(),
                clean.obstacles(),
                "the two streams must stay in lockstep after the rejected call"
            );
            if a.status.is_done() {
                break;
            }
        }
    }

    #[test]
    fn reset_reopens_an_ended_episode() {
        let mut env = DynamicObstaclesEnv::with_config(COLLISION_CFG, false).expect("valid config");
        drive_to_collision(&mut env);
        assert!(
            env.step(GridAction::TurnLeft).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed");
        // Only that the step is *accepted* is asserted: this fixture is dense
        // enough (4 obstacles in a 3x3 interior) that a fresh episode can end
        // by collision on its very first step.
        env.step(GridAction::TurnLeft)
            .expect("reset() must re-open the environment for a new episode");
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env =
            DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::new(8, 4, 100, 7), false)
                .expect("valid config");
        env.reset_with_seed(999).unwrap();
        let a = env.obstacles().to_vec();
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        env.reset_with_seed(999).unwrap();
        let b = env.obstacles().to_vec();
        assert_eq!(a, b, "reset_with_seed must reproduce the same layout");
    }
}
