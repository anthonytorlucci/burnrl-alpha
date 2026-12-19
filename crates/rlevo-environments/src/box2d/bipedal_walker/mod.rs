//! `BipedalWalker` — 2D bipedal locomotion environment.
//!
//! Implements the BipedalWalker-v3 Gymnasium environment using `Rapier2D` physics.
//! The agent controls hip and knee motor velocity targets for a two-legged robot
//! walking forward over procedurally generated terrain.
//!
//! ## Spaces
//!
//! | | Type | Dim | Range |
//! |---|---|---|---|
//! | Action | Continuous | 4 | `[-1, 1]` per component |
//! | Observation | Continuous | 24 | hull kinematics + joint angles/speeds + lidar |
//!
//! ## Terrain variants
//!
//! | [`BipedalTerrain`] | Description |
//! |---|---|
//! | `Flat` | Flat horizontal surface — good for initial training |
//! | `Rough` | Randomly varying height — intermediate difficulty |
//! | `Hardcore` | Pits 2 deep and stumps 1.5 tall — hardest |
//!
//! The terrain is the only ground. Its points are in world units, the
//! walker's own: the default course runs from `x = -10` to `x = 190`, and
//! the walker spawns at `x = 0`.
//!
//! ## Reward
//!
//! A step pays `$130/30$` for each world unit the hull moved forward, less
//! `$0.028$` for each motor at full strength, and a fall takes `$100$`.
//! The weights are the reference environment's (ADR 0112). Each snapshot
//! carries the three signed additive terms in
//! [`SnapshotMetadata::components`](rlevo_core::environment::SnapshotMetadata::components)
//! under [`METADATA_KEY_PROGRESS`], [`METADATA_KEY_CONTROL`], and
//! [`METADATA_KEY_FALL`] (`0.0` on `reset()` and on a diverged step).
//!
//! ## Termination conditions
//!
//! - Hull contacts the ground → `Terminated` (`$-100$` penalty applied).
//! - Hull passes behind the first terrain point, where there is no ground →
//!   `Terminated` (`$-100$` penalty applied).
//! - Hull passes the last terrain point, the end of the course →
//!   `Terminated`, no penalty.
//! - A step that diverges (a body, the observation or the reward is
//!   non-finite) → `Terminated`, reward `0.0` (ADR 0107).
//! - Step count reaches `config.max_steps` (default 1600) → `Truncated`.
//!
//! ## Quick start
//!
//! ```rust
//! # use rlevo_environments::box2d::bipedal_walker::{
//! #     BipedalWalker, BipedalWalkerAction, BipedalWalkerConfig, BipedalTerrain,
//! # };
//! # use rlevo_core::environment::{Environment, Snapshot};
//! let cfg = BipedalWalkerConfig {
//!     terrain: BipedalTerrain::Rough,
//!     seed: 42,
//!     ..Default::default()
//! };
//! let mut env = BipedalWalker::with_config(cfg).expect("valid config");
//! let _snap = env.reset().unwrap();
//! let snap = env.step(BipedalWalkerAction([0.1, -0.1, 0.1, -0.1])).unwrap();
//! println!("reward: {:?}", snap.reward);
//! ```

pub mod action;
pub mod config;
pub mod env;
pub mod observation;
pub mod state;
pub mod terrain;

pub use action::BipedalWalkerAction;
pub use config::{BipedalTerrain, BipedalWalkerConfig};
pub use env::{BipedalWalker, METADATA_KEY_CONTROL, METADATA_KEY_FALL, METADATA_KEY_PROGRESS};
pub use observation::BipedalWalkerObservation;
pub use state::BipedalWalkerState;
pub use terrain::{FlatTerrain, HardcoreTerrain, RoughTerrain, TerrainGenerator};
