//! Gridworld environments inspired by Farama Minigrid.
//!
//! This module ports a curated subset of Minigrid environments to Rust. All
//! grid envs share:
//!
//! - A **`$7 \times 7$` egocentric view** where the agent sits at view row `6`, column `3`
//!   and looks toward row `0`. Eleven of the twelve encode it as the shared
//!   3-channel [`GridObservation`](core::GridObservation) (`[type, color,
//!   state]` per cell); [`GoToDoorEnv`] is the one exception — see below.
//! - A **7-action discrete action space**: turn left, turn right, forward,
//!   pickup, drop, toggle, done.
//! - A **`1 - 0.9 * (step / max_steps)` success reward** formula and a
//!   scalar `ScalarReward` type.
//!
//! The shared primitives live in [`core`]; each concrete environment lives
//! in its own module alongside its config struct and test suite.
//!
//! # Environments
//!
//! | Environment | Module | Observation | Key challenge | Status |
//! |---|---|---|---|---|
//! | [`EmptyEnv`] | [`empty`] | `$7 \times 7 \times 3$` | Baseline navigation, no obstacles | active |
//! | [`DoorKeyEnv`] | [`door_key`] | `$7 \times 7 \times 3$` | Long-horizon: key pickup → door unlock → goal | active |
//! | [`DynamicObstaclesEnv`] | [`dynamic_obstacles`] | `$7 \times 7 \times 3$` | Stochastic ball obstacles that random-walk each step | active |
//! | [`FourRoomsEnv`] | [`four_rooms`] | `$7 \times 7 \times 3$` | Multi-room maze; must transit `$\geq 2$` openings | active |
//! | [`GoToDoorEnv`] | [`go_to_door`] | **`$7 \times 7 \times 4$`** | Instruction-conditioned: reach the door whose colour matches the per-episode mission | active |
//! | [`MemoryEnv`] | [`memory`] | `$7 \times 7 \times 3$` | POMDP recall: see a cue once, match its *type* at a fork long after it leaves view | active |
//! | [`CrossingEnv`] | [`crossing`] | `$7 \times 7 \times 3$` | Cross sampled lava or wall rivers, one opening each | deprecated (0.7.0) |
//! | [`DistShiftEnv`] | [`dist_shift`] | `$7 \times 7 \times 3$` | Distribution shift between training and evaluation layouts | deprecated (0.7.0) |
//! | [`LavaGapEnv`] | [`lava_gap`] | `$7 \times 7 \times 3$` | Cross a vertical lava strip through one gap | deprecated (0.7.0) |
//! | [`MultiRoomEnv`] | [`multi_room`] | `$7 \times 7 \times 3$` | Toggle doors open across a configurable room count | deprecated (0.7.0) |
//! | [`UnlockEnv`] | [`unlock`] | `$7 \times 7 \times 3$` | Pick up key, unlock and open a door | deprecated (0.7.0) |
//! | [`UnlockPickupEnv`] | [`unlock_pickup`] | `$7 \times 7 \times 3$` | Unlock a door then retrieve a box from the far room | deprecated (0.7.0) |
//!
//! # The `GoToDoorEnv` exception: a fourth observation channel
//!
//! [`GoToDoorEnv`] is the family's **only** env that does not emit a
//! [`GridObservation`](core::GridObservation). Its per-episode instruction — "go to the *Blue*
//! door", with the four door colours re-sampled every reset — has to reach the policy somehow, and
//! none of the shared 3 channels can carry it. It therefore emits a bespoke
//! [`GoToDoorObservation`]: `$7 \times 7 \times 4$`, where channels `0..3` are byte-identical to
//! the shared entity encoding and channel [`MISSION_CHANNEL`] (`3`) broadcasts the mission's colour
//! byte to every cell, in the *same* ordinal encoding the perceived door colour uses in channel 1 —
//! so a network can learn equality between the two. Its snapshot is `Snapshot<GoToDoorObservation>`, not
//! `Snapshot<GridObservation>`.
//!
//! The rank is still 3, so `Environment` is unchanged — but any harness that runs *one
//! model across all grid envs* must handle both `$7 \times 7 \times 3$` and
//! `$7 \times 7 \times 4$`. This split and the reasoning behind it are recorded in ADR 0043, which
//! also makes it the precedent for how any future goal-conditioned rlevo env surfaces its goal to a
//! policy.

pub mod core;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::four_rooms` or `grids::dynamic_obstacles` instead"
)]
pub mod crossing;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` or `grids::four_rooms` instead"
)]
pub mod dist_shift;
pub mod door_key;
pub mod dynamic_obstacles;
pub mod empty;
pub mod four_rooms;
pub mod go_to_door;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::dynamic_obstacles` or `grids::four_rooms` instead"
)]
pub mod lava_gap;
pub mod memory;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::four_rooms` or `grids::door_key` instead"
)]
pub mod multi_room;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` instead"
)]
pub mod unlock;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` instead"
)]
pub mod unlock_pickup;

pub use core::{Color, GridAction};

#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::four_rooms` or `grids::dynamic_obstacles` instead"
)]
#[allow(deprecated)]
pub use crossing::{CrossingConfig, CrossingEnv, CrossingKind};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` or `grids::four_rooms` instead"
)]
#[allow(deprecated)]
pub use dist_shift::{DistShiftConfig, DistShiftEnv, DistShiftVariant};
pub use door_key::{DoorKeyConfig, DoorKeyEnv};
pub use dynamic_obstacles::{DynamicObstaclesConfig, DynamicObstaclesEnv};
pub use empty::{EmptyConfig, EmptyEnv};
pub use four_rooms::{FourRoomsConfig, FourRoomsEnv};
pub use go_to_door::{
    DOOR_COUNT, GO_TO_DOOR_OBS_CHANNELS, GoToDoorConfig, GoToDoorEnv, GoToDoorObservation,
    MISSION_CHANNEL, Mission,
};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::dynamic_obstacles` or `grids::four_rooms` instead"
)]
#[allow(deprecated)]
pub use lava_gap::{LavaGapConfig, LavaGapEnv};
pub use memory::{MemoryConfig, MemoryEnv};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::four_rooms` or `grids::door_key` instead"
)]
#[allow(deprecated)]
pub use multi_room::{MultiRoomConfig, MultiRoomEnv};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` instead"
)]
#[allow(deprecated)]
pub use unlock::{UnlockConfig, UnlockEnv};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `grids::door_key` instead"
)]
#[allow(deprecated)]
pub use unlock_pickup::{UnlockPickupConfig, UnlockPickupEnv};
