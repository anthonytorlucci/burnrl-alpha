//! Box2D-style physics environments using the `Rapier2D` pure-Rust physics engine.
//!
//! Enable with the `box2d` cargo feature:
//! ```toml
//! rlevo-environments = { features = ["box2d"] }
//! ```
//!
//! | Environment | Action | Obs dim | Terminated by | Status |
//! |---|---|---|---|---|
//! | `bipedal_walker` | Continuous(4) | 24 | hull contact / reward < -100 | active |
//! | `lunar_lander` `LunarLanderDiscrete` | Discrete(4) | 8 | crash / out of bounds | deprecated (0.7.0) |
//! | `lunar_lander` `LunarLanderContinuous` | Continuous(2) | 8 | crash / out of bounds | deprecated (0.7.0) |
//! | `car_racing` | Continuous(3) | `$96 \times 96 \times 3$` | lap complete | deprecated (0.7.0) |
//!
//! Each also terminates on a step that diverges: a body of the physics
//! world, the observation or the reward is non-finite (ADR 0107). That step's
//! reward is `0.0`.

#[cfg(feature = "box2d")]
pub mod bipedal_walker;
#[cfg(feature = "box2d")]
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `box2d::bipedal_walker` for 2-D physics control or `pixel_grid` for rank-3 RGB observations"
)]
pub mod car_racing;
#[cfg(feature = "box2d")]
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `box2d::bipedal_walker` for 2-D physics control"
)]
pub mod lunar_lander;
#[cfg(feature = "box2d")]
pub mod physics;
