//! Box2D-style physics environments using the `Rapier2D` pure-Rust physics engine.
//!
//! Enable with the `box2d` cargo feature:
//! ```toml
//! rlevo-environments = { features = ["box2d"] }
//! ```
//!
//! | Environment | Action | Obs dim | Terminated by |
//! |---|---|---|---|
//! | `bipedal_walker` | Continuous(4) | 24 | hull contact / reward < -100 |
//! | `lunar_lander` `LunarLanderDiscrete` | Discrete(4) | 8 | crash / out of bounds |
//! | `lunar_lander` `LunarLanderContinuous` | Continuous(2) | 8 | crash / out of bounds |
//! | `car_racing` | Continuous(3) | `$96 \times 96 \times 3$` | lap complete |
//!
//! Each also terminates on a step that diverges: a body of the physics
//! world, the observation or the reward is non-finite (ADR 0107). That step's
//! reward is `0.0`.

#[cfg(feature = "box2d")]
pub mod bipedal_walker;
#[cfg(feature = "box2d")]
pub mod car_racing;
#[cfg(feature = "box2d")]
pub mod lunar_lander;
#[cfg(feature = "box2d")]
pub mod physics;
