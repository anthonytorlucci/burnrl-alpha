//! # MuJoCo-style locomotion environments
//!
//! Four continuous-control environments modelled on the Gymnasium v5 `MuJoCo`
//! suite, ported to the pure-Rust `rapier3d` physics engine. Enable with:
//!
//! ```toml
//! rlevo-environments = { features = ["locomotion"] }
//! ```
//!
//! ## Physics note
//!
//! This module simulates via `Rapier3D`, **not `MuJoCo`**. Observation shapes,
//! action dimensions, reward structure, and termination conditions match
//! Gymnasium v5. Absolute reward values, learned policies, and published
//! benchmark scores **will not transfer** to real Gymnasium/MuJoCo without
//! retuning. Treat these environments as MuJoCo-inspired testbeds for
//! in-workspace RL research, not as a Gymnasium-parity port.
//!
//! ## Envs
//!
//! | Env | Action dim | Obs dim (default) | Terminates? |
//! |---|---|---|---|
//! | `InvertedPendulum` | 1 | 4 | `$\lvert\text{angle}\rvert \geq 0.2$` |
//! | `InvertedDoublePendulum` | 1 | 9 | `$y_{\text{tip}} \leq 1.0$` |
//! | `Reacher` | 2 | 10 | never |
//! | `Swimmer` | 2 | 8 | never |
//!
//! Each of the four also terminates on a step that diverges: a step whose
//! observation or reward is non-finite (ADR 0106). That step's reward is
//! `0.0`.

#[cfg(feature = "locomotion")]
pub mod backend;

#[cfg(feature = "locomotion")]
pub mod common;

#[cfg(feature = "locomotion")]
pub mod inverted_pendulum;

#[cfg(feature = "locomotion")]
pub mod reacher;

#[cfg(feature = "locomotion")]
pub mod inverted_double_pendulum;

#[cfg(feature = "locomotion")]
pub mod swimmer;
