//! `CarRacing` — top-down 2D car racing environment with pixel observations.
//!
//! Implements the CarRacing-v3 Gymnasium environment using `Rapier2D` physics and a software
//! rasterizer. The agent receives a `$96 \times 96$` RGB pixel observation and controls steering,
//! gas, and brake inputs to complete a closed-loop track.
//!
//! ## Spaces
//!
//! | | Type | Shape | Range |
//! |---|---|---|---|
//! | Action | Continuous | 3 | `$\text{steer} \in [-1,1]$`, `$\text{gas} \in [0,1]$`, `$\text{brake} \in [0,1]$` |
//! | Observation | Pixel | `$96 \times 96 \times 3$` | `u8` per channel |
//!
//! ## Reward structure
//!
//! - Each new track tile visited pays `lap_reward / total_tiles`, so visiting
//!   every tile sums to `lap_reward` (default 1000) for a full lap, regardless
//!   of how many tiles the episode's track happens to have.
//! - `frame_penalty` (default `$-0.1$`) applied every step.
//!
//! ## Termination conditions
//!
//! - Car visits `$\geq 95\%$` of track tiles → `Terminated` (lap complete).
//! - A step that diverges (a body of the world is non-finite) → `Terminated`,
//!   reward `0.0` (ADR 0107).
//! - Step count reaches `config.max_steps` (default 1000) → `Truncated`.
//!
//! ## Track generation
//!
//! Each `reset()` call builds a unique closed-loop track via Catmull-Rom
//! interpolation over randomly perturbed control points. Pass a fixed `seed`
//! in [`CarRacingConfig`] for reproducible episodes.
//!
//! ## Quick start
//!
//! ```no_run
//! # use rlevo_environments::box2d::car_racing::{CarRacing, CarRacingAction, CarRacingConfig};
//! # use rlevo_core::environment::{Environment, Snapshot};
//! let mut env = CarRacing::with_config(CarRacingConfig::default()).expect("valid config");
//! let _snap = env.reset().unwrap();
//! let snap = env.step(CarRacingAction::new(0.0, 0.5, 0.0)).unwrap();
//! println!("reward: {:?}", snap.reward);
//! ```

pub mod action;
pub mod config;
pub mod env;
pub mod observation;
pub mod rasterizer;
pub mod state;
pub mod track;

pub use action::CarRacingAction;
pub use config::CarRacingConfig;
pub use env::CarRacing;
pub use observation::CarRacingObservation;
pub use rasterizer::Rasterizer;
pub use state::CarRacingState;
pub use track::Track;
