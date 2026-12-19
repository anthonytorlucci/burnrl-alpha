//! RL environments for the rlevo framework.
//!
//! This crate provides a collection of standard benchmark environments
//! for training and evaluating reinforcement learning agents, including
//! classic control problems, gridworlds, tabular MDPs, physics-based
//! continuous-control tasks, and optimisation benchmark functions.
//!
//! # Module Organization
//!
//! - [`classic`]: Classic control problems (`CartPole`, `MountainCar`,
//!   `MountainCarContinuous`, Pendulum, Acrobot), the Santa Fe ant trail
//!   (`SantaFeAnt`), and the bandit family (`TenArmedBandit` and its variants)
//! - [`landscapes`]: Optimization fitness landscapes (Sphere, Ackley, Rastrigin,
//!   plus the scalable n-D, classical 2-D, and stress-test benchmark suites),
//!   each a [`rlevo_core::fitness::Landscape`]
//! - [`grids`]: Gridworld environments inspired by Farama Minigrid
//! - [`pixel_grid`]: Synthetic pixel-over-grid env — a rank-1 latent observed as
//!   a rank-3 RGB image
//! - [`toy_text`]: Tabular RL environments (Blackjack, Taxi, `CliffWalking`, `FrozenLake`)
//! - [`wrappers`]: Environment wrappers (`TimeLimit`)
//! - [`box2d`]: Box2D-style physics environments (`BipedalWalker`,
//!   `LunarLanderDiscrete`, `LunarLanderContinuous`, `CarRacing`)
//! - [`locomotion`]: MuJoCo-inspired locomotion environments via `Rapier3D`
//!
//! # Design Principles
//!
//! All environments implement the [`rlevo_core::environment::Environment`] trait.
//! Every environment exposes two fallible operations:
//!
//! - [`reset`](rlevo_core::environment::Environment::reset) — returns an initial
//!   [`Snapshot`](rlevo_core::environment::Snapshot) with
//!   [`EpisodeStatus::Running`](rlevo_core::environment::EpisodeStatus::Running).
//! - [`step`](rlevo_core::environment::Environment::step) — applies an action and
//!   returns the next snapshot; status transitions to `Terminated` or `Truncated`
//!   when the episode ends. A `step` after that returns
//!   [`EnvironmentError::StepAfterEpisodeEnd`](rlevo_core::environment::EnvironmentError::StepAfterEpisodeEnd):
//!   each environment here, and the [`TimeLimit`](wrappers::time_limit::TimeLimit)
//!   wrapper, holds an [`EpisodeGuard`](rlevo_core::episode::EpisodeGuard).
//!
//! Environments may be deterministic or stochastic depending on their configuration.

// The numeric-cast family is suppressed crate-wide pending a dedicated,
// crate-wide per-site audit. Enabling `[workspace.lints]` here surfaced 194
// cast warnings in production physics, rasterizer, and grid-indexing paths.
// Each needs a real range argument at the site (is this `f32` provably
// non-negative before `as usize`?) rather than a mechanical rewrite, so they
// are burned down module by module — narrow this allow as modules are
// cleared, do not widen it.
//
// Every *other* lint in the workspace table is enforced on this crate today.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
// Unit tests inside modules deprecated in 0.7.0 are registered at the crate
// root by `#[test]`, which otherwise fires `deprecated` warnings on the test
// harness itself. Production builds keep `deprecated` enabled.
#![cfg_attr(test, allow(deprecated))]

pub mod landscapes {
    pub mod ackley;
    pub mod rastrigin;
    pub mod sphere;

    // Tier 1 — scalable n-D landscapes.
    pub mod concatenated_trap;
    pub mod griewank;
    pub mod michalewicz;
    pub mod penalized1;
    pub mod rosenbrock;
    pub mod schwefel;

    // Tier 2 — classical 2-D landscapes.
    pub mod branin;
    pub mod bukin6;
    pub mod cross_in_tray;
    pub mod easom;
    pub mod goldstein_price;
    pub mod himmelblau;
    pub mod six_hump_camel;

    // Tier 3 — stress-test landscapes.
    pub mod alpine1;
    pub mod deb1;
    pub mod eggholder;
    pub mod lunacek_bi_rastrigin;
    pub mod needle_eye;
    pub mod rosenbrock_flat;
    pub mod trefethen;
}
pub mod box2d;
pub mod classic;
mod config_str;
pub mod direction;
#[cfg(test)]
mod episode;
/// Board-game environments — **stub, no `Environment` impl yet**.
///
/// `chess` compiles but does not yet implement the [`rlevo_core::environment::Environment`]
/// trait. It is hidden from the rendered docs until that impl lands.
/// Internal dead-code and doc-lint warnings are suppressed here because the
/// contained code is scaffolding for those impls.
#[doc(hidden)]
// TODO: the board-state and move-encoding scaffolding under this module has no
// non-test caller until the Chess `Environment` impl lands; drop these allows
// once it does.
#[allow(dead_code, clippy::doc_lazy_continuation, clippy::needless_range_loop)]
pub mod games {
    pub mod chess;
}
pub mod grids;
pub mod locomotion;
pub mod pixel_grid;
pub mod toy_text;
pub mod wrappers;
