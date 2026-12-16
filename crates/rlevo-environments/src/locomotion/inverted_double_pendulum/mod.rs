//! # InvertedDoublePendulum-v5 (Rapier3D-backed)
//!
//! # Physics note
//!
//! This env simulates dynamics via `Rapier3D`, not `MuJoCo`. Observation shape,
//! action dimensionality, reward structure, and termination conditions match
//! Gymnasium v5 exactly. **Absolute reward values, learned policies, and
//! trained scores will NOT transfer to real Gymnasium/MuJoCo benchmarks
//! without retuning.**
//!
//! ## Layout
//!
//! Cart on a 1D slider plus **two chained poles**, both revolute-y. The agent
//! applies horizontal force to the cart to keep the tip of the upper pole as
//! close as possible to `y_tip = 2` (Gymnasium's convention, which maps to our
//! world-z axis). The pendulum is structurally identical to the shipped
//! [`crate::locomotion::inverted_pendulum`] with a second pole chained on top.
//!
//! * Cart: dynamic body, x-only translation, rotations locked.
//! * Pole1: dynamic capsule, revolute-y joint to cart. Mass from collider density.
//! * Pole2: dynamic capsule, revolute-y joint to pole1's top. Mass from density.
//! * Action: `Box(-1, 1, (1,))` — force target, scaled by `gear = [100]`.
//! * Observation (9-dim):
//!   `$[\text{cart\_x}, \sin\theta_1, \sin\theta_2, \cos\theta_1, \cos\theta_2, \text{cart\_vx}, \dot\theta_1, \dot\theta_2, F_{\text{ext},x}]$`.
//!   `$\theta_2$` is the **relative** elbow angle (`$\text{pole2 world} - \text{pole1 world}$`), wrapped.
//! * Reward:
//!   `$\text{alive\_bonus} - 0.01 \cdot x_{\text{tip}}^2 - (y_{\text{tip}} - 2)^2 - 1\text{e-}3 \cdot |\omega_1| - 5\text{e-}3 \cdot |\omega_2|$`,
//!   with `alive_bonus = 10.0` while healthy and `0` otherwise.
//! * Termination: `$y_{\text{tip}} \leq 1.0$`, or non-finite state, in
//!   either termination mode (ADR 0106).
//! * Truncation: `max_steps = 1000`.
//!
//! ## Divergence from Gymnasium
//!
//! * `constraint_force_x` (`obs[8]`) is approximated by reading Rapier's
//!   aggregated contact force on pole2 (`Rapier3DBackend::contact_force`).
//!   `MuJoCo`'s equivalent `cfrc_inv[0]` (Gymnasium's `qfrc_constraint`) is a
//!   joint reaction force computed in generalised coordinates — the
//!   constraint force on the cart's slider DOF. What this crate reports is a
//!   different physics quantity: a Cartesian contact-manifold force on
//!   pole2, not a joint-constraint force. Signs and rough magnitudes follow
//!   the same dynamics; absolute values will differ.
//!
//!   Known open deviation: jointed-neighbour contacts are disabled on both
//!   revolute joints for `MuJoCo` parent–child contact-filter parity (ADR
//!   0041), so pole2 touches nothing in normal operation and `obs[8]` is
//!   `$\approx 0$` in practice — a dead dimension, versus Gymnasium's
//!   genuinely informative constraint-force signal. This has not been
//!   fixed: either re-model `obs[8]` as the true slider-DOF constraint-force
//!   analogue (read the cart slider joint's constraint impulse from Rapier,
//!   divide by substep `dt`, clip to `$\pm 10$`), or explicitly document the
//!   deviation as deliberate.
//! * `$\omega_2$` is reported as world-frame angular velocity (not relative to pole1),
//!   matching `MuJoCo`'s `qvel` for the second hinge — i.e. it is the body's
//!   absolute rate, not the rate of the relative joint angle.

pub mod action;
pub mod config;
pub mod env;
pub mod observation;
pub mod state;

pub use action::InvertedDoublePendulumAction;
pub use config::InvertedDoublePendulumConfig;
pub use env::{
    InvertedDoublePendulum, METADATA_KEY_ALIVE, METADATA_KEY_DISTANCE, METADATA_KEY_VELOCITY,
};
pub use observation::InvertedDoublePendulumObservation;
pub use state::InvertedDoublePendulumState;
