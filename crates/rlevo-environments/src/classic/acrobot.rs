//! Acrobot-v1 environment.
//!
//! A two-link pendulum hanging from a fixed pivot. Only the **second** joint
//! (the "elbow") is actuated; the first (the "shoulder") swings freely. The
//! goal is to swing the tip of the lower link above a target height by pumping
//! energy in through the elbow. The equations of motion, the angle wrap and the
//! velocity clamp are those of the Gymnasium `Acrobot-v1` reference
//! implementation, evaluated in `f32` where Gymnasium integrates in `f64`, so a
//! trajectory agrees with the reference to rounding and not bit for bit.
//! Reference: Sutton & Barto §10 and Sutton (1996).
//!
//! ## Physical model
//!
//! Each link `$i \in \{1, 2\}$` has mass `$m_i$` ([`AcrobotConfig::link_mass_1`],
//! [`AcrobotConfig::link_mass_2`]), length `$l_i$`, centre-of-mass distance
//! `$l_{c i}$` from its proximal joint, and moment of inertia `$I_i$` about that
//! centre of mass. `$\theta_1$` is the angle of link 1 measured from the
//! downward vertical, and `$\theta_2$` is the angle of link 2 *relative to*
//! link 1; both are `$0$` when the arm hangs straight down. A discrete torque
//! `$\tau \in \{-1, 0, +1\}\,\mathrm{N{\cdot}m}$` is applied at the elbow. The
//! state is the 4-vector
//!
//! ```math
//! \mathbf{s} = \left(\theta_1,\; \theta_2,\;
//!     \frac{d\theta_1}{dt},\; \frac{d\theta_2}{dt}\right).
//! ```
//!
//! ## Equations of motion
//!
//! The dynamics are the standard two-link manipulator equation with gravity.
//! Because joint 1 is passive and only joint 2 receives the torque `$\tau$`, the
//! coupled system is
//!
//! ```math
//! \begin{aligned}
//! d_1\,\frac{d^2\theta_1}{dt^2} + d_2\,\frac{d^2\theta_2}{dt^2} + \phi_1 &= 0, \\[4pt]
//! d_2\,\frac{d^2\theta_1}{dt^2} + d_3\,\frac{d^2\theta_2}{dt^2} + \phi_2 &= \tau,
//! \end{aligned}
//! ```
//!
//! where the inertia coefficients are
//!
//! ```math
//! \begin{aligned}
//! d_1 &= m_1 l_{c1}^2 + m_2\!\left(l_1^2 + l_{c2}^2 + 2 l_1 l_{c2}\cos\theta_2\right) + I_1 + I_2, \\[2pt]
//! d_2 &= m_2\!\left(l_{c2}^2 + l_1 l_{c2}\cos\theta_2\right) + I_2, \\[2pt]
//! d_3 &= m_2 l_{c2}^2 + I_2,
//! \end{aligned}
//! ```
//!
//! and the gravitational / centripetal–Coriolis terms are
//!
//! ```math
//! \begin{aligned}
//! \phi_2 &= m_2 l_{c2}\, g \cos\!\left(\theta_1 + \theta_2 - \tfrac{\pi}{2}\right), \\[4pt]
//! \phi_1 &= -\,m_2 l_1 l_{c2} \left(\frac{d\theta_2}{dt}\right)^{\!2}\sin\theta_2
//!          \;-\; 2\, m_2 l_1 l_{c2}\,\frac{d\theta_2}{dt}\,\frac{d\theta_1}{dt}\,\sin\theta_2 \\
//!        &\quad +\; (m_1 l_{c1} + m_2 l_1)\, g \cos\!\left(\theta_1 - \tfrac{\pi}{2}\right) + \phi_2.
//! \end{aligned}
//! ```
//!
//! Solving the pair for the accelerations (eliminating the passive joint) gives
//! the form evaluated in [`BookDynamics`]:
//!
//! ```math
//! \frac{d^2\theta_2}{dt^2} =
//!   \frac{\tau + \dfrac{d_2}{d_1}\,\phi_1
//!         - m_2 l_1 l_{c2} \left(\dfrac{d\theta_1}{dt}\right)^{\!2}\sin\theta_2 - \phi_2}
//!        {m_2 l_{c2}^2 + I_2 - \dfrac{d_2^2}{d_1}},
//! \qquad
//! \frac{d^2\theta_1}{dt^2} = -\,\frac{d_2\,\dfrac{d^2\theta_2}{dt^2} + \phi_1}{d_1}.
//! ```
//!
//! These are evaluated each step in `BookDynamics::dsdt`. Note that the symbol
//! `$\tau$` denotes the applied **torque** here; it is unrelated to the
//! integration step size (see below).
//!
//! ### Book vs. NIPS dynamics
//!
//! Two dynamics implementations are selected via the generic parameter `D` on
//! [`Acrobot<D>`] (the [`AcrobotDynamicsFn`] strategy trait):
//!
//! | Type | Description |
//! |------|-------------|
//! | [`BookDynamics`] | Sutton & Barto textbook form (Gymnasium default) |
//! | [`NipsDynamics`] | Original NIPS-1995 form — omits two cross-terms |
//!
//! [`NipsDynamics`] drops the `$2\, m_2 l_1 l_{c2}\,\tfrac{d\theta_2}{dt}\tfrac{d\theta_1}{dt}\sin\theta_2$`
//! Coriolis term from `$\phi_1$` **and** the
//! `$m_2 l_1 l_{c2}\left(\tfrac{d\theta_1}{dt}\right)^2\sin\theta_2$` centripetal
//! term from the `$\tfrac{d^2\theta_2}{dt^2}$` numerator, matching the original
//! 1995 paper. The book form (consistent with the published Java implementation)
//! is recommended for reproducing benchmark results.
//!
//! ## Discrete-time integration
//!
//! The continuous ODE `$\tfrac{d}{dt}\mathbf{s} = f(\mathbf{s}, \tau)$` is
//! advanced by one fixed step `$\Delta t$` ([`AcrobotConfig::dt`]) using the
//! classical fourth-order Runge–Kutta scheme:
//!
//! ```math
//! \begin{aligned}
//! \mathbf{k}_1 &= f(\mathbf{s}_t), &
//! \mathbf{k}_2 &= f\!\left(\mathbf{s}_t + \tfrac{\Delta t}{2}\,\mathbf{k}_1\right), \\
//! \mathbf{k}_3 &= f\!\left(\mathbf{s}_t + \tfrac{\Delta t}{2}\,\mathbf{k}_2\right), &
//! \mathbf{k}_4 &= f\!\left(\mathbf{s}_t + \Delta t\,\mathbf{k}_3\right),
//! \end{aligned}
//! \qquad
//! \mathbf{s}_{t+1} = \mathbf{s}_t + \frac{\Delta t}{6}
//!   \left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right).
//! ```
//!
//! After integration the angles `$\theta_1, \theta_2$` are wrapped to
//! `$[-\pi, \pi]$` and the joint velocities are clamped to
//! `$\left|\tfrac{d\theta_1}{dt}\right| \le 4\pi$` and
//! `$\left|\tfrac{d\theta_2}{dt}\right| \le 9\pi$`
//! ([`AcrobotConfig::max_vel_1`], [`AcrobotConfig::max_vel_2`]), as Gymnasium
//! does. The wrap changes nothing in exact arithmetic, since the dynamics, the
//! observation and the termination test read the angles only through `$\cos$`
//! and `$\sin$`. In `f32` it matters: link 2 can spin without the tip ever
//! reaching the goal, so an unwrapped `$\theta_2$` grows for as long as the
//! episode runs, and every radian it gains is precision the next step's
//! `$\cos$` and `$\sin$` lose.
//!
//! ## Reward and termination
//!
//! The tip height above the pivot is `$h = -l_1\cos\theta_1 - l_2\cos(\theta_1+\theta_2)$`.
//! An episode **terminates** when `$h > l_1$`, i.e. the lower tip rises one
//! length of link 1 above the pivot. With the default `$l_1 = l_2 = 1$` this is
//! Gymnasium's test, `$-\cos\theta_1 - \cos(\theta_1+\theta_2) > 1$`, and with
//! any equal pair of lengths it is that test scaled by the length. Gymnasium
//! fixes both lengths at `$1$`, so it is no reference for unequal ones; the
//! goal here stays a height in metres, which the tip can reach for every valid
//! configuration, since `$h$` peaks at `$l_1 + l_2$`. The reward is `$-1$` on
//! every non-terminal step and `$0$` on the terminal step, so the
//! (undiscounted) return equals the negative number of steps to success.
//!
//! ## Step limit
//!
//! There is no intrinsic step cap. Compose with a `TimeLimit` wrapper for the
//! standard 500-step v1 limit.
//!
//! ## Quick start
//!
//! ```no_run,ignore
//! use rlevo_environments::classic::acrobot::{Acrobot, AcrobotAction, AcrobotConfig, BookDynamics};
//! use rlevo_core::environment::Environment;
//!
//! let mut env = Acrobot::<BookDynamics>::with_config(AcrobotConfig::default()).expect("valid config");
//! let _snap = env.reset().unwrap();
//! let snap = env.step(AcrobotAction::TorquePos).unwrap();
//! println!("terminated: {}", snap.status.is_terminated());
//! ```
use std::fmt;

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Uniform};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::{
    action::DiscreteAction,
    base::{Action, HostRow, Observation},
    config::{self, ConfigError, Validate},
    environment::{Environment, EnvironmentError, Snapshot},
    reward::ScalarReward,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Strategy trait
// ---------------------------------------------------------------------------

/// Computes the time derivative of the Acrobot state vector.
///
/// Both [`BookDynamics`] and [`NipsDynamics`] implement this trait. Supply it
/// as the generic parameter `D` on [`Acrobot<D>`] to select the desired
/// physics model at zero runtime cost (monomorphization).
///
/// Implement this trait only when you need custom dynamics; prefer the
/// provided types for standard use.
pub trait AcrobotDynamicsFn: fmt::Debug + Clone + Send + Sync {
    /// Computes the state derivative `$\dot\theta_1, \dot\theta_2, \ddot\theta_1, \ddot\theta_2$`
    /// for the given state and torque.
    ///
    /// `s` is `[theta1, theta2, dtheta1, dtheta2]` and `a` is the applied torque
    /// (`$\text{N}\cdot\text{m}$`). The returned array has the same layout — the first two entries
    /// are the velocities, the last two the accelerations.
    fn dsdt(&self, s: [f32; 4], a: f32, cfg: &AcrobotConfig) -> [f32; 4];
}

/// Sutton & Barto textbook dynamics — the Gymnasium default.
///
/// Includes the full `$2 \cdot \dot\theta_2 \cdot \dot\theta_1$` Coriolis cross-term and the
/// `$\dot\theta_1^2$` centripetal term in `$\phi_1$`. This is the recommended choice for
/// reproducing published benchmark results.
#[derive(Debug, Clone, Copy, Default)]
pub struct BookDynamics;

/// Original NIPS-1995 dynamics — omits certain cross-terms.
///
/// `$\phi_1$` drops the `$2 \cdot \dot\theta_2 \cdot \dot\theta_1$` Coriolis cross-term and the
/// `$\dot\theta_1^2$` centripetal term present in [`BookDynamics`]. Produces subtly different
/// trajectories and is provided for historical reproducibility.
#[derive(Debug, Clone, Copy, Default)]
pub struct NipsDynamics;

impl AcrobotDynamicsFn for BookDynamics {
    // Justified: the Acrobot dynamics variable names (theta1/theta2, dtheta1/dtheta2,
    // ddtheta1/ddtheta2) are taken verbatim from the reference equations;
    // renaming them for distinctness would break that correspondence.
    #[allow(clippy::similar_names)]
    fn dsdt(&self, s: [f32; 4], a: f32, cfg: &AcrobotConfig) -> [f32; 4] {
        let [theta1, theta2, dtheta1, dtheta2] = s;
        let m1 = cfg.link_mass_1;
        let m2 = cfg.link_mass_2;
        let lc1 = cfg.link_com_pos_1;
        let lc2 = cfg.link_com_pos_2;
        let l1 = cfg.link_length_1;
        let i1 = cfg.link_moi;
        let i2 = cfg.link_moi;
        let g = cfg.gravity;

        let d1 =
            m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * theta2.cos()) + i1 + i2;
        let d2 = m2 * (lc2 * lc2 + l1 * lc2 * theta2.cos()) + i2;
        let phi2 = m2 * lc2 * g * (theta1 + theta2 - std::f32::consts::FRAC_PI_2).cos();
        let phi1 = -(m2 * l1 * lc2 * dtheta2 * dtheta2 * theta2.sin())
            - 2.0 * m2 * l1 * lc2 * dtheta2 * dtheta1 * theta2.sin()
            + (m1 * lc1 + m2 * l1) * g * (theta1 - std::f32::consts::FRAC_PI_2).cos()
            + phi2;

        let ddtheta2 =
            (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dtheta1 * dtheta1 * theta2.sin() - phi2)
                / (m2 * lc2 * lc2 + i2 - d2 * d2 / d1);
        let ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;

        [dtheta1, dtheta2, ddtheta1, ddtheta2]
    }
}

impl AcrobotDynamicsFn for NipsDynamics {
    // Justified: the Acrobot dynamics variable names (theta1/theta2, dtheta1/dtheta2,
    // ddtheta1/ddtheta2) are taken verbatim from the reference equations;
    // renaming them for distinctness would break that correspondence.
    #[allow(clippy::similar_names)]
    fn dsdt(&self, s: [f32; 4], a: f32, cfg: &AcrobotConfig) -> [f32; 4] {
        let [theta1, theta2, dtheta1, dtheta2] = s;
        let m1 = cfg.link_mass_1;
        let m2 = cfg.link_mass_2;
        let lc1 = cfg.link_com_pos_1;
        let lc2 = cfg.link_com_pos_2;
        let l1 = cfg.link_length_1;
        let i1 = cfg.link_moi;
        let i2 = cfg.link_moi;
        let g = cfg.gravity;

        let d1 =
            m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * theta2.cos()) + i1 + i2;
        let d2 = m2 * (lc2 * lc2 + l1 * lc2 * theta2.cos()) + i2;
        let phi2 = m2 * lc2 * g * (theta1 + theta2 - std::f32::consts::FRAC_PI_2).cos();
        // NIPS form omits the dtheta1^2 term and the 2*dtheta2*dtheta1 cross-term
        let phi1 = -(m2 * l1 * lc2 * dtheta2 * dtheta2 * theta2.sin())
            + (m1 * lc1 + m2 * l1) * g * (theta1 - std::f32::consts::FRAC_PI_2).cos()
            + phi2;

        let ddtheta2 = (a + d2 / d1 * phi1 - phi2) / (m2 * lc2 * lc2 + i2 - d2 * d2 / d1);
        let ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;

        [dtheta1, dtheta2, ddtheta1, ddtheta2]
    }
}

// ---------------------------------------------------------------------------
// Fourth-Order Runge-Kutta (RK4) integrator
// ---------------------------------------------------------------------------

/// Advances `s` by one step of size `dt` using the classic RK4 method.
fn rk4<F: Fn([f32; 4]) -> [f32; 4]>(dsdt: F, s: [f32; 4], dt: f32) -> [f32; 4] {
    let k1 = dsdt(s);
    let k2 = dsdt(add4(s, scale4(k1, dt / 2.0)));
    let k3 = dsdt(add4(s, scale4(k2, dt / 2.0)));
    let k4 = dsdt(add4(s, scale4(k3, dt)));
    let k = add4(add4(k1, scale4(k2, 2.0)), add4(scale4(k3, 2.0), k4));
    add4(s, scale4(k, dt / 6.0))
}

#[inline]
fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
#[inline]
fn scale4(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`Acrobot`].
///
/// All defaults match Gymnasium `Acrobot-v1` with [`BookDynamics`]; override
/// fields with struct-update syntax.
///
/// # Examples
///
/// ```rust
/// use rlevo_environments::classic::acrobot::AcrobotConfig;
///
/// let cfg = AcrobotConfig {
///     gravity: 9.81,
///     dt: 0.05,
///     seed: 42,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AcrobotConfig {
    /// Integration time step (s). Default: `0.2`.
    pub dt: f32,
    /// Length of link 1 (m). Default: `1.0`.
    pub link_length_1: f32,
    /// Length of link 2 (m). Default: `1.0`.
    pub link_length_2: f32,
    /// Mass of link 1 (kg). Default: `1.0`.
    pub link_mass_1: f32,
    /// Mass of link 2 (kg). Default: `1.0`.
    pub link_mass_2: f32,
    /// COM position of link 1 (fraction of length). Default: `0.5`.
    pub link_com_pos_1: f32,
    /// COM position of link 2 (fraction of length). Default: `0.5`.
    pub link_com_pos_2: f32,
    /// Moment of inertia for both links. Default: `1.0`.
    pub link_moi: f32,
    /// Gravitational acceleration (`$\text{m/s}^2$`). Default: `9.8`.
    pub gravity: f32,
    /// Max angular velocity for joint 1 (rad/s). Default: `$4\pi$`.
    pub max_vel_1: f32,
    /// Max angular velocity for joint 2 (rad/s). Default: `$9\pi$`.
    pub max_vel_2: f32,
    /// Uniform noise added to the applied torque. `0` = deterministic. Default: `0.0`.
    pub torque_noise_max: f32,
    /// RNG seed; `reset()` re-seeds from this value. Default: `0`.
    pub seed: u64,
}

impl Default for AcrobotConfig {
    fn default() -> Self {
        Self {
            dt: 0.2,
            link_length_1: 1.0,
            link_length_2: 1.0,
            link_mass_1: 1.0,
            link_mass_2: 1.0,
            link_com_pos_1: 0.5,
            link_com_pos_2: 0.5,
            link_moi: 1.0,
            gravity: 9.8,
            max_vel_1: 4.0 * std::f32::consts::PI,
            max_vel_2: 9.0 * std::f32::consts::PI,
            torque_noise_max: 0.0,
            seed: 0,
        }
    }
}

impl Validate for AcrobotConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "AcrobotConfig";
        config::positive(C, "dt", f64::from(self.dt))?;
        config::positive(C, "link_length_1", f64::from(self.link_length_1))?;
        config::positive(C, "link_length_2", f64::from(self.link_length_2))?;
        config::positive(C, "link_mass_1", f64::from(self.link_mass_1))?;
        config::positive(C, "link_mass_2", f64::from(self.link_mass_2))?;
        config::in_range(
            C,
            "link_com_pos_1",
            0.0,
            1.0,
            f64::from(self.link_com_pos_1),
        )?;
        config::in_range(
            C,
            "link_com_pos_2",
            0.0,
            1.0,
            f64::from(self.link_com_pos_2),
        )?;
        config::positive(C, "link_moi", f64::from(self.link_moi))?;
        config::positive(C, "max_vel_1", f64::from(self.max_vel_1))?;
        config::positive(C, "max_vel_2", f64::from(self.max_vel_2))?;
        config::in_range(
            C,
            "torque_noise_max",
            0.0,
            f64::INFINITY,
            f64::from(self.torque_noise_max),
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Internal 4-DOF state of the Acrobot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcrobotState {
    /// Angle of link 1 measured from the downward vertical (rad); `0` = hanging straight down.
    pub theta1: f32,
    /// Angle of link 2 relative to link 1 (rad).
    pub theta2: f32,
    /// Angular velocity of link 1 (rad/s).
    pub theta1_dot: f32,
    /// Angular velocity of link 2 (rad/s).
    pub theta2_dot: f32,
}

impl AcrobotState {
    /// Converts the state to `[theta1, theta2, dtheta1, dtheta2]`.
    fn to_array(self) -> [f32; 4] {
        [self.theta1, self.theta2, self.theta1_dot, self.theta2_dot]
    }

    /// Reconstructs a state from `[theta1, theta2, dtheta1, dtheta2]`.
    fn from_array(a: [f32; 4]) -> Self {
        Self {
            theta1: a[0],
            theta2: a[1],
            theta1_dot: a[2],
            theta2_dot: a[3],
        }
    }
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

/// Observation returned by [`Acrobot`] at each step (6-dimensional).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AcrobotObservation {
    pub cos_theta1: f32,
    pub sin_theta1: f32,
    pub cos_theta2: f32,
    pub sin_theta2: f32,
    pub theta1_dot: f32,
    pub theta2_dot: f32,
}

impl AcrobotObservation {
    /// Flattens the observation to `$[\cos\theta_1, \sin\theta_1, \cos\theta_2, \sin\theta_2, \dot\theta_1, \dot\theta_2]$`.
    #[must_use]
    pub fn to_array(&self) -> [f32; 6] {
        [
            self.cos_theta1,
            self.sin_theta1,
            self.cos_theta2,
            self.sin_theta2,
            self.theta1_dot,
            self.theta2_dot,
        ]
    }
}

impl Observation for AcrobotObservation {
    const SHAPE: &'static [usize] = &[6];
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// Discrete torque action for [`Acrobot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcrobotAction {
    /// Apply torque `-1` `$\text{N}\cdot\text{m}$`.
    TorqueNeg,
    /// Apply torque `0` `$\text{N}\cdot\text{m}$`.
    TorqueZero,
    /// Apply torque `+1` `$\text{N}\cdot\text{m}$`.
    TorquePos,
}

impl AcrobotAction {
    /// Returns the torque value in `$\text{N}\cdot\text{m}$` (`-1.0`, `0.0`, or `+1.0`).
    fn to_torque(self) -> f32 {
        match self {
            Self::TorqueNeg => -1.0,
            Self::TorqueZero => 0.0,
            Self::TorquePos => 1.0,
        }
    }
}

impl Action for AcrobotAction {
    fn is_valid(&self) -> bool {
        true
    }
}

impl DiscreteAction for AcrobotAction {
    const ACTION_COUNT: usize = 3;

    /// Constructs an action from its integer index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not in `0..=2`.
    fn from_index(index: usize) -> Self {
        match index {
            0 => Self::TorqueNeg,
            1 => Self::TorqueZero,
            2 => Self::TorquePos,
            _ => panic!("AcrobotAction index out of range: {index}"),
        }
    }

    fn to_index(&self) -> usize {
        match self {
            Self::TorqueNeg => 0,
            Self::TorqueZero => 1,
            Self::TorquePos => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Acrobot-v1 environment — swing a two-link pendulum end above a threshold.
///
/// Generic over `D: AcrobotDynamicsFn`. Use [`BookDynamics`] (the default) to
/// match Gymnasium's reference implementation, or [`NipsDynamics`] for the
/// original 1995 formulation.
///
/// # Examples
///
/// ```rust,ignore
/// use rlevo_environments::classic::acrobot::{Acrobot, AcrobotAction, AcrobotConfig, BookDynamics};
/// use rlevo_core::environment::Environment;
///
/// let mut env = Acrobot::<BookDynamics>::with_config(AcrobotConfig::default()).expect("valid config");
/// env.reset().unwrap();
/// loop {
///     let snap = env.step(AcrobotAction::TorquePos).unwrap();
///     if snap.status.is_terminated() { break; }
/// }
/// ```
pub struct Acrobot<D: AcrobotDynamicsFn = BookDynamics> {
    state: AcrobotState,
    config: AcrobotConfig,
    dynamics: D,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the swing-up terminated the episode.
    /// Without it, the integrator would keep running past the goal: the tip
    /// swings back down below the height threshold and the next snapshot reads
    /// `Running` with reward `-1`, silently resurrecting a finished episode and
    /// corrupting the return (which is defined as the negative step count to
    /// success). The guard lives on the environment, not on `D`, so both
    /// [`BookDynamics`] and [`NipsDynamics`] are covered by one state machine.
    guard: EpisodeGuard,
}

impl<D: AcrobotDynamicsFn + Default> Acrobot<D> {
    /// Construct with explicit config, using the default dynamics variant.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `dt`, link geometry, or a COM position outside `[0, 1]`).
    pub fn with_config(config: AcrobotConfig) -> Result<Self, ConfigError> {
        Self::with_config_and_dynamics(config, D::default())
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
    ) -> Result<Snapshot<AcrobotObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }
}

impl<D: AcrobotDynamicsFn> Acrobot<D> {
    /// Construct with an explicit config and dynamics instance.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `dt`, link geometry, or a COM position outside `[0, 1]`).
    pub fn with_config_and_dynamics(
        config: AcrobotConfig,
        dynamics: D,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        Ok(Self {
            state: AcrobotState {
                theta1: 0.0,
                theta2: 0.0,
                theta1_dot: 0.0,
                theta2_dot: 0.0,
            },
            config,
            dynamics,
            rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        })
    }

    fn sample_init_state(&mut self) -> AcrobotState {
        let u = Uniform::new_inclusive(-0.1_f32, 0.1_f32).unwrap();
        AcrobotState {
            theta1: u.sample(&mut self.rng),
            theta2: u.sample(&mut self.rng),
            theta1_dot: u.sample(&mut self.rng),
            theta2_dot: u.sample(&mut self.rng),
        }
    }

    /// Brings an integrated state back into range: both angles wrapped to
    /// `$[-\pi, \pi]$`, both velocities clamped to their limits.
    fn wrap_and_clamp(state: AcrobotState, cfg: &AcrobotConfig) -> AcrobotState {
        AcrobotState {
            theta1: wrap_angle(state.theta1),
            theta2: wrap_angle(state.theta2),
            theta1_dot: state.theta1_dot.clamp(-cfg.max_vel_1, cfg.max_vel_1),
            theta2_dot: state.theta2_dot.clamp(-cfg.max_vel_2, cfg.max_vel_2),
        }
    }

    fn is_terminal(state: &AcrobotState, cfg: &AcrobotConfig) -> bool {
        let l1 = cfg.link_length_1;
        let l2 = cfg.link_length_2;
        // Tip height above the pivot (positive = up),
        // `$-l_1\cos\theta_1 - l_2\cos(\theta_1+\theta_2)$`, against the goal
        // height `$l_1$`. A fixed goal of 1 m would be out of reach for any arm
        // with `$l_1 + l_2 \le 1$`.
        -l1 * state.theta1.cos() - l2 * (state.theta1 + state.theta2).cos() > goal_height(cfg)
    }
}

/// Height above the pivot the tip must exceed to end the episode: one length
/// of link 1.
fn goal_height(cfg: &AcrobotConfig) -> f32 {
    cfg.link_length_1
}

/// Wraps an angle to `$[-\pi, \pi]$`.
///
/// An angle already in range comes back bit for bit, both ends included, as
/// Gymnasium's `wrap` leaves it. A non-finite angle also comes back unchanged:
/// it has no wrapped value, and passing it through keeps an infinity from
/// turning into a `NaN` here.
fn wrap_angle(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    if angle.is_finite() && angle.abs() > PI {
        (angle + PI).rem_euclid(TAU) - PI
    } else {
        angle
    }
}

/// Draws the two links hanging from the pivot at the origin, `+y` up:
/// `links`, one line strip from the pivot through the elbow to the tip;
/// `joints`, the pivot and the elbow; and `goal`, the line one length of link 1
/// above the pivot, which the tip must rise above to end the episode. The
/// angles and their velocities go out as the scalar part `joint`.
impl<D: AcrobotDynamicsFn> rlevo_core::render::SceneSource for Acrobot<D> {
    fn scene(&self) -> rlevo_core::render::Scene {
        use rlevo_core::render::{Point2, Rect, Scene};
        let (l1, l2) = (self.config.link_length_1, self.config.link_length_2);
        let s = &self.state;
        // Angles are measured from straight down.
        let pivot = Point2::new(0.0, 0.0);
        let elbow = Point2::new(l1 * s.theta1.sin(), -l1 * s.theta1.cos());
        let tip = Point2::new(
            elbow.x + l2 * (s.theta1 + s.theta2).sin(),
            elbow.y - l2 * (s.theta1 + s.theta2).cos(),
        );
        let reach = l1 + l2 + 0.2;
        let goal = goal_height(&self.config);
        Scene::new()
            .with_line_strips("links", [[pivot, elbow, tip]])
            .with_points("joints", [pivot, elbow])
            .with_line_strips(
                "goal",
                [[Point2::new(-reach, goal), Point2::new(reach, goal)]],
            )
            .with_scalars(
                "joint",
                [
                    ("theta1", f64::from(s.theta1)),
                    ("theta2", f64::from(s.theta2)),
                    ("theta1_dot", f64::from(s.theta1_dot)),
                    ("theta2_dot", f64::from(s.theta2_dot)),
                ],
            )
            .with_bounds(Rect::new(
                Point2::new(-reach, -reach),
                Point2::new(reach, reach),
            ))
    }
}

impl<D: AcrobotDynamicsFn> fmt::Debug for Acrobot<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Acrobot")
            .field("steps", &self.steps)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl<D: AcrobotDynamicsFn> fmt::Display for Acrobot<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Acrobot(step={}, θ1={:.2}°, θ2={:.2}°)",
            self.steps,
            self.state.theta1.to_degrees(),
            self.state.theta2.to_degrees(),
        )
    }
}

impl<D: AcrobotDynamicsFn + Default> Default for Acrobot<D> {
    fn default() -> Self {
        Self::with_config(AcrobotConfig::default()).expect("default config must validate")
    }
}

impl<D: AcrobotDynamicsFn> Acrobot<D> {
    /// Projects the current state to the 6-D `$[\cos\theta, \sin\theta, \dot\theta]$` observation,
    /// a pure trigonometric function of the state.
    fn observe(&self) -> AcrobotObservation {
        acrobot_observation(&self.state)
    }
}

/// Builds the 6-D Acrobot observation `$[\cos\theta_1, \sin\theta_1, \cos\theta_2, \sin\theta_2, \dot\theta_1, \dot\theta_2]$`
/// from a state.
fn acrobot_observation(state: &AcrobotState) -> AcrobotObservation {
    AcrobotObservation {
        cos_theta1: state.theta1.cos(),
        sin_theta1: state.theta1.sin(),
        cos_theta2: state.theta2.cos(),
        sin_theta2: state.theta2.sin(),
        theta1_dot: state.theta1_dot,
        theta2_dot: state.theta2_dot,
    }
}

impl<D: AcrobotDynamicsFn + Default> Environment for Acrobot<D> {
    type ObservationType = AcrobotObservation;
    type ActionType = AcrobotAction;

    /// Resets the environment to a random initial state and returns the first snapshot.
    ///
    /// The initial state is drawn from the environment's persistent RNG. The
    /// stream **advances** across resets, so successive episodes see
    /// independent initial states. For deterministic replay of a specific
    /// initial state, use [`Acrobot::reset_with_seed`].
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Ok` in all cases.
    fn reset(&mut self) -> Result<Snapshot<AcrobotObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = self.sample_init_state();
        self.steps = 0;
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    /// Advances the simulation by one time step and returns the resulting snapshot.
    ///
    /// Applies optional torque noise (if `config.torque_noise_max > 0`),
    /// integrates the dynamics with RK4, wraps the joint angles to
    /// `$[-\pi, \pi]$`, clamps the joint velocities, and checks the terminal
    /// condition. The reward is `-1.0` on non-terminal steps and
    /// `0.0` on the terminal step.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode already
    /// ended; call [`reset`](Environment::reset) first. No other failure is
    /// possible.
    fn step(
        &mut self,
        action: AcrobotAction,
    ) -> Result<Snapshot<AcrobotObservation>, EnvironmentError> {
        // Guard first: before the state integrates and — critically — before the
        // torque-noise draw below, which consumes from `self.rng` whenever
        // `torque_noise_max > 0`. A rejected call must leave both the physical
        // state and the RNG stream untouched, or the stream would depend on how
        // many illegal steps a caller made (ADR 0029).
        self.guard.check()?;

        let mut torque = action.to_torque();
        if self.config.torque_noise_max > 0.0 {
            let noise =
                Uniform::new_inclusive(-self.config.torque_noise_max, self.config.torque_noise_max)
                    .unwrap();
            torque += noise.sample(&mut self.rng);
        }

        let s = self.state.to_array();
        let cfg = &self.config;
        let dyn_ref = &self.dynamics;
        let ns = rk4(|s| dyn_ref.dsdt(s, torque, cfg), s, cfg.dt);
        self.state = Self::wrap_and_clamp(AcrobotState::from_array(ns), cfg);
        self.steps += 1;

        let terminated = Self::is_terminal(&self.state, &self.config);
        let obs = self.observe();
        // Single exit: both branches build exactly one snapshot, and the guard is
        // fed that snapshot's own status, so no branch can forget to record.
        let snap = if terminated {
            Snapshot::terminated(obs, ScalarReward(0.0))
        } else {
            Snapshot::running(obs, ScalarReward(-1.0))
        };

        self.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// Host rows
// ---------------------------------------------------------------------------

impl HostRow for AcrobotObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.to_array());
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // The observation arrays are compared exactly because the property under
    // test is whether the two integrators diverge *at all*; a tolerance would
    // let a genuine divergence smaller than epsilon pass as agreement.
    #![allow(clippy::float_cmp)]

    //! Unit tests for [`Acrobot`] covering observation shape, action indexing,
    //! episode lifecycle, physics invariants (velocity clamping, termination),
    //! determinism, and dynamics variant divergence.

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;

    type DefaultAcrobot = Acrobot<BookDynamics>;

    /// Swings the acrobot up until the tip clears the height threshold and
    /// returns that terminal snapshot.
    ///
    /// The policy is the classic bang-bang energy pump — torque always applied
    /// in the direction the elbow is already turning — which drives the real
    /// dynamics through `step()` rather than hand-placing a terminal state, so
    /// the termination the guard records is one the environment produced itself.
    fn swing_up_to_terminal(env: &mut DefaultAcrobot) -> Snapshot<AcrobotObservation> {
        const MAX_STEPS: usize = 2_000;

        env.reset().expect("reset must succeed");
        for _ in 0..MAX_STEPS {
            let action = if env.state.theta2_dot >= 0.0 {
                AcrobotAction::TorquePos
            } else {
                AcrobotAction::TorqueNeg
            };
            let snap = env
                .step(action)
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("energy-pumping policy must reach the swing-up height within {MAX_STEPS} steps");
    }

    fn default_env() -> DefaultAcrobot {
        DefaultAcrobot::with_config(AcrobotConfig::default()).expect("valid config")
    }

    #[test]
    fn default_config_validates() {
        assert!(AcrobotConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_com_pos_out_of_range() {
        let bad = AcrobotConfig {
            link_com_pos_1: 1.5,
            ..Default::default()
        };
        assert!(DefaultAcrobot::with_config(bad).is_err());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(AcrobotObservation::SHAPE, &[6]);
    }

    #[test]
    fn action_count() {
        assert_eq!(AcrobotAction::ACTION_COUNT, 3);
        assert_eq!(AcrobotAction::from_index(0), AcrobotAction::TorqueNeg);
        assert_eq!(AcrobotAction::from_index(2), AcrobotAction::TorquePos);
    }

    #[test]
    fn reset_returns_running() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        let snap = env.reset().unwrap();
        assert_eq!(snap.status, EpisodeStatus::Running);
    }

    #[test]
    fn velocity_clamp_applied() {
        let cfg = AcrobotConfig::default();
        let over_state = AcrobotState {
            theta1: 0.0,
            theta2: 0.0,
            theta1_dot: 100.0,
            theta2_dot: -100.0,
        };
        let clamped = DefaultAcrobot::wrap_and_clamp(over_state, &cfg);
        assert!(clamped.theta1_dot <= cfg.max_vel_1);
        assert!(clamped.theta2_dot >= -cfg.max_vel_2);
    }

    // ── angle wrap ────────────────────────────────────────────────────────

    #[test]
    /// Verifies `wrap_angle` on its three kinds of input: an angle in range
    /// comes back bit for bit (both ends included), an angle out of range comes
    /// back as the same direction inside the range, and a non-finite angle is
    /// passed through.
    fn test_wrap_angle_known_values() {
        use std::f32::consts::{FRAC_PI_2, PI, TAU};

        for inside in [0.0_f32, -0.0, 1.0, -1.0, PI, -PI] {
            assert_eq!(
                wrap_angle(inside).to_bits(),
                inside.to_bits(),
                "{inside} is in range and must come back unchanged"
            );
        }
        for (outside, expected) in [
            (3.0 * FRAC_PI_2, -FRAC_PI_2),
            (-3.0 * FRAC_PI_2, FRAC_PI_2),
            (TAU + 1.0, 1.0),
            (-TAU - 1.0, -1.0),
            (100.0 * TAU + 0.5, 0.5),
        ] {
            let wrapped = wrap_angle(outside);
            assert!(
                (wrapped - expected).abs() < 1e-3,
                "wrap_angle({outside}) = {wrapped}, expected {expected}"
            );
            assert!(wrapped.abs() <= PI, "{wrapped} is out of range");
        }
        assert!(wrap_angle(f32::NAN).is_nan());
        assert_eq!(wrap_angle(f32::INFINITY), f32::INFINITY);
        assert_eq!(wrap_angle(f32::NEG_INFINITY), f32::NEG_INFINITY);
    }

    #[test]
    /// Verifies `step()` stores wrapped angles. Link 2 starts just short of
    /// `$\pi$` and turning at its velocity limit, so one step carries it
    /// several radians past the end of the range; the stored angle must be
    /// back inside it.
    fn test_acrobot_step_wraps_an_angle_that_leaves_the_range() {
        use std::f32::consts::PI;

        let mut env = default_env();
        env.reset().expect("reset must succeed");
        env.state = AcrobotState {
            theta1: 0.0,
            theta2: 3.0,
            theta1_dot: 0.0,
            theta2_dot: env.config.max_vel_2,
        };
        let snap = env
            .step(AcrobotAction::TorquePos)
            .expect("step must succeed");
        assert!(
            !snap.status.is_done(),
            "the scenario needs a step that keeps the episode running"
        );
        assert!(
            env.state.theta1.abs() <= PI && env.state.theta2.abs() <= PI,
            "angles must be stored in [-pi, pi], got {:?}",
            env.state
        );
    }

    #[test]
    /// Verifies the stored angles stay in `$[-\pi, \pi]$` over long episodes.
    /// Random torques spin link 2 through many turns before the tip reaches
    /// the goal; unwrapped, `$\theta_2$` passed 100 rad in these runs.
    fn test_acrobot_angles_stay_in_range_over_long_episodes() {
        use rand::RngExt;
        use std::f32::consts::PI;

        const MAX_STEPS: usize = 5_000;

        for seed in 0..3_u64 {
            let mut env = DefaultAcrobot::with_config(AcrobotConfig {
                seed,
                ..Default::default()
            })
            .expect("valid config");
            env.reset().expect("reset must succeed");
            let mut rng = StdRng::seed_from_u64(seed ^ 0xABCD);
            for step in 0..MAX_STEPS {
                let action = AcrobotAction::from_index(rng.random_range(0..3));
                let snap = env.step(action).expect("step must succeed");
                assert!(
                    env.state.theta1.abs() <= PI && env.state.theta2.abs() <= PI,
                    "seed {seed}, step {step}: angles left [-pi, pi]: {:?}",
                    env.state
                );
                if snap.status.is_done() {
                    break;
                }
            }
        }
    }

    // ── goal height ───────────────────────────────────────────────────────

    #[test]
    /// Verifies a short arm can finish. With both links 0.4 m the tip peaks at
    /// 0.8 m, below a goal fixed at 1 m; the goal is one length of link 1, so
    /// the upright arm is terminal.
    fn test_acrobot_short_arm_terminates_when_upright() {
        let cfg = AcrobotConfig {
            link_length_1: 0.4,
            link_length_2: 0.4,
            ..Default::default()
        };
        let upright = AcrobotState {
            theta1: std::f32::consts::PI,
            theta2: 0.0,
            theta1_dot: 0.0,
            theta2_dot: 0.0,
        };
        assert!(DefaultAcrobot::is_terminal(&upright, &cfg));
    }

    #[test]
    /// Verifies the goal scales with the arm. With both links 2 m, a tip 1.5 m
    /// above the pivot is past a goal fixed at 1 m but short of one link
    /// length, and a tip 2.5 m above is past it.
    fn test_acrobot_long_arm_goal_is_one_link_length() {
        let cfg = AcrobotConfig {
            link_length_1: 2.0,
            link_length_2: 2.0,
            ..Default::default()
        };
        // Straight arm: height = -4 cos(theta1).
        let at_height = |height: f32| AcrobotState {
            theta1: (-height / 4.0).acos(),
            theta2: 0.0,
            theta1_dot: 0.0,
            theta2_dot: 0.0,
        };
        assert!(!DefaultAcrobot::is_terminal(&at_height(1.5), &cfg));
        assert!(DefaultAcrobot::is_terminal(&at_height(2.5), &cfg));
    }

    #[test]
    /// Verifies the default configuration's goal is Gymnasium's test,
    /// `$-\cos\theta_1 - \cos(\theta_1+\theta_2) > 1$`, on states either side
    /// of it.
    fn test_acrobot_default_goal_is_gymnasiums() {
        let cfg = AcrobotConfig::default();
        // -cos(theta1) - cos(theta1 + theta2) for the unit arm.
        let unit_height = |s: &AcrobotState| -s.theta1.cos() - (s.theta1 + s.theta2).cos();
        for (theta1, theta2) in [(2.0_f32, 0.3_f32), (1.6, 1.0), (2.5, -1.2), (0.4, 2.9)] {
            let state = AcrobotState {
                theta1,
                theta2,
                theta1_dot: 0.0,
                theta2_dot: 0.0,
            };
            assert_eq!(
                DefaultAcrobot::is_terminal(&state, &cfg),
                unit_height(&state) > 1.0,
                "theta1 {theta1}, theta2 {theta2}"
            );
        }
    }

    #[test]
    fn termination_condition_at_upright() {
        let cfg = AcrobotConfig::default();
        // `$\theta_1 = \pi$` (link 1 pointing straight up), `$\theta_2 = 0$` height
        // `$= -\cos(\pi)\cdot 1 - \cos(\pi+0)\cdot 1 = 1 + 1 = 2 > 1$`
        let state = AcrobotState {
            theta1: std::f32::consts::PI,
            theta2: 0.0,
            theta1_dot: 0.0,
            theta2_dot: 0.0,
        };
        assert!(DefaultAcrobot::is_terminal(&state, &cfg));
    }

    #[test]
    fn no_termination_at_rest() {
        let cfg = AcrobotConfig::default();
        let state = AcrobotState {
            theta1: 0.0,
            theta2: 0.0,
            theta1_dot: 0.0,
            theta2_dot: 0.0,
        };
        assert!(!DefaultAcrobot::is_terminal(&state, &cfg));
    }

    #[test]
    fn determinism() {
        let mut a = DefaultAcrobot::with_config(AcrobotConfig {
            seed: 5,
            ..Default::default()
        })
        .expect("valid config");
        let mut b = DefaultAcrobot::with_config(AcrobotConfig {
            seed: 5,
            ..Default::default()
        })
        .expect("valid config");
        a.reset().unwrap();
        b.reset().unwrap();
        for action in [
            AcrobotAction::TorquePos,
            AcrobotAction::TorqueNeg,
            AcrobotAction::TorqueZero,
        ] {
            let sa = a.step(action).unwrap();
            let sb = b.step(action).unwrap();
            assert_eq!(sa.observation.to_array(), sb.observation.to_array());
        }
    }

    #[test]
    fn book_and_nips_produce_different_trajectories() {
        let cfg = AcrobotConfig::default();
        let mut book = Acrobot::<BookDynamics>::with_config(cfg.clone()).expect("valid config");
        let mut nips = Acrobot::<NipsDynamics>::with_config(cfg).expect("valid config");
        book.reset().unwrap();
        nips.reset().unwrap();
        // Force same initial state
        let init = AcrobotState {
            theta1: 0.1,
            theta2: 0.1,
            theta1_dot: 0.1,
            theta2_dot: 0.1,
        };
        book.state = init;
        nips.state = init;

        let mut any_diff = false;
        for _ in 0..20 {
            let sb = book.step(AcrobotAction::TorquePos).unwrap();
            let sn = nips.step(AcrobotAction::TorquePos).unwrap();
            if sb.observation.to_array() != sn.observation.to_array() {
                any_diff = true;
                break;
            }
        }
        assert!(
            any_diff,
            "Book and NIPS dynamics produced identical trajectories"
        );
    }

    #[test]
    fn reward_minus_one_until_terminal() {
        let mut env = default_env();
        env.reset().unwrap();
        let snap = env.step(AcrobotAction::TorquePos).unwrap();
        if snap.status.is_terminated() {
            assert_eq!(snap.reward, ScalarReward(0.0));
        } else {
            assert_eq!(snap.reward, ScalarReward(-1.0));
        }
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (reset draws U(-0.1, 0.1)
        // on all four state variables), so back-to-back resets must sample
        // independent initial states.
        let mut env = default_env();
        let first = env.reset().unwrap().observation.to_array();
        let second = env.reset().unwrap().observation.to_array();
        assert_ne!(
            first, second,
            "successive resets must draw independent initial states"
        );
    }

    // ── post-terminal step guard (ADR 0044) ───────────────────────────────

    #[test]
    /// Verifies `Acrobot` satisfies the shared post-terminal conformance check:
    /// once the swing-up has terminated the episode, a further legal `step()`
    /// fails with `StepAfterEpisodeEnd { status: Terminated }` instead of
    /// integrating the tip back down and reporting `Running` again.
    fn test_acrobot_rejects_post_terminal_step() {
        let mut env = default_env();
        assert_rejects_post_terminal_step(
            &mut env,
            swing_up_to_terminal,
            AcrobotAction::TorqueZero,
        );
    }

    #[test]
    /// Verifies a rejected post-terminal step mutates nothing: the physical
    /// state, the step counter, and the guard all stand exactly as the terminal
    /// snapshot left them.
    fn test_acrobot_post_terminal_step_does_not_mutate_state() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        let terminal = swing_up_to_terminal(&mut env);
        assert!(terminal.status.is_terminated(), "swing-up must terminate");

        let state_before = env.state;
        let steps_before = env.steps;

        env.step(AcrobotAction::TorquePos)
            .expect_err("a step after termination must be rejected");

        assert_eq!(
            env.state, state_before,
            "a rejected step must not integrate the dynamics"
        );
        assert_eq!(
            env.steps, steps_before,
            "a rejected step must not advance the step counter"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Terminated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// Verifies the guard is per-environment, not per-dynamics: `NipsDynamics`
    /// gets the same post-terminal rejection as `BookDynamics`. Termination is
    /// forced by placing the arm upright, because the two dynamics need
    /// different pump horizons and the guard's behaviour is independent of them.
    fn test_acrobot_nips_dynamics_rejects_post_terminal_step() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env =
            Acrobot::<NipsDynamics>::with_config(AcrobotConfig::default()).expect("valid config");
        env.reset().expect("reset must succeed");
        // Upright and at rest: height = 2 > 1, so the next step terminates.
        env.state = AcrobotState {
            theta1: std::f32::consts::PI,
            theta2: 0.0,
            theta1_dot: 0.0,
            theta2_dot: 0.0,
        };
        let terminal = env
            .step(AcrobotAction::TorqueZero)
            .expect("the first step must succeed");
        assert!(
            terminal.status.is_terminated(),
            "an upright acrobot must terminate on the next step"
        );

        let err = env
            .step(AcrobotAction::TorqueZero)
            .expect_err("a step after termination must be rejected");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status,
                EpisodeStatus::Terminated,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    #[test]
    /// Verifies `reset()` re-opens a terminated environment for a new episode.
    fn test_acrobot_reset_reopens_terminated_episode() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        swing_up_to_terminal(&mut env);
        assert!(
            env.step(AcrobotAction::TorqueZero).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );
        assert!(
            env.step(AcrobotAction::TorqueZero).is_ok(),
            "reset() must re-open the environment for a new episode"
        );
    }

    #[test]
    /// Verifies a rejected post-terminal step draws no randomness: with
    /// `torque_noise_max > 0` the torque is sampled from the persistent RNG, so
    /// checking the guard *after* it would let illegal calls advance the stream
    /// and desynchronise replay (ADR 0029).
    fn test_acrobot_rejected_step_does_not_advance_rng() {
        let noisy_env_at_terminal = || {
            let cfg = AcrobotConfig {
                torque_noise_max: 0.1,
                seed: 17,
                ..Default::default()
            };
            let mut env = DefaultAcrobot::with_config(cfg).expect("valid config");
            env.reset().expect("reset must succeed");
            env.state = AcrobotState {
                theta1: std::f32::consts::PI,
                theta2: 0.0,
                theta1_dot: 0.0,
                theta2_dot: 0.0,
            };
            let snap = env
                .step(AcrobotAction::TorqueZero)
                .expect("the first step must succeed");
            assert!(
                snap.status.is_terminated(),
                "an upright acrobot must terminate"
            );
            env
        };

        let mut rejected = noisy_env_at_terminal();
        let mut untouched = noisy_env_at_terminal();

        rejected
            .step(AcrobotAction::TorquePos)
            .expect_err("a step after termination must be rejected");

        let draw = |env: &mut DefaultAcrobot| {
            let u = Uniform::new_inclusive(-1.0_f32, 1.0_f32).unwrap();
            (0..16).map(|_| u.sample(&mut env.rng)).collect::<Vec<_>>()
        };
        assert_eq!(
            draw(&mut rejected),
            draw(&mut untouched),
            "a rejected step must draw no randomness; the RNG stream must be identical to one that never saw the step"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = default_env();
        let a = env.reset_with_seed(999).unwrap().observation.to_array();
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation.to_array();
        assert_eq!(
            a, b,
            "reset_with_seed must reproduce the same initial state"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, Scene, SceneSource};

    use super::{Acrobot, AcrobotConfig, BookDynamics};

    type DefaultAcrobot = Acrobot<BookDynamics>;

    fn links(scene: &Scene) -> Vec<Point2> {
        match scene.parts().find(|(n, _)| *n == "links").map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips[0].clone(),
            other => panic!("links: {other:?}"),
        }
    }

    /// At rest the links hang straight down, the tip below the goal line;
    /// swung straight up, the tip is above it. The joint values are one
    /// scalar part.
    #[test]
    fn the_links_hang_down_at_rest_and_reach_the_goal_upright() {
        let mut env = DefaultAcrobot::with_config(AcrobotConfig::default()).expect("valid");
        env.reset().expect("reset");
        env.state.theta1 = 0.0;
        env.state.theta2 = 0.0;
        let scene = env.scene();
        let [pivot, elbow, tip] = links(&scene)[..] else {
            panic!("three points")
        };
        assert_eq!(pivot, Point2::new(0.0, 0.0));
        assert!(
            (elbow.y + env.config.link_length_1).abs() < 1e-6,
            "{elbow:?}"
        );
        assert!(tip.y < -1.0, "{tip:?}");
        let goal = scene.parts().find(|(n, _)| *n == "goal").map(|(_, p)| p);
        let Some(Primitive::LineStrips { strips, .. }) = goal else {
            panic!("goal")
        };
        assert!(strips[0].iter().all(|p| (p.y - 1.0).abs() < 1e-6));

        env.state.theta1 = std::f32::consts::PI;
        let tip = links(&env.scene())[2];
        assert!(tip.y > 1.0 && tip.x.abs() < 1e-5, "{tip:?}");

        let joint = env.scene();
        let joint = joint.parts().find(|(n, _)| *n == "joint").map(|(_, p)| p);
        let Some(Primitive::Scalar { names, .. }) = joint else {
            panic!("joint")
        };
        assert_eq!(names, &["theta1", "theta2", "theta1_dot", "theta2_dot"]);
    }

    /// The goal line is drawn where the episode ends: one length of link 1
    /// above the pivot, whatever that length is.
    #[test]
    fn the_goal_line_is_one_link_length_above_the_pivot() {
        let env = DefaultAcrobot::with_config(AcrobotConfig {
            link_length_1: 0.5,
            link_length_2: 0.75,
            ..Default::default()
        })
        .expect("valid");
        let scene = env.scene();
        let goal = scene.parts().find(|(n, _)| *n == "goal").map(|(_, p)| p);
        let Some(Primitive::LineStrips { strips, .. }) = goal else {
            panic!("goal")
        };
        assert!(strips[0].iter().all(|p| (p.y - 0.5).abs() < 1e-6));
    }
}
