//! Classic-control environments.
//!
//! Five canonical RL benchmarks ported from the Gymnasium catalogue as
//! native Rust implementations with no Python or C-library dependencies,
//! plus a generic [`bandit`] family covering the standard Sutton & Barto §2
//! testbed and three sibling variants.
//!
//! | Environment | Action | Obs dim | Terminated by | Status |
//! |---|---|---|---|---|
//! | [`acrobot`] | Discrete(3) | 6 | tip height | active |
//! | [`cartpole`] | Discrete(2) | 4 | angle / position | active |
//! | [`mountain_car`] | Discrete(3) | 2 | goal position | deprecated (0.7.0) |
//! | [`mountain_car_continuous`] | Continuous(1) | 2 | goal position | deprecated (0.7.0) |
//! | [`pendulum`] | Continuous(1) | 3 | never (truncated by wrapper) | active |
//! | [`bandit::k_armed`] | Discrete(K) | 1 | never (truncated at `max_steps`) | active |
//! | [`bandit::contextual`] | Discrete(K) | C | never (truncated at `max_steps`) | active |
//! | [`bandit::non_stationary`] | Discrete(K) | 1 | never (truncated at `max_steps`) | active |
//! | [`bandit::adversarial`] | Discrete(K) | 1 | never (truncated at `max_steps`) | active |
//! | [`santa_fe_ant`] | Discrete(3) | 1 | all 89 pellets (truncated at `max_steps`) | active |
//!
//! Wrap any env with [`crate::wrappers::TimeLimit`] to impose a step cap.
//!
//! Unlike the others, [`santa_fe_ant`] is a **POMDP**: its single food-ahead
//! bit does not summarise the history needed to act optimally.
pub mod acrobot;
pub mod bandit;
pub mod cartpole;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `classic::cartpole` or `classic::acrobot` for discrete classic control"
)]
pub mod mountain_car;
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `classic::pendulum` or `box2d::bipedal_walker` for continuous control"
)]
pub mod mountain_car_continuous;
pub mod pendulum;
pub mod santa_fe_ant;

pub use acrobot::{
    Acrobot, AcrobotAction, AcrobotConfig, AcrobotDynamicsFn, AcrobotObservation, AcrobotState,
    BookDynamics, NipsDynamics,
};
pub use bandit::{
    AdversarialBandit, AdversarialBanditConfig, ContextualBandit, ContextualBanditConfig,
    ContextualBanditObservation, ContextualBanditState, KArmedBandit, KArmedBanditAction,
    KArmedBanditConfig, KArmedBanditObservation, NonStationaryBandit, NonStationaryBanditConfig,
    TenArmedBandit, TenArmedBanditAction, TenArmedBanditConfig, TenArmedBanditObservation,
};
pub use cartpole::{
    CartPole, CartPoleAction, CartPoleConfig, CartPoleObservation, CartPoleState, Integrator,
};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `classic::cartpole` or `classic::acrobot` for discrete classic control"
)]
#[allow(deprecated)]
pub use mountain_car::{
    MountainCar, MountainCarAction, MountainCarConfig, MountainCarObservation, MountainCarState,
};
#[deprecated(
    since = "0.7.0",
    note = "planned for removal in 0.8.0 as rlevo narrows its shipped environment suite; use `classic::pendulum` or `box2d::bipedal_walker` for continuous control"
)]
#[allow(deprecated)]
pub use mountain_car_continuous::{
    MountainCarContinuous, MountainCarContinuousAction, MountainCarContinuousConfig,
    MountainCarContinuousObservation, MountainCarContinuousState,
};
pub use pendulum::{
    Pendulum, PendulumAction, PendulumConfig, PendulumObservation, PendulumState, angle_normalize,
};
pub use santa_fe_ant::{
    SantaFeAnt, SantaFeAntAction, SantaFeAntConfig, SantaFeAntObservation, SantaFeAntState,
};
