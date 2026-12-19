//! Scaffolding for this crate's in-source tests. Compiled under
//! `#[cfg(test)]` only, so it is in no library build and no public surface.
//!
//! It lives in this crate, and not in `rlevo-test-support`, for two reasons.
//! The network fixtures are built from this crate's own model types, which a
//! crate this one depends on for its tests cannot name without the tests
//! seeing two copies of them. And the `tracing` capture installs the
//! process's one subscriber, so a test binary must have exactly one of it.
//!
//! - `fixtures`: a clock environment that ends its episodes with a
//!   caller-chosen status, its observation and action types, and one-layer
//!   networks.
//! - `drive`: stepping an agent through its `Agent` hooks, and asserting on
//!   the counters it reports.
//! - `capture`: collecting the `tracing` events a call logs.

mod capture;
mod drive;
mod fixtures;

pub(crate) use capture::*;
pub(crate) use drive::*;
pub(crate) use fixtures::*;
