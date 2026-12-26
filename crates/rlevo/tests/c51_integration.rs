//! End-to-end integration tests for the C51 (Categorical DQN) agent.
//!
//! Follows the shape of `dqn_integration.rs`: modest step budgets on the shared
//! seeded `CartPole` fixture for `cargo test` throughput, with a couple of
//! heavier reproducibility checks gated behind `#[ignore]` because Burn's Flex
//! backend shares a global RNG.
//!
//! The `Flex` determinism preamble ([`flex_guard`] / [`seeded_device`]) and the
//! acceptance assertions live in the `rlevo-test-support` dev-crate; only the
//! C51 network and the algorithm-specific tests remain here.

use burn::tensor::Device;

use rand::SeedableRng;
use rand::rngs::StdRng;

use rlevo::harness::evaluator::train;
use rlevo_core::bounds::Bounds;
use rlevo_environments::classic::cartpole::{CartPoleAction, CartPoleObservation};
use rlevo_reinforcement_learning::algorithms::c51::c51_agent::C51Agent;
use rlevo_reinforcement_learning::algorithms::c51::c51_config::C51TrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{
    MlpDistributionalQ, MlpDistributionalQConfig,
};
use rlevo_reinforcement_learning::target::TargetUpdate;

use rlevo_test_support::assert::assert_all_finite;
use rlevo_test_support::env::cartpole_seeded;
use rlevo_test_support::flex::{flex_guard, seeded_device};
use rlevo_test_support::{TrainOutcome, rl_learning_test, rl_reproducibility_test};

// ---------------------------------------------------------------------------
// The crate's default distributional network, 4 -> 64 -> 64 -> 2 x num_atoms.
// ---------------------------------------------------------------------------

const N_ACTIONS: usize = 2;

fn c51_network(num_atoms: usize, device: &Device) -> MlpDistributionalQ {
    MlpDistributionalQConfig {
        obs_dim: 4,
        hidden: vec![64, 64],
        num_actions: N_ACTIONS,
        num_atoms,
    }
    .try_init(device)
    .expect("valid network config")
}

type Agent = C51Agent<MlpDistributionalQ, CartPoleObservation, CartPoleAction, 2>;

/// Constructs a deterministic [`C51Agent`] for `CartPole`.
///
/// Seeds the backend via [`seeded_device`] so two calls with the same `seed`
/// produce identical initial weights. Callers must hold the [`flex_guard`] lock
/// for the duration of the test.
///
/// C51-specific settings: `num_atoms = 51` discretises the return distribution;
/// `support = Bounds::new(0.0, 500.0)` spans `CartPole`'s full 500-step cumulative-return range. The distributional
/// loss is a categorical projection (cross-entropy over the projected Bellman target), in contrast
/// to DQN's scalar Bellman MSE. The `$\epsilon$`-greedy schedule and replay configuration are
/// otherwise equivalent to the DQN integration test.
///
/// The target rule is `polyak(0.005, 1)` — a soft update on every gradient step. This is the
/// behaviour this test has always exercised: it used to be spelled
/// `.tau(0.005).target_update_frequency(500)`, in which the `500` was **inert** (the hard path
/// self-gated to a no-op whenever `$\tau > 0$`). Transcribing the `500` as a cadence would be a
/// `$500\times$` slowdown of the soft update, not a faithful translation.
fn fresh_agent(seed: u64) -> Agent {
    let device = seeded_device(seed);
    let num_atoms = 51;
    let config = C51TrainingConfig {
        batch_size: 64,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.005, 1),
        learning_rate: 5e-4,
        epsilon_start: 1.0,
        epsilon_end: 0.05,
        epsilon_decay: 0.9995,
        learning_starts: 1_000,
        train_frequency: 4,
        replay_buffer_capacity: 50_000,
        num_atoms,
        support: Bounds::new(0.0, 500.0),
        ..Default::default()
    };
    let model = c51_network(num_atoms, &device);
    C51Agent::new(model, config, device).expect("valid config")
}

/// Builds and trains a C51 agent on the shared seeded `CartPole` for `total`
/// steps, returning the standardised outcome consumed by the suite macros.
/// Shared by the convergence and reproducibility tests below.
fn run_cartpole(seed: u64, total: usize) -> TrainOutcome {
    let mut env = cartpole_seeded(seed);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut agent = fresh_agent(seed);
    let episodes = train(&mut env, &mut agent, total, usize::MAX, &mut rng).expect("training");
    TrainOutcome::from_returns(episodes.iter().map(|e| e.return_value))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Smoke test: a short run completes, the buffer populates, and episode
/// rewards are finite. Catches silent regressions (NaN logits, projection
/// numerical blow-up, etc.). The `flex_guard` lock serializes execution within
/// this binary so Burn's process-global Flex RNG stays isolated.
#[test]
#[ignore = "2 500-step Flex backend smoke run; checks for NaN rewards — run with `cargo test -- --ignored`"]
fn c51_cartpole_produces_finite_rewards() {
    let _guard = flex_guard();
    let seed: u64 = 7;
    let mut env = cartpole_seeded(seed);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut agent = fresh_agent(seed);
    let episodes = train(&mut env, &mut agent, 2_500, usize::MAX, &mut rng).expect("training");
    assert!(agent.buffer_len() > 0, "buffer should have transitions");
    assert_all_finite(
        "reward",
        &TrainOutcome::from_returns(episodes.iter().map(|e| e.return_value)).rewards,
    );
    // Every loss stayed finite: no update was skipped for a non-finite one.
    assert_eq!(agent.skipped_updates(), 0, "a loss went non-finite");
}

/// `C51Agent::new` rejects a degenerate support (`lo == hi`) at
/// construction time.
#[test]
fn c51_agent_new_rejects_degenerate_support() {
    let _guard = flex_guard();
    let device = seeded_device(1);
    let config = C51TrainingConfig {
        support: Bounds::new(5.0, 5.0),
        ..C51TrainingConfig::default()
    };
    let model = c51_network(config.num_atoms, &device);
    let result = C51Agent::<_, CartPoleObservation, CartPoleAction, 2>::new(model, config, device);
    let err = result.unwrap_err();
    assert_eq!(err.field, "support");
}

// Reproducibility smoke test: two seeded back-to-back runs produce identical
// reward sequences. (Generated by `rl_reproducibility_test!`.)
rl_reproducibility_test! {
    #[ignore = "6 000-step reproducibility check (two sequential CartPole runs); run with `cargo test -- --ignored`"]
    c51_cartpole_flex_reproducibility,
    seq,
    seed = 123,
    total = 3_000,
    run = run_cartpole,
}

// `CartPole` target: after 30k steps the 100-episode moving average should
// comfortably clear 100. This is the distributional counterpart to the DQN
// integration test; the modest budget keeps CI fast while still catching
// wholesale training failures. (Generated by `rl_learning_test!`.)
rl_learning_test! {
    #[ignore = "30 000-step C51 CartPole run (several minutes on CPU); confirms avg reward ≥ 100 — run with `cargo test -- --ignored`"]
    c51_cartpole_converges,
    reaches(100.0),
    seed = 42,
    total = 30_000,
    run = run_cartpole,
}
