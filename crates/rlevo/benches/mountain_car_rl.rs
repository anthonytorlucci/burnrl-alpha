//! Random baseline vs. DQN / C51 / QR-DQN / PPG on [`MountainCar`] — quality
//! summary + throughput.
//!
//! A uniformly random policy essentially never escapes the valley; it is the
//! floor every learned policy must clear. This bench trains four agents
//! sequentially and:
//!
//! 1. **Quality comparison** — prints mean episode return and goal-reach
//!    (termination) rate for the random policy vs. each trained policy.
//! 2. **Throughput** — a Criterion group timing per-step rollout cost of the
//!    random policy vs. each trained policy's greedy inference.
//!
//! `MountainCar`'s reward is `-1` per step with no shaping, which makes it a
//! notoriously hard exploration problem: a learned policy must build momentum
//! to escape the valley before it ever sees the goal. The value-based agents
//! need a generous step budget to find the goal at all; on-policy PPG, lacking
//! a replay buffer, typically fails to discover the goal within this budget and
//! scores near the random floor. Episodes are capped at 200 steps (the
//! Gymnasium default) via [`TimeLimit`]. Every agent's network is one of the
//! RL crate's defaults.
//!
//! # Run with
//!
//! ```bash
//! # Quality summary + Criterion timing
//! cargo bench -p rlevo --bench mountain_car_rl
//!
//! # Quality summary only (skip Criterion timing)
//! cargo bench -p rlevo --bench mountain_car_rl -- --test
//! ```

// Exercises `MountainCar` (deprecated in 0.7.0, planned for removal in 0.8.0).
#![allow(deprecated)]

use burn::tensor::Device;
use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput};

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;

use rlevo::harness::evaluator::train;
use rlevo_core::action::DiscreteAction;
use rlevo_core::bounds::Bounds;
use rlevo_core::environment::Environment;

use rlevo_environments::classic::{
    MountainCar, MountainCarAction, MountainCarConfig, MountainCarObservation,
};
use rlevo_environments::wrappers::TimeLimit;

use rlevo_reinforcement_learning::algorithms::c51::c51_agent::C51Agent;
use rlevo_reinforcement_learning::algorithms::c51::c51_config::C51TrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::DqnAgent;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{
    MlpDistributionalQ, MlpDistributionalQConfig, MlpQNetwork, MlpQNetworkConfig,
};
use rlevo_reinforcement_learning::algorithms::ppg::policies::{
    PpgCategoricalPolicyHead, PpgCategoricalPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::ppg::ppg_agent::PpgAgent;
use rlevo_reinforcement_learning::algorithms::ppg::ppg_config::PpgConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_value::{MlpValue, MlpValueConfig};
use rlevo_reinforcement_learning::algorithms::qrdqn::qrdqn_agent::QrDqnAgent;
use rlevo_reinforcement_learning::algorithms::qrdqn::qrdqn_config::QrDqnTrainingConfig;
use rlevo_reinforcement_learning::target::TargetUpdate;

/// Fixed seed for backend weight init, host RNG, and eval sampling.
const SEED: u64 = 2026;
/// Observation width: `[position, velocity]`.
const OBS_FEATURES: usize = 2;
const ACTIONS: usize = MountainCarAction::ACTION_COUNT;
const HIDDEN: usize = 128;
/// Per-episode step cap (Gymnasium default).
const TIME_LIMIT: usize = 200;
const TRAIN_TIMESTEPS: usize = 120_000;
const EVAL_EPISODES: usize = 100;
const NUM_ATOMS: usize = 51;
const NUM_QUANTILES: usize = 200;
/// Return support for the distributional (C51) critic. `MountainCar` pays `-1`
/// per step over a 200-step cap, so returns live in roughly `[-200, 0]`.
const V_MIN: f32 = -200.0;
const V_MAX: f32 = 0.0;

type Env = TimeLimit<MountainCar>;

type DqnMountainCarAgent = DqnAgent<MlpQNetwork, MountainCarObservation, MountainCarAction, 2>;
type C51MountainCarAgent =
    C51Agent<MlpDistributionalQ, MountainCarObservation, MountainCarAction, 2>;
type QrDqnMountainCarAgent =
    QrDqnAgent<MlpDistributionalQ, MountainCarObservation, MountainCarAction, 2>;
type PpgMountainCarAgent = PpgAgent<PpgCategoricalPolicyHead, MlpValue, MountainCarObservation, 2>;

// ---------------------------------------------------------------------------
// Environment factory
// ---------------------------------------------------------------------------

fn make_env() -> Env {
    TimeLimit::new(
        MountainCar::with_config(MountainCarConfig {
            seed: SEED,
            ..MountainCarConfig::default()
        })
        .expect("valid config"),
        TIME_LIMIT,
    )
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

fn train_dqn_agent() -> DqnMountainCarAgent {
    let device = Device::flex();
    device.seed(SEED);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut env = make_env();
    let config = DqnTrainingConfig {
        batch_size: 128,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.005, 1),
        learning_rate: 1e-3,
        epsilon_start: 1.0,
        epsilon_end: 0.05,
        epsilon_decay: 0.9999,
        learning_starts: 1_000,
        train_frequency: 4,
        replay_buffer_capacity: 100_000,
        double_q: true,
        ..Default::default()
    };
    let model = MlpQNetworkConfig {
        obs_dim: OBS_FEATURES,
        hidden: vec![HIDDEN, HIDDEN],
        num_actions: ACTIONS,
    }
    .try_init(&device)
    .expect("valid Q-network config");
    let mut agent: DqnMountainCarAgent =
        DqnAgent::new(model, config, device).expect("valid config");
    train(&mut env, &mut agent, TRAIN_TIMESTEPS, usize::MAX, &mut rng).expect("dqn training");
    agent
}

fn train_c51_agent() -> C51MountainCarAgent {
    let device = Device::flex();
    device.seed(SEED);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut env = make_env();
    let config = C51TrainingConfig {
        batch_size: 128,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.005, 1),
        learning_rate: 1e-3,
        epsilon_start: 1.0,
        epsilon_end: 0.05,
        epsilon_decay: 0.9999,
        learning_starts: 1_000,
        train_frequency: 4,
        replay_buffer_capacity: 100_000,
        num_atoms: NUM_ATOMS,
        support: Bounds::new(V_MIN, V_MAX),
        ..Default::default()
    };
    let model = MlpDistributionalQConfig {
        obs_dim: OBS_FEATURES,
        hidden: vec![HIDDEN, HIDDEN],
        num_actions: ACTIONS,
        num_atoms: NUM_ATOMS,
    }
    .try_init(&device)
    .expect("valid C51 network config");
    let mut agent: C51MountainCarAgent =
        C51Agent::new(model, config, device).expect("valid config");
    train(&mut env, &mut agent, TRAIN_TIMESTEPS, usize::MAX, &mut rng).expect("c51 training");
    agent
}

fn train_qrdqn_agent() -> QrDqnMountainCarAgent {
    let device = Device::flex();
    device.seed(SEED);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut env = make_env();
    let config = QrDqnTrainingConfig {
        batch_size: 128,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.005, 1),
        learning_rate: 1e-3,
        epsilon_start: 1.0,
        epsilon_end: 0.05,
        epsilon_decay: 0.9999,
        learning_starts: 1_000,
        train_frequency: 4,
        replay_buffer_capacity: 100_000,
        num_quantiles: NUM_QUANTILES,
        kappa: 1.0,
        ..Default::default()
    };
    let model = MlpDistributionalQConfig {
        obs_dim: OBS_FEATURES,
        hidden: vec![HIDDEN, HIDDEN],
        num_actions: ACTIONS,
        num_atoms: NUM_QUANTILES,
    }
    .try_init(&device)
    .expect("valid QR-DQN network config");
    let mut agent: QrDqnMountainCarAgent =
        QrDqnAgent::new(model, config, device).expect("valid config");
    train(&mut env, &mut agent, TRAIN_TIMESTEPS, usize::MAX, &mut rng).expect("qrdqn training");
    agent
}

fn train_ppg_agent() -> PpgMountainCarAgent {
    let device = Device::flex();
    device.seed(SEED);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut env = make_env();
    let policy: PpgCategoricalPolicyHead = PpgCategoricalPolicyHeadConfig {
        obs_dim: OBS_FEATURES,
        hidden: HIDDEN,
        num_actions: ACTIONS,
    }
    .try_init(&device)
    .expect("valid head config");
    let value = MlpValueConfig {
        obs_dim: OBS_FEATURES,
        hidden: vec![HIDDEN, HIDDEN],
    }
    .try_init(&device)
    .expect("valid value network config");
    let config = PpgConfig {
        ppo: PpoTrainingConfig {
            num_envs: 1,
            num_steps: 128,
            num_minibatches: 4,
            update_epochs: 4,
            learning_rate: 2.5e-4,
            clip_coef: 0.2,
            entropy_coef: 0.01,
            value_coef: 0.5,
            gamma: 0.99,
            gae_lambda: 0.95,
            ..Default::default()
        },
        n_iteration: 32,
        e_aux: 6,
        beta_clone: 1.0,
        ..Default::default()
    };
    let total_iterations = TRAIN_TIMESTEPS / config.batch_size().max(1);
    let mut agent: PpgMountainCarAgent =
        PpgAgent::new(policy, value, config, device, total_iterations).expect("valid config");
    train(&mut env, &mut agent, TRAIN_TIMESTEPS, usize::MAX, &mut rng).expect("ppg training");
    agent
}

// ---------------------------------------------------------------------------
// Evaluation helpers
// ---------------------------------------------------------------------------

/// Runs one capped episode under `next_action`. Returns the episode return
/// (sum of rewards) and whether it ended on the goal (termination, not the
/// time-limit truncation).
fn roll_out(
    env: &mut Env,
    mut next_action: impl FnMut(&MountainCarObservation) -> MountainCarAction,
) -> (f32, bool) {
    let mut snap = env.reset().expect("reset");
    let mut ret = 0.0_f32;
    loop {
        let action = next_action(&snap.observation);
        snap = env.step(action).expect("step");
        ret += f32::from(snap.reward);
        if snap.status.is_done() {
            return (ret, snap.status.is_terminated());
        }
    }
}

/// Estimates `(mean_return, goal_rate)` over `EVAL_EPISODES` episodes.
#[allow(clippy::cast_precision_loss)]
fn evaluate(
    mut next_action: impl FnMut(&MountainCarObservation) -> MountainCarAction,
) -> (f32, f32) {
    let mut env = make_env();
    let (mut total, mut goals) = (0.0_f32, 0_usize);
    for _ in 0..EVAL_EPISODES {
        let (r, reached) = roll_out(&mut env, &mut next_action);
        total += r;
        goals += usize::from(reached);
    }
    let n = EVAL_EPISODES as f32;
    (total / n, goals as f32 / n)
}

/// Drives `steps` of a `next_action`-chosen rollout, resetting on episode end.
fn rollout_steps(
    steps: usize,
    mut next_action: impl FnMut(&MountainCarObservation) -> MountainCarAction,
) {
    let mut env = make_env();
    let mut snap = env.reset().expect("reset");
    for _ in 0..steps {
        let action = next_action(&snap.observation);
        snap = env.step(action).expect("step");
        if snap.status.is_done() {
            snap = env.reset().expect("reset");
        }
    }
}

// ---------------------------------------------------------------------------
// Quality comparison
// ---------------------------------------------------------------------------

/// Converts the first element of a PPG greedy-action row (a one-element `f32`
/// slice holding the argmax index as a float) into a [`MountainCarAction`].
///
/// `act_greedy_env_row_with` returns action indices as `f32` values in a row
/// slice; casting to `usize` here is safe because the value is always a
/// non-negative integer in `[0, ACTIONS)`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn action_from_row(row: &[f32]) -> MountainCarAction {
    MountainCarAction::from_index(row[0] as usize)
}

fn print_quality_comparison(
    dqn: &DqnMountainCarAgent,
    c51: &C51MountainCarAgent,
    qrdqn: &QrDqnMountainCarAgent,
    ppg: &PpgMountainCarAgent,
) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let (rand_ret, rand_goal) =
        evaluate(|_| MountainCarAction::from_index(rng.random_range(0..ACTIONS)));

    // Evaluation uses each agent's greedy policy: `act` is `$\epsilon$`-greedy and floors at
    // `epsilon_end`, so it injects exploration noise that hurts the goal rate even for a
    // well-trained policy. The value-based agents run inference on a once-snapshotted inner
    // (non-autodiff) network — far cheaper than rebuilding an autodiff graph every step.
    let dqn_infer = dqn.inference_net();
    let (dqn_ret, dqn_goal) = evaluate(|obs| dqn.act_greedy_with(&dqn_infer, obs));

    let c51_infer = c51.inference_net();
    let c51_support = c51.inference_support();
    let (c51_ret, c51_goal) = evaluate(|obs| c51.act_greedy_with(&c51_infer, &c51_support, obs));

    let qrdqn_infer = qrdqn.inference_net();
    let (qrdqn_ret, qrdqn_goal) = evaluate(|obs| qrdqn.act_greedy_with(&qrdqn_infer, obs));

    let ppg_infer = ppg.inference_net();
    let (ppg_ret, ppg_goal) =
        evaluate(|obs| action_from_row(&ppg.act_greedy_env_row_with(&ppg_infer, obs)));

    println!();
    println!(
        "MountainCar policy quality | time_limit={TIME_LIMIT} episodes={EVAL_EPISODES} train_steps={TRAIN_TIMESTEPS}"
    );
    println!("  policy        mean_return   goal_rate");
    println!("  random        {rand_ret:>11.2}   {rand_goal:>9.2}");
    println!("  dqn           {dqn_ret:>11.2}   {dqn_goal:>9.2}");
    println!("  c51           {c51_ret:>11.2}   {c51_goal:>9.2}");
    println!("  qrdqn         {qrdqn_ret:>11.2}   {qrdqn_goal:>9.2}");
    println!("  ppg           {ppg_ret:>11.2}   {ppg_goal:>9.2}");
    println!();
}

// ---------------------------------------------------------------------------
// Criterion throughput
// ---------------------------------------------------------------------------

fn bench_policies(
    c: &mut Criterion,
    dqn: &DqnMountainCarAgent,
    c51: &C51MountainCarAgent,
    qrdqn: &QrDqnMountainCarAgent,
    ppg: &PpgMountainCarAgent,
) {
    // Snapshot each net onto the plain (non-autodiff) device once; per-step
    // inference then skips autodiff-graph construction entirely, which is the
    // dominant cost at batch size 1.
    let dqn_infer = dqn.inference_net();
    let c51_infer = c51.inference_net();
    let c51_support = c51.inference_support();
    let qrdqn_infer = qrdqn.inference_net();
    let ppg_infer = ppg.inference_net();

    let mut group = c.benchmark_group("mountain_car_policy_rollout");
    // Per-step throughput is independent of rollout length (the rollout is
    // linear and `Throughput::Elements` normalises per step), so a single size
    // captures the same signal a 1k/4k/16k sweep did. Ten samples keep a
    // usable confidence interval without multi-second-per-iteration runs.
    group.sample_size(10);
    let steps = 4_000_usize;
    group.throughput(Throughput::Elements(steps as u64));

    group.bench_with_input(BenchmarkId::new("random", steps), &steps, |b, &steps| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(SEED);
            rollout_steps(black_box(steps), |_| {
                MountainCarAction::from_index(rng.random_range(0..ACTIONS))
            });
        });
    });

    // Learned policies time their greedy (evaluation) inference path on the
    // plain device, matching how the quality comparison rolls them out.
    group.bench_with_input(BenchmarkId::new("dqn", steps), &steps, |b, &steps| {
        b.iter(|| {
            rollout_steps(black_box(steps), |obs| dqn.act_greedy_with(&dqn_infer, obs));
        });
    });

    group.bench_with_input(BenchmarkId::new("c51", steps), &steps, |b, &steps| {
        b.iter(|| {
            rollout_steps(black_box(steps), |obs| {
                c51.act_greedy_with(&c51_infer, &c51_support, obs)
            });
        });
    });

    group.bench_with_input(BenchmarkId::new("qrdqn", steps), &steps, |b, &steps| {
        b.iter(|| {
            rollout_steps(black_box(steps), |obs| {
                qrdqn.act_greedy_with(&qrdqn_infer, obs)
            });
        });
    });

    group.bench_with_input(BenchmarkId::new("ppg", steps), &steps, |b, &steps| {
        b.iter(|| {
            rollout_steps(black_box(steps), |obs| {
                action_from_row(&ppg.act_greedy_env_row_with(&ppg_infer, obs))
            });
        });
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    // Reproducibility has two requirements, both handled here + in each trainer:
    //
    // 1. Seed the backend RNG (`<Backend_>::seed` in every `train_*_agent`). The
    //    `StdRng` we thread through training only drives action sampling/replay;
    //    network weight init (`LinearConfig::init`) draws from the *backend* RNG,
    //    which is seeded from entropy unless we set it. This is the dominant
    //    source of run-to-run policy divergence.
    // 2. Pin the global rayon pool to one thread (below). Flex parallelises
    //    matmul through `gemm`'s rayon feature, and parallel float accumulation
    //    is non-associative, so multi-threaded training still drifts bitwise even
    //    with a seeded init. Single-threaded gemm fixes the reduction order.
    //    `.ok()` because the pool may already be initialised (e.g. under `--test`).
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .ok();

    let dqn = train_dqn_agent();
    let c51 = train_c51_agent();
    let qrdqn = train_qrdqn_agent();
    let ppg = train_ppg_agent();

    print_quality_comparison(&dqn, &c51, &qrdqn, &ppg);

    let mut criterion = Criterion::default().configure_from_args();
    bench_policies(&mut criterion, &dqn, &c51, &qrdqn, &ppg);
    criterion.final_summary();
}
