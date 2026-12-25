//! Real Gaussian PPO through the sink and its layer: proves `rl/min_log_std`
//! and `rl/max_log_std` reach recorded `.rrd` files beside the rest of PPO's
//! update metrics (#1185).
//!
//! One test, because it installs the process's global subscriber.

mod common;

use std::collections::BTreeSet;

use burn::tensor::Device;
use rlevo_core::bounds::Bounds;
use rlevo_core::fitness::UPDATE_TARGET;
use rlevo_environments::classic::pendulum::{Pendulum, PendulumConfig, PendulumObservation};
use rlevo_environments::wrappers::TimeLimit;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_reinforcement_learning::algorithms::ppo::policies::{
    TanhGaussianPolicyHead, TanhGaussianPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::ppo::ppo_agent::PpoAgent;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_value::{MlpValue, MlpValueConfig};
use rlevo_rerun::{RerunConfig, RerunSink, UpdateLayer};
use tracing_subscriber::Layer;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use common::{assert_views_match_data, blueprint_file, path, read, read_blueprint, trial_file};

const ROLLOUT: usize = 64;
/// Four whole rollouts and a tail that never fills a fifth.
const TRAIN_STEPS: usize = 300;
const LOG_STD_MIN: f32 = -20.0;
const LOG_STD_MAX: f32 = 2.0;

fn agent() -> PpoAgent<TanhGaussianPolicyHead, MlpValue, PendulumObservation, 2> {
    let device = Device::flex();
    let policy = TanhGaussianPolicyHeadConfig {
        obs_dim: 3,
        hidden: 16,
        action_dim: 1,
        log_std_init: 0.0,
        log_std: Bounds::new(LOG_STD_MIN, LOG_STD_MAX),
        action_scale: 2.0,
    }
    .try_init(&device)
    .expect("valid head config");
    let value = MlpValueConfig {
        obs_dim: 3,
        hidden: vec![16, 16],
    }
    .try_init(&device)
    .expect("valid value network config");
    let config = PpoTrainingConfig {
        num_envs: 1,
        num_steps: ROLLOUT,
        num_minibatches: 4,
        update_epochs: 2,
        ..Default::default()
    };
    PpoAgent::new(policy, value, config, device, TRAIN_STEPS / ROLLOUT).expect("valid config")
}

/// Gaussian-head counterpart to `ppo.rs` (#1185): two Pendulum PPO trials on
/// two threads. Every trial file carries `rl/min_log_std` and `rl/max_log_std`
/// on the exact `update` and `step` indices as `rl/policy_loss`, finite,
/// inside the head's configured `log_std` bounds, and with `min <= max` row by
/// row.
#[test]
fn ppo_gaussian_log_std_bounds_are_recorded_per_trial() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo-gaussian")).expect("a sink");
    tracing_subscriber::registry()
        .with(UpdateLayer::new().with_filter(filter_fn(|meta| {
            meta.target() == UPDATE_TARGET || (meta.is_span() && meta.name() == "trial")
        })))
        .init();

    let suite = Suite::new("ppo-gaussian-suite").with_env("pendulum", |seed| {
        TimeLimit::new(
            Pendulum::with_config(PendulumConfig {
                seed,
                ..PendulumConfig::default()
            })
            .expect("valid config"),
            200,
        )
    });
    let cfg = EvaluatorConfig {
        num_episodes: 1,
        train_steps: TRAIN_STEPS,
        num_trials_per_env: 2,
        max_steps: 200,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let report = Evaluator::new(cfg).run_suite(&suite, |_| agent(), &mut sink);

    assert_eq!(
        sink.unattributed_updates(),
        0,
        "every update event must be attributed to a trial"
    );
    assert_eq!(report.trials.len(), 2, "two Pendulum trials must complete");

    let per_update = [
        "approx_kl",
        "clip_frac",
        "entropy",
        "epochs_run",
        "explained_variance",
        "learning_rate",
        "max_log_std",
        "min_log_std",
        "old_approx_kl",
        "policy_loss",
        "value_loss",
    ];
    let run_id = report.run_id.as_deref().expect("a run has an ID");
    let layout = read_blueprint(&blueprint_file(dir.path(), run_id, "ppo-gaussian"));
    for title in ["rl/min_log_std", "rl/max_log_std"] {
        assert_eq!(
            layout.titled(title).len(),
            1,
            "blueprint must contain a view for {title}: {layout:#?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(run_id));

    let mut losses = Vec::new();
    for trial in &report.trials {
        assert!(!trial.errored, "{:?}", trial.error_message);
        losses.push(assert_trial_recording(
            dir.path(),
            run_id,
            trial.key.trial_idx,
            &per_update,
        ));
    }
    assert_ne!(
        losses[0], losses[1],
        "two trials of two seeds do not share a loss curve"
    );
}

fn assert_trial_recording(
    root: &std::path::Path,
    run_id: &str,
    idx: usize,
    per_update: &[&str],
) -> Vec<(i64, f64)> {
    let rec = read(&trial_file(
        root,
        run_id,
        "ppo-gaussian",
        0,
        "pendulum",
        idx,
    ));
    let of = |name: &str| path(&format!("/metrics/rl/{name}/pendulum/ppo-gaussian/{idx}"));

    let policy_updates: Vec<i64> = rec
        .series(&of("policy_loss"), "update")
        .into_iter()
        .map(|(u, _)| u)
        .collect();
    let policy_steps: Vec<i64> = rec
        .series(&of("policy_loss"), "step")
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    assert_eq!(policy_updates, [0, 1, 2, 3], "four updates on update axis");
    assert_eq!(
        policy_steps,
        [64, 128, 192, 256],
        "four updates at rollout boundaries"
    );

    for &name in per_update {
        let rows = rec.series(&of(name), "update");
        let updates: Vec<i64> = rows.iter().map(|(u, _)| *u).collect();
        assert_eq!(updates, policy_updates, "rl/{name} update indices");
        let steps: Vec<i64> = rec
            .series(&of(name), "step")
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(steps, policy_steps, "rl/{name} step indices");
        assert!(rows.iter().all(|(_, value)| value.is_finite()), "rl/{name}");
    }

    let mins = rec.series(&of("min_log_std"), "update");
    let maxs = rec.series(&of("max_log_std"), "update");
    let low = f64::from(LOG_STD_MIN);
    let high = f64::from(LOG_STD_MAX);
    for ((u_min, min_v), (u_max, max_v)) in mins.iter().zip(&maxs) {
        assert_eq!(u_min, u_max, "min/max log_std must share update index");
        assert!(
            min_v.is_finite() && (low..=high).contains(min_v),
            "rl/min_log_std={min_v} outside [{low}, {high}] at update {u_min}"
        );
        assert!(
            max_v.is_finite() && (low..=high).contains(max_v),
            "rl/max_log_std={max_v} outside [{low}, {high}] at update {u_max}"
        );
        assert!(
            min_v <= max_v,
            "rl/min_log_std ({min_v}) > rl/max_log_std ({max_v}) at update {u_min}"
        );
    }

    let iterations = rec.series(&of("iterations"), "step");
    assert_eq!(
        iterations.last().map(|(_, count)| *count),
        Some(4.0),
        "iteration counter must match four recorded updates"
    );

    let prefix = "/metrics/rl/";
    let recorded: BTreeSet<String> = rec
        .entities()
        .iter()
        .filter_map(|entity| entity.strip_prefix(prefix))
        .filter_map(|rest| rest.split('/').next())
        .map(str::to_string)
        .collect();
    let mut expected: BTreeSet<String> = per_update.iter().map(ToString::to_string).collect();
    expected.extend(
        [
            "env_steps",
            "iterations",
            "skipped_updates",
            "dropped_transitions",
            "dropped_observations",
            "discarded_rollouts",
            "degenerate_action_selections",
        ]
        .map(String::from),
    );
    assert_eq!(
        recorded, expected,
        "Gaussian PPO must record all 11 update metrics (including log_std bounds) and 7 counters"
    );

    rec.series(&of("policy_loss"), "update")
}
