//! Real PPG through the sink and its layer: end-to-end check that all nine
//! policy-phase metrics arrive on every update, all three auxiliary-phase
//! metrics arrive only on auxiliary-phase iterations, and discrete PPG records
//! no log-std bounds (#507, #509, #1185).
//!
//! One test, because it installs the process's global subscriber.

mod common;

use std::collections::BTreeSet;

use burn::tensor::Device;
use rlevo_core::fitness::UPDATE_TARGET;
use rlevo_environments::classic::cartpole::{CartPole, CartPoleConfig, CartPoleObservation};
use rlevo_environments::wrappers::TimeLimit;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_reinforcement_learning::algorithms::ppg::policies::{
    PpgCategoricalPolicyHead, PpgCategoricalPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::ppg::ppg_agent::PpgAgent;
use rlevo_reinforcement_learning::algorithms::ppg::ppg_config::PpgConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_value::{MlpValue, MlpValueConfig};
use rlevo_rerun::{RerunConfig, RerunSink, UpdateLayer};
use tracing_subscriber::Layer;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use common::{assert_views_match_data, blueprint_file, path, read, read_blueprint, trial_file};

const ROLLOUT: usize = 64;
/// Four whole rollouts (two auxiliary phases at `n_iteration = 2`) and a tail.
const TRAIN_STEPS: usize = 300;

fn agent() -> PpgAgent<PpgCategoricalPolicyHead, MlpValue, CartPoleObservation, 2> {
    let device = Device::flex();
    let policy = PpgCategoricalPolicyHeadConfig {
        obs_dim: 4,
        hidden: 16,
        num_actions: 2,
    }
    .try_init(&device)
    .expect("valid head config");
    let value = MlpValueConfig {
        obs_dim: 4,
        hidden: vec![16, 16],
    }
    .try_init(&device)
    .expect("valid value network config");
    let config = PpgConfig {
        n_iteration: 2,
        e_aux: 1,
        aux_batch_size: 32,
        ppo: PpoTrainingConfig {
            num_envs: 1,
            num_steps: ROLLOUT,
            num_minibatches: 4,
            update_epochs: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    PpgAgent::new(policy, value, config, device, TRAIN_STEPS / ROLLOUT).expect("valid config")
}

/// Real PPG trials through `RerunSink` + `UpdateLayer`: verifies full parity
/// with PPO's 9 policy-phase metrics on every update, the 3 auxiliary-phase
/// metrics on aux-phase iterations only (updates 1 and 3), absence of log-std
/// bounds for the categorical head, and blueprint consistency.
#[test]
fn ppg_updates_and_aux_phases_are_recorded_per_trial() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppg")).expect("a sink");
    tracing_subscriber::registry()
        .with(UpdateLayer::new().with_filter(filter_fn(|meta| {
            meta.target() == UPDATE_TARGET || (meta.is_span() && meta.name() == "trial")
        })))
        .init();

    let suite = Suite::new("ppg-suite").with_env("cartpole", |seed| {
        TimeLimit::new(
            CartPole::with_config(CartPoleConfig {
                seed,
                ..CartPoleConfig::default()
            })
            .expect("valid config"),
            500,
        )
    });
    let cfg = EvaluatorConfig {
        num_episodes: 1,
        train_steps: TRAIN_STEPS,
        num_trials_per_env: 2,
        max_steps: 500,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let report = Evaluator::new(cfg).run_suite(&suite, |_| agent(), &mut sink);

    assert_eq!(
        sink.unattributed_updates(),
        0,
        "every PPG update event must be attributed to a trial"
    );
    assert_eq!(report.trials.len(), 2, "two PPG trials must complete");

    let per_update = [
        "approx_kl",
        "clip_frac",
        "entropy",
        "epochs_run",
        "explained_variance",
        "learning_rate",
        "old_approx_kl",
        "policy_loss",
        "value_loss",
    ];
    let per_aux = ["aux_main_value_loss", "aux_policy_kl", "aux_value_loss"];

    let run_id = report.run_id.as_deref().expect("a run has an ID");
    let layout = read_blueprint(&blueprint_file(dir.path(), run_id, "ppg"));
    for title in [
        "rl/explained_variance",
        "rl/old_approx_kl",
        "rl/aux_main_value_loss",
    ] {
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
            &per_aux,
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
    per_aux: &[&str],
) -> Vec<(i64, f64)> {
    let rec = read(&trial_file(root, run_id, "ppg", 0, "cartpole", idx));
    let of = |name: &str| path(&format!("/metrics/rl/{name}/cartpole/ppg/{idx}"));

    for &name in per_update {
        let rows = rec.series(&of(name), "update");
        let updates: Vec<i64> = rows.iter().map(|(u, _)| *u).collect();
        assert_eq!(updates, [0, 1, 2, 3], "rl/{name} update indices");
        let steps: Vec<i64> = rec
            .series(&of(name), "step")
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(steps, [64, 128, 192, 256], "rl/{name} step indices");
        assert!(rows.iter().all(|(_, value)| value.is_finite()), "rl/{name}");
    }

    for &name in per_aux {
        let rows = rec.series(&of(name), "update");
        let updates: Vec<i64> = rows.iter().map(|(u, _)| *u).collect();
        assert_eq!(
            updates,
            [1, 3],
            "rl/{name} must appear only on auxiliary-phase iterations"
        );
        let steps: Vec<i64> = rec
            .series(&of(name), "step")
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(
            steps,
            [128, 256],
            "rl/{name} step indices must match auxiliary-phase rollouts"
        );
        assert!(rows.iter().all(|(_, value)| value.is_finite()), "rl/{name}");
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
    let mut expected: BTreeSet<String> = per_update
        .iter()
        .chain(per_aux.iter())
        .map(ToString::to_string)
        .collect();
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
        "PPG must record 9 policy metrics, 3 aux metrics, 7 counters, and no log-std bounds"
    );

    rec.series(&of("policy_loss"), "update")
}
