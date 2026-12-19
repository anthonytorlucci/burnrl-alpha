//! Real environments' frames, read back from the files: across the grid,
//! classic-control, and `Box2D` families, for what the sweep does not check,
//! which is what a part holds and how often it is logged. A grid's layout is
//! logged once while its agent moves, with its colours as labels; `Acrobot`'s
//! joint values are one series view; `BipedalWalker`'s flat ground is one row
//! for an episode with its `y` flipped once while its hull moves, its rough
//! terrain is one row per episode, and its reward-component rows (`progress`,
//! `control`, `fall`) are the snapshots'.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::Agent;
use rlevo_core::environment::Environment;
use rlevo_core::render::SceneSource;
use rlevo_environments::box2d::bipedal_walker::{
    BipedalTerrain, BipedalWalker, BipedalWalkerAction, BipedalWalkerConfig,
    BipedalWalkerObservation, METADATA_KEY_CONTROL, METADATA_KEY_FALL, METADATA_KEY_PROGRESS,
};
use rlevo_environments::classic::acrobot::{Acrobot, AcrobotConfig, BookDynamics};
use rlevo_environments::grids::{DoorKeyConfig, DoorKeyEnv, GridAction};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::sink::{Frame, RunSink};
use rlevo_harness::suite::{Suite, SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{Recorded, frame_strings, path, read, row_times, strips, trial_file};

const RUN_ID: &str = "00000000000000b2";

/// Runs `episodes` episodes of at most `steps` steps of `env`, each step
/// taking `act(step)`, and hands every frame to a sink as the harness does
/// (the reset frame shares the step value the last frame had). Returns the
/// trial's file, read back.
fn record_episodes<E: Environment + SceneSource>(
    dir: &Path,
    name: &str,
    mut env: E,
    episodes: usize,
    steps: usize,
    act: impl Fn(usize) -> E::ActionType,
) -> Recorded {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "producers".to_string(),
        vec![name.to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let key = TrialKey {
        env_idx: 0,
        trial_idx: 0,
    };
    let trial = TrialInfo::new(key, name.to_string(), 1);
    sink.on_trial_start(&trial);
    let none = BTreeMap::new();
    let mut step = 0_u64;
    for episode in 0..episodes {
        env.reset().expect("reset");
        let scene = env.scene();
        sink.on_frame(
            &trial,
            &Frame::new(
                Phase::Evaluation,
                episode,
                0,
                step,
                None,
                &none,
                Some(&scene),
            ),
        );
        for episode_step in 1..=steps {
            let snap = env.step(act(episode_step)).expect("step");
            step += 1;
            let scene = env.scene();
            sink.on_frame(
                &trial,
                &Frame::new(
                    Phase::Evaluation,
                    episode,
                    episode_step,
                    step,
                    Some(f64::from(snap.reward.0)),
                    &none,
                    Some(&scene),
                ),
            );
            if snap.status.is_done() {
                break;
            }
        }
    }
    sink.on_trial_end(&trial, &TrialSummary::new(key, name.to_string(), 1));
    sink.on_suite_end(&SuiteSummary::new("producers".to_string(), 0));
    read(&trial_file(dir, RUN_ID, "ppo", 0, name, 0))
}

/// A grid's walls are logged once while the agent turns on the spot every
/// frame, and its key carries its colour as a label.
#[test]
fn a_grids_layout_is_logged_once_and_its_colours_are_labels() {
    let dir = tempfile::tempdir().expect("a directory");
    let env = DoorKeyEnv::with_config(DoorKeyConfig::new(5, 100, 0), false).expect("ok");
    let rec = record_episodes(dir.path(), "door_key", env, 1, 8, |_| GridAction::TurnLeft);
    let root = "/env/door_key/ppo/0";
    let walls = path(&format!("{root}/tiles/wall"));
    let heading = path(&format!("{root}/agent/heading"));
    assert_eq!(
        row_times(&rec, &walls, "frame").len(),
        1,
        "walls hold still"
    );
    assert_eq!(
        row_times(&rec, &heading, "frame").len(),
        9,
        "the heading turns"
    );
    let key = path(&format!("{root}/tiles/key"));
    let labels = frame_strings(&rec, &key, rerun::Boxes2D::descriptor_labels().component);
    let colours = ["red", "green", "blue", "purple", "yellow", "grey"];
    assert!(
        labels.len() == 1 && colours.contains(&labels[0].as_str()),
        "{labels:?}"
    );
}

/// `Acrobot`'s four joint values are one series entity, a row per frame.
#[test]
fn acrobots_joint_values_are_one_series_view() {
    let dir = tempfile::tempdir().expect("a directory");
    let env = Acrobot::<BookDynamics>::with_config(AcrobotConfig::default()).expect("ok");
    let rec = record_episodes(dir.path(), "acrobot", env, 1, 5, |_| {
        DiscreteAction::from_index(2)
    });
    let joint = path("/metrics/env/joint/acrobot/ppo/0");
    let rows = rec.series(&joint, "frame");
    assert_eq!(rows.len(), 4 * 6, "four values on each of six frames");
}

/// `BipedalWalker`'s flat ground is logged once in a whole episode as the
/// line strips the scene drew (with `y` flipped once by the sink), while its
/// hull moves every frame.
#[test]
fn bipedal_walkers_ground_is_one_row_and_flips_y_while_hull_moves() {
    let dir = tempfile::tempdir().expect("a directory");
    let mut env = BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("ok");
    env.reset().expect("reset");
    let rlevo_core::render::Primitive::LineStrips { strips: drawn, .. } = env
        .scene()
        .parts()
        .find(|(n, _)| *n == "ground")
        .map(|(_, p)| p.clone())
        .expect("ground")
    else {
        panic!("ground is line strips")
    };
    assert!(
        drawn.iter().flatten().any(|p| p.y.abs() > 0.1),
        "ground has non-zero y so the y-flip check is non-vacuous"
    );

    let rec = record_episodes(dir.path(), "walker", env, 1, 60, |_| {
        BipedalWalkerAction([0.0; 4])
    });
    let ground = path("/env/walker/ppo/0/ground");
    let hull = path("/env/walker/ppo/0/hull");
    let rows = strips(&rec, &ground);
    assert_eq!(rows.len(), 1, "flat ground holds still across the episode");
    // The sink flips y once; x is unchanged and every y swaps sign.
    let read_back: Vec<Vec<[f32; 2]>> = rows[0].1.clone();
    assert_eq!(read_back.len(), drawn.len());
    for (r, d) in read_back.iter().zip(&drawn) {
        assert_eq!(r.len(), d.len());
        for (a, b) in r.iter().zip(d) {
            assert!(
                (a[0] - b.x).abs() < 1e-6 && (a[1] + b.y).abs() < 1e-6,
                "{r:?} {d:?}"
            );
        }
    }
    assert!(
        row_times(&rec, &hull, "frame").len() > 30,
        "the hull settles and falls"
    );
}

/// `BipedalWalker`'s rough terrain is logged once per episode: twice for two
/// episodes, since each reset builds a new one.
#[test]
fn bipedal_walkers_terrain_is_one_row_per_episode() {
    let dir = tempfile::tempdir().expect("a directory");
    let env = BipedalWalker::with_config(BipedalWalkerConfig {
        terrain: BipedalTerrain::Rough,
        ..BipedalWalkerConfig::default()
    })
    .expect("ok");
    let rec = record_episodes(dir.path(), "walker", env, 2, 10, |_| {
        BipedalWalkerAction([0.0; 4])
    });
    let ground = path("/env/walker/ppo/0/ground");
    assert_eq!(row_times(&rec, &ground, "frame").len(), 2);
}

/// Through the harness: `BipedalWalker`'s `progress`, `control`, and `fall`
/// reward-component rows are the values its snapshots carried, one per step
/// of the sampled episode, in order.
#[test]
fn bipedal_walkers_reward_component_rows_are_the_snapshots() {
    const ACTION: BipedalWalkerAction = BipedalWalkerAction([0.25, -0.25, 0.25, -0.25]);
    struct Constant;
    impl Agent<BipedalWalkerObservation, BipedalWalkerAction> for Constant {
        fn act(
            &mut self,
            _: &BipedalWalkerObservation,
            _: &mut dyn rand::Rng,
        ) -> BipedalWalkerAction {
            ACTION
        }
    }
    const STEPS: usize = 250;
    let dir = tempfile::tempdir().expect("a directory");
    let suite = Suite::new("walker").with_env("walker", |_seed| {
        BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("ok")
    });
    let suite = suite.with_scene(SceneSource::scene);
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).expect("a sink");
    let cfg = EvaluatorConfig {
        num_episodes: 1,
        num_trials_per_env: 1,
        max_steps: STEPS,
        train_steps: 0,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };
    let report = Evaluator::new(cfg).run_suite(&suite, |_| Constant, &mut sink);
    let run = dir.path().join(report.run_id.as_deref().expect("a run ID"));
    let rec = read(&run.join("ppo.0-walker.0.rrd"));

    let mut env = BipedalWalker::with_config(BipedalWalkerConfig::default()).expect("ok");
    env.reset().expect("reset");
    let mut expected_progress = Vec::new();
    let mut expected_control = Vec::new();
    let mut expected_fall = Vec::new();
    for _ in 0..STEPS {
        let snap = env.step(ACTION).expect("step");
        let components = &snap
            .metadata
            .as_ref()
            .expect("reward components on every step")
            .components;
        expected_progress.push(f64::from(components[METADATA_KEY_PROGRESS]));
        expected_control.push(f64::from(components[METADATA_KEY_CONTROL]));
        expected_fall.push(f64::from(components[METADATA_KEY_FALL]));
        if snap.status.is_done() {
            break;
        }
    }
    assert_ne!(expected_progress.len(), 0, "the walker took steps");
    assert!(
        expected_fall.iter().any(|&v| v < 0.0),
        "expected the constant-action walker to fall within {STEPS} steps"
    );

    for (key, expected) in [
        (METADATA_KEY_PROGRESS, expected_progress),
        (METADATA_KEY_CONTROL, expected_control),
        (METADATA_KEY_FALL, expected_fall),
    ] {
        let logged: Vec<f64> = rec
            .series(
                &path(&format!("/metrics/env/reward_component/{key}/walker/ppo/0")),
                "frame",
            )
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        assert_eq!(logged, expected, "component `{key}` mismatch");
    }
}
