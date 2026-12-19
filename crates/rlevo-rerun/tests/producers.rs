//! Real environments' frames, read back from the files: one per family, for
//! what the sweep does not check, which is what a part holds and how often
//! it is logged. A grid's layout is logged once while its agent moves, with
//! its colours as labels; `Taxi`'s walls are where they block; `Acrobot`'s joint
//! values are one series view; `LunarLander`'s ground is one row for a trial
//! and its `shaping` component rows are the snapshots'; `BipedalWalker`'s
//! terrain is one row per episode.

// Covers `LunarLanderDiscrete` and `Taxi` (deprecated in 0.7.0) until
// `BipedalWalker` replaces the Box2D producer checks on removal in 0.8.0.
#![allow(deprecated)]

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::Agent;
use rlevo_core::environment::Environment;
use rlevo_core::render::SceneSource;
use rlevo_environments::box2d::bipedal_walker::{
    BipedalTerrain, BipedalWalker, BipedalWalkerAction, BipedalWalkerConfig,
};
use rlevo_environments::box2d::lunar_lander::{
    LunarLanderConfig, LunarLanderDiscrete, LunarLanderDiscreteAction, LunarLanderObservation,
    METADATA_KEY_SHAPING,
};
use rlevo_environments::classic::acrobot::{Acrobot, AcrobotConfig, BookDynamics};
use rlevo_environments::grids::{DoorKeyConfig, DoorKeyEnv, GridAction};
use rlevo_environments::toy_text::taxi::Taxi;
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

/// `Taxi`'s walls are read back as the line strips the scene drew.
#[test]
fn taxis_walls_are_read_back_where_they_block() {
    let dir = tempfile::tempdir().expect("a directory");
    let mut env = Taxi::default();
    env.reset().expect("reset");
    let rlevo_core::render::Primitive::LineStrips { strips: drawn, .. } = env
        .scene()
        .parts()
        .find(|(n, _)| *n == "walls")
        .map(|(_, p)| p.clone())
        .expect("walls")
    else {
        panic!("walls are line strips")
    };
    let rec = record_episodes(dir.path(), "taxi", env, 1, 1, |_| {
        DiscreteAction::from_index(0)
    });
    let rows = strips(&rec, &path("/env/taxi/ppo/0/walls"));
    assert_eq!(rows.len(), 1, "the walls hold still");
    // The sink flips y once; the walls are vertical, so x is unchanged and
    // each strip's two ends swap sign in y.
    let read: Vec<Vec<[f32; 2]>> = rows[0].1.clone();
    assert_eq!(read.len(), drawn.len());
    for (r, d) in read.iter().zip(&drawn) {
        assert_eq!(r.len(), 2);
        for (a, b) in r.iter().zip(d) {
            assert!(
                (a[0] - b.x).abs() < 1e-6 && (a[1] + b.y).abs() < 1e-6,
                "{r:?} {d:?}"
            );
        }
    }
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

/// `LunarLander`'s ground is logged once in a whole episode.
#[test]
fn lunar_landers_ground_is_one_row() {
    let dir = tempfile::tempdir().expect("a directory");
    let env = LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
    let rec = record_episodes(dir.path(), "lander", env, 1, 60, |_| {
        LunarLanderDiscreteAction::DoNothing
    });
    let ground = path("/env/lander/ppo/0/ground");
    let hull = path("/env/lander/ppo/0/hull");
    assert_eq!(row_times(&rec, &ground, "frame").len(), 1);
    assert!(row_times(&rec, &hull, "frame").len() > 30, "the hull falls");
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

/// Through the harness: `LunarLander`'s `shaping` component rows are the
/// values its snapshots carried, one per step of the sampled episode, in
/// order.
#[test]
fn lunar_landers_shaping_rows_are_the_snapshots() {
    struct Idle;
    impl Agent<LunarLanderObservation, LunarLanderDiscreteAction> for Idle {
        fn act(
            &mut self,
            _: &LunarLanderObservation,
            _: &mut dyn rand::Rng,
        ) -> LunarLanderDiscreteAction {
            LunarLanderDiscreteAction::DoNothing
        }
    }
    const STEPS: usize = 40;
    let dir = tempfile::tempdir().expect("a directory");
    let suite = Suite::new("lander").with_env("lander", |_seed| {
        LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok")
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
    let report = Evaluator::new(cfg).run_suite(&suite, |_| Idle, &mut sink);
    let run = dir.path().join(report.run_id.as_deref().expect("a run ID"));
    let rec = read(&run.join("ppo.0-lander.0.rrd"));
    let logged: Vec<f64> = rec
        .series(
            &path("/metrics/env/reward_component/shaping/lander/ppo/0"),
            "frame",
        )
        .into_iter()
        .map(|(_, v)| v)
        .collect();

    let mut env = LunarLanderDiscrete::with_config(LunarLanderConfig::default()).expect("ok");
    env.reset().expect("reset");
    let mut expected = Vec::new();
    for _ in 0..STEPS {
        let snap = env
            .step(LunarLanderDiscreteAction::DoNothing)
            .expect("step");
        let shaping = snap
            .metadata
            .as_ref()
            .and_then(|m| m.components.get(METADATA_KEY_SHAPING).copied())
            .expect("a shaping value on every step");
        expected.push(f64::from(shaping));
        if snap.status.is_done() {
            break;
        }
    }
    assert_ne!(expected.len(), 0, "the lander took steps");
    assert_eq!(logged, expected);
}
