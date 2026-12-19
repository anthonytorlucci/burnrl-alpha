//! Every environment that draws, drawn and logged: each is built, reset,
//! stepped once, and both frames go through the sink, whose file must hold
//! every part the scene named, where the sink puts it. A second test counts
//! the `SceneSource` impls in `rlevo-environments`' source against this list,
//! so an environment that starts drawing cannot be left out of it.

// Sweeps every `SceneSource` in `rlevo-environments`, including environments
// deprecated in 0.7.0 until their removal in 0.8.0.
#![allow(deprecated)]

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use rlevo_core::action::{ContinuousAction, DiscreteAction};
use rlevo_core::environment::Environment;
use rlevo_core::render::{Primitive, SceneSource};
use rlevo_harness::sink::{Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use rlevo_environments::box2d::bipedal_walker::BipedalWalker;
use rlevo_environments::box2d::car_racing::CarRacing;
use rlevo_environments::box2d::lunar_lander::{LunarLanderContinuous, LunarLanderDiscrete};
use rlevo_environments::classic::acrobot::{Acrobot, AcrobotConfig, BookDynamics};
use rlevo_environments::classic::bandit::{
    AdversarialBandit, ContextualBandit, KArmedBandit, KArmedBanditConfig, NonStationaryBandit,
};
use rlevo_environments::classic::cartpole::CartPole;
use rlevo_environments::classic::mountain_car::MountainCar;
use rlevo_environments::classic::mountain_car_continuous::MountainCarContinuous;
use rlevo_environments::classic::pendulum::Pendulum;
use rlevo_environments::classic::santa_fe_ant::SantaFeAnt;
use rlevo_environments::grids::{
    CrossingConfig, CrossingEnv, DistShiftEnv, DoorKeyEnv, DynamicObstaclesConfig,
    DynamicObstaclesEnv, EmptyEnv, FourRoomsConfig, FourRoomsEnv, GoToDoorConfig, GoToDoorEnv,
    LavaGapEnv, MemoryConfig, MemoryEnv, MultiRoomEnv, UnlockEnv, UnlockPickupConfig,
    UnlockPickupEnv,
};
use rlevo_environments::locomotion::inverted_pendulum::InvertedPendulum;
use rlevo_environments::toy_text::blackjack::Blackjack;
use rlevo_environments::toy_text::cliff_walking::CliffWalking;
use rlevo_environments::toy_text::frozen_lake::{FrozenLake, FrozenLakeConfig};
use rlevo_environments::toy_text::taxi::Taxi;
use rlevo_environments::wrappers::TimeLimit;

use common::{path, read, trial_file};

const RUN_ID: &str = "00000000000000a1";

/// Action index 0, valid for every discrete action.
fn first<A: DiscreteAction>() -> A {
    A::from_index(0)
}

/// Every component zero, valid for every continuous action here.
fn zeros<A: ContinuousAction>() -> A {
    A::from_slice(&vec![0.0; A::COMPONENTS])
}

/// Whether a part has nothing to draw, which the sink may not log.
fn is_empty(part: &Primitive) -> bool {
    match part {
        Primitive::Points { positions, .. } => positions.is_empty(),
        Primitive::LineStrips { strips, .. } => strips.is_empty(),
        Primitive::Boxes { boxes, .. } => boxes.is_empty(),
        Primitive::Scalar { values, .. } => values.is_empty(),
        _ => false,
    }
}

/// Resets `env`, draws it, steps it with `action`, draws it again, sends
/// both frames through a sink as trial 0 of an environment named `name`, and
/// checks the file holds every non-empty part of the second scene at its
/// path. Returns the environment type's name, as the source spells it.
fn sweep<E: Environment + SceneSource>(
    dir: &Path,
    name: &str,
    mut env: E,
    action: E::ActionType,
) -> String {
    env.reset().unwrap_or_else(|e| panic!("{name}: reset: {e}"));
    let first_scene = env.scene();
    let snap = env
        .step(action)
        .unwrap_or_else(|e| panic!("{name}: step: {e}"));
    let scene = env.scene();
    assert!(!first_scene.is_empty(), "{name}: the reset frame draws");
    assert!(!scene.is_empty(), "{name}: the stepped frame draws");

    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "sweep".to_string(),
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
    let reward = f64::from(snap.reward.0);
    for (step, frame_scene, reward) in [(0, &first_scene, None), (1, &scene, Some(reward))] {
        sink.on_frame(
            &trial,
            &Frame::new(
                Phase::Evaluation,
                0,
                usize::try_from(step).expect("small"),
                step,
                reward,
                &none,
                Some(frame_scene),
            ),
        );
    }
    sink.on_trial_end(&trial, &TrialSummary::new(key, name.to_string(), 1));
    sink.on_suite_end(&SuiteSummary::new("sweep".to_string(), 0));

    let recorded = read(&trial_file(dir, RUN_ID, "ppo", 0, name, 0));
    let entities = recorded.entities();
    for (part, primitive) in scene.parts().filter(|(_, p)| !is_empty(p)) {
        let entity = match primitive {
            Primitive::Scalar { .. } => format!("/metrics/env/{part}/{name}/ppo/0"),
            _ => format!("/env/{name}/ppo/0/{part}"),
        };
        assert!(
            entities.contains(&path(&entity).to_string()),
            "{name}: {entity} not in {entities:?}"
        );
    }
    short_type_name::<E>()
}

/// A type's name as its `impl` spells it: the last path segment, without
/// generic arguments (`TimeLimit`, `KArmedBandit`).
fn short_type_name<T>() -> String {
    let full = std::any::type_name::<T>();
    let base = full.split('<').next().unwrap_or(full);
    base.rsplit("::").next().unwrap_or(base).to_string()
}

/// Sweeps one implementor in its own directory, keeping its type's name.
fn go(dir: &Path, swept: &mut Vec<String>, name: &str, run: &dyn Fn(&Path, &str) -> String) {
    let sub = dir.join(name);
    std::fs::create_dir_all(&sub).expect("a directory");
    swept.push(run(&sub, name));
}

fn classic(dir: &Path, swept: &mut Vec<String>) {
    // Classic control and the bandits.
    go(dir, swept, "cartpole", &|d, n| {
        sweep(d, n, CartPole::default(), first())
    });
    go(dir, swept, "mountain_car", &|d, n| {
        sweep(d, n, MountainCar::default(), first())
    });
    go(dir, swept, "mountain_car_continuous", &|d, n| {
        sweep(d, n, MountainCarContinuous::default(), zeros())
    });
    go(dir, swept, "pendulum", &|d, n| {
        sweep(d, n, Pendulum::default(), zeros())
    });
    go(dir, swept, "acrobot", &|d, n| {
        let env = Acrobot::<BookDynamics>::with_config(AcrobotConfig::default()).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "k_armed", &|d, n| {
        let env = KArmedBandit::<4>::with_config(KArmedBanditConfig::default()).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "non_stationary", &|d, n| {
        sweep(d, n, NonStationaryBandit::<4>::with_seed(1), first())
    });
    go(dir, swept, "contextual", &|d, n| {
        sweep(d, n, ContextualBandit::<3, 4>::with_seed(1), first())
    });
    go(dir, swept, "adversarial", &|d, n| {
        sweep(d, n, AdversarialBandit::<4>::with_seed(1), first())
    });
    go(dir, swept, "santa_fe_ant", &|d, n| {
        sweep(d, n, SantaFeAnt::default(), first())
    });
}

fn grids(dir: &Path, swept: &mut Vec<String>) {
    // The grids.
    go(dir, swept, "crossing", &|d, n| {
        let env = CrossingEnv::with_config(CrossingConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "dist_shift", &|d, n| {
        sweep(d, n, DistShiftEnv::default(), first())
    });
    go(dir, swept, "door_key", &|d, n| {
        sweep(d, n, DoorKeyEnv::default(), first())
    });
    go(dir, swept, "dynamic_obstacles", &|d, n| {
        let env =
            DynamicObstaclesEnv::with_config(DynamicObstaclesConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "empty", &|d, n| {
        sweep(d, n, EmptyEnv::default(), first())
    });
    go(dir, swept, "four_rooms", &|d, n| {
        let env = FourRoomsEnv::with_config(FourRoomsConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "go_to_door", &|d, n| {
        let env = GoToDoorEnv::with_config(GoToDoorConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "lava_gap", &|d, n| {
        sweep(d, n, LavaGapEnv::default(), first())
    });
    go(dir, swept, "memory", &|d, n| {
        let env = MemoryEnv::with_config(MemoryConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "multi_room", &|d, n| {
        sweep(d, n, MultiRoomEnv::default(), first())
    });
    go(dir, swept, "unlock", &|d, n| {
        sweep(d, n, UnlockEnv::default(), first())
    });
    go(dir, swept, "unlock_pickup", &|d, n| {
        let env = UnlockPickupEnv::with_config(UnlockPickupConfig::default(), false).expect("ok");
        sweep(d, n, env, first())
    });
}

fn tabular_physics_and_wrappers(dir: &Path, swept: &mut Vec<String>) {
    // The tabular games.
    go(dir, swept, "frozen_lake", &|d, n| {
        let env = FrozenLake::with_config(FrozenLakeConfig::default()).expect("ok");
        sweep(d, n, env, first())
    });
    go(dir, swept, "cliff_walking", &|d, n| {
        sweep(d, n, CliffWalking::default(), first())
    });
    go(dir, swept, "taxi", &|d, n| {
        sweep(d, n, Taxi::default(), first())
    });
    go(dir, swept, "blackjack", &|d, n| {
        sweep(d, n, Blackjack::default(), first())
    });
    // Physics.
    go(dir, swept, "lunar_lander", &|d, n| {
        sweep(d, n, LunarLanderDiscrete::default(), first())
    });
    go(dir, swept, "lunar_lander_continuous", &|d, n| {
        sweep(d, n, LunarLanderContinuous::default(), zeros())
    });
    go(dir, swept, "bipedal_walker", &|d, n| {
        sweep(d, n, BipedalWalker::default(), zeros())
    });
    go(dir, swept, "car_racing", &|d, n| {
        sweep(d, n, CarRacing::default(), zeros())
    });
    go(dir, swept, "inverted_pendulum", &|d, n| {
        sweep(d, n, InvertedPendulum::default(), zeros())
    });
    // The wrapper, around one of them.
    go(dir, swept, "time_limit", &|d, n| {
        sweep(d, n, TimeLimit::new(CartPole::default(), 10), first())
    });
}

/// Every implementor, by the name the sweep logs it under. The count test
/// below holds this list to the source.
fn every_implementor(dir: &Path) -> Vec<String> {
    let mut swept = Vec::new();
    classic(dir, &mut swept);
    grids(dir, &mut swept);
    tabular_physics_and_wrappers(dir, &mut swept);
    swept
}

/// Every environment that draws is drawn, logged and read back.
#[test]
fn every_environment_that_draws_is_logged() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    every_implementor(dir.path());
}

/// The list above holds every `SceneSource` impl in `rlevo-environments`,
/// type for type: an implementor missing from the sweep, or swept twice,
/// fails.
#[test]
fn the_sweep_lists_every_implementor() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rlevo-environments/src");
    let mut in_source = implementors(&src);
    assert!(
        !in_source.is_empty(),
        "no impls found under {}",
        src.display()
    );
    let dir = tempfile::tempdir().expect("a temporary directory");
    let mut swept = every_implementor(dir.path());
    in_source.sort();
    swept.sort();
    assert_eq!(
        swept, in_source,
        "the sweep and the source disagree: sweep each implementor once"
    );
}

/// The type of every `SceneSource` impl in the `.rs` files under `dir`. Line
/// comments are dropped and whitespace collapsed first, so an impl header
/// rustfmt wraps over several lines is found as one.
fn implementors(dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).expect("a source directory") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            found.extend(implementors(&path));
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = std::fs::read_to_string(&path).expect("a source file");
            let code: String = text
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .flat_map(|line| line.split_whitespace().map(|w| format!("{w} ")))
                .collect();
            for (at, _) in code.match_indices("SceneSource for ") {
                let rest = &code[at + "SceneSource for ".len()..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                found.push(name);
            }
        }
    }
    found
}
