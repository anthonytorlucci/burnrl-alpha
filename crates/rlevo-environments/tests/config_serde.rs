//! Every shipped environment config serializes, and reads back unchanged. A
//! config is the input to a task fingerprint
//! (`rlevo_harness::task::task_fingerprint`), which walks it with serde, so
//! one that does not implement `Serialize` cannot be registered with
//! `Suite::with_task`; reading one back is for configs stored with a run.
//! JSON is checked for serializing; the round trip goes through bincode,
//! since JSON has no infinity and `InvertedDoublePendulumConfig`'s default
//! height range is open above (`serde_json` writes `f32::INFINITY` as `null`
//! and cannot read it back).

// Covers all shipped environment configs, including those deprecated in 0.7.0
// until their removal in 0.8.0.
#![allow(deprecated)]

use serde::Serialize;
use serde::de::DeserializeOwned;

use rlevo_environments::classic::acrobot::AcrobotConfig;
use rlevo_environments::classic::cartpole::CartPoleConfig;
use rlevo_environments::classic::mountain_car::MountainCarConfig;
use rlevo_environments::classic::mountain_car_continuous::MountainCarContinuousConfig;
use rlevo_environments::classic::pendulum::PendulumConfig;
use rlevo_environments::toy_text::blackjack::BlackjackConfig;
use rlevo_environments::toy_text::cliff_walking::CliffWalkingConfig;
use rlevo_environments::toy_text::frozen_lake::{FrozenLakeConfig, FrozenMapSpec};
use rlevo_environments::toy_text::taxi::TaxiConfig;

/// Serializes `config` to JSON, then round-trips it through bincode: the
/// bytes written before and after must be equal.
fn round_trips<C: Serialize + DeserializeOwned>(name: &str, config: &C) {
    serde_json::to_string(config).unwrap_or_else(|e| panic!("{name} to JSON: {e}"));
    let cfg = bincode::config::standard();
    let first = bincode::serde::encode_to_vec(config, cfg).unwrap();
    let (back, _): (C, usize) = bincode::serde::decode_from_slice(&first, cfg)
        .unwrap_or_else(|e| panic!("{name} back: {e}"));
    let second = bincode::serde::encode_to_vec(&back, cfg).unwrap();
    assert_eq!(first, second, "{name} changed on the way back");
}

#[test]
fn classic_and_toy_text_configs_round_trip() {
    round_trips("Acrobot", &AcrobotConfig::default());
    round_trips("CartPole", &CartPoleConfig::default());
    round_trips("MountainCar", &MountainCarConfig::default());
    round_trips(
        "MountainCarContinuous",
        &MountainCarContinuousConfig::default(),
    );
    round_trips("Pendulum", &PendulumConfig::default());
    round_trips("Blackjack", &BlackjackConfig::default());
    round_trips("CliffWalking", &CliffWalkingConfig::default());
    round_trips("FrozenLake", &FrozenLakeConfig::default());
    round_trips(
        "FrozenLake custom map",
        &FrozenLakeConfig {
            map: FrozenMapSpec::Custom(vec!["SF".into(), "HG".into()]),
            ..FrozenLakeConfig::default()
        },
    );
    round_trips("Taxi", &TaxiConfig::default());
}

#[cfg(feature = "locomotion")]
#[test]
fn locomotion_configs_round_trip() {
    use rlevo_environments::locomotion::inverted_double_pendulum::InvertedDoublePendulumConfig;
    use rlevo_environments::locomotion::inverted_pendulum::InvertedPendulumConfig;
    use rlevo_environments::locomotion::reacher::ReacherConfig;
    use rlevo_environments::locomotion::swimmer::SwimmerConfig;

    round_trips(
        "InvertedDoublePendulum",
        &InvertedDoublePendulumConfig::default(),
    );
    round_trips("InvertedPendulum", &InvertedPendulumConfig::default());
    round_trips("Reacher", &ReacherConfig::default());
    round_trips("Swimmer", &SwimmerConfig::default());
}

/// A gear vector serializes as its ratios, and one of the wrong length is
/// refused rather than truncated or padded.
#[cfg(feature = "locomotion")]
#[test]
fn a_gear_is_a_list_of_its_ratios() {
    use rlevo_environments::locomotion::common::Gear;

    let gear = Gear::new([150.0_f32, 200.0]);
    assert_eq!(serde_json::to_string(&gear).unwrap(), "[150.0,200.0]");
    assert_eq!(
        serde_json::from_str::<Gear<2>>("[150.0,200.0]").unwrap(),
        gear
    );
    assert!(serde_json::from_str::<Gear<2>>("[1.0]").is_err());
    assert!(serde_json::from_str::<Gear<2>>("[1.0,2.0,3.0]").is_err());
}

/// Every shipped landscape serializes cleanly so it can be passed directly
/// to `TrialUnit::with_task` / `task_fingerprint`, and differing parameters
/// produce distinct JSON.
#[test]
fn shipped_landscapes_serialize() {
    use rlevo_environments::landscapes::{
        ackley::Ackley, alpine1::Alpine1, branin::Branin, bukin6::Bukin6,
        concatenated_trap::ConcatenatedTrap, cross_in_tray::CrossInTray, deb1::Deb1, easom::Easom,
        eggholder::Eggholder, goldstein_price::GoldsteinPrice, griewank::Griewank,
        himmelblau::Himmelblau, lunacek_bi_rastrigin::LunacekBiRastrigin, michalewicz::Michalewicz,
        needle_eye::Needle, penalized1::Penalized1, rastrigin::Rastrigin, rosenbrock::Rosenbrock,
        rosenbrock_flat::RosenbrockFlat, schwefel::Schwefel, six_hump_camel::SixHumpCamel,
        sphere::Sphere, trefethen::Trefethen,
    };

    fn to_json<T: Serialize>(name: &str, value: &T) -> String {
        serde_json::to_string(value).unwrap_or_else(|e| panic!("{name} to JSON: {e}"))
    }

    let _ = to_json("Ackley", &Ackley::new(4).unwrap());
    let _ = to_json("Alpine1", &Alpine1::new(4).unwrap());
    let _ = to_json("Branin", &Branin::new());
    let _ = to_json("Bukin6", &Bukin6::new());
    let _ = to_json("ConcatenatedTrap", &ConcatenatedTrap::new(2, 4).unwrap());
    let _ = to_json("CrossInTray", &CrossInTray::new());
    let _ = to_json("Deb1", &Deb1::new(4).unwrap());
    let _ = to_json("Easom", &Easom::new());
    let _ = to_json("Eggholder", &Eggholder::new(4).unwrap());
    let _ = to_json("GoldsteinPrice", &GoldsteinPrice::new());
    let _ = to_json("Griewank", &Griewank::new(4).unwrap());
    let _ = to_json("Himmelblau", &Himmelblau::new());
    let _ = to_json("LunacekBiRastrigin", &LunacekBiRastrigin::new(4).unwrap());
    let _ = to_json("Michalewicz", &Michalewicz::new(4).unwrap());
    let _ = to_json("Needle", &Needle::new(4).unwrap());
    let _ = to_json("Penalized1", &Penalized1::new(4).unwrap());
    let _ = to_json("Rastrigin", &Rastrigin::new(4).unwrap());
    let _ = to_json("Rosenbrock", &Rosenbrock::new(4).unwrap());
    let _ = to_json("RosenbrockFlat", &RosenbrockFlat::new(4).unwrap());
    let _ = to_json("Schwefel", &Schwefel::new(4).unwrap());
    let _ = to_json("SixHumpCamel", &SixHumpCamel::new());
    let _ = to_json("Trefethen", &Trefethen::new());

    let sphere_4 = to_json("Sphere(4)", &Sphere::new(4).unwrap());
    let sphere_8 = to_json("Sphere(8)", &Sphere::new(8).unwrap());
    assert_ne!(sphere_4, sphere_8);
}

/// `PendulumConfig::max_torque` and
/// `MountainCarContinuousConfig::action_bounds` were removed (ADR 0110). A
/// document written while they existed carries the key, and must still load
/// as the config it describes without it.
#[test]
fn configs_written_with_a_removed_action_range_still_load() {
    fn with_key<C: Serialize>(config: &C, key: &str, value: serde_json::Value) -> String {
        let mut doc = serde_json::to_value(config).unwrap();
        let fields = doc.as_object_mut().expect("a config is a JSON object");
        assert!(!fields.contains_key(key), "{key} is still a field");
        fields.insert(key.to_owned(), value);
        doc.to_string()
    }

    let pendulum = PendulumConfig {
        seed: 7,
        ..PendulumConfig::default()
    };
    let old = with_key(&pendulum, "max_torque", serde_json::json!(2.0));
    let back: PendulumConfig = serde_json::from_str(&old).expect("an old Pendulum config loads");
    assert_eq!(
        serde_json::to_value(&back).unwrap(),
        serde_json::to_value(&pendulum).unwrap()
    );

    let car = MountainCarContinuousConfig {
        seed: 7,
        ..MountainCarContinuousConfig::default()
    };
    let bounds = serde_json::to_value(car.pos_bounds).unwrap();
    let old = with_key(&car, "action_bounds", bounds);
    let back: MountainCarContinuousConfig =
        serde_json::from_str(&old).expect("an old MountainCarContinuous config loads");
    assert_eq!(
        serde_json::to_value(&back).unwrap(),
        serde_json::to_value(&car).unwrap()
    );
}
