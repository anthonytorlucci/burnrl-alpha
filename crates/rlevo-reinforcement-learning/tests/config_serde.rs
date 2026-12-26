//! Single-crate integration tests for `Serialize` / `Deserialize` across
//! `rlevo-reinforcement-learning`'s config types and [`TargetUpdate`].

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamConfig;
use rlevo_core::bounds::Bounds;
use rlevo_core::config::Validate;
use rlevo_reinforcement_learning::algorithms::c51::c51_config::C51TrainingConfig;
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_config::DdpgTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{MlpActorConfig, MlpCriticConfig};
use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{
    MlpDistributionalQConfig, MlpQNetworkConfig,
};
use rlevo_reinforcement_learning::algorithms::ppg::policies::PpgCategoricalPolicyHeadConfig;
use rlevo_reinforcement_learning::algorithms::ppg::ppg_config::PpgConfig;
use rlevo_reinforcement_learning::algorithms::ppo::policies::{
    CategoricalPolicyHeadConfig, TanhGaussianPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_value::MlpValueConfig;
use rlevo_reinforcement_learning::algorithms::qrdqn::qrdqn_config::QrDqnTrainingConfig;
use rlevo_reinforcement_learning::algorithms::sac::sac_config::SacTrainingConfig;
use rlevo_reinforcement_learning::algorithms::sac::sac_policy::SquashedGaussianPolicyHeadConfig;
use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;
use rlevo_reinforcement_learning::replay::PrioritizedReplaySettings;
use rlevo_reinforcement_learning::target::TargetUpdate;

/// Serializes `value` to JSON, deserializes it back, asserts the deserialized
/// config still passes [`Validate::validate`], and asserts value-for-value
/// structural equality of the JSON trees so a silently dropped or defaulted
/// field cannot pass.
fn assert_json_round_trip<T>(label: &str, value: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + Validate,
{
    assert!(
        value.validate().is_ok(),
        "{label}: fixture itself must validate"
    );
    let expected = serde_json::to_value(value).expect("fixture serializes to JSON Value");
    let json = serde_json::to_string(value).expect("fixture serializes to JSON string");
    let decoded: T = serde_json::from_str(&json).expect("serialized JSON deserializes");
    assert!(
        decoded.validate().is_ok(),
        "{label}: deserialized config must validate"
    );
    let actual = serde_json::to_value(&decoded).expect("decoded config re-serializes");
    assert_eq!(
        actual, expected,
        "{label}: round-tripped JSON must match original field-for-field"
    );
}

#[test]
fn target_update_json_round_trip_and_invalid_rejection() {
    for rule in [
        TargetUpdate::polyak(0.005, 1),
        TargetUpdate::hard(125),
        TargetUpdate::hard(10_000),
    ] {
        let json = serde_json::to_string(&rule).expect("TargetUpdate serializes");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert!(
            parsed.get("tau").is_some() && parsed.get("every").is_some(),
            "TargetUpdate wire format must carry flat `tau` and `every` fields: {json}"
        );
        let decoded: TargetUpdate = serde_json::from_str(&json).expect("TargetUpdate deserializes");
        assert_eq!(decoded, rule, "TargetUpdate must round-trip via JSON");
    }

    for bad in [
        r#"{"tau": 0.0, "every": 1}"#,
        r#"{"tau": -0.1, "every": 1}"#,
        r#"{"tau": 1.5, "every": 1}"#,
        r#"{"tau": 0.005, "every": 0}"#,
    ] {
        assert!(
            serde_json::from_str::<TargetUpdate>(bad).is_err(),
            "TargetUpdate::deserialize must reject invalid JSON: {bad}"
        );
    }

    let type_err = serde_json::from_str::<TargetUpdate>("42")
        .expect_err("scalar JSON must fail TargetUpdate deserialization")
        .to_string();
    assert!(
        type_err.contains("TargetUpdate") && !type_err.contains("TargetUpdateRepr"),
        "type-mismatch error must name `TargetUpdate`, not the private repr: {type_err}"
    );
}

fn custom_adam() -> AdamConfig {
    AdamConfig::new()
        .with_beta_1(0.85)
        .with_beta_2(0.995)
        .with_epsilon(1e-6)
}

#[test]
fn value_based_training_configs_round_trip_via_json() {
    let custom_adam = custom_adam();
    let custom_per = PrioritizedReplaySettings {
        priority_exponent: 0.5,
        priority_epsilon: 1e-4,
        beta_start: 0.3,
        beta_end: 0.95,
        beta_anneal_steps: 25_000,
    };

    assert_json_round_trip(
        "DqnTrainingConfig",
        &DqnTrainingConfig {
            batch_size: 64,
            gamma: 0.98,
            learning_rate: 5e-4,
            epsilon_start: 0.9,
            epsilon_end: 0.05,
            epsilon_decay: 0.99,
            target_update: TargetUpdate::hard(125),
            replay_buffer_capacity: 25_000,
            learning_starts: 500,
            train_frequency: 2,
            double_q: true,
            clip_grad: Some(GradientClippingConfig::Norm(10.0)),
            optimizer: custom_adam.clone(),
            prioritized_replay: Some(custom_per),
        },
    );

    assert_json_round_trip(
        "C51TrainingConfig",
        &C51TrainingConfig {
            batch_size: 64,
            num_atoms: 101,
            support: Bounds::new(0.0, 500.0),
            target_update: TargetUpdate::hard(250),
            clip_grad: None,
            optimizer: custom_adam.clone(),
            prioritized_replay: Some(custom_per),
            ..C51TrainingConfig::default()
        },
    );

    assert_json_round_trip(
        "QrDqnTrainingConfig",
        &QrDqnTrainingConfig {
            batch_size: 64,
            num_quantiles: 64,
            kappa: 1.5,
            target_update: TargetUpdate::polyak(0.01, 4),
            clip_grad: None,
            optimizer: custom_adam,
            prioritized_replay: Some(custom_per),
            ..QrDqnTrainingConfig::default()
        },
    );
}

#[test]
fn actor_critic_and_on_policy_training_configs_round_trip_via_json() {
    let custom_adam = custom_adam();

    assert_json_round_trip(
        "DdpgTrainingConfig",
        &DdpgTrainingConfig {
            replay_buffer_capacity: 50_000,
            batch_size: 128,
            learning_starts: 2_000,
            actor_lr: 1e-4,
            critic_lr: 5e-4,
            gamma: 0.98,
            exploration_noise: 0.2,
            policy_frequency: 3,
            target_update: TargetUpdate::polyak(0.01, 3),
            clip_grad: Some(GradientClippingConfig::Value(5.0)),
            optimizer: custom_adam.clone(),
        },
    );

    assert_json_round_trip(
        "Td3TrainingConfig",
        &Td3TrainingConfig {
            replay_buffer_capacity: 50_000,
            batch_size: 128,
            learning_starts: 2_000,
            actor_lr: 1e-4,
            critic_lr: 5e-4,
            gamma: 0.98,
            exploration_noise: 0.15,
            policy_noise: 0.25,
            noise_clip: 0.6,
            policy_frequency: 3,
            target_update: TargetUpdate::polyak(0.01, 3),
            clip_grad: Some(GradientClippingConfig::Norm(1.0)),
            optimizer: custom_adam.clone(),
        },
    );

    assert_json_round_trip(
        "SacTrainingConfig",
        &SacTrainingConfig {
            replay_buffer_capacity: 100_000,
            batch_size: 128,
            learning_starts: 2_500,
            actor_lr: 2e-4,
            critic_lr: 5e-4,
            alpha_lr: 4e-4,
            gamma: 0.98,
            autotune: false,
            initial_alpha: 0.2,
            target_entropy: Some(-2.0),
            policy_frequency: 3,
            target_update: TargetUpdate::polyak(0.01, 2),
            clip_grad: Some(GradientClippingConfig::Norm(5.0)),
            optimizer: custom_adam.clone(),
        },
    );

    let custom_ppo = PpoTrainingConfig {
        num_envs: 1,
        num_steps: 256,
        num_minibatches: 8,
        update_epochs: 6,
        learning_rate: 1e-4,
        anneal_lr: false,
        optimizer: custom_adam,
        clip_grad: Some(GradientClippingConfig::Norm(0.5)),
        gamma: 0.98,
        gae_lambda: 0.92,
        clip_coef: 0.15,
        clip_value_loss: false,
        entropy_coef: 0.02,
        value_coef: 0.25,
        normalize_advantages: false,
        target_kl: Some(0.02),
    };
    assert_json_round_trip("PpoTrainingConfig", &custom_ppo);

    assert_json_round_trip(
        "PpgConfig",
        &PpgConfig {
            ppo: custom_ppo,
            n_iteration: 16,
            e_aux: 4,
            beta_clone: 0.5,
            aux_batch_size: 128,
        },
    );
}

#[test]
fn embedded_invalid_newtypes_fail_config_deserialization() {
    let mut dqn_json: serde_json::Value =
        serde_json::to_value(DqnTrainingConfig::default()).expect("DQN serializes");
    dqn_json["target_update"] = serde_json::json!({ "tau": 0.0, "every": 1 });
    assert!(
        serde_json::from_value::<DqnTrainingConfig>(dqn_json).is_err(),
        "DQN config with invalid TargetUpdate must fail deserialization"
    );

    let mut c51_json: serde_json::Value =
        serde_json::to_value(C51TrainingConfig::default()).expect("C51 serializes");
    c51_json["support"] = serde_json::json!([10.0, -10.0]);
    assert!(
        serde_json::from_value::<C51TrainingConfig>(c51_json).is_err(),
        "C51 config with inverted Bounds must fail deserialization"
    );
}

#[test]
fn all_nine_network_and_head_configs_round_trip_via_json() {
    assert_json_round_trip(
        "MlpQNetworkConfig",
        &MlpQNetworkConfig {
            obs_dim: 4,
            hidden: vec![64, 32],
            num_actions: 3,
        },
    );

    assert_json_round_trip(
        "MlpDistributionalQConfig",
        &MlpDistributionalQConfig {
            obs_dim: 4,
            hidden: vec![64],
            num_actions: 3,
            num_atoms: 51,
        },
    );

    assert_json_round_trip(
        "MlpActorConfig",
        &MlpActorConfig {
            obs_dim: 3,
            hidden: vec![64, 32],
            action_dim: 2,
            action_scale: 2.5,
        },
    );

    assert_json_round_trip(
        "MlpCriticConfig",
        &MlpCriticConfig {
            obs_dim: 3,
            action_dim: 2,
            hidden: vec![64, 32],
        },
    );

    assert_json_round_trip(
        "MlpValueConfig",
        &MlpValueConfig {
            obs_dim: 4,
            hidden: vec![64, 32],
        },
    );

    assert_json_round_trip(
        "CategoricalPolicyHeadConfig",
        &CategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 48,
            num_actions: 3,
        },
    );

    assert_json_round_trip(
        "TanhGaussianPolicyHeadConfig",
        &TanhGaussianPolicyHeadConfig {
            obs_dim: 3,
            hidden: 48,
            action_dim: 2,
            log_std_init: -0.5,
            log_std: Bounds::new(-15.0, 1.5),
            action_scale: 2.5,
        },
    );

    assert_json_round_trip(
        "PpgCategoricalPolicyHeadConfig",
        &PpgCategoricalPolicyHeadConfig {
            obs_dim: 4,
            hidden: 48,
            num_actions: 3,
        },
    );

    assert_json_round_trip(
        "SquashedGaussianPolicyHeadConfig",
        &SquashedGaussianPolicyHeadConfig {
            obs_dim: 3,
            hidden: 48,
            action_dim: 2,
            log_std: Bounds::new(-5.0, 1.5),
            action_scale: 2.5,
            action_bias: 0.25,
        },
    );
}
