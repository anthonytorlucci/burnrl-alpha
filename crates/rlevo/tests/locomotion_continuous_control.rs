//! Continuous-control RL agents driving the real [`Reacher`] and [`Swimmer`]
//! `Rapier3D` locomotion environments (closing `#378`, alongside
//! `bipedal_walker_continuous_control.rs` for `BipedalWalker`).
//!
//! Both [`ReacherAction`] and [`SwimmerAction`] carry two torque components
//! bounded to `[-1, 1]`, and unlike [`BipedalWalker`](rlevo_environments::box2d::bipedal_walker::BipedalWalker),
//! their `step` implementations internally clip finite out-of-range torques
//! while only returning `Err(InvalidAction)` for non-finite values. To verify
//! that the **agent** itself obeys the action bounds — rather than leaning on
//! the environment's internal torque clip — each test asserts
//! [`Action::is_valid`] before calling `env.step`, and scales its actor output
//! far past `[-1, 1]` so every post-warmup action must actually hit the
//! agent's clip.
//!
//! The budgets are deliberately tiny. This is a wiring and bounds-enforcement
//! check, not a learning test.

use burn::tensor::Device;

use rand::SeedableRng;
use rand::rngs::StdRng;

use rlevo_core::action::{BoundedAction, ContinuousAction};
use rlevo_core::agent::Agent;
use rlevo_core::base::{Action, Observation};
use rlevo_core::bounds::Bounds;
use rlevo_core::environment::{Environment, EpisodeStatus};
use rlevo_environments::locomotion::reacher::{Reacher, ReacherAction, ReacherObservation};
use rlevo_environments::locomotion::swimmer::{Swimmer, SwimmerAction, SwimmerObservation};
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{
    MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
};
use rlevo_reinforcement_learning::algorithms::sac::sac_agent::SacAgent;
use rlevo_reinforcement_learning::algorithms::sac::sac_config::SacTrainingConfig;
use rlevo_reinforcement_learning::algorithms::sac::sac_policy::{
    SquashedGaussianPolicyHead, SquashedGaussianPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::td3::td3_agent::Td3Agent;
use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;

use rlevo_test_support::flex::{flex_guard, seeded_device};

/// How far past the `[-1, 1]` action bound each actor's output reaches.
const ACTOR_SCALE: f32 = 100.0;

/// Uniform-sampling steps before the policy takes over.
const WARM_UP: usize = 4;

type ReacherAgent = Td3Agent<MlpActor, MlpCritic, ReacherObservation, ReacherAction, 2>;
type SwimmerAgent =
    SacAgent<SquashedGaussianPolicyHead, MlpCritic, SwimmerObservation, SwimmerAction, 2>;

fn mlp_actor<O: Observation, A: ContinuousAction>(device: &Device) -> MlpActor {
    MlpActorConfig {
        obs_dim: O::SHAPE[0],
        hidden: vec![],
        action_dim: A::COMPONENTS,
        action_scale: ACTOR_SCALE,
    }
    .try_init(device)
    .expect("valid actor config")
}

fn mlp_critic<O: Observation, A: ContinuousAction>(device: &Device) -> MlpCritic {
    MlpCriticConfig {
        obs_dim: O::SHAPE[0],
        hidden: vec![],
        action_dim: A::COMPONENTS,
    }
    .try_init(device)
    .expect("valid critic config")
}

fn build_reacher_agent() -> ReacherAgent {
    let device = seeded_device(0x0052_EAC4);
    let config = Td3TrainingConfig {
        learning_starts: WARM_UP,
        batch_size: 4,
        replay_buffer_capacity: 32,
        policy_frequency: 1,
        ..Default::default()
    };
    ReacherAgent::new(
        mlp_actor::<ReacherObservation, ReacherAction>(&device),
        mlp_critic::<ReacherObservation, ReacherAction>(&device),
        mlp_critic::<ReacherObservation, ReacherAction>(&device),
        config,
        device,
    )
    .expect("TD3 Reacher agent construction")
}

fn build_swimmer_agent() -> SwimmerAgent {
    let device = seeded_device(0x0053_01AA);
    let actor = SquashedGaussianPolicyHeadConfig {
        obs_dim: SwimmerObservation::SHAPE[0],
        hidden: 8,
        action_dim: SwimmerAction::COMPONENTS,
        log_std: Bounds::try_new(-5.0, 2.0).expect("valid log_std bounds"),
        action_scale: ACTOR_SCALE,
        action_bias: 0.0,
    }
    .try_init(&device)
    .expect("valid SAC policy head config");
    let config = SacTrainingConfig {
        learning_starts: WARM_UP,
        batch_size: 4,
        replay_buffer_capacity: 32,
        policy_frequency: 1,
        ..Default::default()
    };
    SwimmerAgent::new(
        actor,
        mlp_critic::<SwimmerObservation, SwimmerAction>(&device),
        mlp_critic::<SwimmerObservation, SwimmerAction>(&device),
        config,
        device,
    )
    .expect("SAC Swimmer agent construction")
}

/// Whether the agent's clip had to act on `action`: some component sits on a bound.
fn touches_a_bound<A: ContinuousAction + BoundedAction>(action: &A) -> bool {
    let (low, high) = (A::low(), A::high());
    action
        .as_slice()
        .iter()
        .enumerate()
        .any(|(i, v)| v.to_bits() == low[i].to_bits() || v.to_bits() == high[i].to_bits())
}

/// Steps `Reacher` `steps` times with `agent`, verifying every action is
/// strictly within `[-1, 1]` before stepping and storing every transition.
fn drive_reacher(
    agent: &mut ReacherAgent,
    env: &mut Reacher,
    rng: &mut StdRng,
    steps: usize,
) -> Vec<ReacherAction> {
    let mut obs = env.reset().expect("Reacher reset").observation;
    let mut actions = Vec::with_capacity(steps);

    for step in 0..steps {
        let action = agent.act(&obs, rng);
        assert!(
            action.is_valid(),
            "TD3 produced an out-of-range Reacher action at step {step}: {action:?}"
        );
        let snapshot = env
            .step(action)
            .unwrap_or_else(|e| panic!("Reacher rejected agent action at step {step}: {e}"));
        assert!(
            snapshot.reward.0.is_finite(),
            "Reacher produced a non-finite reward at step {step}: {}",
            snapshot.reward.0
        );
        actions.push(action);

        agent.remember(
            obs,
            &action,
            snapshot.reward.0,
            snapshot.observation,
            snapshot.status,
        );

        obs = if snapshot.status == EpisodeStatus::Running {
            snapshot.observation
        } else {
            env.reset().expect("Reacher reset").observation
        };
    }

    actions
}

/// Steps `Swimmer` `steps` times with `agent`, verifying every action is
/// strictly within `[-1, 1]` before stepping and storing every transition.
fn drive_swimmer(
    agent: &mut SwimmerAgent,
    env: &mut Swimmer,
    rng: &mut StdRng,
    steps: usize,
) -> Vec<SwimmerAction> {
    let mut obs = env.reset().expect("Swimmer reset").observation;
    let mut actions = Vec::with_capacity(steps);

    for step in 0..steps {
        let action = agent.act(&obs, rng);
        assert!(
            action.is_valid(),
            "SAC produced an out-of-range Swimmer action at step {step}: {action:?}"
        );
        let snapshot = env
            .step(action)
            .unwrap_or_else(|e| panic!("Swimmer rejected agent action at step {step}: {e}"));
        assert!(
            snapshot.reward.0.is_finite(),
            "Swimmer produced a non-finite reward at step {step}: {}",
            snapshot.reward.0
        );
        actions.push(action);

        agent.remember(
            obs,
            &action,
            snapshot.reward.0,
            snapshot.observation,
            snapshot.status,
        );

        obs = if snapshot.status == EpisodeStatus::Running {
            snapshot.observation
        } else {
            env.reset().expect("Swimmer reset").observation
        };
    }

    actions
}

/// TD3 drives real `Reacher` through warm-up, scaled-actor exploration, a
/// learn step, and deterministic greedy evaluation, keeping every action
/// strictly inside `[-1, 1]`.
#[test]
fn test_td3_drives_reacher_through_warmup_learn_and_eval() {
    let _guard = flex_guard();
    let mut agent = build_reacher_agent();
    let mut env = Reacher::default();
    let mut rng = StdRng::seed_from_u64(0x52EA_C4E2);

    let explored = drive_reacher(&mut agent, &mut env, &mut rng, WARM_UP + 4);
    assert_eq!(
        agent.buffer_len(),
        WARM_UP + 4,
        "every Reacher transition must be stored in replay"
    );
    assert!(
        explored[WARM_UP..].iter().all(touches_a_bound),
        "the scaled TD3 actor must be clipped to Reacher's bounds: {explored:?}"
    );

    let outcome = agent
        .learn_step(&mut rng)
        .expect("no polyak error")
        .expect("buffer holds >= batch_size transitions, so a learn step must run");
    assert!(
        outcome.critic_loss.is_finite(),
        "Reacher TD3 critic loss must be finite, got {}",
        outcome.critic_loss
    );
    assert!(
        outcome.q_mean.is_finite(),
        "Reacher TD3 mean Q must be finite, got {}",
        outcome.q_mean
    );

    agent.set_training(false);
    let greedy = drive_reacher(&mut agent, &mut env, &mut rng, 4);
    for action in &greedy {
        assert!(
            action.is_valid(),
            "greedy Reacher action out of range: {action:?}"
        );
        assert!(
            touches_a_bound(action),
            "the TD3 greedy clip was not exercised on Reacher: {action:?}"
        );
    }
}

/// SAC drives real `Swimmer` through warm-up, scaled-policy exploration, a
/// learn step (critic, actor, and alpha), and deterministic evaluation,
/// keeping every action strictly inside `[-1, 1]`.
#[test]
fn test_sac_drives_swimmer_through_warmup_learn_and_eval() {
    let _guard = flex_guard();
    let mut agent = build_swimmer_agent();
    let mut env = Swimmer::default();
    let mut rng = StdRng::seed_from_u64(0x501A_AE20);

    let explored = drive_swimmer(&mut agent, &mut env, &mut rng, WARM_UP + 4);
    assert_eq!(
        agent.buffer_len(),
        WARM_UP + 4,
        "every Swimmer transition must be stored in replay"
    );
    assert!(
        explored[WARM_UP..].iter().all(touches_a_bound),
        "the scaled SAC policy must be clipped to Swimmer's bounds: {explored:?}"
    );

    let outcome = agent
        .learn_step(&mut rng)
        .expect("no polyak error")
        .expect("buffer holds >= batch_size transitions, so a learn step must run");
    assert!(
        outcome.critic_loss.is_finite(),
        "Swimmer SAC critic loss must be finite, got {}",
        outcome.critic_loss
    );
    assert!(
        outcome.q_mean.is_finite(),
        "Swimmer SAC mean Q must be finite, got {}",
        outcome.q_mean
    );
    assert!(
        outcome.alpha.is_finite(),
        "Swimmer SAC alpha must be finite, got {}",
        outcome.alpha
    );
    let actor_loss = outcome
        .actor_loss
        .expect("policy_frequency == 1 must run an actor update");
    assert!(
        actor_loss.is_finite(),
        "Swimmer SAC actor loss must be finite, got {actor_loss}"
    );
    let entropy = outcome
        .entropy
        .expect("policy_frequency == 1 must report policy entropy");
    assert!(
        entropy.is_finite(),
        "Swimmer SAC entropy must be finite, got {entropy}"
    );

    agent.set_training(false);
    let greedy = drive_swimmer(&mut agent, &mut env, &mut rng, 4);
    for action in &greedy {
        assert!(
            action.is_valid(),
            "greedy Swimmer action out of range: {action:?}"
        );
        assert!(
            touches_a_bound(action),
            "the SAC greedy clip was not exercised on Swimmer: {action:?}"
        );
    }
}
