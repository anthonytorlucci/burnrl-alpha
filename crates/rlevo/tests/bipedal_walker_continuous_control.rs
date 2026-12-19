//! A continuous-control agent driving the real [`BipedalWalker`] environment.
//!
//! `BipedalWalkerAction` carries four components for a rank-1 action, so the
//! agent has to build four bounds (ADR 0053), sample four values while it warms
//! up and clip four values once its policy takes over. Those guards fire at
//! agent construction and in action selection, where a unit test on the action
//! type cannot reach them.
//!
//! The oracle is the environment's own gate: [`BipedalWalker::step`] returns
//! `Err(InvalidAction)` for a component outside `[-1, 1]`, whatever the agent
//! believes its bounds are. The walker's bounds are symmetric, so a plain
//! `tanh` actor would already be legal and no clip would be tested. The actor
//! here is scaled far past the bound, which leaves the agent's clipping as the
//! only thing between the policy and a rejected step.
//!
//! The budgets are deliberately tiny. This is a wiring and correctness check,
//! not a learning test.

use burn::tensor::Device;

use rand::SeedableRng;
use rand::rngs::StdRng;

use rlevo_core::action::{BoundedAction, ContinuousAction};
use rlevo_core::agent::Agent;
use rlevo_core::base::{Action, Observation};
use rlevo_core::environment::{Environment, EpisodeStatus};
use rlevo_environments::box2d::bipedal_walker::{
    BipedalWalker, BipedalWalkerAction, BipedalWalkerObservation,
};
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{
    MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
};
use rlevo_reinforcement_learning::algorithms::td3::td3_agent::Td3Agent;
use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;

use rlevo_test_support::flex::{flex_guard, seeded_device};

/// How far past the action bound the actor's output reaches.
const ACTOR_SCALE: f32 = 100.0;

/// Uniform-sampling steps before the policy takes over.
const WARM_UP: usize = 4;

type WalkerAgent = Td3Agent<MlpActor, MlpCritic, BipedalWalkerObservation, BipedalWalkerAction, 2>;

fn actor(device: &Device) -> MlpActor {
    MlpActorConfig {
        obs_dim: BipedalWalkerObservation::SHAPE[0],
        hidden: vec![],
        action_dim: BipedalWalkerAction::COMPONENTS,
        action_scale: ACTOR_SCALE,
    }
    .try_init(device)
    .expect("valid actor config")
}

fn critic(device: &Device) -> MlpCritic {
    MlpCriticConfig {
        obs_dim: BipedalWalkerObservation::SHAPE[0],
        hidden: vec![],
        action_dim: BipedalWalkerAction::COMPONENTS,
    }
    .try_init(device)
    .expect("valid critic config")
}

fn build_agent() -> WalkerAgent {
    let device = seeded_device(0xB1_9ED);
    let config = Td3TrainingConfig {
        learning_starts: WARM_UP,
        batch_size: 4,
        replay_buffer_capacity: 32,
        policy_frequency: 1,
        ..Default::default()
    };
    WalkerAgent::new(
        actor(&device),
        critic(&device),
        critic(&device),
        config,
        device,
    )
    .expect("agent construction")
}

/// Steps the walker `steps` times with the agent's own actions, storing each
/// transition, and returns the actions taken.
///
/// Panics if the environment refuses one of them.
fn drive(
    agent: &mut WalkerAgent,
    env: &mut BipedalWalker,
    rng: &mut StdRng,
    steps: usize,
) -> Vec<BipedalWalkerAction> {
    let mut obs = env.reset().expect("reset").observation;
    let mut actions = Vec::with_capacity(steps);

    for step in 0..steps {
        let action = agent.act(&obs, rng);
        let snapshot = env.step(action).unwrap_or_else(|e| {
            panic!("BipedalWalker rejected the agent's action at step {step}: {e}")
        });
        actions.push(action);

        agent.remember(
            obs,
            &action,
            snapshot.reward.0,
            snapshot.observation.clone(),
            snapshot.status,
        );

        obs = if snapshot.status == EpisodeStatus::Running {
            snapshot.observation
        } else {
            env.reset().expect("reset").observation
        };
    }

    actions
}

/// Whether the clip had to act on `action`: some component sits on a bound.
fn touches_a_bound(action: &BipedalWalkerAction) -> bool {
    let (low, high) = (BipedalWalkerAction::low(), BipedalWalkerAction::high());
    action
        .as_slice()
        .iter()
        .enumerate()
        .any(|(i, v)| v.to_bits() == low[i].to_bits() || v.to_bits() == high[i].to_bits())
}

/// TD3 drives real `BipedalWalker` through warm-up, exploration, a learn step
/// and greedy evaluation, and the environment accepts every action.
#[test]
fn td3_steps_bipedal_walker_without_producing_an_impossible_action() {
    let _guard = flex_guard();
    let mut agent = build_agent();
    let mut env = BipedalWalker::default();
    let mut rng = StdRng::seed_from_u64(0x0D15_EA5E);

    // Warm-up samples each component uniformly; the steps after it take the
    // policy's output through the exploration noise and clip.
    let explored = drive(&mut agent, &mut env, &mut rng, WARM_UP + 4);
    assert_eq!(
        agent.buffer_len(),
        WARM_UP + 4,
        "every transition must be stored"
    );
    assert!(
        explored[WARM_UP..].iter().all(touches_a_bound),
        "the scaled actor must be clipped, or this test witnesses nothing: {explored:?}"
    );

    let outcome = agent
        .learn_step(&mut rng)
        .expect("no polyak error")
        .expect("buffer holds >= batch_size transitions, so a learn step must run");
    assert!(
        outcome.critic_loss.is_finite(),
        "critic loss must be finite, got {}",
        outcome.critic_loss
    );
    assert!(
        outcome.q_mean.is_finite(),
        "mean Q must be finite, got {}",
        outcome.q_mean
    );

    // Evaluation is a separate path: no noise, the policy mean clipped alone.
    agent.set_training(false);
    let greedy = drive(&mut agent, &mut env, &mut rng, 4);
    for action in &greedy {
        assert!(action.is_valid(), "greedy action out of range: {action:?}");
        assert!(
            touches_a_bound(action),
            "the greedy clip was not exercised: {action:?}"
        );
    }
}
