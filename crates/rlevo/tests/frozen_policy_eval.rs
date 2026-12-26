//! Cross-crate integration test for ADR 0119: evolve a `StatefulPolicy` with
//! `EvolutionaryLoop` + parallel CRN `RolloutFitness`, extract the best
//! genome, wrap it in `Frozen`, and evaluate it through `Evaluator::run_suite`.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Device, Tensor, TensorData, activation};

use rlevo::core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo::core::reward::ScalarReward;
use rlevo::envs::classic::cartpole::{
    CartPole, CartPoleAction, CartPoleConfig, CartPoleObservation,
};
use rlevo::evo::algorithms::ga::{GaConfig, GeneticAlgorithm};
use rlevo::evo::param_reshaper::ModuleReshaper;
use rlevo::evo::strategy::EvolutionaryLoop;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::metrics::RETURN_MEAN;
use rlevo::harness::sink::logging::LoggingSink;
use rlevo::harness::suite::Suite;
use rlevo::hybrid::{Frozen, RolloutFitness, StatefulPolicy};
use rlevo::prelude::{DiscreteAction, HostRow};

/// Compact reactive `CartPole` policy (`4 -> 8 -> 2`).
#[derive(Module, Debug)]
struct CartPoleMlp {
    l1: Linear,
    l2: Linear,
}

impl CartPoleMlp {
    fn new(device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(4, 8).init(device),
            l2: LinearConfig::new(8, 2).init(device),
        }
    }
}

impl StatefulPolicy<CartPoleObservation, CartPoleAction> for CartPoleMlp {
    type Hidden = ();

    fn reset(&self) {}

    fn act(&self, _hidden: &mut (), obs: &CartPoleObservation) -> CartPoleAction {
        let mut row = Vec::with_capacity(4);
        obs.write_host_row(&mut row);
        let x = Tensor::<2>::from_data(TensorData::new(row, [1, 4]), &self.l1.weight.device());
        let h = activation::tanh(self.l1.forward(x));
        let logits = self.l2.forward(h);
        let idx = logits
            .argmax(1)
            .into_data()
            .try_into_vec::<i32>()
            .expect("argmax host-read")[0];
        CartPoleAction::from_index(usize::try_from(idx).expect("non-negative action index"))
    }
}

#[test]
fn evolved_policy_wrapped_in_frozen_evaluates_through_harness() {
    let device = Device::flex();
    let reshaper = ModuleReshaper::new(CartPoleMlp::new(&device));
    let num_params = reshaper.num_params();

    let fitness = RolloutFitness::new(
        reshaper.clone(),
        |seed| {
            CartPole::with_config(CartPoleConfig {
                seed,
                ..CartPoleConfig::default()
            })
            .expect("valid CartPoleConfig")
        },
        42,
        2,
        40,
    );
    let mut evo_loop = EvolutionaryLoop::new(
        GeneticAlgorithm::new(),
        GaConfig::default_for(8, num_params),
        fitness,
        7,
        device,
        2,
    )
    .expect("valid GA params");

    evo_loop.reset();
    while !evo_loop.is_done() {
        evo_loop.step();
    }

    let (best_genome, _best_fitness) = evo_loop.best().expect("champion after 2 generations");
    let champion = reshaper.unflatten(best_genome.reshape([num_params]));

    let suite = Suite::new("frozen-cartpole").with_env("CartPole", |seed| {
        CartPole::with_config(CartPoleConfig {
            seed,
            ..CartPoleConfig::default()
        })
        .expect("valid CartPoleConfig")
    });
    let cfg = EvaluatorConfig {
        num_episodes: 3,
        num_trials_per_env: 2,
        max_steps: 40,
        base_seed: 101,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let mut sink = LoggingSink::new();
    let summary =
        Evaluator::new(cfg).run_suite(&suite, |_seed| Frozen::new(champion.clone()), &mut sink);

    assert_eq!(summary.trials.len(), 2, "expected 2 evaluation trials");
    for trial in &summary.trials {
        assert!(
            !trial.errored,
            "trial {} errored: {:?}",
            trial.key.trial_idx, trial.error_message
        );
        assert_eq!(
            trial.episodes.len(),
            3,
            "trial {} should evaluate 3 episodes",
            trial.key.trial_idx
        );
        let mean_return = trial.scalars[RETURN_MEAN];
        assert!(
            mean_return.is_finite() && mean_return >= 1.0,
            "trial {}: expected finite CartPole return >= 1, got {mean_return}",
            trial.key.trial_idx
        );
    }
}

/// Odd-length deterministic environment where matching step parity earns +1.
/// Any hidden-state leak across episodes in `Evaluator::run_suite` flips the
/// parity on episode 2 and drops the return from 5.0 to 0.0.
struct ParityEnv {
    step: usize,
    length: usize,
}

impl Environment for ParityEnv {
    type ObservationType = rlevo::envs::classic::SantaFeAntObservation;
    type ActionType = rlevo::envs::classic::SantaFeAntAction;

    fn reset(&mut self) -> Result<Snapshot<Self::ObservationType>, EnvironmentError> {
        self.step = 0;
        Ok(Snapshot::running(
            rlevo::envs::classic::SantaFeAntObservation { food_ahead: false },
            ScalarReward::new(0.0),
        ))
    }

    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<Self::ObservationType>, EnvironmentError> {
        let reward = if action.to_index() % 2 == self.step % 2 {
            1.0
        } else {
            0.0
        };
        self.step += 1;
        let obs = rlevo::envs::classic::SantaFeAntObservation { food_ahead: false };
        if self.step >= self.length {
            Ok(Snapshot::terminated(obs, ScalarReward::new(reward)))
        } else {
            Ok(Snapshot::running(obs, ScalarReward::new(reward)))
        }
    }
}

#[derive(Clone, Debug)]
struct ParityMemoryPolicy;

impl
    StatefulPolicy<
        rlevo::envs::classic::SantaFeAntObservation,
        rlevo::envs::classic::SantaFeAntAction,
    > for ParityMemoryPolicy
{
    type Hidden = usize;

    fn reset(&self) -> usize {
        0
    }

    fn act(
        &self,
        hidden: &mut usize,
        _obs: &rlevo::envs::classic::SantaFeAntObservation,
    ) -> rlevo::envs::classic::SantaFeAntAction {
        let action = rlevo::envs::classic::SantaFeAntAction::from_index(*hidden % 2);
        *hidden += 1;
        action
    }
}

#[test]
fn frozen_stateful_policy_resets_hidden_between_harness_episodes() {
    let suite =
        Suite::new("frozen-parity").with_env("Parity5", |_seed| ParityEnv { step: 0, length: 5 });
    let cfg = EvaluatorConfig {
        num_episodes: 3,
        num_trials_per_env: 1,
        max_steps: 10,
        base_seed: 7,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };
    let mut sink = LoggingSink::new();
    let summary =
        Evaluator::new(cfg).run_suite(&suite, |_seed| Frozen::new(ParityMemoryPolicy), &mut sink);

    let trial = &summary.trials[0];
    assert!(
        !trial.errored,
        "stateful Frozen trial errored: {:?}",
        trial.error_message
    );
    assert_eq!(trial.episodes.len(), 3, "expected 3 episodes");
    for (ep, rec) in trial.episodes.iter().enumerate() {
        assert!(
            (rec.return_value - 5.0).abs() < 1e-9,
            "episode {ep}: expected full return 5.0 (no hidden-state leak), got {}",
            rec.return_value
        );
    }
}
