//! How far along `BipedalWalker`'s default course a trained walker gets,
//! measured through rlevo's evaluation harness.
//!
//! The default course runs from the spawn point at `x = 0` to the last
//! terrain point at `x = 190`, and an episode is cut after 1600 steps of
//! 1/50 s: 32 seconds. Covering it takes a mean speed of 190 / 32, about
//! 5.9 world units a second. This program trains walkers and reports the
//! speed they reach, so the two numbers can be compared.
//!
//! Two learners train under one configuration: the same environment, the
//! same seeds, the same number of training steps, the same evaluation
//! episodes. CMA-ES searches a small policy network's weights with no
//! gradient, one candidate per training episode, scored by the distance the
//! candidate covered. SAC learns by backpropagation from a replay buffer,
//! on the environment's reward. A random agent is the floor. The program
//! prints one Markdown table and one line of verdict.
//!
//! # What the harness does here
//!
//! - [`Suite`] names the environment and builds one per trial from the
//!   trial's seed.
//! - [`EvaluatorConfig::train_steps`] trains each learner through the one
//!   loop that drives an [`Agent`], then measures it over `num_episodes`
//!   evaluation episodes with exploration off.
//! - [`Evaluator::run_suite`] runs `num_trials_per_env` trials, each from
//!   its own seed, and returns a [`SuiteSummary`].
//! - [`Agent::emit_metrics`] is how a number the harness does not know
//!   about reaches the summary. The environment reports no position, so
//!   [`Odometer`] wraps a learner and works the distance out from the
//!   rewards it is shown; its metrics sit in the summary beside the
//!   harness's own `return/mean`.
//! - [`LoggingSink`] writes each trial's metrics as `tracing` events.
//!
//! # The odometer
//!
//! A step's reward is `130/30 * moved - 0.028 * effort`, with `-100` added
//! on the step of a fall: `moved` is the distance the hull moved forward
//! over the step, and `effort` is the sum of the four motor commands'
//! sizes. So the distance a step covered is `(reward + 0.028 * effort) *
//! 30/130`, once the fall's penalty is taken back out, and an episode's
//! distance is their sum.
//!
//! # Running
//!
//! ```text
//! cargo run --release -p rlevo --example bipedal_course
//! ```
//!
//! At the constants below it takes about fourteen minutes on an Apple M2
//! Pro, nearly all of it SAC's.
//!
//! # Reading the result
//!
//! The table is a lower bound on what a walker can do, not a verdict on the
//! course: it gives the speed these learners reached at this budget. On
//! one seed, SAC walked 100 units of the course at this budget without a
//! fall, at 3.1 units a second, and 131 units at twice the budget, at 4.1.
//! CMA-ES over this small network learns to stay up and little more. Raise
//! `TRAIN_STEPS` to look further, and `TRIALS` before reading much into a
//! difference between rows.

use std::time::Instant;

use rlevo::burn::module::Module;
use rlevo::burn::nn::{Linear, LinearConfig};
use rlevo::burn::tensor::{Device, Tensor, TensorData, activation};
use rlevo::core::bounds::Bounds;
use rlevo::core::fitness::Metric;
use rlevo::core::rand::SeedableRng;
use rlevo::core::rand::rngs::StdRng;
use rlevo::envs::box2d::bipedal_walker::{
    BipedalWalker, BipedalWalkerAction, BipedalWalkerConfig, BipedalWalkerObservation,
};
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig, CmaEsState};
use rlevo::evo::fitness::sanitize_fitness_tensor;
use rlevo::evo::param_reshaper::ModuleReshaper;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::metrics::RETURN_MEAN;
use rlevo::harness::sink::logging::LoggingSink;
use rlevo::harness::suite::Suite;
use rlevo::harness::summary::SuiteSummary;
use rlevo::prelude::{
    Agent, ContinuousAction, EpisodeStatus, HostRow, Observation, Rng, RngExt, Strategy, Transition,
};
use rlevo::rl::algorithms::ddpg::ddpg_model::{MlpCritic, MlpCriticConfig};
use rlevo::rl::algorithms::sac::sac_agent::SacAgent;
use rlevo::rl::algorithms::sac::sac_config::SacTrainingConfig;
use rlevo::rl::algorithms::sac::sac_policy::{
    SquashedGaussianPolicyHead, SquashedGaussianPolicyHeadConfig,
};

/// Environment steps every learner trains for before it is measured.
const TRAIN_STEPS: usize = 200_000;
/// Independent trials per learner, each from its own seed.
const TRIALS: usize = 2;
/// Evaluation episodes per trial, after training.
const EVAL_EPISODES: usize = 5;
/// The observation's width and the action's, as the environment's types
/// declare them: a change to either is a change here, at build time.
const OBS_DIM: usize = BipedalWalkerObservation::SHAPE[0];
const ACTION_DIM: usize = BipedalWalkerAction::COMPONENTS;
/// Width of the evolved policy's hidden layer.
const EVOLVED_HIDDEN: usize = 16;
/// Width of the hidden layers of SAC's actor and critics.
const SAC_HIDDEN: usize = 128;

// The four constants below repeat values the environment keeps private, and
// nothing ties them to it. If the environment's change, these must change
// with them or the table measures the wrong thing. The course's end is
// `TERRAIN_END_X` in `rlevo-environments/src/box2d/bipedal_walker/terrain.rs`.
// The reward's weights are `PROGRESS_WEIGHT`, `CONTROL_WEIGHT` and
// `FALL_PENALTY` in `env.rs` beside it, which ADR 0112 sets.

/// Where the default course ends: the last terrain point's `x`. The walker
/// spawns at `x = 0`.
const COURSE_END: f64 = 190.0;
/// What a world unit of forward progress adds to a step's reward.
const PROGRESS_PAY: f32 = 130.0 / 30.0;
/// What a motor at full strength takes from a step's reward.
const CONTROL_COST: f32 = 0.028;
/// What a fall adds to its step's reward.
const FALL_PENALTY: f32 = -100.0;

/// The metrics [`Odometer`] reports, over a trial's evaluation episodes.
const DISTANCE_MEAN: &str = "course/distance_mean";
const DISTANCE_BEST: &str = "course/distance_best";
const SPEED_BEST: &str = "course/speed_best";
const FINISHED: &str = "course/finished";
const FALLS: &str = "course/falls";
/// The counter [`NeuroevolutionAgent`] reports its completed generations
/// under.
const GENERATIONS: &str = "neuroevolution/generations";

/// The configuration every row runs under. An episode's step cap is the
/// environment's own.
fn config() -> EvaluatorConfig {
    EvaluatorConfig {
        train_steps: TRAIN_STEPS,
        num_episodes: EVAL_EPISODES,
        num_trials_per_env: TRIALS,
        max_steps: BipedalWalkerConfig::default().max_steps,
        base_seed: 2026,
        // One thread keeps a run repeatable: Burn's CPU backend draws its
        // initial weights from one generator per process.
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    }
}

/// The default walker on its default, flat course, seeded by the trial.
fn walker(seed: u64) -> BipedalWalker {
    BipedalWalker::with_config(BipedalWalkerConfig {
        seed,
        ..BipedalWalkerConfig::default()
    })
    .expect("the default BipedalWalker configuration is valid")
}

/// The mean speed that covers the course before the step cap, in world
/// units a second.
fn speed_needed() -> f64 {
    let config = BipedalWalkerConfig::default();
    #[allow(clippy::cast_precision_loss)]
    let seconds = config.max_steps as f64 * f64::from(config.dt);
    COURSE_END / seconds
}

/// The distance the hull moved forward over one step, in world units, and
/// whether the step was a fall: the step's reward with the control cost and
/// the fall's penalty taken back out, over what a unit of progress pays.
fn progress(
    transition: &Transition<&BipedalWalkerObservation, &BipedalWalkerAction>,
) -> (f32, bool) {
    let effort: f32 = transition.action.0.iter().map(|a| a.abs()).sum();
    let paid = transition.reward + CONTROL_COST * effort;
    // No step moves the hull ten units backwards, so a payment that low is
    // a fall's penalty.
    if paid < FALL_PENALTY / 2.0 {
        ((paid - FALL_PENALTY) / PROGRESS_PAY, true)
    } else {
        (paid / PROGRESS_PAY, false)
    }
}

/// One evaluation episode, as the odometer saw it.
#[derive(Clone, Copy)]
struct Run {
    distance: f64,
    seconds: f64,
    fell: bool,
}

/// Wraps a learner and measures how far each evaluation episode carried the
/// hull, from the rewards the harness shows it. Training episodes are not
/// measured: the harness reports evaluation, and so does this.
struct Odometer<L> {
    learner: L,
    dt: f64,
    training: bool,
    /// The episode in progress.
    distance: f64,
    steps: u32,
    fell: bool,
    /// The evaluation episodes that have ended.
    runs: Vec<Run>,
}

impl<L> Odometer<L> {
    fn new(learner: L) -> Self {
        Self {
            learner,
            dt: f64::from(BipedalWalkerConfig::default().dt),
            training: false,
            distance: 0.0,
            steps: 0,
            fell: false,
            runs: Vec::new(),
        }
    }
}

impl<L> Agent<BipedalWalkerObservation, BipedalWalkerAction> for Odometer<L>
where
    L: Agent<BipedalWalkerObservation, BipedalWalkerAction>,
{
    fn act(&mut self, obs: &BipedalWalkerObservation, rng: &mut dyn Rng) -> BipedalWalkerAction {
        self.learner.act(obs, rng)
    }

    fn on_transition(
        &mut self,
        transition: Transition<&BipedalWalkerObservation, &BipedalWalkerAction>,
        rng: &mut dyn Rng,
    ) {
        if !self.training {
            let (moved, fell) = progress(&transition);
            self.fell |= fell;
            self.distance += f64::from(moved);
            self.steps += 1;
        }
        self.learner.on_transition(transition, rng);
    }

    fn on_episode_end(&mut self, status: EpisodeStatus) {
        if !self.training {
            self.runs.push(Run {
                distance: self.distance,
                seconds: f64::from(self.steps) * self.dt,
                fell: self.fell,
            });
            (self.distance, self.steps, self.fell) = (0.0, 0, false);
        }
        self.learner.on_episode_end(status);
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        (self.distance, self.steps, self.fell) = (0.0, 0, false);
        self.learner.set_training(training);
    }

    /// The learner's own metrics, then the course's: totals and values of
    /// the trial so far, as every read of an agent's metrics is.
    fn emit_metrics(&self) -> Vec<Metric> {
        let mut metrics = self.learner.emit_metrics();
        if self.runs.is_empty() {
            return metrics;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = self.runs.iter().map(|r| r.distance).sum::<f64>() / self.runs.len() as f64;
        let best = self
            .runs
            .iter()
            .map(|r| r.distance)
            .fold(f64::NEG_INFINITY, f64::max);
        let speed = self
            .runs
            .iter()
            .filter(|r| r.seconds > 0.0)
            .map(|r| r.distance / r.seconds)
            .fold(f64::NEG_INFINITY, f64::max);
        let count = |keep: fn(&Run) -> bool| self.runs.iter().filter(|r| keep(r)).count() as u64;
        metrics.extend([
            Metric::Scalar {
                name: DISTANCE_MEAN.to_string(),
                value: mean,
            },
            Metric::Scalar {
                name: DISTANCE_BEST.to_string(),
                value: best,
            },
            Metric::Scalar {
                name: SPEED_BEST.to_string(),
                value: speed,
            },
            Metric::Counter {
                name: FINISHED.to_string(),
                count: count(|r| !r.fell && r.distance >= COURSE_END),
            },
            Metric::Counter {
                name: FALLS.to_string(),
                count: count(|r| r.fell),
            },
        ]);
        metrics
    }
}

/// The policy whose weights evolve: `OBS_DIM -> EVOLVED_HIDDEN ->
/// ACTION_DIM`, tanh throughout, so every output is a valid motor target.
#[derive(Module, Debug)]
struct PolicyNet {
    l1: Linear,
    l2: Linear,
}

impl PolicyNet {
    fn new(device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(OBS_DIM, EVOLVED_HIDDEN).init(device),
            l2: LinearConfig::new(EVOLVED_HIDDEN, ACTION_DIM).init(device),
        }
    }

    fn act(&self, obs: &BipedalWalkerObservation) -> BipedalWalkerAction {
        let mut row = Vec::with_capacity(OBS_DIM);
        obs.write_host_row(&mut row);
        let x =
            Tensor::<2>::from_data(TensorData::new(row, [1, OBS_DIM]), &self.l1.weight.device());
        let h = activation::tanh(self.l1.forward(x));
        let out = activation::tanh(self.l2.forward(h))
            .into_data()
            .try_into_vec::<f32>()
            .expect("the policy's output reads back as f32");
        // tanh rounds to exactly 1.0 for a large input, which is in range.
        BipedalWalkerAction([out[0], out[1], out[2], out[3]])
    }
}

/// CMA-ES over [`PolicyNet`]'s flattened weights, as an agent the harness
/// trains: one candidate per training episode, one `tell` per population.
/// Evaluation plays the search distribution's mean.
///
/// A candidate's fitness is the distance its episode covered, not the
/// episode's return. A fitness is the searcher's to choose, and distance is
/// what this program asks about. Scored by return, the search settles on a
/// walker that stands still: that scores better than any fall, and the
/// search does not leave it.
struct NeuroevolutionAgent {
    strategy: CmaEs,
    config: CmaEsConfig,
    reshaper: ModuleReshaper<PolicyNet>,
    /// The state `ask` returned with the population; `tell` takes it back.
    asked: CmaEsState,
    population: Tensor<2>,
    /// Distances of the candidates that have played so far, in row order.
    distances: Vec<f32>,
    episode_distance: f32,
    /// The network acting in training: the candidate now being scored.
    candidate: PolicyNet,
    /// The network acting in evaluation: the distribution's mean.
    mean: PolicyNet,
    /// Every draw `ask` and `tell` make comes from here, seeded by the trial.
    rng: StdRng,
    device: Device,
    training: bool,
    generations: u64,
}

impl NeuroevolutionAgent {
    fn new(seed: u64) -> Self {
        let device = Device::flex();
        let reshaper = ModuleReshaper::new(PolicyNet::new(&device));
        let mut config = CmaEsConfig::default_for(reshaper.num_params());
        // CMA-ES samples its first mean uniformly in `bounds`; small initial
        // weights keep the first policies away from saturating tanh.
        config.bounds = Bounds::new(-0.5, 0.5);
        config.initial_sigma = 0.5;
        let strategy = CmaEs::new();
        let mut rng = StdRng::seed_from_u64(seed);
        let state = strategy.init(&config, &mut rng, &device);
        let (population, asked) = strategy.ask(&config, &state, &mut rng, &device);
        let candidate = row(&reshaper, &population, 0);
        let mean = mean(&reshaper, &state, &device);
        Self {
            strategy,
            config,
            reshaper,
            asked,
            population,
            distances: Vec::new(),
            episode_distance: 0.0,
            candidate,
            mean,
            rng,
            device,
            training: false,
            generations: 0,
        }
    }

    /// Scores the population, tells CMA-ES, and asks it for the next one.
    /// The agent drives `ask` and `tell` itself, so it sanitises the fitness
    /// itself, as a loop would; further is better, so nothing is negated.
    fn next_generation(&mut self) {
        let n = self.distances.len();
        let scores = Tensor::<1>::from_data(
            TensorData::new(std::mem::take(&mut self.distances), [n]),
            &self.device,
        );
        let (state, _metrics) = self.strategy.tell(
            &self.config,
            self.population.clone(),
            sanitize_fitness_tensor(scores),
            self.asked.clone(),
            &mut self.rng,
        );
        let (population, asked) =
            self.strategy
                .ask(&self.config, &state, &mut self.rng, &self.device);
        self.mean = mean(&self.reshaper, &state, &self.device);
        self.asked = asked;
        self.population = population;
        self.generations += 1;
    }
}

/// Row `index` of `population`, as a network.
fn row(reshaper: &ModuleReshaper<PolicyNet>, population: &Tensor<2>, index: usize) -> PolicyNet {
    let n = reshaper.num_params();
    reshaper.unflatten(
        population
            .clone()
            .slice([index..index + 1, 0..n])
            .reshape([n]),
    )
}

/// The mean of the search distribution, as a network.
fn mean(reshaper: &ModuleReshaper<PolicyNet>, state: &CmaEsState, device: &Device) -> PolicyNet {
    let weights = state.mean().to_vec();
    let n = weights.len();
    reshaper.unflatten(Tensor::<1>::from_data(
        TensorData::new(weights, [n]),
        device,
    ))
}

impl Agent<BipedalWalkerObservation, BipedalWalkerAction> for NeuroevolutionAgent {
    fn act(&mut self, obs: &BipedalWalkerObservation, _rng: &mut dyn Rng) -> BipedalWalkerAction {
        if self.training {
            self.candidate.act(obs)
        } else {
            self.mean.act(obs)
        }
    }

    fn on_transition(
        &mut self,
        transition: Transition<&BipedalWalkerObservation, &BipedalWalkerAction>,
        _rng: &mut dyn Rng,
    ) {
        if self.training {
            self.episode_distance += progress(&transition).0;
        }
    }

    /// The episode's distance is the candidate's fitness. The next candidate
    /// plays the next episode; after the last one, the next generation.
    fn on_episode_end(&mut self, _status: EpisodeStatus) {
        if !self.training {
            return;
        }
        self.distances
            .push(std::mem::take(&mut self.episode_distance));
        if self.distances.len() == self.config.pop_size {
            self.next_generation();
        }
        self.candidate = row(&self.reshaper, &self.population, self.distances.len());
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.episode_distance = 0.0;
    }

    fn emit_metrics(&self) -> Vec<Metric> {
        vec![Metric::Counter {
            name: GENERATIONS.to_string(),
            count: self.generations,
        }]
    }
}

/// An agent whose motor targets are uniform noise: the floor.
struct Random;

impl Agent<BipedalWalkerObservation, BipedalWalkerAction> for Random {
    fn act(&mut self, _obs: &BipedalWalkerObservation, rng: &mut dyn Rng) -> BipedalWalkerAction {
        BipedalWalkerAction(std::array::from_fn(|_| rng.random_range(-1.0..=1.0)))
    }
}

type Sac = SacAgent<
    SquashedGaussianPolicyHead,
    MlpCritic,
    BipedalWalkerObservation,
    BipedalWalkerAction,
    2,
>;

/// SAC at its default configuration but for a smaller replay buffer, with
/// an actor whose actions fill the motors' range.
fn sac(seed: u64) -> Sac {
    let device = Device::flex();
    device.seed(seed);
    let actor = SquashedGaussianPolicyHeadConfig {
        obs_dim: OBS_DIM,
        hidden: SAC_HIDDEN,
        action_dim: ACTION_DIM,
        log_std: Bounds::new(-5.0, 2.0),
        action_scale: 1.0,
        action_bias: 0.0,
    }
    .try_init(&device)
    .expect("the actor's sizes are valid");
    let critic = || {
        MlpCriticConfig {
            obs_dim: OBS_DIM,
            action_dim: ACTION_DIM,
            hidden: vec![SAC_HIDDEN, SAC_HIDDEN],
        }
        .try_init(&device)
        .expect("the critic's sizes are valid")
    };
    let config = SacTrainingConfig {
        replay_buffer_capacity: TRAIN_STEPS,
        ..SacTrainingConfig::default()
    };
    SacAgent::new(actor, critic(), critic(), config, device.clone())
        .expect("the SAC configuration is valid")
}

/// What a learner's trials say about the course.
struct Row {
    line: String,
    speed_best: f64,
    finished: u64,
}

/// One row of the table: the learner's mean evaluation return and distance
/// over its trials, the best distance and speed of any evaluation episode,
/// how those episodes ended, and how long the trials took.
fn table_row(
    name: &str,
    updates: &str,
    summary: &SuiteSummary,
    seconds: f64,
) -> Result<Row, String> {
    let (mut returns, mut distance) = (0.0, 0.0);
    let (mut distance_best, mut speed_best) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut finished, mut falls, mut episodes) = (0, 0, 0);
    for trial in &summary.trials {
        if trial.errored {
            let why = trial.error_message.as_deref().unwrap_or("no message");
            return Err(format!("{name}: a trial errored: {why}"));
        }
        returns += trial.scalars[RETURN_MEAN];
        distance += trial.scalars[DISTANCE_MEAN];
        distance_best = distance_best.max(trial.scalars[DISTANCE_BEST]);
        speed_best = speed_best.max(trial.scalars[SPEED_BEST]);
        finished += trial.counters[FINISHED];
        falls += trial.counters[FALLS];
        episodes += trial.episodes.len();
    }
    #[allow(clippy::cast_precision_loss)]
    let trials = summary.trials.len() as f64;
    let line = format!(
        "| {name} | {updates} | {:.1} | {:.1} | {distance_best:.1} | {speed_best:.2} | \
         {finished}/{episodes} | {falls}/{episodes} | {seconds:.0} |",
        returns / trials,
        distance / trials,
    );
    Ok(Row {
        line,
        speed_best,
        finished,
    })
}

/// A counter every trial of `summary` reported, averaged over the trials.
fn counter(summary: &SuiteSummary, name: &str) -> u64 {
    let total: u64 = summary
        .trials
        .iter()
        .map(|t| t.counters.get(name).copied().unwrap_or(0))
        .sum();
    total / summary.trials.len().max(1) as u64
}

fn main() -> Result<(), String> {
    let suite = Suite::new("bipedal-course").with_env("BipedalWalker", walker);
    let evaluator = Evaluator::new(config());
    let mut sink = LoggingSink::new();
    let needed = speed_needed();

    println!(
        "BipedalWalker, flat terrain, {TRAIN_STEPS} training steps per trial, then \
         {EVAL_EPISODES} evaluation episodes; {TRIALS} trials per learner."
    );
    println!(
        "The course is {COURSE_END} long and an episode is {} steps: covering it takes \
         {needed:.2} units a second.",
        config().max_steps
    );
    println!();
    println!(
        "| learner | updates | return/mean | distance/mean | distance/best | speed/best | \
         finished | fell | seconds |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");

    let mut rows = Vec::new();

    let start = Instant::now();
    let random = evaluator.run_suite(&suite, |_seed| Odometer::new(Random), &mut sink);
    let row = table_row("random", "none", &random, start.elapsed().as_secs_f64())?;
    println!("{}", row.line);
    rows.push(row);

    let start = Instant::now();
    let evolution = evaluator.run_suite(
        &suite,
        |seed| Odometer::new(NeuroevolutionAgent::new(seed)),
        &mut sink,
    );
    let generations = format!("{} generations", counter(&evolution, GENERATIONS));
    let row = table_row(
        "CMA-ES (no gradient)",
        &generations,
        &evolution,
        start.elapsed().as_secs_f64(),
    )?;
    println!("{}", row.line);
    rows.push(row);

    let start = Instant::now();
    let gradient = evaluator.run_suite(&suite, |seed| Odometer::new(sac(seed)), &mut sink);
    let updates = format!("{} gradient steps", counter(&gradient, "rl/critic_updates"));
    let row = table_row("SAC", &updates, &gradient, start.elapsed().as_secs_f64())?;
    println!("{}", row.line);
    rows.push(row);

    let fastest = rows
        .iter()
        .map(|r| r.speed_best)
        .fold(f64::NEG_INFINITY, f64::max);
    let finished: u64 = rows.iter().map(|r| r.finished).sum();
    println!();
    if finished > 0 {
        println!("{finished} evaluation episodes covered the course.");
    } else {
        println!(
            "No evaluation episode covered the course. The fastest moved at {fastest:.2} \
             units a second, {:.0}% of the {needed:.2} the course takes.",
            100.0 * fastest / needed
        );
    }
    Ok(())
}
