//! Headless SAC training on [`BipedalWalker`] (`Box2D` family) recorded to a
//! Rerun `.rrd` archive with per-step reward components, course-progress
//! metrics, and 2-D episode playback.
//!
//! SAC trains for [`TRAIN_STEPS`] steps on flat terrain (`BipedalTerrain::Flat`)
//! through [`Evaluator::run_suite`], then plays [`EVAL_EPISODES`] greedy
//! evaluation episodes. [`Odometer`] wraps the learner and emits course
//! distance, speed, finish, and fall metrics through [`Agent::emit_metrics`],
//! while [`Suite::with_scene`] streams the walker's terrain, hull, legs, lidar
//! rays, foot contacts, and per-step reward components (`progress`, `control`,
//! `fall`) into the trial `.rrd` file and `.rbl` blueprint under `runs/` (or
//! `$RLEVO_RUNS_DIR` when set).
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_bipedal_walker \
//!     --features box2d,rerun --release
//! ```
//!
//! `--release` matters: 100,000 SAC steps take roughly three minutes on an
//! Apple M2 Pro in release mode and are far slower in debug builds.

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::Device;
use rand::Rng;

use rlevo_core::action::ContinuousAction;
use rlevo_core::agent::{Agent, Transition};
use rlevo_core::base::Observation;
use rlevo_core::bounds::Bounds;
use rlevo_core::environment::EpisodeStatus;
use rlevo_core::fitness::Metric;
use rlevo_core::render::SceneSource;
use rlevo_environments::box2d::bipedal_walker::{
    BipedalWalker, BipedalWalkerAction, BipedalWalkerConfig, BipedalWalkerObservation,
};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::metrics::RETURN_MEAN;
use rlevo_harness::suite::Suite;
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{MlpCritic, MlpCriticConfig};
use rlevo_reinforcement_learning::algorithms::sac::sac_agent::SacAgent;
use rlevo_reinforcement_learning::algorithms::sac::sac_config::SacTrainingConfig;
use rlevo_reinforcement_learning::algorithms::sac::sac_policy::{
    SquashedGaussianPolicyHead, SquashedGaussianPolicyHeadConfig,
};
use rlevo_rerun::{RerunConfig, RerunSink};

/// Deterministic base seed for the suite.
const SEED: u64 = 2026;
/// Environment steps SAC trains for before greedy evaluation (~3 min under `--release`).
const TRAIN_STEPS: usize = 100_000;
/// Greedy evaluation episodes played (and drawn) after training.
const EVAL_EPISODES: usize = 3;

const OBS_DIM: usize = BipedalWalkerObservation::SHAPE[0];
const ACTION_DIM: usize = BipedalWalkerAction::COMPONENTS;
const SAC_HIDDEN: usize = 128;

// Constants matching `BipedalWalker`'s default course and reward formula (ADR 0112).
// `Transition` carries the scalar reward without `SnapshotMetadata`, so
// `Odometer` reconstructs step progress from reward and action effort, mirroring
// `crates/rlevo/examples/harness/bipedal_course.rs`.
const COURSE_END: f64 = 190.0;
const PROGRESS_PAY: f32 = 130.0 / 30.0;
const CONTROL_COST: f32 = 0.028;
const FALL_PENALTY: f32 = -100.0;

const DISTANCE_MEAN: &str = "course/distance_mean";
const DISTANCE_BEST: &str = "course/distance_best";
const SPEED_BEST: &str = "course/speed_best";
const FINISHED: &str = "course/finished";
const FALLS: &str = "course/falls";

type Sac = SacAgent<
    SquashedGaussianPolicyHead,
    MlpCritic,
    BipedalWalkerObservation,
    BipedalWalkerAction,
    2,
>;

/// Builds SAC at its default configuration with a replay buffer sized to
/// [`TRAIN_STEPS`] and a squashed Gaussian actor matching the `[-1, 1]` motor
/// range.
fn build_sac(seed: u64) -> Sac {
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
    .expect("valid actor config");
    let critic = || {
        MlpCriticConfig {
            obs_dim: OBS_DIM,
            action_dim: ACTION_DIM,
            hidden: vec![SAC_HIDDEN, SAC_HIDDEN],
        }
        .try_init(&device)
        .expect("valid critic config")
    };
    let config = SacTrainingConfig {
        replay_buffer_capacity: TRAIN_STEPS,
        ..SacTrainingConfig::default()
    };
    SacAgent::new(actor, critic(), critic(), config, device).expect("valid SAC config")
}

/// Forward progress over one step (world units) and whether the step was a fall.
///
/// On a diverged step (ADR 0107) the environment returns `0.0` reward and a
/// non-finite observation; returning `(0.0, false)` avoids attributing motor
/// control cost as phantom forward progress.
fn step_progress(
    transition: &Transition<&BipedalWalkerObservation, &BipedalWalkerAction>,
) -> (f32, bool) {
    if !transition.next_obs.is_finite() {
        return (0.0, false);
    }
    let effort: f32 = transition.action.0.iter().map(|a| a.abs()).sum();
    let paid = transition.reward + CONTROL_COST * effort;
    if paid < FALL_PENALTY / 2.0 {
        ((paid - FALL_PENALTY) / PROGRESS_PAY, true)
    } else {
        (paid / PROGRESS_PAY, false)
    }
}

#[derive(Clone, Copy)]
struct EvalRun {
    distance: f64,
    seconds: f64,
    fell: bool,
}

/// Wraps a learner and emits evaluation course distance, speed, finishes, and
/// falls through [`Agent::emit_metrics`], so [`RerunSink`] records them beside
/// the harness's own return curves and SAC's update counters.
struct Odometer<L> {
    learner: L,
    dt: f64,
    training: bool,
    distance: f64,
    steps: u32,
    fell: bool,
    runs: Vec<EvalRun>,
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
            let (moved, fell) = step_progress(&transition);
            self.fell |= fell;
            self.distance += f64::from(moved);
            self.steps += 1;
        }
        self.learner.on_transition(transition, rng);
    }

    fn on_episode_end(&mut self, status: EpisodeStatus) {
        if !self.training {
            self.runs.push(EvalRun {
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

    fn emit_metrics(&self) -> Vec<Metric> {
        let mut metrics = self.learner.emit_metrics();
        if self.runs.is_empty() {
            return metrics;
        }
        let runs_len =
            f64::from(u32::try_from(self.runs.len()).expect("eval episode count fits in u32"));
        let mean = self.runs.iter().map(|r| r.distance).sum::<f64>() / runs_len;
        let best = self
            .runs
            .iter()
            .map(|r| r.distance)
            .max_by(f64::total_cmp)
            .expect("runs is non-empty");
        let speed = self
            .runs
            .iter()
            .filter(|r| r.seconds > 0.0)
            .map(|r| r.distance / r.seconds)
            .max_by(f64::total_cmp);
        let count =
            |keep: fn(&EvalRun) -> bool| self.runs.iter().filter(|r| keep(r)).count() as u64;
        metrics.extend([
            Metric::Scalar {
                name: DISTANCE_MEAN.to_string(),
                value: mean,
            },
            Metric::Scalar {
                name: DISTANCE_BEST.to_string(),
                value: best,
            },
        ]);
        if let Some(speed) = speed {
            metrics.push(Metric::Scalar {
                name: SPEED_BEST.to_string(),
                value: speed,
            });
        }
        metrics.extend([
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

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let default_env = BipedalWalkerConfig::default();
    let max_steps = default_env.max_steps;
    let suite = Suite::new("bipedal-walker-sac")
        .with_task("bipedal_walker", default_env, |cfg, seed| {
            BipedalWalker::with_config(BipedalWalkerConfig {
                seed,
                ..cfg.clone()
            })
            .expect("valid BipedalWalker config")
        })?
        .with_scene(SceneSource::scene);

    let cfg = EvaluatorConfig {
        train_steps: TRAIN_STEPS,
        num_episodes: EVAL_EPISODES,
        num_trials_per_env: 1,
        max_steps,
        base_seed: SEED,
        // One thread keeps a run repeatable: Burn's CPU backend draws its
        // initial weights from one generator per process.
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };

    let started = Instant::now();
    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "sac"))?;
    let report =
        Evaluator::new(cfg).run_suite(&suite, |seed| Odometer::new(build_sac(seed)), &mut sink);

    if let Some(trial) = report.trials.first() {
        if trial.errored {
            let why = trial.error_message.as_deref().unwrap_or("no message");
            return Err(format!("SAC trial errored: {why}").into());
        }
        let ret = trial.scalars.get(RETURN_MEAN).copied().unwrap_or(f64::NAN);
        let dist_mean = trial
            .scalars
            .get(DISTANCE_MEAN)
            .copied()
            .unwrap_or(f64::NAN);
        let dist_best = trial
            .scalars
            .get(DISTANCE_BEST)
            .copied()
            .unwrap_or(f64::NAN);
        let speed_best = trial.scalars.get(SPEED_BEST).copied().unwrap_or(f64::NAN);
        let falls = trial.counters.get(FALLS).copied().unwrap_or(0);
        println!(
            "SAC ({TRAIN_STEPS} train steps, {EVAL_EPISODES} eval episodes, {:.1}s): \
             return/mean={ret:.1}, distance/mean={dist_mean:.1}, distance/best={dist_best:.1}, \
             speed/best={speed_best:.2}, falls={falls}/{EVAL_EPISODES}",
            started.elapsed().as_secs_f64(),
        );
    }
    println!(
        "completed {} trial(s); {} file(s) written",
        report.trials.len(),
        sink.files().len(),
    );
    if let Some(instructions) = sink.viewer_instructions() {
        println!("{instructions}");
    }
    Ok(())
}
