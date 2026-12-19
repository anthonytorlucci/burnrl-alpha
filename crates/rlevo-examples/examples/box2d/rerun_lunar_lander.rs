//! [`LunarLanderDiscrete`] (`Box2D` family) recorded to a Rerun `.rrd` archive
//! through [`RerunSink`] and [`SceneSource`].
//!
//! A uniformly random policy plays [`NUM_EPISODES`] episodes capped at
//! [`MAX_STEPS_PER_EPISODE`] steps each. The rigid-body lander, legs, terrain,
//! and helipad scenes stream into the trial `.rrd` file under `runs/` (or
//! `$RLEVO_RUNS_DIR` when set).
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_lunar_lander \
//!     --features box2d,rerun
//! ```

// Exercises `LunarLanderDiscrete` (deprecated in 0.7.0); `BipedalWalker`
// replaces it in `rlevo-rerun` examples before removal in 0.8.0.
#![allow(deprecated)]

use std::path::PathBuf;

use rand::Rng;
use rand_distr::{Distribution, Uniform};

use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::Agent;
use rlevo_core::render::SceneSource;
use rlevo_environments::box2d::lunar_lander::{
    LunarLanderConfig, LunarLanderDiscrete, LunarLanderDiscreteAction, LunarLanderObservation,
};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_EPISODES: usize = 4;
const MAX_STEPS_PER_EPISODE: usize = 250;

struct RandomLanderAgent {
    dist: Uniform<usize>,
}

impl RandomLanderAgent {
    fn new() -> Self {
        Self {
            dist: Uniform::new(0, LunarLanderDiscreteAction::ACTION_COUNT)
                .expect("non-empty action set"),
        }
    }
}

impl Agent<LunarLanderObservation, LunarLanderDiscreteAction> for RandomLanderAgent {
    fn act(
        &mut self,
        _obs: &LunarLanderObservation,
        rng: &mut dyn Rng,
    ) -> LunarLanderDiscreteAction {
        LunarLanderDiscreteAction::from_index(self.dist.sample(rng))
    }
}

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let suite = Suite::new("lunar-lander")
        .with_env("lunar_lander", |seed| {
            LunarLanderDiscrete::with_config(LunarLanderConfig {
                seed,
                ..LunarLanderConfig::default()
            })
            .expect("valid config")
        })
        .with_scene(SceneSource::scene);

    let cfg = EvaluatorConfig {
        num_episodes: NUM_EPISODES,
        num_trials_per_env: 1,
        max_steps: MAX_STEPS_PER_EPISODE,
        base_seed: SEED,
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "random"))?;
    let report = Evaluator::new(cfg).run_suite(&suite, |_| RandomLanderAgent::new(), &mut sink);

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
