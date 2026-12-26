//! [`RolloutFitness`] — scores flat policy-parameter genomes by environment
//! rollout.
//!
//! This is the RL-coupled fitness boundary for weight-only neuroevolution. A
//! population row is unflattened (via a [`ModuleReshaper`]) into a policy
//! network, the network drives one or more episodes against freshly seeded
//! environments, and the mean episode return is returned **directly** as
//! fitness (no negation): the engine is maximise-native and policy return is a
//! maximisation, so [`RolloutFitness`] declares
//! [`ObjectiveSense::Maximize`](rlevo_core::objective::ObjectiveSense::Maximize).
//!
//! # One scoring path, parallel by default
//!
//! `RolloutFitness` is, structurally, a [`ModuleEvalFn`] whose scorer happens
//! to be an environment rollout. It therefore **holds** an inner
//! `ModuleEvalFn` and delegates [`evaluate_batch`](BatchFitnessFn::evaluate_batch)
//! to it: the slice/unflatten/parallel-fan-out/collect scaffolding lives once,
//! in `rlevo-evolution`. Parallel row scoring over `rayon` is enabled by
//! default and can be toggled with [`RolloutFitness::with_parallel`].
//!
//! # Stateless Common Random Numbers (CRN)
//!
//! Each episode `k` in `0..episodes_per_eval` derives its environment seed
//! deterministically from `(seed, k)` via [`seed_stream`] under
//! [`SeedPurpose::Rollout`] (ADR 0119). Every genome row in every generation
//! therefore faces the exact same episode seed sequence, which guarantees:
//!
//! - bit-identical fitness in parallel and sequential evaluation modes;
//! - bit-identical replay across `EvolutionaryLoop::reset()`;
//! - consistent `known_fitness` comparisons inside `MemeticWrapper` and
//!   stationary `best_fitness_ever` tracking across generations.
//!
//! # Stateful policies
//!
//! The evolved module `M` carries the rollout contract via
//! [`StatefulPolicy`]: `rollout_once` calls
//! [`reset`](StatefulPolicy::reset) once at episode start and threads
//! `&mut Hidden` through the step loop, so **recurrent / memory policies are
//! first-class**. A memoryless classic-control policy is the `Hidden = ()`
//! case.
//!
//! # Observation shape
//!
//! `E: Environment` places no constraint on the observation's shape: the
//! policy maps an observation to an action through [`StatefulPolicy::act`],
//! so laying the observation out for its network is the policy's job.
//!
//! # Gradient isolation
//!
//! Rollouts are forward-only: the policy is rebuilt from each row by
//! [`ModuleReshaper::unflatten`], whose parameters never require gradients.
//! `Hidden` is a plain runtime value, never a tracked leaf.

use std::marker::PhantomData;
use std::sync::Arc;

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use rlevo_core::environment::Environment;
use rlevo_core::rand::Rng;
use rlevo_evolution::fitness::BatchFitnessFn;
use rlevo_evolution::module_eval_fn::ModuleEvalFn;
use rlevo_evolution::param_reshaper::ModuleReshaper;
use rlevo_evolution::rng::{SeedPurpose, seed_stream};

use crate::policy::StatefulPolicy;

/// Constructs a freshly seeded environment per evaluation episode.
type EnvFactory<E> = Arc<dyn Fn(u64) -> E + Send + Sync>;

/// Host-side scorer stored inside the inner [`ModuleEvalFn`].
///
/// `Box<dyn Fn>` (not `Arc`) because `Box<F>` implements `Fn` — satisfying
/// [`ModuleEvalFn`]'s `F: Fn(&M, usize) -> f32 + Send + Sync` bound — whereas
/// `Arc<F>` does not.
type RolloutScorer<M> = Box<dyn Fn(&M, usize) -> f32 + Send + Sync>;

/// Run one capped episode and return its cumulative reward in `f64`, threading
/// the policy's hidden state across the step loop.
///
/// [`StatefulPolicy::reset`] is called once at episode start; each step advances
/// the hidden state via [`StatefulPolicy::act`].
fn rollout_once<M, E>(
    module: &M,
    env_factory: &EnvFactory<E>,
    episode_seed: u64,
    max_steps: usize,
) -> f64
where
    M: StatefulPolicy<E::ObservationType, E::ActionType>,
    E: Environment,
{
    let mut env = env_factory(episode_seed);
    let mut snapshot = env.reset().expect("environment reset failed");
    let mut hidden = StatefulPolicy::reset(module);
    let mut total = 0.0_f64;
    for _ in 0..max_steps {
        if snapshot.status.is_done() {
            break;
        }
        let action = StatefulPolicy::act(module, &mut hidden, &snapshot.observation);
        snapshot = env.step(action).expect("environment step failed");
        total += f64::from(snapshot.reward.value());
    }
    total
}

/// A [`BatchFitnessFn`] that scores flat policy parameters by environment
/// rollout.
///
/// # Type Parameters
///
/// - `M`: the policy network module; must implement [`StatefulPolicy`] over
///   `E`'s observation and action types (a reactive module with
///   `Hidden = ()`).
/// - `E`: the [`Environment`] each rollout runs in.
pub struct RolloutFitness<M, E>
where
    M: Module + StatefulPolicy<E::ObservationType, E::ActionType>,
    E: Environment,
{
    inner: ModuleEvalFn<M, RolloutScorer<M>>,
    seed: u64,
    episodes_per_eval: usize,
    max_steps_per_episode: usize,
    _env: PhantomData<fn() -> E>,
}

impl<M, E> std::fmt::Debug for RolloutFitness<M, E>
where
    M: Module + StatefulPolicy<E::ObservationType, E::ActionType>,
    E: Environment,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RolloutFitness")
            .field("seed", &self.seed)
            .field("episodes_per_eval", &self.episodes_per_eval)
            .field("max_steps_per_episode", &self.max_steps_per_episode)
            .field("parallel", &self.inner.is_parallel())
            .finish_non_exhaustive()
    }
}

impl<M, E> RolloutFitness<M, E>
where
    M: Module + StatefulPolicy<E::ObservationType, E::ActionType>,
    E: Environment,
{
    /// Build a rollout-based fitness function using stateless Common Random
    /// Numbers (CRN).
    ///
    /// # Arguments
    ///
    /// - `reshaper`: reshaper whose template matches the evolved network `M`.
    /// - `env_factory`: builds a fresh `E` given a deterministic per-episode
    ///   seed derived from `(seed, episode_idx)` via [`seed_stream`].
    /// - `seed`: root seed for the CRN episode-seed sequence shared across all
    ///   genomes.
    /// - `episodes_per_eval`: episodes averaged per genome (`$\geq 1$`).
    /// - `max_steps_per_episode`: hard per-episode step cap. Required because
    ///   environments such as `CartPole` have no intrinsic terminal step limit;
    ///   the cap guarantees evaluation terminates regardless of policy skill.
    ///
    /// The policy is the module itself: `M` implements [`StatefulPolicy`], with
    /// `Hidden = ()` when it is memoryless, so there is no policy closure
    /// argument. It runs on the device its weights live on: each row is
    /// unflattened where the population tensor handed to
    /// [`evaluate_batch`](BatchFitnessFn::evaluate_batch) lives, and that call's
    /// `device` is only where the fitness tensor is uploaded.
    ///
    /// Parallel row evaluation over `rayon` is enabled by default; call
    /// [`with_parallel`](Self::with_parallel) to toggle it.
    ///
    /// # Panics
    ///
    /// Panics if `episodes_per_eval` or `max_steps_per_episode` is zero. Both
    /// are rejected at construction rather than yielding a degenerate scorer:
    /// zero episodes would divide by zero, and a zero step cap would score
    /// every genome identically at 0.
    pub fn new<FacFn>(
        reshaper: ModuleReshaper<M>,
        env_factory: FacFn,
        seed: u64,
        episodes_per_eval: usize,
        max_steps_per_episode: usize,
    ) -> Self
    where
        FacFn: Fn(u64) -> E + Send + Sync + 'static,
        M: 'static,
        E: 'static,
    {
        assert!(episodes_per_eval >= 1, "episodes_per_eval must be >= 1");
        assert!(
            max_steps_per_episode >= 1,
            "max_steps_per_episode must be >= 1"
        );
        let env_factory: EnvFactory<E> = Arc::new(env_factory);
        let scorer: RolloutScorer<M> = Box::new(move |module: &M, _row_idx: usize| -> f32 {
            #[allow(clippy::cast_precision_loss)]
            let episodes = episodes_per_eval as f64;
            let mut total = 0.0_f64;
            for episode_idx in 0..episodes_per_eval {
                let episode_seed =
                    seed_stream(seed, episode_idx as u64, SeedPurpose::Rollout).next_u64();
                total +=
                    rollout_once::<M, E>(module, &env_factory, episode_seed, max_steps_per_episode);
            }
            // Natural mean episode return — accumulated in `f64` and narrowed
            // once to `f32` (`docs/rules.md` §3). The engine is maximise-native
            // and policy return is a maximisation, so there is no hand-negation.
            #[allow(clippy::cast_possible_truncation)]
            let mean = (total / episodes) as f32;
            mean
        });
        Self {
            inner: ModuleEvalFn::new(reshaper, scorer),
            seed,
            episodes_per_eval,
            max_steps_per_episode,
            _env: PhantomData,
        }
    }

    /// Configure whether population rows are evaluated in parallel over
    /// `rayon` (`true`, the default) or sequentially on the calling thread
    /// (`false`).
    #[must_use]
    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.inner = self.inner.with_parallel(parallel);
        self
    }

    /// Whether parallel row evaluation is enabled.
    #[must_use]
    pub const fn is_parallel(&self) -> bool {
        self.inner.is_parallel()
    }
}

impl<M, E> BatchFitnessFn<Tensor<2>> for RolloutFitness<M, E>
where
    M: Module + StatefulPolicy<E::ObservationType, E::ActionType>,
    E: Environment + Send,
{
    fn evaluate_batch(&mut self, population: &Tensor<2>, device: &Device) -> Tensor<1> {
        self.inner.evaluate_batch(population, device)
    }

    fn sense(&self) -> rlevo_core::objective::ObjectiveSense {
        // Mean episode return — higher is better. Declared once, on the inner
        // ModuleEvalFn (default ObjectiveSense::Maximize).
        self.inner.sense()
    }
}
