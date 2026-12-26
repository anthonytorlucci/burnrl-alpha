//! Seam-level tests for the stateful `RolloutFitness` rollout.
//!
//! These exercise the `StatefulPolicy` threading and the `ModuleEvalFn`
//! delegation through the **public** `RolloutFitness` API:
//!
//! - hidden state is threaded across the step loop, and a memory policy beats a
//!   reactive one on a fixture where reactivity provably caps the score;
//! - `reset` re-zeros the hidden state per episode (no cross-episode leakage);
//! - `evaluate_batch` delegation preserves shape and `episodes_per_eval`
//!   averaging;
//! - a recurrent GRU policy (`Hidden = Tensor<2>`) is hosted end-to-end on
//!   the production seam against the real `SantaFeAnt` POMDP, and its recurrence
//!   is load-bearing (the `recurrence_carries_state` assertion, on the seam).
//!
//! `AlternatingEnv` is a tiny deterministic fixture; it reuses the canonical
//! `SantaFeAntObservation` / `SantaFeAntAction` types so no bespoke serde-bound
//! observation is introduced.

use burn::module::Module;
use burn::nn::gru::{Gru, GruConfig};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Device, Tensor};

use rlevo_core::action::DiscreteAction;
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use rlevo_environments::classic::{SantaFeAnt, SantaFeAntAction, SantaFeAntObservation};
use rlevo_evolution::fitness::BatchFitnessFn;
use rlevo_evolution::param_reshaper::ModuleReshaper;
use rlevo_hybrid::{RolloutFitness, StatefulPolicy};

type Dev = Device;

/// GRU hidden width for the recurrent-policy tests (small for speed).
const H: usize = 4;

fn device() -> Dev {
    Device::flex()
}

// ---------------------------------------------------------------------------
// AlternatingEnv — a tiny deterministic fixture.
//
// Reward is +1 iff the action index parity matches the step parity. A reactive
// (constant-action) policy can therefore match at most every other step, while
// a memory policy that alternates its action can match them all. Observation is
// constant, so reactivity genuinely caps the achievable score.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AlternatingEnv {
    steps: usize,
    max_steps: usize,
}

impl AlternatingEnv {
    fn new(max_steps: usize) -> Self {
        Self {
            steps: 0,
            max_steps,
        }
    }
}

impl Environment for AlternatingEnv {
    type ObservationType = SantaFeAntObservation;
    type ActionType = SantaFeAntAction;

    fn reset(&mut self) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        self.steps = 0;
        Ok(Snapshot::running(
            SantaFeAntObservation { food_ahead: false },
            ScalarReward::new(0.0),
        ))
    }

    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        let matches = action.to_index() % 2 == self.steps % 2;
        let reward = ScalarReward::new(if matches { 1.0 } else { 0.0 });
        self.steps += 1;
        let obs = SantaFeAntObservation { food_ahead: false };
        let snapshot = if self.steps >= self.max_steps {
            Snapshot::terminated(obs, reward)
        } else {
            Snapshot::running(obs, reward)
        };
        Ok(snapshot)
    }
}

// ---------------------------------------------------------------------------
// Policies for AlternatingEnv.
// ---------------------------------------------------------------------------

/// Memory policy: emits action `Move`/`TurnLeft` by the parity of a step
/// counter threaded as `Hidden`, ignoring the (constant) observation.
#[derive(Module, Debug)]
struct AlternatingPolicy {
    // Never read by `act`, but read by the `Module` derive — present so the
    // module has flattenable parameters for the reshaper to round-trip.
    w: Linear,
}

impl AlternatingPolicy {
    fn new(device: &Device) -> Self {
        Self {
            w: LinearConfig::new(1, 1).init(device),
        }
    }
}

impl StatefulPolicy<SantaFeAntObservation, SantaFeAntAction> for AlternatingPolicy {
    type Hidden = usize;

    fn reset(&self) -> usize {
        0
    }

    fn act(&self, hidden: &mut usize, _obs: &SantaFeAntObservation) -> SantaFeAntAction {
        let action = SantaFeAntAction::from_index(*hidden % 2);
        *hidden += 1;
        action
    }
}

/// Reactive baseline: always `Move` (index 0), regardless of observation.
#[derive(Module, Debug)]
struct ConstantPolicy {
    w: Linear,
}

impl ConstantPolicy {
    fn new(device: &Device) -> Self {
        Self {
            w: LinearConfig::new(1, 1).init(device),
        }
    }
}

impl StatefulPolicy<SantaFeAntObservation, SantaFeAntAction> for ConstantPolicy {
    type Hidden = ();

    fn reset(&self) {}

    fn act(&self, _hidden: &mut (), _obs: &SantaFeAntObservation) -> SantaFeAntAction {
        SantaFeAntAction::Move
    }
}

/// Score a single genome (all-zero weights — these policies ignore their
/// weights) through the refactored `RolloutFitness` and return its fitness.
fn score_one<M>(template: M, env_max: usize, episodes: usize) -> f32
where
    M: Module + StatefulPolicy<SantaFeAntObservation, SantaFeAntAction> + 'static,
{
    let dev = device();
    let reshaper = ModuleReshaper::new(template);
    let num_params = reshaper.num_params();
    let mut fitness = RolloutFitness::new(
        reshaper,
        move |_seed| AlternatingEnv::new(env_max),
        0,
        episodes,
        env_max,
    );
    let pop = Tensor::<2>::zeros([1, num_params], &dev);
    let out = fitness.evaluate_batch(&pop, &dev);
    out.into_data().try_into_vec::<f32>().unwrap()[0]
}

#[test]
fn hidden_state_is_threaded_and_memory_beats_reactive() {
    let dev = device();
    // env_max = 6: the alternating memory policy matches every step (6); the
    // reactive constant policy matches only the even steps (3).
    let alt = score_one(AlternatingPolicy::new(&dev), 6, 1);
    let con = score_one(ConstantPolicy::new(&dev), 6, 1);
    approx::assert_relative_eq!(alt, 6.0, epsilon = 1e-6);
    approx::assert_relative_eq!(con, 3.0, epsilon = 1e-6);
    assert!(
        alt > con,
        "threaded memory policy ({alt}) must beat the reactive baseline ({con})"
    );
}

#[test]
fn reset_rezeros_hidden_per_episode() {
    // Odd episode length (5) makes cross-episode hidden leakage detectable: a
    // leaked counter would enter episode 2 at the wrong parity and lose reward.
    // A correct per-episode reset scores the full 5 in each of the 2 episodes.
    let dev = device();
    let mean = score_one(AlternatingPolicy::new(&dev), 5, 2);
    approx::assert_relative_eq!(mean, 5.0, epsilon = 1e-6);
}

#[test]
fn evaluate_batch_preserves_shape_and_averaging() {
    // Delegation to the inner ModuleEvalFn: 3 rows in → 3 fitnesses out,
    // each the mean over episodes_per_eval. env_max = 4 → 4 per episode; mean
    // over 2 episodes = 4.
    let dev = device();
    let reshaper = ModuleReshaper::new(AlternatingPolicy::new(&dev));
    let num_params = reshaper.num_params();
    let mut fitness = RolloutFitness::new(reshaper, |_seed| AlternatingEnv::new(4), 0, 2, 4);
    let pop = Tensor::<2>::zeros([3, num_params], &dev);
    let out = fitness.evaluate_batch(&pop, &dev);
    let values = out.into_data().try_into_vec::<f32>().unwrap();
    assert_eq!(values.len(), 3);
    for v in values {
        approx::assert_relative_eq!(v, 4.0, epsilon = 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Recurrent GRU policy on the real SantaFeAnt POMDP — acceptance proof that the
// seam hosts a memory policy, the AntPolicy shape lifted onto the production
// StatefulPolicy contract.
// ---------------------------------------------------------------------------

fn argmax3(logits: &[f32; 3]) -> usize {
    let mut best = 0;
    for i in 1..3 {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

/// `Gru(1 -> H) -> Linear(H -> 3)`; the hidden state is a runtime
/// `Tensor<2>` threaded by the rollout, never stored in the module.
#[derive(Module, Debug)]
struct GruPolicy {
    gru: Gru,
    head: Linear,
}

impl GruPolicy {
    fn new(device: &Device) -> Self {
        Self {
            gru: GruConfig::new(1, H, true).init(device),
            head: LinearConfig::new(H, 3).with_bias(true).init(device),
        }
    }

    /// Forward one step, mutating the hidden state, and return the 3 action
    /// logits. Shared by `act` and the recurrence test.
    fn forward_logits(&self, food_ahead: bool, h: &mut Tensor<2>, device: &Device) -> [f32; 3] {
        let v: f32 = if food_ahead { 1.0 } else { 0.0 };
        let x = Tensor::<3>::from_floats([[[v]]], device);
        let out = self.gru.forward(x, Some(h.clone())); // [1, 1, H]
        let new_h = out.reshape([1, H]); // [1, H]
        let logits = self.head.forward(new_h.clone()); // [1, 3]
        *h = new_h;
        let data = logits.into_data().try_into_vec::<f32>().unwrap();
        [data[0], data[1], data[2]]
    }
}

impl StatefulPolicy<SantaFeAntObservation, SantaFeAntAction> for GruPolicy {
    type Hidden = Tensor<2>;

    fn reset(&self) -> Tensor<2> {
        Tensor::zeros([1, H], &self.head.weight.device())
    }

    fn act(&self, hidden: &mut Tensor<2>, obs: &SantaFeAntObservation) -> SantaFeAntAction {
        let logits = self.forward_logits(obs.food_ahead, hidden, &self.head.weight.device());
        SantaFeAntAction::from_index(argmax3(&logits))
    }
}

#[test]
fn gru_recurrence_is_load_bearing_on_the_seam() {
    // The `recurrence_carries_state` assertion, on the production seam:
    // the same percept with different prior hidden states yields different
    // logits — impossible for a reactive map.
    let dev = device();
    let policy = GruPolicy::new(&dev);
    let mut h_zero = StatefulPolicy::<SantaFeAntObservation, SantaFeAntAction>::reset(&policy);
    let mut h_warm = Tensor::<2>::ones([1, H], &dev) * 0.5;
    let from_zero = policy.forward_logits(false, &mut h_zero, &dev);
    let from_warm = policy.forward_logits(false, &mut h_warm, &dev);
    let differs = (0..3).any(|i| (from_zero[i] - from_warm[i]).abs() > 1e-6);
    assert!(differs, "GRU hidden state did not influence the output");
}

#[test]
fn rollout_fitness_hosts_recurrent_gru_on_santa_fe() {
    // End-to-end: RolloutFitness<_, GruPolicy, SantaFeAnt> reconstructs a
    // recurrent module per row and drives it across the POMDP rollout, threading
    // the Tensor<2> hidden state. Just a correctness/hosting smoke test (a
    // zero genome is not evolved), so assert a finite, in-range pellet count.
    let dev = device();
    let reshaper = ModuleReshaper::new(GruPolicy::new(&dev));
    let num_params = reshaper.num_params();
    let mut fitness = RolloutFitness::new(reshaper, |_seed| SantaFeAnt::default(), 0, 1, 50);
    let pop = Tensor::<2>::zeros([2, num_params], &dev);
    let out = fitness.evaluate_batch(&pop, &dev);
    let values = out.into_data().try_into_vec::<f32>().unwrap();
    assert_eq!(values.len(), 2);
    for pellets in values {
        assert!(
            (0.0..=89.0).contains(&pellets),
            "pellet count {pellets} out of range [0, 89]"
        );
    }
}

// ---------------------------------------------------------------------------
// Parallel CRN scoring determinism & replay tests (ADR 0119).
// ---------------------------------------------------------------------------

/// Seeded environment whose per-step reward depends on both the episode seed
/// and the chosen action index, so any seed mismatch or thread-order drift
/// changes the episode return immediately.
#[derive(Debug, Clone)]
struct SeededStochasticEnv {
    seed: u64,
    step: usize,
    max_steps: usize,
}

impl SeededStochasticEnv {
    fn new(seed: u64, max_steps: usize) -> Self {
        Self {
            seed,
            step: 0,
            max_steps,
        }
    }
}

impl Environment for SeededStochasticEnv {
    type ObservationType = SantaFeAntObservation;
    type ActionType = SantaFeAntAction;

    fn reset(&mut self) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        self.step = 0;
        let obs = SantaFeAntObservation {
            food_ahead: (self.seed & 1) == 1,
        };
        Ok(Snapshot::running(obs, ScalarReward::new(0.0)))
    }

    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        let mixed = self
            .seed
            .wrapping_add((self.step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        #[allow(clippy::cast_precision_loss)]
        let base = ((mixed >> 40) % 100) as f32 * 0.01;
        #[allow(clippy::cast_precision_loss)]
        let reward = ScalarReward::new(base + (action.to_index() as f32) * 0.5);
        self.step += 1;
        let obs = SantaFeAntObservation {
            food_ahead: ((mixed >> 8) & 1) == 1,
        };
        if self.step >= self.max_steps {
            Ok(Snapshot::terminated(obs, reward))
        } else {
            Ok(Snapshot::running(obs, reward))
        }
    }
}

/// Linear reactive policy whose action depends on its weights, so distinct
/// genome rows produce distinct actions.
#[derive(Module, Debug)]
struct WeightedAntPolicy {
    w: Linear,
}

impl WeightedAntPolicy {
    fn new(device: &Device) -> Self {
        Self {
            w: LinearConfig::new(1, 3).init(device),
        }
    }
}

impl StatefulPolicy<SantaFeAntObservation, SantaFeAntAction> for WeightedAntPolicy {
    type Hidden = ();

    fn reset(&self) {}

    fn act(&self, _hidden: &mut (), obs: &SantaFeAntObservation) -> SantaFeAntAction {
        let v = if obs.food_ahead { 1.0_f32 } else { -1.0_f32 };
        let x = Tensor::<2>::from_floats([[v]], &self.w.weight.device());
        let logits = self
            .w
            .forward(x)
            .into_data()
            .try_into_vec::<f32>()
            .expect("logits host-read");
        SantaFeAntAction::from_index(argmax3(&[logits[0], logits[1], logits[2]]))
    }
}

#[test]
fn parallel_and_sequential_rollout_fitness_are_bit_identical_on_seeded_env() {
    let dev = device();
    let reshaper = ModuleReshaper::new(WeightedAntPolicy::new(&dev));
    let num_params = reshaper.num_params();
    let pop_size = 16_usize;
    #[allow(clippy::cast_precision_loss)]
    let flat: Vec<f32> = (0..pop_size * num_params)
        .map(|i| ((i * 7) % 19) as f32 - 9.0)
        .collect();
    let pop = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(flat, [pop_size, num_params]),
        &dev,
    );

    let mut par = RolloutFitness::new(
        reshaper.clone(),
        |seed| SeededStochasticEnv::new(seed, 5),
        99,
        4,
        5,
    );
    assert!(par.is_parallel(), "RolloutFitness must default to parallel");
    let mut seq = RolloutFitness::new(
        reshaper.clone(),
        |seed| SeededStochasticEnv::new(seed, 5),
        99,
        4,
        5,
    )
    .with_parallel(false);
    assert!(
        !seq.is_parallel(),
        "with_parallel(false) must disable parallelism"
    );
    let mut other_seed = RolloutFitness::new(
        reshaper,
        |seed| SeededStochasticEnv::new(seed, 5),
        100,
        4,
        5,
    );

    let par_vals = par
        .evaluate_batch(&pop, &dev)
        .into_data()
        .try_into_vec::<f32>()
        .expect("parallel rollout fitness host-read");
    let seq_vals = seq
        .evaluate_batch(&pop, &dev)
        .into_data()
        .try_into_vec::<f32>()
        .expect("sequential rollout fitness host-read");
    let other_vals = other_seed
        .evaluate_batch(&pop, &dev)
        .into_data()
        .try_into_vec::<f32>()
        .expect("other-seed rollout fitness host-read");

    assert_eq!(par_vals.len(), pop_size);
    for (i, (p, s)) in par_vals.iter().zip(&seq_vals).enumerate() {
        assert_eq!(
            p.to_bits(),
            s.to_bits(),
            "row {i}: parallel ({p}) != sequential ({s})"
        );
    }
    assert_ne!(
        par_vals, other_vals,
        "distinct CRN seeds must produce distinct environment trajectories"
    );
}

#[test]
fn crn_hands_every_row_identical_episode_seeds_and_replays_identically() {
    use std::sync::{Arc, Mutex};

    use rlevo_core::rand::Rng;
    use rlevo_evolution::algorithms::ga::{GaConfig, GeneticAlgorithm};
    use rlevo_evolution::rng::{SeedPurpose, seed_stream};
    use rlevo_evolution::strategy::EvolutionaryLoop;

    let dev = device();
    let reshaper = ModuleReshaper::new(WeightedAntPolicy::new(&dev));
    let num_params = reshaper.num_params();
    let crn_seed = 777_u64;
    let episodes = 3_usize;
    let seen = Arc::new(Mutex::new(Vec::<u64>::new()));
    let seen_clone = Arc::clone(&seen);

    let mut fitness = RolloutFitness::new(
        reshaper.clone(),
        move |seed| {
            seen_clone.lock().expect("lock").push(seed);
            SeededStochasticEnv::new(seed, 4)
        },
        crn_seed,
        episodes,
        4,
    );
    let pop = Tensor::<2>::zeros([5, num_params], &dev);
    let _ = fitness.evaluate_batch(&pop, &dev);

    let expected_seeds: Vec<u64> = (0..episodes)
        .map(|k| seed_stream(crn_seed, k as u64, SeedPurpose::Rollout).next_u64())
        .collect();
    let mut recorded = seen.lock().expect("lock").clone();
    assert_eq!(
        recorded.len(),
        5 * episodes,
        "5 rows × {episodes} episodes must construct 15 environments"
    );
    recorded.sort_unstable();
    let mut expected_repeated: Vec<u64> = expected_seeds
        .iter()
        .copied()
        .flat_map(|s| std::iter::repeat_n(s, 5))
        .collect();
    expected_repeated.sort_unstable();
    assert_eq!(
        recorded, expected_repeated,
        "every row must receive the exact same CRN episode seed set"
    );

    // Replay determinism across EvolutionaryLoop::reset().
    let loop_fitness = RolloutFitness::new(
        reshaper,
        |seed| SeededStochasticEnv::new(seed, 4),
        crn_seed,
        episodes,
        4,
    );
    let params = GaConfig::default_for(8, num_params);
    let mut evo_loop =
        EvolutionaryLoop::new(GeneticAlgorithm::new(), params, loop_fitness, 13, dev, 3)
            .expect("valid params");

    let mut run = || {
        evo_loop.reset();
        let mut trace = Vec::new();
        while !evo_loop.is_done() {
            evo_loop.step();
            let m = evo_loop.latest_metrics().expect("metrics after step");
            trace.push(m.best_fitness_ever().to_bits());
            trace.push(m.mean_fitness().to_bits());
        }
        trace
    };
    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "stateless CRN RolloutFitness must replay bit-identically across EvolutionaryLoop::reset()"
    );
}

#[test]
#[should_panic(expected = "episodes_per_eval must be >= 1")]
fn rollout_fitness_panics_on_zero_episodes() {
    let dev = device();
    let reshaper = ModuleReshaper::new(ConstantPolicy::new(&dev));
    let _ = RolloutFitness::new(reshaper, |_seed| AlternatingEnv::new(4), 0, 0, 4);
}

#[test]
#[should_panic(expected = "max_steps_per_episode must be >= 1")]
fn rollout_fitness_panics_on_zero_max_steps() {
    let dev = device();
    let reshaper = ModuleReshaper::new(ConstantPolicy::new(&dev));
    let _ = RolloutFitness::new(reshaper, |_seed| AlternatingEnv::new(4), 0, 1, 0);
}
