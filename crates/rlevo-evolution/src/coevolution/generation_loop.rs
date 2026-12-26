//! The generation loop for a [`CoEvolutionaryAlgorithm`].
//!
//! [`CoEvolutionaryLoop`] is to [`CoEvolutionaryAlgorithm`] what
//! [`EvolutionaryLoop`](crate::strategy::EvolutionaryLoop) is to
//! [`Strategy`](crate::strategy::Strategy): it owns the joint state, the RNG,
//! and the generation budget. It is driven the same way, with
//! [`reset`](CoEvolutionaryLoop::reset), [`step`](CoEvolutionaryLoop::step)
//! and [`is_done`](CoEvolutionaryLoop::is_done), and it reaches the evaluation
//! harness the same way, through `rlevo-core::evaluation::GenerationProbe`.
//! One `step`, or one
//! [`advance`](rlevo_core::evaluation::GenerationProbe::advance), is one
//! simultaneous-update generation.

use burn::tensor::Device;
use std::fmt::Debug;

use rand::SeedableRng;
use rand::rngs::StdRng;

use rlevo_core::config::{ConfigError, Validate};

use super::CoEvolutionaryAlgorithm;

/// Per-generation summary for a co-evolutionary run.
///
/// The [`CoEAMetrics`] analogue of
/// [`StrategyMetrics`](crate::strategy::StrategyMetrics), tracking both
/// populations separately so a benchmark report or recording can plot
/// per-population dynamics and fitness fans. The per-population `best_fitness_*`,
/// `mean_fitness_*`, and five-number spread fields (`fitness_{a,b}_*`) are
/// reported in the objective's **natural** declared sense (parity with
/// single-population `StrategyMetrics`, so `whisker_lo` stays the numerically
/// lower end under `Minimize`); the separate `binding_fitness` field stays
/// canonical (engine-space) (ADR 0023 / 0035).
///
/// # Metric names
///
/// [`CoEvolutionaryLoop`]'s
/// [`GenerationProbe`](rlevo_core::evaluation::GenerationProbe) impl reports
/// each field as a scalar under the name in the associated constant of the
/// same name: [`binding_fitness`](Self::binding_fitness) as
/// [`BINDING_FITNESS`](Self::BINDING_FITNESS), `"coea/binding_fitness"`, and
/// each population's five-number spread under `"coea/fitness_a/..."` and
/// `"coea/fitness_b/..."`. Read a trial's report through the constants. The
/// strings are wire format: a report or recording an earlier binary wrote
/// carries them.
#[derive(Debug, Clone)]
pub struct CoEAMetrics {
    /// Number of completed simultaneous-update generations.
    pub generation: u64,
    /// Best fitness population A has seen so far, in the objective's **natural**
    /// declared sense (a `Minimize` cost reads as its natural cost).
    pub best_fitness_a: f32,
    /// Best fitness population B has seen so far, in the objective's **natural**
    /// declared sense (a `Minimize` cost reads as its natural cost).
    pub best_fitness_b: f32,
    /// Mean fitness of population A this generation, in the objective's
    /// **natural** declared sense.
    pub mean_fitness_a: f32,
    /// Mean fitness of population B this generation, in the objective's
    /// **natural** declared sense.
    pub mean_fitness_b: f32,
    /// Canonical (engine-space, maximise) binding fitness `min(best_a, best_b)`
    /// — the weaker population binds. Engine-space, NOT mapped to the
    /// objective's natural sense, so a higher value is always better. All
    /// other fitness fields are in the objective's natural sense.
    pub binding_fitness: f32,
    /// Hall-of-fame archive size for population A (`0` if no archive).
    pub hof_size_a: usize,
    /// Hall-of-fame archive size for population B (`0` if no archive).
    pub hof_size_b: usize,
    /// Lower Tukey whisker of population A's finite fitnesses this generation,
    /// in the objective's **natural** declared sense.
    pub fitness_a_whisker_lo: f32,
    /// First quartile of population A's finite fitnesses this generation, in
    /// the objective's **natural** declared sense.
    pub fitness_a_q25: f32,
    /// Median of population A's finite fitnesses this generation, in the
    /// objective's **natural** declared sense.
    pub fitness_a_median: f32,
    /// Third quartile of population A's finite fitnesses this generation, in
    /// the objective's **natural** declared sense.
    pub fitness_a_q75: f32,
    /// Upper Tukey whisker of population A's finite fitnesses this generation,
    /// in the objective's **natural** declared sense.
    pub fitness_a_whisker_hi: f32,
    /// Lower Tukey whisker of population B's finite fitnesses this generation,
    /// in the objective's **natural** declared sense.
    pub fitness_b_whisker_lo: f32,
    /// First quartile of population B's finite fitnesses this generation, in
    /// the objective's **natural** declared sense.
    pub fitness_b_q25: f32,
    /// Median of population B's finite fitnesses this generation, in the
    /// objective's **natural** declared sense.
    pub fitness_b_median: f32,
    /// Third quartile of population B's finite fitnesses this generation, in
    /// the objective's **natural** declared sense.
    pub fitness_b_q75: f32,
    /// Upper Tukey whisker of population B's finite fitnesses this generation,
    /// in the objective's **natural** declared sense.
    pub fitness_b_whisker_hi: f32,
}

impl CoEAMetrics {
    /// The name the loop reports [`generation`](Self::generation) under.
    pub const GENERATION: &str = "coea/generation";
    /// The name the loop reports [`best_fitness_a`](Self::best_fitness_a) under.
    pub const BEST_FITNESS_A: &str = "coea/best_fitness_a";
    /// The name the loop reports [`best_fitness_b`](Self::best_fitness_b) under.
    pub const BEST_FITNESS_B: &str = "coea/best_fitness_b";
    /// The name the loop reports [`mean_fitness_a`](Self::mean_fitness_a) under.
    pub const MEAN_FITNESS_A: &str = "coea/mean_fitness_a";
    /// The name the loop reports [`mean_fitness_b`](Self::mean_fitness_b) under.
    pub const MEAN_FITNESS_B: &str = "coea/mean_fitness_b";
    /// The name the loop reports [`binding_fitness`](Self::binding_fitness) under.
    pub const BINDING_FITNESS: &str = "coea/binding_fitness";
    /// The name the loop reports [`hof_size_a`](Self::hof_size_a) under.
    pub const HOF_SIZE_A: &str = "coea/hof_size_a";
    /// The name the loop reports [`hof_size_b`](Self::hof_size_b) under.
    pub const HOF_SIZE_B: &str = "coea/hof_size_b";
    /// The name the loop reports [`fitness_a_whisker_lo`](Self::fitness_a_whisker_lo) under.
    pub const FITNESS_A_WHISKER_LO: &str = "coea/fitness_a/whisker_lo";
    /// The name the loop reports [`fitness_a_q25`](Self::fitness_a_q25) under.
    pub const FITNESS_A_Q25: &str = "coea/fitness_a/q25";
    /// The name the loop reports [`fitness_a_median`](Self::fitness_a_median) under.
    pub const FITNESS_A_MEDIAN: &str = "coea/fitness_a/median";
    /// The name the loop reports [`fitness_a_q75`](Self::fitness_a_q75) under.
    pub const FITNESS_A_Q75: &str = "coea/fitness_a/q75";
    /// The name the loop reports [`fitness_a_whisker_hi`](Self::fitness_a_whisker_hi) under.
    pub const FITNESS_A_WHISKER_HI: &str = "coea/fitness_a/whisker_hi";
    /// The name the loop reports [`fitness_b_whisker_lo`](Self::fitness_b_whisker_lo) under.
    pub const FITNESS_B_WHISKER_LO: &str = "coea/fitness_b/whisker_lo";
    /// The name the loop reports [`fitness_b_q25`](Self::fitness_b_q25) under.
    pub const FITNESS_B_Q25: &str = "coea/fitness_b/q25";
    /// The name the loop reports [`fitness_b_median`](Self::fitness_b_median) under.
    pub const FITNESS_B_MEDIAN: &str = "coea/fitness_b/median";
    /// The name the loop reports [`fitness_b_q75`](Self::fitness_b_q75) under.
    pub const FITNESS_B_Q75: &str = "coea/fitness_b/q75";
    /// The name the loop reports [`fitness_b_whisker_hi`](Self::fitness_b_whisker_hi) under.
    pub const FITNESS_B_WHISKER_HI: &str = "coea/fitness_b/whisker_hi";
}

/// Runs a [`CoEvolutionaryAlgorithm`] one generation per call, owning the
/// joint state, the seed and the generation budget of one run.
///
/// It is driven exactly as
/// [`EvolutionaryLoop`](crate::strategy::EvolutionaryLoop) is, and for the
/// same reasons, which that type's documentation gives:
///
/// ```text
/// coevo_loop.reset();
/// while !coevo_loop.is_done() {
///     coevo_loop.step();
/// }
/// ```
///
/// [`reset`](Self::reset) builds the joint state on the configured device.
/// [`step`](Self::step) runs one generation and returns nothing.
/// [`is_done`](Self::is_done) says whether the generation budget is spent,
/// and the loop that calls `step` is what stops there.
///
/// The single number that summarises a generation is the
/// **canonical** `binding_fitness = min(best_a, best_b)` (canonical maximise,
/// no negation): the weaker population — the lower canonical fitness — is the
/// binding constraint, and a higher binding value is better.
/// The per-population `best_fitness_{a,b}`, `mean_fitness_{a,b}`, and
/// five-number spread fields (`fitness_{a,b}_*`) in [`CoEAMetrics`] are
/// reported in the objective's **natural** sense (ADR 0023 / 0035); only
/// `binding_fitness` stays canonical.
///
/// Per-generation metrics are emitted through `tracing` with structured
/// per-population fields and reported through `GenerationProbe::emit_metrics`.
///
/// # Determinism
///
/// As for [`EvolutionaryLoop`](crate::strategy::EvolutionaryLoop): a run is
/// a function of its seed, because every draw comes from the loop's host RNG
/// and none from the backend's process-global generator. The parallel case
/// is measured and pinned for the single-population loop only.
pub struct CoEvolutionaryLoop<C>
where
    C: CoEvolutionaryAlgorithm,
{
    algorithm: C,
    params: C::Params,
    state: Option<C::State>,
    rng: StdRng,
    seed: u64,
    device: Device,
    generation: usize,
    max_generations: usize,
    latest_metrics: Option<CoEAMetrics>,
}

impl<C> Debug for CoEvolutionaryLoop<C>
where
    C: CoEvolutionaryAlgorithm,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoEvolutionaryLoop")
            .field("seed", &self.seed)
            .field("generation", &self.generation)
            .field("max_generations", &self.max_generations)
            .field("latest_metrics", &self.latest_metrics)
            .finish_non_exhaustive()
    }
}

impl<C> CoEvolutionaryLoop<C>
where
    C: CoEvolutionaryAlgorithm,
{
    /// Build a new loop from an algorithm, its params, a seed, a device,
    /// and a generation budget.
    ///
    /// `seed` is this loop's seed, fixed for its life;
    /// [`reset`](Self::reset) re-seeds from it. Under the evaluation harness
    /// it is a seed derived for one trial, not the suite-wide
    /// `EvaluatorConfig::base_seed`.
    ///
    /// The caller-supplied `params` are validated up front — this is the
    /// co-evolutionary loop consumption chokepoint (ADR 0026).
    ///
    /// The loop is lazily initialized — the first [`reset`](Self::reset)
    /// call materializes the joint state on `device`.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] when `params` fails [`Validate::validate`],
    /// naming the offending field and violated invariant.
    pub fn new(
        algorithm: C,
        params: C::Params,
        seed: u64,
        device: Device,
        max_generations: usize,
    ) -> Result<Self, ConfigError>
    where
        C::Params: Validate,
    {
        params.validate()?;
        Ok(Self {
            algorithm,
            params,
            state: None,
            rng: StdRng::seed_from_u64(seed),
            seed,
            device,
            generation: 0,
            max_generations,
            latest_metrics: None,
        })
    }

    /// The most recent generation's metrics, if any.
    #[must_use]
    pub fn latest_metrics(&self) -> Option<&CoEAMetrics> {
        self.latest_metrics.as_ref()
    }

    /// Number of completed generations.
    #[must_use]
    pub fn generation(&self) -> usize {
        self.generation
    }

    /// The configured generation budget.
    ///
    /// The loop owns this number. A driver should ask
    /// [`is_done`](Self::is_done) rather than keep a second copy of the budget
    /// and count against it.
    #[must_use]
    pub const fn max_generations(&self) -> usize {
        self.max_generations
    }

    /// Whether the generation budget is spent.
    ///
    /// `true` once [`generation`](Self::generation) has reached
    /// [`max_generations`](Self::max_generations). A driving loop checks it
    /// before each [`step`](Self::step), so a budget of zero runs no
    /// generation. It reports the budget and nothing else, and it does not
    /// stop `step`, which runs a generation whenever it is called.
    ///
    /// [`GenerationProbe::advance`](rlevo_core::evaluation::GenerationProbe::advance)
    /// is this check followed by one `step`.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.generation >= self.max_generations
    }

    /// Start a run: re-seed the RNG, zero the generation count and build a
    /// fresh joint state.
    ///
    /// Call it once before the first [`step`](Self::step); calling it again
    /// replays the run from the same seed. Infallible;
    /// [`GenerationProbe::begin`](rlevo_core::evaluation::GenerationProbe::begin)
    /// forwards to it.
    pub fn reset(&mut self) {
        self.rng = StdRng::seed_from_u64(self.seed);
        self.generation = 0;
        self.latest_metrics = None;
        self.state = Some(
            self.algorithm
                .init(&self.params, &mut self.rng, &self.device),
        );
    }

    /// Run one simultaneous-update generation.
    ///
    /// Returns nothing. Ask [`is_done`](Self::is_done) whether the budget is
    /// spent, and read the generation's summary from
    /// [`latest_metrics`](Self::latest_metrics).
    ///
    /// `step` does not consult the budget. Called when `is_done` is already
    /// `true`, it runs one more generation, for the reasons given on
    /// [`EvolutionaryLoop`](crate::strategy::EvolutionaryLoop) (ADR 0085).
    ///
    /// # Panics
    ///
    /// Panics if [`reset`](Self::reset) has not been called first.
    pub fn step(&mut self) {
        let state = self
            .state
            .take()
            .expect("CoEvolutionaryLoop::reset must be called before step");
        let (new_state, metrics) =
            self.algorithm
                .step(&self.params, state, &mut self.rng, &self.device);
        self.state = Some(new_state);
        self.generation += 1;

        tracing::info!(
            generation = metrics.generation,
            best_fitness_a = f64::from(metrics.best_fitness_a),
            best_fitness_b = f64::from(metrics.best_fitness_b),
            mean_fitness_a = f64::from(metrics.mean_fitness_a),
            mean_fitness_b = f64::from(metrics.mean_fitness_b),
            hof_size_a = metrics.hof_size_a,
            hof_size_b = metrics.hof_size_b,
            "coevolution generation",
        );

        self.latest_metrics = Some(metrics);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Tensor, TensorData};

    use rlevo_core::bounds::Bounds;
    use rlevo_core::objective::ObjectiveSense;
    use rlevo_core::probability::Probability;
    use rlevo_core::rate::NonNegativeRate;

    use crate::algorithms::ga::{
        GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
    };
    use crate::coevolution::{CompetitiveCoEA, CompetitiveCoEAParams, CoupledFitness};

    const POP: usize = 4;
    const DIM: usize = 2;

    fn ga_config() -> GaConfig {
        GaConfig {
            pop_size: POP,
            genome_dim: DIM,
            bounds: Bounds::new(0.0, 1.0),
            mutation_sigma: NonNegativeRate::new(0.1),
            selection: GaSelection::Tournament { size: 2 },
            crossover: GaCrossover::Uniform {
                p: Probability::new(0.5),
            },
            replacement: GaReplacement::Elitist { elitism_k: 1 },
        }
    }

    /// Row 0 is `NaN`, the rest a finite ramp — for both populations.
    struct PoisonRow0Nan;

    impl CoupledFitness for PoisonRow0Nan {
        fn evaluate_coupled(&self, populations: &[Tensor<2>]) -> Vec<Tensor<1>> {
            populations
                .iter()
                .map(|p| {
                    let n = p.dims()[0];
                    let device = p.device();
                    #[allow(clippy::cast_precision_loss)]
                    let v: Vec<f32> = (0..n)
                        .map(|i| if i == 0 { f32::NAN } else { i as f32 })
                        .collect();
                    Tensor::<1>::from_data(TensorData::new(v, [n]), &device)
                })
                .collect()
        }
        fn sense(&self) -> ObjectiveSense {
            ObjectiveSense::Maximize
        }
    }

    /// A `NaN` fitness from a [`CoupledFitness`] impl cannot make `binding_fitness` `NaN`: the
    /// coupled-fitness chokepoint sanitizes before `best_a`/ `best_b` are computed, so
    /// `min(best_a, best_b)` is finite-or-`$-\infty$`. Pins this guarantee per ADR 0034's
    /// chokepoint convention.
    #[test]
    fn binding_fitness_is_never_nan_with_nan_fitness() {
        let device = Device::flex();
        let algo = CompetitiveCoEA::new(
            GeneticAlgorithm::new(),
            GeneticAlgorithm::new(),
            PoisonRow0Nan,
        );
        let params: CompetitiveCoEAParams<GaConfig, GaConfig> = CompetitiveCoEAParams {
            params_a: ga_config(),
            params_b: ga_config(),
        };
        let mut evo_loop =
            CoEvolutionaryLoop::new(algo, params, 7, device, 3).expect("valid params");
        evo_loop.reset();
        evo_loop.step();

        let binding = evo_loop
            .latest_metrics()
            .expect("metrics after a step")
            .binding_fitness;
        assert!(!binding.is_nan(), "binding fitness must never be NaN");
        // The finite ramp maximum (POP - 1) binds both populations, so the
        // binding fitness is that finite value — the NaN row was sanitized,
        // not crowned.
        assert!(
            binding.is_finite(),
            "binding fitness should be the finite ramp maximum, got {binding}"
        );
        #[allow(clippy::cast_precision_loss)]
        let expected = (POP - 1) as f32;
        approx::assert_relative_eq!(binding, expected, epsilon = 1e-6);
    }

    /// Row-wise cost `i + 1` declaring [`ObjectiveSense::Minimize`]: row 0 is best (cost `1.0`),
    /// canonicalising to `$-1.0$` (the maximum).
    struct RowCostMin;

    impl CoupledFitness for RowCostMin {
        fn evaluate_coupled(&self, populations: &[Tensor<2>]) -> Vec<Tensor<1>> {
            populations
                .iter()
                .map(|p| {
                    let n = p.dims()[0];
                    let device = p.device();
                    #[allow(clippy::cast_precision_loss)]
                    let v: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
                    Tensor::<1>::from_data(TensorData::new(v, [n]), &device)
                })
                .collect()
        }
        fn sense(&self) -> ObjectiveSense {
            ObjectiveSense::Minimize
        }
    }

    /// For a `Minimize` objective `binding_fitness` is CANONICAL (`min` of the canonical bests),
    /// not the natural cost. Row 0's natural cost `1.0` canonicalises to `$-1.0$`, so the binding
    /// value is `$-1.0$`, while the natural `best_fitness_a` reads `1.0`.
    #[test]
    fn minimize_binding_fitness_is_canonical() {
        let device = Device::flex();
        let algo =
            CompetitiveCoEA::new(GeneticAlgorithm::new(), GeneticAlgorithm::new(), RowCostMin);
        let params: CompetitiveCoEAParams<GaConfig, GaConfig> = CompetitiveCoEAParams {
            params_a: ga_config(),
            params_b: ga_config(),
        };
        let mut evo_loop =
            CoEvolutionaryLoop::new(algo, params, 7, device, 3).expect("valid params");
        evo_loop.reset();
        evo_loop.step();

        let m = evo_loop.latest_metrics().expect("metrics after a step");
        // Canonical binding = `$\min(-1, -1) = -1$`.
        approx::assert_relative_eq!(m.binding_fitness, -1.0, epsilon = 1e-6);
        // Natural best reads back as the low cost 1.0.
        approx::assert_relative_eq!(m.best_fitness_a, 1.0, epsilon = 1e-6);
    }

    /// `is_done` is asked before a step, so for a budget of zero it is `true`
    /// straight after `reset` and a driving loop runs no generation. The same
    /// contract as `EvolutionaryLoop`, pinned here because the two loops are
    /// written separately.
    #[test]
    fn zero_budget_is_done_before_any_step() {
        let device = Device::flex();
        let algo =
            CompetitiveCoEA::new(GeneticAlgorithm::new(), GeneticAlgorithm::new(), RowCostMin);
        let params: CompetitiveCoEAParams<GaConfig, GaConfig> = CompetitiveCoEAParams {
            params_a: ga_config(),
            params_b: ga_config(),
        };
        let mut evo_loop =
            CoEvolutionaryLoop::new(algo, params, 7, device, 0).expect("valid params");
        evo_loop.reset();
        assert!(evo_loop.is_done());
        assert!(evo_loop.latest_metrics().is_none());
    }

    /// `step` does not consult the budget: past it, a call still runs a
    /// generation, and `is_done` stays `true`.
    #[test]
    fn step_past_the_budget_runs_another_generation() {
        let device = Device::flex();
        let algo =
            CompetitiveCoEA::new(GeneticAlgorithm::new(), GeneticAlgorithm::new(), RowCostMin);
        let params: CompetitiveCoEAParams<GaConfig, GaConfig> = CompetitiveCoEAParams {
            params_a: ga_config(),
            params_b: ga_config(),
        };
        let mut evo_loop =
            CoEvolutionaryLoop::new(algo, params, 7, device, 1).expect("valid params");
        evo_loop.reset();
        assert!(!evo_loop.is_done(), "a fresh run with a budget is not done");
        evo_loop.step();
        assert!(evo_loop.is_done());
        evo_loop.step();
        assert_eq!(evo_loop.generation(), 2, "the second call ran a generation");
        assert!(evo_loop.is_done());
    }

    /// Two distinct populations with asymmetric outliers and a broken `NaN`
    /// member each, declared under `sense`:
    /// - Population A finite sorted: `[1, 2, 3, 4, 5, 6, 7, 100]` (`100` above
    ///   upper fence `11.5`) → natural spread `[1.0, 2.75, 4.5, 6.25, 7.0]`.
    /// - Population B finite sorted: `[-200, 10, 20, 30, 40, 50, 60, 70]`
    ///   (`-200` below lower fence `-35.0`) → natural spread
    ///   `[10.0, 17.5, 35.0, 52.5, 70.0]`.
    struct DistinctSpreadOutliers(ObjectiveSense);

    impl CoupledFitness for DistinctSpreadOutliers {
        fn evaluate_coupled(&self, populations: &[Tensor<2>]) -> Vec<Tensor<1>> {
            debug_assert_eq!(populations.len(), 2);
            let a = vec![3.0_f32, 100.0, 1.0, 7.0, 2.0, 6.0, 4.0, 5.0, f32::NAN];
            let b = vec![
                40.0_f32,
                -200.0,
                70.0,
                10.0,
                60.0,
                20.0,
                50.0,
                30.0,
                f32::NAN,
            ];
            let device = populations[0].device();
            assert_eq!(populations[0].dims()[0], a.len());
            assert_eq!(populations[1].dims()[0], b.len());
            vec![
                Tensor::<1>::from_data(TensorData::new(a, [9]), &device),
                Tensor::<1>::from_data(TensorData::new(b, [9]), &device),
            ]
        }

        fn sense(&self) -> ObjectiveSense {
            self.0
        }
    }

    fn ga_config_sized(pop_size: usize, genome_dim: usize) -> GaConfig {
        GaConfig {
            pop_size,
            genome_dim,
            bounds: Bounds::new(0.0, 1.0),
            mutation_sigma: NonNegativeRate::new(0.1),
            selection: GaSelection::Tournament { size: 2 },
            crossover: GaCrossover::Uniform {
                p: Probability::new(0.5),
            },
            replacement: GaReplacement::Elitist { elitism_k: 1 },
        }
    }

    fn spread_a(m: &CoEAMetrics) -> [f32; 5] {
        [
            m.fitness_a_whisker_lo,
            m.fitness_a_q25,
            m.fitness_a_median,
            m.fitness_a_q75,
            m.fitness_a_whisker_hi,
        ]
    }

    fn spread_b(m: &CoEAMetrics) -> [f32; 5] {
        [
            m.fitness_b_whisker_lo,
            m.fitness_b_q25,
            m.fitness_b_median,
            m.fitness_b_q75,
            m.fitness_b_whisker_hi,
        ]
    }

    fn assert_spread_close(actual: [f32; 5], expected: [f32; 5], label: &str) {
        assert!(
            actual.windows(2).all(|w| w[0] <= w[1]),
            "{label}: spread must ascend numerically: {actual:?}"
        );
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= 1e-5 * e.abs().max(1.0),
                "{label}: value {i} is {a}, expected {e}, in {actual:?}"
            );
        }
    }

    /// For both `CompetitiveCoEA` and `CooperativeCoEA` and both senses, each
    /// population's five spread numbers match the exact natural-space spread of
    /// the fitness its strategy was told (with outliers excluded from whiskers
    /// and `NaN` excluded cleanly), while `binding_fitness` stays canonical.
    #[test]
    fn both_coea_loops_report_exact_natural_spreads_in_both_senses() {
        use crate::coevolution::{CooperativeCoEA, CooperativeCoEAParams, RepresentativePolicy};

        let expected_a = [1.0_f32, 2.75, 4.5, 6.25, 7.0];
        let expected_b = [10.0_f32, 17.5, 35.0, 52.5, 70.0];

        for sense in [ObjectiveSense::Maximize, ObjectiveSense::Minimize] {
            let expected_binding = match sense {
                ObjectiveSense::Maximize => 70.0_f32,
                ObjectiveSense::Minimize => -1.0_f32,
            };

            {
                let algo = CompetitiveCoEA::new(
                    GeneticAlgorithm::new(),
                    GeneticAlgorithm::new(),
                    DistinctSpreadOutliers(sense),
                );
                let params = CompetitiveCoEAParams {
                    params_a: ga_config_sized(9, 2),
                    params_b: ga_config_sized(9, 2),
                };
                let mut evo_loop = CoEvolutionaryLoop::new(algo, params, 11, Device::flex(), 2)
                    .expect("valid params");
                evo_loop.reset();
                evo_loop.step();
                let m = evo_loop.latest_metrics().expect("competitive metrics");
                assert_spread_close(spread_a(m), expected_a, &format!("competitive A {sense:?}"));
                assert_spread_close(spread_b(m), expected_b, &format!("competitive B {sense:?}"));
                approx::assert_relative_eq!(m.binding_fitness, expected_binding, epsilon = 1e-6);
            }

            {
                let algo = CooperativeCoEA::new(
                    GeneticAlgorithm::new(),
                    GeneticAlgorithm::new(),
                    DistinctSpreadOutliers(sense),
                );
                let params = CooperativeCoEAParams::new(
                    ga_config_sized(9, 1),
                    ga_config_sized(9, 1),
                    vec![0],
                    2,
                    RepresentativePolicy::Best,
                    0,
                )
                .expect("valid cooperative params");
                let mut evo_loop = CoEvolutionaryLoop::new(algo, params, 11, Device::flex(), 2)
                    .expect("valid params");
                evo_loop.reset();
                evo_loop.step();
                let m = evo_loop.latest_metrics().expect("cooperative metrics");
                assert_spread_close(spread_a(m), expected_a, &format!("cooperative A {sense:?}"));
                assert_spread_close(spread_b(m), expected_b, &format!("cooperative B {sense:?}"));
                approx::assert_relative_eq!(m.binding_fitness, expected_binding, epsilon = 1e-6);
            }
        }
    }

    /// Before the first generation, `CoEAState::new` initializes both spreads
    /// to `NaN` (matching `mean_a` / `mean_b`). After an all-`NaN` generation,
    /// every spread entry is the infinite broken sentinel (`$-\infty$` under
    /// `Maximize`, `$+\infty$` under `Minimize`) — never `NaN`.
    #[test]
    fn initial_spread_is_nan_and_all_nan_generation_is_infinite_sentinel() {
        struct AllNanSense(ObjectiveSense);
        impl CoupledFitness for AllNanSense {
            fn evaluate_coupled(&self, populations: &[Tensor<2>]) -> Vec<Tensor<1>> {
                populations
                    .iter()
                    .map(|p| {
                        let n = p.dims()[0];
                        Tensor::<1>::from_data(TensorData::new(vec![f32::NAN; n], [n]), &p.device())
                    })
                    .collect()
            }
            fn sense(&self) -> ObjectiveSense {
                self.0
            }
        }

        for sense in [ObjectiveSense::Maximize, ObjectiveSense::Minimize] {
            let algo = CompetitiveCoEA::new(
                GeneticAlgorithm::new(),
                GeneticAlgorithm::new(),
                AllNanSense(sense),
            );
            let params = CompetitiveCoEAParams {
                params_a: ga_config(),
                params_b: ga_config(),
            };
            let mut rng = StdRng::seed_from_u64(3);
            let device = Device::flex();
            let init_state = algo.init(&params, &mut rng, &device);
            let pre = algo.metrics(&init_state);
            assert!(
                spread_a(&pre).iter().all(|v| v.is_nan()),
                "{sense:?}: pre-step spread_a must be NaN, got {:?}",
                spread_a(&pre)
            );
            assert!(
                spread_b(&pre).iter().all(|v| v.is_nan()),
                "{sense:?}: pre-step spread_b must be NaN, got {:?}",
                spread_b(&pre)
            );

            let (_next, post) = algo.step(&params, init_state, &mut rng, &device);
            let expected = match sense {
                ObjectiveSense::Maximize => f32::NEG_INFINITY,
                ObjectiveSense::Minimize => f32::INFINITY,
            };
            for v in spread_a(&post).into_iter().chain(spread_b(&post)) {
                assert_eq!(v.to_bits(), expected.to_bits(), "{sense:?}: got {v}");
            }
        }
    }
}
