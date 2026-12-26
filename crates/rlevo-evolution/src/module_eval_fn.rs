//! [`ModuleEvalFn`] — fitness adapter that scores a population of flat
//! parameter rows by reconstructing one Burn module per row.
//!
//! This is the *only* place flatten/unflatten happens in the weight-only
//! pipeline. The strategy keeps the genome as a flat `Tensor<2>`
//! end-to-end and never reshapes; reshaping is confined to this evaluation
//! boundary so its selection/crossover/mutation operate on plain tensors.
//!
//! Evaluation reconstructs one module per population row on the calling thread
//! and scores the reconstructed modules in parallel over `rayon` by default
//! (configurable via [`ModuleEvalFn::with_parallel`]; ADR 0119). Each worker
//! receives ownership of its module (`into_par_iter()`), so `M: Send` (already
//! implied by [`Module`]) suffices with no `M: Sync` bound.

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;

use crate::fitness::BatchFitnessFn;
use crate::param_reshaper::ModuleReshaper;
use rlevo_core::objective::ObjectiveSense;

/// Bridges a flat population tensor to per-member module scoring.
///
/// Implements [`BatchFitnessFn<Tensor<2>>`]: each row of the
/// `(pop_size, num_params)` population is unflattened into a module via the
/// [`ModuleReshaper`] on the calling thread, passed alongside its `row_idx` to
/// a host-side `scorer`, and the resulting scalars are collected in exact row
/// order into the fitness tensor in the scorer's **natural** value space.
/// Direction is declared once via [`ObjectiveSense`] (default
/// [`ObjectiveSense::Maximize`]; pass [`with_sense`](ModuleEvalFn::with_sense)
/// for a cost scorer like MSE) and reconciled by the loop — no hand-negation
/// in the scorer.
///
/// # Parallelism and determinism
///
/// Parallel row scoring via `rayon` is **on by default** (toggle with
/// [`with_parallel`](Self::with_parallel)). Because `rayon`'s indexed
/// `into_par_iter().enumerate().map(...).collect()` preserves row order and
/// moves each owned module `M` onto its worker thread, a deterministic scorer
/// produces bit-identical results in parallel and sequential modes, and `M`
/// requires no `Sync` bound (ADR 0119).
///
/// # Gradient isolation
///
/// The reconstructed modules carry no gradient tracking — `scorer` performs
/// forward-only work (loss, rollout return, …), and
/// [`ModuleReshaper::unflatten`] builds parameters that never require
/// gradients.
///
/// # Type Parameters
///
/// - `M`: the Burn module a [`ModuleReshaper`] rebuilds from each row.
/// - `F`: a host-side `Fn(&M, usize) -> f32 + Send + Sync` scorer receiving
///   the reconstructed module and its population row index.
///
/// # Device convention
///
/// Population rows are sliced on the supplied `device`; the reshaper splats
/// them into modules on that same device. Callers must construct the
/// population and the reshaper's template on one device.
pub struct ModuleEvalFn<M: Module, F> {
    reshaper: ModuleReshaper<M>,
    scorer: F,
    sense: ObjectiveSense,
    parallel: bool,
}

impl<M: Module, F> std::fmt::Debug for ModuleEvalFn<M, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleEvalFn")
            .field("sense", &self.sense)
            .field("parallel", &self.parallel)
            .finish_non_exhaustive()
    }
}

impl<M, F> ModuleEvalFn<M, F>
where
    M: Module,
    F: Fn(&M, usize) -> f32 + Send + Sync,
{
    /// Build an evaluator from a reshaper and a per-module scorer, defaulting
    /// the objective sense to [`ObjectiveSense::Maximize`] (accuracy, reward,
    /// episode return) and parallel row scoring to `true`. Use
    /// [`with_sense`](Self::with_sense) for a cost scorer such as MSE.
    pub fn new(reshaper: ModuleReshaper<M>, scorer: F) -> Self {
        Self::with_sense(reshaper, scorer, ObjectiveSense::Maximize)
    }

    /// Build an evaluator with an explicit [`ObjectiveSense`] and parallel row
    /// scoring enabled by default.
    pub fn with_sense(reshaper: ModuleReshaper<M>, scorer: F, sense: ObjectiveSense) -> Self {
        Self {
            reshaper,
            scorer,
            sense,
            parallel: true,
        }
    }

    /// Configure whether population rows are scored in parallel over `rayon`
    /// (`true`, the default) or sequentially on the calling thread (`false`).
    #[must_use]
    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    /// Whether parallel row scoring is enabled.
    #[must_use]
    pub const fn is_parallel(&self) -> bool {
        self.parallel
    }

    /// Borrow the underlying reshaper.
    #[must_use]
    pub fn reshaper(&self) -> &ModuleReshaper<M> {
        &self.reshaper
    }
}

impl<M, F> BatchFitnessFn<Tensor<2>> for ModuleEvalFn<M, F>
where
    M: Module,
    F: Fn(&M, usize) -> f32 + Send + Sync,
{
    /// Score every row of `population` by reconstructing one module per row.
    ///
    /// # Panics
    ///
    /// Panics at batch entry if the population width (`population.dims()[1]`)
    /// differs from the reshaper's [`num_params`](ModuleReshaper::num_params),
    /// failing fast before any per-row work rather than mid-loop inside
    /// [`ModuleReshaper::unflatten`].
    fn evaluate_batch(&mut self, population: &Tensor<2>, device: &Device) -> Tensor<1> {
        let [pop_size, num_params] = population.dims();
        assert_eq!(
            num_params,
            self.reshaper.num_params(),
            "population genome width must equal reshaper num_params"
        );
        // Unflatten on the calling thread so `self.reshaper` needs no `Sync`
        // and each worker owns its reconstructed module (`M: Send` only).
        let modules: Vec<M> = (0..pop_size)
            .map(|row| {
                #[allow(clippy::single_range_in_vec_init)]
                let genome: Tensor<1> = population
                    .clone()
                    .slice([row..row + 1])
                    .reshape([num_params]);
                self.reshaper.unflatten(genome)
            })
            .collect();
        let scorer = &self.scorer;
        let fitness: Vec<f32> = if self.parallel {
            modules
                .into_par_iter()
                .enumerate()
                .map(|(row_idx, module)| scorer(&module, row_idx))
                .collect()
        } else {
            modules
                .into_iter()
                .enumerate()
                .map(|(row_idx, module)| scorer(&module, row_idx))
                .collect()
        };
        Tensor::<1>::from_data(TensorData::new(fitness, [pop_size]), device)
    }

    fn sense(&self) -> ObjectiveSense {
        self.sense
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Module;
    use burn::nn::{Linear, LinearConfig};

    /// Single linear layer `2 -> 1`: 2 weights + 1 bias = 3 float leaves.
    #[derive(Module, Debug)]
    struct TestTiny {
        l: Linear,
    }

    impl TestTiny {
        fn new(device: &Device) -> Self {
            Self {
                l: LinearConfig::new(2, 1).init(device),
            }
        }

        fn forward(&self, x: Tensor<2>) -> Tensor<2> {
            self.l.forward(x)
        }
    }

    #[test]
    fn test_module_eval_fn_evaluate_batch_preserves_shape_and_order() {
        let device = Device::flex();
        let reshaper = ModuleReshaper::new(TestTiny::new(&device));
        let num_params = reshaper.num_params();
        assert_eq!(num_params, 3);

        // Scorer: forward a fixed input [1, 1] through the reconstructed net and
        // return the scalar output — deterministic given the genome.
        let dev = device.clone();
        let mut eval = ModuleEvalFn::new(reshaper, move |m: &TestTiny, _row: usize| {
            let x = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 1.0], [1, 2]), &dev);
            let y = m.forward(x);
            y.into_data()
                .try_into_vec::<f32>()
                .expect("output host-read of a tensor this test just built")[0]
        });

        // Row 0: weights [1, 0], bias [0] -> output = 1*1 + 0*1 + 0 = 1.
        // Row 1: weights [0, 0], bias [5] -> output = 5.
        let pop = Tensor::<2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 5.0], [2, 3]),
            &device,
        );
        let fitness = eval.evaluate_batch(&pop, &device);
        let values = fitness
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness host-read of a tensor this test just built");
        assert_eq!(values.len(), 2);
        approx::assert_relative_eq!(values[0], 1.0, epsilon = 1e-6);
        approx::assert_relative_eq!(values[1], 5.0, epsilon = 1e-6);
    }

    #[test]
    fn parallel_and_sequential_scores_are_bit_identical_and_indexed() {
        let device = Device::flex();
        let reshaper = ModuleReshaper::new(TestTiny::new(&device));
        let num_params = reshaper.num_params();
        let pop_size = 16_usize;
        #[allow(clippy::cast_precision_loss)]
        let flat: Vec<f32> = (0..pop_size * num_params)
            .map(|i| (i as f32) * 0.25 - 2.0)
            .collect();
        let pop = Tensor::<2>::from_data(TensorData::new(flat, [pop_size, num_params]), &device);

        let make_scorer = |dev: Device| {
            move |m: &TestTiny, row_idx: usize| {
                let x = Tensor::<2>::from_data(TensorData::new(vec![1.0_f32, -0.5], [1, 2]), &dev);
                let out = m
                    .forward(x)
                    .into_data()
                    .try_into_vec::<f32>()
                    .expect("output host-read")[0];
                #[allow(clippy::cast_precision_loss)]
                let indexed = out + (row_idx as f32) * 100.0;
                indexed
            }
        };

        let mut par = ModuleEvalFn::new(reshaper.clone(), make_scorer(device.clone()));
        assert!(par.is_parallel(), "parallel scoring must default to true");
        let mut seq = ModuleEvalFn::new(reshaper, make_scorer(device.clone())).with_parallel(false);
        assert!(
            !seq.is_parallel(),
            "with_parallel(false) must disable parallel scoring"
        );

        let par_vals = par
            .evaluate_batch(&pop, &device)
            .into_data()
            .try_into_vec::<f32>()
            .expect("parallel fitness host-read");
        let seq_vals = seq
            .evaluate_batch(&pop, &device)
            .into_data()
            .try_into_vec::<f32>()
            .expect("sequential fitness host-read");

        assert_eq!(par_vals.len(), pop_size);
        for (i, (p, s)) in par_vals.iter().zip(&seq_vals).enumerate() {
            assert_eq!(
                p.to_bits(),
                s.to_bits(),
                "row {i}: parallel ({p}) != sequential ({s})"
            );
        }
    }

    /// A `Module` holding a `!Sync` field (`Cell<u8>` via `#[module(skip)]`)
    /// proves `ModuleEvalFn` moves owned modules onto workers via
    /// `into_par_iter()` and never requires `M: Sync` (ADR 0119).
    #[derive(Module, Debug)]
    struct NonSyncModule {
        l: Linear,
        #[module(skip)]
        scratch: std::cell::Cell<u8>,
    }

    #[test]
    fn non_sync_module_scores_in_parallel() {
        let device = Device::flex();
        let template = NonSyncModule {
            l: LinearConfig::new(2, 1).init(&device),
            scratch: std::cell::Cell::new(7),
        };
        let reshaper = ModuleReshaper::new(template);
        let num_params = reshaper.num_params();
        let pop = Tensor::<2>::zeros([8, num_params], &device);

        let mut eval = ModuleEvalFn::new(reshaper, |m: &NonSyncModule, row_idx: usize| {
            m.scratch.set(u8::try_from(row_idx).unwrap_or(0));
            f32::from(m.scratch.get())
        });
        assert!(eval.is_parallel());
        let values = eval
            .evaluate_batch(&pop, &device)
            .into_data()
            .try_into_vec::<f32>()
            .expect("non-sync module fitness host-read");
        assert_eq!(values, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }
}
