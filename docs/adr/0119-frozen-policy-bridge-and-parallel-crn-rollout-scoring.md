# ADR 0119: `Frozen` policy bridge and parallel CRN rollout scoring

- **Status:** Accepted
- **Date:** 2026-12-26
- **Builds on:** [ADR 0025](0025-stateful-policy-rollout-contract.md), [ADR 0091](0091-scoring-genome-and-policy-seams-keep-only-what-generic-code-reads.md) (Decision 6), [ADR 0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md)

## Context

Weight-only neuroevolution in `rlevo` evolves flat parameter vectors (`Tensor<2>`) through any `Strategy`, reconstructs one Burn `Module` per row in `rlevo_evolution::ModuleEvalFn`, and scores policy modules via `rlevo_hybrid::RolloutFitness` over `StatefulPolicy<Obs, Act>`. Two gaps blocked evaluating and scaling evolved policies:

1. **No bridge from an evolved `StatefulPolicy` to `Agent`.** `StatefulPolicy<Obs, Act>` threads `&mut Hidden` from the caller so one decoded module or parallel workers can evaluate without `&mut self`. The evaluation harness (`rlevo-harness`'s `Evaluator::run_suite` / `EpisodicTrial`) drives `Agent<Obs, Act>`, which owns its per-episode state. Without a bridge, an evolved champion cannot be evaluated through `Evaluator::run_suite`.
2. **Sequential, unseeded rollout scoring.** `ModuleEvalFn::evaluate_batch` scored population rows sequentially on the calling thread, even though neuroevolution runs are dominated by independent per-genome rollouts. Meanwhile, `RolloutFitness::new` took an unseeded `Fn() -> E + Send + Sync`, leaving seeded stochastic environments either unseeded, forced into interior mutability (breaking parallel determinism), or tied to a shared mutable RNG.

## Decision

### 1. Keep both `Agent` and `StatefulPolicy`, bridged by `rlevo_hybrid::Frozen`

Both traits stay (ADR 0081 / simplification rule 4): `Agent` owns its internal state (for learners and harness evaluation), while `StatefulPolicy` keeps per-episode hidden state caller-threaded so decoded modules remain `&self`-callable across parallel rollouts. Merging them would force either `&mut self` on `StatefulPolicy` (requiring mutexes or per-episode clones of policy weights) or caller-threaded hidden state on every `Agent` (breaking memoryless RL agents and outside-author policies).

Add `pub struct Frozen<M, Obs, Act> where M: StatefulPolicy<Obs, Act>` in `rlevo_hybrid::frozen` (re-exported as `rlevo_hybrid::Frozen`):

- Carries **no Burn type and no `Device`** (consistent with ADR 0091 Decision 6: a policy that constructs tensors takes the device from its own weights).
- Holds `policy: M`, `hidden: Option<M::Hidden>`, and `PhantomData<fn(&Obs) -> Act>` (necessary because `Obs` and `Act` are type parameters on `StatefulPolicy`, so `M::Hidden` depends on them).
- Implements `Agent<Obs, Act>`:
  - `Frozen::new(policy)` does not invoke `StatefulPolicy::reset` eagerly; `Agent::act` lazily initializes `hidden` on the first step of each episode and ignores the driver's RNG.
  - Both `Agent::on_episode_end` and `Agent::set_training` clear `hidden = None`, preventing stale recurrent state from leaking across episodes or mid-episode phase transitions.
  - `on_transition` and `emit_metrics` keep their default no-op implementations.

### 2. `ModuleEvalFn` owns `rayon` row-parallel scoring without requiring `M: Sync`

`rlevo-evolution` already depends on `rayon`. `ModuleEvalFn` owns the parallel fan-out so every `ModuleEvalFn` consumer (supervised scoring, `RolloutFitness`, custom neuroevolution scorers) benefits from one implementation:

- The scorer bound changes from `F: Fn(&M) -> f32 + Send` to `F: Fn(&M, usize) -> f32 + Send + Sync`, receiving `(module, row_idx)`.
- `evaluate_batch` slices and unflattens all `pop_size` rows on the calling thread into `Vec<M>`, then scores via `modules.into_par_iter().enumerate()` when parallel (default `true`, toggled via `with_parallel(bool)` and read via `is_parallel()`).
- Moving owned modules onto worker threads with `into_par_iter()` requires only `M: Send` (already implied by `burn::module::Module`), never `M: Sync`, while `rayon`'s indexed `collect::<Vec<f32>>()` preserves exact row order `0..pop_size`.

### 3. `RolloutFitness` uses stateless Common Random Numbers (CRN)

`RolloutFitness::new` changes its factory from `Fn() -> E + Send + Sync` to a seeded `Fn(u64) -> E + Send + Sync` alongside a root `seed: u64`:

```text
RolloutFitness::new(reshaper, env_factory, seed, episodes_per_eval, max_steps_per_episode)
```

- For each episode $k \in \{0, \dots, \text{episodes\_per\_eval} - 1\}$, the environment seed is derived deterministically from `(seed, k)` via `seed_stream(seed, k as u64, SeedPurpose::Rollout).next_u64()`, where `SeedPurpose::Rollout = 12` is a dedicated domain-isolated variant in `rlevo_evolution::rng`.
- Every genome row in every generation faces the exact same episode seed sequence (stateless CRN). This eliminates thread-schedule dependence (parallel and sequential modes are bit-identical), preserves `EvolutionaryLoop::reset()` replay determinism, keeps `MemeticWrapper`'s `known_fitness` synchronized with re-evaluations, and ensures `best_fitness_ever` compares scores on a stationary evaluation benchmark.
- Episode rewards and the multi-episode mean accumulate in `f64` and narrow once to `f32` (`docs/rules.md` §3).
- `RolloutFitness` forwards `with_parallel(bool)` and `is_parallel()` to its inner `ModuleEvalFn`.

## Consequences

- Evolved policies (reactive or recurrent) can now be evaluated directly through `Evaluator::run_suite` by wrapping the unflattened champion in `Frozen::new(champion)`.
- Weight-only neuroevolution rollouts scale across CPU cores by default while remaining bit-identical to sequential execution (`with_parallel(false)`).
- Breaking changes (within the `v0.7.0` window):
  - `ModuleEvalFn` scorers now take `(&M, usize)` and require `Sync`.
  - `RolloutFitness::new` takes `env_factory: Fn(u64) -> E + Send + Sync` and `seed: u64`.
  - `SeedPurpose` gains the `Rollout` variant.
- `rlevo-hybrid` adds zero new Cargo dependencies and stays forward-only (`burn = ["std"]`).
