---
project: rlevo
status: active
type: reference
date: 2026-08-16
tags: [rules, conventions, constraints, architecture]
---

# rlevo Rules

Hard constraints and conventions that apply to every contribution. Read this before making any implementation decisions.

---

## 1. Workspace Structure
- The workspace contains exactly these crates, each with a single, bounded responsibility:
  - `rlevo-core` — agent / environment contract: `Observation`, `Action`, `Environment`, the agent seam (`Agent` and `Transition`, ADR 0095), the `Snapshot` struct and `ScalarReward` (ADR 0090), `EpisodeGuard` (the state machine behind `Environment::step`'s post-terminal contract, per ADRs 0044/0083), `HostRow` (an observation's host row, which the agent holding a device uploads; ADR 0102), the `evaluation` drive seam (`GenerationProbe`, per ADRs 0076/0077), the `util` module (`util::seed`'s deterministic seed-derivation primitives — `SeedStream`, `splitmix64` — per ADR 0004), and the **render trait surface** (`Scene`, `SceneSource`, `Point2`, `Rect`, `Image`, `Primitive`; ADR 0103). Re-exports `rand` as `rlevo_core::rand`: its `Agent::act` and every strategy's `init`, `ask` and `tell` take that release's `Rng`. No algorithm or environment implementations.
  - `rlevo-environments` — environment implementations (depends on `rlevo-core`). Environments with a 2-D visual view implement `rlevo_core::render::SceneSource`.
  - `rlevo-reinforcement-learning` — gradient-based RL algorithms, each implementing `Agent`; their configs, network traits and default networks; and the target-update rule. The parts the agents are built from (the replay buffers, loss kernels, exploration schedules, rollout buffers, the network `Slot`) are crate-private (ADR 0095), and `replay` exports only `PrioritizedReplaySettings`, the config opt-in. Depends on `rlevo-core`. `rlevo-environments` is a dev-dep only (used by examples / benches / integration tests).
  - `rlevo-evolution` — evolutionary strategy algorithms. Depends on `rlevo-core` (for `GenerationProbe`, `Landscape`, `SeedStream`).
  - `rlevo-hybrid` — hybrid RL + EA approaches. Hosts `StatefulPolicy` (the rollout-policy contract; `Hidden = ()` for a memoryless policy), `Frozen` (the device-free `StatefulPolicy` → `Agent` bridge for harness evaluation; ADR 0119), and `RolloutFitness` (parallel stateless-CRN rollout scoring, which an `EvolutionaryLoop` drives with any flat-genome strategy). Depends on `rlevo-core` and `rlevo-evolution`. It does not depend on `rlevo-reinforcement-learning`: nothing in it trains a gradient learner yet, and a dependency arrives with the code that uses it.
  - `rlevo-harness` — paradigm-neutral evaluation harness (light-touch dep on `rlevo-core`), named `rlevo-benchmarks` through 0.5.0 (ADR 0088). Carries no visualisation dependencies.
  - `rlevo-rerun` — the [rerun](https://rerun.io) adapter: a sink for the harness's runs, and the **only** crate that links `rerun`. Published, **not in `default-members`**, and on its own release line, since rerun guarantees a recording opens only across adjacent minor versions. Depends on `rlevo-core` and `rlevo-harness`; no other crate depends on it, the umbrella included: a consumer names it in their own manifest, so that a new rerun minor reaches them through a release of this crate alone.
  - `rlevo` — public API re-export aggregator; includes `rlevo-core`, `rlevo-environments`, `rlevo-reinforcement-learning`, `rlevo-evolution`, `rlevo-hybrid`, and the evaluation harness `rlevo-harness`, re-exported as `rlevo::harness` at its default features (ADR 0084). Re-exports Burn as `rlevo::burn` and is where a Burn backend is selected, through its `flex` (default) and `wgpu` features (ADR 0080). Its prelude carries `rand`'s `Rng` and `RngExt`.
  - `rlevo-examples` — example programs that require a sink crate (such as `rlevo-rerun`) or another crate not included in `rlevo` (including unpublished workspace crates). **Not in `default-members`** — opt in with `-p rlevo-examples`. Has no public library surface of its own. (ADRs 0012, 0084)
  - `rlevo-test-support` — `publish = false`, dev-only crate holding shared cross-crate test scaffolding (`LinearEnv`, Flex backend helpers, seeded baseline runners, assertion macros). Never a prod dep of any shipped crate. **Not in `default-members`**. (ADR 0024)
- `rlevo-core` is a contract crate: no algorithm or environment implementations land in it (as its bullet above states), and `util` remains its only shared-helper module. This is not a ban on executable code: a contract type enforces its own invariants, so validation and invariant-enforcement logic owned by a type defined here, and the bodies of provided trait methods, are part of the contract rather than exceptions to it (e.g. `probability.rs`, `rate.rs`, `bounds.rs`, `episode.rs`'s `EpisodeGuard`, `config.rs`'s constraint combinators). `util` holds one tenant: `util::seed`'s deterministic seed-derivation primitives, relocated from the harness crate (then `rlevo-benchmarks`) under ADR 0004.
- All shared dependencies must be declared in the root `Cargo.toml` `[workspace.dependencies]` table. Crates inherit via `{ workspace = true }`.
- Workspace resolver must remain `resolver = "3"`.
- All crates share a single version and license `MIT OR Apache-2.0` via workspace inheritance (`[workspace.package]` in the root `Cargo.toml`).

## 2. Naming Conventions

### Files and Modules
- File and module names: `snake_case` (e.g., `frozen_lake.rs`, `k_armed.rs`).
- Concept modules: singular noun (`state.rs`, `action.rs`, `environment.rs`).
- Collection modules (folders): plural noun (`grids/`, `landscapes/`, `toy_text/`).
- Maximum module nesting depth: 3 levels (e.g., `envs/toy_text/frozen_lake.rs`).

### Example target names

The filename of an example **is** its `cargo run --example <name>` target (Cargo auto-discovery — there is no `[[example]]` typo-check for `examples/*.rs`, so a mistyped name is unrecoverable except via Cargo's "similar name" hint). Keep names short and unambiguous:

- `snake_case`, **$\leq 24$ characters**, no abbreviations that drop letters (`constraints`, never `contraints`).
- Lead with the **subject**, not a filler verb: `state_constraints.rs`, not `continuous_state_with_constraints.rs`; `grid_agent.rs`, not `egocentric_grid_agent_demo.rs`. Drop `_demo` / `_example` / `_showcase` suffixes — the `examples/` directory already says it is one. *(Pre-existing longer names are grandfathered; apply this to new examples.)*
- For heavy `rlevo-examples` targets, prefix by sink so the required feature is obvious from the name: `rerun_<subject>` (needs `rerun`).
- Each example is owned by the crate whose `examples/` dir holds it; run it with that crate's `-p` (see the Example Scope Boundary section). Prefer the `justfile` recipe over typing the full `-p … --example …` line.

### Types and Traits
- Types and traits: `PascalCase` (e.g., `ScalarReward`, `Snapshot`, `DiscreteAction`).
- Error types: `PascalCase` enum or struct ending in `Error` (e.g., `StateError`, `EnvironmentError`, `ReplayBufferError`).
- Config types: `PascalCase` ending in `Config` (e.g., `FrozenLakeConfig`).
- Builder types: `PascalCase` ending in `Builder` (e.g., `ArchNasBuilder`).
- **In `rlevo-evolution` and `rlevo-hybrid`, "harness" means the evaluation harness** (`rlevo-harness`, which `rlevo` re-exports as `rlevo::harness`). A type that runs a strategy's generations is a loop: `EvolutionaryLoop`, `CoEvolutionaryLoop` (ADR 0085). Do not name a public type, module or function `harness` outside the evaluation harness, and in those two crates do not call a generation loop a harness in documentation, test names or local variable names. A search of them for the word finds the evaluator, cargo's `harness = false` key, and nothing else.
- **A suite has a base seed; a run has a seed** (ADR 0085). `EvaluatorConfig::base_seed` is the one number a whole suite is derived from: `SeedStream` turns it into a trial seed for each (environment, trial) pair, and that into an environment seed and an agent seed. A generation loop has a `seed`, the argument of `EvolutionaryLoop::new`, and under the harness it is one of those derived seeds. Do not call a loop's seed its "base seed", in a field name or in prose: the two numbers differ, and a reader who takes one for the other expects every trial to replay the same run. (`seed_stream`'s first argument is named `base` and keeps the name. It is a number a strategy draws once a generation to root that generation's operator streams, and neither of the two above.)

### Functions and Methods
- All functions and methods: `snake_case`.
- Constructors: `new()` (default), `with_config(config)` (alternate), `from_*()` (conversion).
- Accessors returning references: `config()`, `state()`, `arm_means()`.
- Predicate methods: `is_valid()`, `is_done()`, `is_terminated()`, `is_truncated()`.
- Dimension: the associated constant `Observation::SHAPE`. There is no `shape()` method, and `Action` has no shape at all (ADR 0100, ADR 0101).
- Mutation methods: `update()`, `reset()`, `step()`, `add()`, `record()`.
- **A generation loop that a person drives has `step()`, which returns nothing, and `is_done()`, which is asked before each call** (ADR 0085): `while !evo_loop.is_done() { evo_loop.step(); }`. A `step()` that returns a bare `bool` makes the caller remember which way it points, and a loop written on it checks the budget after the work instead of before. This is not a rule for every method that advances something. `Environment::step` returns a `Snapshot` that carries its status, and `GenerationProbe::advance` returns `None` once the budget is spent: each is called by a generic evaluator and returns more than a flag. A new driver offers the pair for people and a `GenerationProbe` impl for the evaluator, and builds the second from the first (`begin` is `reset`; `advance` is `is_done`, then `step`, then the metrics).
- Builder chain methods: `.with_*()` (fluent), `.build()` (finalize).

### Struct Field Encapsulation

The workspace allocates invariant enforcement across three mechanisms. Which one
applies is decided by the *kind* of struct, not case by case:

- **`*Config` types keep `pub` fields.** A config is a hyperparameter record; `GaConfig { pop_size: 64, ..Default::default() }` is the tuning idiom the library exists to serve. Config types are bound by the **Config Validation Contract** — the consumer calls `config.validate()?` at construction — and are **exempt** from the encapsulation rule below.
- **A step result is plain data.** `Snapshot<O>` has four `pub` fields (`observation`, `reward`, `status`, `metadata`) and no accessors: it holds no invariant between them, is returned by value, and is read and destructured by every driver (ADR 0090). Its constructors `running`, `terminated` and `truncated` name the status.
- **State / params / genome structs do not expose `pub` data-bag fields.** A `*State`, `*Params`, or `*Genome` type keeps its fields private (or `pub(crate)` when a family of in-crate operators mutates it in place) and exposes `#[must_use]` read accessors named after the field (`fitness()`, `best_fitness()`, …). This prevents external — or careless internal — code from struct-literal-constructing a structurally invalid value (mismatched lengths, out-of-range probabilities, a broken derived tail) that only panics generations later.
- **Guarded construction.** A struct with a checkable invariant offers a validating `try_new(...) -> Result<Self, ConfigError>` (structural checks: lengths agree, counts non-zero) as its public entry point; the trusted in-module construction path may keep a struct literal. A struct with no invariant offers an infallible `new`. Hyperparameter-bearing `*Params` follow the Config Validation Contract below and expose their overrides through validating `with_*` setters, not `pub` fields.
- **An invariant that must survive struct-literal construction goes in a validated newtype, not behind a private field.** Follow the shape (`Bounds`, `Probability`, `NonNegativeRate`): private inner field, `new` (panicking, for literals) / `try_new` (`Result`), a dedicated `Copy` error, `#[serde(try_from)]`. A newtype is **transitive** — it holds inside a  config, inside a `*Params`, after `Deserialize`, and after a  `Clone`-then-mutate — whereas field privacy guards exactly one boundary. A  `pub` field of a validated newtype is therefore safe under struct-literal  construction; `GaConfig`'s `bounds: Bounds` / `mutation_sigma: NonNegativeRate`  are the reference (`algorithms/ga.rs:73-89`). Such a field **removes** its  paired `config::` check from `validate()` rather than duplicating it.
- **`#[non_exhaustive]` is for enums, never structs.** It is used here for its  match-exhaustiveness meaning (`EnvironmentError`, `RecordError`, `EnvFamily`,  …), not to forbid struct literals. On a struct it also forbids cross-crate  `..Default::default()`, breaking the tuning idiom above while buying no  validation guarantee (a builder's `build()` must still call `validate()`).  Applying it to a struct requires its own ADR.
- **Validate first, destructure second.** A config-consuming constructor calls  `validate()` before reading any field, so no field is acted on ahead of its  own check.
- **An accessor on a config must be total.** A method that reads config fields  without constructing anything must return a documented sentinel for values  `validate()` rejects, never panic — `C51TrainingConfig::delta_z` returning  `f32::NAN` for `num_atoms < 2` is the reference (`c51/c51_config.rs`).

### Constants and Associated Constants
- Constants: `UPPER_SNAKE_CASE` (e.g., `ACTION_COUNT`, `MAX_STEPS`, `GOAL_STATE`).
- No rank parameter on a domain trait (`Observation`, `Action`, `HostRow`, `Environment`): an observation's rank is `SHAPE.len()`, and an action's size is `ACTION_COUNT` or `COMPONENTS`.
- `BOR` is the model's input rank, the rank of the batched observation tensor. An agent asserts `O::SHAPE.len() + 1 == BOR` when it is built (ADR 0101).

### Generic Parameters
- Domain bounds: `O: Observation` (`O: HostRow` where an agent reads the row), `A: Action`.
- An agent's only const generic is `BOR`, the model's input rank. A batch of continuous actions is always `Tensor<2>`, `[batch, COMPONENTS]`, so no action rank is written.
- Place all non-trivial bounds in a `where` clause, not inline.

---

## 3. Trait Design Constraints

- **A `pub trait` in a published crate stays only if one of these holds** (ADR 0081): it has at least two production implementors that differ and at least one generic consumer that bounds on it; or it is the seam an audience is asked to implement (an environment, an agent, an optimisation strategy); or it exists for coherence (a blanket impl has to hang on something) or to carry associated consts and types a function cannot. Otherwise the concept is a type, an enum, a closure or a documented convention.
- **A public struct, enum or function is public because a user writes its name.** One that nothing outside its module constructs, matches on or calls is private.
- **A feature not yet written is no reason for a `pub` item.** An item whose only justification is such a feature is deleted and returns in the change that writes the feature.
- **A pull request that changes the public surface reports its surface delta**: the diff of `tools/public-surface.sh <crate>` at the base commit and at the branch, per crate. An addition says what it replaces.
- Every public trait must have a doc comment explaining its purpose and when to implement it.
- Associated types use singular nouns matching the concept (`type ObservationType`, `type ActionType`).
- Provided default method implementations must be conservative and correct for all conforming types; document any assumptions.
- Trait methods that can fail return `Result<T, DomainError>` — never `Option` for error signalling.
- Marker traits carry `const` or zero methods; they must not grow methods unless the concept fundamentally requires it.
- Do not add blanket impls without a documented invariant justifying them.
- An index tensor **derived from float arithmetic** is clamped to  $[0, \text{extent}-1]$ before reaching `scatter`/`gather`/`select`. GPU backends do  not bounds-check — `burn-cubecl`'s scatter kernel is `launch_unchecked` and  `cubecl-wgpu` sets `bounds_checks: false` — so an out-of-range index  silently writes into an unrelated tensor's buffer instead of panicking. One  site today (`c51/projection.rs`); the rule is forward-looking for Rainbow /  IQN / FQF, which all derive indices from floats.

### Core Trait Invariants (these must never be violated by implementations)

| Trait | Invariant |
|-------|-----------|
| `Observation` | Every entry of `SHAPE` is `> 0` (**not** type-enforced — this is the implementor's obligation). The rank is `SHAPE.len()`; no parameter declares it. There is no `numel()` on this trait, so no shape/element-count product identity applies here. The supertrait list is exactly `Debug + Clone + Send + Sync` — a serde bound is declared at the consuming seam, never here |
| `DiscreteAction` | `from_index(a.to_index()) == a` and `from_index(x).to_index() == x` for all valid `x` |
| `ContinuousAction` | `as_slice().len() == COMPONENTS` always, and `from_slice` accepts exactly `COMPONENTS` values; `COMPONENTS` is the one authority for a continuous action's size (ADR 0038, ADR 0100) |
| `BoundedAction` | `low().len() == high().len() == COMPONENTS`, and `low()[i] < high()[i]` for all `i` |
| `HostRow` | Requires `Observation`. `write_host_row` pushes exactly `SHAPE.iter().product()` plain `f32` values, appended (never clearing `buf`) (ADR 0089, ADR 0101) |
| `ScalarReward` | the default is zero, the additive identity: `r + ScalarReward::default() == r` |
| `ReplayStrategy<T>` (crate-private since ADR 0095) | `len()` never exceeds capacity; every freshly sampled id resolves via `get()` until evicted |
| `PrioritizedReplay<T>` (crate-private) | `priorities.len() == items.len() == min(pushes, capacity)` — the two vectors are grown and overwritten together and are never popped. The `SumTree` index is *not* length-parallel: it allocates all `capacity` slots up front, so the tree-side statement is that slot `s` carries non-zero mass iff `s < items.len()` |

### Optimisation direction — maximise-native

The engine is **maximise-native**: *higher fitness is always better*. This is the
single internal convention across the whole library (RL, evolutionary, NEAT).

- Every `Strategy`, operator, shaping rule, local searcher, and metric  aggregation in `rlevo-evolution` works purely in **canonical (maximise)**  space and is **sense-unaware** — it never sees an `ObjectiveSense`. Best is the  largest value; the worst-value sentinel is `f32::NEG_INFINITY`. Fitness hygiene  is one rule: $\text{NaN} \to -\infty$ (worst), $+\infty \to \text{f32::MAX}$ (still ranks  top, and finite so it can be compared, stored, and summed *at all* — it bounds  the **value**, not a reduction over values), $-\infty$ passes through.
- An objective declares its natural direction with  `rlevo_core::objective::ObjectiveSense { Minimize, Maximize }`. Fitness  functions and landscape adapters return **natural** values — **never  hand-negate** a cost into a reward.
- Cost objectives are reconciled into canonical space at **exactly one  chokepoint**: the `EvolutionaryLoop` (and the `FromLandscape` adapter that carries the sense). The loop negates a  `Minimize` objective before `tell` and maps metrics back to the declared sense  for reporting (`best_fitness` reads as the natural cost — Sphere → 0).
- `BatchFitnessFn::sense()` is **required, no default** — a reward/accuracy  objective must declare `Maximize` explicitly so it cannot be optimised  backwards by omission. Only `Landscape::sense()` defaults (to `Minimize`, since  a landscape is a cost surface by definition).
- **Compare floats with `total_cmp`, never `partial_cmp`.** `f32`/`f64`  comparisons in sorts, `max_by`/`min_by`, and argmax use `total_cmp` — a  deterministic total order. `partial_cmp(..).unwrap()` panics on any `NaN`  operand, and `partial_cmp(..).unwrap_or(Equal)` places `NaN` non-deterministically. There is no clippy lint for this footgun  (`clippy::unwrap_used` is too broad to enable workspace-wide), so it is a review-enforced convention.
- **Sanitise fitness before comparing it.** `total_cmp` alone is *not* enough for  fitness ordering: Rust's `f32::NAN` is a *positive* NaN, so `total_cmp` ranks it  as the **maximum** — a raw `fit[b].total_cmp(&fit[a])` descending sort would put  a `NaN`-fitness member *first* (as the best). Under maximise-native `NaN` is the  **worst**, so map it to $-\infty$ first with `rlevo_evolution::fitness::sanitize_fitness` (the single rule of the Optimisation direction convention above; public since ADR 0086, so a strategy written outside the crate calls the same function) and then `total_cmp`:
  ```rust
  let sane: Vec<f32> = fitness.iter().map(|&f| sanitize_fitness(f)).collect();
  order.sort_by(|&a, &b| sane[b].total_cmp(&sane[a])); // best first; NaN last
  ```
Non-fitness float comparisons (geometry, eigenvalues, argmax over logits) use plain `total_cmp` — only *fitness* needs the sanitise step. This per-site rule is  the **correctness floor** and stays even where a driver chokepoint pre-sanitizes: direct (non-loop) callers — unit tests, custom drivers — bypass  the chokepoint, so every ordering/argmax/champion-write site sanitizes locally. For a whole `Tensor<1>` on the hot path use `sanitize_fitness_tensor` (one device op, public beside the scalar) instead of a host round-trip; a hand-written ask/tell loop calls it on the negated tensor before `tell`. **A `Strategy::tell` that pulls fitness to host sanitizes once at the pull**,  and the ordering/argmax/champion-write sites downstream *in that function* may  then assume it. One `.map(sanitize_fitness)` on the `Vec<f32>` the pull already  produces is cheaper and more greppable than re-deriving a `sane` buffer at each  site — and it stops the raw value reaching a *persistent* per-slot cache, where  a `NaN` freezes that individual for the rest of the run (#131: `state.fitness`  in the metaheuristic family). Sanitizing only the compared value is an under-fix: the accept-store writes the raw value back.
- **Reduce sanitized fitness in `f64`.** Sanitizing bounds a value; only the  accumulator width bounds a *reduction*. `f32::MAX` is finite, so it joins a  sum, and `f32::MAX + f32::MAX == f32::INFINITY` — two saturated members blow an  `f32` mean to $+\infty$, and one blows an `f32` variance. So: **a  reduction over sanitized fitness accumulates in `f64` and narrows to `f32` at  most once, after the reduction**. "Reduction" is any fold over  fitness magnitudes — sum, mean, variance, weighted sum — and it binds  **transitively**: a stored `f32` field holding a sum or mean of fitness is  itself a fitness magnitude, so reducing over *it* is covered (this is exactly  `allocate_offspring`). Use `fitness::sanitized_mean` / `fitness::sanitized_sum`  rather than hand-rolling the accumulator. Ordering, single-value comparison,  and argmax are **not** covered and stay `f32` — saturation is order-preserving,  so the sanitize-then-`total_cmp` bullet above is complete for them. A reduction  and the terms compared against it must be sanitized by the **same expression**: a sanitized total with an unsanitized numerator yields an infinite share, and  $\infty\text{.floor() as usize}$ saturates to `usize::MAX`.
- **A device reduction bounds its terms instead.** The rule above governs **host  iterator reductions**, where the caller owns the accumulator. `Tensor::sum()`  accumulates in `B::FloatElem`, which the backend fixes and Burn exposes no knob  for, so an on-device reduction satisfies the rule by bounding its *terms* — for example, dividing by the population's max-abs magnitude before centering, so for a finite population every squared centered term lands in `[0, 4]` (ADR 0069 Decision 4, as restated by ADR 0091). Do not reach for a device→host round-trip to get an `f64` accumulator; that is the cost `sanitize_fitness_tensor` exists to avoid.

---

## 4. Error Handling

- All error types must implement `std::error::Error` + `std::fmt::Display` + `std::fmt::Debug`.
- Prefer enum error types with structured variants over string-based errors:
  ```rust
  pub enum StateError {
      InvalidShape { expected: Vec<usize>, got: Vec<usize> },
      InvalidData(String),
      InvalidSize { expected: usize, got: usize },
  }
  ```
- Return `Result<T, SpecificError>` — never erase error types with `Box<dyn Error>` in library-facing APIs.
- Domain boundaries: `EnvironmentError` for environment ops, `ReplayBufferError` for buffer ops.
- **Never `.unwrap_or_default()` a tensor host-read.** A host-read of a tensor (`into_vec`, `as_slice`, `to_vec` on `TensorData`) must propagate the transfer error — as a structured error in production code, or  `.expect("<named invariant>")` where the read cannot fail by construction  (e.g. a tensor the same function just built). `.unwrap_or_default()`  substitutes an **empty buffer** for a real dtype/device failure, which  surfaces later as a misleading out-of-bounds panic far from the cause. There is no clippy lint narrow enough for this footgun, so it is a review-enforced convention.
- **Panics are permitted only for programming errors** (index out of bounds, dimension mismatch, or an out-of-domain argument to a single documented builder setter or guarded constructor — see the Panic Contracts table and the Config Validation Contract below). Document every panic site in a `# Panics` doc section.
- Never panic in response to user-supplied runtime data; return `Err(...)` instead. A `Deserialize`-able config *is* user-supplied runtime data.

### Documented Panic Contracts

| Site | Condition |
|------|-----------|
| `DiscreteAction::from_index(i)` | `i >= ACTION_COUNT` |
| `ContinuousAction::from_slice(v)` | `v.len() != COMPONENTS` |
| `SumTree::new(capacity)` | `capacity == 0` or `capacity > MAX_BUFFER_CAPACITY` — crate-internal defence in depth; `PrioritizedReplayConfig::validate` rejects both first, so no public call path reaches it |
| `ImportanceExponent::new(b)` | `b` not finite or $\notin [0, 1]$ — use `try_new` for runtime-derived values |
| `Priority::new(p)` | `p` not finite or not `> 0` — use `try_new` for runtime-derived values |
| `RolloutBuffer::new(capacity, action_dim)` | either argument `== 0` or `> MAX_BUFFER_CAPACITY`; or `capacity * action_dim` overflows `usize` or exceeds `MAX_BUFFER_CAPACITY` — **both factors can be in range while the product is not** |
| `TimeLimit::new(env, max_steps)` | `max_steps == 0`. An episode cannot be cut before its first step, so a cap of zero has no meaning; every caller passes a constant, and Gymnasium's `TimeLimit` refuses it too |
| `RolloutFitness::new(.., episodes_per_eval, max_steps_per_episode)` | `episodes_per_eval == 0` or `max_steps_per_episode == 0` — zero episodes would divide by zero, and a zero step cap would score every genome identically at `0.0` |
| `Slot::get()` / `Slot::step_with(opt, lr, grads)` | the slot is poisoned: an earlier `step_with` unwound inside `Optimizer::step` and lost the module. Every agent method that reads a trainable network inherits this through `get` |
| `RapierWorld::{body, body_mut, joint, joint_mut, body_is_in_contact}` | a handle the environment holds names no body or joint in its world. The five are crate-internal; `step` and `scene` of `LunarLanderDiscrete`, `LunarLanderContinuous`, `BipedalWalker` and `CarRacing` inherit the panic through them. Like the `Slot` row, the condition is a state and not an argument, and only an earlier programming error reaches it: each environment builds its bodies in one function and removes none (ADR 0108) |
| `Rapier3DWorld::{body, body_mut}` | a body handle names no body in the world it is read from. The two are crate-internal; `Rapier3DBackend`'s `get_pose`, `get_vel` and `contact_force` inherit the panic through them, and so do `step` of the four locomotion environments and `InvertedPendulum`'s `scene`. As in the row above, only an earlier programming error reaches it (ADR 0109) |
| `Grid::new(w, h)` | `w == 0`, `h == 0`, or `w * h` overflows `usize` |
| `Grid::set(x, y, e)` | `(x, y)` out of bounds — use `Grid::try_set` for data-driven writes |
| `SimulatedAnnealingParams::with_max_iters` | `max_iters == 0` |
| `SimulatedAnnealingParams::with_initial_temp` | value not finite or not `> 0` |
| `SimulatedAnnealingParams::with_cooling` | `Geometric` $\text{factor} \notin (0, 1)$; `Linear` `delta` not finite or not `> 0` |
| `SimulatedAnnealingParams::with_min_temp` | `min_temp` not finite or `< 0` |
| `SimulatedAnnealingParams::with_step_size` | `step_size` not finite or not `> 0` |
| `HillClimbingParams::with_max_iters` | `max_iters == 0` |
| `HillClimbingParams::with_step_size` | `step_size` not finite or not `> 0` |
| `HillClimbingParams::with_step_decay` | `step_decay` not finite, `<= 0`, or `> 1` |
| Batch rank assertion | `O::SHAPE.len() + 1 != BOR`. Every agent constructor (and `upload_rows`) asserts it in a `const` block, so it is a build error naming the instantiation: `cargo build` and `cargo test` report it, `cargo check` does not instantiate the function and does not (ADR 0101). |
| `KArmedBandit::with_config`, `NonStationaryBandit::with_config`, `AdversarialBandit::with_config`, `ContextualBandit::with_config` | `K == 0`, or `C == 0` on `ContextualBandit`. Each asserts it in a `const` block, so it is a build error like the batch rank assertion, and `with_seed` and `Default` go through `with_config`. |
| `DqnAgent::learn_step`, `DqnAgent::act_greedy_with`, `C51Agent::learn_step`, `C51Agent::act_greedy_with`, `QrDqnAgent::learn_step`, `QrDqnAgent::act_greedy_with` | The model's action axis is not `A::ACTION_COUNT`, or its last output dimension is not the config's `num_atoms` (C51) or `num_quantiles` (QR-DQN). Neither the model trait nor the config ties those widths to the agent, so forward sites check them and name both counts. Each agent's `Agent::act` reaches the same check on its greedy branch. |
| `PpoAgent::act`, `PpgAgent::act` | Each agent's `Agent::act`. The policy head's width is not the action type's: `num_actions()` against `A::ACTION_COUNT` for a categorical head, `action_dim()` against `A::COMPONENTS` for the Gaussian head. The agent does not name its action type, so no constructor can tie the two, and the first `act` checks it and names both counts. Without the check a wider categorical head ran until it first sampled an index the action type lacks, and a narrower one ran for good without the actions it has no logit for (ADR 0114). |
| `ops::selection::tournament_*` | `fitness.is_empty()` or `tournament_size < 2` |
| `ops::selection::truncation_*` | `fitness.is_empty()` or `top_k > fitness.len()` |
| `ops::selection::{tournament_select, truncation_select}` | `population.dims()[0] != fitness.len()` |
| `ops::crossover::{blx_alpha, uniform_crossover, binary_uniform_crossover}` | parents differ in shape |
| `ops::mutation::gaussian_mutation_per_row` | `sigmas.len() != population N` |
| `ops::replacement::elitist` | `k > pop_size` or $\text{pop\_size} - k > \text{offspring count}$ |
| `ops::replacement::mu_plus_lambda` | `mu > parent count + offspring count` |
| `ops::replacement::mu_comma_lambda` | `mu > offspring count` (i.e. \\(\lambda < \mu\\) |
| `local_search::simulated_annealing::{refine, refine_with_known_fitness}` (via `refine_impl`) | `max_iters == 0` |
| `local_search::hill_climbing::{refine, refine_with_known_fitness}` (via `refine_impl`) | `max_iters == 0` |

`SimulatedAnnealingParams::with_*` / `HillClimbingParams::with_*`, `SumTree::new`, and `ImportanceExponent::new` / `Priority::new` are the blessed **setter-guard** exception: a single guarded constructor or setter taking a compile-time-known value may panic on an out-of-domain argument because the panic points at the offending call site. Two shapes admit this exception. For `ImportanceExponent` / `Priority`, `new`/`try_new` is the discriminator that keeps it honest: `new` is for literals and `Default`s, where the bad value sits at the call site; `try_new` is mandatory for anything derived from runtime data, and `Deserialize` must route through `try_new`. `UniformReplay` keeps a panicking `new(capacity)` for its tests only; every agent builds one through `from_config(UniformReplayConfig)`, which calls `validate()` and returns `Result`. **`UniformReplayConfig` is the single home of the capacity predicate** (non-zero, at most `MAX_BUFFER_CAPACITY`): the six off-policy agent configs delegate to it and relabel the resulting `ConfigError` to name their own `replay_buffer_capacity` field, rather than re-deriving the bound — a `nonzero`/`at_most` pair written by hand under `algorithms/` is a guard-test failure, not a style preference. `SumTree` is crate-private, and outside its own test module — which constructs it directly to pin the panic — its only caller is `PrioritizedReplay::new`, which calls `PrioritizedReplayConfig::validate` first. Its assert is therefore defence in depth against a future in-crate caller that skips the chokepoint, not a contract an external caller can violate. They do **not** replace whole-config validation — see below.

`RolloutBuffer::new` is a tabled guarded constructor that sits outside both shapes above, and the difference is worth stating. `RolloutBuffer::new(capacity, action_dim)` is the case that looks config-guarded and is not: `capacity` is `PpoConfig::batch_size()`, which `validate()` does bound, but `action_dim` comes from `policy.action_dim()` at runtime and is bounded nowhere, so the **product** assert is a real guard rather than defence in depth. Do not "simplify" it away on the reasoning that the config already checked capacity; it did not check this.

`Slot::get` / `Slot::step_with` is the one row whose condition is a state rather than an argument. The state is only reachable through an earlier programming error: a panic inside `Optimizer::step` (a shape mismatch, a device OOM) that has already unwound once. The module was moved into `step` and dropped during that unwind, so there is nothing to return an `Err` about. The agent has no network left, and the remedy is to rebuild it. `Slot::is_poisoned` is the non-unwinding check. `Slot`'s own docs say why a drop guard, `catch_unwind` or a per-step clone cannot close the window.

### Config Validation Contract

- Every public `*Config` (and any hyperparameter-bearing builder) implements `rlevo_core::config::Validate` — `fn validate(&self) -> Result<(), ConfigError>`. `ConfigError` names the config, the field, and the violated `ConstraintKind` (structured, allocation-free).
- A config **value** must be finite — `NaN` and $\pm\infty$ are rejected as  `ConstraintKind::NotFinite`, checked before every other float constraint.  A config **bound** may be $\pm\infty$:  `in_range(C, f, 0.0, f64::INFINITY, x)` is the correct spelling of  "non-negative, unbounded above", and is deliberately the *only* spelling —  there is no `finite_*` helper beside it. A half-open *range* belongs in `Bounds`, not in `ordered`.
- Construction that consumes a **caller-supplied or deserialized** config calls  `config.validate()?` and returns `Result<_, ConfigError>`. It **must not panic** — a config can arrive via `Deserialize` or struct-update syntax with no guarded setter, and such data falls under the "never panic on user-supplied runtime data" rule above.
- `Default` construction stays infallible, but every `impl Validate` unit-tests that its own `Default` passes `validate()` (a library default must be valid).
- **A value that depends on the run has no default** (ADR 0087). A config field whose right setting is a property of the run it is used in, its length most of all, is an argument of the constructor and not a number the library fills in. `GwoConfig`, `WoaConfig` and `SalpConfig` take the number of generations their schedule is paced over as the third argument of `default_for`: a strategy never sees the loop's budget, no constant is right for two loops of different lengths, and a wrong one fails without a sign, in a run that completes and has not converged. A default is for a value that is sound whatever the run: a rate, a domain, a shape constant. A test that runs such a strategy passes the budget it gives the loop.
- The line: a **setter guard** (`with_x(v)`) may panic on one out-of-domain argument at its call site; validating an **assembled config as a whole** (cross-field invariants, or fields set without a guarded setter) returns `ConfigError`. If an invalid value can arrive via `Deserialize`, it must be an `Err`, never a panic.
- Config fields stay **`pub`**. This contract — not encapsulation — is the whole of a config's enforcement, so a new  config-consuming constructor adopting `validate()?` is not optional. Any invariant that must hold independently of that chokepoint belongs in a validated newtype.
- **A minimum-count constraint uses `config::at_least`, yielding `ConstraintKind::TooSmall`.** An `at_least` guard **replaces** its paired `nonzero` rather than sitting beside it (same rule as a validated newtype) — `at_least(.., min)` with `min >= 1` subsumes `nonzero`, so keeping both leaves a branch that cannot fire. `ConstraintKind::Custom` is reserved for a floor **derived** from a non-obvious invariant that prose must defend: `MemoryConfig`'s Invariant M and `GoToDoorConfig`'s four-distinct-doors bound are the reference cases. **Do not write a `Custom` message asserting a mechanism that a value one below the floor does not actually violate** — most grid floors are task convention, not geometry, and several build clean boards below their declared minimum, so cause-naming prose would be false in the source. `TooSmall` states the policy, which is true.
- **A minimum enforced only in `FromStr` is not enforced.** `validate()` is the chokepoint every construction path shares; `from_str` is a second door onto the same contract, so it delegates (`cfg.validate().map_err(..)?`) rather than re-checking. Splitting a bound across the two doors is how the nine grid environments admitted configs that `from_str` refused. Where a constant's value is *derived* (a parity rule, a geometric offset), add a `const _: () = assert!(..)` pinning the derivation so lowering it breaks the build rather than the output — `grids/memory.rs` and `grids/four_rooms.rs` are the reference cases.
- **No config loader exists in the workspace yet.** The first one added (run manifest, config file, checkpoint restore) owns the `Deserialize` half of this contract: call `validate()?` on the decoded value and propagate the `Err`. ~22 configs derive `Deserialize` plainly, so a decoder will otherwise accept values `validate()` rejects.
- **Migrating a `config::ordered(C, field, lo, hi)` pair to a single `Bounds` field discharges the *ordering* half of that check, not the *strictness* half.** `config::ordered` is a strict `<` and rejects `lo == hi`; `Bounds` deliberately permits the degenerate zero-width range. Where zero width is a misconfiguration, spell the strict case as `config::nondegenerate_bounds(C, field, bounds)`.
- **Enforcement of that strictness is deliberately asymmetric by crate.** In `rlevo-reinforcement-learning` it is test-enforced by `crates/rlevo-reinforcement-learning/tests/bounds_strictness_guard.rs`, a mechanical guard in the shape of `rng_seeding_guards.rs`. In `rlevo-evolution` and `rlevo-environments` it is review-enforced convention -- zero width is legitimate for nearly every `Bounds` field there. The one place it bites is mitigated with a `debug_assert!` in `default_for` (`local_search/simulated_annealing.rs`, `local_search/random_restart.rs`): a zero-width `bounds` would silently derive `step_size` / `perturbation` as `0.0`, leaving the search unable to move.

---

## 5. Tests, Benches, and Examples — Placement

This section is the **single decision authority** for where any test, bench, or example goes. When adding any of the three, classify by **purpose first, scope second**.

### Step 1 — Classify by purpose (these three are never interchangeable)

| If the artifact… | it is a… | purpose |
|---|---|---|
| asserts a correctness property and **fails the build** when violated | **test** | verification |
| measures runtime / throughput / allocations under `criterion` | **bench** | performance measurement |
| is a runnable program demonstrating real usage, **never asserted against** | **example** | demonstration |

If one file does two of these (e.g. an example that also asserts), **split it** — an example is not a test, and a bench is not an example with timing prints.

### Step 2 — Classify by scope, then place

| Artifact         | Scope (what it touches)                                     | Lives in                                       | Run with                                       |
| ---------------- | ----------------------------------------------------------- | ---------------------------------------------- | ---------------------------------------------- |
| Unit test        | invariants inside **one source file**                       | in-source `#[cfg(test)]`, owning crate         | `cargo test -p <crate>`                        |
| Integration test | **one crate's** public surface                              | `<crate>/tests/`                               | `cargo test -p <crate>`                        |
| Integration test | **$\geq 2$ crates** together                                      | `crates/rlevo/tests/` (flat)                   | `cargo test -p rlevo`                          |
| Bench            | **one crate's** hot path                                    | `<crate>/benches/` + `[[bench]]` in that crate | `cargo bench -p <crate>`                       |
| Bench            | **cross-crate** throughput (env + agent + record sink)      | `crates/rlevo/benches/`                        | `cargo bench -p rlevo`                         |
| Example          | everything it uses is reachable **through `rlevo`** at default features | `crates/rlevo/examples/`           | `cargo run -p rlevo --example <name>`          |
| Example          | needs a sink crate (e.g. `rlevo-rerun`) or another crate not included in `rlevo` | `crates/rlevo-examples/examples/` | `cargo run -p rlevo-examples --example <name>` |

The single rule that unifies the table: **single-crate scope stays in that crate;
multi-crate scope moves up to the umbrella `crates/rlevo/`** — except heavy examples,
which move *sideways* to `crates/rlevo-examples/` (see the Example Scope Boundary section for the exact dep test).

### Step 3 — Decision procedure (apply in order)

1. **Purpose** — assert correctness → *test*; measure performance → *bench*; demonstrate
   usage → *example*. Pick exactly one.
2. **Scope** — does it exercise one crate or several? One → owning crate. Several → umbrella.
3. **External / sink dependencies (examples only)** — does it need a sink
   crate (such as `rlevo-rerun`) or another crate not included in `rlevo`
   (including unpublished workspace crates)?
   Yes → `crates/rlevo-examples/`; No → `crates/rlevo/examples/`.
   This test is dependency-based, not scope-based. Using the harness itself
   (`rlevo::harness`) does not make an example heavy (ADR 0084).

### Three-tier test placement rule

| Test kind | Lives in | Discovered by |
|---|---|---|
| Unit tests (`#[cfg(test)]` modules inside source files) | The owning source file, in the owning crate | `cargo test -p <crate>` |
| Single-crate integration tests (exercises one crate's public surface) | `<crate>/tests/` in the owning crate | `cargo test -p <crate>` |
| Cross-crate integration tests (exercises two or more crates together) | `crates/rlevo/tests/` (flat, no subdirectories) | `cargo test -p rlevo` |

Supplementary rules:
- **Unit tests stay in-source.** Do not move a `#[cfg(test)]` block to `tests/` just because a file grows large; in-source placement keeps the test adjacent to the invariant it checks.
- **Single-crate integration tests belong to their crate.** `cargo test -p rlevo-environments` must run them without pulling the full umbrella cone.
- **Cross-crate tests are flat in `crates/rlevo/tests/`.** Do not add subdirectory structure unless paired with explicit `[[test]]` Cargo.toml entries — prefer flat; test names are unique workspace-wide.

### Bench placement rule

- **Scope of `benches` (cargo bench).** A `[[bench]]` target exists to **micro-benchmark core logic** and must **strictly measure execution time or resource allocation** (CPU time, throughput, allocations/peak memory) under `criterion`. It is not a correctness test, not a demo, and not an evaluation run of an agent against an environment (that is `rlevo-harness`). If a "bench" asserts a result or prints a story instead of producing timing/allocation numbers, it is misfiled — move it to a test or an example.
- **`[[bench]]` entries stay in their owning crate** when measuring a single-crate hot path; declare `criterion` as a `dev-dependency` there.
- **Cross-crate throughput benches** (those that drive an env + agent + record sink together) live in `crates/rlevo/benches/`.
- A bench that needs `rlevo-harness` evaluation-harness machinery is **not** a `[[bench]]` target — it is either an example or a harness-internal helper. Do not smuggle it into a `benches/` dir.
- `harness = true` (libtest) benches are forbidden; all benches use the `criterion` harness (`harness = false`).

### Unit tests live inside `/src`

- **Unit tests live in the source file they verify**, inside an in-source `#[cfg(test)] mod tests { ... }` block at the bottom of the `.rs` file under `<crate>/src/`. They are never relocated to a `tests/` directory — that directory is reserved for integration tests against the crate's *public* surface.
- Because they compile inside the module, unit tests may exercise **private** items (non-`pub` functions, fields, and helpers); integration tests in `tests/` cannot. Use the in-source location precisely when you need to assert an internal invariant that is not part of the public API.
- Gate the module with `#[cfg(test)]` so it is excluded from release builds and adds zero cost to the shipped crate.
- One `mod tests` per source file; keep each test adjacent to the code it checks rather than collecting tests for several files into one module.

### Unit-test conventions

- Test names follow `test_[type_or_trait]_[behavior]_[condition]` (e.g., `test_discrete_action_roundtrip`, `test_environment_reset_clears_state`).
- Every test module must include mock/test types prefixed with `Test`, `Mock`, or `Simple`.
- Test types must derive `Debug` and `Clone`; implement only the minimum traits required.
- Coverage requirements per trait:
  - All required methods
  - All provided default methods that have non-trivial logic
  - Round-trip conversions (to/from index, to/from tensor, to/from slice)
  - Boundary values, empty/full collections, zero, infinity, NaN where applicable
  - All documented panic conditions via `#[should_panic(expected = "...")]`
- Floating-point comparisons use `(a - b).abs() < 1e-6` or the `approx` crate; never `==`.
- Always include an assertion message explaining what the assertion verifies.
- `MockEnvironment` inside `rlevo-core` tests is the canonical reference for correct `Environment` trait usage.

---

## 6. Documentation

- Every public item must have a doc comment. Zero-exception policy.
- Modules use `//!` inner doc comments at the top of `lib.rs` or `mod.rs`.
- Traits, structs, enums: `///` outer doc comment, minimum structure:
  1. One-line summary (fits in IDE tooltip)
  2. Blank line + extended explanation (design rationale, constraints)
  3. `# Examples` section with runnable or `ignore`-annotated code
  4. `# Panics` section if any method panics
  5. `# Errors` section if any method returns `Result`
- Methods: one-line summary + `# Arguments`, `# Returns`, `# Errors`, `# Panics` as applicable.
- Enum variants and public struct fields require at least a one-line `///` comment.
- Use backticks for inline code: `` `Type` ``, `` `method()` ``.
- Use `[`Type`]` syntax for intra-doc links to types in scope; use fully-qualified paths for cross-crate links.
- Document all trait invariants in the trait's doc comment under an `# Invariants` heading.

### Mathematical notation

Two rendering pipelines are in play, and they require **different** syntax —
using the wrong one fails silently (KaTeX is loaded with `throwOnError: false`,
so a mis-escaped formula just prints as raw text with no build error to catch
it).

**In rustdoc** (`///`/`//!` comments), rendered by each crate's
`katex-header.html` (`[package.metadata.docs.rs] rustdoc-args`; the five
copies — `rlevo-core`, `rlevo-environments`, `rlevo-evolution`,
`rlevo-harness`, `rlevo-reinforcement-learning` — must stay byte-identical,
which `cargo xtask guards` checks; edit all five together):

- **Inline math is backtick-wrapped: `` `$...$` ``** — e.g.
  `` `$\sigma' = \sigma \cdot \exp(\tau \cdot N(0,1))$` `` (`algorithms/ep.rs`).
  The backticks are load-bearing, not decorative: rustdoc runs doc comments
  through markdown before KaTeX ever sees them, and a bare `$...$` in prose
  lets markdown mangle `_` (subscripts read as italics) and eat a stray `\`.
  The header's `auto-render` pass explicitly ignores `<code>` elements for
  exactly this reason, and a second script specifically unwraps `` `$...$` ``
  spans.
- **Display math is a fenced ` ```math ` block** (not ` ```text `, not bare
  `$$...$$`), rendered verbatim so markdown never touches it — see
  `algorithms/eda/dependency_chain.rs` for the reference shape.
- Never write bare `$...$` / `$$...$$` in doc-comment prose outside a code
  span or a ` ```math ` fence — it renders as literal dollar signs.
- `cargo doc` only renders this locally with
  `RUSTDOCFLAGS="--html-in-header crates/<crate>/katex-header.html"` (or
  equivalent); a plain local `cargo doc --open` shows the raw un-rendered
  source, which is expected and not a bug.

**In ADRs (`docs/adr/*.md`) and other prose markdown**, the doc viewer renders
KaTeX directly with no markdown-escaping hazard, so inline math is bare
`$...$` and display math is bare `$$...$$` — never backtick-wrapped, never in
a code fence. When adding or editing prose, convert non-English mathematical
notation to KaTeX wherever it is genuine formula content — Greek letters used
as variables (`α β σ τ λ κ μ …`), operators/relations
(`√ ≤ ≥ ≈ × ÷ ± ∝ ≡ ≠ ∈ ⊆ ⇒`), sub/superscripts, `∞`, `Σ`/`∏` as operators —
including a whole expression that is wrapped in backticks only because there
was no KaTeX support at the time it was written (convert the whole span and
drop the backticks; don't just swap the one symbol inside).
**Read the surrounding sentence before converting anything — do not
pattern-replace.** Leave alone:
  - typography (em/en dashes, ellipses, curly quotes) and accented Latin
    letters in citation author names;
  - anything inside a fenced ASCII-art/box-drawing diagram, or inside a
    fenced block of real quoted source code — both must render as literal
    monospace text, and KaTeX does not render inside code fences anyway;
  - a character inside a verbatim quotation from an external source —
    citation fidelity (byte-identical to what is being quoted) beats
    notational consistency, even for something as small as a minus sign;
  - a plain `→` used as engineering shorthand for a rename, a call/process
    chain, or a cross-reference pointer (`old_field → new_field`,
    `ask → evaluate_batch → tell`, `ADR 0033 → 0004`) — convert an arrow only
    when it is unambiguously a logical connective (`⇒`) or a numeric formula
    range (`β₀ = 0.4 → 1.0`);
  - inside a markdown table cell, never introduce a literal unescaped `|` —
    use `\lvert...\rvert` / `\Vert` instead of a literal `|` / `‖`.

---

## 7. Const Generics and Type-Level Constraints

- No domain trait carries a rank. An observation states its shape as the constant `SHAPE`, and its rank (a *tensor* rank, not an element count) is `SHAPE.len()`. An action has no shape: a discrete action's size is `ACTION_COUNT`, a continuous one's is `COMPONENTS`. An environment's state has no rank in the contract: it is the environment's own type (ADR 0090, ADR 0100, ADR 0101).
- `BOR` is the model's input rank, the observation's rank plus one, and it is the only rank parameter an agent keeps. The relation is asserted at build time: each agent constructor evaluates `O::SHAPE.len() + 1 == BOR` in a `const` block (the panic table's "Batch rank assertion" row). The error appears at `cargo build` and `cargo test`, not at `cargo check`. A batch of continuous actions is `Tensor<2>`, `[batch, COMPONENTS]`; a network that wants another layout reshapes inside `forward`.
- An agent lays out a batch of observations in one place, the crate-private `upload_rows` (and `upload_one` for a batch of one) in `rlevo-reinforcement-learning`: it builds `[n, ..O::SHAPE]` at rank `BOR`. Do not copy `SHAPE` into a hand-built shape in an agent.
- Never use a rank for the number of elements; use `SHAPE.iter().product()` for an observation, `ACTION_COUNT` for a discrete action and `COMPONENTS` for a continuous one.
- Associated type bounds: `Environment` has two associated types and no parameters (`ObservationType: Observation`, `ActionType: Action`), and `reset` and `step` return `Snapshot<Self::ObservationType>`.
- `PhantomData<(O, A)>` is the approved pattern to carry erased generic parameters in builder/wrapper types.

---

## 8. Dependency Usage

| Dependency | Approved Usage | Forbidden |
|------------|---------------|-----------|
| `burn` | Neural network models, the upload of `HostRow` rows, code that takes the `Device` it is given. `optim` (which brings `autodiff`) in `rlevo-reinforcement-learning` only (ADR 0093). A backend (`flex`, `wgpu`) is selected only at a leaf: the `rlevo` umbrella's `flex` / `wgpu` features, a crate's `[dev-dependencies]`, `rlevo-test-support`, `rlevo-examples` (ADR 0080) | Any Burn dependency in `rlevo-core`, under any feature (ADRs 0089, 0102); a backend feature or Burn's default features on the `burn` entry in a published crate's `[dependencies]`; constructing a device (`Device::flex()`, `Device::wgpu(..)`) outside tests, benches, examples and doctests; `Device::default()` anywhere (ADR 0093) |
| `rand` (0.10) | `rand::rng()` for thread-local RNG; `rng.random_range(0..n)`, which needs `rand::RngExt` in scope: 0.10 moved the sampling methods out of `Rng` into that blanket extension, so a generic function bounds on `Rng` and imports `RngExt as _` | `rand::thread_rng()` (deprecated); a concrete `&mut StdRng` parameter where `R: Rng + ?Sized` would do |
| `rand_distr` | Advanced sampling distributions | Inline manual rejection sampling when a distribution exists |
| `serde` | Derive `Serialize + Deserialize` on **concrete** domain types; declare a serde requirement at the consuming seam as a `where` clause (`env_tap.rs`: `where E::ActionType: Serialize + Clone`) | A serde **supertrait** on a domain trait (`Observation`, `Action`); manual `impl Serialize` unless unavoidable |
| `tracing` | Structured logging in training loops and the evaluation harness | `println!` / `eprintln!` in library code |
| `approx` | Float comparisons in tests only | Float `==` comparisons anywhere |
| `rapier2d` / `rapier3d` | Physics-based environment simulation | Direct FFI to Box2D or MuJoCo C libraries |
| `criterion` | Micro-benchmarks as `dev-dependencies` in any crate; cross-crate throughput benches in `crates/rlevo/benches/` | Production dependencies; `harness = true` benches |
| `parking_lot` | Non-poisoning locks in `rlevo-evolution` (`MemeticWrapper`, `HallOfFame`, `InnovationRegistry`) and shared sink state in `rlevo-rerun` | `std::sync::Mutex` for sink state (lock-type split is a known footgun) |
| `ratatui` + `crossterm` | Nowhere: the live TUI dashboard they drew was deleted (ADR 0096) | Any workspace manifest, in any dependency section or behind any feature; `cargo xtask guards` fails on one |

- All crate features must be enabled at the workspace level; individual crates must not re-declare features unless they are crate-local. The one exception is Burn's backend features: the workspace `burn` entry is `default-features = false, features = ["std"]`, and a crate adds `flex`, `wgpu`, `autodiff` or `default` only where the row above allows (ADR 0080).
- **A library crate must build alone.** `cargo check -p <crate> --lib` compiles a crate with only the features its own `[dependencies]` request, which is what an external consumer and docs.rs get. A workspace-wide build unifies features across members and so hides a library that names a backend its manifest does not enable. Run the per-crate check for any change that touches Burn imports or a `burn` manifest entry.
- Do not add new workspace dependencies without updating `CLAUDE.md` and writing a decision record in `adr/`.

### Host-RNG seeding convention

Stochastic environments and algorithms **own a persistent RNG that advances
across calls**. Seed it once at construction; never re-seed from stored config
inside `reset()` / `step()` / a per-generation loop. Re-seeding each call replays
bit-identical randomness and silently destroys the episode-to-episode (or
generation-to-generation) diversity the caller relies on.

- **Environments.** `reset()` draws from the persistent stream and lets it
  advance, so successive episodes see independent noise. A fixed *problem
  instance* (bandit arm-means / phases / context, procedural layout, …) is
  sampled **once at construction** and preserved across resets — restored to its
  baseline where an episode mutates it (e.g. a non-stationary bandit's drift),
  never re-seeded to reproduce it. Run-level reproducibility is already
  guaranteed by the construction seed (a fixed seed yields a fixed *sequence* of
  resets). For deterministic replay of one specific episode, expose an inherent
  `reset_with_seed(&mut self, seed: u64)`; `reset()` itself must not reseed.
  Genuinely deterministic environments (e.g. `AdversarialBandit`, whose reward is
  a pure function of the step index) have no per-episode randomness and simply
  preserve their fixed schedule — they still must not re-seed on reset.
- **Generation loops are the one exception.** `EvolutionaryLoop::reset` and
  `CoEvolutionaryLoop::reset` re-seed from the loop's seed on purpose
  (ADR 0085). A run of a loop is the whole unit: `reset` starts a new run, and
  re-seeding there is what makes a second run replay the first and what
  `GenerationProbe::begin` requires. The rule above still holds *inside* a run:
  `step` never re-seeds, and the strategy draws from the stream the loop hands
  it.
- **Host sampling (evolution / RL).** Draw randomness on the host via
  `rlevo_evolution::rng::seed_stream(base, generation, SeedPurpose::_)` (or an
  `rlevo_core::util::seed::SeedStream`), fill a `Vec`, then build the tensor with
  `Tensor::from_data`. **Never** `Device::seed(..)` + `Tensor::random(..)` in a
  production path: Burn's process-wide RNG mutex makes results depend on thread
  schedule (→ core count) rather than the seed, which races the parallel test
  runner. `rlevo-evolution` is the reference implementation. (ADR 0029)
- **RNG trait bounds.** Functions that need randomness take `rng: &mut R` with
  `R: rand::Rng + ?Sized`. Use `&mut dyn Rng` only where a call site genuinely
  requires dynamic dispatch (an object-safe trait method); document any such
  exception.

---

## 9. Linting and Formatting

- **Formatting is enforced.** The workspace is `rustfmt`-clean and CI runs `cargo fmt --all --check` (`.github/workflows/fmt.yml`); a PR that leaves the tree unformatted fails. Run `cargo fmt --all` before pushing. Because the tree is clean, a scoped `cargo fmt` no longer reflows unrelated files.
- Formatting config is stable-only: `rustfmt.toml` at the workspace root (`edition = "2024"`, `max_width = 100`, `newline_style = "Unix"`). Do not add nightly-only keys (`imports_granularity`, `group_imports`, `wrap_comments`, …) unless CI is switched to nightly rustfmt.
- The toolchain is pinned in `rust-toolchain.toml` (`channel = "1.99.0"`, components `rustfmt`, `clippy`) so local and CI rustfmt cannot diverge. Bumping Rust is a deliberate edit to that file.
- The one-time normalization commit is recorded in `.git-blame-ignore-revs`; enable blame-skip locally with `git config blame.ignoreRevsFile .git-blame-ignore-revs`.
- Workspace clippy lint groups (`cargo`, `complexity`, `correctness`, `pedantic`, `perf`, `style`, `suspicious`) are all set to `warn` at priority `-1`. This is the baseline and must not be lowered.
- Workspace Rust lints (`ambiguous_negative_literals`, `missing_debug_implementations`, `redundant_imports`, `redundant_lifetimes`, `trivial_numeric_casts`, `unsafe_op_in_unsafe_fn`, `unused_lifetimes`) are set to `warn`.
- **The rustdoc lints `broken_intra_doc_links`, `private_intra_doc_links` and `redundant_explicit_links` are `deny`, not `warn`** — the only lints in the tables above the `warn` baseline. A dangling doc link is a factual error about the API (`replay/config.rs` cited a `ReplayStrategy` trait method as an inherent one), and it is silent at every other level. A link to a private item is the same failure seen from the reader's side: the page it points at never renders, so public docs that defer to it ("see `Slot` for why") explain nothing. The workspace's doc-warning pile has been cleared to zero, and at `warn` a new warning would be one line in a clean build that nothing fails on. `deny` keeps it at zero. A private link is fixed by publishing the target, by moving the explanation somewhere public, or by dropping the link and keeping the backticks. Never fix it with an `#[allow]`.
- **The `docs` job in `crate-tests.yml` is what makes that `deny` do anything.** `cargo test` builds doctests through `rustdoc --test`, which compiles the ``` examples but never runs the intra-doc link pass — a crate with a broken link tests green. The lint level is inert until something actually invokes `cargo doc`, so the workflow runs it under both default and `--all-features` (feature-gated docs are invisible to a default-feature doc build). Do not delete the job on the assumption that the lint table alone covers this.
- **`docs-rs.yml` documents each published library crate as docs.rs does, on nightly.** The `docs` job runs the pinned rustdoc, and docs.rs runs a current nightly's, which can reject docs the pin accepts: 0.6.0's `rlevo-core` and `rlevo-harness` passed every gate and failed to build on docs.rs. The build is `tools/docs-rs.sh [toolchain] [crate...]`, which also runs locally and fails on a rustdoc warning as well as an error. The workflow's header says when it runs; it is advisory, and must never be made a required check, since a nightly can break for reasons no change caused.
- Prefer resolvable paths over prose-shaped ones in doc links. A trait method is `Trait::method`, never `Type::method` — rustdoc does not resolve the latter through an impl. The qualified form `<Type as Trait>::method` works only in a **reference-style** link definition (`[`label`]: <T as U>::m`); inside an inline `[label](target)` the angle brackets are parsed as the destination and the link silently degrades to a shortcut resolved against the *label*. Document a module in one place, its own `//!` docs, never also with `///` at its `mod` declaration: rustdoc 1.99.0 resolves the `//!` links of a module documented in both places in the **parent** scope, and 1.101.0-nightly, the rustdoc docs.rs used for 0.6.0, in the **module's** own, so the same link can resolve on one and fail on the other. Documented once, a module's links resolve in its own scope on every rustdoc.
- Item-level `#[allow(...)]` attributes are permitted only when:
  1. The lint is a false positive in that specific context, **and**
  2. A comment directly above the attribute explains why.
- Global `#![allow(...)]` in any crate is forbidden.
- `#[allow(dead_code)]` is only permitted on stubs explicitly planned for future implementation; add a `// TODO:` comment saying what is left to do (the deferral itself still gets a GitHub issue, filed *before* the stub lands; see the Deferred Work Gets a GitHub Issue section).
- `unsafe` blocks require a `// SAFETY:` comment explaining the invariant maintained.

---

## 10. Architecture Invariants

- `rlevo-core` must have zero knowledge of any RL algorithm or environment implementation — it defines the contract only.
- **Construction is separated from the `Environment` behaviour contract.** `Environment` has no constructor and there is no construction trait (ADRs 0011, 0090). An environment enters the evaluation harness through an `EnvFactory`, a closure from a trial's seed to a fresh environment. The workspace's environments implement `Default` (the default config, which validates) and offer `with_config`; a debug render flag is a config field. Environments must not require a global runtime or external process at construction time. Do not add a construction trait, or `new(render: bool)`, to environments or to decorator/wrapper types such as `TimeLimit`.
- **The emission model is the environment's.** How an environment turns its state into an observation is an inherent method that `reset` and `step` call, not a trait (ADRs 0047, 0090). A stochastic observation draws from the environment's own generator; observation variants are a type parameter on the environment; noise, latency and history are wrappers beside `TimeLimit`.
- `EpisodeStatus` is the single source of truth for episode termination; never check done-ness by any other means.
- **`Snapshot<O>` is the one step-result type.** Every environment's `reset` and `step` return it, which is why `TimeLimit` and every other wrapper compose with any environment (ADR 0090). It carries optional `SnapshotMetadata` via a fluent `with_metadata(self, SnapshotMetadata) -> Self` builder, so needing named reward components is **not** a reason for a step-result type of one's own. Write `Snapshot<MyObservation>`; do not alias it.
- Replay buffers must maintain `priorities.len() == buffer.len()` as a hard invariant and enforce capacity via explicit `pop_front()` eviction — never rely on `VecDeque`'s internal capacity.
- All environment `step()` implementations must be deterministic given the same initial state and action sequence. Drawing a scene through `&E` (`SceneSource::scene` or a `Suite::with_scene` closure) must never alter environment dynamics — observing an environment must not change its trajectory.
- Tensor conversion is encode-only. An agent uploads the rows `HostRow::write_host_row` writes, staged as one batch, and nothing turns a tensor back into a domain value; the decoders in use read a host value (`DiscreteAction::from_index`, `ContinuousAction::from_slice`), and a decode trait returns with the first code that calls one (ADR 0089). `rlevo-core` has no upload of its own (ADR 0102). A field the row writer omits is simply absent from the tensor.
- **Viz dependencies are banned from every production crate (ADR 0105).** A *viz dependency* draws — it owns a terminal, window, DOM, or image encoder (`ratatui`, `crossterm`, `leptos`, `axum`, `wasm-bindgen`, chart crates). No production crate (`rlevo-core`, `rlevo-environments`, `rlevo-reinforcement-learning`, `rlevo-evolution`, `rlevo-hybrid`, `rlevo-harness`, `rlevo`) may depend on one (production *or* dev, behind any feature), with no exception. There is no live dashboard (ADR 0096): during a run, progress is the agents' and the loop's `tracing` events and `LoggingSink`'s per-episode lines.
- **Telemetry sink dependencies live only in dedicated adapter crates (ADR 0105).** A *telemetry sink dependency* transports — it writes a file or socket that a separate viewer reads (such as `rerun` with `sdk` features only). It is permitted only inside a published adapter crate named for its backend (`rlevo-rerun`, later `rlevo-otel`), on which no library crate and no `rlevo` feature depends. Where a transport backend pulls a viz-listed package transitively (`rerun` reaches `axum` under its gRPC transport and `crossterm` under a table printer, neither of which draws there), the adapter crate may reach that package *only* through its backend, never by a path of its own. `SuiteSummary` JSON (`JsonSink`) is the durable, sink-free text artifact.
- **The render type vocabulary lives in `rlevo-core::render`.** `Scene`, `SceneSource`, `Point2`, `Rect`, `Image`, and `Primitive` are defined there (ADR 0103). Do not define new render types in `rlevo-environments`.
- **Who may depend on the harness.** The umbrella `rlevo` carries `rlevo-harness` unconditionally, at the harness's default features, which link no viz dep (ADR 0084). No other production crate depends on the harness, except sink adapter crates such as `rlevo-rerun`, which implement the harness's `RunSink`. Do not add an edge from any library crate (`rlevo-environments`, `rlevo-evolution`, `rlevo-reinforcement-learning`, `rlevo-hybrid`).
- **Audit dependencies on the resolved graph, not the manifests.** The check for the rule above is `cargo tree -p <crate> -e normal | grep -c ratatui`, which must print 0 for every production crate. A manifest audit cannot see a crate pulled in through a feature of an approved dependency: until ADR 0080, Burn's `train` feature put `ratatui` and `crossterm` into every production crate's graph while no manifest named them. `Cargo.lock` is no evidence either way; it lists every optional package of every dependency, enabled or not. `cargo xtask guards` runs this check on every pull request, for every published crate at its default features over normal and dev edges, together with the harness-edge rule above. For `rlevo-rerun` it reads the graph a second time with `rerun` pruned (`cargo tree --prune rerun`): a viz package still in it is reached by a path that avoids `rerun`, and fails.
- **`parking_lot::Mutex` is the workspace-standard lock for sink shared state.** Do not mix `std::sync::Mutex` into telemetry sink types (ADR 0010).

---

## 11. Example Scope Boundary

An example belongs in `crates/rlevo/examples/` **if and only if** everything it uses is reachable through `rlevo` at default features (ADR 0084, which amends ADR 0012's rule):

| It uses                                                             | Allowed in `rlevo/examples/`? |
| ------------------------------------------------------------------- | ----------------------------- |
| `rlevo-core`                                                        | Yes                           |
| `rlevo-environments`                                                | Yes                           |
| `rlevo-evolution`                                                   | Yes                           |
| `rlevo-reinforcement-learning`                                      | Yes                           |
| `rlevo-hybrid`                                                      | Yes                           |
| `rlevo-harness` at default features (`Suite`, `Evaluator`, metrics, sinks)    | Yes                |
| A sink crate (e.g. `rlevo-rerun`)                                            | **No → `rlevo-examples`**     |
| Any external or unpublished crate not included in `rlevo` (e.g. `rlevo-test-support`) | **No → `rlevo-examples`** |

An example that only builds a `Suite` and runs an `Evaluator` lives in the umbrella, under `examples/harness/`. A new example there spells every `rlevo` path through the umbrella (`rlevo::core`, `rlevo::envs`, `rlevo::harness`), the way a consumer who ran `cargo add rlevo` writes it.

`crates/rlevo-examples` is not in `default-members`. Developers opt in with `cargo run -p rlevo-examples --example <name>`.

### The `rlevo-algo` template

`templates/rlevo-algo/` holds the `cargo generate` templates an author starts from, one per seam: `agent` (`Agent`), `environment` (`Environment`, with `HostRow` on its observation) and `strategy` (`Strategy`). `cargo xtask probe rlevo-algo-<seam>` renders a seam as `cargo generate` would, then builds, lints, tests and runs it, on every pull request.

- **A change to a stamped seam changes the template in the same pull request:** `Agent`, `Environment`, `Strategy`, and the harness calls each seam's `main` makes (`Evaluator::run_suite`, `Evaluator::run_trials`, `GenerationTrial`, `EvaluatorConfig`). The template's diff is what every author's code has to change.
- **A seam works as it stands.** It implements every method of its seam, so the compiler checks every signature it stamps; a hook left in a comment is checked by nothing. Its tests are the seam's contract, and its `main` prints one Markdown table and nothing else.
- **It depends on `rlevo` alone**, spelled through the umbrella and the prelude as a consumer writes it, and it keeps no `FINDING`: a probe records friction, the template is the path without it.
- **Its versions name the checkout's release.** Each seam's `rlevo` line, and the `--tag` of every `cargo generate` command in the documentation, move with the version bump, as the README's dependency lines do.
- **No Liquid but `{{project-name}}` and `{{crate_name}}`,** in the two files a seam's `cargo-generate.toml` lists (`Cargo.toml.liquid` and `README.md`); every other file is copied as written. `xtask` then renders a seam exactly, with no `cargo-generate` in CI, and refuses one that asks for more. The release checklist runs `cargo generate` once per seam from the release tag and compares the result with `xtask`'s rendering.

---

## 12. Deferred Work Gets a GitHub Issue

A deferral is recorded where every contributor can find it, **before the change that defers it merges**. This applies equally to human contributors and coding agents. Which record depends on what is deferred.

**File a GitHub issue** when the change leaves any of these behind:

- a known bug or gap left unfixed;
- a limitation a user can hit, whether the change introduces it or keeps it;
- a follow-up split off a pull request that no accepted ADR assigns to a later decision;
- a `TODO`, `FIXME` or stub in the code;
- a QA-flagged finding that is not fixed.

**An accepted ADR is the record, and no issue is needed,** when it lands in the same change and names both what is left in place and the decision that owns it (ADR 0081 Decision 5 is the model). An option that was considered and not taken belongs in the ADR's *Alternatives considered*, not in the tracker.

- **File first, then defer.** Open the issue with `gh issue create` (or the web UI) *before* merging the code that leaves the gap. "I'll file it later" is how follow-ups vanish.
- **A session log, a private plan or a code comment is not a substitute.** Working notes live only on one maintainer's machine - a follow-up recorded solely there is lost to every other contributor and to CI. Record context in the vault *in addition to*, never *instead of*, the issue or the ADR.
- **Prefer fixing over filing when the fix is in scope and cheap.** An issue is for work genuinely deferred, not an excuse to punt a one-line fix that belongs in the current change. If it can be resolved now, resolve it now; file an issue only for what actually carries over.
- **Give the issue enough to act on later:** what is deferred, why it was deferred now, the affected files/sites, and the acceptance check that closes it. Give the command that measures a count rather than the count alone; a number in an issue goes stale and the command does not. Label it (`enhancement`, `bug`, `chore`, …) and link the originating PR or ADR.

## 13. Session Protocol

- Read `rules.md` (this file) before making any implementation decision.
- Consult `adr/` for architectural history; never reverse a decision without writing a superseding ADR.
