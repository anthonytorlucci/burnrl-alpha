# rlevo-examples

![Alt Text](https://raw.githubusercontent.com/anthonytorlucci/rlevo/main/rlevo-logo.png)

Runnable, application-tier examples for the [`rlevo`](../rlevo/) library:
Rerun `.rrd` recordings with interactive environment playback and metric views,
plus heavier evolution showcases.

This is a **leaf crate** — nothing in the `rlevo` library depends on it. It
exists so heavyweight examples that pull in `rlevo-rerun` or test-only support
live in one place, isolated from the lean library crates (ADR 0012).

## What belongs here vs. in `rlevo/examples/`

| Example uses…                                                                             | Lives in                                |
| ----------------------------------------------------------------------------------------- | --------------------------------------- |
| a sink crate (such as `rlevo-rerun`) or another crate not included in `rlevo`             | **`rlevo-examples`** (here)             |
| the library crates and the harness at its default features, all reached through `rlevo`   | [`rlevo/examples/`](../rlevo/examples/) |

The harness itself is part of the umbrella since ADR 0084, re-exported as
`rlevo::harness`, so an example that only builds a `Suite` and runs an
`Evaluator` lives in `rlevo/examples/harness/`.

## Running examples

`rlevo-examples` is excluded from the workspace `default-members`, so a bare
`cargo build` skips it. Address it explicitly with `-p rlevo-examples`:

```bash
cargo run -p rlevo-examples --example <name> [--features <flags>] [--release]
```

Each example's source file opens with a doc comment explaining what it builds
and what it records — read it alongside the entry below.

## Example catalog

### Evaluation harness

The two harness demos, `tabular_bandit` and `ga_rastrigin`, moved to the
umbrella with ADR 0084, and a third lives beside them: weight-only
neuroevolution (CMA-ES, no gradient) against PPO and DQN on CartPole under
one training budget. A fourth, `bipedal_course`, trains CMA-ES and SAC on
`BipedalWalker` and reports how far along the default course each gets,
with the distance measured by an agent wrapper through `emit_metrics`. It
takes about fourteen minutes.

```bash
cargo run -p rlevo --example tabular_bandit
cargo run -p rlevo --example ga_rastrigin
cargo run --release -p rlevo --example neuroevolution_vs_gradient
cargo run --release -p rlevo --example bipedal_course
```

### Evolutionary algorithms — no features required

Standalone demos of algorithm families not covered by the harness examples
above, and a CPU-vs-GPU backend sweep.

| Example                        | What it demonstrates                                                                                                                                      | Run                                                                          |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `eda_showcase`                 | Estimation-of-Distribution model variants (Gaussian/Bernoulli/compact-GA/dependency-chain/Bayesian network) on Rosenbrock, `OneMax`, and a concatenated trap. | `cargo run -p rlevo-examples --example eda_showcase`                         |
| `competitive_predator_prey`    | Competitive coevolution (`CompetitiveCoEA`) between two adversarial populations.                                                                          | `cargo run -p rlevo-examples --example competitive_predator_prey`            |
| `cooperative_ccga_rastrigin`   | Cooperative coevolution (`CooperativeCoEA`) decomposing Rastrigin across two subpopulations.                                                              | `cargo run -p rlevo-examples --example cooperative_ccga_rastrigin`           |
| `santa_fe_ant_deterministic`   | Weight-only neuroevolution of a recurrent (GRU and Elman) policy on the deterministic Santa Fe Trail.                                                     | `cargo run -p rlevo-examples --example santa_fe_ant_deterministic`           |
| `santa_fe_ant_stochastic`      | The same recurrent-policy neuroevolution with stochastic action selection (seeded softmax sample, fitness averaged over a fixed seed set).                 | `cargo run -p rlevo-examples --example santa_fe_ant_stochastic`              |
| `backend_sweep_neuroevolution` | The same generic GA neuroevolution run, timed on `Flex` (CPU) and `Wgpu` (GPU) across population sizes; needs a wgpu adapter. Use `--release`.            | `cargo run -p rlevo-examples --example backend_sweep_neuroevolution --release` |

### Rerun recordings — `--features rerun`

Examples that drive the evaluation harness through `RerunSink`, writing per-trial
`.rrd` archives and a `.rbl` blueprint under `runs/<run_id>/` (or
`$RLEVO_RUNS_DIR/<run_id>/` when set). Open the printed `rerun` command to inspect
convergence curves, population fans, and 2-D environment scenes.

| Example                   | Family / views                                                        | Extra features |
| ------------------------- | --------------------------------------------------------------------- | -------------- |
| `rerun_ppo_cartpole`      | Classic control — PPO update curves (`UpdateLayer`) + CartPole scenes | —              |
| `rerun_sphere_landscape`  | Landscapes — multi-seed GA convergence + `ea/fitness/*` fans          | —              |
| `rerun_grids`             | Grids — 2-D tile scenes (`EmptyEnv`)                                  | —              |
| `rerun_frozen_lake`       | Toy-text — tabular grid scenes (`FrozenLake`)                         | —              |
| `rerun_inverted_pendulum` | Locomotion — sagittal-plane cart-and-pole scenes (`InvertedPendulum`) | `locomotion`   |
| `rerun_bipedal_walker`    | Box2D — SAC training + rigid-body walker scenes (`BipedalWalker`)     | `box2d`        |

```bash
# Train PPO on CartPole and stream scenes + per-update metrics to Rerun
cargo run -p rlevo-examples --example rerun_ppo_cartpole \
    --features rerun --release

# Family-specific examples enable their physics feature alongside `rerun`
cargo run -p rlevo-examples --example rerun_inverted_pendulum \
    --features locomotion,rerun --release
cargo run -p rlevo-examples --example rerun_bipedal_walker \
    --features box2d,rerun --release
```

`--release` matters for the RL and EA examples — PPO and SAC are much slower in
debug builds.

## Example layout

```
examples/
  classic/      PPO on CartPole                  (rerun_ppo_cartpole)
  evolution/    landscape GA + standalone algorithm demos + backend sweep
                (rerun_sphere_landscape, eda_showcase,
                 competitive_predator_prey, cooperative_ccga_rastrigin,
                 santa_fe_ant_deterministic, santa_fe_ant_stochastic,
                 backend_sweep_neuroevolution)
  grids/        grid environments recording      (rerun_grids)
  toy_text/     toy-text environments recording  (rerun_frozen_lake)
  locomotion/   inverted pendulum recording      (rerun_inverted_pendulum)
  box2d/        SAC on BipedalWalker recording   (rerun_bipedal_walker)
```

`evolution/santa_fe_ant_support.rs` is shared scaffolding (policies, scorer,
runner) pulled in via `#[path = …] mod` by `santa_fe_ant_deterministic` and
`santa_fe_ant_stochastic` — it is not a standalone target.

## Features

| Feature      | Enables                                                            |
| ------------ | ------------------------------------------------------------------ |
| `rerun`      | Rerun recording sink (`rlevo-rerun`) for `.rrd` + `.rbl` output.   |
| `locomotion` | Rapier3D locomotion environments (`rlevo-environments/locomotion`).|
| `box2d`      | Rapier2D Box2D-style environments (`rlevo-environments/box2d`).    |

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT License](../../LICENSE-MIT) at your option.
