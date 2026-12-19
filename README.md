# rlevo

![Alt Text](https://raw.githubusercontent.com/anthonytorlucci/rlevo/main/rlevo-logo.png)

**Survival of the fittest, implemented in Rust.**

Gradient descent is powerful, but it is a local optimizer. If an agent finds a mediocre solution that is "good enough," it often gets trapped in a local optimum — a mathematical rut that no amount of hyperparameter tuning can escape.

`rlevo` takes a different path. Built on [Burn](https://burn.dev/), this library implements **Deep Reinforcement Learning with Evolutionary Optimization**: a population-based approach that uses crossover, mutation, and natural selection to optimize neural networks across complex, non-convex search spaces.

## Why Evolutionary Optimization with Deep Reinforcement Learning?

| Feature | Standard RL (Gradient-Based) | Evolutionary RL (ERL) |
| :--- | :--- | :--- |
| **Optimization** | Gradient descent | Black-box / genetic operators |
| **Agent focus** | Individual policy refinement | Population-wide evolution |
| **Learning signal** | Step-level rewards (TD-learning) | Episodic fitness (total reward) |
| **Search space** | Susceptible to local optima | Robust to noise & non-convexity |
| **Scaling** | Complex distributed synchronization | Embarrassingly parallel |
| **Sample efficiency** | High | Low (offset by parallelism) |

Because evaluating individuals is independent, ERL maps naturally onto Rust's fearless concurrency and Burn's backend-agnostic tensor operations — turning the sample-efficiency trade-off into a raw-throughput advantage.

## Why `rlevo`?

The ERL research community has produced a rich ecosystem of Python implementations, many optimized for rapid experimentation with flat vector observations and fixed-dimension action spaces. `rlevo` builds on those foundations while exploring a different set of design priorities, rooted in Rust:

**Shapes stated once, ranks checked at build time.** An `Observation` states its shape as a constant, `SHAPE`, and an agent's model declares the rank of the batched tensor it takes as a const generic, `BOR`. The pairing is checked when the crate is built: an agent asserts that the observation's rank plus one equals `BOR`, and a mismatch fails `cargo build` or `cargo test` with an error naming the instantiation. `cargo check` does not report it, and the shape's axis sizes are not checked by the type system.

**Shared abstractions for evolutionary and gradient-based RL.** Evolutionary and gradient-based agents implement the same `rlevo::core` traits and run against identical environments. Hybrid algorithms that interleave the two — the evolution-guided injection loop pioneered by [Khadka & Tumer (2018)](https://arxiv.org/abs/1805.07917) and extended by work like [EvoRainbow](https://github.com/yeshenpy/EvoRainbow) (ICML 2024) — are in active design in `rlevo-hybrid`. JAX-based libraries such as [EvoRL](https://github.com/EMI-Group/evorl) already ship implemented hybrids; `rlevo` aims to bring that pairing to a type-safe Rust stack.

**Backend-agnostic tensors via Burn.** Neural network weights, population tensors, and replay buffers are all Burn tensors. Hardware backends (CPU through Burn's Flex, GPU through wgpu) swap without touching algorithm code: the library crates name no backend, and a Cargo feature of `rlevo` selects one.

**Reproducible, structured run telemetry.** Every evaluation suite can export a JSON `SuiteSummary` with build and task provenance (git commit, rustc version, seeds, canonical task fingerprint) and stream per-trial metrics, population fans, and 2-D environment scenes to [Rerun](https://rerun.io) (`.rrd` + `.rbl` blueprints) via the separate `rlevo-rerun` adapter crate.

## Target Audiences (current focus for `v0.6`)

1. **Researchers & Students Learning Evolutionary RL**
2. **Algorithm Engineers - Bring Your Own Algorithm [BYOA]**
3. **Practitioners & Simulation Engineers - Bring Your Own Environment [BYOE]**

## What's Included

### Environments

**Classic Control**
- `CartPole` — balance a pole on a moving cart
- `Pendulum` — swing-up and stabilization
- `Acrobot` — underactuated double pendulum
- `SantaFeAnt` — POMDP grid-foraging benchmark
- `TenArmedBandit`, `KArmedBandit`, `ContextualBandit`, `NonStationaryBandit`, `AdversarialBandit` — multi-armed bandit testbeds
- `MountainCar` / `MountainCarContinuous` *(deprecated in 0.7.0, planned for removal in 0.8.0)* — escape a valley with sparse rewards

**Box2D Physics**
- `BipedalWalker` — bipedal locomotion over varied terrain
- `LunarLanderDiscrete` / `LunarLanderContinuous` *(deprecated in 0.7.0, planned for removal in 0.8.0)* — fuel-efficient touchdown
- `CarRacing` *(deprecated in 0.7.0, planned for removal in 0.8.0)* — top-down racing with visual observations

**MuJoCo-style Locomotion**
- `InvertedPendulum` / `InvertedDoublePendulum` — balance tasks
- `Reacher` — goal-reaching with a two-link arm
- `Swimmer` — fluid locomotion with drag dynamics

**Grid Worlds**
- Configurable grid environments with optional memory, keyed doors, and partial observability

### Deep RL Algorithms

**Value-Based**
- **DQN** — Deep Q-Network with experience replay and target network
- **C51** — Categorical DQN (distributional RL over 51 atoms)
- **QR-DQN** — Quantile Regression DQN

**Policy Gradient**
- **PPO** — Proximal Policy Optimization with clipped surrogate objective (categorical and Gaussian policies)
- **PPG** — Phasic Policy Gradient with auxiliary phase and distillation

**Actor-Critic (Continuous Control)**
- **DDPG** — Deep Deterministic Policy Gradient with Ornstein-Uhlenbeck exploration
- **TD3** — Twin Delayed DDPG with target policy smoothing
- **SAC** — Soft Actor-Critic with automatic entropy tuning

### Evolutionary & Swarm Algorithms

**Classical Algorithms**
- Genetic Algorithm (GA), real-valued and binary-encoded, with crossover and mutation operators
- Evolution Strategies (ES, classical and CMA-ES / CMSA-ES), Evolutionary Programming (EP)
- Differential Evolution (DE), Cartesian Genetic Programming (CGP), Gene Expression Programming (GEP)
- Estimation of Distribution Algorithms (EDA): univariate Gaussian/Bernoulli, compact GA, dependency-chain, Bayesian network
- Memetic wrapper (local search hybridized with any population strategy) and local search (hill climbing, Nelder-Mead, random restart, simulated annealing)
- Neuroevolution: NEAT, weight-only evolution of fixed topologies, NAS-oriented architecture search
- Coevolution: competitive and cooperative co-evolutionary algorithms, hall of fame

**Swarm Intelligence**
- Particle Swarm Optimization (PSO)
- Ant Colony Optimization (ACO, including a permutation-domain variant)
- Firefly, Cuckoo Search, Bat Algorithm
- Grey Wolf Optimizer (GWO), Artificial Bee Colony (ABC)
- Whale Optimization Algorithm (WOA), Salp Swarm

### Hybrid RL + Evolution

`rlevo-hybrid` ships an evolution-guided policy pipeline (`RolloutFitness` in an `EvolutionaryLoop`) that evolves policy weights against environment rollout fitness. Gradient-RL-in-the-loop strategies (population-based training, ERL-style actor injection, CEM-RL) are still on the roadmap.

## Quick Start

```toml
[dependencies]
rlevo = "0.6"
```

```rust
use rlevo::core::rand::{SeedableRng, rngs::StdRng};
use rlevo::envs::classic::{CartPole, CartPoleAction, CartPoleConfig};
use rlevo::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut env = CartPole::with_config(CartPoleConfig::default())?;
    let mut rng = StdRng::seed_from_u64(42);
    let snapshot = env.reset()?;
    println!("Initial observation: {:?}", snapshot.observation);

    let status = loop {
        // Replace with your policy — here we sample a random action
        let index = rng.random_range(0..CartPoleAction::ACTION_COUNT);
        let snapshot = env.step(CartPoleAction::from_index(index))?;

        if snapshot.status.is_done() {
            break snapshot.status;
        }
    };
    println!("Episode over: {status:?}");
    Ok(())
}
```

### Backends

`rlevo` runs on Burn's CPU backend by default (the `flex` feature). Add the
`wgpu` feature for GPU:

```toml
[dependencies]
rlevo = { version = "0.6", features = ["wgpu"] }
```

Burn is re-exported as `rlevo::burn`, so you need no `burn` entry of your
own. You choose where a run happens by the device you build:
`rlevo::burn::tensor::Device::flex()`, or `Device::wgpu(Default::default())`
with the `wgpu` feature. The individual `rlevo-*` crates select no backend;
if you depend on one of them directly, add `burn` with the backend feature
you want.

### Evaluation harness

The harness that runs an agent over a suite of environments and reports
the result is part of `rlevo`, as `rlevo::harness`: `Suite`, `Evaluator`,
the metrics and the sinks. `bipedal_course` uses it to measure how far a
trained `BipedalWalker` gets along its course, and three more examples show it:
`cargo run -p rlevo --example tabular_bandit`,
`cargo run -p rlevo --example ga_rastrigin`, and
`cargo run --release -p rlevo --example neuroevolution_vs_gradient`, which
trains a gradient-free CMA-ES search over a policy network's weights beside
PPO and DQN on CartPole, under one budget, and prints the comparison.
Through 0.5.0 the harness was a separate crate, `rlevo-benchmarks`, which
continues as `rlevo-harness`.

```bash
# Build the workspace
cargo build

# Run tests
cargo test --workspace

# Generate documentation
cargo doc --workspace --no-deps --open
```

### Start from a template

`templates/rlevo-algo` holds three
[`cargo-generate`](https://github.com/cargo-generate/cargo-generate)
templates, one for each thing an author implements: `agent` (an `Agent`
that learns), `environment` (an `Environment`) and `strategy` (an
evolutionary `Strategy`).

```bash
cargo generate --git https://github.com/anthonytorlucci/rlevo --tag v0.6.1 templates/rlevo-algo
```

`cargo generate` asks which template and what to name the crate. The
generated crate depends on `rlevo` alone and works as it stands: `cargo run`
trains and measures your implementation beside a random baseline and a
shipped one (`DqnAgent`, or `CmaEs`) under one configuration and prints the
rows as a Markdown table, and `cargo test` runs its tests. The command's
tag names the release the rest of this README does.

## Development Status

`rlevo` is **alpha software**. The core trait API is largely settled; algorithm implementations and environments are under active development. Breaking changes may occur before 1.0.

| Area | Status |
| :--- | :--- |
| Core trait API | Stable |
| Environments (13+) | Active |
| Deep RL algorithms (8) | Active |
| Evolutionary & swarm algorithms | Active |
| Evaluation harness | Active |
| Hybrid RL + evolution | Active (evolution-guided policy init shipped; PBT/ERL/CEM-RL planned) |

## Dependencies

- **[Burn](https://burn.dev/) 0.22** — backend-agnostic tensor operations, re-exported as `rlevo::burn`. The library crates enable no backend; `rlevo`'s `flex` feature (default, CPU) or `wgpu` feature (GPU) selects one
- **rand 0.10** — randomness and deterministic seeding
- **rand_distr 0.6** — probability distributions (normal, uniform, etc.)
- **serde 1.0** — serialization for checkpoints and configs
- **tracing 0.1** — structured logging
- **tracing-subscriber 0.3** — subscriber implementations
- **thiserror 2.0** — typed error enums
- **rapier2d / rapier3d 0.32** — physics simulation with enhanced determinism
- **parking_lot 0.12** — high-performance Mutex/RwLock
- **criterion 0.8** — statistical microbenchmarking
- **approx 0.5** — floating-point approximate equality for tests

## Prior Work and Acknowledgements

`rlevo` stands on the shoulders of a large body of research and open-source work. The evolutionary-RL field is rich and active, and several projects directly shaped this library's design:

- **[Evolution-Guided Policy Gradient in Reinforcement Learning](https://arxiv.org/abs/1805.07917)** (Khadka & Tumer, NeurIPS 2018) and its [reference implementation](https://github.com/ShawK91/Evolutionary-Reinforcement-Learning) — the canonical ERL injection loop that `rlevo-hybrid` is built around.
- **[EvoRainbow](https://github.com/yeshenpy/EvoRainbow)** (Li et al., ICML 2024) — demonstrated that pairing continuous-control actor-critic RL (TD3-style) with evolutionary search is empirically strong; a direct motivator for `rlevo-hybrid`'s evolution + actor-critic designs. (EvoRainbow's benchmarks are MuJoCo/Metaworld continuous-control tasks — it does not evaluate distributional value methods like C51/QR-DQN.)
- **[EvoRL](https://github.com/EMI-Group/evorl)** (EMI-Group) — its JAX population-as-tensor evaluation pattern is the architectural target for batched, single-kernel population evaluation in `rlevo-evolution`, and its implemented hybrid algorithms are a valuable reference.
- **[Evolutionary Constrained Reinforcement Learning](https://github.com/HcPlu/Evolutionary-Constrained-Reinforcement-Learning)** (Hu et al.) — informs the constraint-aware directions on the roadmap.
- **[EvoJAX](https://github.com/google/evojax)** and **[evosax](https://github.com/RobertTLange/evosax)** — references for hardware-accelerated neuroevolution and evolution-strategy API design.
- **[CleanRL](https://docs.cleanrl.dev/)** — clear, single-file algorithm references that guided several deep-RL implementations.
- **[Gymnasium](https://gymnasium.farama.org/)** (Farama Foundation) — the environment specifications that `rlevo`'s classic-control, Box2D, and MuJoCo-style environments follow.
- **[Burn](https://burn.dev/)** (Tracel AI) — the backend-agnostic tensor and deep-learning framework that makes the whole library possible.

Any mischaracterization of these projects is ours alone; corrections are welcome. If your work belongs here and isn't credited, please open an issue or PR.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, scope, and how to open a PR.

## Ethics and Security

`rlevo` is training infrastructure — the objectives you encode and the policies you deploy carry real consequences. See [ETHICS_AND_AI.md](ETHICS_AND_AI.md) for our commitments around reward function transparency, emergent behavior, and responsible distribution of trained policies.

To report a security vulnerability privately, see [SECURITY.md](SECURITY.md).

## Development

This crate was developed with the assistance of AI coding tools (Claude by Anthropic).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
