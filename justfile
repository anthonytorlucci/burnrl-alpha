# rlevo task runner — canonical commands so example names never get mistyped.
# Install `just` (https://github.com/casey/just), then run `just` to list recipes.
#
# Every example below uses the correct `-p <package>` for the crate that OWNS it
# (examples are auto-discovered per package — see rules.md §11 / ADR 0012).

# List all recipes (default).
default:
    @just --list

# ── Discover examples ────────────────────────────────────────────────────────

# Print the exact, spellable example target names for every package.
list-examples:
    @echo "rlevo:"           && cargo run -q -p rlevo           --example 2>&1 | grep '^ ' || true
    @echo "rlevo-examples:"  && cargo run -q -p rlevo-examples  --example 2>&1 | grep '^ ' || true
    @echo "---"
    @echo "run examples using cargo run -p {WORKSPACE} --example {EXAMPLE_NAME}"

# ── rlevo-examples (heavy: Rerun and physics features) ───────────────────────
# Not in default-members; each recipe supplies the required feature flags.

# Demonstrates Burn's true backend independence - where only the device value
# changes, not the logic.
backend-sweep-neuroevolution:
    cargo run -p rlevo-examples --example backend_sweep_neuroevolution --release

# competitive co-evolution predator–prey arms race on a separable quadratic.
coevo-competitive:
    cargo run -p rlevo-examples --example competitive_predator_prey --release

# cooperative CCGA on 6-D Rastrigin split across two 3-D sub-populations.
coevo-cooperative:
    cargo run -p rlevo-examples --example cooperative_ccga_rastrigin --release

# EDAs: UMDA vs MIMIC on Rosenbrock (dependency capture) + PBIL vs cGA on OneMax
# (probability-vector convergence). Prints model internals each generation.
eda-showcase:
    cargo run -p rlevo-examples --example eda_showcase --release

# Benchmarks four neuroevolution strategies (GA, EDA/UMDA, CMA-ES, memetic) on
# the deterministic Sante Fe trail task, evolving GRU and Elman recurrent
# policies whose flattened weights serve as genomes, with fitness measured by
# pellets eaten in a single argmax rollout.
santa-fe-ant-deterministic:
    cargo run -p rlevo-examples --example santa_fe_ant_deterministic --release

# Same neuroevolution pipeline as `sante_fe_ant_deterministic` but with
# stochastic action selection - policies use seeded softmax sampling instead
# of argmax, and fitness is the mean pellets eaten across a fixed seed set
santa-fe-ant-stochastic:
    cargo run -p rlevo-examples --example santa_fe_ant_deterministic --release

# PPO training on CartPole streamed to Rerun (.rrd + .rbl blueprint).
rerun-ppo-cartpole:
    cargo run -p rlevo-examples --features rerun --example rerun_ppo_cartpole --release

# Evolutionary optimization on 2-D Sphere streamed to Rerun (.rrd + .rbl blueprint).
rerun-sphere:
    cargo run -p rlevo-examples --features rerun --example rerun_sphere_landscape --release

rerun-grids:
    cargo run -p rlevo-examples --features rerun --example rerun_grids --release

rerun-inverted-pendulum:
    cargo run -p rlevo-examples --features rerun,locomotion --example rerun_inverted_pendulum --release

# Trains SAC on flat-terrain BipedalWalker for 100k steps and records evaluation scenes, course metrics, and reward components to a Rerun `.rrd` archive.
rerun-bipedal-walker:
    cargo run -p rlevo-examples --features rerun,box2d --example rerun_bipedal_walker --release

# Records a uniformly random agent playing 8 episodes on a non-slipper 4x4
# FrozenLake environment to a Rerun `.rrd` archive
rerun-frozen-lake:
    cargo run -p rlevo-examples --features rerun --example rerun_frozen_lake --release

# ── viz-examples CI targets ─────────────────────────────────────────────────

build-vis-examples:
    cargo build -p rlevo-examples --examples \
        --features rerun,box2d,locomotion

clippy-vis-examples:
    cargo clippy -p rlevo-examples --examples \
        --features rerun,box2d,locomotion \
        -- -D warnings


# ── Common checks ────────────────────────────────────────────────────────────
lint:
    cargo clippy --all-targets --all-features
