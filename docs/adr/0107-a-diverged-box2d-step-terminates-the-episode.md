---
project: rlevo
status: active
type: decision
date: 2026-12-16
tags: [adr, decision, numerical-stability, nan, box2d, environment, termination, rapier2d]
---

# ADR 0107: A diverged Box2D step terminates the episode

## Status

**Accepted (2026-12-16).** Resolves issue #660. Supersedes nothing. It carries
the rule of ADR
[0106](0106-a-diverged-locomotion-step-terminates-the-episode.md) from the
`rapier3d` locomotion family to the three `rapier2d` environments, and adds
the one thing that family did not need: a check on the world itself.

No public item is added, removed or renamed. A step that used to return a
non-finite observation or reward as `Running`, or panic, now returns
`Terminated`, three configs refuse a non-finite `gravity`, and
`BipedalWalker` refuses to build a world that diverges as it is built.

## Context

### What the three environments did

`LunarLander`, `BipedalWalker` and `CarRacing` each detected a diverged
simulation, and each only in a `debug_assert!`: `LunarLanderState::is_valid`
(a finite shaping potential), `BipedalWalkerState::is_valid` (a finite cached
observation) and `CarRacing::motion_is_finite` (a finite pose and velocity for
the car and its wheels). A debug build panicked. A release build went on.

What a release build did was measured, for each environment, over 300 steps of
full-scale alternating actions, on `rapier2d` 0.32 with `parry2d` 0.26.1, in
`f32`, on the CPU. All three stay finite at their default configs. Away from
them:

- **`LunarLander`** returned a non-finite observation and a non-finite reward
  as `Running` on every step to `max_steps`. `main_engine_power: 1e30` and
  `dt: 1e30` reach it, and both validate. Its out-of-bounds test is three
  comparisons, each false for `NaN`. Under `gravity: -1e38` the observation
  stayed finite and only the reward was not: the lander's speed is finite and
  its square, in the shaping potential, overflows.
- **`BipedalWalker`** returned a non-finite observation and reward as
  `Running` for ten to nineteen steps and then panicked, with an index out of
  bounds inside `rapier2d`'s `BroadPhaseBvh::update`, called from
  `RapierWorld::step`. `motors_torque`, `speed_hip` and `speed_knee` at `1e30`
  reach it from an ordinary reset, and all three validate.
- **`CarRacing`** ran to truncation with nothing visibly wrong. Its
  observation is a frame of bytes, which cannot be non-finite, and its reward
  is a tile count and a constant. The car's pose was `NaN` from the first
  step, so every frame was drawn without it.

`gravity` was not validated in any of the three configs. `NaN` and the
infinities built an environment, and under `gravity: NaN` `BipedalWalker`'s
`reset` itself returned a non-finite observation.

### What ADR 0106 already decided

A step whose observation or reward is non-finite ends the episode as
`Terminated`, with a reward of `0.0` and the observation returned as read.
`Truncated` was rejected because PPO bootstraps through it, and an error
because the harness ends a suite on one. None of that depends on the physics
backend.

Its test, the observation or a reward term, is not enough here. `CarRacing`
has neither to go non-finite. And for `BipedalWalker` the cost of missing a
diverged step is not a bad number but a panic some steps later.

## Decision

### 1. The world is asked, beside the observation and the reward

`RapierWorld::motion_is_finite`, crate-private, is true when every body that
can move has a finite translation, rotation, linear velocity and angular
velocity. A fixed body is not read. It replaces
`CarRacing::motion_is_finite`, which checked the same four quantities for five
named bodies.

A Box2D step has **diverged** when `motion_is_finite` is false, or the
observation is non-finite, or the reward is. Each environment tests what it
has:

| Environment | World | Observation | Reward |
|---|---|---|---|
| `LunarLander` | yes | yes | the shaping delta |
| `BipedalWalker` | yes | yes | yes |
| `CarRacing` | yes | bytes, always finite | skipped with the tile sweep |

### 2. A diverged step is `Terminated` with a reward of `0.0`

As in ADR 0106. `LunarLander` and `BipedalWalker` pay `-100` for a crash or a
fall, and a diverged step does not take that reward: it is not a crash, and
one reward for a diverged step across both families is a rule a reader can
hold. The observation is returned as read.

Each environment keeps its state usable on that step:

- `LunarLander` does not store the non-finite shaping potential. `prev_shaping`
  keeps its last finite value, so the metadata it is reported in stays finite.
- `BipedalWalker` does not add the diverged reward to its running total.
- `CarRacing` skips the tile sweep. A car with no position visits no tile.

### 3. The rule is in `step`, and the assertions are what is left

The `debug_assert!`s ran before any rule could, so a debug build could not
terminate a diverged step: it panicked. They are now:

- `LunarLander`: unchanged in effect. The state invariant holds on a diverged
  step because the potential is not stored, and it is asserted there too.
- `BipedalWalker`: the invariant, which includes a finite cached observation,
  is asserted for every step that has not diverged.
- `CarRacing`: the assertion on the car's motion after a step is removed,
  since the rule covers it. The one after `reset` stays.

A debug build and a release build now do the same thing on a diverged step.

### 4. `gravity` is validated as finite

In all three configs, with `config::in_range(C, "gravity", -inf, +inf, value)`
(ADR [0060](0060-config-values-must-be-finite.md)). Any finite value
validates.

### 5. A world that diverges as it is built is refused

`BipedalWalker` builds its world with one warm-start step, in its constructor
and again in every `reset`. That step could diverge: under a finite gravity of
`1e28`, or of `1e35` and beyond, `reset` returned a non-finite observation as
`Running` in a release build and failed a `debug_assert!` in a debug build.
`reset` has no status to report a divergence with, so the rule for a step does
not reach it.

The cause was the walker and not the gravity. It was built with its legs 1.2
units inside the ground and its two legs colliding with each other, and a
large gravity threw it out. The walker is now built clear of the ground, and
its parts collide with the terrain alone. Every finite gravity then builds a
world whose reset reads finite, and no config is known that diverges the
warm-start step.

The check stays, as the step's guard against a cause not yet found: the world
build reads `motion_is_finite` after the warm-start step and returns a
`ConfigError` naming `gravity`. The constructor returns it as it is, and
`reset` as `EnvironmentError::Config`, the variant it already returns when a
terrain generator breaks its contract. As on that path, the episode guard
stays latched: a finished episode is not re-opened over a world that never
came up. With no config to reach it, its test corrupts a body and takes the
step again.

`LunarLander` and `CarRacing` take no step as they build, and need no such
check.

## Consequences

- `BipedalWalker` no longer reaches the broad-phase panic. The episode guard
  (ADR [0044](0044-post-terminal-step-is-an-error.md)) refuses a step after
  the diverged one, and `reset` builds a new world.
- A `CarRacing` episode can end `Terminated` without the lap being complete. A
  caller cannot tell the two apart from the snapshot, whose observation is a
  frame either way; `tiles_visited` against the lap threshold does.
- In `LunarLander` and `BipedalWalker` the three clauses of the test overlap.
  Every divergence that could be produced made the observation or the reward
  non-finite on the same step as the world, so the tests there pin the rule,
  and `LunarLander`'s reward clause on its own, and not each clause apart. The
  world clause is pinned by `CarRacing`, where it is the only one.
- `BipedalWalker::with_config`, `with_terrain` and `reset` can return an
  error for a world that diverges as it is built. No config is known to do
  it. The error names `gravity`, the value that did before the walker was
  built clear of the ground, and would name it for any other cause.
- The cost is a pass over the world's bodies after every step. A fixed body
  is skipped after one test, which matters for `BipedalWalker`: its terrain is
  one fixed body per segment.
- `CarRacingConfig::track_turn_rate` is read by nothing. It is left as it is,
  unvalidated, since removing a public field is a separate change.
- Healthy steps are unchanged.

## Alternatives considered

**The helper the issue proposed**, `has_diverged`, over translation and linear
velocity. `CarRacing`'s own check already covered rotation and angular
velocity, and an angular velocity can be the first thing to go.

**The world check alone.** It misses `LunarLander` under a large gravity, where
every body is finite and the reward is not.

**ADR 0106's test alone**, the observation or a reward term. It misses
`CarRacing` altogether.

**Move `TerminationMode::status` out of `locomotion` and call it here.** The
`box2d` and `locomotion` features are independent, and each Box2D environment
has terminal conditions and terminal rewards of its own that the function
knows nothing of. The shared part is the world check, and that is shared.

**The crash reward, `-100`, for a diverged step.** It would teach a learner
that breaking the simulation is as bad as crashing, which may be right, and it
would make the reward of a diverged step depend on the environment. ADR 0106
chose `0.0` and this keeps it.

**Keep the `debug_assert!`s as they were.** A debug build would still panic on
a step a release build terminates, and the tests of the rule run in debug.

## References

- Issue #660.
- ADR [0039](0039-box2d-states-own-markov-dofs.md): the Box2D state structs
  and their `is_valid` invariants.
- ADR [0044](0044-post-terminal-step-is-an-error.md): the episode guard.
- ADR [0060](0060-config-values-must-be-finite.md): config values are finite.
- ADR [0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md):
  the agent-side handling of a non-finite observation.
- ADR [0106](0106-a-diverged-locomotion-step-terminates-the-episode.md): the
  rule, and the alternatives it rejected.
- `crates/rlevo-environments/src/box2d/physics.rs`:
  `RapierWorld::motion_is_finite`.
