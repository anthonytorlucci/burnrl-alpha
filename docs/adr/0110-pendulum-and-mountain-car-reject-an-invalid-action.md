---
project: rlevo
status: active
type: decision
date: 2026-12-18
tags: [adr, decision, environment, action, validation, nan, classic-control, config]
---

# ADR 0110: Pendulum and MountainCarContinuous reject an invalid action

## Status

**Accepted (2026-12-18).** Resolves issues #768, #769, #774 and #782.
Supersedes nothing. For these two environments it closes the path ADR
[0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md) left
out of scope: `ContinuousAction::from_slice` is unchecked by contract, so an
action type's own validation is bypassed on the path every agent takes.

Two public fields are removed: `PendulumConfig::max_torque` and
`MountainCarContinuousConfig::action_bounds`. `step` of both environments
returns `EnvironmentError::InvalidAction` where it used to return `Ok`.

## Context

### Two ranges for one action

Each environment stated its action range twice. The action type stated it as
a literal: `PendulumAction::new`, `Action::is_valid` and
`BoundedAction::{low, high}` all said $[-2, 2]$, and
`MountainCarContinuousAction` said $[-1, 1]$. The config stated it again, as
`max_torque` and `action_bounds`, and `step` clipped to the config's value.

`BoundedAction::low` and `high` take no `self`, so they cannot read a config
(ADR [0053](0053-bounded-action-per-component-bounds.md), Decision 3). A
config that differed from the literal therefore disagreed with everything an
agent reads. Executed on `main` before this change:

| Config | What happened |
|---|---|
| `max_torque = 5.0` | validated; `PendulumAction::new(3.0)` refused; `high()` reported `2.0` |
| `max_torque = 1.0` | a torque of `2.0` stepped exactly as `1.0` |
| `action_bounds = [-0.5, 0.5]` | a force of `1.0` moved the car exactly as `0.5` and was charged $-0.1$, where `0.5` is charged $-0.025$ |
| `action_bounds = [2, 3]`, `[0, 0]`, `[-inf, inf]` | all validated |

Nothing in the workspace, the probes or the templates set either field to
anything but its default.

### `step` trusted the action

`step` ran the episode guard and nothing else. `from_slice` builds an action
without a check, and a clamp does not remove a `NaN`: `f32::clamp` returns it.
Executed on `main` before this change:

| Action, through `from_slice` | Pendulum | MountainCarContinuous |
|---|---|---|
| `NaN` | `Ok`; observation and reward `NaN` on that step and every later one | `Ok`; position and velocity `NaN` for good |
| `1e30` | `Ok`; clipped to `2.0`, reward finite | `Ok`; state finite, reward `-inf` |

MountainCarContinuous returned `-inf` because its control cost squares the
force as given, not the clipped one, and $(10^{30})^2$ overflows `f32`.

### What Gymnasium does

Read from Gymnasium's `main` on 2026-12-18 (latest release v1.4.0):

- `Pendulum` sets `self.max_torque = 2.0` in its constructor, which takes
  only `render_mode` and `g`. `Continuous_MountainCarEnv` sets
  `min_action = -1.0` and `max_action = 1.0`, and takes only `render_mode`
  and `goal_velocity`. Neither range is configurable.
- Both clip an out-of-range action in `step` and carry on. Neither checks for
  a `NaN`.
- Pendulum's cost uses the clipped torque. Mountain car's uses the unclipped
  `action[0]`.

### What the other environments do

`LunarLanderContinuous`, `BipedalWalker` and `CarRacing` return
`InvalidAction` from `step` for an action that fails `is_valid`. `Reacher`,
`Swimmer` and `InvertedDoublePendulum` return it for a non-finite action and
clip a finite one to a configured `action_clip`. No environment but these two
accepted a `NaN`.

## Decision

### 1. `step` rejects an action that fails `is_valid`

`Pendulum::step` and `MountainCarContinuous::step` return
`EnvironmentError::InvalidAction` when `!action.is_valid()`: a non-finite
value, or one outside the type's range. The message names the environment,
the range and the value.

### 2. The episode guard runs first, and a rejected step changes nothing

The order in `step` is `guard.check()`, then the validity check, then the
dynamics. A step after the episode has ended reports `StepAfterEpisodeEnd`
whatever the action (ADR [0044](0044-post-terminal-step-is-an-error.md)): the
episode being over is a fact about the call sequence. The validity check runs
before any mutation, so a rejected step leaves the state, the step count and
the RNG stream as they were (ADR [0029](0029-host-rng-seeding-convention.md)).

### 3. The action type is the only statement of the range

`PendulumConfig::max_torque` and `MountainCarContinuousConfig::action_bounds`
are removed. Each range is one private constant in its module, read by `new`,
`is_valid`, `low` and `high`. The torque range is $[-2, 2]$ and the force
range is $[-1, 1]$, as in Gymnasium.

### 4. The dynamics no longer clip the action

After Decision 1 every action that reaches the dynamics is in range, so the
clamp in `Pendulum::step_dynamics` and in
`MountainCarContinuous::apply_physics` is removed. The clamps on angular
velocity, velocity and position stay.

### 5. This is stricter than Gymnasium, on purpose

For every valid action the two environments step as Gymnasium does. For a
finite action outside the range Gymnasium clips and this returns an error.
The reasons:

- The range is then true everywhere: what `is_valid` accepts is what `step`
  accepts and what `low` and `high` report.
- Mountain car's cost is charged on the force that moved the car. Under
  clipping, a force of `1.5` moves the car as `1.0` and costs $-0.225$.
- A reward of `-inf` is unreachable. Rejecting only a non-finite action
  would leave it reachable for a force above about $1.8 \times 10^{19}$.

## Consequences

- An agent whose network has diverged, on either environment, ends its trial
  with an error instead of a run of `NaN` returns. DDPG and TD3 pass a `NaN`
  from the actor through as an action that fails `is_valid`; this is where it
  is now seen. The evaluator marks the trial as errored and, unless
  `fail_fast` is set, goes on to the next.
- A hand-written policy that relied on the environment to clip must clip
  itself, or build its action with `new` and handle the error. The agents in
  `rlevo-reinforcement-learning` clip to `low()` and `high()` before they
  build an action, and those bounds are valid actions.
- A serialized `PendulumConfig` or `MountainCarContinuousConfig` written
  before this change still deserializes: neither config denies unknown
  fields, so the removed key is ignored.
- ADR [0027](0027-bounds-newtype-for-closed-ranges.md) and ADR
  [0068](0068-bounds-strictness-enforcement-is-crate-asymmetric.md) name
  `action_bounds` among the `Bounds` fields of `rlevo-environments`. They keep
  the names of their day; the crate now has one fewer.
- Trajectories under a default config and valid actions do not change: the
  removed clamps were the identity there.

## Alternatives considered

**Keep the fields and require them to lie within the type's range.** No
public field is removed. `low()` and `high()` still over-report for a
narrowed config, and mountain car still charges a force the car did not
receive unless the cost is also changed to the clipped force, which leaves
Gymnasium's formula for a configuration Gymnasium does not have.

**Reject a non-finite action only, and keep clipping.** This matches
Gymnasium for every finite action and is what `Reacher` and `Swimmer` do. It
leaves `is_valid` and `step` disagreeing about the range, and leaves `-inf`
reachable in mountain car.

**Make `from_slice` checked.** It returns `Self`, and ADR 0067 records that
it is unchecked by contract. Changing it reaches every continuous action in
the workspace and every agent's act path.

**An instance method for bounds, so a config can set them.** ADR 0053 names
this as the seam a per-instance bound would need. Nothing asks for one: no
caller set either field, and Gymnasium has neither.

## References

- Issues #768, #769, #774, #782.
- ADR [0053](0053-bounded-action-per-component-bounds.md): static bounds
  cannot read a config.
- ADR [0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md):
  `from_slice` is unchecked by contract.
- ADR [0044](0044-post-terminal-step-is-an-error.md): the guard is the first
  check in `step`.
- Gymnasium, `gymnasium/envs/classic_control/pendulum.py` and
  `continuous_mountain_car.py`.
