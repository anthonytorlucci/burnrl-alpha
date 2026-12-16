---
project: rlevo
status: active
type: decision
date: 2026-12-16
tags: [adr, decision, numerical-stability, nan, locomotion, environment, termination, rapier3d]
---

# ADR 0106: A diverged locomotion step terminates the episode

## Status

**Accepted (2026-12-16).** Resolves issues #980, #1000, #1004 and #1187.
Supersedes nothing. It is the environment-side counterpart of ADR
[0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md), which
handles a non-finite observation where an agent receives it, and it applies
ADR [0060](0060-config-values-must-be-finite.md) to four configs that had
fields it did not reach.

No public item is added, removed or renamed. A step that used to return
`Running` or `Truncated` with a non-finite observation now returns
`Terminated`, and four configs now refuse values they used to accept.

## Context

### What the four environments did

The locomotion environments (`InvertedPendulum`, `InvertedDoublePendulum`,
`Reacher`, `Swimmer`) read their observation from a `rapier3d` world after
every step. None of them asked whether the read was finite.

- `InvertedPendulum` passed the pole angle to `HealthyCheck::is_healthy`,
  which checks its `torso_z` and `torso_angle` arguments for finiteness and
  looks at the rest of the state only when `state_range` is set. The default
  config sets `angle_range` alone, so the cart position, the cart velocity and
  the pole's angular velocity were never inspected. A read with a finite angle
  and a non-finite value beside it earned the alive bonus and stayed
  `Running`.
- `InvertedDoublePendulum` had the same shape with the tip height in place of
  the angle. Its reward is a sum of an alive term, a distance term from the
  tip position and a velocity term from two angular velocities, so a
  non-finite read also made the reward non-finite, on a terminating step as
  well as a running one. `ScalarReward` asks an environment for finite values.
- `Reacher` and `Swimmer` have no health condition and never terminate. A
  non-finite read was returned as `Running`, with a reward computed from it,
  until `max_steps`.
- Under `TerminationMode::Never` the two pendulums behaved as `Reacher` and
  `Swimmer` do.

Each observation type already had an `is_finite` method, used only by tests.
The module documentation of both pendulums already listed "or non-finite
state" as a termination condition. The code did not do it.

### What can be reached

Two things were measured on `rapier3d` 0.32 with `enhanced-determinism`, in
`f32`, on the CPU.

A partially non-finite read, the case the first of the issues was filed for,
could not be produced. `InvertedPendulum` was run for 2,652 episodes of up to
300 steps with its gear swept from $10^{18}$ to $10^{40}$, four action
patterns and three reset-noise scales. No step returned a non-finite value
beside a finite pole angle: every divergence made all four values `NaN` in one
step, and `is_healthy` rejects a non-finite angle, so `OnUnhealthy` ended the
episode.

A wholly non-finite read on a running episode was reached at once. With a gear
of $10^{30}$, a finite number, and `TerminationMode::Never`, every step
returned four `NaN`s and `Running`. `Reacher` and `Swimmer` do the same at that
gear with their default configs.

The configs let worse through. `gear` and `gravity` were not validated, so
`gear: NaN`, `gear: inf` and `gravity: NaN` all built an environment, against
ADR 0060's rule that a config value is finite.

So the reachable defect is not the partial read under `OnUnhealthy`. It is any
non-finite read where nothing terminates: the two environments that never
terminate, and the two pendulums when told not to.

### Who receives the read

- The six off-policy agents drop a transition whose `obs` or `next_obs` is
  non-finite at `remember` and count it (ADR 0067). Nothing is stored.
- PPO and PPG have no such guard. They are on-policy and use partial-episode
  bootstrapping (ADR
  [0048](0048-partial-episode-bootstrapping-in-gae.md)): a `Truncated` episode
  is bootstrapped from the value of its last observation, and a `Terminated`
  one is not.
- The harness sums rewards. A non-finite reward is counted and reported (ADR
  [0078](0078-non-finite-reward-is-counted-and-reported-by-the-benchmarks-harness.md))
  and still makes the episode's return non-finite.

## Decision

### 1. A diverged step is `Terminated`, in either termination mode

A locomotion step has **diverged** when its observation, or a reward term
computed from the read, is non-finite. A diverged step returns
`EpisodeStatus::Terminated`.

`TerminationMode::Never` keeps its meaning: never terminate because the state
is unhealthy. A non-finite read is not an unhealthy state. It is the absence
of a state, and there is nothing to continue from.

The rule is one function, `TerminationMode::status(diverged, healthy, steps,
max_steps)`, crate-private in `locomotion/common.rs`. All four environments
call it, and it decides in this order:

1. `diverged`: `Terminated`.
2. unhealthy under `OnUnhealthy`: `Terminated`.
3. `steps >= max_steps`: `Truncated`.
4. otherwise `Running`.

`Reacher` and `Swimmer` call it as `TerminationMode::Never` with
`healthy: true`.

### 2. The diverged step's reward is `0.0`, and so is every component

The reward of a diverged step is `0.0`, and each reward component reported in
the snapshot's metadata is `0.0`, so the components still sum to the reward.
An environment in this family now emits a finite reward on every step.

The reward terms are part of the test for divergence, beside the observation.
`InvertedDoublePendulum` reads the tip position from the world separately from
the observation, and squares it; a non-finite tip, or a finite one too large
to square in `f32`, makes the distance term non-finite with every observed
value finite. Testing the terms catches both without naming the tip.

### 3. The observation is returned as it was read

The terminal snapshot carries the non-finite observation. Nothing is zeroed
and no earlier observation is substituted. ADR 0067 already decides what an
agent does with it, and an environment that replaced it would report a state
the simulation was never in.

### 4. Unbounded config values are validated as finite

`gear` in all four configs, `gravity` in the two pendulums, `y_tip_target` in
`InvertedDoublePendulumConfig` and `forward_reward_weight` in `SwimmerConfig`
are checked with `config::in_range(C, field, -inf, +inf, value)`, the spelling
ADR 0060 gives for a finite value with no other bound. Any finite value still
validates, including a gear large enough to diverge the simulation: where a
simulation breaks down depends on the whole config, and the rule above handles
it when it does.

### 5. The pendulums judge a read in a function of their own

`InvertedPendulum::judge` and `InvertedDoublePendulum::judge` take a read and
return the reward terms and the status. `step` calls them after the physics.
They are private, and exist so a test can pass a read no physics step
produces: the partial read of the first measurement above.

## Consequences

- A diverged episode ends on the step it diverges. The step after it is
  refused with `StepAfterEpisodeEnd { status: Terminated }` (ADR
  [0044](0044-post-terminal-step-is-an-error.md)).
- No learner bootstraps through the non-finite observation. An off-policy
  agent drops the transition as before. PPO and PPG store the step before the
  divergence with a target of its reward alone, which values the action that
  broke the simulation at zero future return. That is a mild penalty in the
  right direction.
- A `Reacher` or `Swimmer` episode can now end `Terminated`. Code that assumed
  those two only truncate was assuming a simulation that never diverges.
- The divergence is not reported anywhere but in the status and the
  observation. `rlevo-environments` has no logging dependency and this ADR
  adds none. A caller tells a diverged termination from a fallen pole by
  `observation.is_finite()`.
- Four configs refuse non-finite values in fields they accepted. A config that
  built an environment and now does not was producing `NaN` from its first
  step.
- Healthy steps are unchanged: for a finite read the reward terms and the
  status are computed as before.
- The other environments are untouched. The `box2d` family has the same
  question open on its own backend, and its answer may be this one.

## Alternatives considered

**`Truncated`.** It says the episode was cut short and has future value, which
is the opposite of what happened, and PPO would bootstrap from the value of a
`NaN` observation. Avoiding that needs a last-good observation in the
snapshot, which is a transition that did not occur.

**An error from `step`.** A diverged simulation is a fault and not an event of
the MDP, so an `Err` describes it best. No `EnvironmentError` variant fits, so
it needs a new public one, and the harness returns a step's error to its
caller, so one diverged episode would end a whole `run_suite`. A search over
policies meets divergence as an ordinary outcome of a bad policy, and should
score it and move on.

**Set `state_range` in the default `HealthyCheck`.** It would make
`is_healthy` inspect the whole state for the pendulums. It does nothing under
`TerminationMode::Never`, nothing for `Reacher` and `Swimmer`, and nothing for
the double pendulum's reward.

**Check finiteness inside `HealthyCheck::is_healthy` always.** Same three
gaps, and it changes a public function's behaviour for a caller who passes a
state it does not want judged.

**Bound `gear` to a range the simulation survives.** The range depends on the
masses, the time step and the action bounds together, and no constant is right
for two configs.

## References

- Issues #980 (`InvertedPendulum`), #1000 and #1187
  (`InvertedDoublePendulum`), #1004 (`Swimmer`).
- ADR [0037](0037-external-force-lifetime-and-substep-actuation.md): the
  force-accumulation defect that was the last source of divergence at default
  configs in this family.
- ADR [0044](0044-post-terminal-step-is-an-error.md): the episode guard that
  records the `Terminated` status.
- ADR [0048](0048-partial-episode-bootstrapping-in-gae.md): why `Truncated` is
  bootstrapped through.
- ADR [0060](0060-config-values-must-be-finite.md): config values are finite.
- ADR [0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md):
  the agent-side handling of a non-finite observation.
- ADR
  [0078](0078-non-finite-reward-is-counted-and-reported-by-the-benchmarks-harness.md):
  the harness's count of non-finite rewards.
- `crates/rlevo-environments/src/locomotion/common.rs`:
  `TerminationMode::status`.
