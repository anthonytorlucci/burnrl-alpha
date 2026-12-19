---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, numerical-stability, nan, reward, observation, rollout, gae, ppo, ppg]
---

# ADR 0113: A non-finite rollout step is dropped and ends the step before it; a rollout that is still non-finite is discarded

## Status

**Accepted (2026-12-19).** Resolves issues #1042 and #1051, and the parts of
#493, #500 and #1047 named below. Supersedes nothing. It is the on-policy
counterpart of ADR
[0065](0065-non-finite-reward-is-dropped-at-replay-ingestion.md) and ADR
[0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md),
which both left the PPO and PPG rollout out of scope, and it corrects one
sentence each of them relies on.

`PpoAgent` and `PpgAgent` each gain three public accessors,
`dropped_transitions`, `dropped_observations` and `discarded_rollouts`, and
report each as a counter of the same name under `rl/`. No signature changes.
A run whose data is finite computes what it computed before.

## Context

### What one non-finite reward did

Measured on `main` before this change, on the Flex backend (Burn 0.22.1), by
driving each agent with a four-step rollout and one `NaN` reward:

| Agent | Setup | Result |
|---|---|---|
| PPO | `NaN` at step 1 of 4 | every policy and value minibatch of the update skipped by the loss guard |
| PPG | `NaN` at step 2 of 4, in the first of three rollouts, `n_iteration = 3`, `e_aux = 2`, `aux_batch_size = 4` | advantages `[NaN, NaN, NaN, 1.008]`; the first policy phase skipped whole; two rollouts later the auxiliary phase skipped 4 of its 6 minibatches at each of its two loss sites |

The weights stayed finite in both: ADR
[0056](0056-non-finite-loss-skip-and-warn-guard.md)'s loss guard skips the
backward pass on a non-finite loss. What was lost is the rollout, and the
loss guard's warning names a loss, not the reward that caused it.

### Why one value is enough

`compute_gae` runs in reverse and carries its accumulator from step to step:

$$\hat{A}_t = \delta_t + \gamma \lambda \, m_t \, \hat{A}_{t+1}, \qquad \delta_t = r_t + \gamma \, b_t - V(s_t)$$

where $m_t$ is `0` at an episode boundary and `1` elsewhere, and $b_t$ is the
bootstrap. Three facts follow, each executed:

1. A `NaN` in $r_t$, $b_t$ or $V(s_t)$ makes $\hat{A}_t$ `NaN`, and the carry
   takes it to every earlier step.
2. An episode boundary does not stop it. The cut is a multiplication, and
   $0 \cdot \text{NaN}$ is `NaN`. With a `NaN` reward at step 3 of 6 and a
   termination at step 1, steps 0 and 1 are `NaN` too.
3. Steps after the `NaN` stay finite in the buffer, and are lost anyway when
   `normalize_advantages` subtracts a minibatch mean that includes a `NaN`.

So the advantages cannot be repaired after the recursion has run. The data
has to be kept out before it.

### A rollout step has neighbours

ADR 0065 does not push the transition. A replay buffer holds independent
samples, so nothing else changes. A rollout is a trajectory stored as parallel
arrays, and the step before the bad one was recorded `Running`: remove the bad
step alone and GAE takes the next stored step as that step's continuation,
joining two steps that were never adjacent.

### PPG keeps the rollout after PPO has cleared it

ADR 0065 and ADR 0067 both discount the on-policy case because "the rollout
buffer is cleared every iteration". That holds for PPO. PPG copies each
finished rollout's observations and returns into its auxiliary buffer before
the policy phase clears the rollout, and that buffer drains only every
`n_iteration` rollouts. The second row of the table above is that copy being
drawn from two rollouts later.

### What the shipped environments emit

Since ADR
[0106](0106-a-diverged-locomotion-step-terminates-the-episode.md) and ADR
[0107](0107-a-diverged-box2d-step-terminates-the-episode.md) a diverged step
of a shipped physics environment is `Terminated`, with a reward of `0.0` and
the non-finite observation as it was read. A terminated step bootstraps
nothing, so GAE never reads that observation. Any rule here has to keep such a
step: it is a legitimate end of an episode.

## Decision

### 1. A step with non-finite environment data is not stored

`RolloutGuard` in `algorithms/ppo/rollout.rs`, one instance per agent, checks
each step before it is pushed. It holds a `FiniteRewardGuard` (ADR 0065) and
a `FiniteObsGuard` (ADR 0067) under the labels `ppo/rollout` and
`ppg/rollout`, so the counts, the decade warning schedule and the check on an
observation row are the ones the off-policy agents use.

A step is stored when all of these hold:

- its reward is finite;
- its observation is finite;
- its next observation is finite, **or** the step is `Terminated`.

The reward is checked first, as at replay ingestion, so a step that fails
both ways counts as a dropped transition only.

A `Running` or `Truncated` step with a non-finite next observation is refused
because it has nothing to bootstrap from. Before this change a `Truncated`
step ran the value network on that observation and stored the result as its
bootstrap.

### 2. The step before it ends there

When a step is refused, the agent closes the rollout's open step, if there is
one, with `close_open_step`: the last stored step becomes a truncation that
bootstraps from the value of its own next observation. That observation was
checked when its step was admitted, so the bootstrap is the value network's
output on finite input.

This is the truncation ADR
[0048](0048-partial-episode-bootstrapping-in-gae.md) defines, and the same
call the agent already makes when a driver ends an episode the environment
did not. The trajectory's usable information ends at the refused step's
observation; nothing is invented for the step that is missing. The next step
that is stored starts a new segment.

### 3. A finished rollout that is still non-finite is discarded whole

After `finish`, `RolloutGuard::admit_rollout` scans the advantages, the
returns and the stored log-probabilities. If any is non-finite the agent
clears the rollout and runs no update on it. `discarded_rollouts` counts it,
and a warning on the decade schedule gives the number of non-finite value
predictions, log-probabilities, advantages and returns.

What reaches this check is a network output, since Decision 1 has already
checked what the environment supplied: a value or policy network that has
diverged, or finite inputs large enough to overflow `f32` in the recursion
(four rewards of `f32::MAX` do it). No step-level repair exists for these.
The truncation of Decision 2 needs a bootstrap from the value network, and
the value network is what failed.

PPG runs this check **before** it copies the rollout into the auxiliary
buffer. A discarded rollout is never copied, so the auxiliary phase waits for
`n_iteration` rollouts that were kept.

### 4. Bookkeeping

- **A refused step is an environment step.** `step` and `rl/env_steps` count
  it. The rollout fills by stored steps, so it takes one more environment
  step to fill.
- **A discarded rollout is an iteration.** `iteration` advances and the
  learning rate anneals, as ADR 0056 already has them do when every minibatch
  of an update is skipped: the schedule is over collected rollouts.
- **The harness still sees the reward.** The agent drops the step from its
  own rollout. The episode return the harness accumulates is untouched, and
  ADR
  [0078](0078-non-finite-reward-is-counted-and-reported-by-the-benchmarks-harness.md)
  counts the non-finite step there.
- **Both checks run in release**, unconditionally, for the reason ADR 0056
  gives. The per-step check costs one compare and two row scans; the
  per-rollout check is one pass over four `f32` arrays the buffer already
  holds on the host.

### 5. The Gaussian head's `log_std` scan names a `NaN`

`TanhGaussianPolicyHead`'s per-update read of `log_std` folded with
`f32::min` and `f32::max` and tested `v < min` and `v > max`. All four are
blind to a `NaN`, so a `NaN` dimension appeared in neither the extrema nor
either warning. The scan now collects `NaN` dimensions, warns once naming
them, and returns `NaN` for both extrema while any dimension is `NaN`, so
`rl/min_log_std` and `rl/max_log_std` do not report the range of the
dimensions that still work.

`clamped_log_std` and SAC's `mean_and_log_std` now clamp through
`clamp_preserving_nan`. Both were bare `Tensor::clamp` calls on data that can
carry a `NaN`, which ADR
[0066](0066-clamp-nan-behavior-is-backend-specific-pin-with-is-nan.md)
Decision 3 calls a defect and listed under its known-affected sites. On the
two backends measured for Burn 0.22.1 (Flex and wgpu on Metal) `clamp`
already propagates a `NaN`, so this changes no result there; it holds the
property on the backends nobody has measured.

## Corrections to ADR 0065 and ADR 0067

Neither is edited.

- ADR 0065, "Out of scope, deliberately": "the rollout buffer is cleared
  every iteration ... so the damage does not persist across iterations". True
  for PPO. False for PPG, whose auxiliary buffer kept the poisoned returns for
  up to `n_iteration` rollouts.
- ADR 0067, "Out of scope, deliberately": "0065's #1042 reasoning transfers
  unchanged." It inherits the same error for PPG.
- Both describe the alternatives as a truncation boundary **or** discarding
  the rollout. This ADR uses both, for different sources.

## Rejected alternatives

- **Discard the rollout for any non-finite value.** One mechanism and less
  code. It costs `num_steps` environment steps per bad reward where ADR 0065
  costs one transition, and an environment that emits one non-finite reward
  per rollout would never train. Kept only for the case with no smaller
  repair (Decision 3).
- **Remove the step and nothing else.** Splices its neighbours into one GAE
  recursion (Context, "A rollout step has neighbours").
- **Store the step and mask it at minibatch time.** The recursion has already
  run by then (Context, "Why one value is enough"). Making GAE skip a masked
  step is Decision 2 with more state.
- **Terminate the step before it** instead of truncating it. A termination
  bootstraps `0`: it tells the critic the episode's value ended there, and it
  did not.
- **Replace the bad value** with `0.0`, a clamp, or the previous observation.
  Fabrication, rejected by ADR 0065 and ADR 0067 for the same reason.
- **`assert!` in `push_step`.** A reward is runtime data from the
  environment, and `docs/rules.md` reserves panics for programming errors.
- **Guards inside `compute_gae`.** It and `RolloutBuffer` are crate-private;
  their only callers are the two agents, which now check before and after
  it. A range check on `gamma` and `gae_lambda` there would repeat
  `PpoTrainingConfig::validate`.
- **A finiteness check in `AuxRolloutBuffer::push_slice`.** Crate-private as
  well, with one caller, which Decision 3 now gates.
- **Clamping `log_ratio` before `exp`** in the PPO surrogate. ADR 0056
  declined it as non-canonical and this ADR does not reopen it: with the
  rollout checked, the remaining source of an overflowing ratio is a policy
  that has diverged, which the loss guard reports.

## Consequences

- An environment that emits a non-finite reward or observation on every step
  never fills a rollout, and the agent never updates. That is ADR 0065's
  degenerate case and the same answer: the alternative is training on a
  signal that does not exist, and the decade warning is what makes it
  visible.
- A dropped step shortens the segment it was in. The step before it gets a
  bootstrapped target where it would have had a multi-step one. That is a
  bias of the kind every truncation has, and it is the price of using the
  steps around a bad one at all.
- `rl/dropped_transitions` and `rl/dropped_observations` now mean the same
  thing for all eight agents: steps the agent refused to learn from. For the
  two on-policy agents neither is the total of refused steps alone, as for
  the six off-policy ones.
- `rl/discarded_rollouts` is new, and only PPO and PPG report it.
- `rl/min_log_std` and `rl/max_log_std` can be `NaN`. Before this they could
  not, and hid the condition.
- `PpgAgent`'s empty-rollout path stays unreachable: its update runs only
  when the rollout holds `num_steps` steps, and `num_steps` is validated as
  nonzero.

## Out of scope

- **A non-finite observation at `act`.** The agent still samples an action
  from it. ADR 0067 Decision 4 reports that for the off-policy agents; PPO
  and PPG do not yet, and their decode of a categorical row is its own
  question.
- **A `NaN` gradient from a finite loss.** It is how a `NaN` reaches
  `log_std`. Decision 5 reports it; preventing it is gradient-level checking,
  which ADR 0056 left to global gradient-norm clipping.
- **`f64` accumulation in `compute_gae`.** Precision only, and it would
  change every PPO result.

## Tests

Each agent carries its own, since a second copy of the wiring is how a site
is missed (ADR 0065): a dropped step is not stored, counts as an environment
step and leaves the step before it ended; a rollout that dropped a step
trains with no skipped update; a terminated step keeps its non-finite next
observation; an overflowing rollout is discarded with neither network moved,
and, in PPG, is absent from the auxiliary buffer. Each property was checked
by removing the line that provides it and watching a test fail.

## References

- Issues #1042, #1051, #493, #500, #1047.
- ADR [0048](0048-partial-episode-bootstrapping-in-gae.md): the truncation
  Decision 2 reuses.
- ADR [0056](0056-non-finite-loss-skip-and-warn-guard.md): the loss guard
  that contained this without naming it.
- ADR [0065](0065-non-finite-reward-is-dropped-at-replay-ingestion.md), ADR
  [0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md):
  the off-policy counterparts.
- ADR
  [0066](0066-clamp-nan-behavior-is-backend-specific-pin-with-is-nan.md):
  the clamp rule Decision 5 applies.
- ADR [0106](0106-a-diverged-locomotion-step-terminates-the-episode.md), ADR
  [0107](0107-a-diverged-box2d-step-terminates-the-episode.md): why a
  terminated step may carry a non-finite next observation.
- Schulman et al., *High-Dimensional Continuous Control Using Generalized
  Advantage Estimation*, ICLR 2016, arXiv:1506.02438.
- Pardo et al., *Time Limits in Reinforcement Learning*, ICML 2018.
