---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, numerical-stability, nan, observation, action, ppo, ppg, panic-contract]
---

# ADR 0114: PPO and PPG report an action chosen from a non-finite observation, and check the head's width against the action type

## Status

**Accepted (2026-12-19).** Resolves issues #490, #506, #512 and #487, and
the parts of #492, #480, #481, #472, #473 and #514 named below. Supersedes
nothing. It carries Decision 4 of ADR
[0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md) to
the two on-policy agents, which ADR
[0113](0113-a-non-finite-rollout-step-is-dropped-and-ends-the-step-before-it.md)
left out of scope.

`PpoAgent` and `PpgAgent` each gain one public accessor,
`degenerate_action_selections`, reported as the counter
`rl/degenerate_action_selections`. Their `Agent::act` gains one panic. No
signature changes, and a run whose observations are finite and whose head
matches its action type computes what it computed before.

## Context

### What `act` did with a non-finite observation

Executed on `main` before this change, on the Flex backend (Burn 0.22.1),
with an observation holding one `NaN`:

| Head | Mode | Result |
|---|---|---|
| Categorical (PPO, PPG) | training | action `0` on 20 of 20 calls; a finite observation gave both actions. The stored log-probability and value were `NaN` |
| Categorical (PPO, PPG) | evaluating | action `0` |
| Gaussian (PPO) | training and evaluating | an action whose component is `NaN` |

Nothing was counted and nothing was logged. A policy network whose weights
were all `NaN` gave the same answers from a finite observation.

The categorical answer is not chance. A `NaN` observation gives a row of
`NaN` logits. The sampler adds Gumbel noise and keeps the largest value with
`v > best`, which is false for every `NaN`, so the running best never moves
from index `0`. The greedy path's `argmax` returns `0` for such a row on
Flex.

The filed account of this was a different one: that a `NaN` reaches the
`as usize` cast in `discrete_action_from_row` and saturates to `0`. It does
not. The row that function reads is an integer index cast to `f32`, never a
logit. The observable is real and the mechanism is the sampler.

### What ADR 0113 changed, and what it left

Since ADR 0113 the step that follows such an action is not stored: its
observation fails the rollout check and `rl/dropped_observations` counts it.
A network with `NaN` weights has its rollouts discarded and counted. So
training is protected. Two things were still unreported: an evaluation, which
stores nothing, and the action itself, which the environment receives in
either mode.

### The head's width and the action type

`PpoAgent<P, V, O, BOR>` does not name its action type. The type appears only
on `impl Agent<O, A>`, so no constructor can compare the head's width with
it. Executed before this change, with an action type of two actions:

| Head | Result |
|---|---|
| categorical, 3 actions | runs until the head first samples index `2`, then panics in the action type's `from_index` with that type's own message |
| categorical, 1 action | runs for good and never takes action `1` |
| Gaussian, 2 components against an action of 1 | panics in `from_slice` with the action type's message, if that implementation checks its length; `from_slice` is unchecked by contract |

### The claims about `action_tensor_from_flat`

Two issues say the Gaussian head's `action_tensor_from_flat` "silently
builds a misshapen tensor" when the buffer does not divide into rows.
Executed: it panics. `TensorData::new` asserts that the shape matches the
element count, with the message `Shape { dims: [2, 2] } is invalid for input
of size 5`. The defect is the message, which names neither the head nor the
row count. An empty buffer with no rows gives an empty tensor.

For the categorical head, a `NaN` in the buffer becomes index `0` and
evaluates without complaint, and an index out of range panics in `gather`.
Neither is reachable: the buffer is written by `action_row_from_tensor` from
an integer tensor and read back by one caller.

## Decision

### 1. `act` checks the observation, counts it, and substitutes nothing

Each of the three `Agent::act` implementations (PPO with a categorical head,
PPO with a Gaussian head, PPG) runs the observation through a
`FiniteObsGuard` in its `act` role, under the labels `ppo/act` and
`ppg/act`, before the network sees it. A non-finite observation is counted
on every occurrence and warned about on the decade schedule. The check runs
while training and while evaluating.

The action is returned as the head produced it. This is ADR 0067 Decision 4
unchanged, for its reason: a substituted action is a legal-looking action
that makes a broken run look healthy, and no neutral action exists that a
call site could use. The categorical head's `0` is already such an action,
which is why it is counted. The Gaussian head's `NaN` action goes to the
environment, which refuses it where it validates its action (ADR
[0110](0110-pendulum-and-mountain-car-reject-an-invalid-action.md)).

The counter is `rl/degenerate_action_selections`, the name the six
off-policy agents use, so all eight agents now report it.

### 2. The first `act` checks the head's width against the action type

`act` asserts `num_actions() == A::ACTION_COUNT` for a categorical head and
`action_dim() == A::COMPONENTS` for the Gaussian head, and names both
numbers. A mismatch is a programming error, fixed at the call site that built
the agent, so it is a panic (`docs/rules.md`), and it has a row in the
documented panic contracts. It follows the row for `C51Agent`, whose atom
count is checked at the first forward pass for the same reason: no type ties
the two.

The check is one integer comparison per call. A narrower head is refused
along with a wider one, because a policy that can never take some action of
its environment is not a smaller policy; it is a wrong one that happens not
to crash.

### 3. A row width is read from the tensor that has it

- Both categorical samplers sliced their host copy of the logits with the
  head's `num_actions` field. They now read the width from the logits'
  shape, so the slice cannot disagree with what the network returned.
- PPG's auxiliary phase recovered the action count as
  `old_logits.len() / total_steps`. `compute_old_logits_flat` now returns the
  width with the buffer, read from the logits' shape.

No trait gains a method for this. `PpgAuxValueHead::num_actions` was the
filed fix; the tensor already carries the number.

### 4. The Gaussian head names a ragged buffer

`TanhGaussianPolicyHead::action_tensor_from_flat` asserts that the buffer
divides into `n_rows` rows and says so: `5 action components do not divide
into 2 rows`. An empty buffer with no rows is still an empty batch. This
replaces Burn's message with one that names the cause; it does not change
which inputs panic.

## Rejected alternatives

- **`action_tensor_from_flat` takes `&self` and returns a `Result`.**
  `PpoPolicy` is a public trait, so both are breaking changes for an
  implementor, bought for a path with two callers that pass what the rollout
  buffer gathered. With `&self` the Gaussian head could check the exact
  width, and Decision 2 already checks the width that can actually be wrong.
- **`Agent::act` returns a `Result`.** The filed fix for the discrete decode.
  `act` is infallible in `rlevo-core` (ADR
  [0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md)), and Decision 1 has nothing to return an
  error for: the agent goes on.
- **A finiteness or range check in `discrete_action_from_row`.** A `NaN`
  cannot reach it, and an index out of range already panics in `from_index`,
  whose row in the panic contracts is the action type's own.
- **A `debug_assert!` on each value in the categorical
  `action_tensor_from_flat`.** One writer and one reader in the crate; a
  round-trip test through `sample`, the buffer representation and `evaluate`
  pins them to each other.
- **Dropping the second `logits.clone()` in the PPO categorical sampler** by
  sampling from the log-probabilities. A Burn tensor clone shares its
  storage, and the host read copies once either way, so there is nothing to
  save; and `argmax(log_softmax + g)` is not guaranteed to round as
  `argmax(logits + g)` does, so seeded PPO results could move.
- **Falling back from `as_slice().expect(..)` to a copying read.** Every
  site converts to the element type first, so the slice is of that type by
  construction.
- **Counting a non-finite log-probability at `act` as well**, to catch a
  network with `NaN` weights acting on a finite observation. Training
  already reports that as discarded rollouts (ADR 0113), an evaluation has
  no host value to test without a second read, and the six off-policy agents
  count observations only. One meaning for one counter across eight agents
  is worth more than the extra case.

## Consequences

- An agent built with a head whose width is not its action type's now
  panics at its first `act`. Nothing in the workspace, the probes or the
  templates was built that way.
- `rl/degenerate_action_selections` is reported by PPO and PPG. A consumer
  that asserts the exact set of `rl/` metrics adds one name.
- The count covers every `act` call, including an evaluation, so for an
  on-policy agent it is not bounded by `rl/dropped_observations`: an
  evaluation drops nothing.
- A network with `NaN` weights still answers a finite observation with
  action `0` or a `NaN` action, uncounted here. While training, the
  discarded rollouts report it.

## Out of scope

- The same width check for the six off-policy agents.
- A gradient-flow test for PPG's auxiliary value head, asked for alongside
  the categorical head's batch tests. It is a test of the auxiliary phase.
- `ContinuousAction::from_slice` being unchecked by contract, which ADR 0067
  already lists.

## Tests

Per agent: `act` counts a `NaN` observation in both modes, counts nothing
for a finite one, and returns the head's own answer; a head of another width
is refused by name. Per head: a batch of three rows agrees row by row with
the same rows alone, in the sampled index from one random stream and in the
log-probability and entropy; a uniform policy has entropy $\ln n$ and
log-probability $-\ln n$, and both are zero for one action; the
deterministic row is the argmax of the logits; the Gaussian log-probability
of a batch matches the density written out by hand with a different $\sigma$
on each component; and the buffer representation round-trips.

## References

- Issues #490, #506, #512, #473, #492, #480, #481, #472, #487, #514.
- ADR [0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md),
  Decision 4: detect and report at `act`; do not substitute.
- ADR [0113](0113-a-non-finite-rollout-step-is-dropped-and-ends-the-step-before-it.md):
  the ingestion side for the same two agents.
- ADR [0074](0074-panic-contract-table-is-mechanically-checked.md): the
  panic contract table Decision 2 adds a row to.
- ADR [0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md): `Agent::act` is infallible.
