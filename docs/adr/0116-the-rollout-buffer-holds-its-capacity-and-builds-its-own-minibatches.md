---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, ppo, ppg, rollout-buffer, aux-buffer, error-handling, gae]
---

# ADR 0116: The rollout buffer holds its capacity and builds its own minibatches

## Status

**Accepted (2026-12-19).** Resolves issues #494, #495, #496, #498 and #501,
and the parts of #497 named below. Supersedes nothing. It applies Decision 3
of ADR
[0115](0115-ppo-explained-variance-is-the-references-formula-summed-in-f64.md),
"a caller's error is an `Err`", to the two buffers PPO and PPG are built on.

No public item is added, removed or renamed, and no number an agent computes
changes: `RolloutBuffer`, `AuxRolloutBuffer` and `compute_gae` are private to
`rlevo-reinforcement-learning`.

## Context

### The capacity was a hint

`RolloutBuffer::new(capacity, action_dim)` panics unless `capacity`,
`action_dim` and their product are in `1..=MAX_BUFFER_CAPACITY`, because all
three reach `Vec::with_capacity` and an oversized request aborts the process.
The buffer then forgot the number. `push_step` appended without comparing, so
the columns could grow past the allocation the constructor had bounded, and
the type's documentation still called it fixed-capacity.

No agent reaches this. `PpoAgent` and `PpgAgent` train on the rollout and
clear it when it holds `num_steps` steps, and `num_steps` is the capacity.
The bound was true of the callers and not of the buffer.

### Gathering a minibatch was six calls, written twice

Each agent's update built a minibatch from the buffer's columns itself: a
loop over `buffer.obs()[i]`, a call to `gather_action_flat`, and four calls
to a free function `gather_f32`, one per column. The two updates held the
same code. Every one of those calls indexed with a caller's index
and panicked with a slice-index message when it was out of range, and none
said so in its documentation. Nothing checked that `finish` had run: the
advantages are empty until it has, and stale once a step is pushed after it.

### The auxiliary pool was a list of rollouts

`AuxRolloutBuffer` kept one `AuxRolloutSlice` per pushed rollout, a public
struct with two public fields. A step's pool index was resolved by `locate`,
a scan over the slices that ended in `panic!` for an index past the end.
`gather_minibatch` and `obs_at` called it once per index, and `len_steps`
summed the slices on every call. The agent copied the rollout's observations
and returns into two new vectors to hand them over, and `clear` dropped every
slice's allocation.

### Explicit assertions on arguments

`push_step` asserted the action row's width, `compute_gae` asserted three
lengths, `push_slice` asserted one, and `truncate_last_step` asserted that
the last step was `Running`. ADR 0115 decided for the loss functions that
such a condition is reported and not asserted.

### What was checked and found sound

- The backend parameter the buffers were filed as carrying went with Burn
  0.22 (ADR
  [0093](0093-the-backend-is-a-runtime-device.md)).
- `compute_gae` on an empty rollout returns two empty vectors. Its loop does
  not run, so the `n - 1` in its body is never evaluated.
- The rank relation between an observation and the tensor built from it is a
  build-time assertion in `upload_rows` (ADR
  [0101](0101-observation-carries-no-rank.md)).

## Decision

### 1. A caller's error is an `Err`, in both buffers

`RolloutError` is one enum for the two buffers' own conditions:

| Variant | Returned by | When |
|---------|-------------|------|
| `Full { capacity }` | `RolloutBuffer::push_step` | the buffer already holds its capacity |
| `ActionWidth { got, expected }` | `RolloutBuffer::push_step` | the action row is not `action_dim` wide |
| `NotFinished { steps, advantages }` | `RolloutBuffer::minibatch` | `finish` has not run since the last push or truncation |
| `IndexOutOfRange { index, len }` | `RolloutBuffer::minibatch`, `AuxRolloutBuffer::gather_minibatch` | an index names no stored step; the first such index is reported |
| `NoOpenStep` | `RolloutBuffer::truncate_last_step` | the buffer is empty or its last step already ended |

`compute_gae` and `AuxRolloutBuffer::push_slice` return the `LengthMismatch`
of ADR 0115 itself, which names the two columns and gives both lengths.

`truncate_last_step` discards the advantages and returns of an earlier
`finish`, since it changes what they are computed from without changing
their number. A push after `finish` is caught by the count. Either way a
minibatch cannot be built from results that no longer describe the stored
steps.

A call that returns an error has changed nothing: each check runs before the
first write.

The callers are the two agents, under `Agent::on_transition`, which returns
nothing (ADR
[0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md)).
Each states why the call cannot fail there with an `expect` that names the
invariant: the rollout is cleared at `num_steps`; a sampled row is
`action_dim` wide; the update runs on a finished rollout over indices its
buffer drew; a continuation observation is kept only while the last step is
`Running`. `RolloutBuffer::finish` does the same for `compute_gae`, whose
columns it pushed together. No public call path reaches one.

`RolloutBuffer::new` still panics. It is a guarded constructor in the panic
contracts table, and that row is unchanged.

### 2. The rollout buffer keeps its capacity and refuses a step past it

The buffer stores `capacity` and `push_step` compares before it writes. The
allocation bound the constructor checks now holds for the life of the buffer.

### 3. The rollout buffer builds a minibatch in one call

`RolloutBuffer::minibatch(indices, device)` returns a `Minibatch`: the
observation tensor, the action rows on the host, and one tensor each for the
stored log-probabilities, values, returns and advantages. Row `k` of every
field is step `indices[k]`. It checks once that the rollout is finished and
that every index is in range, and nothing after that check can index out of
range. `gather_f32` and `gather_action_flat` are removed, and both agents'
updates call the one method. The fields are named, so a caller cannot take
one column for another.

The action rows stay on the host because the policy lays out its own action
tensor from them, an integer index for a categorical head and a float matrix
for a Gaussian one.

### 4. The auxiliary pool is two flat columns

`AuxRolloutBuffer` holds `obs: Vec<O>`, `returns: Vec<f32>` and a count of
rollouts. `push_slice` takes two slices and appends them. A step's pool index
is its position, so `locate` and `AuxRolloutSlice` are removed, `len_steps`
is a length, and `obs_at` is replaced by `obs()`, the whole column, which the
agent reads in chunks for the old-policy logits. `clear` keeps both
allocations, which the next `n_iteration` rollouts refill to the same size.

A rollout of no steps still counts as one rollout towards `n_iteration`, as
it did.

### 5. Small changes

- `indices_shuffled` is `#[must_use]` on both buffers.
- The rollout module no longer says it follows a pattern of the C51 replay
  buffer; no such pattern is written down there.
- The auxiliary module no longer describes `snapshot_into_aux_buffer` as a
  public seam; it is a private method of the agent.

## Declined

- **A caller-owned vector for the epoch's indices.** One vector of
  `num_steps` indices is allocated per update epoch, beside
  `num_minibatches` forward and backward passes over the same steps. Reusing
  it means either a field on the agent that is borrowed across the optimiser
  step, or a take-and-put-back at each epoch.
- **Writing GAE's results into the buffer's existing vectors.** `finish`
  replaces two vectors of `num_steps` floats once per rollout.
- **A named pair for `compute_gae`'s result.** Its one caller outside the
  tests is `finish`, six lines below it, and a test now fails if `finish`
  stores either result in the other's column.
- **A bound on the auxiliary pool.** It grows by one rollout per policy
  phase and is cleared by the auxiliary phase every `n_iteration` of them.
  The size is a product of two validated config values.
- **`proptest` in this crate.** ADR
  [0036](0036-adopt-proptest-for-property-tests.md) limits it to
  `rlevo-evolution`. The boundary cases of GAE are exact and are tested by
  value.

## Consequences

- An agent that broke one of the four invariants would stop with a message
  that names the invariant and carries the error's numbers, where it stopped
  with a slice-index message or, for a rollout past its capacity, did not
  stop.
- Between auxiliary phases a PPG agent keeps the pool's allocation,
  `n_iteration * num_steps` observations and returns, where it freed it.
- The two agents' updates no longer hold a copy of the same gathering code.

## Tests

- GAE at its boundaries, by value: $\gamma = 0$ gives $r - V$ whatever
  $\lambda$, the bootstrap and the episode ends say; $\lambda = 0$ gives the
  one-step residual; $\gamma = \lambda = 1$ gives the Monte-Carlo return, cut
  at a termination; an empty rollout gives two empty results.
- Each error by value and by message, and that the refused call stored
  nothing.
- A minibatch over a rollout whose every stored number is distinct across
  steps and columns, at indices out of order with a repeat, for both buffers;
  the auxiliary one across a rollout boundary.
- The epoch order: a permutation for each seed, the same for the same seed,
  different between seeds.

Checked once and not kept as a test: a seeded PPO run and a seeded PPG run of
3000 steps on `CartPole`, on the Flex backend, for two seeds, give the same
episode returns bit for bit before and after the change.
