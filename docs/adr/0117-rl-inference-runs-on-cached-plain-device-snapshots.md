---
project: rlevo
status: active
type: decision
date: 2026-12-25
tags: [adr, decision, rl, autodiff, performance, ppo, ppg, dqn, c51, qrdqn, ddpg, td3, sac]
---

# ADR 0117: RL inference runs on cached plain-device snapshots

## Status

**Accepted (2026-12-25).** Resolves issues #177, #420, #485, #486, #504,
#508 and #510. Extends Decisions 2 and 4 of ADR
[0093](0093-the-backend-is-a-runtime-device.md) from target networks to every
inference path across all eight RL agents. Supersedes nothing.

Public surface delta: adds one provided default method,
`PpgAuxValueHead::aux_value_and_logits`, on an existing public trait (additive,
non-breaking). No existing public item is removed or renamed.

## Context

### Every inference path except SAC still built an autodiff graph

ADR [0093](0093-the-backend-is-a-runtime-device.md) Decision 2 placed target
networks and `act_*_with` helpers on `plain_device = device.without_autodiff()`,
and Decision 4 pinned target networks with `params_are_plain`. However, the
default `Agent::act` and rollout paths of seven of the eight RL agents still
uploaded observations onto the autodiff `device` and called their training
`Slot` networks directly:

- **`PpoAgent` and `PpgAgent`** (#177, #508): `sample`, `greedy_env_row` /
  `act_greedy`, `value_of` (truncation and final rollout bootstraps), and
  `PpgAgent::compute_old_logits_flat` all ran on `self.device` (autodiff on)
  through the training `Slot`s, building and immediately discarding a gradient
  tape on every single environment step and every 1024-row auxiliary snapshot
  chunk.
- **`DqnAgent`, `C51Agent`, `QrDqnAgent`** (#420): `Agent::act` → `act_greedy`
  ran `self.policy().forward` on `self.device`, ignoring the plain-device
  `inference_net()` / `act_greedy_with()` path that only external callers
  could invoke. `C51Agent::act_greedy` also rebuilt and uploaded its atom
  support vector on every greedy step.
- **`DdpgAgent` and `Td3Agent`**: `Agent::act` → `select` ran
  `self.actor.get().forward` on `self.device`, while `SacAgent::select`
  already ran on its cached plain-device `actor_snapshot`.

### Redundant uploads, duplicate forwards, and hot-path allocations

Four related per-step and per-minibatch wastes sat on the same paths:

- `PpoAgent::sample` (#486) and `PpgAgent::sample` (#504) called `upload_one`
  twice for the same observation (once for the policy, once for the value
  network) and cloned the first batched tensor without reusing it.
- `PpgAgent::maybe_aux_phase` (#510) called `PpgAuxValueHead::aux_value` and
  `PpgAuxValueHead::logits` separately on every auxiliary minibatch, running
  `PpgCategoricalPolicyHead`'s two-layer trunk twice on identical input.
- `TanhGaussianPolicyHead::sample_with_logprob` (#177, #485) called
  `self.mean(obs)` and `self.clamped_log_std(batch)` twice per step (once to
  sample $z$, then again inside `log_prob_entropy`), materialized a repeated
  `(batch, action_dim)` `log_std` tensor instead of broadcasting `(1, action_dim)`,
  cloned `centered` and `std` unnecessarily, copied the full action batch to
  host in `action_row_from_tensor`, and drew `StandardNormal` as `f64` then
  narrowed to `f32`.
- `PpgAgent::compute_old_logits_flat` (#508) grew `out: Vec<f32>` from empty
  without preallocating `total_steps * num_actions` after reading `num_actions`
  from the first chunk.

### What was already resolved

- `PpgCategoricalPolicyHead::deterministic_env_row_inner` (#177 comment 2) was
  removed by ADR [0093](0093-the-backend-is-a-runtime-device.md):
  `deterministic_env_row` calls `PpgAuxValueHead::logits(self, obs)` directly
  because Burn 0.22 has no `AutodiffBackend` bound on `PpgAuxValueHead`.

## Decision

### 1. Every RL agent caches plain-device `.valid()` snapshots for inference

All eight RL agents now follow `SacAgent`'s cached-snapshot pattern:

| Agent | Cached plain-device state | Refreshed after | Serves |
|---|---|---|---|
| `DqnAgent` | `policy_snapshot: M` | `policy_net.step_with` in `learn_step` | `act_greedy`, double-Q action selection, `polyak_update`, `inference_net` |
| `C51Agent` | `policy_snapshot: M`, `support_plain: Tensor<1>` | `policy_net.step_with` in `learn_step` (`support_plain` immutable) | `act_greedy`, `polyak_update`, `inference_net`, `inference_support`, target projection |
| `QrDqnAgent` | `policy_snapshot: M` | `policy_net.step_with` in `learn_step` | `act_greedy`, `polyak_update`, `inference_net` |
| `DdpgAgent` | `actor_snapshot: Actor` | `actor.step_with` in `learn_step` | `select`, `polyak_update` (actor), `inference_net` |
| `Td3Agent` | `actor_snapshot: Actor` | `actor.step_with` in `learn_step` | `select`, `polyak_update` (actor), `inference_net` |
| `SacAgent` | `actor_snapshot: Actor` (pre-existing) | `actor.step_with` in `learn_step` | `select`, target action sampling |
| `PpoAgent` | `policy_snapshot: P`, `value_snapshot: V` | end of `update` (when `policy_healthy > 0` / `value_healthy > 0`) | `sample`, `greedy_env_row`, `value_of`, `inference_net` |
| `PpgAgent` | `policy_snapshot: P`, `value_snapshot: V` | end of `policy_phase_update` and `maybe_aux_phase` (when respective healthy counts $> 0$) | `sample`, `act_greedy`, `value_of`, `compute_old_logits_flat`, `inference_net` |

Snapshots are refreshed once per completed update rather than inside
`Slot::step_with` (so PPO/PPG's `update_epochs * num_minibatches` inner loop
pays one `.valid()` traversal per rollout instead of one per minibatch) and
never per `act()`. Every inference method still borrows its corresponding
`Slot` (`let _ = self.policy();` / `self.value()` / `self.actor.get()`) so the
documented `# Panics` contract on a poisoned `Slot` stays intact.

### 2. Single observation upload per rollout step

`PpoAgent::sample` and `PpgAgent::sample` call `upload_one::<O, BOR>(obs, &self.plain_device)`
once, pass a handle clone to `policy_snapshot.sample_with_logprob`, and move
the original tensor into `value_snapshot.forward`. `PpgAgent::act_greedy`
delegates to `act_greedy_env_row_with(&self.policy_snapshot, obs)` instead of
round-tripping an argmax index through a device tensor. `compute_old_logits_flat`
runs on `&self.plain_device` with `&self.policy_snapshot` and calls
`out.reserve_exact(total_steps * num_actions)` on the first chunk.

### 3. Fused auxiliary trunk pass on `PpgAuxValueHead`

`PpgAuxValueHead<BOR>` gains a provided default method:

```rust
fn aux_value_and_logits(&self, obs: Tensor<BOR>) -> (Tensor<1>, Tensor<2>) {
    (self.aux_value(obs.clone()), self.logits(obs))
}
```

`PpgCategoricalPolicyHead` overrides it to run `self.trunk(obs)` once and feed
both `aux_value_head` and `logits_head` from the shared hidden tensor.
`PpgAgent::maybe_aux_phase` calls `PpgAuxValueHead::aux_value_and_logits` and
drops its `obs_t.clone()`. Because the method has a default implementation,
external `PpgAuxValueHead` implementors remain source-compatible.

### 4. `TanhGaussianPolicyHead` hot-path cleanup

- `sample_with_logprob` computes `mean`, `clamped_log_std`, and `std` once and
  threads them into `log_prob_entropy_from_params` instead of calling
  `self.mean` and `self.clamped_log_std` a second time.
- `clamped_log_std` returns `(1, action_dim)` instead of materializing
  `(batch, action_dim)` via `repeat_dim(0, batch)`. Downstream ops broadcast
  `(1, action_dim)` over `(batch, action_dim)`, and `entropy` reduces the
  single row to `(1,)` before expanding to `(batch,)` only when `batch != 1`.
- `log_prob_entropy_from_params` drops the unused `.clone()` calls on
  `centered` and `std`.
- `action_row_from_tensor` slices `[row..row + 1, 0..action_dim]` (and
  `[row..row + 1, 0..1]` in both categorical heads) before reading to host.
- `sample_with_logprob` draws `StandardNormal` directly as `f32`
  (`Distribution<f32>`) via an iterator `.collect()`. Because `rand_distr`'s
  `f32` and `f64` Ziggurat samplers draw differently from `rng`, seeded
  continuous PPO trajectories change relative to pre-0117 runs while staying
  deterministic for a given seed.

### 5. Tests replace the type guarantee for inference snapshots

Extending ADR [0093](0093-the-backend-is-a-runtime-device.md) Decision 4:

- `PpoAgent` and `PpgAgent` gain unit tests asserting `params_are_plain` on
  both snapshots, `params_train` on both `Slot`s, exact weight parity with
  `valid()` after every update phase, `!obs.device().is_autodiff()` across
  every inference path, single `HostRow::write_host_row` per `sample`, and
  fused `aux_value_and_logits` dispatch in `maybe_aux_phase`.
- `DqnAgent`, `C51Agent`, `QrDqnAgent`, `DdpgAgent`, and `Td3Agent` extend
  their target-path tests to verify `params_are_plain` and post-update
  freshness on `policy_snapshot` / `actor_snapshot` (and plain-device
  `support_plain` on C51), plus plain-device assertions on `Agent::act`.

## Measured

Criterion medians on Flex (Apple M2 Pro, macOS, rustc 1.99.0, burn 0.22.1),
`main` (`9f0eb83c`) versus this branch:

| Benchmark | Before (`main`) | After | Change | Speedup |
|---|---:|---:|---:|---:|
| `ppo_rollout_and_update/128` | 11.156 ms | 4.884 ms | −56.5% | $2.28\times$ |
| `ppo_rollout_and_update/512` | 44.061 ms | 11.504 ms | −74.0% | $3.83\times$ |
| `ppo_gaussian_rollout_and_update/128` | 15.059 ms | 4.857 ms | −68.5% | $3.10\times$ |
| `ppo_gaussian_rollout_and_update/512` | 63.968 ms | 12.034 ms | −81.1% | $5.32\times$ |
| `ppg_rollout_and_update/128` | 12.670 ms | 6.130 ms | −51.8% | $2.07\times$ |
| `ppg_rollout_and_update/512` | 48.977 ms | 16.043 ms | −67.3% | $3.05\times$ |
| `dqn_act_single_obs_eval` | 15.876 µs | 3.222 µs | −79.3% | $4.93\times$ |
| `ddpg_act_single_obs_eval` | 23.573 µs | 7.419 µs | −70.9% | $3.18\times$ |
| `td3_act_single_obs_eval` | 23.500 µs | 7.485 µs | −70.8% | $3.14\times$ |

21 targeted mutations covering snapshot cloning, missed refreshes, autodiff
uploads, double uploads, unfused aux calls, missing entropy broadcast repeat,
and wrong row slices were all killed (21/21).

## Consequences

- All eight RL agents run rollout collection, greedy evaluation, bootstrap
  value queries, and PPG's $\pi_{\text{old}}$ snapshot pass with zero autodiff
  graph construction, yielding $2.1\times$–$5.3\times$ wall-clock speedups.
- Every future method that mutates an agent's policy, actor, or value weights
  outside `learn_step` / `update` (such as `set_actor` for ERL) must refresh
  the paired `*_snapshot` field alongside `Slot::new` / `step_with`.
- Seeded continuous PPO runs draw from `Distribution<f32>` for
  `StandardNormal`, changing their RNG stream relative to `v0.6.1`.

## Alternatives considered

- **Calling `.valid()` inside `act()` without caching.** Rejected: traverses
  every parameter wrapper on every environment step, whereas caching pays one
  traversal per optimizer update (or once per rollout in PPO/PPG) and zero
  during evaluation.
- **Caching the snapshot inside `Slot<M>` and refreshing in `Slot::step_with`.**
  Rejected: critics never run inference, and PPO/PPG step their slots
  `update_epochs * num_minibatches` times per update where nothing reads the
  snapshot between minibatches.
- **Keeping `StandardNormal` sampled as `f64 as f32`.** Rejected: `rand_distr`
  0.6 implements `Distribution<f32>` directly, and pre-1.0 alpha permits an
  RNG-stream change when closing #485 cleanly.

## References

- ADR [0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md): public
  items need an implementor and a consumer.
- ADR [0093](0093-the-backend-is-a-runtime-device.md): the backend is a runtime
  device (Burn 0.22).
- ADR [0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md):
  the unified `Agent` seam.
- Issues #177, #420, #485, #486, #504, #508, #510.
