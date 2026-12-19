# PPO (Proximal Policy Optimization)

On-policy policy-gradient algorithm with a clipped surrogate objective. Handles
both discrete and continuous action spaces through two built-in policy heads:

- `CategoricalPolicyHead` — discrete, softmax over logits.
- `TanhGaussianPolicyHead` — continuous, state-independent `log_std` with
  $\text{scale} \cdot \tanh(z)$ squashing applied at the env boundary.

Reference: [CleanRL PPO](https://docs.cleanrl.dev/rl-algorithms/ppo/);
implementation details follow
[Huang et al. 2022, *The 37 Implementation Details of PPO*](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).

## Quick start

Discrete env (CartPole), trained and recorded to a Rerun `.rrd` archive with
per-update loss/KL/entropy curves and 2-D evaluation playback:

```bash
cargo run -p rlevo-examples --release --features rerun --example rerun_ppo_cartpole
```

Continuous env (Pendulum), against a random baseline, beside DDPG, TD3 and
SAC:

```bash
cargo bench -p rlevo --bench pendulum_rl -- --test
```

## 37 details — coverage in v1

**Implemented** (roughly half of Huang et al.'s 37, covering the correctness-
critical subset):

| # | Detail | Where |
|---|---|---|
| 3 | Adam epsilon = 1e-5 | `ppo_config::PpoTrainingConfig::default` |
| 4 | Linear LR annealing | `ppo_config::annealed_learning_rate` |
| 5 | GAE advantages | `rollout::compute_gae` |
| 6 | Batch-level advantage normalization | `losses::normalize_advantages` |
| 7 | Clipped surrogate objective | `losses::clipped_surrogate_loss` |
| 8 | Clipped value loss | `losses::clipped_value_loss` |
| 9 | Entropy bonus | `ppo_agent::PpoAgent::update` |
| 12 | Separate policy / value networks | `PpoAgent` fields |
| — | Early stop on target_kl | `PpoAgent::update` (threshold $1.5 \cdot \text{target\_kl}$) |
| — | Gaussian log-prob summed across action dims | `gaussian::log_prob_entropy` |
| — | Terminated / truncated stored distinctly | `rollout::RolloutBuffer` |

**Deferred** (documented gaps, not bugs):

- #1 Vectorised architecture — sequential `num_envs = 1` in v1; vec-envs are
  a follow-up.
- #10 Global gradient-norm clipping — **not implemented**.
  `PpoTrainingConfig::clip_grad` is `None` by default (no clipping at all), and
  when set, Burn's `GradientClippingConfig::Norm` rescales each parameter
  tensor against its *own* L2 norm. Detail #10 requires rescaling against the
  norm of the entire flattened parameter vector, which Burn's optimizer hook
  cannot express. Whether to build true global-norm clipping — a manual
  reduction across every parameter's gradient before the optimizer step — is
  an open, undecided design question.
- #11 Vectorised reset handling — N/A while sequential.
- Running observation normalization / returns-based reward scaling — a
  follow-up. Pendulum reward targets note the expected gap.
- #14–37 Continuous- and Atari-specific details — covered as the relevant
  envs/wrappers land.
- Truncation bootstrap bias: when an episode ends via `Truncated` mid-rollout,
  the GAE currently zeros the bootstrap (matching CleanRL). Strict correctness
  would bootstrap from `V(s_continuation)`, which isn't available post-reset.
  See `rollout::compute_gae`'s doc-comment.

## Module layout

| File | Role |
|---|---|
| `ppo_config.rs` | `PpoTrainingConfig` + `annealed_learning_rate`. |
| `ppo_policy.rs` | `PpoPolicy` trait with associated `ActionTensor` type. |
| `ppo_value.rs` | `PpoValue` trait. |
| `policies/categorical.rs` | `CategoricalPolicyHead` built-in. |
| `policies/gaussian.rs` | `TanhGaussianPolicyHead` built-in. |
| `rollout.rs` | `RolloutBuffer` + free `compute_gae`. |
| `losses.rs` | Stateless loss / diagnostic functions. |
| `ppo_agent.rs` | `PpoAgent` and its `Agent` impls, one per shipped head. |

The trait surface is deliberately scoped to this module rather than promoted
to a crate-level "stochastic policy" abstraction: each algorithm in
`rlevo-reinforcement-learning` currently owns its model trait (`DqnModel`, ...).
Cross-algorithm refactoring waits until SAC/PPG drive a concrete second
consumer.
