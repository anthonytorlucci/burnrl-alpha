# rlevo-reinforcement-learning

![Alt Text](https://raw.githubusercontent.com/anthonytorlucci/rlevo/main/rlevo-logo.png)

Deep reinforcement learning algorithms for the `rlevo` workspace.

This crate ports the [CleanRL](https://github.com/vwxyzjn/cleanrl) algorithm set into Rust using the [Burn](https://burn.dev) deep learning framework. The design follows CleanRL's *single-file-per-algorithm* pedagogical model: each algorithm lives under `src/algorithms/<algo>/`. That being said, `rlevo` embraces the DRY (do not repeat yourself) paradigm and abstracts concepts wherever possible: every agent implements `rlevo_core::agent::Agent`, so one loop drives all eight.

All algorithms operate over the `rlevo-core` environment and agent abstractions. An agent takes the Burn `Device` you build and trains on its autodiff form, so the same code runs on `flex` (CPU, bit-deterministic) and `wgpu` (GPU, within `1e-5` relative tolerance). This crate selects neither: through the `rlevo` umbrella, the `flex` (default) or `wgpu` feature does, and depending on this crate directly you add `burn` with a backend feature yourself (this crate turns on Burn's `optim`, which brings `autodiff`).

### Training an agent

A driver steps an agent through `Agent`: `act` for each step, `on_transition` to show it what happened, `on_episode_end` when an episode ends, and `set_training` to switch exploration and learning on or off. The harness has two drivers. `rlevo::harness::evaluator::train(&mut env, &mut agent, steps, max_steps, &mut rng)` trains an agent you keep, and returns the episodes it completed. `Evaluator::run_suite` with `EvaluatorConfig::train_steps` set trains a fresh agent per trial, then evaluates it. The six off-policy agents also keep `remember` and `learn_step` public, for a caller that paces learning itself. Each agent reports its counters through `emit_metrics`, which `run_suite` records in the trial's report under `rl/`: `rl/env_steps`, `rl/skipped_updates` and the agent's update count (`rl/gradient_updates`, `rl/critic_updates` or `rl/iterations`), `rl/dropped_transitions` and `rl/dropped_observations`, the steps it refused to learn from for a non-finite reward or observation, `rl/degenerate_action_selections`, the actions it chose from a non-finite observation, and, for PPO and PPG, `rl/discarded_rollouts`.

---

## Implemented Algorithms

### Deep Q-Network (DQN)

**Module:** `algorithms::dqn`

Mnih et al.'s seminal value-based algorithm. A policy Q-network maps observations to per-action Q-values; actions are selected by \[\epsilon\]-greedy exploration; targets are bootstrapped from a periodically-synced frozen copy (target network). Supports both vanilla DQN (max-Q targets) and Double-DQN (action selected by online network, evaluated by target).

Key components:

| File | Purpose |
|------|---------|
| `dqn_config.rs` | `DqnTrainingConfig` |
| `dqn_model.rs` | `DqnModel` Burn `Module` trait, shared with C51 and QR-DQN at output rank 3; the default networks `MlpQNetwork` and `MlpDistributionalQ` |
| `dqn_agent.rs` | `DqnAgent` — `act` / `remember` / `learn_step` |
| `exploration.rs` | `EpsilonGreedy` schedule (shared with C51, QR-DQN) |

Default hyperparameters match the Nature DQN paper:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `batch_size` | 32 | Nature DQN |
| `gamma` ($\gamma$) | 0.99 | Nature DQN |
| `target_update` | `TargetUpdate::polyak(0.005, 1)` | CleanRL |
| `learning_rate` | 0.001 | CleanRL |
| `epsilon_start` | 1.0 | Nature DQN |
| `epsilon_end` | 0.01 | CleanRL |
| `replay_buffer_capacity` | 10 000 | CleanRL |
| `learning_starts` | 1 000 | CleanRL |
| `train_frequency` | 4 | Nature DQN |

**References**

- V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, S. Petersen, C. Beattie, A. Sadik, I. Antonoglou, H. King, D. Kumaran, D. Wierstra, S. Legg, and D. Hassabis, "Human-level control through deep reinforcement learning," Nature, vol. 518, pp. 529–533, Feb. 2015, doi: 10.1038/nature14236. https://www.nature.com/articles/nature14236
- H. van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," arXiv preprint arXiv:1509.06461, Sep. 2015. [arXiv](https://arxiv.org/abs/1509.06461)
- CleanRL DQN implementation — https://docs.cleanrl.dev/rl-algorithms/dqn/

---

### Categorical DQN (C51)

**Module:** `algorithms::c51`

Bellemare, Dabney & Munos's distributional extension of DQN. Instead of predicting a scalar Q-value, the network outputs a probability distribution over a fixed set of N atoms spanning `[v_min, v_max]`. Bootstrap targets are computed by projecting the Bellman-shifted distribution back onto the support (Cramer projection); the loss is categorical cross-entropy.

Key components:

| File | Purpose |
|------|---------|
| `c51_config.rs` | `C51TrainingConfig` |
| `c51_agent.rs` | `C51Agent` — `act` / `remember` / `learn_step` |
| `projection.rs` | `project_distribution` — Bellman projection onto atom support |
| `loss.rs` | `categorical_cross_entropy_per_sample` loss |

Distributional-specific hyperparameters:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `num_atoms` | 51 | Bellemare et al. (2017) — gives the algorithm its name |
| `support` | `Bounds::new(-10.0, 10.0)` | Bellemare et al. (2017) |

All standard DQN hyperparameters are inherited unchanged.

**References**

- M. G. Bellemare, W. Dabney, and R. Munos, "A distributional perspective on reinforcement learning," arXiv preprint arXiv:1707.06887, Jul. 2017. [arXiv](https://arxiv.org/abs/1707.06887)
- CleanRL C51 implementation — https://docs.cleanrl.dev/rl-algorithms/c51/

---

### Quantile Regression DQN (QR-DQN)

**Module:** `algorithms::qrdqn`

Dabney et al.'s distributional algorithm that replaces C51's fixed atom support with implicit quantile targets. The network outputs N quantile values \[\theta_i(s, a)\] for midpoints \[\tau_i = (i + 0.5) / N\]. No `[v_min, v_max]` range is required — the distribution is unconstrained. The loss is the quantile Huber loss (asymmetric Huber weighted by \[\left | \tau_i $-$ $\mathbb{1}$[u < 0] \right |\]).

Key components:

| File | Purpose |
|------|---------|
| `qrdqn_config.rs` | `QrDqnTrainingConfig` |
| `qrdqn_agent.rs` | `QrDqnAgent` — `act` / `remember` / `learn_step` |
| `quantile_loss.rs` | `quantile_huber_loss_per_sample` |

Distributional-specific hyperparameters:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `num_quantiles` | 200 | Dabney et al. (2018) |
| `kappa` (Huber threshold) | 1.0 | Dabney et al. (2018) |

`kappa` must be **finite and strictly positive**: Eq. (10) divides by $\kappa$, so
`validate()` rejects `0.0`, negatives, `NaN` and $\pm\infty$. There is no upper bound; the
Huber loss selects a branch per element, so a $\kappa$ large enough that $0.5\kappa^2$
overflows `f32` no longer returns `NaN`, though it is not a useful setting. An
invalid $\kappa$ does not corrupt weights: `FiniteLossGuard` skips the update, so
training stalls silently instead. The paper's $\kappa$ = 0
variant (QR-DQN-0) is the *unsmoothed* Eq. (8) quantile loss, a separate
formula that is not implemented here; it is not reachable by setting
`kappa = 0.0`.

**References**

- W. Dabney, M. Rowland, M. G. Bellemare, and R. Munos, "Distributional reinforcement learning with quantile regression," in Proc. Thirty-Second AAAI Conf. Artif. Intell., vol. 32, no. 1, Feb. 2018, doi: 10.1609/aaai.v32i1.11791. [arXiv](https://arxiv.org/abs/1710.10044)
- CleanRL QR-DQN implementation — https://docs.cleanrl.dev/rl-algorithms/c51/#qr-dqnpy

---

### Proximal Policy Optimization (PPO)

**Module:** `algorithms::ppo`

Schulman et al.'s on-policy policy-gradient algorithm with a clipped surrogate objective. Supports both discrete and continuous action spaces through two built-in policy heads: `CategoricalPolicyHead` (softmax over logits) and `TanhGaussianPolicyHead` (state-independent `log_std` with $\text{scale} \cdot \tanh(z)$ squashing). The rollout buffer computes GAE advantages; the update step runs `update_epochs` passes over the shuffled rollout in minibatches of `minibatch_size()` transitions (rollout length divided by the `num_minibatches` count), with an optional early-stop on `approx_kl`. Implementation details follow Huang et al. 2022.

Key components:

| File | Purpose |
|------|---------|
| `ppo_config.rs` | `PpoTrainingConfig` + `annealed_learning_rate` |
| `ppo_policy.rs` | `PpoPolicy` trait with associated `ActionTensor` type |
| `ppo_value.rs` | `PpoValue` trait; the default network `MlpValue` |
| `policies/categorical.rs` | `CategoricalPolicyHead` (discrete) |
| `policies/gaussian.rs` | `TanhGaussianPolicyHead` (continuous) |
| `rollout.rs` | `RolloutBuffer` + free `compute_gae` |
| `losses.rs` | `clipped_surrogate_loss`, `clipped_value_loss`, `approx_kl`, `clip_fraction` |
| `ppo_agent.rs` | `PpoAgent` and its `Agent` impls, one per shipped head: it collects a rollout from `on_transition` and updates when the rollout is full |

Default hyperparameters follow CleanRL's `ppo.py`:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `num_steps` (rollout horizon) | 128 | CleanRL |
| `num_minibatches` | 4 | CleanRL |
| `update_epochs` | 4 | CleanRL |
| `learning_rate` | 2.5e-4 | CleanRL |
| `anneal_lr` | true | Huang et al. #4 |
| `gamma` ($\gamma$) | 0.99 | CleanRL |
| `gae_lambda` ($\lambda$) | 0.95 | Schulman et al. (2017) |
| `clip_coef` ($\epsilon$) | 0.2 | Schulman et al. (2017) |
| `clip_value_loss` | true | Huang et al. #9 |
| `entropy_coef` | 0.01 | CleanRL |
| `value_coef` | 0.5 | CleanRL |
| `clip_grad` | `None` (no clipping) | — |
| Adam `epsilon` | 1e-5 | Huang et al. #3 |

`num_envs` is currently fixed at `1`; vectorised rollout is deferred.

The continuous head's `log_std` initialisation and action scale (`log_std_init`,
`action_scale`, plus the `log_std: Bounds` clamp range) are **not**
training-config fields — they live on `TanhGaussianPolicyHeadConfig`, the config
consumed to build the head and where the $\text{scale} \cdot \tanh(z)$ squash is applied
(ADR 0049). Build the head with `try_init`, which validates the config first;
there is deliberately no infallible `init`, since that would reopen the same
bypass — a config with a zero-width `log_std` range (`lo == hi`) reaching a
built head.

`clip_grad` is the only gradient-clipping knob and is **off by default**. Burn's
`GradientClippingConfig::Norm` clips per tensor, not across the global flattened
parameter vector, so setting it does not reproduce Huang et al. #10
(global-norm clipping). True global-norm clipping — reducing over the whole
flattened parameter vector rather than per-tensor — isn't implemented because
Burn's optimizer hook has no built-in reduction across `GradientsParams`
before `step_with`; it would need a manual accumulation pass, which is an
open design question rather than a settled plan.

**References**

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347 [cs.LG], Jul. 2017. [arXiv](https://arxiv.org/abs/1707.06347)
- S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang, "The 37 implementation details of proximal policy optimization", 25 Mar 2022. [Online](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- J. Schulman, P. Moritz, S. Levine, M. I. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," in Proc. Int. Conf. Learn. Represent. (ICLR), San Juan, Puerto Rico, May 2016. [arXiv](https://arxiv.org/abs/1506.02438)
- CleanRL PPO implementation — https://docs.cleanrl.dev/rl-algorithms/ppo/

---

### Phasic Policy Gradient (PPG)

**Module:** `algorithms::ppg`

Cobbe et al.'s on-policy algorithm that interleaves a standard PPO policy phase with a periodic auxiliary phase that retrains the value function plus an auxiliary value head on the policy network, distilling the pre-aux-phase policy via a KL penalty. Currently ships a discrete-only `PpgCategoricalPolicyHead`; continuous support is deferred. CartPole parity with PPO is the v1 target — Procgen-scale gains require vectorised envs and CNN encoders.

Key components:

| File | Purpose |
|------|---------|
| `ppg_config.rs` | `PpgConfig` (wraps `PpoTrainingConfig`) |
| `ppg_policy.rs` | `PpgAuxValueHead` trait — `aux_value` head + raw `logits` for the distillation KL |
| `policies/categorical.rs` | `PpgCategoricalPolicyHead` (currently discrete-only) |
| `aux_buffer.rs` | `AuxRolloutBuffer` accumulating rollouts between auxiliary phases |
| `losses.rs` | `policy_kl_categorical` — behavioural-cloning / KL distillation loss (the value losses are PPO's) |
| `ppg_agent.rs` | `PpgAgent` — policy-phase + auxiliary-phase updates |

The PPG-specific hyperparameters layer on top of PPO's defaults:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `n_iteration` (policy phases per aux phase) | 32 | CleanRL |
| `e_aux` (aux epochs) | 6 | CleanRL |
| `beta_clone` (KL distillation coefficient) | 1.0 | CleanRL |
| `aux_batch_size` | 256 | CleanRL |

**References**

- K. W. Cobbe, J. Hilton, O. Klimov, and J. Schulman, "Phasic policy gradient," in Proc. 38th Int. Conf. Mach. Learn., PMLR, vol. 139, pp. 2020–2027, Jul. 2021. [arXiv 2020](https://arxiv.org/abs/2009.04416)
- CleanRL PPG implementation — https://docs.cleanrl.dev/rl-algorithms/ppg/

---

### Deep Deterministic Policy Gradient (DDPG)

**Module:** `algorithms::ddpg`

Lillicrap et al.'s off-policy actor-critic for continuous action spaces. Pairs a deterministic actor with a Q-critic, each with a Polyak-averaged target copy. Learns off a uniform replay buffer. The original paper explores via Ornstein-Uhlenbeck process noise; this crate instead follows CleanRL's `ddpg_continuous_action.py` reference implementation, which substitutes Gaussian noise on the actor output.

Key components:

| File | Purpose |
|------|---------|
| `ddpg_config.rs` | `DdpgTrainingConfig` |
| `ddpg_model.rs` | `DeterministicPolicy` actor trait + `ContinuousQ` critic trait; the default networks `MlpActor` and `MlpCritic` |
| `exploration.rs` | `GaussianNoise` (shared with TD3) |
| `ddpg_agent.rs` | `DdpgAgent` — `act` / `remember` / `learn_step` |

Default hyperparameters follow CleanRL:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `replay_buffer_capacity` | 1 000 000 | CleanRL |
| `batch_size` | 256 | CleanRL |
| `learning_starts` | 25 000 | CleanRL |
| `actor_lr` | 3e-4 | CleanRL |
| `critic_lr` | 3e-4 | CleanRL |
| `gamma` ($\gamma$) | 0.99 | CleanRL |
| `target_update` | `TargetUpdate::polyak(0.005, 2)` | CleanRL |
| `exploration_noise` ($\sigma$) | 0.1 | CleanRL |
| `policy_frequency` | 2 | CleanRL |

**References**

- T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, Sep. 2015. [arXiv](https://arxiv.org/abs/1509.02971)
- CleanRL DDPG implementation — https://docs.cleanrl.dev/rl-algorithms/ddpg/

---

### Twin Delayed DDPG (TD3)

**Module:** `algorithms::td3`

Fujimoto et al.'s three-delta refinement of DDPG that addresses deterministic-policy Q-overestimation: a `min`-of-twin-critics bootstrap target, Gaussian target-policy smoothing, and delayed actor + Polyak updates every `policy_frequency`-th critic step. Reuses DDPG's `GaussianNoise`, `DeterministicPolicy`, and `ContinuousQ` trait surfaces unchanged. CleanRL's `td3_continuous_action.py` is the reference.

Key components:

| File | Purpose |
|------|---------|
| `td3_config.rs` | `Td3TrainingConfig` |
| `td3_model.rs` | Re-exports `DeterministicPolicy` + `ContinuousQ` from `ddpg::ddpg_model` |
| `target_smoothing.rs` | `smoothed_target_action` — clipped Gaussian noise on target actor |
| `td3_agent.rs` | `Td3Agent` — twin critics + delayed actor update |

TD3 inherits DDPG's defaults and adds target-smoothing parameters:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `policy_noise` (target $\sigma$) | 0.2 | Fujimoto et al. (2018) |
| `noise_clip` (target $\sigma$ clip) | 0.5 | Fujimoto et al. (2018) |
| `policy_frequency` (delayed actor) | 2 | Fujimoto et al. (2018) |

**References**

- S. Fujimoto, H. van Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," arXiv preprint arXiv:1802.09477, 2018. [arXiv](https://arxiv.org/abs/1802.09477)
- CleanRL TD3 implementation — https://docs.cleanrl.dev/rl-algorithms/td3/

---

### Soft Actor-Critic (SAC)

**Module:** `algorithms::sac`

Haarnoja et al.'s off-policy max-entropy algorithm for continuous action spaces. Pairs a squashed-Gaussian stochastic actor with two critics (each with a Polyak-averaged target), a scalar learnable temperature $\alpha$, and a uniform replay buffer. The Bellman target includes the entropy term \(-\alpha  \log \pi \left ( a' \mid s' \right )\); the actor is trained via reparameterization; \(\alpha\) is auto-tuned toward the heuristic target entropy \(-\left | A \right |\) by default. CleanRL's `sac_continuous_action.py` is the reference.

Key components:

| File | Purpose |
|------|---------|
| `sac_config.rs` | `SacTrainingConfig` |
| `sac_model.rs` | `SquashedGaussianPolicy` actor trait + `SampleOutput`; re-exports the `ContinuousQ` critic trait (SAC uses twin critics) |
| `sac_policy.rs` | `SquashedGaussianPolicyHead` stochastic actor |
| `sac_alpha.rs` | `LogAlpha` — learnable log-temperature with auto-tuning toward `target_entropy` |
| `sac_agent.rs` | `SacAgent` — twin-critic updates + entropy-regularised actor loss |

Default hyperparameters follow CleanRL:

| Hyperparameter | Default | Source |
|----------------|---------|--------|
| `replay_buffer_capacity` | 1 000 000 | CleanRL |
| `batch_size` | 256 | CleanRL |
| `learning_starts` | 5 000 | CleanRL |
| `actor_lr` | 3e-4 | CleanRL |
| `critic_lr` | 1e-3 | CleanRL |
| `alpha_lr` | 1e-3 | CleanRL |
| `gamma` \(\gamma\) | 0.99 | CleanRL |
| `target_update` | `TargetUpdate::polyak(0.005, 1)` | CleanRL |
| `autotune` (\(\alpha\) auto-tune) | true | Haarnoja et al. (2018b) |
| `initial_alpha` | 1.0 | CleanRL |
| `target_entropy` | \(-\left | A \right |\) heuristic | Haarnoja et al. (2018b) |
| `policy_frequency` | 2 | CleanRL |

The squashed-Gaussian head's $\log \sigma$ clamp range (`log_std: Bounds::new(-5.0,
2.0)`, CleanRL) is **not** a training-config field — it lives on
`SquashedGaussianPolicyHeadConfig`, the config consumed to build the head and
where the clamp is applied. Build the head with `try_init`, which validates the
config first; there is deliberately no infallible `init`, since that would
reopen the same bypass — a config with a zero-width `log_std` range
(`lo == hi`) reaching a built head.

**References**

- T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor," arXiv preprint arXiv:1801.01290, Jan. 2018. [arXiv](https://arxiv.org/abs/1801.01290)
- T. Haarnoja, A. Zhou, K. Hartikainen, G. Tucker, S. Ha, J. Tan, V. Kumar, H. Zhu, A. Gupta, P. Abbeel, and S. Levine, "Soft actor-critic algorithms and applications," arXiv preprint arXiv:1812.05905, Dec. 2018. [arXiv](https://arxiv.org/abs/1812.05905)
- CleanRL SAC implementation — https://docs.cleanrl.dev/rl-algorithms/sac/

---

## Planned / Deferred Algorithms

The following algorithms are planned but not implemented; this crate has no code for them yet.

| Algorithm | Family | Action space | Status |
|-----------|--------|-------------|--------|
| Rainbow | Distributional value | Discrete | Not implemented |
| RND | Exploration | Discrete | Not implemented |
| QDagger | Distillation | Discrete | Not implemented |

---

## Shared Infrastructure

The agents share their parts: a network-ownership slot, the exploration schedules, the Bellman-target and Polyak helpers, the replay buffers, PPO's rollout buffer and the loss kernels. All of them are crate-private (ADR 0095). An algorithm author builds on an agent, its config and the network traits; a part can be made public later, when an author needs it, without breaking anyone.

### Network ownership

Every agent holds its trainable networks in a slot. Burn's `Optimizer::step` consumes the module by value, so a network has to leave the agent to be updated. The slot keeps it out for the `step` call and nothing else: the forward pass, the loss, `backward` and `GradientsParams::from_grads` all run on a borrow, and only the step moves the module. A panic in any of the borrowed work leaves the agent usable. A panic inside `Optimizer::step` itself loses the network, and the agent is then *poisoned*: its methods panic, and it must be rebuilt from a fresh network.

### Target networks (`target`)

`TargetUpdate` is the one target-network rule every off-policy agent's config carries: a cadence in gradient updates and a Polyak coefficient, a hard copy being $\tau = 1$ (ADRs 0058, 0059). A target is always cloned from its network, so the `PolyakError` an agent's `learn_step` can return names a parameter only a hand-built target could lack (ADR 0057).

### Experience Replay (`replay`)

The off-policy agents store transitions in a uniform FIFO buffer by default. The value-based three (DQN, C51, QR-DQN) can instead use Schaul et al.'s proportional prioritized replay, chosen by `PrioritizedReplaySettings` on their config: Schaul's $\alpha$/$\epsilon$ plus the $\beta$ importance-sampling schedule. The buffers themselves are crate-private.

PER is enabled through the agent config, not by hand-constructing a buffer:

```rust
use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
use rlevo_reinforcement_learning::replay::PrioritizedReplaySettings;

// Uniform replay is the default; opt into PER with Schaul's proportional
// defaults (α = 0.6, β: 0.4 → 1.0).
let cfg = DqnTrainingConfig {
    replay_buffer_capacity: 100_000,
    prioritized_replay: Some(PrioritizedReplaySettings::default()),
    ..Default::default()
};

assert!(cfg.prioritized_replay.is_some());
```

Prioritized Experience Replay follows the algorithm of Schaul et al.:

> T. Schaul, J. Quan, I. Antonoglou, and D. Silver, "Prioritized experience replay," in Proc. Int. Conf. Learn. Represent. (ICLR), 2016. [arXiv:1511.05952](https://arxiv.org/abs/1511.05952)

---

## Configuration Pattern

Every algorithm follows the same config pattern:

```rust
// Default config (CleanRL reference values)
let cfg = DqnTrainingConfig::default();

// Struct-update syntax for custom overrides (ADR 0055)
let cfg = DqnTrainingConfig {
    learning_rate: 0.0005,
    batch_size: 64,
    double_q: true,
    ..Default::default()
};
```

The agent's constructor validates the config and returns
`Result<_, ConfigError>`; call `cfg.validate()` to check it earlier.

All config structs (training configs, network and policy-head configs, and `PrioritizedReplaySettings`) as well as `TargetUpdate` derive `Clone + Debug + Serialize + Deserialize`. Validated newtypes (`TargetUpdate`, `Bounds`) enforce their invariants on `Deserialize`, while range and cross-field config invariants remain enforced by `Validate::validate`.

---

## Reproducibility

- Every stochastic entry point (`act`, `learn_step`, `sample`) takes an explicit `rng` — no thread-locals or module-owned RNG.
- `flex` backend is bit-deterministic; `wgpu` is within `1e-5` relative tolerance.
- Unit tests that assert exact equality run on `flex`.

---

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT License](../../LICENSE-MIT) at your option.
