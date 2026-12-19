---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, ppo, ppg, diagnostics, explained-variance, numerical-stability, parity]
---

# ADR 0115: PPO's explained variance is the reference implementations' formula, summed in `f64`

## Status

**Accepted (2026-12-19).** Resolves issues #468, #482, #483, #470 and #499,
and the parts of #479, #469 and #471 named below. Supersedes nothing. It
leaves the decisions of ADR
[0056](0056-non-finite-loss-skip-and-warn-guard.md) as they are and adds
tests for what that ADR says the loss functions hand its guard.

The value reported as `rl/explained_variance` changes for a value network
with a constant offset, for returns of small spread, and for equal returns of
large magnitude. No public item is added, removed or renamed: the loss
functions are private to `rlevo-reinforcement-learning`.

## Context

### The formula was not the one its documentation named

`explained_variance` computed

$$ev = 1 - \frac{\text{mean}((R - V)^2)}{\text{Var}(R)}$$

and its documentation said this was the convention of CleanRL and
Stable-Baselines3, chosen "so curves are comparable across implementations".
Both compute

```python
var_y = np.var(y_true)
explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
```

(CleanRL `ppo.py`; Stable-Baselines3 `common/utils.py`, read on 2026-12-19).
The residual term is a variance, not a mean square. The two differ by the
square of the mean residual: for returns `[10, 11, 12]` and values
`[9, 10, 11]` the references report $1$ and `rlevo` reported $-0.5$. A unit
test pinned the $-0.5$ under a name that called it the CleanRL convention.

### The degenerate test was an absolute threshold, wrong on both sides

A rollout whose returns are all equal has no variance to explain. The test
for it was `var_ret <= f32::EPSILON`, with the variance summed in `f32`.

- **Small returns were reported as degenerate.** `f32::EPSILON` is
  $1.19 \times 10^{-7}$, so any rollout whose returns have a standard
  deviation under $3.4 \times 10^{-4}$ read $ev = 0$, whatever the value
  network did. An environment with rewards of order $10^{-4}$ is such a one.
- **Equal returns of large magnitude were not.** The mean of $n$ equal `f32`
  values, summed in `f32`, is not that value, and the variance that results
  is rounding noise: measured, $4.2 \times 10^{-6}$ for 2048 copies of
  `123.456` and $1.4 \times 10^{-6}$ for 1000. Both are above the threshold,
  so $ev$ was a residual divided by noise.

The filed remedy, `var_ret <= 0.0`, removes the first defect and leaves the
second with no floor at all.

### What else was checked

Every claim in the nine issues was run on Flex (Burn 0.22.1):

| Claim | Result |
|---|---|
| A length mismatch in `explained_variance` is a release no-op | Holds. The function is private and its one caller passes two slices filled together. |
| A negative `clip_coef` is silently resolved by Burn | Refuted: Flex panics in `f32::clamp`. `PpoTrainingConfig::validate` refuses a `clip_coef` that is not positive and finite before any loss runs. |
| Equal advantages normalise to zero | Holds only when their mean is exact in `f32`: seven copies of `0.1` normalise to `-0.427` each. One row normalises to zero. |
| `exp(log_ratio)` overflow gives an infinite loss | Holds for a negative advantage ($+\infty$). For a positive one the loss is the clipped term, finite. |
| A `NaN` log-probability is hidden by the `min` | Refuted: the loss is `NaN`, as ADR 0056 says. |
| The canonical advantage normalisation is `rsqrt(var + eps)` | Refuted: CleanRL and Stable-Baselines3 both write `(a - a.mean()) / (a.std() + 1e-8)`. |
| `policy_kl_categorical` panics on inputs of different shape | Holds for a different action count. A one-row input broadcasts against an $n$-row one and returns a finite number. |
| `policy_kl_categorical` on an empty batch | `NaN`. |

The one-row broadcast holds for every PPO loss too: a length-1 tensor
combines with a length-$n$ one without complaint.

## Decision

### 1. `explained_variance` is `1 - Var(R - V) / Var(R)`

The residual term is the population variance of the residuals. A value
network with the right shape and a constant offset reads $ev = 1$, as it does
in the references, and $ev \le 1$ for every input.

The mean-square form answers a different question, whether the value network
is also unbiased, and is the more severe of the two. It is not adopted: the
number is read beside other implementations' curves, the documentation said
so, and a value that means something else under the same name is worse than
either choice made knowingly.

### 2. Both variances are summed in `f64`, and "degenerate" is exactly zero

The inputs stay `f32`. In `f64` the sum of $n$ equal `f32` values is exact
for any rollout length an agent can hold, their mean is that value, and the
variance is exactly zero. So `var_ret <= 0.0` is true for equal returns and
only for them, with no threshold to place, and returns of any magnitude are
measured alike: scaling returns and values by $10^{-6}$ or $10^{6}$ leaves
$ev$ where it was.

A degenerate or empty rollout still reports `0.0`, where the references
report `NaN`: the metric is plotted, and a `0.0` for "nothing to explain" was
already the documented behaviour.

### 3. A caller's error is an `Err`; a degenerate batch is left to the loss guard

- Each PPO loss and diagnostic, and `explained_variance`, returns
  `Err(LengthMismatch)` when two of its inputs differ in length. The error
  names the pair and gives both lengths. `explained_variance` had a
  `debug_assert_eq!`, which a release build drops.
- `policy_kl_categorical` returns `Err(LogitShapeMismatch)`, carrying both
  shapes, when its two inputs differ in shape.
- No function asserts. A mismatch is a condition the function can detect
  and describe, and what to do about it is the caller's to say.
- The callers are the PPO update, PPG's policy phase and PPG's auxiliary
  phase. They run under `Agent::on_transition`, which returns nothing
  (ADR [0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md)),
  and each builds every input for the rows of one minibatch, so each states
  that invariant with an `expect`. No public call path reaches one.
- No loss returns a substitute for an empty batch. `clipped_surrogate_loss`
  and `policy_kl_categorical` give `NaN` there, and the finite-loss guards of
  ADR 0056 skip the step and count it. A `0.0` would be a loss of zero that
  no guard sees.

### 4. Small changes with no change in value

- `clipped_surrogate` is named `clipped_surrogate_loss`, beside
  `clipped_value_loss` and `unclipped_value_loss`.
- `approx_kl` computes `(ratio - 1) - log_ratio` as written.
- The advantage floor `1e-8` and the value-loss factor `0.5` are named
  constants.

## Declined

- **`rsqrt(var + eps)` for advantage normalisation.** It is not the
  references' form, and it moves the floor inside the root, which changes
  every normalised advantage for a saving of one kernel.
- **The sample deviation (divisor $n - 1$).** The references use it, through
  `torch.std`. `rlevo` divides by $n$, so its normalised advantages are larger
  by $\sqrt{n/(n-1)}$: 0.8% at 64 rows. Matching it makes a batch of one row
  `NaN` and needs a guard to undo that. The difference is now documented on
  `normalize_advantages`.
- **An upper bound on `clip_coef`.** At one or above, the policy window is
  open below, because a ratio is never negative. That is a wide clip and not
  an inverted one, and the same number clips the value loss in the value's
  own units, where a figure above one is ordinary.
- **A `ClipCoef` newtype.** The config validates the value and the loss
  functions are private.
- **A zero for equal advantages whose mean is inexact.** It needs a relative
  test on the device or a read to the host, in every minibatch, for a batch
  whose advantages are all one non-zero number.
- **On-device accumulation of the KL and clip-fraction diagnostics.** Two of
  the five reads per minibatch would go; the two that feed the loss guards
  cannot. It is a performance change to be measured on a wgpu adapter, and
  belongs with the other inference and synchronisation work, not here.

## Consequences

- `rl/explained_variance` is comparable with CleanRL's and
  Stable-Baselines3's figure. A run recorded before this change and one
  recorded after are not comparable with each other on that metric where the
  value network was biased; early in training the old figure was the lower.
- An environment with small rewards reports an explained variance where it
  reported zero.
- PPG still reports no explained variance and no pre-update KL: its update
  statistics carry `0.0` in those two fields and its log line omits them.
  That gap is as it was.
- `rlevo` still stops early on the epoch's mean KL against 1.5 times the
  target. That rule is neither CleanRL's nor Stable-Baselines3's exactly, and
  was not examined here.

## Tests

- The reference formula by hand, the constant offset reading $1$, equal
  returns reading $0$ across six lengths and six magnitudes, and scale
  invariance across twelve orders of magnitude.
- Randomised invariants with a seeded `StdRng`: $ev \le 1$ and unchanged by a
  constant added to the values; the clip fraction equal to a host count and
  inside $[0, 1]$; normalised advantages with mean zero, deviation one and
  their order kept; the approximate KL equal to its host value and never
  negative; the categorical KL the same.
- What the loss guard is shown: $+\infty$ and the clipped term for an
  overflowing ratio, `NaN` for a `NaN` input and for an empty batch.
- Each length and shape error, by value, and the direction of the categorical KL
  against a host computation in which the two directions differ.
