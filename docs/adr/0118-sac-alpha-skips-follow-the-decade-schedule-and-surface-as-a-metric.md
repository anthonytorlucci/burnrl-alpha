# ADR 0118: SAC $\alpha$ skips follow the decade schedule and surface as a metric

- **Status:** Accepted
- **Date:** 2026-12-26
- **Amends:** [ADR 0072](0072-loss-skips-are-counted-per-site-and-surfaced-as-a-metric.md) (§Decision 4, #184 exclusion)
- **Issues:** #1081 (shipped alongside #461, #462, #463, #464)

## Context

[ADR 0072](0072-loss-skips-are-counted-per-site-and-surfaced-as-a-metric.md) replaced the one-shot `bool` warning latches on all 17 `FiniteLossGuard` sites across the eight RL agents with per-site skip counters, a decade-scheduled `tracing::warn!` ($1, 10, 100, \dots$), and a surfaced `rl/skipped_updates` counter. Its §Decision 4 explicitly left SAC's closed-form scalar temperature optimizer (`LogAlpha` in `crates/rlevo-reinforcement-learning/src/algorithms/sac/sac_alpha.rs`) untouched as three one-shot `bool` latches with `#[cfg(test)]`-only accessors, reasoning that for a single closed-form scalar step "occurrence and rate nearly coincide."

That premise contradicted `LogAlpha`'s own `tracing::warn!` text, which explicitly instructs operators to distinguish *"One isolated occurrence is usually harmless"* from *"A persistent source is almost always a diverging critic or a badly scaled reward."* With a one-shot `bool` latch and no production counter, an operator watching logs or inspecting metrics after the first warning could not distinguish a single harmless blip from a persistent failure skipping every subsequent $\alpha$ update.

Meanwhile, `rlevo-metrics-registry` was retired, and per-trial counters now flow through `Agent::emit_metrics` (`rl_counter`). Adding one counter to `SacAgent::emit_metrics` carries none of the registry-bloat objections ADR 0072 §Decision 4(a)–(b) weighed against 17 agent-prefixed rows.

## Decision

1. **Decade-scheduled per-cause counters on `LogAlpha`.** Replace `LogAlpha`'s three `bool` latches (`nonfinite_grad_warned`, `moment_overflow_warned`, `bias_corrected_overflow_warned`) with three independent `DecadeCounter`s (`skipped: u64`, `next_warn_at: u64`, advancing by `saturating_mul(10)`). Each guard continues to skip unconditionally on every bad step, emits `tracing::warn!` at $1, 10, 100, \dots$ carrying the running `skipped` total, and exposes a `pub(crate) const fn` count plus `LogAlpha::skipped_updates(&self) -> u64`. Delete the `#[cfg(test)] *_warning_fired()` bool accessors and assert real `tracing::Level::WARN` events via `capture_events`.
2. **One aggregate public accessor and one `rl/` counter on `SacAgent`.** Add `SacAgent::skipped_alpha_updates(&self) -> u64` and emit `rl/skipped_alpha_updates` from `SacAgent::emit_metrics`. Keep `SacAgent::skipped_updates()` scoped to the three neural-network `FiniteLossGuard` gradient sites (critic-1, critic-2, actor) so `rl/skipped_updates` keeps identical semantics across all eight RL agents (ADR 0072). Do not add three per-cause public accessors on `SacAgent` (ADR 0081): the three independent decade-scheduled `warn!` events already carry per-cause diagnostics and remediation guidance.

## Consequences

- Operators and automated runs can distinguish an isolated $\alpha$ skip from a persistent failure both in logs (decade warnings carrying `skipped`) and programmatically (`SacAgent::skipped_alpha_updates()` / `rl/skipped_alpha_updates`).
- `SacAgent::emit_metrics` grows from 6 to 7 `rl/` counters; no other agent's metric surface changes.
- ADR 0072's 17 `FiniteLossGuard` rules and `rl/skipped_updates` semantics remain unchanged.
