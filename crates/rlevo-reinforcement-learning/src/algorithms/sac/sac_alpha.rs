//! Learnable temperature `$\alpha = \exp(\log \alpha)$` for SAC's maximum-entropy objective.
//!
//! SAC's auto-tuning dual is a one-parameter optimisation:
//!
//! ```math
//! L(\log \alpha) = -\big(\log \alpha \cdot (\log \pi(a|s) + \bar{H})\big).\text{mean}()
//! \qquad
//! \frac{\partial L}{\partial (\log \alpha)} = -\big(\overline{\log \pi} + \bar{H}\big)
//! ```
//!
//! We don't need Burn's autodiff to take this gradient — it's a closed-form
//! scalar — and threading a single-Param Burn `Module` through the shared
//! autodiff server conflicted with Burn's graph memory manager (observed on
//! Burn 0.20; re-test when revisiting Burn's autodiff graph handling): an
//! orphan `Param` registered with `require_grad` could cause the server to
//! prune shared leaf nodes during the critic's first backward, panicking the
//! second critic's backward with "Node should have a step registered". Keeping
//! `$\log \alpha$` as a plain `f32` with hand-rolled Adam sidesteps the
//! interaction entirely.
//!
//! # Relation to the published objective
//!
//! The canonical dual is Haarnoja et al., *Soft Actor-Critic Algorithms and
//! Applications* (arXiv:1812.05905), Eq. 18:
//!
//! ```math
//! J(\alpha) = \mathbb{E}_{a \sim \pi}\big[-\alpha \log \pi(a|s) - \alpha \bar{H}\big]
//! ```
//!
//! with the target entropy `$\bar{H} = -\text{dim}(A)$`, the default heuristic from that
//! paper's Appendix D / Table 1.
//!
//! Note that the paper writes the dual in terms of **`$\alpha$`**, not `$\log \alpha$`. Optimising
//! `$\log \alpha$` unconstrained — as this module does — is an *implementation convention* shared
//! by softlearning (the authors' own code), rlkit, `CleanRL` and Stable-Baselines3. Its only effect
//! is to enforce `$\alpha \geq 0$` by construction; it carries no other guarantee from the paper.
//!
//! # Deliberate deviations from every reference implementation
//!
//! This module applies two hardenings that appear in **no** reference SAC: softlearning, rlkit,
//! `CleanRL` and SB3 all leave `$\log \alpha$` unbounded, and none of them guards the `$\alpha$`
//! optimiser against a non-finite gradient. Both are `rlevo` deviations, justified as defensive
//! engineering rather than as standard practice. They fix **different** problems and are separable.
//!
//! ## 1. Skipping the update on a non-finite gradient
//!
//! The gradient `$g = -(\log \pi.\text{mean}() + \bar{H})$` is host-side `f32`. A collapsed
//! squashed-Gaussian policy legitimately produces `NaN`/`$\pm\infty$` `$\log \pi$` on
//! out-of-distribution actions, and a diverging critic can feed the same through
//! reparameterisation.
//!
//! Because Adam's moments are exponential moving averages
//! (`$m \leftarrow \beta_1 \cdot m + (1 - \beta_1) \cdot g$`), folding one non-finite `g` into `m`/`v` poisons
//! both buffers **permanently**: every subsequent `$\log \alpha$` is `NaN` no matter
//! how healthy later gradients are. This is unlike the actor/critic
//! optimisers, which are rebuilt from fresh gradients each step and therefore
//! self-heal. [`LogAlpha::adam_step`] therefore returns without touching any
//! state when `g` is not finite.
//!
//! A finite `g` is not sufficient, so the same skip applies to the *derived*
//! moments. `$(1 - \beta_2) \cdot g \cdot g$` is left-associative, so `$((1 - \beta_2) \cdot g) \cdot g$` overflows
//! to `+inf` from roughly `$|g| \gtrsim 10^{21}$` while `g` itself is still an ordinary
//! finite float. `v = +inf` is absorbing under the moving average, so
//! `v_hat.sqrt()` is `inf` and every later step size is exactly `0`: the
//! controller freezes **silently**, with no `NaN` and no unusual `$\log \alpha$` to
//! betray it. That is a worse failure than the `NaN` one — nothing observable
//! goes wrong except that the entropy constraint quietly stops being
//! enforced. Both moments are therefore computed into locals and committed
//! only once known finite.
//!
//! Finite raw moments are in turn not sufficient either, so the check extends once more to the
//! **bias-corrected** `m_hat`/`v_hat`. The divisor `$\text{bc}_2 = 1 - \beta_2^t$` is only
//! ~`$10^{-3}$` at `t = 1`, so `$\hat{v} = v/\text{bc}_2$` overflows for `g` in roughly
//! `$(1.8 \cdot 10^{19}, 5.8 \cdot 10^{20})$` at `t = 1` — a band that clears both checks above,
//! since `v` itself is still finite there. The lower edge drifts upward as `$\text{bc}_2$` grows
//! (`$2.6 \cdot 10^{19}$` at `t = 2`, `$3.7 \cdot 10^{19}$` at `t = 4`); the upper edge is fixed,
//! being where `v` itself overflows. The effect is the same silent `0` step, but **bounded rather
//! than permanent**: `$\text{bc}_2 \to 1$` as `t` grows, so it self-limits. Measured on this
//! arithmetic, the freeze would last from 0 steps at the bottom of the band to ~686 at the top.
//!
//! All three checks roll the step back completely. For the bias-corrected
//! case that is a measured choice, not a stylistic one: committing the (valid,
//! finite) moments and skipping only the parameter update reproduces the
//! frozen-step counts exactly, because the freeze is caused by the committed
//! large `v` rather than by the skipped subtraction.
//!
//! This path is reachable without adversarial inputs: the
//! [SAC policy head](super::sac_policy) clamps `log_std`, but the Gaussian
//! **mean** is an unclamped `Linear` output, so a diverging mean against a
//! near-floor `std` makes `$((a - \mu)/\sigma)^2$` enormous yet finite, and
//! `$\log \pi$` follows.
//!
//! The idiom is precedented outside RL by `PyTorch` AMP's `GradScaler`, which
//! skips `optimizer.step()` when the unscaled gradients contain `inf`/`NaN`.
//! A crate-wide version of this guard was proposed and rejected on
//! throughput grounds: reading a loss tensor host-side via `into_scalar` to
//! test it for non-finiteness was thought to force an extra device→host
//! sync per step on wgpu (that premise was later shown false — the read
//! already happens unconditionally for diagnostics before every
//! `backward()`, so the guard rides an existing sync rather than adding
//! one). Because `g` here is already a host `f32` with no tensor read of
//! its own, neither the original objection nor its rebuttal is relevant:
//! there is no sync to add or ride in the first place.
//!
//! ## 2. Clamping `$\log \alpha$` as a backstop
//!
//! `$\log \alpha$` is confined to `[-88, 88]` so that `$\alpha = \exp(\log \alpha)$` is finite
//! (`$\exp(88.7) \approx \text{f32::MAX}$`). SAC's legitimate `$\alpha$` range is roughly
//! `[0, 10]`, i.e. `$\log \alpha \leq 2.3$`, so the bound is provably non-binding in any healthy
//! run and no converging run's numbers change.
//!
//! This is **not** a fix for the poisoned-moment bug above: once `NaN` is in
//! the EMA it stays there whatever is done to the parameter. It is an
//! independent guard against `$\alpha$` overflowing to `inf` and is also unrelated
//! to the `$\log \sigma$` clamp on the policy heads, which bounds a different
//! parameter for a different reason.

/// Per-cause skip counter with ADR 0072's decade warning schedule
/// (`1, 10, 100, 1000, ...`, advancing by `saturating_mul(10)`).
///
/// The warning schedule throttles `tracing::warn!` only — the skip itself
/// always fires unconditionally on every non-finite / overflowing step
/// (ADR 0072, ADR 0118).
#[derive(Debug, Clone, Copy)]
struct DecadeCounter {
    skipped: u64,
    /// Schedules `tracing::warn!` only — never gates the skip.
    next_warn_at: u64,
}

impl DecadeCounter {
    const fn new() -> Self {
        Self {
            skipped: 0,
            next_warn_at: 1,
        }
    }

    /// Records one skipped step and returns `Some(total_skipped)` on decade
    /// thresholds (`1, 10, 100, ...`).
    fn record(&mut self) -> Option<u64> {
        self.skipped = self.skipped.saturating_add(1);
        if self.skipped >= self.next_warn_at {
            self.next_warn_at = self.next_warn_at.saturating_mul(10);
            Some(self.skipped)
        } else {
            None
        }
    }

    const fn count(&self) -> u64 {
        self.skipped
    }
}

/// Stateful `$\log \alpha$` with its own scalar Adam first/second-moment estimates.
///
/// The Adam hyperparameters are fixed at `CleanRL`'s defaults (`$\beta_1 = 0.9$`,
/// `$\beta_2 = 0.999$`, `$\epsilon = 1 \times 10^{-8}$`) and are not exposed as configuration. The
/// learning rate is passed per-step via [`LogAlpha::adam_step`] so callers can derive it from
/// [`SacTrainingConfig::alpha_lr`](super::sac_config::SacTrainingConfig).
#[derive(Debug, Clone)]
pub struct LogAlpha {
    // `log_alpha` is the name this quantity carries in the SAC literature and in
    // every formula in this module's docs. Shortening it to `value` to drop the
    // struct-name prefix would break that correspondence for a private field.
    #[allow(clippy::struct_field_names)]
    log_alpha: f32,
    /// Cached `$\alpha = \exp(\text{clamp}(\log \alpha, \text{LOG\_ALPHA\_MIN}, \text{LOG\_ALPHA\_MAX}))$`,
    /// updated on construction and at the end of every applied [`adam_step`](Self::adam_step)
    /// so repeated [`alpha`](Self::alpha) reads per step do not recompute `exp()`.
    alpha: f32,
    /// Adam first-moment estimate `m`.
    m: f32,
    /// Adam second-moment estimate `v`.
    v: f32,
    /// Number of Adam updates taken (needed for bias correction).
    t: u32,
    /// Skip counter + decade warning schedule for non-finite gradients / LRs (ADR 0118).
    nonfinite_grad_skips: DecadeCounter,
    /// Skip counter + decade warning schedule for raw moment overflows (ADR 0118).
    moment_overflow_skips: DecadeCounter,
    /// Skip counter + decade warning schedule for bias-corrected moment overflows (ADR 0118).
    bias_corrected_overflow_skips: DecadeCounter,
}

/// Lower bound on `$\log \alpha$`, chosen so `exp` cannot underflow to a subnormal.
///
/// See the [module docs](self) for why this is non-binding in healthy runs.
const LOG_ALPHA_MIN: f32 = -88.0;

/// Upper bound on `$\log \alpha$`, chosen so `$\exp(\log \alpha)$` stays finite in `f32`
/// (`$\exp(88.7) \approx \text{f32::MAX}$`).
const LOG_ALPHA_MAX: f32 = 88.0;

impl LogAlpha {
    /// Constructs with `$\log \alpha = \text{init\_log\_alpha}$`. Prefer
    /// [`from_alpha`](Self::from_alpha) when seeding from an initial `$\alpha$`.
    #[must_use]
    pub fn new(init_log_alpha: f32) -> Self {
        let alpha = init_log_alpha.clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX).exp();
        Self {
            log_alpha: init_log_alpha,
            alpha,
            m: 0.0,
            v: 0.0,
            t: 0,
            nonfinite_grad_skips: DecadeCounter::new(),
            moment_overflow_skips: DecadeCounter::new(),
            bias_corrected_overflow_skips: DecadeCounter::new(),
        }
    }

    /// Constructs from a target initial `$\alpha > 0$`, clamping `initial_alpha`
    /// below at [`f32::MIN_POSITIVE`] before taking `ln()` so `$\log \alpha$`
    /// stays finite.
    #[must_use]
    pub fn from_alpha(initial_alpha: f32) -> Self {
        Self::new(initial_alpha.max(f32::MIN_POSITIVE).ln())
    }

    #[cfg(test)]
    /// Current `$\log \alpha$`.
    #[must_use]
    pub fn log_alpha(&self) -> f32 {
        self.log_alpha
    }

    /// Cached current `$\alpha = \exp(\log \alpha)$`.
    ///
    /// `$\log \alpha$` is clamped to `[LOG_ALPHA_MIN, LOG_ALPHA_MAX]` before exponentiating, so the
    /// returned `$\alpha$` is always finite. See the [module docs](self) for why the bound never
    /// binds in a healthy run.
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Skipped steps caused by a non-finite gradient or learning rate (ADR 0118).
    #[must_use]
    pub(crate) const fn nonfinite_grad_skips(&self) -> u64 {
        self.nonfinite_grad_skips.count()
    }

    /// Skipped steps caused by raw Adam moment overflow (ADR 0118).
    #[must_use]
    pub(crate) const fn moment_overflow_skips(&self) -> u64 {
        self.moment_overflow_skips.count()
    }

    /// Skipped steps caused by bias-corrected Adam moment overflow (ADR 0118).
    #[must_use]
    pub(crate) const fn bias_corrected_overflow_skips(&self) -> u64 {
        self.bias_corrected_overflow_skips.count()
    }

    /// Total `$\alpha$` updates skipped across all three guard causes (ADR 0118).
    #[must_use]
    pub(crate) const fn skipped_updates(&self) -> u64 {
        self.nonfinite_grad_skips()
            .saturating_add(self.moment_overflow_skips())
            .saturating_add(self.bias_corrected_overflow_skips())
    }

    /// Applies one Adam step with closed-form gradient
    /// `$g = -(\text{log\_prob\_mean} + \text{target\_entropy})$`.
    ///
    /// This is the scalar Adam update with `CleanRL`'s default `$\beta_1/\beta_2/\epsilon$`. The
    /// learning rate is accepted in `f64` to match
    /// [`SacTrainingConfig::alpha_lr`](super::sac_config::SacTrainingConfig) without premature
    /// `f32` truncation.
    ///
    /// # Skipped updates
    ///
    /// The step is **skipped in full** — `m`, `v`, `t` and `$\log \alpha$` all left
    /// untouched — in any of three cases, each counted independently and emitting
    /// `tracing::warn!` on ADR 0072's decade schedule (`1, 10, 100, ...`; ADR 0118):
    ///
    /// 1. `g` or `lr` is not finite.
    /// 2. `g` is finite but the *derived* moments `m`/`v` overflow `f32`
    ///    (from `$|g| \gtrsim 10^{21}$`).
    /// 3. Raw moments are finite but bias-corrected `m_hat`/`v_hat` overflow `f32`.
    ///
    /// # Arguments
    ///
    /// * `log_prob_mean` — batch mean of `$\log \pi(a|s)$` under the current
    ///   policy.
    /// * `target_entropy` — the constraint `$\bar{H}$`, conventionally `$-\text{dim}(A)$`.
    /// * `lr` — learning rate for this step (`f64`).
    // Adam's step counter, u32 -> i32 for `powi`. Wrapping would need 2^31 updates,
    // by which point both bias corrections have long since saturated at 1.0.
    #[allow(clippy::cast_possible_wrap)]
    pub fn adam_step(&mut self, log_prob_mean: f32, target_entropy: f32, lr: f64) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;

        let grad = -(log_prob_mean + target_entropy);

        // Bail out *before* any state is mutated. `m` and `v` are EMAs, so a single non-finite
        // `grad` folded in here would make every future `$\log \alpha$` NaN regardless of how
        // healthy later gradients are.
        //
        // `lr` is checked here too: a non-finite `lr` leaves `m`/`v` clean but makes the committed
        // `$\log \alpha$` `inf` (or `NaN`, when `grad == 0` turns the step into
        // `$\infty \cdot 0$`), and `NaN` defeats the clamp below because `NaN.clamp(..)`
        // propagates.
        if !grad.is_finite() || !lr.is_finite() {
            if let Some(skipped) = self.nonfinite_grad_skips.record() {
                self.warn_nonfinite_grad(skipped, log_prob_mean, target_entropy, grad, lr);
            }
            return;
        }

        // A finite `grad` does not imply finite moments. `$(1 - \beta_2) \cdot \text{grad} \cdot$`
        // `$\text{grad}$` is left-associative, so `$((1 - \beta_2)\,\text{grad})\,\text{grad}$`
        // overflows to `+inf` from around `|grad| ≳ 1e21` while `grad` itself is still a perfectly
        // ordinary finite float. `v = +inf` is absorbing
        // (`$\beta_2 \cdot \infty + \text{finite} = \infty$`), which makes `v_hat.sqrt() = inf` and
        // every later step size exactly `0` — the controller freezes silently, with no NaN and no
        // odd-looking `$\log \alpha$` to give it away. So compute both moments into locals and
        // commit only once they are known finite.
        let m_next = BETA1 * self.m + (1.0 - BETA1) * grad;
        let v_next = BETA2 * self.v + (1.0 - BETA2) * grad * grad;
        if !m_next.is_finite() || !v_next.is_finite() {
            if let Some(skipped) = self.moment_overflow_skips.record() {
                self.warn_moment_overflow(skipped, grad, m_next, v_next);
            }
            return;
        }

        // Finite raw moments still do not imply finite *bias-corrected* ones.
        // `$\text{bc2} = 1 - \beta_2^t$` is only ~1e-3 at `t = 1`, so dividing by it inflates
        // `v_next` by ~`$1000\times$`: `v_hat` overflows to `+inf` for `grad` in roughly
        // `(1.8e19, 5.8e20)` — a band that clears both guards above, since `v_next` itself is still
        // finite there. Roll the whole step back so no guard leaves a trace in `t`, `m`, `v` or
        // `$\log \alpha$`.
        let t_next = self.t.saturating_add(1);
        let bc1 = 1.0 - BETA1.powi(t_next as i32);
        let bc2 = 1.0 - BETA2.powi(t_next as i32);
        debug_assert!(
            bc1 > 0.0 && bc2 > 0.0,
            "fixed BETA1=0.9 and BETA2=0.999 keep bias corrections strictly positive for t >= 1"
        );
        let m_hat = m_next / bc1;
        let v_hat = v_next / bc2;
        if !m_hat.is_finite() || !v_hat.is_finite() {
            if let Some(skipped) = self.bias_corrected_overflow_skips.record() {
                self.warn_bias_corrected_overflow(skipped, grad, m_hat, v_hat, t_next);
            }
            return;
        }

        // Apply the scalar step in `f64` so small `alpha_lr` schedules are not
        // prematurely truncated to `0.0_f32` before scaling, then clamp to
        // `[LOG_ALPHA_MIN, LOG_ALPHA_MAX]` so narrowing back to `f32` cannot
        // overflow and `exp(log_alpha)` stays finite.
        let step = lr * f64::from(m_hat) / (f64::from(v_hat.sqrt()) + f64::from(EPS));
        let next_log_alpha = (f64::from(self.log_alpha) - step)
            .clamp(f64::from(LOG_ALPHA_MIN), f64::from(LOG_ALPHA_MAX));
        // `next_log_alpha` is clamped to `[-88.0, 88.0]` (or preserves `NaN` if
        // seeded with `NaN`), well within `f32`'s finite range.
        #[allow(clippy::cast_possible_truncation)]
        let next_log_alpha = next_log_alpha as f32;

        self.t = t_next;
        self.m = m_next;
        self.v = v_next;
        self.log_alpha = next_log_alpha;
        self.alpha = self.log_alpha.exp();
    }

    fn warn_nonfinite_grad(
        &self,
        skipped: u64,
        log_prob_mean: f32,
        target_entropy: f32,
        grad: f32,
        lr: f64,
    ) {
        tracing::warn!(
            skipped = skipped,
            log_prob_mean = log_prob_mean,
            target_entropy = target_entropy,
            grad = grad,
            lr = lr,
            log_alpha = self.log_alpha,
            "SAC alpha received a non-finite gradient or learning rate \
             (skipped {skipped} times so far; log_prob_mean {log_prob_mean}, \
             target_entropy {target_entropy}, so grad {grad}; lr {lr}) and \
             the update was SKIPPED. Adam's moment estimates \
             are exponential moving averages, so folding this in would \
             make every later alpha NaN permanently; skipping keeps the \
             temperature controller usable. For this step alpha is frozen \
             at its last good value, exp({}) — the entropy constraint is \
             simply not enforced until a finite gradient arrives. One \
             isolated occurrence is usually harmless. A persistent source \
             is almost always a diverging critic or a badly scaled reward \
             feeding NaN log-probs back through the reparameterised \
             actor: check critic loss and Q magnitudes, and lower the \
             critic learning rate or rescale rewards if they are growing \
             without bound.",
            self.log_alpha,
        );
    }

    fn warn_moment_overflow(&self, skipped: u64, grad: f32, m_next: f32, v_next: f32) {
        tracing::warn!(
            skipped = skipped,
            grad = grad,
            m_next = m_next,
            v_next = v_next,
            log_alpha = self.log_alpha,
            "SAC alpha gradient was finite ({grad}) but ENORMOUS \
             (skipped {skipped} times so far), and \
             squaring it overflowed f32 while updating Adam's second \
             moment (m {m_next}, v {v_next}); the update was SKIPPED. \
             Had it been committed, v would be +inf permanently — inf \
             is absorbing under the moving average — so every later \
             step size would be exactly 0 and the temperature would \
             freeze silently, with no NaN anywhere to reveal it. This \
             is NOT a NaN source: it points at a diverging actor mean. \
             The policy's log_std is clamped but its Gaussian mean is \
             an unclamped Linear output, so a mean that has run away \
             against a near-floor std makes ((a - mu)/sigma)^2 huge but \
             finite, and log_prob follows. Check the actor's mean \
             magnitudes and critic Q values, and lower the actor \
             learning rate or rescale rewards.",
        );
    }

    fn warn_bias_corrected_overflow(
        &self,
        skipped: u64,
        grad: f32,
        m_hat: f32,
        v_hat: f32,
        t_next: u32,
    ) {
        tracing::warn!(
            skipped = skipped,
            grad = grad,
            m_hat = m_hat,
            v_hat = v_hat,
            t = t_next,
            log_alpha = self.log_alpha,
            "SAC alpha gradient was finite ({grad}) and so were Adam's \
             raw moments, but bias correction overflowed them \
             (skipped {skipped} times so far; m_hat {m_hat}, v_hat \
             {v_hat} at t {t_next}); the update was SKIPPED. Early in \
             training the correction divisor 1 - beta2^t is only about \
             1e-3, which inflates v by ~1000x. \
             This is the MILDEST of the three skip conditions and is \
             self-limiting: the divisor approaches 1 as t grows, so it \
             stops recurring on its own. Nothing is committed, so the \
             temperature controller is unaffected beyond losing this \
             one step. The cause is the same as an enormous-gradient \
             skip: a diverging actor mean, since log_std is clamped but \
             the Gaussian mean is an unclamped Linear output. Worth \
             checking actor mean magnitudes and reward scale, but a few \
             isolated occurrences early in a run are not alarming.",
        );
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values are
    // config literals read back unchanged, or a computed result whose bit-exactness
    // is itself the property under test (that an anneal lands exactly on its
    // endpoint, that `-0.0` is accepted as the no-correction setting). A tolerance
    // would let a real regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]
    use super::*;

    /// With `$\log \pi$` well below `target_entropy` (i.e. `$\log \pi + \bar{H} < 0$`), the
    /// closed-form gradient is positive so Adam pushes `$\log \alpha$` down.
    #[test]
    fn test_sac_auto_alpha_decreases_when_logp_is_below_target_entropy() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();
        la.adam_step(-5.0, -2.0, 1e-1);
        let after = la.log_alpha();
        assert!(
            after < before,
            "expected log_alpha to decrease: before={before}, after={after}"
        );
    }

    #[test]
    fn test_sac_auto_alpha_increases_when_logp_is_above_target_entropy() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();
        la.adam_step(3.0, -2.0, 1e-1);
        let after = la.log_alpha();
        assert!(
            after > before,
            "expected log_alpha to increase: before={before}, after={after}"
        );
    }

    #[test]
    fn test_sac_alpha_matches_exp_of_log_alpha() {
        let la = LogAlpha::new(0.5);
        let got = la.alpha();
        let expected = 0.5_f32.exp();
        assert!((got - expected).abs() < 1e-6);
    }

    // -----------------------------------------------------------------
    // Non-finite gradient guard
    // -----------------------------------------------------------------

    /// Asserts that no field of the Adam state moved.
    fn assert_state_unchanged(got: &LogAlpha, expected: &LogAlpha, case: &str) {
        assert_eq!(got.t, expected.t, "{case}: t must not advance");
        assert!(
            got.m.to_bits() == expected.m.to_bits(),
            "{case}: m must not move (got {}, want {})",
            got.m,
            expected.m
        );
        assert!(
            got.v.to_bits() == expected.v.to_bits(),
            "{case}: v must not move (got {}, want {})",
            got.v,
            expected.v
        );
        assert!(
            got.log_alpha.to_bits() == expected.log_alpha.to_bits(),
            "{case}: log_alpha must not move (got {}, want {})",
            got.log_alpha,
            expected.log_alpha
        );
        assert!(
            got.alpha.to_bits() == expected.alpha.to_bits(),
            "{case}: cached alpha must not move (got {}, want {})",
            got.alpha,
            expected.alpha
        );
    }

    /// A `NaN` `log_prob_mean` makes `grad` `NaN`; folding that into the EMAs
    /// would be unrecoverable, so the whole step must be a no-op.
    #[test]
    fn test_sac_nan_log_prob_leaves_adam_state_untouched() {
        let mut la = LogAlpha::new(0.0);
        // Take one healthy step first so the state under test is non-trivial.
        la.adam_step(3.0, -2.0, 1e-2);
        let before = la.clone();

        la.adam_step(f32::NAN, -2.0, 1e-2);

        assert_state_unchanged(&la, &before, "NaN log_prob_mean");
    }

    /// Both infinities take the same path: `grad` is `$\pm\infty$`, and `v` would become `inf` (and
    /// `m_hat/v_hat` `NaN`) if the step were applied.
    #[test]
    fn test_sac_infinite_log_prob_leaves_adam_state_untouched() {
        for (case, lp) in [("+inf", f32::INFINITY), ("-inf", f32::NEG_INFINITY)] {
            let mut la = LogAlpha::new(0.0);
            la.adam_step(3.0, -2.0, 1e-2);
            let before = la.clone();

            la.adam_step(lp, -2.0, 1e-2);

            assert_state_unchanged(&la, &before, case);
        }
    }

    /// The regression test this fix exists for: a poisoned step must not
    /// disable the controller for the rest of the run.
    ///
    /// Without the guard, `m` and `v` are `NaN` after the first call and every
    /// later `log_alpha` is `NaN` — so the finiteness assertion *and* the
    /// direction assertion both fail.
    #[test]
    fn test_sac_optimizer_recovers_after_a_non_finite_gradient() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();

        la.adam_step(f32::NAN, -2.0, 1e-1);

        // `$\log \pi + \bar{H} = 1 > 0$`, so grad is negative and `$\log \alpha$` must rise.
        for _ in 0..8 {
            la.adam_step(3.0, -2.0, 1e-1);
        }

        let after = la.log_alpha();
        assert!(
            after.is_finite(),
            "log_alpha must stay finite after a poisoned step, got {after}"
        );
        assert!(
            after > before,
            "the healthy steps must still move log_alpha up: before={before}, after={after}"
        );
        assert!(
            la.alpha().is_finite(),
            "alpha must stay finite, got {}",
            la.alpha()
        );
    }

    /// The non-finite-gradient guard counts every skip and emits `tracing::warn!`
    /// on ADR 0072's decade schedule (`1, 10, 100, ...`; ADR 0118).
    #[test]
    fn test_sac_nonfinite_grad_warning_follows_decade_schedule() {
        use crate::test_support::capture_events;

        let mut la = LogAlpha::new(0.0);
        assert_eq!(
            la.nonfinite_grad_skips(),
            0,
            "a fresh LogAlpha must have zero skips"
        );

        let healthy_warns = capture_events(
            |e| (*e.metadata().level() == tracing::Level::WARN).then_some(()),
            || la.adam_step(3.0, -2.0, 1e-2),
        );
        assert_eq!(
            healthy_warns.len(),
            0,
            "a finite gradient must not emit a warning"
        );
        assert_eq!(la.nonfinite_grad_skips(), 0, "finite step must not count");

        let mut warn_at = Vec::new();
        for i in 1..=100_u64 {
            let warns = capture_events(
                |e| (*e.metadata().level() == tracing::Level::WARN).then_some(()),
                || la.adam_step(f32::NAN, -2.0, 1e-2),
            );
            if !warns.is_empty() {
                warn_at.push(i);
            }
        }
        assert_eq!(
            warn_at,
            vec![1, 10, 100],
            "warnings must fire on decade thresholds 1, 10, 100"
        );
        assert_eq!(
            la.nonfinite_grad_skips(),
            100,
            "every non-finite step must be counted"
        );
        assert_eq!(
            la.skipped_updates(),
            100,
            "aggregate skipped_updates must include all nonfinite_grad_skips"
        );
    }

    // -----------------------------------------------------------------
    // Overflow of the derived Adam moments from a finite gradient
    // -----------------------------------------------------------------

    /// `grad` around `1e21` is finite, but `$(1 - \beta_2)\,\text{grad}\,\text{grad}$` overflows to
    /// `+inf`. The guard on `grad` alone does not catch this, so the moments must be checked after
    /// they are computed.
    #[test]
    fn test_sac_overflowing_but_finite_gradient_leaves_adam_state_untouched() {
        // grad = -(log_prob_mean + target_entropy), so this is grad = -1e21.
        let log_prob_mean = 1e21_f32;
        assert!(
            log_prob_mean.is_finite(),
            "precondition: the input itself is finite"
        );

        let mut la = LogAlpha::new(0.0);
        la.adam_step(3.0, -2.0, 1e-2);
        let before = la.clone();

        la.adam_step(log_prob_mean, -2.0, 1e-2);

        assert_state_unchanged(&la, &before, "overflowing finite gradient");
        assert_eq!(
            la.moment_overflow_skips(),
            1,
            "the overflow must be counted"
        );
        assert_eq!(
            la.nonfinite_grad_skips(),
            0,
            "this is not a non-finite-input failure and must not increment nonfinite_grad_skips"
        );
    }

    /// The recovery property for the overflow path. Without the moment check
    /// `v` is `+inf` forever, so `v_hat.sqrt()` is `inf` and every step size is
    /// exactly `0` — `log_alpha` stays finite but never moves again. Asserting
    /// finiteness alone would not catch that, so assert **movement**.
    #[test]
    fn test_sac_optimizer_recovers_after_an_overflowing_gradient() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();

        la.adam_step(1e22, -2.0, 1e-1);

        for _ in 0..8 {
            la.adam_step(3.0, -2.0, 1e-1);
        }

        let after = la.log_alpha();
        assert!(
            after.is_finite(),
            "log_alpha must stay finite after an overflowing step, got {after}"
        );
        assert!(
            after > before,
            "the controller must not be frozen: log_alpha should still rise, \
             before={before}, after={after}"
        );
    }

    /// The three failure modes maintain independent counters and decade
    /// schedules, so an earlier non-finite-gradient warning cannot suppress
    /// moment-overflow or bias-corrected-overflow warnings (ADR 0118).
    #[test]
    fn test_sac_moment_overflow_warning_counts_independently_on_decade_schedule() {
        use crate::test_support::capture_events;

        let mut la = LogAlpha::new(0.0);
        let nan_warns = capture_events(
            |e| (*e.metadata().level() == tracing::Level::WARN).then_some(()),
            || la.adam_step(f32::NAN, -2.0, 1e-2),
        );
        assert_eq!(nan_warns.len(), 1, "first NaN step must warn");
        assert_eq!(la.nonfinite_grad_skips(), 1);
        assert_eq!(
            la.moment_overflow_skips(),
            0,
            "a NaN gradient must not increment moment_overflow_skips"
        );

        let mut overflow_warn_at = Vec::new();
        for i in 1..=12_u64 {
            let warns = capture_events(
                |e| (*e.metadata().level() == tracing::Level::WARN).then_some(()),
                || la.adam_step(1e22, -2.0, 1e-2),
            );
            if !warns.is_empty() {
                overflow_warn_at.push(i);
            }
        }
        assert_eq!(
            overflow_warn_at,
            vec![1, 10],
            "moment overflow must fire on its own decade schedule despite earlier NaN warning"
        );
        assert_eq!(la.moment_overflow_skips(), 12);
        assert_eq!(la.skipped_updates(), 13, "aggregate must sum both causes");
    }

    // -----------------------------------------------------------------
    // Overflow of the *bias-corrected* moments
    // -----------------------------------------------------------------

    /// The overflow band clears both earlier guards — `grad`, `m` and `v` are
    /// all finite — yet `v_hat = v / bc2` overflows because `bc2` is tiny early
    /// in training.
    ///
    /// The band's **lower edge is `t`-dependent**, since `bc2 = 1 - beta2^t`
    /// grows with `t`: measured, it is `1.84e19` at `t = 1`, `2.61e19` at
    /// `t = 2`, `3.69e19` at `t = 4`. Its upper edge is `t`-independent at
    /// `5.83e20`, where the raw-moment guard takes over. The poison step below
    /// lands at `t = 2` because of the warm-up, so the magnitudes start above
    /// that step's edge rather than the `t = 1` one.
    ///
    /// Asserts the chosen semantics exactly: option (a), full rollback, so
    /// nothing at all is committed.
    #[test]
    fn test_sac_bias_correction_overflow_rolls_back_the_entire_step() {
        for grad_mag in [3e19_f32, 5e19, 1e20, 3e20, 5e20] {
            // Confirm the precondition: this band really does clear the guards
            // above, otherwise the test would be exercising the wrong branch.
            let m_next = 0.1 * grad_mag;
            let v_next = 0.001 * grad_mag * grad_mag;
            assert!(
                grad_mag.is_finite() && m_next.is_finite() && v_next.is_finite(),
                "precondition for grad={grad_mag}: grad and raw moments are finite"
            );

            let mut la = LogAlpha::new(0.0);
            la.adam_step(3.0, -2.0, 1e-3);
            let before = la.clone();

            // grad = -(log_prob_mean + target_entropy) = -grad_mag
            la.adam_step(grad_mag, -2.0, 1e-3);

            assert_state_unchanged(&la, &before, "bias-corrected overflow");
            assert_eq!(
                la.bias_corrected_overflow_skips(),
                1,
                "grad={grad_mag} must increment bias_corrected_overflow_skips"
            );
            assert_eq!(
                la.moment_overflow_skips(),
                0,
                "grad={grad_mag} must not be misreported as a raw-moment overflow"
            );
            assert_eq!(
                la.nonfinite_grad_skips(),
                0,
                "grad={grad_mag} must not be misreported as a non-finite input"
            );
        }
    }

    /// Recovery for this path. Without the guard the committed `v` is huge but
    /// finite, so `log_alpha` stays finite while the step size is exactly `0`
    /// for hundreds of updates — assert **movement**, which is what breaks.
    #[test]
    fn test_sac_optimizer_recovers_after_a_bias_correction_overflow() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();

        la.adam_step(5e20, -2.0, 1e-3);

        // Measured: the unguarded version is frozen for 549 steps at this
        // magnitude, so a margin well under that must already show movement.
        for _ in 0..64 {
            la.adam_step(3.0, -2.0, 1e-3);
        }

        let after = la.log_alpha();
        assert!(after.is_finite(), "log_alpha must stay finite, got {after}");
        assert!(
            after > before,
            "the controller must not be frozen: log_alpha should still rise, \
             before={before}, after={after}"
        );
    }

    /// Just below the band nothing overflows, so no guard may fire and the
    /// step must be applied normally. Guards that trip early would silently
    /// discard legitimate gradients.
    #[test]
    fn test_sac_gradients_below_the_overflow_band_are_applied_normally() {
        let mut la = LogAlpha::new(0.0);
        let before = la.log_alpha();

        // 1e19 < 1.845e19 lower edge: v_hat `$\approx$` 1e38, still inside f32.
        la.adam_step(1e19, -2.0, 1e-3);

        assert_eq!(la.t, 1, "a representable gradient must be applied");
        assert!(la.log_alpha() != before, "log_alpha must move");
        assert_eq!(
            la.skipped_updates(),
            0,
            "no guard may fire below the overflow band"
        );
    }

    // -----------------------------------------------------------------
    // log_alpha clamp backstop
    // -----------------------------------------------------------------

    /// `exp` overflows around `$\log \alpha \approx 88.7$`, so an absurd `$\log \alpha$` —
    /// reachable only via a pathological gradient sequence — must still yield a finite `$\alpha$`.
    #[test]
    fn test_sac_alpha_is_finite_for_absurd_log_alpha_magnitudes() {
        for init in [1e3_f32, 1e30, -1e3, -1e30, f32::MAX, f32::MIN] {
            let la = LogAlpha::new(init);
            let alpha = la.alpha();
            assert!(
                alpha.is_finite(),
                "alpha must be finite for log_alpha={init}, got {alpha}"
            );
            assert!(alpha >= 0.0, "alpha must be non-negative, got {alpha}");
        }
    }

    /// A non-finite `lr` must be handled by the input guard, not left to the `$\pm 88$` clamp.
    ///
    /// The clamp rescues `lr = inf` only when `grad != 0`: there the step is `$\pm\infty$` and
    /// clamping pins it to a bound. At `grad == 0` the step is `inf * 0 = NaN`, and `NaN.clamp(..)`
    /// propagates `NaN` — so the clamp is not a sufficient backstop and `lr` is checked up front
    /// instead.
    #[test]
    fn test_sac_non_finite_lr_is_rejected_rather_than_clamped() {
        for lr in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            // grad != 0 (the case the clamp would have caught anyway) and
            // grad == 0 (the case it would not).
            for log_prob_mean in [3.0_f32, -2.0] {
                let mut la = LogAlpha::new(0.0);
                let before = la.clone();

                la.adam_step(log_prob_mean, -2.0, lr);

                assert_state_unchanged(&la, &before, "non-finite lr");
                assert!(
                    la.alpha().is_finite(),
                    "alpha must stay finite for lr={lr}, got {}",
                    la.alpha()
                );
            }
        }
    }

    /// Boundary documentation: `LogAlpha::new` enforces no invariant on its
    /// argument, and `NaN.clamp(..)` propagates, so a `NaN` seed yields a `NaN`
    /// alpha permanently.
    ///
    /// This is recorded rather than sanitized: the sole production call site
    /// passes `initial_alpha.max(f32::MIN_POSITIVE).ln()`, and `f32::max`
    /// returns the non-NaN operand, so a `NaN` cannot reach the constructor
    /// there. Silently rewriting a caller's `NaN` to some default would hide a
    /// configuration bug rather than surface it. If a future caller can supply
    /// `NaN`, validate at that boundary.
    #[test]
    fn test_sac_new_does_not_sanitize_a_nan_seed() {
        let la = LogAlpha::new(f32::NAN);
        assert!(
            la.log_alpha().is_nan(),
            "the seed is stored verbatim, not sanitized"
        );
        assert!(la.alpha().is_nan(), "and NaN survives the clamp in alpha()");

        // The production construction path cannot produce that seed.
        let seeded = LogAlpha::new(f32::NAN.max(f32::MIN_POSITIVE).ln());
        assert!(
            seeded.alpha().is_finite(),
            "the real call site is safe: f32::max discards the NaN operand"
        );
    }

    /// Repeated steps must drive `$\log \alpha$` well inside the clamp: the bound is a
    /// backstop for pathological runs, not part of the normal control loop.
    #[test]
    fn test_sac_clamp_does_not_bind_in_a_realistic_run() {
        // target_entropy = -dim(A) for a 6-DoF action space, with log-probs in
        // the range a converging squashed-Gaussian actually produces.
        let target_entropy = -6.0;
        let mut la = LogAlpha::new(0.0);

        for i in 0..2_000 {
            let log_prob_mean = if i % 2 == 0 { -8.0 } else { -4.0 };
            la.adam_step(log_prob_mean, target_entropy, 3e-4);
        }

        let log_alpha = la.log_alpha();
        assert!(
            log_alpha.is_finite(),
            "log_alpha must remain finite, got {log_alpha}"
        );
        assert!(
            log_alpha.abs() < 10.0,
            "a realistic run must stay far inside the ±88 clamp, got {log_alpha}"
        );
        assert!(
            la.alpha().is_finite(),
            "alpha must remain finite, got {}",
            la.alpha()
        );
    }

    /// `LogAlpha::from_alpha` encapsulates the `max(f32::MIN_POSITIVE).ln()`
    /// seeding rule and populates the cached `alpha()` field (#462, #464).
    #[test]
    fn test_sac_alpha_from_alpha_and_cache_stay_synced() {
        for initial in [0.0_f32, -1.0, 1e-45, 0.2, 1.0, 5.0] {
            let mut la = LogAlpha::from_alpha(initial);
            let expected_log = initial.max(f32::MIN_POSITIVE).ln();
            assert_eq!(
                la.log_alpha().to_bits(),
                expected_log.to_bits(),
                "from_alpha({initial}) must seed log_alpha via max(MIN_POSITIVE).ln()"
            );
            let expected_alpha = expected_log.clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX).exp();
            assert_eq!(
                la.alpha().to_bits(),
                expected_alpha.to_bits(),
                "cached alpha() must match clamped exp(log_alpha) at construction"
            );

            la.adam_step(1.5, -2.0, 1e-2);
            assert_eq!(
                la.alpha().to_bits(),
                la.log_alpha()
                    .clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
                    .exp()
                    .to_bits(),
                "cached alpha() must refresh after an applied adam_step"
            );
        }
    }

    /// `lr = 0.0` advances Adam's step counter and moment estimates without
    /// moving `log_alpha` or `alpha`, and triggers no skip guards (#464).
    #[test]
    fn test_sac_alpha_zero_lr_advances_moments_without_moving_log_alpha() {
        let mut la = LogAlpha::from_alpha(0.5);
        let init_log = la.log_alpha();
        let init_alpha = la.alpha();

        la.adam_step(3.0, -2.0, 0.0);
        assert_eq!(la.t, 1, "t must advance at lr = 0.0");
        assert!(
            la.m != 0.0 && la.v > 0.0,
            "moments must accumulate at lr = 0.0"
        );
        assert_eq!(
            la.log_alpha().to_bits(),
            init_log.to_bits(),
            "log_alpha must stay bit-identical at lr = 0.0"
        );
        assert_eq!(
            la.alpha().to_bits(),
            init_alpha.to_bits(),
            "alpha must stay bit-identical at lr = 0.0"
        );
        assert_eq!(la.skipped_updates(), 0, "lr = 0.0 must not skip");
    }

    /// `adam_step` accepts `f64` learning rates directly without premature
    /// `f32` truncation (#461).
    #[test]
    fn test_sac_alpha_f64_lr_preserves_precision_before_clamping() {
        let mut la = LogAlpha::new(0.0);
        // Below `f32::MIN_POSITIVE` (~1.17e-38) yet representable as an f32
        // subnormal after stepping from 0.0; `f64` arithmetic keeps the sign
        // and magnitude intact rather than collapsing on input.
        la.adam_step(3.0, -2.0, 1e-40_f64);
        assert_eq!(la.t, 1, "tiny positive f64 lr must apply cleanly");
        assert!(
            la.log_alpha() > 0.0,
            "tiny positive f64 lr must still move log_alpha upward from 0.0, got {}",
            la.log_alpha()
        );
        assert_eq!(la.skipped_updates(), 0, "finite tiny lr must not skip");
    }

    /// Randomized sweep over `(log_prob_mean, target_entropy)` verifying the
    /// update sign matches `sign(log_prob_mean + target_entropy)` across the
    /// space (#464).
    #[test]
    fn test_sac_alpha_sign_invariant_across_seeded_sweep() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = StdRng::seed_from_u64(464);
        for _ in 0..64 {
            let log_prob_mean: f32 = rng.random_range(-20.0_f32..=20.0);
            let target_entropy: f32 = rng.random_range(-10.0_f32..=2.0);
            let sum = log_prob_mean + target_entropy;
            if sum.abs() < 1e-3 {
                continue;
            }
            let mut la = LogAlpha::new(0.0);
            la.adam_step(log_prob_mean, target_entropy, 1e-2);
            if sum > 0.0 {
                assert!(
                    la.log_alpha() > 0.0,
                    "log_prob_mean={log_prob_mean}, target_entropy={target_entropy} (sum={sum} > 0) must increase log_alpha, got {}",
                    la.log_alpha()
                );
            } else {
                assert!(
                    la.log_alpha() < 0.0,
                    "log_prob_mean={log_prob_mean}, target_entropy={target_entropy} (sum={sum} < 0) must decrease log_alpha, got {}",
                    la.log_alpha()
                );
            }
        }
    }

    /// Bias-corrected overflow fires on its own decade schedule (`1, 10`) and
    /// sums cleanly into `skipped_updates()` (ADR 0118).
    #[test]
    fn test_sac_bias_corrected_overflow_follows_decade_schedule() {
        use crate::test_support::capture_events;

        let mut la = LogAlpha::new(0.0);
        let mut warn_at = Vec::new();
        for i in 1..=12_u64 {
            let warns = capture_events(
                |e| (*e.metadata().level() == tracing::Level::WARN).then_some(()),
                || la.adam_step(1e20, -2.0, 1e-3),
            );
            if !warns.is_empty() {
                warn_at.push(i);
            }
        }
        assert_eq!(
            warn_at,
            vec![1, 10],
            "bias-corrected overflow must warn at 1 and 10"
        );
        assert_eq!(la.bias_corrected_overflow_skips(), 12);
        assert_eq!(la.skipped_updates(), 12);
    }
}
