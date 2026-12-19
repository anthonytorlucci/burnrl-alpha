//! On-policy rollout buffer and Generalized Advantage Estimation (GAE).
//!
//! The buffer is CPU-resident — observations stay owned, action components and
//! scalar bookkeeping are plain `Vec<f32>` / `Vec<bool>`. At minibatch time the
//! agent draws an order from [`RolloutBuffer::indices_shuffled`] and has
//! [`RolloutBuffer::minibatch`] build the device tensors for each chunk of it,
//! so no autodiff graph is held on the device across update epochs.
//!
//! # Errors, not panics
//!
//! A caller's mistake is an `Err` (ADR 0116): a step pushed into a full
//! buffer or with the wrong number of action components, a minibatch asked
//! for before [`RolloutBuffer::finish`] or at an index the buffer does not
//! hold, columns of unequal length handed to [`compute_gae`]. Each
//! [`RolloutError`] names what was asked and what the buffer holds. A refused
//! call changes nothing. [`RolloutBuffer::new`] is the exception, a guarded
//! constructor that panics.
//!
//! # GAE - Generalized Advantage Estimation
//!
//! [`compute_gae`] follows Schulman et al. 2016 with **partial-episode bootstrapping** (Pardo et
//! al. 2018, Eq. 6) at truncations, per ADR 0048. A truncated step bootstraps its delta from
//! `V(s_continuation)` while its `$\lambda$`-recursion is cut; a terminated step does neither. This
//! deliberately diverges from `CleanRL`'s default PPO.
//!
//! # Non-finite data
//!
//! [`compute_gae`] checks nothing, and one non-finite input is enough to lose
//! a rollout: the recursion runs in reverse, so a `NaN` at step `t` reaches
//! every earlier step, and it crosses episode boundaries too, because the cut
//! there is a multiplication by zero and `$0 \cdot \text{NaN}$` is `NaN`.
//! [`RolloutGuard`] keeps such data out (ADR 0113): it refuses a step whose
//! reward or observation is non-finite before the step is pushed, and refuses
//! a finished rollout whose advantages still came out non-finite.
//!
//! # Indexing convention
//!
//! [`RolloutBuffer::push_step`] stores `obs[t]` together with the status of the
//! transition *out of* `obs[t]`. So `terminated[t]` means "transition `t` ended
//! the episode", which is exactly what decides whether the bootstrap after step
//! `t` is valid. Every done-ness read in [`compute_gae`] is therefore at index
//! `[t]` — never `[t + 1]`.

use crate::MAX_BUFFER_CAPACITY;
use crate::algorithms::ppo::losses::LengthMismatch;
use crate::algorithms::shared::{FiniteObsGuard, FiniteRewardGuard, row_len, upload_rows};
use burn::tensor::{Device, Tensor, TensorData};
use rlevo_core::base::HostRow;
use rlevo_core::environment::EpisodeStatus;

/// How a recorded transition left its episode, carrying whatever datum GAE
/// needs to treat it correctly.
///
/// This is the buffer's replacement for a bare [`EpisodeStatus`] at push
/// time. A
/// truncated step *requires* a bootstrap value (ADR 0048) and there is no way
/// to record one without it — the flag and its value cannot skew apart, and
/// there is no "unset" float that silently reads as a legitimate zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepEnd {
    /// The episode continues past this transition.
    Running,
    /// The environment reported an intrinsic terminal state. The MDP genuinely
    /// ends here, so there is no future to bootstrap: the target is just `r`.
    Terminated,
    /// An extrinsic cutoff (typically a `TimeLimit` wrapper) ended the episode
    /// while the MDP itself continued.
    ///
    /// Carries `V(s_continuation)` — the value network's estimate on the
    /// observation the environment produced *before* it was reset. Per Pardo
    /// et al. Eq. 6 the target is `$r + \gamma \cdot V(s_{\text{continuation}})$`, not `r`.
    Truncated {
        /// `V(s_continuation)`, the bootstrap for this step's delta.
        bootstrap_value: f32,
    },
}

/// What a [`RolloutBuffer`] or an auxiliary buffer was asked that it cannot
/// do. A call that returns one has changed nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RolloutError {
    /// A step was pushed into a buffer that already holds its capacity.
    #[error("the rollout buffer already holds its capacity of {capacity} steps")]
    Full {
        /// The capacity the buffer was built with.
        capacity: usize,
    },
    /// A pushed action row is not as wide as the buffer's rows.
    #[error("the action row has {got} components and the buffer stores {expected} per step")]
    ActionWidth {
        /// The pushed row's length.
        got: usize,
        /// The buffer's `action_dim`.
        expected: usize,
    },
    /// A minibatch was asked for while the advantages do not cover the stored
    /// steps: [`RolloutBuffer::finish`] has not run since the last push or
    /// truncation.
    #[error("the buffer holds {steps} steps and advantages for {advantages}; call finish first")]
    NotFinished {
        /// Steps stored.
        steps: usize,
        /// Advantages stored.
        advantages: usize,
    },
    /// An index names no stored step.
    #[error("index {index} is out of range for a buffer of {len} steps")]
    IndexOutOfRange {
        /// The offending index, the first one met.
        index: usize,
        /// Steps stored.
        len: usize,
    },
    /// The last step cannot be truncated: there is none, or it already ended
    /// its episode.
    #[error("only a Running last step can be truncated")]
    NoOpenStep,
}

/// The first of `indices` that is not below `len`, as an error.
pub(crate) fn check_indices(indices: &[usize], len: usize) -> Result<(), RolloutError> {
    match indices.iter().find(|&&index| index >= len) {
        Some(&index) => Err(RolloutError::IndexOutOfRange { index, len }),
        None => Ok(()),
    }
}

/// The rows of one minibatch of a finished rollout, row `k` of every field
/// being step `indices[k]`.
#[derive(Debug)]
pub struct Minibatch<const BOR: usize> {
    /// Observations, `[n, ..O::SHAPE]`.
    pub obs: Tensor<BOR>,
    /// Action components, `n * action_dim` values in row-major order, on the
    /// host: the policy lays out its own action tensor from them.
    pub action_flat: Vec<f32>,
    /// Log-probabilities under the sampling policy.
    pub log_probs: Tensor<1>,
    /// Value predictions made at rollout time.
    pub values: Tensor<1>,
    /// GAE returns.
    pub returns: Tensor<1>,
    /// GAE advantages, not normalised.
    pub advantages: Tensor<1>,
}

/// On-policy rollout buffer that holds at most the capacity it was built with.
///
/// Storage layout is struct-of-arrays: `obs[i]`,
/// `$\text{action\_flat}[i \cdot \text{action\_dim} + j]$`, `log_probs[i]`, etc. all index the same
/// step `i`. Advantages and returns are only populated after [`RolloutBuffer::finish`].
#[derive(Debug)]
pub struct RolloutBuffer<O> {
    capacity: usize,
    action_dim: usize,
    obs: Vec<O>,
    action_flat: Vec<f32>,
    log_probs: Vec<f32>,
    values: Vec<f32>,
    rewards: Vec<f32>,
    terminated: Vec<bool>,
    /// `Some(V(s_continuation))` at a truncated step, `None` otherwise — so
    /// "was truncated" is `truncation_value[t].is_some()` by construction.
    truncation_value: Vec<Option<f32>>,
    advantages: Vec<f32>,
    returns: Vec<f32>,
}

impl<O: Clone> RolloutBuffer<O> {
    /// Allocates a buffer for `capacity` steps, with `action_dim` action
    /// components per step (1 for discrete, A for continuous-A).
    ///
    /// # Panics
    ///
    /// Panics unless `capacity` and `action_dim` are both in
    /// `1..=`[`MAX_BUFFER_CAPACITY`] and their product is too. A zero for
    /// either dimension yields a buffer that can never accept a step, and the
    /// upper bounds exist because all three values reach
    /// [`Vec::with_capacity`] unfiltered: `capacity * action_dim` is the
    /// element count of `action_flat`, so an out-of-range request aborts the
    /// process on capacity overflow instead of unwinding.
    ///
    /// The product is checked separately, not implied by the two per-argument
    /// checks: `capacity` and `action_dim` can each sit far below the ceiling
    /// while `capacity * action_dim` overflows `usize` outright. That product
    /// is the actual argument to `Vec::with_capacity` below, so it is the value
    /// that has to be in range.
    #[must_use]
    pub fn new(capacity: usize, action_dim: usize) -> Self {
        assert!(
            capacity > 0 && capacity <= MAX_BUFFER_CAPACITY,
            "capacity must be in 1..={MAX_BUFFER_CAPACITY}, got {capacity}"
        );
        assert!(
            action_dim > 0 && action_dim <= MAX_BUFFER_CAPACITY,
            "action_dim must be in 1..={MAX_BUFFER_CAPACITY}, got {action_dim}"
        );
        let flat_len = capacity.checked_mul(action_dim).unwrap_or_else(|| {
            panic!(
                "capacity * action_dim overflows usize ({capacity} * \
                 {action_dim}); that product is the element count of the \
                 flattened action buffer"
            )
        });
        assert!(
            flat_len <= MAX_BUFFER_CAPACITY,
            "capacity * action_dim must be at most {MAX_BUFFER_CAPACITY}, got \
             {flat_len} ({capacity} * {action_dim}); that product is the \
             element count of the flattened action buffer"
        );
        Self {
            capacity,
            action_dim,
            obs: Vec::with_capacity(capacity),
            action_flat: Vec::with_capacity(flat_len),
            log_probs: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
            rewards: Vec::with_capacity(capacity),
            terminated: Vec::with_capacity(capacity),
            truncation_value: Vec::with_capacity(capacity),
            advantages: Vec::new(),
            returns: Vec::new(),
        }
    }

    /// Appends one step.
    ///
    /// `end` describes how the transition *out of* `obs` left the episode; see
    /// the module's indexing note. A [`StepEnd::Truncated`] must carry its
    /// `V(s_continuation)` bootstrap, which is why this takes a [`StepEnd`]
    /// rather than a bare `EpisodeStatus`.
    ///
    /// # Errors
    ///
    /// [`RolloutError::Full`] if the buffer already holds its capacity, which
    /// keeps every column inside the allocation [`Self::new`] bounded.
    /// [`RolloutError::ActionWidth`] if `action_row.len() != action_dim`.
    /// Either way nothing is stored.
    pub fn push_step(
        &mut self,
        obs: O,
        action_row: &[f32],
        log_prob: f32,
        value: f32,
        reward: f32,
        end: StepEnd,
    ) -> Result<(), RolloutError> {
        if self.len() >= self.capacity {
            return Err(RolloutError::Full {
                capacity: self.capacity,
            });
        }
        if action_row.len() != self.action_dim {
            return Err(RolloutError::ActionWidth {
                got: action_row.len(),
                expected: self.action_dim,
            });
        }
        self.obs.push(obs);
        self.action_flat.extend_from_slice(action_row);
        self.log_probs.push(log_prob);
        self.values.push(value);
        self.rewards.push(reward);
        self.terminated.push(end == StepEnd::Terminated);
        self.truncation_value.push(match end {
            StepEnd::Truncated { bootstrap_value } => Some(bootstrap_value),
            StepEnd::Running | StepEnd::Terminated => None,
        });
        Ok(())
    }

    /// Finalises the rollout: computes GAE advantages and returns.
    ///
    /// `last_value` is the `V(s_final)` bootstrap (typically the value
    /// network's prediction on the observation the rollout stopped at). It is
    /// consulted **only** when the final step left the episode `Running` — see
    /// [`Self::last_step_ended`]; on any other path the final step's own stored
    /// status supplies the bootstrap, so `last_value` is ignored and callers
    /// may pass any value.
    pub fn finish(&mut self, last_value: f32, gamma: f32, gae_lambda: f32) {
        let (advs, rets) = compute_gae(
            &self.rewards,
            &self.values,
            &self.terminated,
            &self.truncation_value,
            last_value,
            gamma,
            gae_lambda,
        )
        .expect("push_step stores a step's columns together, so they are equally long");
        self.advantages = advs;
        self.returns = rets;
    }

    /// Whether the most recently pushed step ended its episode.
    ///
    /// `true` when the final stored transition was terminated or truncated,
    /// i.e. exactly when [`Self::finish`]'s `last_value` argument is unused.
    /// An empty buffer reports `false`.
    #[must_use]
    pub fn last_step_ended(&self) -> bool {
        let n = self.len();
        n > 0 && (self.terminated[n - 1] || self.truncation_value[n - 1].is_some())
    }

    /// Ends the most recently pushed step, pushed as [`StepEnd::Running`], as
    /// a truncation that bootstraps `bootstrap_value`: the driver ended the
    /// episode there without the environment ending it. Without this the next
    /// pushed step, the first of a new episode, would be taken as its
    /// continuation by [`compute_gae`].
    ///
    /// # Errors
    ///
    /// [`RolloutError::NoOpenStep`] if the buffer is empty or its last step
    /// already ended its episode.
    ///
    /// A truncation discards the advantages and returns of an earlier
    /// [`Self::finish`]; a refused one keeps them.
    pub fn truncate_last_step(&mut self, bootstrap_value: f32) -> Result<(), RolloutError> {
        match self.truncation_value.last_mut() {
            Some(last) if !self.terminated[self.terminated.len() - 1] && last.is_none() => {
                *last = Some(bootstrap_value);
                // Results of an earlier `finish` no longer describe this step.
                self.advantages.clear();
                self.returns.clear();
                Ok(())
            }
            _ => Err(RolloutError::NoOpenStep),
        }
    }

    /// Current number of stored steps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.obs.len()
    }

    /// `true` if no steps have been pushed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.obs.is_empty()
    }

    /// Every stored step's index, once, in an order drawn from `rng`: one
    /// epoch's visiting order.
    #[must_use]
    pub fn indices_shuffled<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Vec<usize> {
        use rand::seq::SliceRandom;
        let mut idx: Vec<usize> = (0..self.len()).collect();
        idx.shuffle(rng);
        idx
    }

    /// Typed observations in step order.
    #[must_use]
    pub fn obs(&self) -> &[O] {
        &self.obs
    }

    #[cfg(test)]
    /// Raw action components, shape `(num_steps, action_dim)` in row-major order.
    #[must_use]
    pub fn action_flat(&self) -> &[f32] {
        &self.action_flat
    }

    /// Log-probabilities captured at rollout-time under the sampling policy.
    #[must_use]
    pub fn log_probs(&self) -> &[f32] {
        &self.log_probs
    }

    /// Value-network predictions captured at rollout time.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// GAE advantages. Empty until [`Self::finish`] has been called.
    #[must_use]
    pub fn advantages(&self) -> &[f32] {
        &self.advantages
    }

    /// Bootstrap returns: advantages + values. Empty until
    /// [`Self::finish`] has been called.
    #[must_use]
    pub fn returns(&self) -> &[f32] {
        &self.returns
    }

    /// Builds the minibatch of the steps at `indices`, in that order, on
    /// `device`. An index may repeat.
    ///
    /// # Errors
    ///
    /// [`RolloutError::NotFinished`] unless [`Self::finish`] has run since the
    /// last step was pushed or truncated. [`RolloutError::IndexOutOfRange`] for the first
    /// index that names no stored step.
    pub fn minibatch<const BOR: usize>(
        &self,
        indices: &[usize],
        device: &Device,
    ) -> Result<Minibatch<BOR>, RolloutError>
    where
        O: HostRow,
    {
        let len = self.len();
        if self.advantages.len() != len {
            return Err(RolloutError::NotFinished {
                steps: len,
                advantages: self.advantages.len(),
            });
        }
        check_indices(indices, len)?;

        // Every index is in range of every column from here on.
        let n = indices.len();
        let mut obs_flat: Vec<f32> = Vec::with_capacity(n * row_len::<O>());
        let mut action_flat: Vec<f32> = Vec::with_capacity(n * self.action_dim);
        for &i in indices {
            // Staged host-side and uploaded once: a tensor per row would push
            // each to the device only to read it straight back.
            self.obs[i].write_host_row(&mut obs_flat);
            let start = i * self.action_dim;
            action_flat.extend_from_slice(&self.action_flat[start..start + self.action_dim]);
        }
        let column = |data: &[f32]| {
            let gathered: Vec<f32> = indices.iter().map(|&i| data[i]).collect();
            Tensor::<1>::from_data(TensorData::new(gathered, vec![n]), device)
        };
        Ok(Minibatch {
            obs: upload_rows::<O, BOR>(obs_flat, n, device),
            action_flat,
            log_probs: column(&self.log_probs),
            values: column(&self.values),
            returns: column(&self.returns),
            advantages: column(&self.advantages),
        })
    }

    /// Clears all stored steps and derived advantages/returns. Retains the
    /// underlying Vec capacity for the next iteration.
    pub fn clear(&mut self) {
        self.obs.clear();
        self.action_flat.clear();
        self.log_probs.clear();
        self.values.clear();
        self.rewards.clear();
        self.terminated.clear();
        self.truncation_value.clear();
        self.advantages.clear();
        self.returns.clear();
    }
}

/// Generalized Advantage Estimation.
///
/// Returns `(advantages, returns)` where `returns[t] = advantages[t] + values[t]`.
///
/// # Indexing
///
/// `terminated[t]` / `truncated[t]` describe the transition *out of* step `t` (see the module
/// docs), so both the bootstrap mask and the `$\lambda$`-recursion mask read index `[t]`.
/// `last_value` supplies the bootstrap for the final step only when that step left the episode
/// `Running`; when it ended, its own flag zeroes the bootstrap and `last_value` is unused.
///
/// # Truncation: two masks, not one
///
/// A truncated step is **not** a terminated one (Pardo et al. 2018, Eq. 6;
/// Towers et al. 2025 — the bootstrap mask is `¬terminated`, never `¬done`).
/// `rlevo`'s `TimeLimit` is an opt-in wrapper, never intrinsic to an
/// environment's MDP, so every environment here is Pardo's *time-unlimited*
/// case, where a timeout must bootstrap rather than terminate. The two effects
/// are distinct and a single `next_nonterminal` factor cannot express both:
///
/// - the **delta bootstraps** from `V(s_continuation)`, carried in
///   `truncation_value[t]` — the agent's future is real, only the clock
///   stopped;
/// - the **`$\lambda$`-recursion is cut** — the trajectory genuinely ended, so advantage
///   must not propagate across the boundary.
///
/// This deliberately diverges from `CleanRL`'s default PPO, which ORs the flags.
/// See ADR 0048.
///
/// # Errors
///
/// [`LengthMismatch`] if `values`, `terminated`, or `truncation_value` differ
/// in length from `rewards`. An empty rollout is not an error: both results
/// are empty.
pub fn compute_gae(
    rewards: &[f32],
    values: &[f32],
    terminated: &[bool],
    truncation_value: &[Option<f32>],
    last_value: f32,
    gamma: f32,
    gae_lambda: f32,
) -> Result<(Vec<f32>, Vec<f32>), LengthMismatch> {
    let n = rewards.len();
    LengthMismatch::check("rewards", n, "values", values.len())?;
    LengthMismatch::check("rewards", n, "terminated", terminated.len())?;
    LengthMismatch::check("rewards", n, "truncation_value", truncation_value.len())?;
    let mut advantages = vec![0.0_f32; n];
    let mut returns = vec![0.0_f32; n];

    let mut last_gae_lam = 0.0_f32;
    for t in (0..n).rev() {
        let next_value = if t == n - 1 {
            last_value
        } else {
            values[t + 1]
        };
        // Mask 1: the episode boundary, which cuts the `$\lambda$`-recursion.
        let ended = terminated[t] || truncation_value[t].is_some();
        // Mask 2: the delta's bootstrap. Zero only at a true termination —
        // a truncation bootstraps V(s_continuation) instead (PEB).
        let boot = if terminated[t] {
            0.0
        } else {
            truncation_value[t].unwrap_or(next_value)
        };
        let delta = rewards[t] + gamma * boot - values[t];
        last_gae_lam = delta + gamma * gae_lambda * f32::from(!ended) * last_gae_lam;
        advantages[t] = last_gae_lam;
        returns[t] = advantages[t] + values[t];
    }
    Ok((advantages, returns))
}

/// Keeps non-finite data out of an on-policy rollout (ADR 0113).
///
/// One instance per agent, consulted at two points.
///
/// **Per step**, [`admit_step`](Self::admit_step) inspects what the
/// environment supplied: the reward and the observation rows. A step that
/// fails is not pushed. Unlike a replay transition (ADR 0065, ADR 0067) a
/// rollout step has neighbours, so the caller must also close the step before
/// it: the trajectory's usable information ends at the refused step's
/// observation, which is the truncation ADR 0048 already describes. The
/// agents do that with their `close_open_step`.
///
/// **Per rollout**, [`admit_rollout`](Self::admit_rollout) inspects what the
/// networks supplied, after GAE has run: the stored log-probabilities and the
/// advantages and returns, which carry every value prediction and bootstrap.
/// Nothing can be salvaged from a rollout that fails here, because the value
/// network that would supply a truncation bootstrap is the thing that failed,
/// so the caller discards the rollout whole.
///
/// # Which rows a step needs
///
/// `obs` always. `next_obs` unless the step is
/// [`Terminated`](EpisodeStatus::Terminated): a terminated step bootstraps
/// nothing, so GAE never reads its successor. This is what lets a diverged
/// locomotion step through, which ends its episode with a finite reward and
/// the non-finite observation as it was read (ADR 0106). A `Running` or
/// `Truncated` step with a non-finite `next_obs` has no value to bootstrap
/// from and is refused.
///
/// # Counters
///
/// A step refused for its reward counts under
/// [`dropped_transitions`](Self::dropped_transitions) only, even when its
/// observation is non-finite too: the reward is checked first, as at replay
/// ingestion (ADR 0067). Neither step counter is the total number of refused
/// steps on its own.
pub(crate) struct RolloutGuard {
    reward: FiniteRewardGuard,
    obs: FiniteObsGuard,
    /// Running count of rollouts discarded whole.
    discarded: u64,
    /// Next value of `discarded` at which a `warn!` is due: 1, 10, 100, ….
    /// Schedules the `warn!` only, never the discard.
    next_warn_at: u64,
    label: &'static str,
    /// Reused staging row for the observation scan.
    scratch: Vec<f32>,
}

impl RolloutGuard {
    /// Creates a guard for the rollout site named `label` (e.g.
    /// `"ppo/rollout"`).
    pub(crate) const fn new(label: &'static str) -> Self {
        Self {
            reward: FiniteRewardGuard::new(label),
            obs: FiniteObsGuard::ingestion(label),
            discarded: 0,
            next_warn_at: 1,
            label,
            scratch: Vec::new(),
        }
    }

    /// Returns `true` if the step may be pushed. On `false` the caller MUST
    /// NOT push it, and must close the rollout's open step, if it has one.
    ///
    /// The refusal fires on every occurrence; only the `warn!` of the guard
    /// that refused is on the decade schedule.
    pub(crate) fn admit_step<O: HostRow>(
        &mut self,
        obs: &O,
        reward: f32,
        next_obs: &O,
        status: EpisodeStatus,
    ) -> bool {
        if !self.reward.admit(reward) {
            return false;
        }
        let rows_finite = obs.row_is_finite(&mut self.scratch)
            && (status == EpisodeStatus::Terminated || next_obs.row_is_finite(&mut self.scratch));
        self.obs.admit(rows_finite)
    }

    /// Returns `true` if the finished rollout may be trained on: every
    /// advantage, return and stored log-probability is finite. On `false` the
    /// caller MUST discard the rollout without updating from it or copying
    /// it anywhere. Call after [`RolloutBuffer::finish`].
    ///
    /// The discard fires on every occurrence; the `warn!` fires at the 1st,
    /// 10th, 100th, … and names how many entries of each kind were non-finite.
    pub(crate) fn admit_rollout<O: Clone>(&mut self, buffer: &RolloutBuffer<O>) -> bool {
        let count = |data: &[f32]| data.iter().filter(|v| !v.is_finite()).count();
        let advantages = count(buffer.advantages());
        let returns = count(buffer.returns());
        let values = count(buffer.values());
        let log_probs = count(buffer.log_probs());
        if advantages == 0 && returns == 0 && log_probs == 0 {
            return true;
        }
        self.discarded += 1;
        if self.discarded >= self.next_warn_at {
            self.next_warn_at = self.next_warn_at.saturating_mul(10);
            tracing::warn!(
                discarded = self.discarded,
                site = self.label,
                steps = buffer.len(),
                non_finite_values = values,
                non_finite_log_probs = log_probs,
                non_finite_advantages = advantages,
                non_finite_returns = returns,
                "Non-finite rollout at {} — the whole rollout of {} step(s) was \
                 DISCARDED: no update ran on it and it was copied nowhere. It \
                 held {values} non-finite value prediction(s), {log_probs} \
                 non-finite log-probability(ies), {advantages} non-finite \
                 advantage(s) and {returns} non-finite return(s). Rewards and \
                 observations were already checked per step, so the source is \
                 a network output: a value or policy network that has \
                 diverged, or finite inputs large enough to overflow f32 in \
                 the advantage recursion. One non-finite value prediction or \
                 bootstrap reaches every earlier step of the rollout, across \
                 episode boundaries. {} rollout(s) discarded so far; this \
                 warning repeats at 1, 10, 100, … discards. A persistent \
                 source means no further update will run: lower the learning \
                 rate or rescale rewards, and restart.",
                self.label,
                buffer.len(),
                self.discarded,
            );
        }
        false
    }

    /// Steps refused for a non-finite reward.
    pub(crate) const fn dropped_transitions(&self) -> u64 {
        self.reward.dropped()
    }

    /// Steps refused for a non-finite observation row, their reward being
    /// finite.
    pub(crate) fn dropped_observations(&self) -> u64 {
        self.obs.count()
    }

    /// Rollouts discarded whole for a non-finite network output.
    pub(crate) const fn discarded_rollouts(&self) -> u64 {
        self.discarded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`super::compute_gae`] over columns of one length.
    fn compute_gae(
        rewards: &[f32],
        values: &[f32],
        terminated: &[bool],
        truncation_value: &[Option<f32>],
        last_value: f32,
        gamma: f32,
        gae_lambda: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        super::compute_gae(
            rewards,
            values,
            terminated,
            truncation_value,
            last_value,
            gamma,
            gae_lambda,
        )
        .expect("columns of one length")
    }

    /// Pushes a step the buffer has room for.
    fn push<O: Clone>(
        buf: &mut RolloutBuffer<O>,
        obs: O,
        action_row: &[f32],
        log_prob: f32,
        value: f32,
        reward: f32,
        end: StepEnd,
    ) {
        buf.push_step(obs, action_row, log_prob, value, reward, end)
            .expect("room for a step of the buffer's width");
    }

    fn host(tensor: Tensor<1>) -> Vec<f32> {
        tensor.into_data().try_into_vec::<f32>().expect("f32 data")
    }

    #[test]
    fn test_rollout_gae_matches_reference_trajectory_no_termination() {
        // 5-step rollout, no mid-rollout episode boundary.
        //
        // `values` is deliberately non-constant: a flat critic makes both the
        // advantage check and the `returns = A + V` check permutation-blind,
        // since every index carries the same V and any misalignment still
        // matches. Distinct per-step values let the positional assertions
        // below actually pin the ordering.
        let rewards = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        let values = vec![0.1, 0.4, 0.2, 0.7, 0.5];
        let term = vec![false; 5];
        let trunc = vec![None; 5];
        let last_value = 0.5_f32;
        let gamma = 0.99_f32;
        let lam = 0.95_f32;
        let (advs, rets) = compute_gae(&rewards, &values, &term, &trunc, last_value, gamma, lam);

        // Independent reference recursion, general per-step form. With no
        // termination and no truncation every mask is 1, so
        //   `$\delta[t] = r[t] + \gamma V'[t] - V[t]$`,  `$V'[t] = V[t+1]$` (`$V'$` = last_value at `$t = 4$`)
        //   A[t] = `$\delta[t] + \gamma\lambda A[t+1]$`,       `$A[5] \equiv 0$`,  `$\gamma\lambda = 0.9405$`
        // Spot values for the tail:
        //   t=4: `$\delta = 1 + 0.99 \cdot 0.5 - 0.5 = 0.995$`        → A[4] = 0.995
        //   t=3: `$\delta = 1 + 0.99 \cdot 0.5 - 0.7 = 0.795$`        → `$A[3] = 0.795 + 0.9405 \cdot 0.995$`
        //                                                     = 1.730_797_5
        let n = rewards.len();
        let mut expected = [0.0_f32; 5];
        let mut last = 0.0_f32;
        for t in (0..n).rev() {
            let next_value = if t == n - 1 {
                last_value
            } else {
                values[t + 1]
            };
            let delta = rewards[t] + gamma * next_value - values[t];
            last = delta + gamma * lam * last;
            expected[t] = last;
        }
        for (i, (a, e)) in advs.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() < 1e-6, "step {i}: {a} vs {e}");
        }
        // Positional — not set-membership — check of the returns identity.
        // `rets[t]` must equal `advs[t] + values[t]` at the *same* index t, so
        // a reversed or otherwise misaligned `returns` vector fails here.
        for t in 0..n {
            let want = advs[t] + values[t];
            assert!(
                (rets[t] - want).abs() < 1e-6,
                "step {t}: returns {} != advantage {} + value {} = {want}",
                rets[t],
                advs[t],
                values[t]
            );
        }
    }

    #[test]
    fn test_rollout_gae_handles_terminated_mid_rollout() {
        // 3-step rollout. `term[1] == true` means the transition *out of* step 1
        // terminated the episode, so the bootstrap is cut after step 1 — not
        // after step 0.
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.5, 0.5, 0.5];
        let term = vec![false, true, false];
        let trunc = vec![None, None, None];
        let (advs, rets) = compute_gae(&rewards, &values, &term, &trunc, 0.5, 0.99, 0.95);

        // Hand-computed, `$\gamma$` = 0.99, `$\lambda$` = 0.95, `$\gamma\lambda$` = 0.9405:
        //   t=2: ended = term[2] = false → V' = last_value = 0.5
        //        `$\delta_2 = 1 + 0.99 \cdot 0.5 - 0.5 = 0.995$`
        //        `$A_2 = 0.995$`
        //   t=1: ended = term[1] = true → bootstrap and recursion both cut
        //        `$\delta_1 = 1 + 0 - 0.5 = 0.5$`
        //        `$A_1 = 0.5 + 0.9405 \cdot 0 \cdot A_2 = 0.5$`
        //   t=0: ended = term[0] = false → V' = values[1] = 0.5
        //        `$\delta_0 = 1 + 0.99 \cdot 0.5 - 0.5 = 0.995$`
        //        `$A_0 = 0.995 + 0.9405 \cdot 0.5 = 0.995 + 0.47025 = 1.46525$`
        let a2 = 0.995_f32;
        let a1 = 0.5_f32;
        let a0 = 1.465_25_f32;
        assert!(
            (advs[2] - a2).abs() < 1e-5,
            "A₂ bootstraps last_value: {} vs {a2}",
            advs[2]
        );
        assert!(
            (advs[1] - a1).abs() < 1e-5,
            "A₁ is the terminal step: bootstrap zeroed, no propagation in: {} vs {a1}",
            advs[1]
        );
        assert!(
            (advs[0] - a0).abs() < 1e-5,
            "A₀ precedes the terminal step, so it bootstraps values[1] and \
             receives no λ-propagation from across the boundary: {} vs {a0}",
            advs[0]
        );
        for (t, (a, v)) in advs.iter().zip(values.iter()).enumerate() {
            assert!(
                (rets[t] - (a + v)).abs() < 1e-6,
                "returns[{t}] must equal advantage + value"
            );
        }
    }

    #[test]
    fn test_rollout_gae_bootstraps_truncation_value_mid_rollout() {
        // Same 3-step rollout as `gae_handles_terminated_mid_rollout`, but the transition out of
        // step 1 was *truncated* (a time limit fired) with V(s_continuation) = 2.0. Partial-episode
        // bootstrapping splits the two masks: step 1's delta bootstraps 2.0, while its
        // `$\lambda$`-recursion is still cut. Contrast with the terminated case, where the delta
        // gets nothing — that difference is the whole point of ADR 0048.
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.5, 0.5, 0.5];
        let term = vec![false, false, false];
        let trunc = vec![None, Some(2.0), None];
        let (advs, rets) = compute_gae(&rewards, &values, &term, &trunc, 0.5, 0.99, 0.95);

        // Hand-computed, `$\gamma$` = 0.99, `$\lambda$` = 0.95, `$\gamma\lambda$` = 0.9405:
        //   t=2: not ended → V' = last_value = 0.5
        //        `$\delta_2 = 1 + 0.99 \cdot 0.5 - 0.5 = 0.995$`
        //        `$A_2 = 0.995$`
        //   t=1: truncated → boot = 2.0 (NOT 0.0), but ended = true
        //        `$\delta_1 = 1 + 0.99 \cdot 2.0 - 0.5 = 1 + 1.98 - 0.5 = 2.48$`
        //        `$A_1 = 2.48 + 0.9405 \cdot 0 \cdot A_2 = 2.48$`
        //   t=0: not ended → V' = values[1] = 0.5
        //        `$\delta_0 = 1 + 0.99 \cdot 0.5 - 0.5 = 0.995$`
        //        `$A_0 = 0.995 + 0.9405 \cdot 2.48 = 0.995 + 2.33244 = 3.32744$`
        let a2 = 0.995_f32;
        let a1 = 2.48_f32;
        let a0 = 3.327_44_f32;
        assert!(
            (advs[2] - a2).abs() < 1e-5,
            "A₂ is unaffected by the earlier truncation: {} vs {a2}",
            advs[2]
        );
        assert!(
            (advs[1] - a1).abs() < 1e-5,
            "A₁'s delta must bootstrap V(s_continuation) = 2.0, not 0.0: {} vs {a1}",
            advs[1]
        );
        assert!(
            (advs[0] - a0).abs() < 1e-4,
            "A₀ receives no λ-propagation across the truncation boundary, but \
             A₁ itself is larger because its delta bootstrapped: {} vs {a0}",
            advs[0]
        );
        for (t, (a, v)) in advs.iter().zip(values.iter()).enumerate() {
            assert!(
                (rets[t] - (a + v)).abs() < 1e-6,
                "returns[{t}] must equal advantage + value"
            );
        }
    }

    #[test]
    fn test_rollout_gae_truncation_differs_from_termination() {
        // The same boundary at the same index, differing only in *why* the
        // episode ended, must produce different advantages. Under the old
        // `terminated || truncated` collapse these were identical.
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.5, 0.5, 0.5];
        let (term_advs, _) = compute_gae(
            &rewards,
            &values,
            &[false, true, false],
            &[None, None, None],
            0.5,
            0.99,
            0.95,
        );
        let (trunc_advs, _) = compute_gae(
            &rewards,
            &values,
            &[false, false, false],
            &[None, Some(2.0), None],
            0.5,
            0.99,
            0.95,
        );
        assert!(
            (trunc_advs[1] - term_advs[1]).abs() > 1.0,
            "truncation must not be treated as termination: {} vs {}",
            trunc_advs[1],
            term_advs[1]
        );
        // The `$\lambda$`-recursion is cut identically in both cases, so the *only* difference at
        // t=0 is the one that propagated in via `$A_1$`.
        assert!(
            trunc_advs[0] > term_advs[0],
            "the truncation bootstrap must raise the preceding advantage: {} vs {}",
            trunc_advs[0],
            term_advs[0]
        );
    }

    #[test]
    fn test_rollout_gae_terminal_final_step_zeros_bootstrap() {
        // Single-step rollout whose one transition terminated. The final step's
        // own stored status — not a separate `last_done` argument — is what
        // zeroes the bootstrap, so the supplied `last_value` is ignored.
        let (advs, _) = compute_gae(
            &[1.0],
            &[0.5],
            &[true],
            &[None],
            10.0, // would-be bootstrap; must not be used
            0.99,
            0.95,
        );
        // `$\delta_0 = 1 + 0.99 \cdot 10 \cdot 0 - 0.5 = 0.5$`
        assert!(
            (advs[0] - 0.5).abs() < 1e-6,
            "terminated final step must ignore last_value: {} vs 0.5",
            advs[0]
        );
    }

    #[test]
    fn test_rollout_gae_running_final_step_uses_last_value() {
        // Same rollout, but the episode is still `Running`, so `last_value` *is* the bootstrap:
        // `$\delta_0 = 1 + 0.99 \cdot 10 - 0.5 = 10.4$`
        let (advs, _) = compute_gae(&[1.0], &[0.5], &[false], &[None], 10.0, 0.99, 0.95);
        assert!(
            (advs[0] - 10.4).abs() < 1e-4,
            "running final step must bootstrap last_value: {} vs 10.4",
            advs[0]
        );
    }

    #[test]
    #[should_panic(expected = "capacity must be in 1..=")]
    fn test_rollout_buffer_new_rejects_zero_capacity() {
        let _: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(0, 1);
    }

    #[test]
    #[should_panic(expected = "capacity must be in 1..=")]
    fn test_rollout_buffer_new_rejects_capacity_above_ceiling() {
        let _: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(MAX_BUFFER_CAPACITY + 1, 1);
    }

    #[test]
    #[should_panic(expected = "action_dim must be in 1..=")]
    fn test_rollout_buffer_new_rejects_zero_action_dim() {
        let _: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(4, 0);
    }

    /// Neither factor is out of range on its own — both are far below
    /// [`MAX_BUFFER_CAPACITY`] — but their product is the element count handed
    /// to `Vec::with_capacity` for `action_flat`, and it is not. A guard that
    /// only checked the two arguments individually would accept this.
    #[test]
    #[should_panic(expected = "capacity * action_dim must be at most")]
    fn test_rollout_buffer_new_rejects_product_above_ceiling() {
        // Both arguments pass the per-argument checks; only the product fails.
        let capacity = MAX_BUFFER_CAPACITY / 2;
        let action_dim = 4;
        let _: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(capacity, action_dim);
    }

    /// Same defect class as above, one step further out: the product does not
    /// merely exceed the ceiling, it wraps `usize`. `capacity * action_dim`
    /// would compute a small in-range length in release and hand
    /// `Vec::with_capacity` a silently wrong allocation.
    #[test]
    #[should_panic(expected = "overflows usize")]
    fn test_rollout_buffer_new_rejects_product_overflowing_usize() {
        // 2^32 * 2^32 == 2^64: each factor is exactly at the ceiling and so
        // passes its own check, while the product wraps to 0.
        let _: RolloutBuffer<[f32; 1]> =
            RolloutBuffer::new(MAX_BUFFER_CAPACITY, MAX_BUFFER_CAPACITY);
    }

    #[test]
    fn test_rollout_buffer_last_step_ended_tracks_final_status() {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(4, 1);
        assert!(!buf.last_step_ended(), "empty buffer has no final step");
        push(&mut buf, [0.0], &[0.0], 0.0, 0.0, 0.0, StepEnd::Running);
        assert!(!buf.last_step_ended(), "running final step has not ended");
        push(
            &mut buf,
            [0.0],
            &[0.0],
            0.0,
            0.0,
            0.0,
            StepEnd::Truncated {
                bootstrap_value: 1.0,
            },
        );
        assert!(buf.last_step_ended(), "truncated final step has ended");
        push(&mut buf, [0.0], &[0.0], 0.0, 0.0, 0.0, StepEnd::Terminated);
        assert!(buf.last_step_ended(), "terminated final step has ended");
    }

    #[test]
    fn test_rollout_buffer_push_finish_and_clear() {
        let mut buf: RolloutBuffer<[f32; 2]> = RolloutBuffer::new(4, 1);
        push(
            &mut buf,
            [0.0, 0.0],
            &[0.0],
            0.0,
            0.0,
            1.0,
            StepEnd::Running,
        );
        push(
            &mut buf,
            [1.0, 1.0],
            &[1.0],
            -0.1,
            0.1,
            1.0,
            StepEnd::Running,
        );
        push(
            &mut buf,
            [2.0, 2.0],
            &[2.0],
            -0.2,
            0.2,
            1.0,
            StepEnd::Terminated,
        );
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.action_flat().len(), 3);
        buf.finish(0.0, 0.99, 0.95);
        assert_eq!(buf.advantages().len(), 3);
        assert_eq!(buf.returns().len(), 3);
        buf.clear();
        assert!(buf.is_empty());
    }

    // -------- the capacity and the push contract --------

    /// A step past the capacity is refused and stores nothing, in any column;
    /// clearing makes room again.
    #[test]
    fn test_rollout_buffer_refuses_a_step_past_its_capacity() {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(2, 2);
        push(
            &mut buf,
            [0.0],
            &[1.0, 2.0],
            0.0,
            0.0,
            0.0,
            StepEnd::Running,
        );
        push(
            &mut buf,
            [1.0],
            &[3.0, 4.0],
            0.0,
            0.0,
            0.0,
            StepEnd::Running,
        );
        for _ in 0..3 {
            let refused = buf.push_step([2.0], &[5.0, 6.0], 0.0, 0.0, 0.0, StepEnd::Terminated);
            assert_eq!(refused, Err(RolloutError::Full { capacity: 2 }));
        }
        assert_eq!(buf.len(), 2);
        assert_eq!(buf.action_flat(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(buf.log_probs().len(), 2);
        assert_eq!(buf.values().len(), 2);
        assert!(
            !buf.last_step_ended(),
            "the refused step's status is not stored"
        );
        assert_eq!(
            RolloutError::Full { capacity: 2 }.to_string(),
            "the rollout buffer already holds its capacity of 2 steps"
        );

        buf.clear();
        push(
            &mut buf,
            [2.0],
            &[5.0, 6.0],
            0.0,
            0.0,
            0.0,
            StepEnd::Running,
        );
        assert_eq!(buf.len(), 1);
    }

    /// A row of the wrong width is refused, narrower or wider, and stores
    /// nothing.
    #[test]
    fn test_rollout_buffer_refuses_an_action_row_of_another_width() {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(4, 2);
        for row in [&[1.0][..], &[1.0, 2.0, 3.0], &[]] {
            let refused = buf.push_step([0.0], row, 0.0, 0.0, 0.0, StepEnd::Running);
            assert_eq!(
                refused,
                Err(RolloutError::ActionWidth {
                    got: row.len(),
                    expected: 2
                })
            );
            assert!(buf.is_empty());
            assert_eq!(buf.action_flat(), [] as [f32; 0]);
        }
        assert_eq!(
            RolloutError::ActionWidth {
                got: 3,
                expected: 2
            }
            .to_string(),
            "the action row has 3 components and the buffer stores 2 per step"
        );
    }

    /// Only a `Running` last step can be truncated; a refused call leaves an
    /// earlier bootstrap as it was.
    #[test]
    fn test_rollout_buffer_truncates_only_a_running_last_step() {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(4, 1);
        assert_eq!(buf.truncate_last_step(1.0), Err(RolloutError::NoOpenStep));

        push(&mut buf, [0.0], &[0.0], 0.0, 0.5, 1.0, StepEnd::Running);
        assert_eq!(buf.truncate_last_step(2.0), Ok(()));
        assert!(buf.last_step_ended());
        assert_eq!(
            buf.truncate_last_step(7.0),
            Err(RolloutError::NoOpenStep),
            "it is already truncated"
        );
        buf.finish(100.0, 0.5, 0.95);
        // delta = 1 + 0.5 * 2 - 0.5: the first bootstrap, not 7 or last_value.
        assert_eq!(buf.advantages(), [1.5]);

        push(&mut buf, [0.0], &[0.0], 0.0, 0.5, 1.0, StepEnd::Terminated);
        assert_eq!(buf.truncate_last_step(2.0), Err(RolloutError::NoOpenStep));
        buf.finish(100.0, 0.5, 0.95);
        assert_eq!(buf.advantages(), [1.5, 0.5], "a terminated step stays one");
    }

    /// `finish` stores each of GAE's two results in its own column.
    #[test]
    fn test_rollout_buffer_finish_stores_advantages_and_returns_apart() {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(3, 1);
        let values = [0.25, 4.0, -2.0];
        for value in values {
            push(&mut buf, [0.0], &[0.0], 0.0, value, 1.0, StepEnd::Running);
        }
        buf.finish(0.5, 0.99, 0.95);
        let (advantages, returns) =
            compute_gae(&[1.0; 3], &values, &[false; 3], &[None; 3], 0.5, 0.99, 0.95);
        assert_eq!(buf.advantages(), advantages);
        assert_eq!(buf.returns(), returns);
        assert_ne!(advantages, returns);
    }

    // -------- the epoch order --------

    /// One epoch's order holds every stored step once, is a function of the
    /// seed, and differs between seeds.
    #[test]
    fn test_rollout_buffer_indices_shuffled_is_a_seeded_permutation() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(32, 1);
        assert_eq!(
            buf.indices_shuffled(&mut StdRng::seed_from_u64(0)),
            [] as [usize; 0]
        );
        for _ in 0..17 {
            push(&mut buf, [0.0], &[0.0], 0.0, 0.0, 0.0, StepEnd::Running);
        }
        let mut orders = Vec::new();
        for seed in 0..4_u64 {
            let order = buf.indices_shuffled(&mut StdRng::seed_from_u64(seed));
            let again = buf.indices_shuffled(&mut StdRng::seed_from_u64(seed));
            assert_eq!(order, again, "seed {seed}");
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..17).collect::<Vec<usize>>(), "seed {seed}");
            orders.push(order);
        }
        assert_ne!(orders[0], orders[1]);
        assert_ne!(orders[0], (0..17).collect::<Vec<usize>>());
    }

    // -------- minibatches --------

    /// A finished rollout of four steps whose every stored number is distinct,
    /// across steps and across columns.
    fn distinct() -> RolloutBuffer<MaskObservation> {
        let mut buf: RolloutBuffer<MaskObservation> = RolloutBuffer::new(4, 2);
        for step in 0..4_u8 {
            let s = f32::from(step);
            push(
                &mut buf,
                row([10.0 + s, 20.0 + s]),
                &[30.0 + s, 40.0 + s],
                -50.0 - s,
                60.0 + s,
                70.0 + s,
                StepEnd::Running,
            );
        }
        buf.finish(0.5, 0.99, 0.95);
        buf
    }

    /// Row `k` of every field is step `indices[k]`, and each field is its own
    /// column. The indices are out of order and one repeats.
    #[test]
    fn test_rollout_buffer_minibatch_gathers_each_column_at_the_indices() {
        let buf = distinct();
        let indices = [2_usize, 0, 3, 2];
        let batch = buf
            .minibatch::<2>(&indices, &Device::flex())
            .expect("a finished rollout and stored indices");
        let at = |column: &[f32]| indices.iter().map(|&i| column[i]).collect::<Vec<f32>>();

        assert_eq!(batch.obs.dims(), [4, 2]);
        let obs = batch
            .obs
            .into_data()
            .try_into_vec::<f32>()
            .expect("f32 data");
        assert_eq!(obs, [12.0, 22.0, 10.0, 20.0, 13.0, 23.0, 12.0, 22.0]);
        assert_eq!(
            batch.action_flat,
            [32.0, 42.0, 30.0, 40.0, 33.0, 43.0, 32.0, 42.0]
        );
        assert_eq!(host(batch.log_probs), [-52.0, -50.0, -53.0, -52.0]);
        assert_eq!(host(batch.values), [62.0, 60.0, 63.0, 62.0]);
        assert_eq!(host(batch.returns), at(buf.returns()));
        assert_eq!(host(batch.advantages), at(buf.advantages()));
        assert_ne!(at(buf.returns()), at(buf.advantages()));
    }

    /// The first index that names no stored step is reported, with the
    /// number of steps held.
    #[test]
    fn test_rollout_buffer_minibatch_refuses_an_index_it_does_not_hold() {
        let buf = distinct();
        let device = Device::flex();
        assert!(buf.minibatch::<2>(&[3], &device).is_ok());
        for (indices, index) in [
            (&[4_usize][..], 4),
            (&[0, 9, 1, 7], 9),
            (&[usize::MAX], usize::MAX),
        ] {
            assert_eq!(
                buf.minibatch::<2>(indices, &device).err(),
                Some(RolloutError::IndexOutOfRange { index, len: 4 }),
            );
        }
        assert_eq!(
            RolloutError::IndexOutOfRange { index: 9, len: 4 }.to_string(),
            "index 9 is out of range for a buffer of 4 steps"
        );
    }

    /// No minibatch before `finish`, nor after a step pushed since: the
    /// advantages would not cover the stored steps.
    #[test]
    fn test_rollout_buffer_minibatch_needs_a_finished_rollout() {
        let device = Device::flex();
        let mut buf: RolloutBuffer<MaskObservation> = RolloutBuffer::new(4, 1);
        let step = |buf: &mut RolloutBuffer<MaskObservation>| {
            push(
                buf,
                row(FINITE_ROW),
                &[0.0],
                0.0,
                0.5,
                1.0,
                StepEnd::Running,
            );
        };
        step(&mut buf);
        step(&mut buf);
        assert_eq!(
            buf.minibatch::<2>(&[0], &device).err(),
            Some(RolloutError::NotFinished {
                steps: 2,
                advantages: 0
            })
        );
        buf.finish(0.5, 0.99, 0.95);
        assert!(buf.minibatch::<2>(&[0, 1], &device).is_ok());
        step(&mut buf);
        assert_eq!(
            buf.minibatch::<2>(&[0], &device).err(),
            Some(RolloutError::NotFinished {
                steps: 3,
                advantages: 2
            })
        );

        // A truncation changes what the advantages are computed from and not
        // how many there are, so it discards them; a refused one does not.
        buf.finish(0.5, 0.99, 0.95);
        buf.truncate_last_step(2.0).expect("a Running last step");
        assert_eq!(
            buf.minibatch::<2>(&[0], &device).err(),
            Some(RolloutError::NotFinished {
                steps: 3,
                advantages: 0
            })
        );
        assert_eq!(buf.returns(), [] as [f32; 0]);
        buf.finish(0.5, 0.99, 0.95);
        assert_eq!(buf.truncate_last_step(2.0), Err(RolloutError::NoOpenStep));
        assert!(buf.minibatch::<2>(&[0, 1, 2], &device).is_ok());
        assert_eq!(
            RolloutError::NotFinished {
                steps: 3,
                advantages: 2
            }
            .to_string(),
            "the buffer holds 3 steps and advantages for 2; call finish first"
        );
    }

    // -------- GAE at its boundaries --------

    /// At `$\gamma = 0$` nothing after a step counts: the advantage is
    /// `r - V`, whatever `$\lambda$`, the bootstrap or the episode ends say,
    /// and the return is the reward.
    #[test]
    fn test_rollout_gae_at_gamma_zero_is_reward_minus_value() {
        let rewards = [1.0, -2.0, 0.5, 4.0];
        let values = [0.25, 3.0, -1.0, 0.75];
        for lam in [0.0, 0.95, 1.0] {
            let (advantages, returns) = compute_gae(
                &rewards,
                &values,
                &[false, true, false, false],
                &[None, None, Some(50.0), None],
                1000.0,
                0.0,
                lam,
            );
            assert_eq!(advantages, [0.75, -5.0, 1.5, 3.25], "lambda {lam}");
            assert_eq!(returns, rewards, "lambda {lam}");
        }
    }

    /// At `$\lambda = 0$` the advantage is the one-step TD residual
    /// `$r_t + \gamma V_{t+1} - V_t$`.
    #[test]
    fn test_rollout_gae_at_lambda_zero_is_the_one_step_residual() {
        let (advantages, _) = compute_gae(
            &[1.0, 2.0, 3.0],
            &[4.0, 8.0, 16.0],
            &[false; 3],
            &[None; 3],
            32.0,
            0.5,
            0.0,
        );
        assert_eq!(advantages, [1.0, 2.0, 3.0]);
        // The same rollout at a `$\lambda$` above zero carries later residuals back.
        let (carried, _) = compute_gae(
            &[1.0, 2.0, 3.0],
            &[4.0, 8.0, 16.0],
            &[false; 3],
            &[None; 3],
            32.0,
            0.5,
            0.5,
        );
        assert_eq!(carried, [1.6875, 2.75, 3.0]);
    }

    /// At `$\gamma = \lambda = 1$` the return is the Monte-Carlo one: every
    /// later reward plus the bootstrap. The values cancel out of it.
    #[test]
    fn test_rollout_gae_at_gamma_and_lambda_one_is_the_monte_carlo_return() {
        let values = [0.5, -3.0, 7.0, 2.0];
        let (advantages, returns) = compute_gae(
            &[1.0, 2.0, 4.0, 8.0],
            &values,
            &[false; 4],
            &[None; 4],
            16.0,
            1.0,
            1.0,
        );
        assert_eq!(returns, [31.0, 30.0, 28.0, 24.0]);
        assert_eq!(advantages, [30.5, 33.0, 21.0, 22.0]);

        // An episode that terminates at step 1 stops the sum there.
        let (_, cut) = compute_gae(
            &[1.0, 2.0, 4.0, 8.0],
            &values,
            &[false, true, false, false],
            &[None; 4],
            16.0,
            1.0,
            1.0,
        );
        assert_eq!(cut, [3.0, 2.0, 28.0, 24.0]);
    }

    /// A rollout of no steps has no advantages and is not an error.
    #[test]
    fn test_rollout_gae_of_an_empty_rollout_is_empty() {
        let (advantages, returns) = compute_gae(&[], &[], &[], &[], 3.0, 0.99, 0.95);
        assert_eq!(advantages, [] as [f32; 0]);
        assert_eq!(returns, [] as [f32; 0]);

        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(4, 1);
        buf.finish(3.0, 0.99, 0.95);
        assert_eq!(buf.advantages(), [] as [f32; 0]);
    }

    /// Each column is compared with the rewards, and the error names the
    /// pair and both lengths.
    #[test]
    fn test_rollout_gae_refuses_columns_of_unequal_length() {
        let gae = |values: usize, terminated: usize, truncation: usize| {
            super::compute_gae(
                &[1.0; 3],
                &vec![0.5; values],
                &vec![false; terminated],
                &vec![None; truncation],
                0.5,
                0.99,
                0.95,
            )
        };
        assert!(gae(3, 3, 3).is_ok());
        let cases = [
            (gae(2, 3, 3), "values", 2),
            (gae(3, 4, 3), "terminated", 4),
            (gae(3, 3, 0), "truncation_value", 0),
        ];
        for (result, right, right_len) in cases {
            assert_eq!(
                result,
                Err(LengthMismatch {
                    left: "rewards",
                    left_len: 3,
                    right,
                    right_len
                })
            );
        }
        assert_eq!(
            gae(2, 3, 3).expect_err("unequal").to_string(),
            "rewards has 3 entries and values has 2"
        );
    }

    // -------- non-finite data (ADR 0113) --------

    /// Why a rollout cannot be repaired after GAE has run: one `NaN` reward
    /// reaches every earlier step, and an episode boundary does not stop it.
    /// The cut at step 1 multiplies the carried term by zero, and
    /// `0 * NaN` is `NaN`. Steps after the `NaN` stay finite.
    #[test]
    fn test_rollout_gae_carries_a_nan_reward_across_an_episode_boundary() {
        let rewards = [1.0, 1.0, 1.0, f32::NAN, 1.0, 1.0];
        let values = [0.5; 6];
        let terminated = [false, true, false, false, false, false];
        let truncation = [None; 6];
        let (advantages, returns) =
            compute_gae(&rewards, &values, &terminated, &truncation, 0.7, 0.99, 0.95);
        let finite: Vec<bool> = advantages.iter().map(|a| a.is_finite()).collect();
        assert_eq!(finite, [false, false, false, false, true, true]);
        assert!(returns[0].is_nan() && returns[1].is_nan());
    }

    use crate::test_support::{FINITE_ROW, MaskObservation, NAN_ROW, NEXT_ROW};

    fn row(values: [f32; 2]) -> MaskObservation {
        MaskObservation::new(values)
    }

    #[test]
    fn test_rollout_guard_admits_a_finite_step_and_counts_nothing() {
        let mut guard = RolloutGuard::new("test/rollout");
        for status in [
            EpisodeStatus::Running,
            EpisodeStatus::Truncated,
            EpisodeStatus::Terminated,
        ] {
            assert!(guard.admit_step(&row(FINITE_ROW), -3.5, &row(NEXT_ROW), status));
        }
        assert_eq!(guard.dropped_transitions(), 0);
        assert_eq!(guard.dropped_observations(), 0);
    }

    /// Every non-finite reward is refused, on every occurrence, and counted
    /// as a dropped transition only, whatever the observation holds.
    #[test]
    fn test_rollout_guard_refuses_each_non_finite_reward() {
        let mut guard = RolloutGuard::new("test/rollout");
        let rewards = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for (seen, reward) in rewards.into_iter().enumerate() {
            assert!(!guard.admit_step(
                &row(FINITE_ROW),
                reward,
                &row(NEXT_ROW),
                EpisodeStatus::Running
            ));
            assert_eq!(guard.dropped_transitions(), seen as u64 + 1);
        }
        assert!(!guard.admit_step(
            &row(NAN_ROW),
            f32::NAN,
            &row(NAN_ROW),
            EpisodeStatus::Running
        ));
        assert_eq!(guard.dropped_transitions(), 4);
        assert_eq!(
            guard.dropped_observations(),
            0,
            "the reward is checked first"
        );
    }

    /// The step's own observation must be finite. Its next observation must
    /// be too, except on a terminated step, which bootstraps nothing: that
    /// exception keeps a diverged environment's last step (ADR 0106).
    #[test]
    fn test_rollout_guard_needs_the_next_observation_unless_the_step_terminated() {
        let cases = [
            (NAN_ROW, NEXT_ROW, EpisodeStatus::Running, false),
            (NAN_ROW, NEXT_ROW, EpisodeStatus::Terminated, false),
            (FINITE_ROW, NAN_ROW, EpisodeStatus::Running, false),
            (FINITE_ROW, NAN_ROW, EpisodeStatus::Truncated, false),
            (FINITE_ROW, NAN_ROW, EpisodeStatus::Terminated, true),
        ];
        for (obs, next_obs, status, admitted) in cases {
            let mut guard = RolloutGuard::new("test/rollout");
            assert_eq!(
                guard.admit_step(&row(obs), 1.0, &row(next_obs), status),
                admitted,
                "obs {obs:?}, next_obs {next_obs:?}, {status:?}"
            );
            assert_eq!(guard.dropped_observations(), u64::from(!admitted));
            assert_eq!(guard.dropped_transitions(), 0);
        }
    }

    /// A finished rollout of `values` and `log_probs`, every reward `1.0`.
    fn finished(values: [f32; 3], log_probs: [f32; 3]) -> RolloutBuffer<[f32; 1]> {
        let mut buf: RolloutBuffer<[f32; 1]> = RolloutBuffer::new(3, 1);
        for (value, log_prob) in values.into_iter().zip(log_probs) {
            push(
                &mut buf,
                [0.0],
                &[0.0],
                log_prob,
                value,
                1.0,
                StepEnd::Running,
            );
        }
        buf.finish(0.5, 0.99, 0.95);
        buf
    }

    /// A rollout is refused for a non-finite value prediction, which reaches
    /// the advantages, and for a non-finite log-probability, which does not:
    /// each is checked. The discard is counted on every occurrence.
    #[test]
    fn test_rollout_guard_refuses_a_rollout_with_a_non_finite_network_output() {
        let mut guard = RolloutGuard::new("test/rollout");
        assert!(guard.admit_rollout(&finished([0.1, 0.2, 0.3], [-0.7, -0.6, -0.5])));
        assert_eq!(guard.discarded_rollouts(), 0);

        let bad_value = finished([0.1, f32::NAN, 0.3], [-0.7, -0.6, -0.5]);
        assert!(!guard.admit_rollout(&bad_value));
        let bad_log_prob = finished([0.1, 0.2, 0.3], [-0.7, f32::NEG_INFINITY, -0.5]);
        assert!(bad_log_prob.advantages().iter().all(|a| a.is_finite()));
        assert!(!guard.admit_rollout(&bad_log_prob));
        assert!(!guard.admit_rollout(&bad_log_prob));
        assert_eq!(guard.discarded_rollouts(), 3);
    }
}
