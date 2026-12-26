//! [`Frozen`] — adapts a [`StatefulPolicy`] into an [`Agent`] for evaluation.
//!
//! An evolved policy implements [`StatefulPolicy<Obs, Act>`], whose hidden
//! state is threaded by the caller so one decoded module or parallel rollout
//! workers can evaluate without `&mut self`. The evaluation harness drives
//! [`Agent<Obs, Act>`], which owns its per-episode state. [`Frozen`] bridges
//! the two seams without naming any Burn type or device (ADR 0119).

use std::fmt;
use std::marker::PhantomData;

use rlevo_core::agent::Agent;
use rlevo_core::environment::EpisodeStatus;
use rlevo_core::rand::Rng;

use crate::policy::StatefulPolicy;

/// Wraps any [`StatefulPolicy<Obs, Act>`] as a non-learning [`Agent<Obs, Act>`].
///
/// Use `Frozen` to evaluate an evolved policy through `rlevo-harness`
/// (`Evaluator::run_suite` / `EpisodicTrial`) or any other `Agent` driver.
///
/// # Hidden-state lifecycle
///
/// - [`Frozen::new`] does not call [`StatefulPolicy::reset`]; the hidden state
///   is initialized lazily on the first [`Agent::act`] call of each episode.
/// - [`Agent::act`] threads the hidden state across steps and ignores the
///   driver's RNG (the wrapped policy is deterministic).
/// - Both [`Agent::on_episode_end`] and [`Agent::set_training`] clear the
///   stored hidden state so no recurrent state leaks across episodes or phase
///   transitions.
/// - [`Agent::on_transition`] and [`Agent::emit_metrics`] keep their defaults.
///
/// `Frozen` carries no device: a policy that constructs tensors derives the
/// device from its own weights, as [`StatefulPolicy`] requires (ADR 0091,
/// ADR 0119).
///
/// # Examples
///
/// ```
/// use rlevo_core::agent::Agent;
/// use rlevo_core::environment::EpisodeStatus;
/// use rlevo_core::rand::SeedableRng;
/// use rlevo_core::rand::rngs::StdRng;
/// use rlevo_hybrid::{Frozen, StatefulPolicy};
///
/// struct StepCounter;
///
/// impl StatefulPolicy<(), usize> for StepCounter {
///     type Hidden = usize;
///
///     fn reset(&self) -> usize {
///         0
///     }
///
///     fn act(&self, hidden: &mut usize, _obs: &()) -> usize {
///         let step = *hidden;
///         *hidden += 1;
///         step
///     }
/// }
///
/// let mut agent = Frozen::new(StepCounter);
/// let mut rng = StdRng::seed_from_u64(0);
/// assert_eq!(agent.act(&(), &mut rng), 0);
/// assert_eq!(agent.act(&(), &mut rng), 1);
/// agent.on_episode_end(EpisodeStatus::Terminated);
/// assert_eq!(agent.act(&(), &mut rng), 0);
/// ```
pub struct Frozen<M, Obs, Act>
where
    M: StatefulPolicy<Obs, Act>,
{
    policy: M,
    hidden: Option<M::Hidden>,
    _marker: PhantomData<fn(&Obs) -> Act>,
}

impl<M, Obs, Act> fmt::Debug for Frozen<M, Obs, Act>
where
    M: StatefulPolicy<Obs, Act> + fmt::Debug,
    M::Hidden: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frozen")
            .field("policy", &self.policy)
            .field("hidden", &self.hidden)
            .finish()
    }
}

impl<M, Obs, Act> Clone for Frozen<M, Obs, Act>
where
    M: StatefulPolicy<Obs, Act> + Clone,
    M::Hidden: Clone,
{
    fn clone(&self) -> Self {
        Self {
            policy: self.policy.clone(),
            hidden: self.hidden.clone(),
            _marker: PhantomData,
        }
    }
}

impl<M, Obs, Act> Frozen<M, Obs, Act>
where
    M: StatefulPolicy<Obs, Act>,
{
    /// Wrap `policy` as a frozen [`Agent`].
    ///
    /// Does not allocate or initialize hidden state eagerly; the first
    /// [`Agent::act`] call invokes [`StatefulPolicy::reset`].
    #[must_use]
    pub fn new(policy: M) -> Self {
        Self {
            policy,
            hidden: None,
            _marker: PhantomData,
        }
    }

    /// Borrow the wrapped policy.
    #[must_use]
    pub fn policy(&self) -> &M {
        &self.policy
    }

    /// Unwrap and return the inner policy, discarding any transient hidden
    /// state.
    #[must_use]
    pub fn into_inner(self) -> M {
        self.policy
    }
}

impl<M, Obs, Act> Agent<Obs, Act> for Frozen<M, Obs, Act>
where
    M: StatefulPolicy<Obs, Act>,
{
    fn act(&mut self, obs: &Obs, _rng: &mut dyn Rng) -> Act {
        let hidden = self.hidden.get_or_insert_with(|| self.policy.reset());
        self.policy.act(hidden, obs)
    }

    fn on_episode_end(&mut self, _status: EpisodeStatus) {
        self.hidden = None;
    }

    fn set_training(&mut self, _training: bool) {
        self.hidden = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rlevo_core::rand::SeedableRng;
    use rlevo_core::rand::rngs::StdRng;

    use super::*;

    /// Stateful policy whose action is `(hidden + obs)` and increments `hidden`
    /// by 1 each step, while counting `reset()` invocations.
    #[derive(Debug, Clone)]
    struct CountingPolicy {
        resets: Arc<AtomicUsize>,
    }

    impl CountingPolicy {
        fn new() -> (Self, Arc<AtomicUsize>) {
            let resets = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    resets: Arc::clone(&resets),
                },
                resets,
            )
        }
    }

    impl StatefulPolicy<usize, usize> for CountingPolicy {
        type Hidden = usize;

        fn reset(&self) -> usize {
            self.resets.fetch_add(1, Ordering::Relaxed);
            0
        }

        fn act(&self, hidden: &mut usize, obs: &usize) -> usize {
            let out = *hidden + *obs;
            *hidden += 1;
            out
        }
    }

    #[test]
    fn lazy_reset_on_first_act_not_in_new() {
        let (policy, resets) = CountingPolicy::new();
        let mut agent = Frozen::new(policy);
        let mut rng = StdRng::seed_from_u64(0);

        assert_eq!(
            resets.load(Ordering::Relaxed),
            0,
            "Frozen::new must not call StatefulPolicy::reset eagerly"
        );
        assert_eq!(agent.act(&10, &mut rng), 10);
        assert_eq!(
            resets.load(Ordering::Relaxed),
            1,
            "first act must lazily call reset once"
        );
        assert_eq!(agent.act(&10, &mut rng), 11);
        assert_eq!(agent.act(&10, &mut rng), 12);
        assert_eq!(
            resets.load(Ordering::Relaxed),
            1,
            "subsequent acts in the same episode must reuse hidden state"
        );
    }

    #[test]
    fn on_episode_end_clears_hidden_for_terminated_and_truncated() {
        let (policy, resets) = CountingPolicy::new();
        let mut agent = Frozen::new(policy);
        let mut rng = StdRng::seed_from_u64(1);

        for (ep, status) in [
            (0_usize, EpisodeStatus::Terminated),
            (1, EpisodeStatus::Truncated),
        ] {
            assert_eq!(
                agent.act(&0, &mut rng),
                0,
                "episode {ep}: step 0 should see fresh hidden = 0"
            );
            assert_eq!(
                agent.act(&0, &mut rng),
                1,
                "episode {ep}: step 1 should see threaded hidden = 1"
            );
            agent.on_episode_end(status);
        }
        assert_eq!(
            agent.act(&0, &mut rng),
            0,
            "after Truncated episode end, next act must start from fresh hidden = 0"
        );
        assert_eq!(resets.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn set_training_clears_hidden_mid_episode() {
        let (policy, resets) = CountingPolicy::new();
        let mut agent = Frozen::new(policy);
        let mut rng = StdRng::seed_from_u64(2);

        assert_eq!(agent.act(&0, &mut rng), 0);
        assert_eq!(agent.act(&0, &mut rng), 1);

        agent.set_training(false);
        assert_eq!(
            agent.act(&0, &mut rng),
            0,
            "set_training(false) must clear mid-episode hidden state"
        );
        assert_eq!(agent.act(&0, &mut rng), 1);

        agent.set_training(true);
        assert_eq!(
            agent.act(&0, &mut rng),
            0,
            "set_training(true) must clear mid-episode hidden state"
        );
        assert_eq!(resets.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn act_ignores_rng_and_matches_direct_stateful_policy() {
        let (p1, _) = CountingPolicy::new();
        let (p2, _) = CountingPolicy::new();
        let (p_ref, _) = CountingPolicy::new();
        let mut a1 = Frozen::new(p1);
        let mut a2 = Frozen::new(p2);
        let mut rng1 = StdRng::seed_from_u64(7);
        let mut rng2 = StdRng::seed_from_u64(99_999);
        let mut ref_hidden = p_ref.reset();

        for obs in [3_usize, 1, 4, 1, 5] {
            let expected = p_ref.act(&mut ref_hidden, &obs);
            assert_eq!(
                a1.act(&obs, &mut rng1),
                expected,
                "Frozen must match direct StatefulPolicy"
            );
            assert_eq!(
                a2.act(&obs, &mut rng2),
                expected,
                "Frozen must ignore driver RNG"
            );
        }
        assert_eq!(a1.policy().resets.load(Ordering::Relaxed), 1);
        let inner = a1.into_inner();
        assert_eq!(inner.resets.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn reactive_policy_with_unit_hidden_works() {
        #[derive(Debug, Clone)]
        struct Threshold(f32);
        impl StatefulPolicy<f32, bool> for Threshold {
            type Hidden = ();
            fn reset(&self) {}
            fn act(&self, _hidden: &mut (), obs: &f32) -> bool {
                *obs > self.0
            }
        }

        let mut agent = Frozen::new(Threshold(0.5));
        let mut rng = StdRng::seed_from_u64(0);
        assert!(!agent.act(&0.2, &mut rng));
        assert!(agent.act(&0.8, &mut rng));
        agent.on_episode_end(EpisodeStatus::Terminated);
        assert!(agent.act(&0.9, &mut rng));
    }
}
