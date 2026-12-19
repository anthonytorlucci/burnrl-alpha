//! Driving an agent through its [`Agent`] hooks the way a driver does, with an
//! environment ([`drive`]) or with each step's data given outright
//! ([`show`]), and checking the counters it then reports.

use rand::rngs::StdRng;
use rlevo_core::agent::{Agent, Transition};
use rlevo_core::base::Action;
use rlevo_core::environment::{Environment, EpisodeStatus};
use rlevo_core::fitness::Metric;

use super::fixtures::{MaskEnv, MaskObservation, OBS_DIM};

/// Steps `env` through `agent`'s [`Agent`] hooks for `steps` steps, the way a
/// driver does: act, step, show the transition with the environment's status
/// unchanged, end an episode that finished, and reset only while steps remain.
pub(crate) fn drive<E, A>(env: &mut E, agent: &mut A, steps: usize, rng: &mut StdRng)
where
    E: Environment,
    A: Agent<E::ObservationType, E::ActionType>,
{
    let mut obs = env.reset().expect("reset").observation;
    for step in 0..steps {
        let action = agent.act(&obs, rng);
        let snap = env.step(action.clone()).expect("step");
        agent.on_transition(
            Transition {
                obs: &obs,
                action: &action,
                reward: snap.reward.value(),
                next_obs: &snap.observation,
                status: snap.status,
            },
            rng,
        );
        if snap.status.is_done() {
            agent.on_episode_end(snap.status);
            if step + 1 < steps {
                obs = env.reset().expect("reset").observation;
            }
        } else {
            obs = snap.observation;
        }
    }
}

/// Steps [`exercise_counters`] drives before its non-finite inputs.
const COUNTER_STEPS: usize = 12;

/// Drives `agent` through its [`Agent`] hooks so that the counters an
/// off-policy agent reports through [`Agent::emit_metrics`] each move by a
/// different amount: [`drive`] over [`COUNTER_STEPS`] steps whose second
/// reward is `NaN` (one dropped transition), then two transitions whose
/// observation is `NaN` (two dropped observations), then three actions on a
/// `NaN` observation (three degenerate selections).
pub(crate) fn exercise_counters<Act, G>(agent: &mut G, env: MaskEnv<Act>, rng: &mut StdRng)
where
    Act: Action + Clone,
    G: Agent<MaskObservation, Act>,
{
    let mut env = env.with_nan_reward_at(2);
    drive(&mut env, agent, COUNTER_STEPS, rng);
    let finite = MaskObservation::new([0.5, 0.5]);
    let nan = MaskObservation::new([f32::NAN, 0.5]);
    for _ in 0..2 {
        let action = agent.act(&finite, rng);
        agent.on_transition(
            Transition {
                obs: &nan,
                action: &action,
                reward: 1.0,
                next_obs: &finite,
                status: EpisodeStatus::Running,
            },
            rng,
        );
    }
    for _ in 0..3 {
        let _ = agent.act(&nan, rng);
    }
}

/// A finite observation row for [`show`].
pub(crate) const FINITE_ROW: [f32; OBS_DIM] = [0.1, -0.2];
/// A second finite observation row for [`show`], used as a next observation.
pub(crate) const NEXT_ROW: [f32; OBS_DIM] = [0.3, 0.4];
/// An observation row holding a `NaN`.
pub(crate) const NAN_ROW: [f32; OBS_DIM] = [f32::NAN, 0.5];

/// Shows `agent` one training step through its [`Agent`] hooks, with every
/// datum of the step given outright: no environment is involved, so a test
/// can put a non-finite value exactly where it wants one.
pub(crate) fn show<Act, G>(
    agent: &mut G,
    rng: &mut StdRng,
    obs: [f32; OBS_DIM],
    reward: f32,
    next_obs: [f32; OBS_DIM],
    status: EpisodeStatus,
) where
    G: Agent<MaskObservation, Act>,
{
    let obs = MaskObservation::new(obs);
    let next_obs = MaskObservation::new(next_obs);
    let action = agent.act(&obs, rng);
    agent.on_transition(
        Transition {
            obs: &obs,
            action: &action,
            reward,
            next_obs: &next_obs,
            status,
        },
        rng,
    );
}

/// Drives an on-policy agent whose rollout is **four** steps so that the
/// counters it reports through [`Agent::emit_metrics`] each end on a
/// different count.
///
/// Sixteen steps, of which three carry a `NaN` reward and one a `NaN` next
/// observation: twelve are stored, making three rollouts that train. Then
/// eight steps whose reward is `f32::MAX`, which overflows the advantage
/// recursion: two rollouts, both discarded. Then four actions asked for on
/// a `NaN` observation, with no step taken. That leaves 24 environment
/// steps, 5 iterations, 3 dropped transitions, 1 dropped observation,
/// 2 discarded rollouts, 4 degenerate action selections, and no skipped
/// update.
pub(crate) fn exercise_rollout_counters<Act, G>(agent: &mut G, rng: &mut StdRng)
where
    G: Agent<MaskObservation, Act>,
{
    for step in 0..16 {
        let (reward, next_obs) = match step {
            1 | 6 | 11 => (f32::NAN, NEXT_ROW),
            8 => (1.0, NAN_ROW),
            _ => (1.0, NEXT_ROW),
        };
        show(
            agent,
            rng,
            FINITE_ROW,
            reward,
            next_obs,
            EpisodeStatus::Running,
        );
    }
    for _ in 0..8 {
        show(
            agent,
            rng,
            FINITE_ROW,
            f32::MAX,
            NEXT_ROW,
            EpisodeStatus::Running,
        );
    }
    let nan = MaskObservation::new(NAN_ROW);
    for _ in 0..4 {
        let _ = agent.act(&nan, rng);
    }
}

/// Asserts that `metrics` are exactly `expected`, in order: each a
/// [`Metric::Counter`] named `rl/` and the expected name, with the expected
/// count.
///
/// The expected counts must differ from one another, or two counters
/// reported under each other's names would pass.
pub(crate) fn assert_rl_counters(metrics: &[Metric], expected: &[(&str, u64)]) {
    let reported: Vec<(String, u64)> = metrics
        .iter()
        .map(|metric| match metric {
            Metric::Counter { name, count } => (name.clone(), *count),
            other => panic!("every metric an agent reports is a counter, got {other:?}"),
        })
        .collect();
    let wanted: Vec<(String, u64)> = expected
        .iter()
        .map(|&(name, count)| (format!("rl/{name}"), count))
        .collect();
    assert_eq!(reported, wanted);
    let mut counts: Vec<u64> = expected.iter().map(|&(_, count)| count).collect();
    counts.sort_unstable();
    counts.dedup();
    assert_eq!(
        counts.len(),
        expected.len(),
        "each counter needs a count of its own, or a swap would pass: {expected:?}"
    );
}
