# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- **`Frozen<M, Obs, Act>` policy-to-agent bridge and parallel CRN rollout scoring**
  (`rlevo-hybrid`, `rlevo-evolution`; ADR 0119):
  - Added `rlevo_hybrid::Frozen<M, Obs, Act>` (`rlevo_hybrid::frozen`), a
    device-free, Burn-free `Agent<Obs, Act>` adapter over any
    `StatefulPolicy<Obs, Act>` with lazy `reset()` on first `act` and
    hidden-state clearing on both `on_episode_end` and `set_training`, enabling
    evolved policies to be evaluated through `Evaluator::run_suite`.
  - `ModuleEvalFn` now scores unflattened population modules in parallel over
    `rayon` by default via `into_par_iter().enumerate()` (requiring `M: Send`
    only, never `M: Sync`), with `with_parallel(bool)` and `is_parallel()`
    exposed on both `ModuleEvalFn` and `RolloutFitness`.
  - Added `SeedPurpose::Rollout` in `rlevo_evolution::rng` for stateless Common
    Random Numbers `(seed, episode_idx)` episode seeding in `RolloutFitness`,
    guaranteeing parallel-vs-sequential bit-equality and replay determinism.
- **Co-evolutionary population fitness fans** (`rlevo_evolution::coevolution`):
  `CoEAMetrics` now carries each population's five-number Tukey spread in the
  objective's natural sense (`fitness_a_{whisker_lo,q25,median,q75,whisker_hi}`
  and `fitness_b_{whisker_lo,q25,median,q75,whisker_hi}`, with matching
  wire-format constants `FITNESS_A_*` and `FITNESS_B_*`), populated by both
  `CompetitiveCoEA` and `CooperativeCoEA` and emitted through
  `CoEvolutionaryLoop`'s `GenerationProbe::emit_metrics` as
  `coea/fitness_a/{whisker_lo,q25,median,q75,whisker_hi}` and
  `coea/fitness_b/{whisker_lo,q25,median,q75,whisker_hi}` so `rlevo-rerun`
  draws a population fan per population per trial automatically.
- **All six off-policy RL agents emit per-update `rlevo::update` telemetry**
  (`rlevo_reinforcement_learning`): `DqnAgent`, `C51Agent`, `QrDqnAgent`,
  `DdpgAgent`, `Td3Agent`, and `SacAgent` now log one `tracing::info!` event
  at `rlevo_core::fitness::UPDATE_TARGET` per applied `learn_step`, carrying
  `step` and `rl/*` scalars matching each agent's `LearnOutcome` (plus
  `rl/epsilon` on DQN, C51, and QR-DQN). Optional delayed-update fields
  (`rl/actor_loss` on DDPG/TD3/SAC and `rl/entropy` on SAC) are omitted on
  critic-only iterations rather than logged as `0.0`, and warm-up or skipped
  updates emit no event (`UpdateLayer` in `rlevo-rerun` records these curves
  automatically alongside PPO and PPG).
- **`Serialize` and `Deserialize` across all `rlevo-reinforcement-learning`
  configs and `TargetUpdate`**: `TargetUpdate` serializes as a flat
  `{ tau, every }` wire representation and routes `Deserialize` through
  `TargetUpdate::try_polyak` via `TryFrom` (rejecting invalid `tau` or
  `every == 0` at deserialization time). All eight RL training configs
  (`DqnTrainingConfig`, `C51TrainingConfig`, `QrDqnTrainingConfig`,
  `DdpgTrainingConfig`, `Td3TrainingConfig`, `SacTrainingConfig`,
  `PpoTrainingConfig`, `PpgConfig`) and all nine network/head `*Config`
  structs now derive `Serialize, Deserialize`.
- **`SacAgent::skipped_alpha_updates` and `rl/skipped_alpha_updates`**
  (`rlevo_reinforcement_learning::algorithms::sac`): replaces `LogAlpha`'s
  three one-shot `bool` latches with ADR 0072 decade-scheduled skip counters
  ($1, 10, 100, \dots$) and surfaces the aggregate count on `SacAgent` and
  through `Agent::emit_metrics` (ADR 0118).
- **`PpgAuxValueHead::aux_value_and_logits`**
  (`rlevo_reinforcement_learning::algorithms::ppg::ppg_policy`): additive
  provided method computing auxiliary values and policy logits in a single
  forward pass; overridden on `PpgCategoricalPolicyHead` to run the shared
  trunk once per auxiliary minibatch (ADR 0117).
- **PPO and PPG count the actions they choose from a non-finite
  observation** (`rlevo_reinforcement_learning::algorithms::{ppo, ppg}`):
  `PpoAgent` and `PpgAgent` gain `degenerate_action_selections()`, reported
  through `emit_metrics` as `rl/degenerate_action_selections`, the counter
  the six off-policy agents already report. `act` checks the observation
  while training and while evaluating, and returns the head's action
  unchanged (ADR 0114).
- **PPO and PPG count the rollout data they refuse**
  (`rlevo_reinforcement_learning::algorithms::{ppo, ppg}`):
  `PpoAgent` and `PpgAgent` gain `dropped_transitions()`,
  `dropped_observations()` and `discarded_rollouts()`, and report each
  through `emit_metrics` as `rl/dropped_transitions`,
  `rl/dropped_observations` and `rl/discarded_rollouts`. The first two
  are the counters the six off-policy agents already report (ADR 0113).
- **`BipedalWalker` emits per-step reward components in `SnapshotMetadata`**
  (`rlevo_environments::box2d::bipedal_walker`): `METADATA_KEY_PROGRESS`
  (`"progress"`), `METADATA_KEY_CONTROL` (`"control"`), and
  `METADATA_KEY_FALL` (`"fall"`), signed additive terms summing to the step
  reward (all `0.0` on `reset()` and on a diverged step).
- **`rerun_bipedal_walker` replaces `rerun_lunar_lander`** in
  `rlevo-examples` (`cargo run -p rlevo-examples --example
  rerun_bipedal_walker --features box2d,rerun --release`): trains SAC on
  flat-terrain `BipedalWalker` for 100,000 steps and records evaluation
  scenes, course-progress metrics, and per-step reward components to Rerun.
  `rlevo-rerun`'s `producers` integration tests also migrate off deprecated
  `LunarLander` and `Taxi` onto `BipedalWalker`.
- **`BipedalWalkerObservation` reads by name**
  (`rlevo_environments::box2d::bipedal_walker`): `hull_angle`,
  `hull_angular_velocity`, `hull_velocity`, `joint_angles`, `joint_speeds`,
  `leg_contacts` and `lidar`. The joint accessors are in the action's
  order, `[hip1, knee1, hip2, knee2]`. `values` is unchanged and still
  public; the environment now writes it through the same layout the
  accessors read. `BipedalWalkerAction` is `Copy`. The docs of both types
  say what they hold and what checks them, and the observation's now say
  that the lidar rays are fixed in the world, where they said relative to
  the hull.
- **A `bipedal_course` example** (`cargo run --release -p rlevo --example
  bipedal_course`): CMA-ES and SAC train on `BipedalWalker` through
  `rlevo::harness` under one budget, and the table gives how far and how
  fast each gets along the default course, against the speed that covers
  it. The environment reports no position, so an agent wrapper works the
  distance out from the rewards and reports it through `emit_metrics`.
- **An environment can be drawn, for any viewer: `Scene` and
  `SceneSource`** (`rlevo_core::render`). A `Scene` is a frame as named
  parts of geometry, `+y` up: points, line strips and boxes (each
  optionally labelled), an RGB image, and named scalars, plus optional
  bounds. It carries no colours or styles; the viewer adapter decides how
  each part looks. `SceneSource` is the opt-in trait an environment
  implements to supply one, through `&self`. It is not a supertrait of
  `Environment`. Every environment in `rlevo-environments` that drew
  before implements it, 31 in all, and `TimeLimit` forwards it; only the
  three locomotion environments with no drawing (InvertedDoublePendulum,
  Swimmer, Reacher) and `PixelGridEnv` do not. `Point2` moves to
  `render::scene` and is re-exported where it was. What each draws:
  - **The 13 grids**, the Santa Fe ant among them: a tile per cell in a
    part per kind and door state, coloured objects labelled with their
    colour, the agent and its heading; GoToDoor's agent carries its
    mission. An agent off the grid is drawn where it is.
  - **FrozenLake, CliffWalking and Taxi** as boards, Taxi with its walls
    and named locations; **Blackjack** as labelled cards, the dealer's
    second card face down until the episode ends, and the hand as scalars.
  - **CartPole, MountainCar and its continuous twin, Pendulum and
    Acrobot** as mechanisms; the mountain cars draw their goal, and Acrobot
    the height its tip must clear, with its joint values as scalars.
    InvertedPendulum stays a 2-D stick figure.
  - **LunarLander (both) and BipedalWalker** from their rapier bodies:
    each body's outline, the fixed bodies as ground, the feet of legs in
    contact, LunarLander's shaping target and BipedalWalker's lidar rays.
    **CarRacing** hands over its observation as an image.
  - **The four bandits** as a labelled bar per arm: the k-armed,
    non-stationary and contextual bandits their current means as
    `arm_mean` (the contextual one its context too), the adversarial one
    the coming step's payoffs as `arm_payoff`.
- **The harness hands sampled frames to reporters.** `Suite::with_scene`
  takes any `Fn(&E) -> Scene` (an environment's `SceneSource::scene`, or a
  function of its state), and `Suite::with_frames` a `FrameSampling`. By
  default that is the evaluation episodes of each environment's first
  trial, the scene drawn after `reset` and on every step. `every(n)` sets
  the stride, and `with_training()` adds the training episodes.
  `Reporter::on_frame` receives a `Frame` after the `reset` and after every
  step of a sampled episode. A frame carries the step's reward and reward
  components, and the scene on the frames the stride selects.
  `Reporter::wants_frames` defaults to `false`, so a sink that does not ask
  costs nothing. Drawing and reporting are left out of the trial's wall
  clock.
- **`rlevo-rerun`, a recording sink for the evaluation harness.** A new
  crate, added to a manifest beside `rlevo` (`cargo add rlevo-rerun`).
  `RerunSink` is a harness `RunSink`: hand it to `Evaluator::run_suite` or
  `run_trials` and the run is written as [rerun](https://rerun.io) `.rrd`
  files, one per trial, all under the run's ID so the viewer shows them as
  one recording and a resumed run adds to it. A file holds its trial's
  episode returns and lengths (training and evaluation apart), every metric
  the agent or generation loop reported at each point the harness read it,
  the trial's identity, task and build as properties, and a status entry when
  the trial errored. Values sit at
  `/metrics/<metric>/<environment>/<run label>/<trial>`, each on its episode
  or generation timeline and, for an episodic trial, on `step`; episode
  return and length have their phase (`train` or `eval`) after the metric.
  An environment ID a suite has more than once is `<environment index>-<ID>`
  there, so the two do not share a path.
  - **Where the files are.** `<output dir>/<run ID>/`, one directory per run,
    so one sink records run after run. The run ID is
    `SuiteSummary::run_id`, which is what joins a summary's JSON to its
    recordings.
  - **Per-update statistics.** `UpdateLayer` is a `tracing` layer for the
    process's global subscriber, installed once, whatever number of sinks
    and runs follow. It files every numeric field of an event at
    `rlevo_core::fitness::UPDATE_TARGET` in the emitting trial's file, on
    `update` and `step`, with no list of names, so an outside learner's
    statistics are recorded as PPO's and PPG's are. An event it cannot file
    is counted (`RerunSink::unattributed_updates`). A level filter added as
    a layer of its own switches these events off for every layer; filter the
    layer that prints. Alone in a subscriber the layer enables every
    callsite in the process; its docs give the filter that keeps the rest
    off.
  - **A layout for the run's metrics.** At the suite's end the sink writes
    a rerun blueprint, `<output dir>/<run ID>/<run label>.rbl`: a tab per
    environment (none for a suite of one), and in it a time-series view per
    metric the trials logged, where that environment's trials overlay;
    episode return and length come first, each split into training and
    evaluation. The viewer opens on `step`, or on `generation` for a
    generation run, with every view on the whole run and not on the
    viewer's own window of 1,000 steps either side of the time cursor. It
    is sent as the application's default layout, not
    made active, so a layout the researcher has changed in the viewer
    stands and the viewer's reset to default brings this one back. The
    open command the sink prints routes the trial files and the blueprint
    to the viewer's standard input
    (`rerun rrd route … | rerun --bind 127.0.0.1 -`):
    named as arguments they load through the viewer's catalog, where
    whether the layout applies is a matter of timing. No
    blueprint is written for a run in which no trial reached an episode or
    a generation, in which this process wrote no trial (a resumed run with
    nothing left to do keeps the earlier one), or whose trials logged no
    metric. The viewer keeps one default per application ID, and the ID is
    the trial kind and the suite's environments, sorted
    (`rlevo-episodic:cartpole`): two runs over the same environments share
    a layout whatever their labels and whatever order each suite lists
    them in, and runs over different environments do not.
  - **Opening a run.** `RerunSink::viewer_instructions` names the viewer
    version that wrote the files and the command that opens them, with the
    run's blueprint when one was written. rerun promises that a recording
    opens only in viewers of adjacent minor versions, so the report's JSON
    stays the record that lasts.
  - **No rerun type is in its API**, it pins rerun within one minor, and it
    is on a release line of its own, so that a rerun upgrade is a release of
    this crate and not of `rlevo`. It is the one crate that links rerun, and
    the `rlevo` umbrella does not carry it.
  - **Frames.** For a suite that draws its environments, the sink logs
    each sampled frame's scene below
    `/env/<run label>/<environment>/<trial>/<part>`, with `+y` up turned to
    the viewer's `+y` down. Each part is coloured from a fixed palette, in
    the order the trial first draws it. A part is logged only when it
    changes, and cleared at the frame a scene drops it. The step's reward,
    its reward components and the scene's scalar parts are series at
    `env/reward`, `env/reward_component/<key>` and `env/<name>`. Every
    frame is on `step` and on a `frame` timeline, where an episode's last
    frame and the next episode's first, which share a `step`, are apart.
    The blueprint gives each drawn trial a 2-D view, first in its
    environment's tab, in its scene's bounds.
  - **Every series is drawn min/max**, so a sparse spike is not averaged
    away over a long run.
  - **The cross-seed band.** At the suite's end the sink writes, per
    environment, `<output dir>/<run ID>/<run label>.<environment
    index>-<environment>.band.rrd`: the mean across seeds of every series
    two or more trials logged, and the mean less and plus one standard
    deviation, as three grey lines at
    `/metrics/<metric>/<run label>/<environment>/band/{mean,lo,hi}`, in the
    view each metric already has. An episodic series is read at up to 200
    steps over the span every seed covers, each seed by linear
    interpolation between its rows; a generation series at the generations
    every seed has. The deviation is the population one. Errored trials and
    the `env/` frame series are left out, and the legend names how many
    seeds each mean averages. A trial keeps at most 65,536 values of a
    series for the band, thinned evenly past that, so memory stays
    bounded. An environment with a trial the process has no values of (run
    before a resume, or whose file could not be opened) gets no band, and
    the sink says so; a band an earlier process wrote for an environment
    this one ran trials of is replaced or removed.
  - **A fan.** Five metrics named `<family>/{whisker_lo, q25, median, q75,
    whisker_hi}` are drawn as one fan per trial: a time-series view listing
    them, in the trial's colour, the median widest. A member gets no view
    of its own and no band. A generation run gets one from
    `ea/fitness/...`, below.
- **A generation run reports its population's spread.**
  `StrategyMetrics` (`rlevo-evolution`) gains `fitness_whisker_lo`,
  `fitness_q25`, `fitness_median`, `fitness_q75` and `fitness_whisker_hi`,
  a box plot's five numbers over the generation's finite members, with
  their names as constants, and `EvolutionaryLoop`'s generation trials
  report them as `ea/fitness/whisker_lo`, `ea/fitness/q25`,
  `ea/fitness/median`, `ea/fitness/q75` and `ea/fitness/whisker_hi`.
  Quartiles interpolate linearly at `(n - 1) p`; a whisker is the most
  extreme member within 1.5 IQR of its quartile, and never inside the
  box. They are computed in `StrategyMetrics::from_host_fitness`, which
  every strategy already calls, so no strategy changes; the sort costs
  about 8 µs a generation at 1,000 members on an Apple M2 Pro. Under
  `Minimize` they read in the objective's sense with the lower whisker
  still the numerically lower end. A report's trial carries the last
  generation's five.

### Deprecated

- **Thirteen shipped environments in `rlevo-environments` are deprecated in
  `0.7.0` and planned for removal in `0.8.0`**, as `rlevo` narrows its built-in
  environment catalogue to focus on higher-quality research environments:
  - `box2d::car_racing` — use `box2d::bipedal_walker` for 2-D physics control
    or `pixel_grid` for rank-3 RGB observations.
  - `box2d::lunar_lander` (`LunarLanderDiscrete` and `LunarLanderContinuous`) —
    use `box2d::bipedal_walker` for 2-D physics control.
  - `classic::mountain_car` (and its `classic::MountainCar*` re-exports) — use
    `classic::cartpole` or `classic::acrobot` for discrete classic control.
  - `classic::mountain_car_continuous` (and its
    `classic::MountainCarContinuous*` re-exports) — use `classic::pendulum` or
    `box2d::bipedal_walker` for continuous control.
  - `toy_text::blackjack`, `toy_text::cliff_walking`, and `toy_text::taxi` —
    use `toy_text::frozen_lake` for a tabular discrete MDP.
  - `grids::crossing`, `grids::dist_shift`, `grids::lava_gap`,
    `grids::multi_room`, `grids::unlock`, and `grids::unlock_pickup` (and their
    `grids::*` re-exports) — use the six retained grid environments
    (`EmptyEnv`, `DoorKeyEnv`, `DynamicObstaclesEnv`, `FourRoomsEnv`,
    `GoToDoorEnv`, and `MemoryEnv`).

### Breaking changes

- **`ModuleEvalFn`, `RolloutFitness::new`, and `SeedPurpose` signatures**
  (`rlevo-evolution`, `rlevo-hybrid`; ADR 0119):
  - `ModuleEvalFn` scorers now take `(&M, usize)` (module plus row index) and
    require `Send + Sync` (previously `Fn(&M) -> f32 + Send`).
  - `RolloutFitness::new` now takes a seeded factory `Fn(u64) -> E + Send + Sync`
    and a root `seed: u64` (`RolloutFitness::new(reshaper, env_factory, seed,
    episodes_per_eval, max_steps_per_episode)`) instead of an unseeded
    `Fn() -> E`.
  - `rlevo_evolution::rng::SeedPurpose` gains a new `Rollout` variant
    (breaking external exhaustive `match`es without a wildcard).
- **`CoEAMetrics` and `CoEAState` layout changes**
  (`rlevo_evolution::coevolution`): `CoEAMetrics` gains ten public
  `fitness_{a,b}_{whisker_lo,q25,median,q75,whisker_hi}` fields (requiring
  struct literals and exhaustive patterns without `..` to include them), and
  `CoEAState` gains two crate-private spread fields so it can no longer be
  constructed by struct literal or exhaustively destructured without `..`
  outside `rlevo-evolution`.
- **All seven RL model traits now require `Send + Sync`**
  (`rlevo-reinforcement-learning`): `DqnModel`, `DeterministicPolicy`,
  `ContinuousQ`, `SquashedGaussianPolicy`, `PpoPolicy`, `PpoValue`, and
  `PpgAuxValueHead` now bound on `Module + Send + Sync` (`Send` was
  already implied by `burn::module::Module`, and Burn 0.22's `Param<T>`
  uses `SyncOnceCell`, so every standard Burn module already satisfies
  `Sync`). Runnable generic caller doc-tests were added to each trait.
- **`C51TrainingConfig::{v_min, v_max}` replaced by `support: Bounds`**
  (`rlevo_reinforcement_learning::algorithms::c51`): inverted and `NaN`
  supports are now unrepresentable by construction (ADR 0027), and
  `C51TrainingConfig::validate` checks `config::nondegenerate_bounds`
  plus finite positive `delta_z` on `support` (registered in
  `bounds_strictness_guard`, ADR 0068). Replace `v_min: lo, v_max: hi`
  with `support: Bounds::new(lo, hi)`.
- **The off-policy configs refuse three settings that could never train,
  and `steps_per_episode` is removed** (`rlevo-reinforcement-learning`).
  - `steps_per_episode` is gone from `DqnTrainingConfig`,
    `C51TrainingConfig` and `QrDqnTrainingConfig`. Nothing read it: the
    agents do not own the training loop, and an episode's step cap is the
    harness's `max_steps`. Delete the line that sets it.
  - `batch_size` above `replay_buffer_capacity` is a `ConfigError` on
    `batch_size`, in all six configs (DQN, C51, QR-DQN, DDPG, TD3, SAC).
    Such a batch can never be sampled, so the run used to finish without
    one gradient update and without a word.
  - `epsilon_end` above `epsilon_start` is a `ConfigError` on
    `epsilon_end` (DQN, C51, QR-DQN). It used to pin epsilon at the end
    value from the first decay. Equal values stay legal.
  - C51 and QR-DQN name a model whose atom or quantile count is not the
    config's. `learn_step`, and C51's greedy action, panic with both
    counts in the message, where a `Mul` or `gather` shape error used to
    surface from inside Burn.
- **`FrozenLake` refuses a map it cannot represent**
  (`rlevo_environments::toy_text`).
  - A map has at most 64 cells, in any arrangement of rows and columns. A
    larger `Custom` or `Random` map is the new `MapError::MapTooLarge`;
    `MapError` is an exhaustive enum, so a `match` on it gains an arm.
    `FrozenLakeObservation::SHAPE` is `[64]`, and a 10 by 10 map used to
    emit a `state_id` up to 99. A dimension over 255 was worse: it was
    cast to `u8`, so the agent's position wrapped and the goal could not
    be reached.
  - A `Random` map of fewer than two cells is a `ConfigError` on field
    `map`. `nrow * ncol` of 1 or 0 used to panic on a slice or an index.
  - A `Random` map's `frozen_prob` must be finite and in `[0, 1]`
    (field `map.frozen_prob`). A value above 1, `NaN` and infinity used
    to give an all-frozen map without a word.
  - `CliffWalking` derives its start, goal and cliff from its row and
    column counts. Nothing it does changes.
- **The four bandits refuse degenerate input, and `KArmedBandit` has one
  `reset`** (`rlevo_environments::classic::bandit`).
  - A bandit with no arm does not build. `KArmedBandit::<0>`,
    `NonStationaryBandit::<0>` and `AdversarialBandit::<0>` used to
    construct and reset to a running episode that no action could step;
    `ContextualBandit::<0, K>` panicked inside `rand`. `K == 0`, and
    `C == 0` on the contextual bandit, is now a build error naming the
    instantiation, which `cargo check` does not report.
  - A config string that gives a field twice is an error.
    `"max_steps=1,max_steps=2"` used to parse to the second value. The
    four configs now parse through the parser the grid configs use, so
    `"500,seed=7"` parses, an empty string is the default config, and the
    error messages are that parser's: ``unknown key `x` ``,
    `max_steps: invalid digit found in string`.
  - The inherent `KArmedBandit::reset`, which returned `()`, is removed.
    On a concrete bandit `env.reset()` resolved to it ahead of
    `Environment::reset` and gave no snapshot. Bring `Environment` into
    scope and call the trait method, which does the same and returns one.
  - `AdversarialBandit`'s reward is periodic at every step. The step was
    cast to `f32` before it was divided by the period, so the reward
    drifted from the schedule as an episode ran: by 0.003 at step 100,000
    and 0.03 at step 1,000,000 with the default period of 10, on a reward
    in `[0, 1]`. The step is now reduced modulo the period first. Rewards
    in the first cycles change by `f32` round-off at most.
- **`AgentState::carrying` is private, and `Color::ascii` is removed**
  (`rlevo_environments::grids::core`). Read the hand with
  `AgentState::carrying()`; change it with `pick_up(item)`, which refuses an
  entity that is not pickable or a second item, and `put_down()`. Before, a
  wall or a goal assigned to the public field could be dropped into the grid
  through `apply_action`. `Color::ascii` had no caller. `AgentState::front`
  saturates at the edge of `i32` instead of overflowing, and the `Entity`
  encoders name every variant, so a new one is a compile error at each.
- **`TimeLimit::new` panics on a cap of zero.** `TimeLimit::new(env, 0)` used
  to behave as a cap of one: one step reached the wrapped environment and
  came back `Truncated`. A cap of zero has no meaning, since `reset` returns
  a running snapshot, and Gymnasium's `TimeLimit` refuses it. The step count
  also saturates instead of overflowing, which no run could reach, and the
  rule that a termination landing on the capped step stays `Terminated` is
  now tested.
- **`Pendulum` and `MountainCarContinuous` reject an invalid action, and
  their action range is no longer configurable (ADR 0110).** `step` returns
  `EnvironmentError::InvalidAction` for a torque or force that is non-finite
  or outside the action type's range, and leaves the environment as it was.
  Before, an action built with `ContinuousAction::from_slice` was trusted: a
  `NaN` poisoned the state for the rest of the episode, and in
  `MountainCarContinuous` a very large force returned a reward of `-inf`.
  `PendulumConfig::max_torque` and `MountainCarContinuousConfig::action_bounds`
  are removed; the ranges are `[-2, 2]` and `[-1, 1]`, as in Gymnasium, and
  are what `BoundedAction::low`/`high` report. A policy that relied on the
  environment to clip must clip itself. Serialized configs that carry the
  removed keys still load.
- **`rlevo-metrics-registry` is removed from the workspace, and
  `rlevo_harness::metrics_registry` is deleted, with no successor.**
  `rlevo-metrics-registry` stays published at `0.6.1` on crates.io, unyanked,
  with no further releases. Metric names are declared beside the code that
  emits them (`rlevo_core::fitness::UPDATE_TARGET`, `StrategyMetrics`,
  `CoEAMetrics`), and `rlevo-rerun`'s `UpdateLayer` records every numeric
  field of an update event without a central name table.
- **Harness results are renamed to `*Summary` and event consumers to `*Sink`
  (ADR 0104).** With no deprecation aliases:
  - `rlevo_harness::report` → `rlevo_harness::summary` (`BenchmarkReport` →
    `SuiteSummary`, `TrialReport` → `TrialSummary`; `EpisodeSummary`, `Phase`,
    and `Provenance` keep their names under `summary`).
  - `rlevo_harness::reporter` → `rlevo_harness::sink` (`Reporter` → `RunSink`,
    `LoggingReporter` → `LoggingSink`, `JsonReporter` → `JsonSink` with
    `JsonSink::summary(&self)` replacing `report(&self)`, `MultiReporter` →
    `MultiSink`; `Boundary` and `Frame` keep their names under `sink`).
  - Serialized JSON field names are unchanged, so 0.6.x checkpoints and JSON
    documents remain readable.
- **The legacy recording layer, static-HTML report stack, WASM report client,
  payload traits, `AsciiRenderable`, and `PopulationObserver` are deleted,
  with no aliases (ADR 0103).** Replace with `rlevo_core::render::{Scene,
  SceneSource}` and the separate `rlevo-rerun` sink crate:
  - **Features removed:** `rlevo/viz-report`, `rlevo-harness/report`,
    `rlevo-harness/record`, and `rlevo-environments/record`.
  - **Report stack & client removed:** `rlevo-benchmarks-report-client`, the
    `export-report` binary, and `rlevo_harness::report::{html, replay}`
    (`ClientAssets`, `EmitConfig`, `EmitError`, `EmitOutcome`,
    `emit_static_html`, `EpisodeIndex`, `OpenError`, `OpenWarning`,
    `RecordedRun`). The six `report_*_with_client` examples in
    `rlevo-examples` are ported to `rerun_*` behind `--features rerun`.
  - **On-disk `.rec` recording removed:** `rlevo_harness::record`
    (`RecordingTap`, `RecordingReporter`, `PopulationReporter`,
    `RecordingLayer`, `RecordSink`, `RecordWriter`, `EpisodeRecord`,
    `FamilyPayload`, `RunManifest`, `RunId::new_now`, `CheckpointRef`,
    `read_episode_record`) and `rlevo_environments::bench`
    (`RecordedEnvFamily` and its 35 implementations). Existing `.rec`
    (format 7) and `run.toml` files are no longer readable; there is no
    `.rec`-to-`.rrd` converter.
  - **Legacy render surface removed:** the five `*PayloadSource` traits and
    their snapshot types (`Classic2D`, `Grid`, `Tabular`, `Box2d`,
    `Locomotion2D`), `rlevo_core::render::{styled, palette, ascii}`,
    `render_styled`, `AsciiRenderable`, and the `rlevo_environments::render`
    re-export shim. `Point2` stays in `rlevo_core::render::scene`.
  - **Evolution observer removed:** `rlevo_evolution::observer`
    (`PopulationObserver`, `PopulationSnapshot`, `SharedPopulationObserver`)
    and `EvolutionaryLoop::with_observer` (population spread reaches sinks via
    `StrategyMetrics` and `GenerationProbe::emit_metrics`).
  - **`PixelGridEnv::with_config` takes the configuration alone.** Its
    second argument, `render: bool`, only ever built the ASCII frame and
    dropped it; with `PixelGridState::render_ascii` gone it is removed too.
    Delete the argument at each call.

- **`EpisodicTrial` is `#[non_exhaustive]`.** Build one with
  `EpisodicTrial::new(env, agent, agent_seed)`, and give it a scene with
  `with_scene`; its three fields stay public. **A `Suite` can no longer be
  built by struct literal** outside `rlevo-harness`, since it gains two
  private fields; build it with `Suite::new`. `Reporter` gains two methods,
  both with defaults, so an existing sink compiles unchanged.
- **PPO's and PPG's per-update event has a target of its own and metric
  names.** Each update is still one `tracing::info!`, now at the target
  `rlevo::update` (`rlevo_core::fitness::UPDATE_TARGET`, a constant an
  outside learner can log to as well) instead of the module path, and its
  fields are spelled as `emit_metrics` names are: `rl/policy_loss`,
  `rl/value_loss`, `rl/entropy`, `rl/approx_kl`, `rl/clip_frac`,
  `rl/epochs_run`, `rl/learning_rate`, and for PPO `rl/old_approx_kl` and
  `rl/explained_variance`. `step` stays, as the point the values belong to.
  A subscriber that filtered on the module path or read `policy_loss` reads
  the new target and names: console output filtered to
  `rlevo_reinforcement_learning=info` no longer shows the per-update line.
  - **A quantity that does not exist is absent.** `rl/min_log_std` and
    `rl/max_log_std` were logged as the text `Some(-1.2)` or `None`; they are
    numbers now, and a categorical head logs neither. PPG's
    `rl/aux_value_loss` and `rl/aux_policy_kl` were `0.0` on an iteration with
    no auxiliary phase, which read as a loss of zero; such an iteration logs
    neither, and `aux_ran` is gone.
  - **The event no longer repeats the counters.** `env_steps_sampled`,
    `iteration` and `skipped_updates` are `rl/env_steps`, `rl/iterations` and
    `rl/skipped_updates` from `emit_metrics`.
  - The static report's per-update panels, which matched the old field names,
    stay empty until the recording stack they belong to is removed.

- **A trial names its environment `env_id`, and can name its task.**
  `TrialInfo::env_name` and `TrialReport::env_name` are renamed `env_id`, and
  `SuiteInfo::env_names` `env_ids`: the id is the name the suite registers an
  environment under, given once (a report written before 0.7.0 still loads,
  through a serde alias). `Suite::with_task(id, config, factory)` registers an
  environment built from a `Serialize` config and fingerprints the task: the
  report keeps each unit's `TaskFingerprint` once, in `BenchmarkReport::tasks`
  (indexed by `env_idx`), and every trial its hash as `task_hash`. Two runs
  faced the same task when the hashes are equal, whatever ids they used;
  `task_fingerprint(&config)` recomputes one, leaving the config's top-level
  `seed` out. Its canonical text is written by the harness itself
  (`fnv1a64-canon-v1`), so no `serde_json` feature in a build can change it.
  A run resumed from a checkpoint re-runs a finished trial whose id or task
  no longer matches its unit, and each trial keeps the `Provenance` of the
  build that ran it.
  - **`Evaluator::run_trials` takes units**, `&[TrialUnit]`, instead of
    `&[String]` ids. A `TrialUnit` is an id and, when built with
    `TrialUnit::with_task(id, &config)`, a task fingerprint, so a generation
    trial over a landscape can name its task as `Suite::with_task` does:

    ```rust
    // before
    evaluator.run_trials("sphere-ga", &["sphere-d8".to_string()], make_trial, &mut reporter);

    // after: an id alone, or a fingerprinted task
    evaluator.run_trials("sphere-ga", &["sphere-d8".into()], make_trial, &mut reporter);
    evaluator.run_trials("sphere-ga", &[TrialUnit::with_task("sphere-d8", &landscape)?], make_trial, &mut reporter);
    ```
  - **`Suite::envs`** holds `SuiteEnv<E>` values (`unit: TrialUnit`,
    `factory`) instead of `(String, EnvFactory<E>)` pairs.
  - **The 13 environment configs that did not** (the classic-control,
    locomotion and toy-text ones) **implement `Serialize` and `Deserialize`**,
    with their nested types; `Gear<N>` serializes as its list of ratios.
  - **`TrialReport::provenance`** records the build that ran the trial, and
    **`BenchmarkReport::provenance`** the build that finished the run:
    harness version, commit, dirty flag, compiler and platform. The commit is
    the one `cargo package` recorded for a packaged harness, or HEAD of
    rlevo's own checkout, and never that of another repository enclosing
    the build, as a home directory under git or a vendoring project could
    before. The record manifest's `with_build_provenance` uses the same rules
    and no longer records `burn_version`, which was a hard-coded `0.21.0`.

- **A reporter sees every episode and every metrics read, and each trial
  runs inside a span.** `Reporter::on_episode_end` is renamed
  `Reporter::on_episode` (`Agent::on_episode_end` keeps its name), and is now
  called for training episodes as well as evaluation ones;
  `EpisodeSummary::phase` (`Phase::Training` or `Phase::Evaluation`) says
  which. A new method, `Reporter::on_metrics(trial, at, metrics)`, defaulted
  to do nothing, receives the agent's `emit_metrics` after every episode of
  both phases and the probe's after every generation, at a `Boundary`
  (`TrainingEpisode { index, step }`, `EvaluationEpisode { index, step }` or
  `Generation { generation }`, where `step` counts the trial's environment
  steps across both phases and `generation` counts from 1, as `ea/generation`
  does). A sink that does not use `on_metrics` returns `false` from the new
  defaulted `Reporter::wants_metrics`, and the trial then skips the reads;
  the shipped `JsonReporter`, `LoggingReporter` and `RecordingReporter` do.
  Before, a training episode reached no reporter and a trial's metrics were
  read once, at its end; the report still keeps the last read. Each trial
  runs inside a root `trial` tracing span (target `rlevo_harness`; fields
  `run`, the run's ID, and `env`, `env_idx`, `trial`, `seed`). The trial's wall clock, and the
  throughput computed from it, leave out the time spent reading metrics and
  in reporter callbacks. A reporter that panics now errors only the trial it
  panicked in, instead of poisoning the lock every later trial needs.
  - **A reporter.** Rename the method:

    ```rust
    // before
    fn on_episode_end(&mut self, trial: &TrialInfo, ep: &EpisodeSummary) { /* ... */ }

    // after: also called for training episodes
    fn on_episode(&mut self, trial: &TrialInfo, ep: &EpisodeSummary) {
        if ep.phase != Phase::Evaluation {
            return; // to keep the old behaviour
        }
        /* ... */
    }
    ```
  - **`EpisodeSummary` records how the episode ended.** Its `status` is
    `Some(Terminated)` or `Some(Truncated)` (an episode the trial cuts at
    `max_steps` is `Truncated`), and `None` only in a report written before
    0.7.0. `train` returns summaries with both fields filled.
  - **`#[non_exhaustive]`** on `EpisodeSummary`, `SuiteInfo` and `TrialInfo`.
    A literal of one outside `rlevo-harness` no longer compiles; a sink's
    tests build them with `EpisodeSummary::new`, `SuiteInfo::new` and
    `TrialInfo::new`.
  - **A run has an ID.** `BenchmarkReport::run_id` is 16 hexadecimal digits
    drawn at random when a run starts, never from the base seed, so two runs
    of one seed differ. A run resumed from a checkpoint keeps the
    checkpoint's, and sinks are given it as `SuiteInfo::run_id`
    (`SuiteInfo::new` takes it as a fifth argument), so a sink that names
    its output by the ID adds to what it began. A checkpoint written by
    0.6.1 still loads and is given an ID, and a resumed run still skips its
    finished trials.
  - **`EpisodeStatus` implements `Serialize` and `Deserialize`.**

- **`SnapshotMetadata::positions` and `with_position` are removed.** Nothing
  read them. `components`, the named reward parts, stays. The four
  locomotion environments that filled `positions` (InvertedPendulum,
  InvertedDoublePendulum, Swimmer, Reacher) no longer do. Delete
  `.with_position(..)` calls; a body's pose is the environment's to expose.

- **`TensorConvertible` is deleted, and `rlevo-core` does not depend on
  Burn** (ADR 0102). Nothing in the workspace's own code, the probes or the
  `rlevo-algo` template called it: every agent stages a batch of rows and
  uploads it once. With it goes the core's `burn` feature, the only thing
  behind it, so `rlevo-core` no longer has a Burn dependency under any
  feature, and `rlevo::prelude` no longer re-exports it.
  - **Uploading one observation.** Write the row with `HostRow` and upload
    it yourself; the `rlevo` crate docs ("Uploading observations") show a
    batch version, of which one row is a batch of one:

    ```rust
    // before
    let t: Tensor<1> = obs.to_tensor(&device);

    // after
    let mut row = Vec::with_capacity(O::SHAPE.iter().product());
    obs.write_host_row(&mut row);
    let t: Tensor<1> = Tensor::from_data(TensorData::new(row, O::SHAPE), &device);
    ```
  - **Manifests.** Remove `features = ["burn"]` from an `rlevo-core`
    dependency; the feature no longer exists.

- **An action carries no rank, and an observation states its shape as a
  constant** (ADR 0100, ADR 0101). No domain trait takes a const rank any
  more. `Action::shape` is removed, not replaced: the size of a discrete
  action space is `DiscreteAction::ACTION_COUNT` and of a continuous one
  `ContinuousAction::COMPONENTS`, as before. `Observation::shape()` is
  replaced by the constant `Observation::SHAPE`, and an observation's rank
  is `SHAPE.len()`. The rank-per-component action form ("Convention B" of
  ADR 0053) is retired. An environment author now writes:

  ```rust
  // before
  impl Observation<2> for TankObs {
      fn shape() -> [usize; 2] { [TANKS, FEATURES] }
  }
  impl HostRow<2> for TankObs { /* ... */ }
  impl Action<1> for PumpCommand {
      fn shape() -> [usize; 1] { [2] }
      fn is_valid(&self) -> bool { /* ... */ }
  }
  impl ContinuousAction<1> for PumpCommand { /* ... */ }
  impl Environment<2, 1> for TankFarm { /* ... */ }
  type Agent = DqnAgent<MlpQNetwork, CartPoleObservation, CartPoleAction, 1, 2>;

  // after
  impl Observation for TankObs {
      const SHAPE: &'static [usize] = &[TANKS, FEATURES];
  }
  impl HostRow for TankObs { /* ... */ }
  impl Action for PumpCommand {
      fn is_valid(&self) -> bool { /* ... */ }
  }
  impl ContinuousAction for PumpCommand { /* ... */ }
  impl Environment for TankFarm { /* ... */ }
  type Agent = DqnAgent<MlpQNetwork, CartPoleObservation, CartPoleAction, 2>;
  ```

  - **Arity changes.** `Action`, `DiscreteAction`, `ContinuousAction`,
    `BoundedAction`, `Observation`, `HostRow` and `Environment` lose every
    const parameter, so each is named bare:
    `A: BoundedAction`, `O: HostRow`, `E: Environment`. Delete `fn shape`
    from every `Action` impl and the rank from every `impl` header. Replace
    `fn shape() -> [usize; N] { [..] }` on an observation with
    `const SHAPE: &'static [usize] = &[..];`, and `O::shape()` at a call
    site with `O::SHAPE`.
  - **`HostRow` no longer has a rank.** `HostRow: Observation`, and
    `write_host_row` pushes exactly `SHAPE.iter().product()` values. The
    rule that a type implements `HostRow` at one rank is gone, and so is the
    turbofish (`<T as Observation<3>>::shape()`) it forced.
  - **An agent keeps one rank, `BOR`, the rank of its model's input.**
    `DqnAgent<M, O, A, BOR>` replaces `DqnAgent<M, O, A, OR, BOR>`, and the
    same drop applies to `QrDqnAgent`, `C51Agent`, `PpoAgent`, `PpgAgent`,
    `DdpgAgent`, `Td3Agent` and `SacAgent`. Agent bounds are `O: HostRow`.
    `AuxRolloutBuffer::gather_minibatch<R, BR>` drops the row rank `R` and keeps `BR`,
    the batch rank; call it as `gather_minibatch::<BOR>(..)`.
  - **A batch of continuous actions is `Tensor<2>`, `[batch, COMPONENTS]`.**
    `DeterministicPolicy`, `ContinuousQ` and `SquashedGaussianPolicy` lose
    `BAR` and keep `BOR`; `SampleOutput` loses its parameter; `DdpgAgent`,
    `Td3Agent` and `SacAgent` lose `AR` and `BAR`. A network that wants its
    action in another layout reshapes inside `forward`.
  - **`rlevo-test-support` baselines.** `uniform_discrete::<A>`,
    `uniform_bounded::<A>` and `random_return::<E>` lose their rank
    parameters.
  - **`rlevo-hybrid`'s `RolloutFitness` accepts any `Environment`.** It no
    longer documents "rank fixing", because a bound can no longer require a
    rank.
  - **A mismatched `BOR` is a build error, not a runtime panic.** Each agent
    constructor asserts `O::SHAPE.len() + 1 == BOR` in a `const` block, so a
    model whose input rank does not fit the observation fails with an error
    naming the instantiation. It appears at `cargo build` and `cargo test`.
    `cargo check` does not instantiate the function and does not report it,
    so an editor that runs `cargo check` shows nothing until a build.
- **`Acrobot` wraps its joint angles, and its goal is one length of link 1**
  (`rlevo-environments`).
  - Each step wraps `theta1` and `theta2` to `[-pi, pi]` after integrating,
    as Gymnasium does. Link 2 can spin without the tip reaching the goal, so
    an unwrapped angle grew for as long as the episode ran (past 100 rad
    under random torques) and the next step's `cos` and `sin` lost that
    much `f32` precision. An episode's trajectory is unchanged, bit for
    bit, up to the first step an angle leaves the range, and differs in
    rounding after it. The `joint` scalars a scene carries are the wrapped
    angles.
  - The episode ends when the tip is above `link_length_1`, not above a
    fixed 1 m, and the scene draws its goal line there. Nothing changes at
    the default lengths, where both are Gymnasium's test. With other
    lengths the old goal ended an episode early for a long arm and never
    for an arm with `link_length_1 + link_length_2 <= 1`.
- **`QrDqnTrainingConfig::kappa` has no upper bound**
  (`rlevo-reinforcement-learning`). A finite `kappa` above about `2.6e19`,
  where `0.5 * kappa^2` overflows `f32`, was a `ConfigError`, because the
  quantile Huber loss returned `NaN` there: it blended its quadratic and
  linear branches with a 0/1 mask, and `0 * -inf` in the branch an element
  did not take is `NaN`. The loss now selects a branch per element. Its
  value and gradient are unchanged, bit for bit, wherever they were finite,
  and are finite at any finite positive `kappa`, on Flex and on wgpu. Zero,
  negative and non-finite `kappa` are still refused. The loss function
  itself, which is crate-private, now panics by name on a zero quantile
  count, a batch-length or `taus`-length mismatch, or an invalid `kappa`,
  where Burn's own shape assertion or a silent `NaN` came before.
- **`BipedalWalker`'s terrain is its only ground, at full size**
  (`rlevo_environments::box2d::bipedal_walker`, ADR 0111). Every episode's
  trajectory changes, on all three terrains.
  - A flat slab lay under the whole world, level with the spawn pad, and
    every terrain point was divided by 30 before it was built. A hardcore
    pit was 0.067 deep, narrower than the walker's foot, and floored by
    the slab; a stump was 0.05 tall; the course ended 6.3 from the spawn
    point. The slab is gone and a terrain point is a world point, as the
    docs said: the course runs from `x = -10` to `x = 190`, a pit is 2
    deep and 2 to 5 wide, and a stump is 1.5 tall.
  - Two new ways an episode ends. A hull behind the first terrain point is
    a fall: `Terminated`, with the `-100`. A hull past the last point has
    covered the course: `Terminated`, with no penalty.
  - `RoughTerrain::default()` has a `roughness` of `0.1`, where it had
    `1.5`. At full size `1.5` is a sawtooth with teeth up to 3 high.
    `RoughTerrain::new` is unchanged.
  - A custom `TerrainGenerator` whose coordinates were made 30 times too
    large to compensate must give world units.

- **`BipedalWalker` can be trained to walk: grip, joint stops, and the
  reference's reward** (`rlevo_environments::box2d::bipedal_walker`,
  ADR 0112). Every trajectory and every return changes. No learner had
  learned a gait: SAC and CMA-ES at a million steps each threw the hull a
  few units forward and fell. After the change SAC at its defaults walks
  131 units of the flat course in a 1600-step episode without a fall
  (one seed, 400,000 steps).
  - The reward is `130/30` for each unit the hull moved forward, less
    `0.028` for each motor at full strength, where it was the distance
    over `dt` less `0.3` times the squared action. A fall still takes 100,
    which is now what 23 units of progress pay and was what 2 paid.
  - A total reward below `-100` no longer ends an episode. A walker at
    full effort reached it in 84 steps.
  - The terrain's friction is its own, 1.2, where it took `hull_friction`
    (0.1): a foot grips at 0.7 where it slid at 0.15.
  - Hips stop at −0.8 and 1.1 radians and knees at −1.6 and −0.1. There
    were no stops.
  - The joint motors are stiffer. `motors_torque` is still the cap alone.
  - `BipedalWalkerConfig::default()` has a `lidar_range` of `160/30`,
    where it had `160`.
  - A joint angle in the observation is wrapped into `(-pi, pi]`. It was
    the difference of two body angles and jumped by a turn.

- **A `TerrainGenerator` draws from any `Rng`**
  (`rlevo_environments::box2d::bipedal_walker`). `generate` takes
  `&mut dyn rand::Rng` where it took `&mut StdRng`. An implementor changes
  the parameter's type and nothing in the body: `random` and `random_range`
  work on `dyn Rng` as they did. A caller's `&mut StdRng` still passes as
  it is. The three shipped generators give the same points from the same
  seed. `RoughTerrain` and `HardcoreTerrain` are now `Copy`, as
  `FlatTerrain` was.

### Fixed

- **Crate-wide RL doc contracts, lint/style sweep, and agent orchestration
  tests** (`rlevo_reinforcement_learning`):
  - Fixed `ppg::losses::policy_kl_categorical`'s doc comment claiming scalar
    `shape ()` where it returns `Tensor<1>` (`shape [1]`), added `# Invariants`
    sections to `DqnModel`, `DeterministicPolicy`, `ContinuousQ`,
    `SquashedGaussianPolicy`, `SampleOutput`, `PpoValue`, `PpoPolicy`,
    `PolicyOutput`, `LogProbEntropy`, and `PpgAuxValueHead`, added `# Panics`
    sections to panicking `PpoPolicy` impl methods in `ppo/policies/` and
    `ppg/policies/`, and documented empty-batch behavior on `ppo::losses`.
  - Replaced `if ... { 1.0 } else { 0.0 }` bool-to-float conversions with
    `f32::from(...)` across all six off-policy `learn_step`s and
    `qrdqn::quantile_loss`, added `#[must_use]` to pure non-`Result`/`Option`
    public accessors and helpers across all eight agents, `Slot`,
    `EpsilonGreedy`, and `smoothed_target_action`, and cleaned up literal and
    parenthesis style nits.
  - Added agent-level orchestration tests across all six off-policy agents
    covering replay-buffer FIFO eviction at capacity, `can_learn`/`should_train`
    gating (`learning_starts`, `buffer_len < batch_size`, `train_frequency`),
    and continuous training-stochasticity vs `set_training(false)` determinism.
- **Off-policy shared fixes: `q_mean` carry-forward, `polyak_update` boundary
  fast paths, continuous action-path allocations, TD3 `policy_noise` bound,
  and `Slot`/staging regression tests** (`rlevo_reinforcement_learning`):
  - `DdpgAgent`, `Td3Agent`, and `SacAgent` now compute `q_mean` on the plain
    device via `.inner()` and carry `last_q_mean` forward across skipped
    non-finite critic updates (for twin-critic TD3 and SAC, `last_q_mean`
    advances only when both critics apply).
  - `polyak_update` (`utils.rs`) short-circuits `tau == 1.0` (hard copy) and
    `tau == 0.0` (no-op), avoiding redundant tensor ops and preventing IEEE
    `NaN * 0.0 = NaN` from preserving a `NaN` in `target` on a hard copy or
    poisoning `target` from a `NaN` in `active` on a no-op update.
  - Eliminated per-action `Vec<f32>` heap allocations for continuous action
    spaces of up to 8 components in `DdpgAgent`/`Td3Agent`/`SacAgent`
    (`select`, `act_with`, `remember`) via a stack-buffered `with_action_buf`
    helper, `GaussianNoise::apply_into`, and an inline-8 `ActionVec` payload
    in `ContinuousTransition` (preserving ADR 0050's erased transition layout
    with zero new dependencies).
  - `Td3TrainingConfig::validate` now bounds `policy_noise` to
    `[0.0, 6.0 * noise_clip]`, rejecting configs where $>99.7\%$ of draws
    saturate the clip into a two-point $\pm\text{noise\_clip}$ distribution
    (or where `policy_noise > 0` is paired with `noise_clip == 0`).
  - Added end-to-end `Slot` borrow-region and multi-slot disjointness tests
    across DDPG, TD3, and SAC, plus multi-row minibatch staging content and
    row-pairing tests across all eight RL agents (and `upload_rows` for
    rank-2 and rank-4 observations).
- **DQN-family action-width guards, QR-DQN `quantile_taus` caching,
  `learn_step` clone/autodiff cleanup, and docs**
  (`rlevo_reinforcement_learning`):
  - `DqnAgent`, `C51Agent`, and `QrDqnAgent` now assert
    `model_actions == A::ACTION_COUNT` (naming both counts) in
    `act_greedy_with` and `learn_step` with `# Panics` documentation.
  - `QrDqnAgent` caches `quantile_taus` once at construction instead of
    rebuilding and re-uploading the tensor every `learn_step`, and runs
    its `q_mean` / `quantile_spread` diagnostics on `plain_device`.
  - `DqnAgent::learn_step` computes `q_mean` and PER TD errors on
    `plain_device` via `.inner()`, moves `next_tensor_inner.clone()`
    inside the `double_q` branch, avoids PER clones on uniform replay,
    and fixes its stale `# Const generics` doc.
  - Corrected `DqnTrainingConfig::clip_grad` docs (default is
    element-wise `Value(100.0)`, not norm clipping), added the validation
    contract to `dqn_config.rs` module/struct docs, and added concrete
    classic-control `TargetUpdate::hard(125)`–`hard(250)` guidance in
    `target.rs` and the value-based configs.
- **C51 projection, loss, diagnostics, and doc cleanup**
  (`rlevo_reinforcement_learning::algorithms::c51`): bundled the atom
  support tensor and its metadata into `C51Support` (reducing
  `project_distribution` from 8 parameters to 5 and upgrading its shape
  checks to release assertions), introduced crate-internal `Probs` /
  `LogProbs` newtypes and shape assertions on
  `categorical_cross_entropy_per_sample` and `categorical_kl_per_sample`,
  moved `learn_step`'s `q_mean`, entropy, and PER KL calculations onto
  the plain device without redundant autodiff clones, normalised
  non-finite entropy diagnostics to `NaN`, corrected
  `C51TrainingConfig::default` docs (Bellemare et al. 2017 rather than
  CleanRL), and documented `C51Agent`'s panic contract on the struct.
- **SAC $\alpha$ optimizer precision, caching, and docs**
  (`rlevo_reinforcement_learning::algorithms::sac`): `LogAlpha::adam_step`
  now accepts `alpha_lr` in `f64` directly instead of truncating to `f32` at
  the `SacAgent::learn_step` call site, caches `alpha = exp(log_alpha)` as a
  field load instead of recomputing `exp()` twice per step, adds
  `LogAlpha::from_alpha`, and reframes stale Burn 0.20 comments as historical
  notes.
- **SAC policy head validation, evaluation, and numerical cleanup**
  (`rlevo_reinforcement_learning::algorithms::sac`):
  `SquashedGaussianPolicyHeadConfig::validate` now rejects `log_std`
  bounds outside `[-87.0, 88.0]` (preventing `exp(log_std)` underflow
  below `f32::MIN_POSITIVE` and overflow above `f32::MAX`),
  `SacAgent::new` asserts `actor.action_dim() == A::COMPONENTS`, and
  `SacAgent` asserts the emitted action tensor width after actor forward
  calls. `SquashedGaussianPolicyHead::mean_action` now skips the
  `log_std` head, `SacAgent::act` in evaluation mode now dispatches to
  `deterministic_action` instead of `forward_sample` with zero noise,
  and `squashed_sample_log_prob` uses $\varepsilon^2$ directly rather
  than recomputing $(z - \mu) / \exp(\log \sigma)$. Seeded SAC runs
  change trajectories relative to `0.6.1` because `sample_noise` now
  draws `StandardNormal` directly via `Distribution<f32>` instead of
  `f64 as f32`.
- **PPG policy-phase and update-event parity with PPO**
  (`rlevo_reinforcement_learning::algorithms::ppg`):
  `PpgAgent::policy_phase_update` now computes `explained_variance` and
  first-minibatch `old_approx_kl` (previously hardcoded to `0.0`), and
  `PpgAgent::log_update` now emits `rl/old_approx_kl`,
  `rl/explained_variance`, and (when an auxiliary phase runs)
  `rl/aux_main_value_loss`. `PpgAgent` no longer clones `PpgConfig` or
  `PpoTrainingConfig` per phase, avoids the single-element `Vec<f32>`
  allocation on discrete evaluation `Agent::act`, logs a warning when an
  empty auxiliary buffer is ready, and derives `PartialEq` on
  `AuxPhaseStats`. `upload_rows` uses a stack-allocated `[usize; BOR]`
  shape array across all RL agents.
- **RL inference runs on cached plain-device snapshots without building
  autodiff graphs** (`rlevo_reinforcement_learning::algorithms`): all eight
  RL agents (`DQN`, `C51`, `QR-DQN`, `DDPG`, `TD3`, `SAC`, `PPO`, `PPG`)
  now run rollout sampling, greedy evaluation, bootstrap value queries, and
  PPG's $\pi_{\text{old}}$ snapshot pass on cached `.valid()` snapshots
  refreshed after applied optimizer updates, with deduplicated single
  observation uploads in `PpoAgent::sample` / `PpgAgent::sample`, single-trunk
  auxiliary minibatches in `PpgAgent`, and broadcast `log_std` plus
  row-sliced action extraction in `TanhGaussianPolicyHead` and both
  categorical heads ($2.1\times$–$5.3\times$ faster on Flex benchmarks;
  ADR 0117). Seeded continuous PPO runs (`TanhGaussianPolicyHead`) change
  trajectories relative to `0.6.1` because `StandardNormal` noise now
  samples directly via `Distribution<f32>` instead of `f64 as f32`.
- **PPO's `rl/explained_variance` is the figure CleanRL and
  Stable-Baselines3 report**
  (`rlevo_reinforcement_learning::algorithms::ppo`). It was
  `1 - mean((R - V)^2) / Var(R)`, documented as their convention; they
  compute `1 - Var(R - V) / Var(R)`, and so does `rlevo` now. A value
  network with a constant offset reads higher than before, so this metric
  is not comparable across the change. Two errors in its test for equal
  returns are fixed with it: a rollout whose returns have a standard
  deviation under `3.4e-4` reported `0`, and equal returns of large
  magnitude reported a residual divided by rounding noise. The variances are
  summed in `f64` and no threshold remains (ADR 0115).
- **PPO and PPG refuse a policy head whose width is not the action
  type's** (`rlevo_reinforcement_learning::algorithms::{ppo, ppg}`): the
  first `act` panics, naming both counts, when a categorical head's
  `num_actions()` is not `ACTION_COUNT` or the Gaussian head's
  `action_dim()` is not `COMPONENTS`. A wider categorical head used to run
  until it sampled an index the action type lacks, and a narrower one ran
  for good without the actions it has no logit for (ADR 0114).
- **PPG's auxiliary phase reads the action count from the logits**, where
  it divided a buffer length by a step count, and the two categorical
  samplers read their row width the same way. The Gaussian head's
  `action_tensor_from_flat` names a buffer that does not divide into its
  rows, where Burn's shape assertion did (ADR 0114).
- **One non-finite reward no longer costs PPO or PPG a rollout**
  (`rlevo_reinforcement_learning::algorithms::{ppo, ppg}`): a `NaN` or
  infinite reward or observation made every advantage of its rollout
  `NaN`, across episode boundaries, so every minibatch of that update
  was skipped. PPG also kept the rollout's returns in its auxiliary
  buffer and skipped the auxiliary minibatches that drew them, up to
  `n_iteration` rollouts later. The step is now left out of the rollout
  and the step before it ends as a truncation that bootstraps from its
  own next observation. A terminated step keeps a non-finite next
  observation, which is never read. A finished rollout that is still
  non-finite, from a diverged network or an overflow, is discarded
  before any update and before PPG's auxiliary buffer sees it
  (ADR 0113).
- **The PPO Gaussian head reports a `NaN` `log_std`**
  (`rlevo_reinforcement_learning::algorithms::ppo::policies`): the
  per-update scan skipped a `NaN` dimension, so `rl/min_log_std` and
  `rl/max_log_std` gave the range of the dimensions that still worked
  and no warning fired. Both are now `NaN` while any dimension is, with
  one warning naming the dimensions. That head's `log_std` clamp and
  SAC's keep a `NaN` as `NaN` on every backend (ADR 0066, ADR 0113).
- **A landscape gives `NaN` for a point with a `NaN` coordinate, all 23 of
  them** (`rlevo_environments::landscapes`). Two answered with a number.
  - `Needle` dropped the coordinate from its penalty sum: `[NaN]` scored
    `0`, below the global minimum of `1`, and `[NaN, 5]` scored as `[5]`.
    Under the minimising convention a candidate with a `NaN` gene could
    read as the best ever seen.
  - `ConcatenatedTrap` read a `NaN` gene as a 0-bit and scored the genome
    as a valid one. An infinite gene is still a bit.
  - `Needle`'s docs state the eye's boundary as the code has it,
    `|x_i| <= 1e-4`.

## [0.6.1] – 2026-11-01

A documentation release. Every crate moves to 0.6.1 so the workspace keeps
one version, and no code changes. `rlevo-core` and `rlevo-harness` fix the
docs that docs.rs failed to build for 0.6.0 and the module docs that caused
it, and `rlevo-evolution` and `rlevo-environments` fix three doc tables.

### `rlevo-core` and `rlevo-harness`

**Fixed**

- **Their 0.6.0 documentation did not build on docs.rs.** docs.rs builds
  with a current nightly rustdoc, which resolves a module's own `//!` docs
  in that module's scope, where earlier releases resolved them in the
  parent's when the `pub mod` line carries docs of its own. Six intra-doc
  links in `rlevo-core` (in `action`, `bounds`, `config`, `probability` and
  `rate`) and six in `rlevo-harness` (in `record::env_tap`,
  `record::reporter` and `record::schema`) stopped resolving or became
  redundant, and the crates' rustdoc lints made each an error. Each link now
  resolves the same way under either rule, checked on the toolchain docs.rs
  used (rustc 1.101.0-nightly, 2026-10-31) and on 1.99.0.
- **A module's docs live in one place.** 26 modules, 16 in `rlevo-core`, 8
  in `rlevo-harness`'s `record` and 2 in `rlevo-environments`, were
  documented both at their `pub mod` line and in their own `//!` docs, the
  pairing that made the two rustdocs resolve links in different scopes. The
  `pub mod` line's docs now open the module's own, so every rustdoc
  resolves them in the module's scope.

### `rlevo-evolution` and `rlevo-environments`

**Fixed**

- **Three doc tables split a cell at a literal `|`.** The function tables
  in `algorithms::gp_cgp` and on `FunctionSet`, and the table of the
  locomotion environments, wrote an absolute value as `|x|` inside a cell,
  which a Markdown table reads as a column boundary; the nightly rustdoc
  warns of each. They now write `\lvert x \rvert` in math and `b.abs()` in
  code.

### Infrastructure

**Added**

- **`docs-rs.yml` documents each published library crate as docs.rs
  does.** `tools/docs-rs.sh [toolchain] [crate...]` runs `cargo rustdoc
  --lib` on a nightly (`nightly` by default) with the features each crate's
  `[package.metadata.docs.rs]` names, `DOCS_RS=1` and `--cfg docsrs`,
  refuses a key of that table it does not apply, and fails on a rustdoc
  warning as well as an error. The workflow runs it as an advisory check,
  never a required one, on pull requests and pushes that touch the crates,
  weekly, and by hand; its header says when and why. `docs/rules.md` now
  asks for a module to be documented in one place.

**Changed**

- **The workspace manifest drops three dependency entries no member
  uses:** `anyhow`, `pprof` and `ringbuffer`, which nightly cargo
  (1.101.0-nightly) reports as `cargo::unused_workspace_dependencies`. No crate's dependencies
  change and `Cargo.lock` does not change; `xtask` reaches `anyhow`
  through `tracel_xtask::prelude`, as before. The README's dependency
  list drops them too.

## [0.6.0] – 2026-11-01

### Breaking changes

- **The library crates no longer select a Burn backend** (ADR 0080).
  `rlevo-core`, `rlevo-environments`, `rlevo-evolution`,
  `rlevo-reinforcement-learning` and `rlevo-hybrid` now declare `burn` with
  `default-features = false, features = ["std"]`. Until now each of them
  enabled `wgpu`, `flex`, `train`, `tui` and `metrics`, so every consumer
  compiled the GPU shader stack, an image and SQLite stack, and `ratatui`,
  whether or not it used them. **If you depend on `rlevo`, nothing changes:**
  its new `flex` feature is on by default and selects the same CPU backend
  with the same Burn features as before. **If you depend on a library crate
  directly,** add `burn` to your own manifest with the backend feature you
  want (`flex` or `wgpu`). Without one, `Device::flex()` and
  `Device::wgpu(..)` do not exist and the build says so.
- **Burn 0.22** (ADR 0093). Burn removed its backend type parameter, so
  every signature here that named one changes:
  - `Tensor<B, D>` is `Tensor<D>`, `Linear<B>` is `Linear`, a module `M<B>`
    is `M`, and `B::Device` is `burn::tensor::Device`. Drop the `B` from every
    rlevo trait and type you name: `Strategy`, `BatchFitnessFn<G>`,
    `TensorConvertible<R>`, `DqnAgent<M, O, A, OR, BOR>`, and the rest.
  - Autodiff is device state. An RL agent's `new(.., device)` takes the
    device you build (`Device::flex()`) and trains on its autodiff form; build
    your network on that plain device.
  - The RL model traits keep `forward` only. `forward_inner` and
    `soft_update` are removed from `DqnModel`, `C51Model`, `QrDqnModel`,
    `DeterministicPolicy` and `ContinuousQ`, and `forward_sample_inner` from
    `SquashedGaussianPolicy`: delete them from your impls. The agents call
    `utils::polyak_update` on their target networks themselves.
    `PpoPolicy::deterministic_env_row_inner(inner, obs)` is now the method
    `deterministic_env_row(&self, obs)`.
  - `TargetUpdate::tau` and `TargetUpdate::fires_at` return `f32`, the type
    `utils::polyak_update` takes. They returned `f64` for the removed
    `soft_update`; widen with `f64::from` where you still want one.
  - Burn's `Module` derive no longer generates a record type, so
    `CategoricalPolicyHeadRecord`, `PpgCategoricalPolicyHeadRecord`,
    `TanhGaussianPolicyHeadRecord`, `SquashedGaussianPolicyHeadRecord` and
    their `*RecordItem` types are gone. Every module's record is now
    `burn::store::ModuleRecord`, from `into_record()`.
  - `rlevo-reinforcement-learning` turns on Burn's `optim` feature, which
    brings `autodiff`; it still selects no backend. Depending on it directly,
    you no longer add `autodiff` yourself.
  - Known answers. On Flex, seeded runs match those on Burn 0.21 bit for bit
    except in two places. SAC differs in the last bits, because Burn's
    `softplus` is now computed with `log1p`. PPG starts from different
    weights, because the agent now materialises every parameter when it is
    built, so they draw from the seeded RNG in field order (Burn initialises
    a parameter on first read). `NaN` now propagates through `relu` on Flex,
    and wgpu's `argmax` and `clamp` treat `NaN` as Flex does.
- **`rlevo` no longer enables the GPU backend by default.** Add the `wgpu`
  feature to get `Device::wgpu(..)`.
- **The `custom-kernels` feature is removed** from `rlevo-evolution` and
  `rlevo`, with the modules `rlevo_evolution::ops::kernels` and
  `rlevo_evolution::algorithms::metaheuristic::kernels`. The feature gated
  no kernel: the modules held design notes and no items, and its dependency
  on `cubecl` with the `wgpu` feature pulled the whole GPU stack into every
  default build. Remove `custom-kernels` from any feature list that names
  it.
- **`FireflyConfig` rejects `pop_size > 128` in every build.** The one thing
  `custom-kernels` did was switch this check off: with the feature on, which
  was the default, `validate` accepted any swarm, a debug build then panicked
  in `init`, and a release build ran the `(N, N, D)` attraction tensor at
  whatever size was asked. `validate` now returns
  `ConstraintKind::TooLarge` for a swarm above `FIREFLY_PURE_TENSOR_CAP`,
  where it used to return `ConstraintKind::Custom` with the feature off.
- **Eight public traits that nothing could use are removed** (ADR 0081).
  None had an implementor a user could have written and a consumer:
  - `rlevo_core::base::UpdateFunction`. Use a closure.
  - `rlevo_core::state::HiddenState` and `LatentState`. Neither fits the
    code it was sketched for: `LatentState::encode` has no `self` to hold an
    encoder's parameters, and `HiddenState::update` takes no action, so a
    world-model step cannot implement it. Recurrent state is
    `rlevo_hybrid::policy::StatefulPolicy`'s `Hidden` associated type.
  - `rlevo_core::state::MarkovState`. Its one implementation,
    `SantaFeAntState`, is removed with it; the environment's documentation
    says its percept is not Markov.
  - `rlevo_reinforcement_learning::experience::HistoryRepresentation` and
    `SufficientStatistic`. `ExperienceTuple` and `History` go with the
    `experience` module, below.
  - `rlevo_core::render::Landscape2DPayloadSource`, and with it
    `rlevo_benchmarks::record::RecordingTap::with_landscape_payload`, the
    constructor bounded on it. A landscape is not an environment, so no type
    could satisfy the bound. `Landscape2DSnapshot` and `Landscape2DPayload`
    stay; build the snapshot directly.
  - `rlevo_core::render::Renderer`, with its two implementors `NullRenderer`
    and `AsciiRenderer` and the re-export
    `rlevo_environments::render::AsciiRenderer`. Nothing bounded on the
    trait. Replace `AsciiRenderer.render(&env)` with `env.render_ascii()`;
    `AsciiRenderable` is unchanged.
- **The `aco_perm` stub strategy is removed** from `rlevo-evolution`
  (`algorithms::metaheuristic::aco_perm`: `AntColonyPermutation`,
  `AcoPermConfig`, `AcoPermState`). Its `init`, `ask` and `tell` were
  `todo!()`, so a published `Strategy` panicked when driven. It returns with
  an implementation. The `Permutation` genome kind stays.
- **The `experience` module is removed** from
  `rlevo-reinforcement-learning`, with `ExperienceTuple` and `History` (ADR
  0082). Nothing in the workspace used either: every off-policy agent stores
  one transition type, now `rlevo_core::agent::Transition` (ADR 0095), and
  `ExperienceTuple` was a second definition of the same five fields. Use
  `Transition`.
- **`EpisodeGuard` moves to `rlevo-core`** (ADR 0083). It is
  `rlevo_core::episode::EpisodeGuard`, or `rlevo::core::episode::EpisodeGuard`
  through the umbrella, and the module `rlevo_environments::episode` is no
  longer public. The type and its five methods are unchanged; replace the
  import. The guard implements the post-terminal contract that `rlevo-core`
  puts on every `Environment::step`, and an environment written against
  `rlevo-core` alone could not reach it.
- **The module path `rlevo_environments::bench::landscape` is removed.** It
  held trait impls and no item, so nothing could be imported from it; see
  `rlevo-environments` below for where the impls went.
- **Every landscape has one `evaluate`, the `Landscape` trait's:
  `evaluate(&self, x: &[f64]) -> f64`.** The inherent `evaluate` methods
  are removed from all 23 landscapes in `rlevo_environments::landscapes`.
  Each type had two public methods of that name, the trait's forwarding to
  its own, and the two groups disagreed on the signature: the 15 n-D
  landscapes took a slice, the eight fixed 2-D ones (`Branin`,
  `Himmelblau`, `SixHumpCamel`, `Easom`, `GoldsteinPrice`, `CrossInTray`,
  `Bukin6`, `Trefethen`) took `(x1, x2)`. To migrate: import
  `rlevo_core::fitness::Landscape` (`rlevo::core::fitness::Landscape`
  through the umbrella) where you call `evaluate`, and write
  `landscape.evaluate(&[x1, x2])` for a 2-D landscape. Values are
  unchanged. A 2-D landscape now panics with `input dimension mismatch`,
  the n-D landscapes' message, when the slice is not two long.
  `Landscape::evaluate` is `#[must_use]`, as the inherent methods were.
- **The `bench` feature of `rlevo-environments` is removed, with the three
  preset `Suite` functions it gated** (ADR 0084):
  `rlevo_environments::bench::suites::{cartpole_suite, pendulum_suite,
  ten_armed_bandit_suite}`. Each was one call, and an environment has been
  registrable as itself since ADR 0076, so write the call:
  `Suite::new("cartpole").with_env("cartpole-default", |seed| ...)`.
  A manifest that asks for `features = ["bench"]` no longer resolves. Drop
  the feature if the presets were all you used; ask for `record` if you use
  the `RecordedEnvFamily` impls, which keep their path,
  `rlevo_environments::bench::family`. `record` no longer implies a second
  feature and is now the only one under which `rlevo-environments` depends
  on `rlevo-harness`.
- **`rlevo-benchmarks` is renamed `rlevo-harness`** (ADR 0088), library
  `rlevo_harness`. The crate is the evaluation harness and is now named
  for it; the old name read as cargo's `[[bench]]`. **If you depend on
  `rlevo`, nothing changes:** the harness is `rlevo::harness`. **If you
  depend on the crate directly,** change the dependency line to
  `rlevo-harness`, every feature entry that names `rlevo-benchmarks/...`
  or `dep:rlevo-benchmarks` to the new name, and the first segment of each
  path to `rlevo_harness`. The harness ships no alias under the old name.
  To keep your paths for now, use Cargo's `package` key:
  `rlevo-benchmarks = { package = "rlevo-harness", version = "..." }` in
  your own manifest keeps the dependency's local name, so
  `rlevo_benchmarks::` paths and `rlevo-benchmarks/<feature>` feature
  entries go on working, except the paths through the modules `agent` and
  `seed`. Those two were aliases, kept since ADR 0004 moved their items to
  `rlevo-core`, and they are removed with the old name: import `Landscape`
  from `rlevo_core::fitness`, `Agent` from `rlevo_core::agent` (it replaces
  `BenchableAgent`, below; `FitnessEvaluable` folds into `Landscape`), and
  `SeedStream` from `rlevo_core::util::seed` (`rlevo::core::...` through the
  umbrella). Strings the harness emits
  follow the name and change with no compile error. The `tracing` target
  of the harness's events is `rlevo_harness` (was `rlevo_benchmarks`), so
  a log filter on the old target matches nothing. In the static report,
  the generator tag is `rlevo-harness/report` and the `<noscript>` note of
  a report with a client names `rlevo-harness`. The record format is
  unchanged. On crates.io, `rlevo-benchmarks` 0.5.0 stays as it is and the
  name gets one last release that points to `rlevo-harness`.
- **`EvolutionaryHarness` is renamed `EvolutionaryLoop` and
  `CoEvolutionaryHarness` is renamed `CoEvolutionaryLoop`** (ADR 0085), in
  `rlevo-evolution` and so under `rlevo::evo`. "Harness" now names the
  evaluation harness, `rlevo::harness`, and nothing else. No deprecated
  alias is kept. Constructors, type parameters and every method but `step`
  are unchanged.
- **`step` takes no argument and returns nothing, and `is_done()` is a
  method of its own**, on both loops (ADR 0085). `GenerationStep` is
  removed. `while !harness.step(()).done {}` becomes

  ```rust
  while !evo_loop.is_done() {
      evo_loop.step();
  }
  ```

  and `if harness.step(()).done { break; }` becomes
  `evo_loop.step(); if evo_loop.is_done() { break; }`. The loop now asks
  before it runs, so a budget of zero runs no generation where the old
  `while` form ran one. `step` itself does not consult the budget: called
  when `is_done()` is `true`, it runs one more generation, as before.

  The `reward` field has no replacement on the loop. On `EvolutionaryLoop`
  it was the *canonical* best so far; `latest_metrics().best_fitness_ever()`
  is the same quantity in the objective's declared sense, so for a
  `Minimize` objective the old `reward` is the new value negated. On
  `CoEvolutionaryLoop` it was `CoEAMetrics::binding_fitness`, which is
  unchanged and still canonical.
- **The module `rlevo_evolution::coevolution::harness` is renamed
  `coevolution::generation_loop`.** `CoEAMetrics` and `CoEvolutionaryLoop`
  are re-exported from `rlevo_evolution::coevolution` as before, so only a
  path that named the module changes.
- **`GwoConfig`, `WoaConfig` and `SalpConfig` no longer default their
  schedule horizon** (ADR 0087). `default_for(pop_size, genome_dim)` is
  `default_for(pop_size, genome_dim, max_generations)` on all three. These
  strategies pace a coefficient over `max_generations` generations, as the
  algorithms are published, and a strategy never sees the loop's budget,
  so the constructors used to fill in 500. That was the right schedule
  only for a loop that ran 500 generations. **Pass the generation budget
  you give `EvolutionaryLoop::new`:**

  ```rust
  const GENERATIONS: usize = 300;
  let params = GwoConfig::default_for(32, 10, GENERATIONS);
  let evo_loop = EvolutionaryLoop::new(strategy, params, fitness, seed, device, GENERATIONS)?;
  ```

  A loop shorter than the horizon ends with the swarm still exploring. On
  a Sphere with its optimum moved to 1.7 in every dimension (twelve seeds,
  population 32, dimension 10, 120 generations, `Flex`, Apple M2 Pro), GWO
  reached a mean cost of 5.5e-1 at the old horizon of 500 and 3.0e-4 at a
  horizon of 120; the Salp swarm, 4.5 and 5.5e-7. A loop longer than the
  horizon wastes the rest on GWO, whose pack becomes one point when its
  schedule ends. To keep a run exactly as it was, pass 500. The field
  itself is unchanged, and so is any code that set it by hand.

- **`rlevo-core` depends on Burn only under a new `burn` feature**
  (ADR 0089), and the decode half of tensor conversion is gone. An
  environment crate that depends on `rlevo-core` alone now builds 24
  packages, none from Burn, where it built 108; `rlevo-environments` no
  longer depends on Burn at all. If you depend on `rlevo`, nothing changes:
  it turns the feature on. If you depend on `rlevo-core` directly:
  - `TensorConvertible::from_tensor`, `TensorConversionError` and
    `stack_to_tensor` are removed. Nothing in the workspace called them;
    decode a host value with `DiscreteAction::from_index` or
    `ContinuousAction::from_slice`.
  - `TensorConvertible` needs the `burn` feature, and is implemented for
    every `HostRow` type. Delete your own `TensorConvertible` impl: it now
    conflicts with the blanket one.
  - `HostRow<R>` requires `Observation<R>`, and `HostRow::row_shape` is
    removed: the row's shape is `Observation::shape()`. Delete `row_shape`
    from your impls. A `HostRow` impl on an action, a state or any other
    non-observation no longer compiles; nothing converted those to tensors.
- **The environment contract keeps only what generic code reads**
  (ADR 0090). An environment author now implements `Observation`, `Action`
  and `Environment<OR, AR>`, and returns a `Snapshot`:

  ```rust
  impl Environment<1, 1> for MyEnv {
      type ObservationType = MyObs;
      type ActionType = MyAction;

      fn reset(&mut self) -> Result<Snapshot<MyObs>, EnvironmentError> { /* ... */ }
      fn step(&mut self, a: MyAction) -> Result<Snapshot<MyObs>, EnvironmentError> { /* ... */ }
  }
  ```

  - `Environment<OR, SR, AR>` is `Environment<OR, AR>`. The `State` trait,
    `Environment::StateType` and the state rank are removed: delete your
    `State` impl and the `type StateType` line, and keep your state as a
    plain type. Drop the middle rank from every `Environment<_, _, _>`.
  - The `Snapshot` trait and `SnapshotBase` are one struct, `Snapshot<O>`,
    and `type RewardType` and `type SnapshotType` are removed. Return
    `Snapshot<MyObs>` and build it with `Snapshot::running`, `terminated`
    or `truncated`. The `GridSnapshot`, `GoToDoorSnapshot`,
    `LunarLanderSnapshot` and `LocomotionSnapshot` aliases are removed.
  - A snapshot is read through its fields: `snap.observation`,
    `snap.reward`, `snap.status`, `snap.metadata`. `snap.is_done()` is
    `snap.status.is_done()`.
  - The `Reward` trait is removed; `ScalarReward` is the reward.
    `Reward::zero()` is `ScalarReward::default()`.
  - `Sensor`, `ConstructableEnv` and `Observable` are removed. Make
    `observe` an inherent method of your environment; construct an
    environment with `Default::default()` where you wrote `new(false)`, or
    with `with_config`. `PixelGridState::project` is an inherent method.
  - Removed with no replacement, since nothing implemented or called them:
    `BeliefState`, `StateAggregation`, `TransitionDynamics`,
    `MultiDiscreteAction`, `PhysicsSnapshot` with `RapierWorld::snapshot`
    and `restore`; the action traits' `random`, `DiscreteAction::enumerate`
    and `ContinuousAction::clip`; the `RANK` constants;
    `util::combinations` and `checked_combinations`;
    `Validate::validate_all` and `Violations`; `Bounds::clamp_slice`;
    `StateError::InvalidShape` and `InvalidSize`;
    `EnvironmentError::IoError`. Delete a `clip` or `random` from your
    action impls. To sample a valid `CarRacingAction`, call
    `random_valid` with your own generator.
  - The ten RL `train` functions lose their `SR` and `Rew` type
    parameters; drop them from a turbofish.
  - `GridObservation::agent_direction` and
    `GoToDoorObservation::agent_direction` are `Direction`, not
    `Option<Direction>`.
  - The locomotion environments lose their backend type parameter:
    `Swimmer<B>` is `Swimmer`, and the four `*Rapier` aliases and the
    `LocomotionBackend` trait are removed. `Rapier3DBackend`'s functions
    are unchanged; `ObservationComponents`, `is_finite_state` and
    `clip_contact_cost`, which nothing called, are removed.
  - `KArmedBanditState` and `TenArmedBanditState`, a fieldless state that
    existed only to satisfy `State`, are removed.
- **The scoring, genome and rollout-policy seams keep only what generic
  code reads** (ADR 0091).
  - `FitnessEvaluable` and `FromFitnessEvaluable` are removed. Implement
    `Landscape` (`fn evaluate(&self, x: &[f64]) -> f64`) on your scoring
    type and wrap it in `FromLandscape::new`, or `FromLandscape::with_sense`
    where you passed a sense. An evaluator that forwarded to a landscape
    goes: wrap the landscape itself.
  - `FitnessFn` is removed. `LocalSearch::refine` and
    `refine_with_known_fitness` take the fitness as
    `&mut dyn FnMut(&[f32]) -> f32`: pass `&mut |x| ...` or `&mut your_fn`
    where you passed a `FitnessFn` value.
  - `Population`, `GenomeKind`, `TensorGenome` and the `Real`, `Binary`,
    `Integer`, `Tree` and `Permutation` markers are removed, with the
    `genome` and `population` modules. A population is its tensor:
    `let population: Tensor<B, 2> = ...`.
  - The `shaping` module (`z_score`, `centered_rank`, `ShapingError`) is
    removed; nothing called it. `rlevo-evolution` no longer depends on
    `thiserror`, whose one user was `ShapingError`, or on `serde`, which
    nothing used.
  - `ParamReshaper` is removed: `ModuleReshaper`'s `num_params`,
    `flatten` and `unflatten` are inherent methods, and `ModuleEvalFn<B, R,
    F>` is `ModuleEvalFn<B, M, F>` (write the module type where you wrote
    `ModuleReshaper<B, M>`).
  - `GenotypePhenotypeMap` and `GepDecoder` are removed: call
    `ExpressionTree::decode(&alphabet, &genome)` where you wrote
    `GepDecoder.decode(&alphabet, &genome)`. The `gep::decode` module,
    which then holds no public item, is private.
  - `Phenotype`, `PhenotypeBuilder` and `InterpretedBuilder` are removed:
    build an interpreted network with `InterpretedPhenotype::new(&genome)`
    and call its inherent `forward`. `BatchPhenotypeEvaluator` is removed:
    `DensePaddedEvaluator::evaluate_population` is inherent, and
    `BatchGraphFitness<B, E>` is `BatchGraphFitness<B>`.
  - `GraphFitnessFn` is removed later in this release (ADR 0098, below):
    NEAT is scored through `BatchFitnessFn`.
  - `ReactivePolicy` is removed, and `StatefulPolicy<B, E>` is
    `StatefulPolicy<Obs, Act>` with `reset(&self) -> Hidden` and
    `act(&self, &mut Hidden, &Obs) -> Act`: neither takes a device. A
    memoryless policy implements `StatefulPolicy` with `type Hidden = ()`;
    a policy that builds a tensor takes the device from its weights
    (`self.layer.weight.device()`). `RolloutFitness::new` loses its
    `device` argument, and `RolloutFitness` no longer requires the policy
    module to be `Sync`.
  - The `rlevo` prelude no longer exports `FitnessFn` or `Population`.
- **Forwarding wrappers, unread items and the config builders are
  removed** (ADR 0092).
  - `rlevo_evolution::WeightOnly` and `rlevo_hybrid::PolicyNeuroevolution`
    are removed, with the modules `algorithms::neuroevolution::weight_only`
    and `policy_neuroevolution`; every method of each forwarded to what it
    wrapped. Pass the inner strategy to `EvolutionaryLoop::new` with a
    `ModuleEvalFn` or `RolloutFitness` built over one `ModuleReshaper`, and
    size the strategy's parameters with that reshaper's `num_params()`.
    Replace `run()` with `reset()` and a `while !is_done() { step() }`
    loop. The loop implements `GenerationProbe`, so the evaluation harness
    can run a policy search.
  - `Suite::new` takes only the name, and `Suite::default_config` is
    removed: `Evaluator::run_suite` never read it. Write
    `Suite::new("my-suite")` where you wrote `Suite::new("my-suite", cfg)`;
    the evaluator's config is the one that applies.
  - `rlevo_harness::metrics::rl` and its six key constants are removed; no
    agent emitted them. The `rl/*` namespace stays agent-owned: write the
    key, such as `"rl/epsilon"`.
  - The eight RL config builders are removed: `DqnTrainingConfigBuilder`,
    `C51TrainingConfigBuilder`, `QrDqnTrainingConfigBuilder`,
    `PpoTrainingConfigBuilder`, `PpgConfigBuilder`,
    `DdpgTrainingConfigBuilder`, `Td3TrainingConfigBuilder` and
    `SacTrainingConfigBuilder`. Use struct-update syntax, one field per
    setter: `DqnTrainingConfig { batch_size: 64, ..Default::default() }`.
    `prioritized_replay(s)` is `prioritized_replay: Some(s)`, and PPG's
    `with_ppo(|p| ...)` is `ppo: PpoTrainingConfig { ..,
    ..Default::default() }`. The agent's constructor validates the config,
    as it did; call `validate()` where you relied on `build()` to fail
    early.
  - The nine environment config builders are removed, with their
    `XConfig::builder()` constructors: `CartPoleConfigBuilder`,
    `AcrobotConfigBuilder`, `LunarLanderConfigBuilder`,
    `BipedalWalkerConfigBuilder`, `CarRacingConfigBuilder`,
    `BlackjackConfigBuilder`, `CliffWalkingConfigBuilder`,
    `FrozenLakeConfigBuilder` and `TaxiConfigBuilder`. Write
    `CartPoleConfig { seed: 42, ..Default::default() }`; `with_config`
    validates. `FrozenLakeConfig::builder()` started from
    `is_slippery: false`, not the config's default of `true`, so a lake
    built without `.is_slippery(..)` was not slippery. A struct literal
    over `Default::default()` is slippery unless it says otherwise.
  - `rlevo-hybrid` no longer depends on `rand` or `serde`, and
    `rlevo-harness` no longer depends on `rand_distr`; no source file used
    them.
  - `rlevo_environments::games::connect_four`, a hidden module that held
    no item, is removed. `games::chess` stays, hidden until its
    `Environment` impl lands.
- **`C51Model` and `QrDqnModel` are merged into `DqnModel`** (ADR 0094).
  The three traits had one method each, from the same input, and differed
  only in the output's rank. `DqnModel` takes the rank as a parameter,
  `DqnModel<BOR, OUT = 2>`: a Q-network is `DqnModel<BOR>` as before, and a
  C51 or QR-DQN network is `DqnModel<BOR, 3>`. Write `impl DqnModel<2, 3>
  for MyNet` where you wrote `impl C51Model<2> for MyNet` or `impl
  QrDqnModel<2> for MyNet`; the method body does not change. The modules
  `algorithms::c51::c51_model` and `algorithms::qrdqn::qrdqn_model` are
  removed; import `algorithms::dqn::dqn_model::DqnModel`.
- **`grids::core::build_snapshot` takes the step's `EpisodeStatus`**, where
  it took `done: bool`: `build_snapshot(observation, reward, status)`. It is
  generic over the observation, so `GoToDoorEnv` uses it too. A grid
  environment's step cap now reports `Truncated`; see `rlevo-environments`,
  Fixed.

- **`BenchableAgent` is `Agent`, and the evaluation harness trains** (ADR
  0095).
  - `rlevo_core::fitness::BenchableAgent` is removed, with no alias.
    Implement `rlevo_core::agent::Agent<Obs, Act>`, also in the `rlevo`
    prelude: `act` keeps its signature and `emit_metrics` its default, so
    write `impl Agent<Obs, Act> for MyAgent` where you wrote `impl
    BenchableAgent<Obs, Act> for MyAgent`. A learner also overrides the
    hooks that default to doing nothing: `on_transition`, which is shown a
    `Transition` after every step, `on_episode_end` and `set_training`.
    `Evaluator::run_suite` and `EpisodicTrial` take an `Agent`.
  - The RL crate's nine training loops are removed with their modules:
    `train` in `dqn`, `c51`, `qrdqn`, `ddpg`, `td3` and `sac`,
    `ppg::train::train_discrete`, and `ppo::train::{train_discrete,
    train_continuous}`. Every agent implements `Agent`. Train one with
    `rlevo_harness::evaluator::train(&mut env, &mut agent, steps,
    max_steps, &mut rng)`, which returns the episodes it completed, or set
    `EvaluatorConfig::train_steps` and run it through `run_suite`, which
    trains it and then evaluates it. The loops' `log_every` progress line
    goes with them. PPO and PPG log one `info` event per update, with the
    update's statistics under the metric registry's names; the episode
    fields (`total_steps`, `avg_reward`, `episode_return_*`,
    `episode_length_mean`, `steps_per_sec`) are gone, since the harness
    reports episodes. The
    off-policy agents log no progress event.
  - `rlevo_reinforcement_learning::metrics` is removed with `AgentStats` and
    `PerformanceRecord`, as are each agent's `stats()` and
    `record_episode`, the eight `*Metrics` structs and the eight
    `*AgentError` enums. Read the returns from the episodes `train`
    returns. `learn_step` returns `Result<Option<LearnOutcome>,
    PolyakError>`, and `PolyakError` is
    `rlevo_reinforcement_learning::target::PolyakError`.
  - Each agent's stepping methods are private: `act`, `act_greedy`,
    `on_env_step`, `should_train`, `decay_exploration` and `can_learn`, and
    PPO's and PPG's `record_step`, `finalize_rollout`, `update`,
    `policy_phase_update`, `maybe_aux_phase` and
    `snapshot_into_aux_buffer`. Call `Agent::act`, which explores (or
    samples) while the agent trains and acts greedily (or on the policy's
    mean or mode) after `set_training(false)`; an agent starts in training.
    `remember` and `learn_step` stay public on the six off-policy agents,
    for a caller that paces learning itself. `remember` takes the step's
    `EpisodeStatus` where it took `terminated: bool`, and counts the
    environment step itself: delete your `on_env_step` call. PPO and PPG
    implement `Agent` once per shipped policy head, the Gaussian one for
    rank-1 actions, so a direct call to a hook names the action type:
    `Agent::<Obs, Act>::set_training(&mut agent, false)`.
  - The RL crate's building blocks are crate-private: the `replay` module
    but `PrioritizedReplaySettings` (`ReplayStrategy`, `UniformReplay`,
    `PrioritizedReplay`, `ReplayKind`, `Transition` and the rest), `utils`
    (`polyak_update`, `compute_target_q_values`,
    `compute_target_quantiles`), `target::PolyakTau`, the loss modules
    (`c51::loss`, `c51::projection`, `ppo::losses`, `ppg::losses`,
    `qrdqn::quantile_loss`), the exploration schedules
    (`dqn::exploration`, `ddpg::exploration`), the rollout buffers
    (`ppo::rollout`, `ppg::aux_buffer`), `td3::target_smoothing`,
    `sac::sac_alpha`, `Slot`, and `MAX_BUFFER_CAPACITY`. No agent took a
    replay of yours, and nothing outside this workspace named one. `Slot`
    is private again, which reverses the `rlevo-reinforcement-learning`
    entry below that published it, and the Burn 0.22 entry's
    `utils::polyak_update` is internal too.
- **The live TUI dashboard is removed** (ADR 0096), with `rlevo-harness`'s
  `tui` feature and everything behind it: the modules `tui` (`TuiRunner`,
  `TuiConfig`, `TuiCaptureLayer`, `MetricsLayout` and the panels),
  `env_wrappers` (`TuiEnvTap`) and `reporter::tui` (`TuiReporter`,
  `TuiHandle`, `TuiEvent`). The `viz-tui` features of `rlevo` and
  `rlevo-examples` go too, and the `tui_ppo_cartpole` example. 0.5.0
  shipped the feature as `rlevo-benchmarks/tui` and `rlevo`'s `viz-tui`:
  delete those entries from your manifest. No published crate depends on
  `ratatui` or `crossterm` now. To follow a run as it trains, install a
  `tracing` subscriber: PPO and PPG log one `info` event per update and
  `EvolutionaryLoop` one per generation, under the metric registry's
  names, and `LoggingReporter` logs each evaluation episode. `train`
  returns the episodes it trained on. For curves after the run, record it
  and emit the static-HTML report (`viz-report`). `rlevo-metrics-registry`
  loses what only the dashboard read: `Trend`, `trend_for`, `hint_for`, and
  `MetricDescriptor`'s `trend` and `hint` fields; a descriptor's `name`,
  `kind`, `cadence`, `title` and `unit` stay.
- **`MetricsProvider` is removed; a generation loop reports through
  `GenerationProbe::emit_metrics`** (ADR 0097), with the name, the rule and
  the default (none) of `Agent::emit_metrics`. The trait asked each
  implementor to drain what it had accumulated on every call, which
  `emit(&self)` could not do and none did, and its reader keeps only the
  latest value, so a drained value read twice would have lost the first
  part. `Metric` now states the one rule both methods follow: a read
  describes the trial so far (a counter is a total since the trial began,
  a scalar the value at the read, a histogram every sample) and changes
  nothing, so a reader may read as often as it likes and keeps the latest.
  To migrate a generation loop of your own, move the body of `impl
  MetricsProvider for MyMetrics { fn emit(&self) .. }` into `fn
  emit_metrics(&self) -> Vec<Metric>` on its `GenerationProbe` impl,
  reporting the latest generation's metrics and none before the first,
  and delete any `P::Metrics: MetricsProvider` bound.
  `rlevo_harness::metrics` re-exports `Metric` alone. `EvolutionaryLoop` and
  `CoEvolutionaryLoop` report what they did before, under `ea/` and
  `coea/`.
- **`NeatStrategy` and `ArchNasStrategy` implement `Strategy`; NEAT's
  `GraphFitnessFn` is removed** (ADR 0098). An `EvolutionaryLoop` drives
  both, so `Evaluator::run_trials` runs them like any other strategy and
  each trial reports the `ea/` metrics. To migrate:
  - Replace a hand-written ask/evaluate/tell loop with `EvolutionaryLoop::new(
    strategy, params, fitness, seed, device, max_generations)`, `reset` and
    `step` until `is_done`, and read the champion from `best()`: a one-genome
    `Vec<TopologyGenome>` for NEAT, a one-row `NasGenome` for ArchNAS
    (`arch_ids()[0]`, `weights()`).
  - If you call the methods yourself, import `Strategy`: NEAT's `ask`
    takes a `&Device`, both `tell`s take the fitness as a `Tensor<1>` and
    return `(state, StrategyMetrics)`, and both `best`s return a population
    and its fitness.
  - Implement `BatchFitnessFn<Vec<TopologyGenome>>` instead of
    `GraphFitnessFn`: return a `Tensor<1>` from `evaluate_batch` and declare
    `sense()`. `BatchGraphFitness::new` takes the sense of its reducer
    before the reducer.
  - Add `sense` to a `NasBuilderConfig` literal (`ObjectiveSense::Maximize`
    for a score, `Minimize` for a loss; the loop negates a loss, so a scorer
    no longer hand-negates). `ArchNasFitnessFn::evaluate` is now
    `BatchFitnessFn::evaluate_batch`, and `NasBuilderConfig`'s `Validate`
    impl is gone: `NasParams::validate` checks the same ranges, when
    `EvolutionaryLoop::new` is given the built parameters.
  - `NeatParams` now implements `Validate`, which `EvolutionaryLoop::new`
    calls: a probability outside `[0, 1]` or a negative or non-finite
    coefficient or standard deviation is refused there.
- **A metric's name is declared where it is emitted: `metrics::ea` is
  removed, and `metrics::core` is `metrics`** (ADR 0099).
  `rlevo_harness::metrics::ea` declared four `ea/` names, three of which
  nothing emits (`population_diversity`, `generations_to_converge`,
  `fitness_variance`), and three functions to compute them, while the
  loop's seven names had one constant between them, so every reader typed
  `"ea/best_fitness_ever"`. The names a loop reports are now associated
  constants on the type that holds each value: `StrategyMetrics` has seven
  (`StrategyMetrics::BEST_FITNESS_EVER` is `"ea/best_fitness_ever"`) and
  `CoEAMetrics` eight. The strings do not change. The harness's own names
  and reductions move up a level. To migrate:
  - `rlevo::harness::metrics::core::RETURN_MEAN` is
    `rlevo::harness::metrics::RETURN_MEAN`, and so for every item of
    `metrics::core`;
  - a name from `metrics::ea` is read from `StrategyMetrics` or
    `CoEAMetrics`; `population_diversity`, `fitness_variance` and
    `ea_metrics` have no replacement.
- **A generation trial's cap is `EvaluatorConfig::max_generations`** (ADR
  0099). `max_steps` was steps per episode to an `EpisodicTrial` and
  generations to a `GenerationTrial`. It is now steps per episode only, and
  a generation trial ignores it; `max_generations`, 1000 by default, caps a
  generation trial, with the warning described under `rlevo-harness`. A
  config that set `max_steps` for a generation trial sets `max_generations`,
  and one written as a struct literal names the new field or ends in
  `..EvaluatorConfig::default()`. **A config that is not changed still
  compiles**: one that raised `max_steps` above 1000 for a generation trial
  now stops that trial at 1000, and only the warning, which names
  `max_steps` as the field a generation trial ignores, says so.

### `rlevo`

**Added**

- **`flex` and `wgpu` features**, which select the Burn backend for the
  whole dependency tree; `flex` is on by default. Each also enables Burn's
  `autodiff` and Burn's own defaults for the backend it selects.
- **`rlevo::burn`**, a re-export of the Burn release `rlevo` is built
  against, so a consumer names tensors and devices without a `burn` entry
  of its own.
- **`Agent` and `Transition` in the prelude** (ADR 0095), so an agent
  that `run_suite` drives is written from `use rlevo::prelude::*`.
- **`Metric` in the prelude** (ADR 0099), the type an agent's
  `emit_metrics` returns, so the agent needs no path into
  `rlevo::core::fitness`.
- **`Rng` and `RngExt` in the prelude.** `Agent::act` and every
  strategy's `init`, `ask` and `tell` take a `&mut dyn Rng`, and the
  methods that draw, such as `random_range`, are on `RngExt`, which no
  signature names. A consumer added `rand` by hand, guessed its version,
  and then had to find the second trait. `use rlevo::prelude::*` now
  brings both; the rest of `rand` is `rlevo::core::rand`.
- **`rlevo::harness`**, the evaluation harness (ADR 0084). `rlevo` now
  depends on `rlevo-harness` unconditionally, at its default features,
  and re-exports it, so `cargo add rlevo` reaches `Suite`, `Evaluator`, the
  metrics and the reporters with no second manifest entry. Until now the
  harness was a dev-dependency of `rlevo`: its own tests reached it and a
  consumer did not. The cost is two first-party packages in every
  consumer's build, `rlevo-harness` and `rlevo-metrics-registry` (the
  dependency cone goes from 207 packages to 209), and no visualization
  crate. The `viz-report` feature, which forwards to the harness's
  `report` feature, now reaches a consumer; it could not while the harness
  was a dev-dependency.
- **Two harness examples, `ga_rastrigin` and `tabular_bandit`**, moved here
  from `rlevo-examples` (`cargo run -p rlevo --example tabular_bandit`).
  They spell every path through `rlevo`, as a consumer does, and
  `tabular_bandit` builds its `Suite` inline where it called a preset.
  Their results are unchanged.
- **A `neuroevolution_vs_gradient` example** (`cargo run --release -p
  rlevo --example neuroevolution_vs_gradient`): weight-only
  neuroevolution against backpropagation on CartPole, through the
  harness. CMA-ES searches the weights of a 4-16-16-2 policy network with
  no gradient, written as an `Agent` whose every training episode scores
  one candidate, so `run_suite` trains it under the same `train_steps`,
  seeds and evaluation episodes as PPO and DQN over the same network
  shape. It prints one table: each learner's weights, updates, mean
  evaluation return, solved trials and time. With no weight-only strategy
  type, it is also the worked example of searching a network's weights
  with a `ModuleReshaper`.

**Fixed**

- **The `ga_rastrigin` example's probe did not re-seed in `begin`.**
  `GenerationProbe` requires `begin` to re-seed, so that two runs of one
  probe produce the same metrics. The example's hand-written probe
  resampled its population from an RNG that kept advancing, and worked only
  because every trial builds a fresh probe. `begin` now re-seeds from a
  stored seed, and the population is sampled there and not in `new`. The
  example's printed results change once, because the first population is
  now the first sample from the seed where it was the second. Its
  documented sample output is now what it prints.

- **`README.md` and the crate docs said `rlevo = "0.3"`.** They now state
  the current version, 0.5.
- **The README's Quick Start used three items this release removes:**
  `CartPoleAction::random()`, and `Snapshot`'s `observation()` and
  `status()` methods, which are now its fields. It no longer compiled. It
  now reads the fields, and draws its random action from a seeded `StdRng`
  through `rlevo::core::rand`, with `random_range` from the prelude.

### `rlevo-core`

**Added**

- **`rlevo_core::agent`**, with the `Agent` trait and the `Transition` its
  `on_transition` hook is shown (ADR 0095); see Breaking changes.
- **`rlevo_core::rand`**, a re-export of the `rand` release whose `Rng`
  the crate's signatures take, so a caller seeds a generator
  (`rand::rngs::StdRng`) through it and needs no `rand` entry of its own.
  A generator from another `rand` release does not implement this one's
  `Rng`. The ask/tell guide's hand-seeded example and the harness README's
  agent now name it there.

**Changed**

- **`rlevo-core` no longer depends on `rand_distr` or `tracing`**, which
  it declared and never used. A crate that depends on `rlevo-core` alone
  now builds 16 packages, where it built 24. Nothing else changes: the
  crates that use them declare their own.

**Fixed**

- **`GenerationProbe`'s docs did not say who calls it or who implements
  it.** An evaluator calls it; a user implements it only for a generation
  loop of their own. The docs now say so, point at the recipe in
  `rlevo_evolution::probe`, and qualify the determinism clause for backends
  whose arithmetic is not deterministic.

### `rlevo-reinforcement-learning`

**Added**

- **Each agent reports its counters through `Agent::emit_metrics`**, so a
  harness trial's report carries them beside its own measurements. Every
  counter is a `Metric::Counter` named under `rl/`, a total since the agent
  was built: `rl/env_steps` and `rl/skipped_updates` from all eight agents;
  `rl/gradient_updates` from DQN, C51 and QR-DQN, `rl/critic_updates` from
  DDPG, TD3 and SAC, and `rl/iterations` from PPO and PPG; and
  `rl/dropped_transitions`, `rl/dropped_observations` and
  `rl/degenerate_action_selections` from the six off-policy agents. Each
  is what the agent's accessor of that name returns (`step` for
  `rl/env_steps`, `iteration` for `rl/iterations`).
- **Default networks for the value-side model traits** (ADR 0094). Until
  now every DQN, C51, QR-DQN, PPO, PPG, DDPG, TD3 and SAC user wrote a
  network by hand; the crate shipped heads for the policy traits only.
  `MlpQNetwork` (`DqnModel`), `MlpDistributionalQ` (`DqnModel` at output
  rank 3, for C51 and QR-DQN), `MlpValue` (`PpoValue`), `MlpActor`
  (`DeterministicPolicy`) and `MlpCritic` (`ContinuousQ`) are built like the
  heads, from a config with public fields through `try_init(&device)`,
  which validates it first. Each takes `hidden: Vec<usize>`, the hidden
  layers' widths (empty is a linear model), and works at any observation
  rank: it flattens the observation to `(batch, obs_dim)` before its first
  layer. `MlpActor` emits `tanh(..) * action_scale`, a range symmetric about
  zero. The hidden layers use `ReLU`, and `tanh` in `MlpValue`, as
  `CleanRL` does.
- **`Slot<M>` is public, re-exported as `algorithms::Slot`** (resolves
  #1122). Every agent holds its trainable networks in a `Slot`, and seven
  public agent types pointed readers at it to explain why a panic inside an
  optimizer step poisons the agent permanently. With `Slot` `pub(crate)`,
  that explanation rendered nowhere. `Slot` and its four methods (`new`,
  `get`, `step_with`, `is_poisoned`) are now public. The rationale that lived
  in the private `shared` module's docs has moved onto the type. It covers why
  a network must leave the agent for Burn's by-value `Optimizer::step`, and
  why a drop guard, `catch_unwind` or a per-step clone cannot close the one
  window that remains. The `ignore`d usage sketch is now a compiled doctest.
  An agent implemented outside the crate can hold its networks the same way.
  `step_with`'s closure-free signature is now public API; it is closure-free
  by design, because a closure would let callers put the forward pass back
  inside the poison window. The rest of `shared` stays private. Agent fields
  are still private, so `is_poisoned` cannot be called on a built-in agent's
  networks.

**Fixed**

- **22 public agent methods now document the poisoned-agent panic.** On DQN,
  C51, QR-DQN, PPO and PPG, every public method that reads a network through
  `Slot::get` (`act`, `act_greedy`, `inference_net`, `learn_step`, `update`,
  `record_step`, `finalize_rollout`, `policy_phase_update`,
  `maybe_aux_phase`) could panic on a poisoned agent with no `# Panics`
  section saying so. DDPG, TD3 and SAC already documented it.
  `clippy::missing_panics_doc` cannot see a panic inside a callee, so nothing
  flagged these. Where the read is conditional, the section states the
  condition: `act` on an exploring step, `record_step` on a non-truncated step,
  and `finalize_rollout` after an episode-ending step read no network. TD3's
  inline copy of the irreducibility argument now links to `Slot` instead of
  duplicating it.

### `rlevo-environments`

**Changed**

- **The 23 landscapes implement `rlevo_core::fitness::Landscape` with no
  cargo feature.** The impls sat behind `bench`, which pulled in the
  evaluation harness, although they use nothing from it: evaluating
  Rastrigin as a fitness function meant linking the harness. They are now
  compiled in every configuration. Each landscape's `impl Landscape` is
  its evaluation, in its own file, and the file of forwarding impls is
  gone. The `bench` feature itself is removed, with the preset `Suite`
  factories it gated; see Breaking changes.

**Fixed**

- **The twelve grid environments report their step cap as `Truncated`.**
  They reported `Terminated`: each folded `steps >= max_steps` into the same
  `done` flag as reaching the goal, and `build_snapshot` mapped every `done`
  to `Terminated`, although five of their configs documented `max_steps` as
  the step at which an episode is truncated. The off-policy agents mask the
  bootstrap on `is_terminated()`, and PPO and PPG bootstrap a truncated
  step's value (ADR 0048), so every capped grid episode trained toward a
  target with its future value dropped. A task that ends on the cap step
  (the goal, lava, a collision, `Done`) still reports `Terminated`. If you
  read `status` from a grid, a timeout is now `is_truncated()`;
  `is_done()` is unchanged.

- **The four bandits report their step cap as `Truncated`.**
  `KArmedBandit`, `ContextualBandit`, `NonStationaryBandit` and
  `AdversarialBandit` reported `Terminated` at `max_steps`, as their docs
  said. A bandit has no terminal state, so by `EpisodeStatus`'s own
  definition the cap is a truncation, and every environment with a step
  cap of its own now reports it the same way.

### `rlevo-evolution`

**Added**

- **`StrategyMetrics` and `CoEAMetrics` name what the loops report** (ADR
  0099): one associated constant per value, beside its accessor or field,
  which `EvolutionaryLoop` and `CoEvolutionaryLoop` emit through. A test
  pins the strings, since a report or recording an earlier binary wrote
  carries them.
- **`EvolutionaryLoop::is_done` and `CoEvolutionaryLoop::is_done`**: whether
  the generation budget is spent. They replace the `done` field of the
  removed `GenerationStep`, and `GenerationProbe::advance` is now this
  check followed by one `step`.
- **Documentation of how a loop is driven and why.** `EvolutionaryLoop`'s
  type docs give the three calls, the six things one `step` does and the
  reason `step` reports no status. `rlevo_evolution::probe` shows driving a
  loop by hand beside handing it to `rlevo::harness`.
- **A test that seeded trials do not depend on the thread count.**
  `parallel_trials_match_serial_trials` (in `crates/rlevo/tests/`) runs the
  same seeded trials on one thread, on four and on the default pool and
  compares every scalar bit for bit. A loop made to draw from a
  process-global generator fails it.
- **`fitness::sanitize_fitness` and `fitness::sanitize_fitness_tensor` are
  public** (ADR 0086, superseding one clause of ADR 0034). They are the
  crate's rule for a fitness that is not finite: `NaN` becomes
  `f32::NEG_INFINITY`, `+inf` becomes `f32::MAX`, everything else passes
  through, on canonical (higher is better) values. Two kinds of code call
  them. A `Strategy` you write maps the fitness its `tell` pulls to host
  through `sanitize_fitness`, because `tell` can be reached without the
  loop. A loop you write around `ask` and `tell` calls
  `sanitize_fitness_tensor(cost.neg())` before `tell`. Negate first: a
  `NaN` cost sanitised and then negated becomes the best member of the
  population. A run driven by `EvolutionaryLoop` calls neither. Both had
  the rule only in prose before. `sanitized_mean` and `sanitized_sum` stay
  private.
- **A test that a hand-written ask/tell loop matches `EvolutionaryLoop`.**
  `tests/hand_written_loop.rs` defines a strategy outside the crate,
  drives it once through the loop and once by hand with the two functions
  above, and compares what every `tell` received, bit for bit, on a
  fitness function that returns `NaN`, `-inf` and `+inf` costs.
- **A test of what the swarm schedule horizon does.**
  `tests/swarm_horizon.rs` runs GWO and the Salp swarm for 120 generations
  on a Sphere with its optimum away from the origin, once with the horizon
  at the budget and once at 500, on three seeds. Both converge in the
  first case and are still exploring in the second. A constructor that
  ignores its `max_generations` argument fails it.

**Changed**

- **A loop's seed is called its seed.** `EvolutionaryLoop` and
  `CoEvolutionaryLoop` called the seed they are built from a "base seed",
  in a private field, in their `Debug` output and in their docs. That is
  the name of `EvaluatorConfig::base_seed`, a different number: the one a
  suite's per-trial seeds are derived from. The loops now say `seed`
  throughout, and `Debug` prints `seed` where it printed `base_seed`. No
  public name changes; the docs of `new`, of `EvaluatorConfig::base_seed`
  and the guide state how the two relate (ADR 0085, Decision 10).

**Fixed**

- **`DeConfig` accepted a `Rand2Bin` population too small to run.**
  `validate` let `Rand2Bin` through at `pop_size = 5`, but the variant
  draws five members besides each target, so the second generation, the
  first to build trial vectors, panicked in the index sampler. The floor
  is now derived from the count the sampler draws: one more than it, and
  never below 4. `Rand2Bin` needs 6, and `pop_size = 5` is an `Err` from
  `validate` and from `EvolutionaryLoop::new`; the other four variants
  keep 4.
- **NEAT shared its offspring evenly whenever every fitness was negative**
  (GitHub issue 1067, ADR 0098), as every fitness is for a cost negated to
  canonical form, so selection between species stopped for the whole run
  without a sign. A generation whose smallest finite fitness is negative
  is now shifted until that value is zero before the shares are taken. A
  generation with no negative fitness is shared exactly as before, so no
  run that was valid changes.
- **WOA and the Salp swarm panicked after a generation whose every
  fitness was broken.** `tell` crowns a best only when a member scores
  above `-inf`, and a `NaN` is sanitised to `-inf`, so a first generation
  of all `NaN` left no best, and the next `ask` panicked on the missing
  one. Until a member scores above `-inf`, `ask` now steers by the
  population's best row, as GWO takes its leaders from the fitness cache,
  and `best()` stays `None`, so a broken member is never crowned. A run
  with a finite fitness in its first generation is unchanged.
- **Every in-tree run of GWO, WOA and the Salp swarm used the wrong
  schedule.** None set `max_generations`, so all ran on the constructors'
  500 whatever the loop's budget: the determinism test at 30 generations,
  the swarm suite at 120 and the three `*_converges_on_sphere_d10` tests
  at 600. Each now passes its own budget. Two numbers the swarm suite
  records change with it, on a 10-dimensional Rastrigin with its optimum
  at the origin: the Salp swarm's average goes from 42.1 to 11.9, and
  GWO's from exactly 0.0 to 2.2. The 0.0 came from GWO's pull toward the
  origin, which a schedule that never finishes leaves at full strength; on
  the same function moved to 1.7, GWO at 120 generations averages 36.5 on
  the old default and 15.2 with the horizon at the budget.
- **The documentation described a `reward` the evaluator no longer read.**
  The loop's type docs, the crate README and the co-evolution module docs
  said each `step` hands a reward to the benchmark evaluator. It has read
  typed metrics through `GenerationProbe::advance` since `BenchEnv` was
  removed. `rlevo_evolution::probe`'s module docs now show the two ways to
  drive a loop side by side.
- **The README's and the objective-adapter guide's examples read
  `best_fitness_ever` as a field.** It is an accessor,
  `best_fitness_ever()`; `StrategyMetrics`'s fields are private.
- **The ask/tell guide said the loop stops early and evaluates in
  parallel.** It does neither: it stops at `max_generations` and calls the
  fitness function once per generation. The guide now lists what it does
  add.
- **The reproducibility notes said parallel loops race, and they do not.**
  `EvolutionaryLoop`'s docs, the crate README and the ask/tell guide warned
  that loops run in parallel race on Burn's process-global generator and
  advised pinning `EvaluatorConfig::num_threads = Some(1)`. No strategy has
  drawn from that generator since the host-RNG convention; every draw comes
  from the loop's own RNG. Measured on `Flex` (Apple M2 Pro, 12 cores): 16
  seeded trials of each of GA, DE, EP, PSO and CMA-ES, 60 generations on a
  6-dimensional Rastrigin, gave bit-identical scalars on one thread, on
  eight and on the default pool. The notes now say so. They also said the
  `wgpu` backend takes an unrelated trajectory; it follows the `Flex` one,
  to within `5.7e-5` in best fitness over 60 generations in one measurement
  (GA, same problem, seed 42), with two `wgpu` runs bit-identical on that
  machine. Bit-identical repeats on `wgpu` are still not promised.
- **`docs/objective-adapters.md` could not be followed as written.** Its
  `BatchFitnessFn` snippet left out the required `sense`, it named a
  private type, `RowFitness`, as an adapter to reach for, it said the
  backend parameter is inferred when every example names it, and it never
  showed how its on-device objective is built. Corrected, and every example
  in it and in the ask/tell guide now uses the `rlevo` umbrella's paths, so
  one dependency runs them.
- **The crate README named modules that do not exist**
  (`algorithms::local_search` and `algorithms::coevolution`; they are
  `local_search` and `coevolution`) and taught the roundabout on-ramp. The
  quick start now implements `Landscape` and reads the minimiser back with
  `best()`, and NEAT and the bounded architecture search are listed among
  the `Strategy` implementations, which they are from this release (ADR
  0098).
- **`Strategy::tell`'s docs read as leave to skip sanitising.** They said a
  `tell` "may build leaders ... without a finite check" because the loop
  sanitises first, and two paragraphs later that an implementor owes a
  sanitise at the host pull. ADR 0034 Decision 3 and `rules.md` section 3
  make the second the rule; the docs now say only that, and name the
  function a strategy written outside this crate calls to do it.
- **Undocumented behaviour a first run meets.** Twelve `default_for`
  constructors search `[-5.12, 5.12]` and did not say so.
  `EvolutionaryLoop::best` returns the best genome so far, a
  `(1, genome_dim)` tensor, and said neither. `StrategyMetrics::generation`
  was documented as zero-based and is a count. The guides now note that
  genomes, fitness and metrics are `f32`.
- **The ask/tell guide's hand-written loop optimised the wrong way.** It
  passed the Sphere cost to `Strategy::tell` without negating it, and a
  strategy maximises, so the printed "best" rose from 121.06 to 209.72,
  the worst corner of the domain (the guide's own configuration: a default
  genetic algorithm, population 64, dimension 8, seed 42, 300 generations,
  `Flex`). It also used `gen` as a variable name, which is reserved in the
  2024 edition. The example now negates the cost and says why, and
  descends to 0.11.
- **The ask/tell guide still spoke Burn 0.21 in three places.** It said
  any `Backend` works because `init`, `ask` and `tell` are generic over
  `B`, it named `Backend::seed` as the generator a strategy must not use,
  and its harness example passed `Default::default()` as the device, which
  is wgpu in a build with the `wgpu` feature on. No type names a backend
  now: the guide says a strategy builds its population on the `Device` it
  is given, names `Device::seed`, and passes `Device::flex()`.
  `docs/rules.md`'s host-sampling rule named `B::seed(..)` too, and now
  names `Device::seed(..)`.
- **Strategy docs that contradicted the code.** Cartesian GP's `tell`
  gave its tie rule backwards: the best offspring replaces the parent when
  its fitness is at least the parent's, since fitness is maximised. Cuckoo
  Search said an abandoned nest carries positive infinity, where it
  carries negative infinity, and that its Lévy step drifts between
  backends, where it is computed on the host. PSO's constriction factor
  said `c1 + c2 <= 4` falls back to no contraction, where it expands and
  is infinite at 2; `validate` rejects that config for the constriction
  variant. `FireflyConfig::gamma` read as scaled to the bounds, which it
  is not. The `# Panics` sections of ABC, GWO and the Salp swarm named a
  `pop_size` floor that `init` checks only in debug builds; each now says
  what a release build does. WOA's and the Salp swarm's named a trigger,
  `ask` twice without a `tell`, that does not panic; those paragraphs are
  gone, and the panic they missed is fixed (above). Comments that named
  `B::seed` and Burn 0.21 now name `Device::seed` and Burn 0.22, the `ops`
  module lists the mutation operators it has, and `AcoRState::weights` and
  the classical ES module no longer claim a recomputation and a reuse that
  do not happen.

### `rlevo-hybrid`

**Changed**

- **`rlevo-hybrid` no longer depends on `rlevo-reinforcement-learning`.**
  No file in the crate used it: the modules that ship
  (`RolloutFitness`, `StatefulPolicy`) are built on
  `rlevo-core` and `rlevo-evolution`. A consumer that depends on
  `rlevo-hybrid` alone no longer compiles the RL crate, and nothing else in
  its dependency tree changes. No public item changes. The dependency
  returns with the first strategy that trains a gradient learner inside the
  evolutionary loop.

**Fixed**

- **The crate docs and README said `rlevo-evolution` never depends on
  `rlevo-core`.** It does. What it never does is name an `Environment`,
  and that is the boundary this crate marks.

### `rlevo-harness`

Named `rlevo-benchmarks` through 0.5.0; see Breaking changes.

**Added**

- **The episodic trial trains before it evaluates** (ADR 0095).
  `EvaluatorConfig::train_steps`, 0 by default, is the number of
  environment steps `EpisodicTrial` trains the agent for, through the new
  public `evaluator::train`, before its `num_episodes` evaluation episodes.
  The report holds the evaluation episodes only, and a random baseline run
  under the same config spends the same steps learning nothing. An
  episode cut at `max_steps` ends `Truncated` for the agent, after a last
  transition whose status is still `Running`. With `train_steps` at 0 a
  trial runs as before.

**Changed**

- **A `GenerationTrial` warns when `EvaluatorConfig::max_generations` cuts
  it short** (ADR 0085, Decision 9; the field is ADR 0099's). The cap is a backstop, 1000 by default,
  and it used to end a trial without a word: a loop with a budget of 1500
  under the default config reported 1000 generations and nothing else. Now
  the trial logs one `tracing::warn!` with the unit's name, the trial
  index and the cap. To learn whether the probe had budget left, the trial
  calls `advance` once more when it reaches the cap. A finished probe
  returns `None` and nothing happens, so a budget equal to the cap stays
  silent. An unfinished one runs one more generation, which is dropped: it
  is in neither the `generations` scalar, the reported metrics nor the
  wall clock, and a fitness function that counts its own calls sees it.
  Set `max_generations` at least as large as the probe's budget and
  nothing changes.

- **`report::OpenError::ManifestParse` carries `toml` 1.1's `de::Error`**
  (was `toml` 0.8). The harness moved to `toml` 1.1 and `base64` 0.23. A
  caller that names `toml::de::Error` to inspect this variant needs `toml`
  1.x in its own manifest; nothing else in the public API changes type.
  Recorded runs are unaffected: for a bare and a fully populated
  `RunManifest`, `toml` 1.1 writes the same `run.toml` bytes as 0.8 and
  reads back what 0.8 wrote.

**Fixed**

- **`GenerationTrial`'s docs did not say that the evaluator caps it.** A
  generation trial stops when its probe returns `None` or after
  `EvaluatorConfig::max_generations` generations, whichever comes first,
  and the cap defaults to 1000. The cap is now documented on
  `GenerationTrial`, on `EvaluatorConfig::max_generations`, on
  `GenerationProbe`, in `rlevo_evolution::probe` and in the ask/tell guide,
  with the warning described under Changed above.
- **`EvaluatorConfig::base_seed`'s docs did not say what it seeds.** It is
  the suite's seed, from which a seed for every trial is derived, not the
  seed of any one run. The README's table of the config's fields also
  showed no default for four fields that have one (`num_episodes` 100,
  `num_trials_per_env` 1, `max_steps` 1000, `base_seed` 0).

- **Two lines of the README's usage example did not compile.** The agent
  took `&mut dyn rand::RngCore`, a trait `rand` 0.10 does not have (it is
  `rand::Rng`), and the call was `run_suite::<_, MyAgent, _, _>(..)`, four
  generic arguments to a method that takes seven, under a comment that
  promised no turbofish. Nothing compiles a README, so nothing said so; the
  `byoe-1-thermostat` probe did, with each line tried as an outside author
  would write it. The example now reads `run_suite(&suite, |_seed| MyAgent,
  &mut reporter)`.

### Infrastructure

**Changed**

- **Three probes no longer add `rand` by hand.** `byoe-1-thermostat`,
  `byoe-1-tank-farm` and `byoa-1b` import `Rng` (and `RngExt`) from
  `rlevo::prelude`, and their manifests name `rlevo` alone, so step 2
  passes and each verdict reads `passes.` with no finding.
- **The `consumer-umbrella` probe builds a network.** It was an empty
  `main`, measured for its dependency list. It now also derives a `Module`
  and a `Config` through `rlevo::burn` and builds one default network, the
  way the umbrella's crate docs say to. Burn's derives expand to `burn::`
  paths, so the derive needs `use rlevo::burn;` in scope, and only a crate
  outside the workspace can show that: a doctest of `rlevo` has `rlevo`'s
  own `burn` in scope. Its package counts do not change.
- **The benches, the integration tests and two examples build their
  networks from the RL crate's defaults.** 39 hand-written networks are
  gone, `crates/rlevo/benches/support/` with them; the two SAC actors in
  the benches were copies of the shipped `SquashedGaussianPolicyHead` and
  use it. Each default is built with the copy's own layer widths, and
  builds the same parameters from the same seed, bit for bit, so no seeded
  result moves. The networks that stay are the convolutional ones and the
  test fixtures with hand-set weights or a ReLU on the Q output. The DQN,
  C51 and PPO READMEs no longer point at examples that do not exist.
- **The report client owns its wire-format test.**
  `tests/wire_format_compat.rs` moved from `rlevo-harness` to
  `rlevo-benchmarks-report-client`, which now dev-depends on the harness
  (with `record`) and on `rlevo-core`; the harness no longer dev-depends on
  the client. The edge now points from the visualization layer to the
  production crate. The harness's test build falls from 270 packages to
  144, with no Leptos, and the client's rises from 172 to 265, Burn among
  them, through the harness's `record` feature (`cargo tree -e normal,dev`).
  A plain `cargo test -p rlevo-benchmarks-report-client` runs the test,
  which needed the harness's `record` feature turned on by hand before.
- **The `byoe-1-thermostat` probe adds one crate by hand, where it added
  two.** The harness crate leaves its manifest and its harness file names
  `rlevo::harness` (ADR 0084). Its step 2 now reports `1 additional
  crate(s) required by hand: rand`. `consumer-umbrella` reaches all eight
  published crates and counts 210 packages, where it counted 208 and
  listed two crates as unreached.
- **An example's home is decided by what it needs** (`docs/rules.md`
  sections 5 and 11). Using the harness no longer sends an example to
  `rlevo-examples`; needing one of its `record` or `report` features, or
  an unpublished crate, does.

**Added**

- **The `rlevo-algo` template.** Three `cargo-generate` templates under
  `templates/rlevo-algo/`, one per seam an author implements: `agent`
  (`Agent`), `environment` (`Environment`, with `HostRow` on its
  observation) and `strategy` (`Strategy`). A generated crate depends on
  `rlevo` alone and works as it stands: `cargo run` trains and measures the
  author's placeholder beside a random baseline and a shipped reference
  (`DqnAgent` over `MlpQNetwork`, or `CmaEs`) under one configuration and
  prints the rows as a Markdown table; `cargo test` runs tests of the
  seam's contract, among them that the agent's TD target bootstraps through
  a `Truncated` step and not a `Terminated` one. `cargo generate --git
  https://github.com/anthonytorlucci/rlevo --tag <release>
  templates/rlevo-algo` offers the three. `crate-tests.yml` renders each
  seam as `cargo generate` would, then builds, lints with `clippy -D
  warnings`, tests and runs it on every pull request, as `probe
  (rlevo-algo-<seam>)`. Each seam's `rlevo` line and the command's tag must
  name the release the checkout builds.
- **A learner's walk, `learner-1`.** The README's Quick Start, copied as
  written into a crate outside the workspace: its dependency block becomes
  the manifest's, its program `src/main.rs`. The program must build, exit
  zero, and print the line it now prints when its episode ends
  (`Episode over: Terminated`), so a run that exits zero having done
  nothing fails. Before anything is packaged, every `rlevo` dependency line
  in the README and in the umbrella's crate docs must name the release the
  checkout builds, so a version bump turns the probe red until they
  follow. Nothing compiled a README before; the Quick Start had stopped
  compiling, unnoticed. The umbrella's examples are not copied yet: most
  include a sibling module or name a member crate that `rlevo` alone does
  not give a learner.
- **CI documents each crate at partial feature sets.** The `docs` job
  documented the workspace at its default features and at all features,
  and neither run documents a crate with one feature on and another off.
  It now also documents each publishable crate that has features alone,
  at no features and at each feature by itself: 19 runs, read from the
  manifests. Its first run found a link that broke with one feature on and
  another off, in docs since deleted with the live TUI.
- **An optimiser author's walk, `byoa-1b`.** A `(1+1)` hill-climber and a
  control whose `ask` returns its starting point, both written against the
  `Strategy` seam from outside the workspace, run on the shipped `Sphere`
  through `EvolutionaryLoop` and `Evaluator::run_trials`, in seven steps.
  Step 6 requires each trial's `ea/best_fitness_ever` to stay where it
  started for the control, to start at the same value for both, and to end
  strictly lower for the hill-climber; a metric that did not follow the
  search would let the control score as well. Step 7 runs both again and
  requires every scalar but the wall clock to repeat bit for bit. Its step
  2 records one crate added by hand, `rand`, because `Strategy::init`, `ask`
  and `tell` take `&mut dyn rand::Rng`. `crate-tests.yml` runs it on every
  pull request as `probe (byoa-1b)`.
- **A landscape author's walk, `byoe-2`.** The first probe of the
  evolutionary path. An invented cost surface, written against `rlevo::core`
  alone, is wrapped with `FromLandscape`, searched by the shipped `(μ+λ)`
  evolution strategy in an `EvolutionaryLoop`, and run through
  `Evaluator::run_trials` as a `GenerationTrial`, in six steps. The last
  runs the suite twice from one seed, for one generation and for thirty,
  and requires each trial's `ea/best_fitness_ever` to fall, and never below
  the surface's known minimum. It needs no crate beside `rlevo`.
  `crate-tests.yml` runs it on every pull request as `probe (byoe-2)`.
- **`cargo xtask guards`: the layering rules, checked.** Six rules no
  compiler checks, each read where it can be broken: `rlevo-evolution`
  names no path into the environment contract (ADR 0002); no published
  crate depends on `rlevo-harness` but the umbrella, and
  `rlevo-environments` only under `record`; the umbrella's default features
  turn on no viz, recording or `rerun` feature; no published crate reaches
  `ratatui`, `crossterm`, `leptos`, `axum`, `wasm-bindgen` or `rerun` at its
  default features, in its build or its test build (`docs/rules.md`
  section 10, now checked rather than stated); no workspace manifest names
  `ratatui` or `crossterm`, in any section or behind any feature (ADR
  0096); and the five `katex-header.html` copies are byte-identical.
  `crate-tests.yml` runs it on every pull request as `layering guards`.
- **A second environment author's walk, `byoe-1-tank-farm`.** Two tanks in
  series, written from scratch against `rlevo::core`, walked through the
  same six steps as `byoe-1-thermostat` over what that probe does not cover:
  a rank-2 observation over a rank-1 state, a bounded continuous action
  (`ContinuousAction` and `BoundedAction`) whose out-of-range and `NaN`
  commands must be rejected without changing anything, and an episode that
  an overflow terminates or the shipped `TimeLimit` wrapper truncates. Step
  4 checks a step after each ending against the guard that owns it, the
  farm's for the overflow and the wrapper's for the truncation; step 6 runs
  the farm through `TimeLimit` under `Evaluator::run_suite` and requires
  every episode to end at the wrapper's 60 steps, not the evaluator's cap.
  Its step 2 records the thermostat's finding, `rand`. `crate-tests.yml`
  runs it on every pull request as `probe (byoe-1-tank-farm)`.
- **`cargo xtask probe <name>`: outside-in probes.** A probe packages the
  workspace, extracts the crates into a scratch directory outside the
  checkout, and builds a small consumer crate against them through a
  `[patch.crates-io]` table, so it sees what a `cargo add rlevo` user sees:
  packaged files and public API, with no path dependency and no unpublished
  crate. It fails unless every `rlevo` crate in the probe's resolved graph
  came from that stage. Four probes land with it. `byoe-1-thermostat` walks
  an environment author's path in six steps, from an empty crate to a run
  through `Evaluator::run_suite`, and names the step that fails;
  `consumer-core` builds that author's environment file against `rlevo-core`
  alone; `consumer-umbrella` and `consumer-ppo` measure a dependency list's
  package count, Burn package count and cold build. The first run found two
  crates an environment author must add by hand beside `rlevo`: the
  harness crate, because the harness is not reachable through the
  umbrella, and `rand`, because `BenchableAgent::act` takes `&mut dyn
  rand::Rng`. `crate-tests.yml` runs every probe on each pull request, which
  is also the only build of the packaged crates against each other. `xtask`
  joins the fast tier with the runner's unit tests. Set
  `RLEVO_PROBE_SCRATCH` to choose where runs are staged.
- **`tools/public-surface.sh <crate>`** lists a crate's public surface from
  rustdoc's JSON output, one item per line: items, inherent methods, public
  fields and re-exports. The diff of two listings is a change's surface
  delta, which a pull request that touches the public surface now reports
  (ADR 0081). It needs `jq`, and sets `RUSTC_BOOTSTRAP=1` to read the
  unstable JSON format on the pinned toolchain.

**Changed**

- **`docs/rules.md` section 12 no longer asks for a GitHub issue for every
  deferral.** An issue is still required for a known bug or gap, a
  limitation a user can hit, an unowned follow-up, a `TODO` or stub, and an
  unfixed QA finding. Where an accepted ADR in the same change names what is
  left in place and the decision that owns it, the ADR is the record, and an
  option not taken belongs in the ADR's alternatives. An issue should give
  the command that measures a count, not only the count.
- **The toolchain pin moves from Rust 1.94.1 to 1.99.0**
  (`rust-toolchain.toml`); rustup installs it on first use. The newer
  compiler, Clippy and rustdoc asked for changes that alter no behaviour:
  two test modules name `Strategy` explicitly, because a trait reached
  through two glob imports is now a future-incompatibility warning; 34
  emptiness assertions carry a failure message (`clippy::assert_is_empty`);
  five averages use `midpoint`; five doc links drop a redundant target.
  `Cargo.lock` is refreshed within semver, which replaces the yanked
  `chacha20` 0.10.0.
- **`rustdoc::private_intra_doc_links` and `rustdoc::redundant_explicit_links`
  are now `deny`** in `[workspace.lints.rustdoc]`, alongside
  `broken_intra_doc_links`. Publishing `Slot` cleared the last 26 warnings, so
  `cargo doc --workspace --no-deps` is now warning-free under both default
  features and `--all-features`, and the `docs` CI job fails on a new private
  or redundant link. `docs/rules.md` gains a panic-contract row for
  `Slot::get` / `Slot::step_with`, the first row whose condition is a state
  rather than an argument.

## [0.5.0] – 2026-09-19

### Breaking changes

- **`TrialReport::absorb_metrics` no longer overwrites a harness-owned metric
  name; a caller reporting the harness's own measurements must switch to the
  new `absorb_harness_metrics`** (resolves #1118, ADR 0079). Previously
  `absorb_metrics` was last-writer-wins: an agent or probe emitting a
  harness-owned key (`return/mean`, `wall_clock_seconds`, `generations`, any
  `return/`/`episode_length/`/`throughput/`-prefixed name, …) silently
  replaced the harness's own value with no error, no warning, and no record —
  the resulting report was byte-identical to one where the harness had
  genuinely measured that value. **This is a breaking behavioural change with
  no compile error**: `absorb_metrics`' signature is unchanged, so a call site
  relying on the old override keeps compiling and simply stops overwriting.
  The symptom to look for is a metric now appearing under `agent/<name>`
  instead of `<name>`, with `<name>` listed in the new
  `TrialReport::displaced_metrics` field, and one `tracing::warn!` line at the
  collision. If your `Trial` implementation reports measurements the trial
  *itself* made (episode returns, step counts, wall-clock time, generation
  counts) — not something an agent or probe handed back — call
  `absorb_harness_metrics` instead; it keeps the old unchecked,
  last-writer-wins behaviour and is the privileged path new harness-owned
  measurements should use. Agent- and probe-sourced metrics keep calling
  `absorb_metrics`, unchanged.

  `TrialReport` also gains a new `pub displaced_metrics: Vec<String>` field,
  which breaks any external struct-literal construction of `TrialReport`
  (`TrialReport { .. }` without going through `TrialReport::new`). No in-repo
  construction is affected — every call site already goes through `::new`.
  JSON reports gain a `displaced_metrics` key; this is tolerant in both
  directions. No `deny_unknown_fields` exists anywhere in the workspace, so an
  older reader parsing a report produced by this version ignores the new key
  rather than failing, and `#[serde(default)]` on the field means an existing
  `.ckpt.json` checkpoint written by an earlier binary — which has no
  `displaced_metrics` key at all — still resumes correctly under this
  version, decoding to an empty vec.

- **`BenchEnv`, `BenchStep`, and `BenchError` are removed from `rlevo-core`**,
  along with the `rlevo_benchmarks::env` shim module and the crate-root
  `rlevo_benchmarks::{BenchEnv, BenchError, BenchStep}` re-export (ADR 0077).
  Nothing in the workspace implemented or used them by the time they were
  deleted. Migration depends on what the type is:

  - **An episodic environment**: implement
    `rlevo_core::environment::Environment<D, SD, AD>` with
    `RewardType = ScalarReward`. `Evaluator::run_suite` now binds on it
    directly and infers `D`/`SD`/`AD` from the `Suite<E>` you pass, so no
    adapter and no turbofish are needed. `SnapshotBase<R, Obs, Rew>` supplies
    the `Snapshot` impl. `BenchAdapter` is deleted; envs are registered as
    themselves.
  - **A self-paced loop** (an evolutionary generation stepper, say): implement
    `rlevo_core::evaluation::GenerationProbe` — `begin()`, then
    `advance() -> Option<Metrics>` until the budget is spent — and drive it with
    `Evaluator::run_trials` and `GenerationTrial`. Metrics are typed, so the
    single `f64` reward `BenchStep` carried is no longer a constraint.

  Errors that arrived as `BenchError::{Reset, Step}` now arrive as
  `EnvironmentError` directly; the variant tag was redundant with call-site
  context. `Evaluator::run_suite` keeps its name, argument order, and
  behaviour, and gains three inferred const parameters.

  Background: ADR 0075 found the trait's object-safety rationale unsound (its
  erasure was on the rank axis, while `Observation`/`Action` — what actually
  differs between environments — survived it), and ADR 0076 replaced it with
  the `Trial` seam.

- **`ReplayBufferError` loses its `TensorConversionError(String)` and
  `BatchError(String)` variants, and becomes `#[non_exhaustive]`** (resolves
  #411). Neither variant was constructible in practice — no code in this
  workspace or its predecessor ever built one — so the only code a removal can
  break is an exhaustive `match` on the enum. Add a wildcard arm; the
  `#[non_exhaustive]` attribute now requires one anyway, and in exchange a
  future variant stops being a breaking change. No persisted data is involved:
  `ReplayBufferError` does not derive `serde`, so no wire or config format
  changes. (Other types in `replay/` — `PrioritizedReplayConfig`,
  `UniformReplayConfig`, `PrioritizedReplaySettings`, `Priority`,
  `ImportanceExponent` — do derive it, and are untouched.)

- **All eight agent error enums lose their unconstructed variants and become
  `#[non_exhaustive]`** (resolves #1070, and subsumes #467 and #484). The six
  off-policy enums — `DqnAgentError`, `C51AgentError`, `QrDqnAgentError`,
  `DdpgAgentError`, `Td3AgentError`, `SacAgentError` — drop
  `TensorConversionFailed(String)`, `Buffer(#[from] ReplayBufferError)` and
  `Io(#[from] std::io::Error)`, keeping `InvalidAction` and `Polyak`.
  `PpoAgentError` and `PpgAgentError` drop `TensorConversionFailed(String)`,
  `InvalidConfig(String)` and `Io(#[from] std::io::Error)`, keeping
  `Environment` and so becoming one variant wide. Twenty-four variants in
  total, none of which any code in this workspace ever constructed. Migration:
  as above, an exhaustive `match` needs a wildcard arm, which
  `#[non_exhaustive]` now requires anyway and which buys future variants for
  free. The three `#[from]` impls go with their variants, so a `?` that
  converted a `ReplayBufferError` or an `std::io::Error` into an agent error no
  longer compiles — no such site exists in this workspace, and for
  `ReplayBufferError` none is possible (see below). No persisted data is
  involved: none of the eight derives `serde`.

- **`AgentStats<T>`'s four `pub` fields become private, behind `#[must_use]`
  accessors** (resolves #407). `total_episodes`, `total_steps`, `best_score` and
  `recent_history` are now read through `total_episodes()`, `total_steps()`,
  `best_score()` and `recent_history()`, and `recent_history.len()` becomes
  `recent_len()`; the bound itself is readable as `window_size()`, which was not
  reachable before at all. One wrinkle worth calling out, because the compiler
  reports it as a type error rather than a missing field:
  `let history = &agent.stats().recent_history;` becomes
  `let history = agent.stats().recent_history();` — the `&` is dropped, since
  the accessor already returns a reference.

  The invariant at stake is `recent_history.len() <= window_size`. `record()`
  has always maintained it, popping the front before pushing once the window is
  full — but a `pub` field let any external caller `push_back` past the window,
  or advance `total_episodes` without touching the history and desync the
  lifetime counters from it. `docs/rules.md` §3 lists precisely this shape of
  bound for `History` and `ReplayStrategy` ("`len()` never exceeds capacity")
  among the invariants a type must enforce rather than merely document; §2's
  Struct Field Encapsulation rule (ADR 0055) names the remedy this entry
  applies — private fields, `#[must_use]` read accessors named after the field.

  No test could have caught this, and the reason is the point. All 19 call sites
  across 10 files — nine integration suites and production code at
  `algorithms/ppo/train.rs:297` — only ever
  *read* these fields, which the accessors still permit; nothing anywhere in the
  workspace ever wrote to one. A test can only observe a missing guard by
  tripping it, so the defect was unreachable from inside this repository and
  reachable only by a downstream user of the published crate. (The issue itself
  understates the surface as a single three-line test site; the verified figure
  is the 19/10 above, and the migration is read-only at every one of them.)

- **`PixelGridState::new` becomes fallible and is no longer `const`**: it is now
  `pub fn new(agent: u32, goal: u32) -> Result<Self, StateError>`, rejecting any
  cell index `>= CELL_COUNT` (resolves #542, with the panic itself recorded under
  `rlevo-environments` below). The old signature was `pub const fn -> Self` and
  documented its own indices as unvalidated, which left the type's one real
  invariant — the one `Observable::project` dereferences the pixel buffer with —
  enforced nowhere. Validating at the only public construction path mirrors
  `ContextualBanditObservation::new`, the existing precedent in this crate.

  Migration is a `.expect("…")` or a `?` at each call site; the workspace's own
  sites are literal-index test and benchmark fixtures, where an `.expect` reads
  as the assertion it is. The loss of `const` is the sharper break: `new` can no
  longer initialize a `const` or `static` item, and no `const fn` can call it.
  Where the indices are construction-provably in range and the state is built
  inside this crate, the struct literal remains available and is what
  `PixelGridEnv::initial_state` now uses, rather than laundering an unreachable
  error path back to the caller. No persisted data is affected:
  `PixelGridState` derives only `Debug, Clone` — it has no `serde` derive — so
  no checkpoint, replay buffer, or config format contains one.

### `rlevo-metrics-registry`

**Added**

- **The canonical `skipped_updates` row** (for #346, ADR 0072). ADR 0056's
  `FiniteLossGuard` skips `backward()` and the optimizer step whenever a loss
  comes back non-finite, so a run can discard an arbitrary fraction of its
  gradient updates while every other reported number — reward, loss, `n_updates`
  — stays plausible. Until now that fraction was not a metric at all, only a log
  line, so it never reached a plot or a saved run. The row is `Rl` /
  `PerUpdate`, unit `"updates"`, `LowerIsBetter`, placed immediately after
  `n_updates` because the pair is only meaningful read together: applied updates
  are $\text{n\_updates} - \text{skipped\_updates}$. It is **cumulative**, not per-interval — a
  per-interval count would be a function of `log_every`, a logging parameter,
  which would make two runs of the same configuration incomparable purely
  because one logged more often. Per ADR 0015's registry promise, adding the row
  is the whole integration: the live benchmarks TUI and the on-disk record pick
  it up with no `rlevo-benchmarks` change. The descriptor set is additive and
  nothing matches it exhaustively, so no consumer breaks.

### `rlevo-benchmarks`

**Added**

- **`metrics::core::RETURN_NON_FINITE_STEPS`**, the metric key
  `return/non_finite_steps` (for #1115, ADR 0078). Emitted on **every** trial,
  including as `0`, so a consumer can tell "this trial saw no non-finite
  rewards" from "this build of the harness does not report the quantity". It
  counts **steps, not episodes** — a poisoned return records that an episode was
  affected, never how many of its steps were — and is `return/`-prefixed so a
  free-form agent metric cannot collide with it. It reaches the JSON report; the
  TUI and the static-HTML report read a different channel and surface the
  warning line instead.

- **`metrics::core::is_harness_reserved`** and **`metrics::core::GENERATIONS`**
  (for #1118, ADR 0079). `is_harness_reserved(name: &str) -> bool` is the
  public predicate behind the re-homing described below — it reports whether
  a metric name belongs to a harness-owned prefix (`return/`,
  `episode_length/`, `throughput/`, `agent/`) or exact key (`success_rate`,
  `wall_clock_seconds`, `generations`). `GENERATIONS` is the new `pub const`
  key (`"generations"`) `GenerationTrial` now uses in place of a raw string
  literal.

**Fixed**

- **A benchmark trial produced a different *artefact* depending on whether the
  binary was built in debug or release** (resolves #1115). `EpisodicTrial::run`
  carried a `debug_assert!` on reward finiteness. In release it compiled away
  and the trial completed with a `NaN` or `inf` `return/mean`; in debug it
  panicked into `run_trials`' `catch_unwind`, whose handler replaces the trial
  with a **fresh** `TrialReport` marked `errored` — discarding every episode the
  trial had already completed — and under `fail_fast` aborted the rest of the
  suite. The assertion guarded nothing either way: `total_reward += reward` ran
  unconditionally in both profiles. It is replaced by a per-trial count, one
  summary `tracing::warn!` naming the environment and the total, and the
  `return/non_finite_steps` counter above; accumulation stays raw, so a poisoned
  return is still reported rather than quietly repaired. ADR 0078 records the
  reasoning, including why a counter and not a log line alone.

- **An agent- or probe-emitted metric could silently overwrite a harness
  measurement, with no error, no warning, and no record** (resolves #1118,
  ADR 0079). `TrialReport::absorb_metrics` was last-writer-wins, and both
  trial shapes — `EpisodicTrial` and the previously-untested
  `GenerationTrial` — absorbed agent/probe output *after* their own
  measurements, so an agent emitting `return/mean`, `wall_clock_seconds`,
  `generations`, or any other harness-owned key replaced the harness's own
  value; the resulting report was indistinguishable from one where the
  harness genuinely measured that value. `absorb_metrics` now re-homes a
  colliding key to `agent/<name>`, records the original key in the new
  `displaced_metrics` field (see Breaking changes, above), and warns once per
  collision. Harness-owned measurements move to the new privileged
  `absorb_harness_metrics`. `agent/` is itself reserved, so an agent cannot
  place a metric directly in the re-homing landing zone. `GenerationTrial`
  also gains a proper `GENERATIONS` metric-key constant, replacing a raw
  string literal, and the same collision test coverage `EpisodicTrial` already
  had.

  **Why the existing test missed this**: ADR 0078's own
  `agent_metrics_are_absorbed_after_the_harness_counter` test asserted, by
  name, that an agent naming the exact key `return/non_finite_steps` *should*
  win over the harness's own count — it pinned the defect as a contract
  rather than catching it, and its own commentary said as much: reversing the
  assertion "would be a change to `absorb_metrics`' contract and needs its
  own ADR, not a test edit." This is that ADR; the test is now inverted (and
  renamed `an_agent_cannot_overwrite_the_harness_non_finite_count`) to assert
  the harness value survives. `GenerationTrial` had no collision test at all
  before this change.

### `rlevo-core`

**Added**

- **`config::at_most` and `ConstraintKind::TooLarge`**, the upper-bound
  counterparts to the existing `at_least` / `TooSmall` pair (for #404). The
  validation helpers could express "a count must be at least *n*" but had no way
  to express a ceiling at all, which is why every `usize` capacity field in the
  workspace was validated on one side only. `TooLarge` is a new variant on an
  existing enum and nothing in the workspace matches `ConstraintKind`
  exhaustively, so no caller breaks.

- **`util::checked_combinations`**, a fallible counterpart to `combinations`
  returning `Option<u64>` (for #927). `combinations` has to answer *something*
  for arguments whose binomial coefficient is simply not representable, and the
  only honest answers are a panic or an `Option`; callers that count
  configurations from sizes they did not choose themselves now have the
  non-panicking one. It returns `Some(0)` for `k > n` exactly as `combinations`
  does, so it is a drop-in for every input the infallible helper accepts.

**Changed**

- **The `Reward` trait now states its finiteness obligation, and says what the
  framework does when it is broken** (resolves #1115, ADR 0078). The trait
  required `Into<f32>` and said nothing at all about `NaN` or infinities, while
  four sites downstream each handled one differently. A new `# Finiteness`
  section states that implementors *should* yield finite values and enumerates
  what each layer actually does when they do not; `ScalarReward` and
  `Environment::step`'s `RewardType` gain pointers to it. **No runtime check is
  added, and none is deferred** — `Reward` is a *trait*, so validating one
  concrete implementor closes nothing for an environment that ships its own.

- **The `agent` module's documentation no longer names the version it is empty
  in** (resolves #936). Every doc site describing the placeholder module carried
  a version stamp, and between them they gave three different answers: the
  crate-level module map in `lib.rs` said `v0.1.x`, the `pub mod agent` doc
  comment said `v0.3.x`, and both the module's own header in `agent.rs` and the
  crate `README.md` said `v0.1.0` — while the workspace has been on `0.4.0` for
  some time, so every one of them was stale regardless of which you believed.
  The stamps are deleted rather than corrected to `0.4.x`: a version number in
  prose about an unimplemented module carries no information a reader can act
  on, and keeping one only guarantees the next release bump re-falsifies each
  copy. All of them now read "while the unified agent trait hierarchy
  stabilizes", which is the condition that actually governs when the module
  fills in. `docs/rules.md` loses a hardcoded `0.1.0` for the same reason,
  stating the workspace-inheritance mechanism instead of the value it currently
  carries.

**Fixed**

- **`util::combinations` returned wrong counts — silently, in release — for
  binomial coefficients that fit comfortably in a `u64`** (resolves #927,
  closes #933). The naive loop multiplied before dividing, so its *intermediate*
  product overflowed long before the answer did, and in release builds that
  overflow wrapped instead of panicking. `C(66, 33)` is
  `7_219_428_434_016_265_740`, well under `u64::MAX`
  (`18_446_744_073_709_551_615`), yet the helper returned
  `128_965_714_594_187_190` — a plausible-looking number some $56\times$ too small,
  with nothing to distinguish it from a correct one.
  Sweeping `n < 200`, 2603 `(n, k)` pairs whose exact value is representable
  came back corrupted this way.

  The fix accumulates in `u128` over the `C(n - k + i, i)` recurrence, whose
  every partial result is an exact integer, and reduces by the symmetry
  `C(n, k) == C(n, n - k)` first. Every representable coefficient is now
  computed; `combinations` panics only when the *exact* result exceeds
  `u64::MAX` (first at `n = 68`, where `C(68, 31)` and up no longer fit), a
  contract now stated in its `# Panics`
  section and in the `docs/rules.md` panic table. The signature is unchanged.
  Note that the fix rejected in the issue thread — bolting `checked_mul` onto
  the naive loop — would have panicked on all 2603 of those pairs rather than
  computing them.

  **Why the existing tests missed it**: the largest case they covered was
  `C(54, 6)`, and the first intermediate overflow happens at `n = 63`. Every
  assertion sat far inside the safe region `n <= 62`, so the coverage was not
  merely thin near the boundary — it never approached it. A "does it panic?"
  test would not have helped either, since release builds wrap rather than
  panic; the new regression tests pin exact values.

- **`Metric::Counter`'s rustdoc contradicted `absorb_metrics`' actual
  behaviour** (part of #1118, ADR 0079). The variant's doc described a count
  "the harness *may accumulate* across trials"; `absorb_metrics` (and the new
  `absorb_harness_metrics`, `rlevo-benchmarks`) never accumulated — they
  insert, replacing whichever value previously occupied that key. ADR 0078
  recorded the tension without resolving it. Fixing it by making `absorb`
  actually accumulate was rejected: every metric name that collides in
  practice (`wall_clock_seconds`, `return/mean`, `generations`,
  `success_rate`) is a `Metric::Scalar`, not a `Counter`, so accumulation
  would not touch the collisions that matter; it would also break
  `absorb`'s idempotence under repeated calls, and `TrialReport` has no scope
  wider than one trial for "across trials" to describe. The doc was corrected
  instead, delegating the emission-cadence contract to
  `MetricsProvider::emit`'s existing drain-and-reset rule rather than
  restating it a second time on the variant — the first draft of this fix
  wrote a competing "running total to date" sentence that contradicted
  `emit`'s rule four lines below it in the same file.

### `rlevo-environments`

**Fixed**

- **The agent's carried item never reached the grid observation; the agent's
  own view cell reported the world entity it stood on instead** (resolves
  #1027, ADR 0073). `dynamics.rs` gates door-unlocking on `agent.carrying`
  and `unlock_pickup.rs` gates episode success on it, so `door_key`,
  `unlock`, and `unlock_pickup` had reward and transition dynamics that
  depended on hand state the policy's own observation never carried in any
  form — a policy could not condition on "am I holding the key" from what it
  saw, only infer it from action history. `grid::stamp_carried` now writes
  the agent's own view cell as `Some(agent.carrying.unwrap_or(Entity::Empty))`,
  called from `mask_view` after the occlusion dispatch, mirroring canonical
  Minigrid's `gen_obs_grid` order (slice → rotate → occlude → stamp the
  carried object).

  **Why the existing per-env occlusion tests missed this**: every one of
  them compares two *emitted* observations — occluded against see-through —
  cell by cell, so the agent's own cell moves identically on both sides of
  the comparison and no assertion could ever see the difference between
  "world entity" and "hand." Separately, every existing fixture starts the
  agent standing on `Entity::Empty` with an empty hand, which is exactly the
  one case where the old code and the fix produce the same byte — the
  defect was invisible to both dimensions the coverage varied along.

  Tensor shape and the serde wire format are unchanged (`GridObservation`
  stays `[7, 7, 3]`, `GoToDoorObservation` stays `[7, 7, 4]`, no struct
  gains a field), so any rollout or replay buffer recorded before this
  change still deserialises without error — it is silently wrong rather
  than loudly wrong, having recorded the world under the agent instead of
  its hand.

  One more consequence worth calling out on its own: because `Goal` and
  `Lava` are both passable and the agent steps onto them before the
  terminal match fires, the agent's own view cell now reads `Empty`
  (empty-handed) instead of `Goal`/`Lava` on the terminal frame of eight
  goal-reaching and three lava environments, whether or not anything is
  carried. This changes observed bytes but breaks no compilation and no
  persisted format, so it is recorded here rather than under Breaking
  changes, whose entries above are all compile-time API breaks.

- **Projecting a `pixel_grid` state with an out-of-range cell index aborted the
  process** (resolves #542). `PixelGridState::new(25, 0).project()` panicked with
  `range end index 1203 out of range for slice of length 1200`: `paint_cell`
  computed a pixel block from a cell index nothing had range-checked and wrote
  past the end of the frame. `State::is_valid` had encoded exactly the missing
  predicate since the type was written, and had zero production callers —
  `Observable::project` never consulted it, and `impl Sensor<3, 1, 1>`, added
  later by the ADR 0047 migration, inherited the same gap, which made the panic
  reachable through the environment's own emission path rather than only through
  a direct `project` call.

  **Why the existing tests missed it**: `is_valid_rejects_out_of_range` asserted
  the predicate on an out-of-range state but never projected one, and every
  `project` test used in-range indices. The predicate was covered; the code it
  was supposed to protect was not — no test ever put the two together, which is
  the only way the gap could have shown up. (The issue speculated the bad state
  would arrive from "a deserialized checkpoint." It cannot: `PixelGridState`
  derives only `Debug, Clone` and has no `serde`. The real exposure was the
  public unvalidated `new`, which is why the fix is the fallible constructor
  recorded under Breaking changes.)

  `paint_cell` is now total in `cell`: a `debug_assert!` fires in debug builds,
  and an early return placed *ahead of the divide* leaves the block unpainted in
  release instead of writing out of bounds. The placement matters beyond the
  panic — on a 32-bit-`usize` target, a large `cell` makes the row arithmetic
  wrap and can land the write back inside the buffer, silently corrupting a
  pixel belonging to a valid cell; per-write bounds checks would not close that.
  `PixelGridEnv::reset` and `step` additionally assert
  `self.state.is_valid()` in debug builds, immediately after writing the state
  and before the sensor call, so a broken transition is reported at the
  environment boundary rather than inside the renderer.

  The cost of totality is worth stating plainly. The degraded frame omits the
  agent block, which is an absence marker no valid state can produce (the agent
  is painted last and unconditionally), so it is at least not mistakable for a
  legitimate observation the way a clamped index would be — but it is still a
  full-size frame of *finite* `u8`-derived values, so ADR 0067's non-finite
  replay-ingestion drop does not catch it. Nothing downstream rejects it. In a
  release build the failure is silent past `project`, and the debug assertions
  are the only thing that makes it loud.

**Added**

- **`pixel_grid::CELL_COUNT_U32`**, `CELL_COUNT` as the `u32` that cell indices
  are actually stored in (part of #545). It exists so a range check on an index
  is a plain comparison against a compile-time constant rather than a
  `u32::try_from(CELL_COUNT).expect(…)` re-evaluated on every call — which is
  what `is_valid` did before, on the hot projection path. It replaces the
  conversions in `is_valid` and in `initial_state`'s fixed-placement branch; the
  remaining `u32::try_from` sites #545 lists convert sampled or computed
  `usize` cell indices, not `CELL_COUNT`, so that issue is only partly closed.
  New public API, so nothing breaks.

- **`Grid::try_set` and `GridError`**, a non-panicking way to write a cell whose
  coordinates come from data rather than from a literal (resolves #864, #862).
  `Grid::set` panics out of bounds, which is the right contract for the literal
  and derived coordinates every in-tree environment uses — each one calls
  `Grid::new(config.size, …)` with the same config field its coordinates derive
  from, so a larger config builds a larger grid and the write stays in range.
  But `Grid` is publicly re-exported, so that reasoning protects only callers
  inside this workspace; a downstream layout loader had no total write path at
  all. `set` now delegates to `try_set`, giving the bounds check one home, and
  `GridError` converts into `ConfigError` and `EnvironmentError` so a `reset()`
  can `?` straight through it. The issue proposed `-> bool`; that was rejected
  because `try_*` means `Result` everywhere else in the workspace, `bool` here
  is reserved for predicates like `in_bounds`, and widening `bool` to `Result`
  on public API later would be a breaking change. Both the enum and its variant
  are `#[non_exhaustive]`, which reserves the right to add variants and fields
  and stops downstream struct-literal construction — but note it does *not*
  make the existing `x`/`y` fields malleable: a downstream
  `OutOfBounds { x, y, .. }` binds them by name, so the position-newtype
  collapse #863 proposes stays a semver-major change. `Grid::new` now rejects a
  `width * height` that *wraps* — which would otherwise build a backing store
  shorter than the grid's own extent, leaving `index` free to run past it. A
  single absurd dimension (`Grid::new(1, usize::MAX)`) does not wrap and still
  fails later inside the allocation; bounding grid size is the caller's job.
  Both `Grid::new`'s and `Grid::set`'s panic contracts are now listed in the
  panic-contracts table in `docs/rules.md`.

- **`GridAction::try_from_index` and `impl TryFrom<usize> for GridAction`**, the
  fallible counterpart to the trait's panicking `from_index` (resolves #813,
  #829, #831). Every current caller pre-clamps its index, so nothing was
  reachable — but the only constructor was one that panics, which is the wrong
  default for an index arriving from a policy network's argmax. `from_index`
  now routes through `try_from_index` and keeps its documented panic verbatim,
  and gained the `# Panics` section it was missing. A `const` assertion ties the
  explicit discriminants to `ACTION_COUNT`, so adding a variant without bumping
  the constant is now a compile error rather than a runtime surprise — the
  previous round-trip test was self-referential and passed under a shuffled
  variant order (#815, #819, #835 add the literal-binding, literal-`to_index`,
  and `usize::MAX` cases that pin it).

- **`try_from_index` and `impl TryFrom<usize>` for `BlackjackAction`,
  `TaxiAction`, `FrozenLakeAction` and `CliffWalkingAction`** (resolves #954,
  #951, #971, #1093). Prospective hardening, not a live defect: the panic was
  and remains the documented `DiscreteAction::from_index` contract
  (`rlevo-core/src/action.rs:117-123`), and the sole in-tree caller
  (`rlevo-examples/examples/toy_text/report_toy_text_with_client.rs:68`)
  pre-clamps its index with `Uniform::new(0, ACTION_COUNT)` at line 61. What was actually wrong is that all four
  impls carried no doc comment at all — so the panic was undocumented at the
  point a reader would look for it — and there was no non-panicking path for an
  index that arrives from data (a replay log, a deserialized trajectory, a
  mis-sized policy head) rather than from a trusted computation. `from_index`
  keeps its panic and its exact message, now routed through the fallible
  constructor; the additions are purely additive and no caller needs to migrate.
  The pre-existing coverage missed the gap because it was a self-referential
  round-trip (`from_index(to_index(a)) == a`), which passes unchanged under a
  shuffled variant order and so pinned nothing about the wire format. Literal
  index-binding assertions now pin it, which matters most for `TaxiAction`
  (South 0, North 1, East 2, West 3 — neither alphabetical nor compass order)
  and for the fact that `CliffWalkingAction` (Up, Right, Down, Left) and
  `FrozenLakeAction` (Left, Down, Right, Up) deliberately use *different*
  orders, so a well-meaning cross-file "harmonization" would silently corrupt an
  action space.

**Changed**

- **The crate's documentation no longer names the version its unfinished work
  arrives in** (resolves #1098). Six doc sites promised the `games` module,
  the monomorphic `Suite<E>` limitation, and the `BenchAdapter` `ScalarReward`
  bound in terms of "v0.1" / "v0.2" / "a future milestone" — `lib.rs`'s `games`
  module doc, the crate `README.md`'s Games heading and body, the `bench::suites`
  and `bench::adapter` module headers, and the `chess::environment` and
  `connect_four` placeholders. The workspace has been on `0.4.0` since the last
  release, so all of them were already false. As in the `rlevo-core` `agent`
  fix (#936), the numbers are deleted rather than corrected: a version stamp in
  prose about unimplemented work carries nothing a reader can act on, and every
  release bump re-falsifies each copy — which is exactly what happened. Each
  site now states the condition that actually governs when the gap closes (the
  `Environment` impls landing; `Suite<E>` being monomorphic; a non-scalar-reward
  env actually existing).

  The `#[allow(dead_code)]` stubs now point at live tracking issues rather than
  a milestone that has passed, as `docs/rules.md` §9 and §12 require: the `games`
  module allow, which carried no pointer at all, names #1101, and the two
  `Rapier3DWorld` accessors — `add_ground_collider` and `bodies`, both reachable
  only from `#[cfg(test)]` today — name #1102. Those three stay: each is
  independently load-bearing, and dropping any one of them fails a `-D warnings`
  build.

  A fourth allow, on `chess::observations::current_board`, is **removed**. It
  suppressed nothing — the module-level allow already covered that method, so
  deleting it leaves the crate clean. Note that verifying this needs
  `cargo clippy -p rlevo-environments -- -D warnings` *without* `--all-targets`:
  the latter compiles the test cfg, where `dead_code` does not fire at all, and
  so reports success no matter which allows are present.

### `rlevo-evolution`

**Fixed**

- **A `NaN` fitness permanently froze one individual in the metaheuristic
  family, silently shrinking the population by one** (resolves #131). ABC, Bat,
  Cuckoo Search and PSO keep a persistent per-slot fitness cache and accept a
  candidate only when it beats the cached value. The raw `NaN` was latched into
  that cache at the gen-0 bootstrap, and every subsequent comparison against it
  is false — so the slot became a zombie the algorithm could never replace. Bat
  and PSO have no reset mechanism at all, so the freeze was
  permanent-until-restart; ABC escaped only via the scout `limit`
  ($\text{pop\_size} \cdot \text{genome\_dim}/2$ — hundreds of generations for realistic configs);
  Cuckoo escaped via abandonment, but never at `p_a = 0`, a valid configuration
  the suite already exercises. All nine metaheuristic `tell` impls now sanitize
  the fitness vector once, where it is pulled to host, so the bootstrap seed and
  the accept-store are both covered by one call.

  The issue was filed as leader/global-best poisoning; it is not that.
  `argmax_host` seeds from $-\infty$ and compares with `>`, so a `NaN` can neither
  win a champion scan nor seed one, and `best()` was correct throughout — which
  is precisely why the frozen slot went unnoticed: the run's *reported* optimum
  stayed right while the search quietly ran a member short. Two files were
  missed by the original triage in the other direction. `gwo.rs` sanitized on
  the read (`argtop3_max`) but stored the raw value, and `aco_r.rs` sanitized
  for its archive ranking but then re-read the *unsanitized* vector when
  materializing `archive_fitness`, so a `NaN` survived at the archive tail. Both
  had been declared clean on the strength of their read-side guard alone.

  No existing test could have caught this. The NaN-safety coverage all runs
  through `EvolutionaryHarness::step`, which sanitizes before `tell`, and the
  convergence-style assertions that do exercise these algorithms pass happily
  while a slot is frozen. The new `nan_fitness_does_not_latch_without_harness`
  tests — one per algorithm, the bypass twin of the existing
  `nan_fitness_survives_harness` — drive `init → ask → tell` directly and assert
  on the cache rather than on convergence.

  Only callers who drive `Strategy::tell` directly were exposed; harness-driven
  runs were never affected, and on that path the change is a provable no-op
  (`sanitize_fitness` is idempotent). `Strategy` is public and re-exported in the
  umbrella prelude, so this is the ADR 0034 decision-3 bypass hole, now closed at
  the per-site floor rather than left to the chokepoint above it.

  One route remains open and is tracked separately as #1064: this sanitizes the
  fitness *entering* `tell`, not the cache it is compared against, so a `NaN`
  placed directly into a state's fitness vector via the `pub` `*State::try_new`
  constructors (or `PsoState`'s `pub` fields) still freezes that slot.

- **`mean_fitness` still reported $+\infty$ for a population of optimal
  individuals** (resolves the metrics half of #132). ADR 0034 maps a $+\infty$
  fitness to `f32::MAX` and states that, because the clamped value is finite, it
  "cannot blow a `mean`, `variance`, or reward to $+\infty$". That guarantee did not
  hold: `f32::MAX` passes `is_finite()` and so joins the running total, and
  `f32::MAX + f32::MAX` saturates straight back to `f32::INFINITY`. Two
  individuals legitimately pegging the objective in one generation were enough
  to report an infinite mean. `StrategyMetrics::from_host_fitness` now
  accumulates in `f64` and narrows once, after the division — the accumulator's
  width, not the clamp, is what carries the guarantee. This also removes the
  ~1 ULP-per-addition drift the `f32` total accrued over a large population.
  Because the chokepoint is shared, every evolutionary strategy was affected,
  not only the EA-root family #132 names.

  The existing coverage could not have caught this: the one $+\infty$ regression test
  passed a slice with a *single* infinite member, and a single `f32::MAX` in the
  sum is exactly the case that does not overflow. The defect needed two.

- **A `NaN` at index 0 permanently stranded the champion genome in GA,
  binary GA, and EP** (resolves the champion-tracking half of #132).
  `update_best` in `algorithms/ga.rs`, `algorithms/ga_binary.rs` and
  `algorithms/ep.rs` seeded its scan with `best_f = fitness[0]` and compared
  with `>`. Every comparison against a `NaN` seed is false, so the scan kept
  index 0 and the champion-write guard `best_f > state.best_fitness` never
  fired — while the caller advanced `state.best_fitness` from the *sanitising*
  `StrategyMetrics`. The two fields desynchronised: `best_fitness` ratcheted up
  to the real winner, `best_genome` stayed `None`, and because the ratchet was
  now high, every later generation failed the guard too. `Strategy::best()`
  returned `None` for the rest of the run. All three now sanitise into a local
  buffer and order with `total_cmp`, matching the fix already carried by
  `algorithms/gp_cgp.rs` and satisfying ADR 0034's requirement that every
  champion-write site hold the per-site correctness floor.

  Only callers who drive `Strategy::tell` directly could reach this —
  `EvolutionaryHarness::step` sanitises before `tell`, so harness-driven runs
  were never exposed. `Strategy` is public and re-exported in the umbrella
  prelude, and the existing tests all went through the harness. `es_classical.rs`
  and `de.rs` were checked and are unaffected: both delegate to `argmax_host`,
  which seeds at $-\infty$ and is `NaN`-safe under `>`.

- **Two $+\infty$ fitnesses anywhere in a NEAT population erased fitness-proportional
  offspring apportionment for *every* species, not just the one holding them**
  (resolves #1062). This is the same overflow as the `mean_fitness` defect
  above, at a site that fix could not reach: `speciate` and `allocate_offspring`
  in `neuroevolution/species.rs` never route through
  `StrategyMetrics::from_host_fitness`, so widening that accumulator left these
  two untouched. Both summed sanitized fitness into an `f32`, and two members
  clamped to `f32::MAX` saturate the total to $+\infty$.

  The population-wide blast radius comes from `allocate_offspring` inheriting
  the infinity. Its `if total <= 0.0` guard does not fire, because $+\infty > 0$.
  Healthy species then compute $\text{pop\_size} \times \text{finite}/\infty = 0.0$; the poisoned one
  computes $\text{pop\_size} \times \infty/\infty = \text{NaN}$, and `NaN as usize` saturates to `0` in
  Rust. Every floored share lands on zero, so the largest-remainder
  reconciliation hands out all `pop_size` seats round-robin — a species holding
  a $100\times$ fitness advantage went from 27 of 30 seats to 10, exactly the even
  split NEAT's speciation exists to avoid. Unlike #132's champion desync, no
  unusual usage is required: `NeatStrategy::tell` sanitizes and then calls
  `speciate` unconditionally, and it is NEAT's only entry point, so any
  objective that can return $+\infty$ twice reaches this on the normal path.

  `allocate_offspring`'s `total` also overflows *independently* of the first
  defect — three species whose adjusted sums are each individually finite still
  saturate their total — so both accumulators needed widening, and `total`
  stays `f64` rather than narrowing back.

  The blind spot was inherited too. `test_speciate_sanitizes_nan_and_inf_fitness`
  passes, and is correct: it covers the raw-`NaN` path, which ADR 0034 genuinely
  fixed. But it places a *single* $+\infty$ member in a species, and one `f32::MAX` in
  a sum is precisely the case that does not overflow. The new tests pin exact
  count vectors rather than asserting the total sums to `pop_size` — that
  weaker assertion holds on the buggy code, and is what let this through.

- **`shaping::z_score` returned an all-zero vector — a silent zero ES gradient —
  for any population containing a single saturated member.** Found while
  generalising the two fixes above into ADR 0069, and latent: `z_score` is `pub`
  but has no in-workspace caller yet. It squares its centred terms, so a member
  at `f32::MAX` overflowed *its own squared term* to $+\infty$ at `N = 1`, before any
  accumulation — no accumulator width would have helped. $\text{var} = +\infty$ drove
  $\text{std} = +\infty$ and collapsed every output element to $\pm 0.0$. An entirely saturated
  population returned `NaN` instead. Both are finite-looking, panic-free, and
  exactly the shape of failure that gets mistaken for a converged run.

  The remedy could not be the `f64` widening the sibling fixes used:
  `Tensor::sum()` accumulates in `B::FloatElem`, which the backend fixes, and
  reaching an `f64` accumulator would force the device→host round-trip ADR 0034
  introduced `sanitize_fitness_tensor` to avoid. `z_score` now divides the
  population by its own max-abs magnitude before reducing, bounding every squared
  term. That is strictly stronger than widening would have been — it also holds
  on a narrower element type, where the old formula overflowed at fitness $\approx$ 256 —
  and z-scoring is invariant to a positive rescale, so ordinary inputs move by at
  most a few ULP.

  A $-\infty$ member still yields $+\infty$/`NaN` utilities. That behaviour is unchanged,
  pre-existing, and deliberately left alone here rather than folded into an
  overflow fix; it is tracked as #1068 and pinned by a test marked "Pin, not a
  fix".

**Changed**

- **The rule that a sanitized $+\infty$ "cannot blow a `mean`, `variance`, or reward
  to $+\infty$" has been corrected wherever it was stated** (ADR 0069). It was false —
  `f32::MAX` is finite, so it *joins* a sum — and it was the direct cause of
  #132, #1062, and the `z_score` defect above: in each case the author read the
  rule, sanitized correctly, and then accumulated in `f32` because the
  documentation said the clamp made that safe. The claim is corrected in the
  `sanitize_fitness` rustdoc (the tooltip at ~90 call sites, and the surface that
  misled the `speciate` author), in `rules.md`, in a coevolution test's doc
  comment, and via an annotation on ADR 0034's index row. ADR 0034 itself is
  unedited — its *decision* stands and only its justification was wrong.

  ADR 0069 records the corollary as a binding rule: a reduction over sanitized
  fitness accumulates in `f64` and narrows at most once, afterwards; ordering,
  comparison and argmax are excluded, since saturation is order-preserving. Two
  `pub(crate)` primitives, `sanitized_mean` and `sanitized_sum`, give the rule a
  name at the call site, and three rescale-invariance property tests enforce it
  behaviourally — a source-text guard was rejected because two of the four
  mis-widened sites never mention `sanitize_fitness` and would have gone green
  through both #132 and #1062.

### `rlevo-reinforcement-learning`

**Fixed**

- **`SumTree::new` silently built a corrupt priority index in release builds,
  and every caller-supplied buffer capacity was unbounded above** (resolves
  #404). The prioritized-replay index sizes itself with
  `capacity.next_power_of_two()` and then `leaf_base * 2`, and the workspace
  root declares no `[profile]` section — so release inherits
  `overflow-checks = false` and *both* operations wrap. Measured with
  `rustc -O`: a capacity of `2^62 + 1` yielded `nodes.len() == 0`, and anything
  above `2^63` wrapped `leaf_base` to `0` as well. Release therefore *returned*
  a `SumTree` whose node array was empty, deferring the failure to an unrelated
  index panic at sample time, while debug builds panicked honestly at
  construction. A constructor whose contract differs between profiles is the
  more serious half of this issue; the reported unbounded `with_capacity` calls
  in `History::new`, `UniformReplay::new` and `PrioritizedReplay::new` are the
  other half.

  Both are closed by one documented ceiling, `MAX_BUFFER_CAPACITY` (`2^32`) —
  three orders of magnitude above the largest published replay buffers and a
  factor of `2^30` below the smallest capacity that wraps. It is enforced
  through `Validate` wherever a `Result` already existed
  (`PrioritizedReplayConfig`, the six agents' `replay_buffer_capacity`, and
  PPO's previously-unchecked $\text{num\_envs} \cdot \text{num\_steps}$ product), so every
  config-driven path now returns a recoverable `ConstraintKind::TooLarge`
  instead of dying; and as a widened `assert!` in the infallible constructors
  (`History::new`, `UniformReplay::new`, `SumTree::new`, `AgentStats::new`, and
  `RolloutBuffer::new`, which had no guard at either end and multiplied
  $\text{capacity} \cdot \text{action\_dim}$ unchecked). No signature changes: `try_reserve_exact`
  and a fallible `try_new` were both rejected, matching the #190/#191 precedent
  — measured, `try_reserve_exact` recovers only the `usize::MAX` arm, which
  already unwinds as a catchable panic.

  The issue's own premise is corrected in passing. `Vec::with_capacity` does
  *not* uniformly abort: `usize::MAX` raises a catchable `capacity overflow`
  panic, and `with_capacity(1 << 45)` — 256 TiB — simply succeeded under macOS
  overcommit. The abort is the other-allocator case, and the guard is what makes
  the failure deterministic across all of them.

  No existing test could have caught either half. Every capacity test in the
  crate pinned the *lower* bound (`History::new(0)`, `UniformReplay::new(0)`,
  `SumTree::new(0)`, `AgentStats::new(0)`), leaving the upper end entirely
  unexercised — and the sum-tree wrap is invisible in debug, the profile the
  suite runs in, because `overflow-checks` panics there for its own reasons. The
  new `test_sum_tree_new_rejects_capacities_that_wrapped_in_release` therefore
  asserts on the *guard's* panic message rather than merely that a panic
  occurred, so it stays red in both profiles against an unguarded constructor.

- **A non-finite target quantile survived terminal transitions in QR-DQN's
  Bellman backup** (resolves #357). QR-DQN builds its target inline rather than
  through the shared helper, and it still computed the backup by *scaling* the
  bootstrap term: $\text{rewards} + (1 - \text{terminated})\,\theta_{target}\,\gamma$. Because IEEE-754
  gives $\text{NaN} \cdot 0.0 = \text{NaN}$ (as does $\infty \cdot 0.0$), a poisoned quantile anywhere
  in the target network's output for the bootstrap action contaminated the
  target on exactly the samples where the terminal convention says the
  bootstrap must vanish — samples whose correct value, the reward alone, is
  known with certainty. The term is now genuinely masked to `0` wherever
  `terminated == 1.0`, so a terminal target is the reward regardless of what
  the next-state estimate holds.

  This corrects the record as well as the code. The #192 entry under 0.4.0
  below states that "C51 and QR-DQN never used this helper (they mask in their
  own projection step)". That is false for QR-DQN: it did not mask, it scaled,
  and this is the fix for the gap that sentence denied. C51 genuinely is
  unaffected, for a reason worth stating precisely so nobody patches it on a
  pattern match — its $(1 - \text{terminated})$ factor multiplies the **fixed atom
  support**, finite by construction from `v_min`/`v_max` and asserted so, never
  a network output.

  This is hardening, not a repair of live divergence: the expression cannot
  *originate* a non-finite value, only preserve one, and for all-finite inputs
  the masked form is numerically identical, so no algorithm's behaviour
  changes. The known upstream NaN sources (#184, #173) are both closed, so
  there is no live trigger today. No test could have caught it, and the reason
  is the interesting part: the backup was an inline expression in the middle of
  `learn_step`, with no seam a test could reach. Lifting it into a named
  function is what made the poisoned case testable at all, and the five new
  tests cover it. Four sit on the helper — including that masking stays
  *per-row*, leaving a non-finite quantile on a non-terminal row for the
  finite-loss guard rather than silently scrubbing a real divergence. The
  fifth runs through the agent and pins the backed-up target numerically in
  the reported loss, because the call site passes reward and terminal mask as
  two `(B, 1)` tensors the compiler cannot tell apart: without it, transposing
  them was a silent change.

- **`AgentStats`'s two lifetime counters wrapped in release instead of
  saturating** (resolves #408). `record()` accumulated `total_episodes` and
  `total_steps` with plain `+=`, and the workspace root declares no `[profile]`
  section — so release inherits `overflow-checks = false` and both counters wrap
  to `0` at `usize::MAX`, while debug panics. Neither profile is acceptable at
  this site: nothing branches on these counters — they are read for progress
  reporting — so a wrap does not fail, it *reports*, handing whoever is watching
  a monotone quantity that just went backwards with no signal at all. Both are
  now `saturating_add`, and the accessor docs state the resulting contract — a
  counter pinned at `usize::MAX` means "at least this many", not "exactly this
  many".

  This is hardening rather than a live risk, and #407 is the reason. Before it
  landed, the four fields were `pub`: any caller could write
  `stats.total_steps = usize::MAX - 1` and make the very next `record()`
  overflow, no long run required. Privatizing them closed that vector, leaving
  only honest accumulation — roughly `1.8e19` steps on a 64-bit host. The issue
  body concedes as much.

  No existing test drove a counter anywhere near the boundary, and a test that
  merely asserted "it didn't panic" would have been vacuous: the dev profile the
  suite runs in has `overflow-checks = on`, so it panics on the *unfixed* code
  for a reason unrelated to the fix, and the release-only wrap is invisible to
  `cargo test` entirely. The two new regression tests therefore assert the
  *saturated value* at each counter, which is red in both profiles against `+=`.

- **Under a latch, a run silently lost gradient updates and only the very first
  skip was ever logged** (resolves #346, ADR 0072, partially superseding ADR
  0056 §1 and §3). `FiniteLossGuard` warns once per site and then goes quiet for
  the rest of the run, so a run discarding 1% of its updates and one discarding
  40% produced byte-identical logs: one line each. That is the failure mode ADR
  0065 named for `FiniteRewardGuard` — the loud divergence reads as a silent
  one, and the operator's only remaining evidence is a curve that has stopped
  improving for no visible reason. The guard now carries a running `skipped`
  count and re-warns on the **1st, 10th, 100th, …** skip, each line carrying the
  running total, adopting `FiniteRewardGuard`'s decade schedule verbatim so the
  two guards read the same way in one log. **Operator-visible:** anyone grepping
  for the old single-occurrence signature should expect the per-site volume to
  rise from at most 1 line to at most about 7 over a realistic run — the message
  is bounded logarithmically, not per skip, so a pathologically diverging run
  still cannot flood the log.

  The skip itself is unchanged and remains ungated: it fires on **every**
  non-finite loss, never on the warning schedule (ADR 0056 §3, reaffirmed by
  ADR 0072). Only the reporting was latched; no update that used to be applied
  is now skipped, or the reverse.

  The existing tests could not catch it, and the reason is why the counter
  exists. All 19 agent-side assertions read `warning_fired()`, a `bool` that is
  `true` after the first skip and stays `true` no matter how many follow — so
  the latch was not merely uncovered, it was the *only* thing observable, and
  "the guard fired" and "the guard fired 4000 times" were the same assertion.
  `warning_fired()` is deleted (it was `#[cfg(test)]` and `pub(crate)`, so this
  is a private-item removal, not a breaking change) and those 19 assertions
  become exact-value assertions on the new counters — a strengthening in both
  directions, since the old `!warning_fired()` was satisfiable by an
  already-fired latch while `== 0` is not.

**Added**

- **`UniformReplayConfig`, and a fallible `UniformReplay::from_config` /
  `ReplayKind::uniform_from_config` beside the panicking `new`.** Uniform
  replay was the only buffer with no config type: its capacity travelled as a
  bare `usize` on six agent configs, each of which hand-wrote the same
  `config::nonzero` + `config::at_most(.., MAX_BUFFER_CAPACITY)` pair in its own
  `validate()`. Six copies of one predicate, with nothing keeping them in sync —
  a seventh off-policy agent that copied five of the six lines would have left
  `UniformReplay::new` to abort the process inside `VecDeque::with_capacity`
  instead of returning `ConfigError`. The predicate now lives once, in
  `UniformReplayConfig::validate`; the six agents delegate to it and relabel the
  error so callers still see their own config and `replay_buffer_capacity` field
  named, with the `ConstraintKind` passed through unchanged. Agent config field
  types, builder setters, and error identity are all unchanged — this is
  additive.

  The six agents now construct through `from_config`, so correctness no longer
  rests on `validate()` happening to be called before the buffer is built.
  `UniformReplay::new(capacity)` survives for literals, on the same `new` /
  `try_new` discriminator `ImportanceExponent` and `Priority` already use.

  Why the existing tests missed it: every agent *did* validate correctly, so no
  test could fail. The defect was duplication — invisible to any test of current
  behaviour, and only observable as the seventh agent someone has not written
  yet. `tests/replay_capacity_single_source_guard.rs` is therefore a source-text
  guard rather than a behavioural test: it fails on a hand-written
  `at_most(.., MAX_BUFFER_CAPACITY)` under `algorithms/`, and separately on an
  agent that builds a replay buffer through an infallible constructor — the
  worse drift, since dropping the check entirely also satisfies the first rule.

- **Per-loss-site skip accessors on all eight agents, and `skipped_updates`
  emitted from every train loop** (resolves #346, ADR 0072). The `Fixed` entry
  above makes a skip *loggable*; these make it *readable at runtime*, which is
  what a caller needs to gate a run, a sweep, or a test on. Twenty-two
  accessors, one per loss site plus an aggregate on each multi-site agent: DQN,
  C51 and QR-DQN have a single site, so `skipped_updates()` is both;
  `DdpgAgent` adds `skipped_critic_updates()` / `skipped_actor_updates()`;
  `Td3Agent` and `SacAgent` add `skipped_critic_1_updates()` /
  `skipped_critic_2_updates()` / `skipped_actor_updates()`; `PpoAgent` adds
  `skipped_policy_updates()` / `skipped_value_updates()`; `PpgAgent` adds
  `skipped_policy_updates()` / `skipped_value_updates()` /
  `skipped_aux_value_updates()` / `skipped_aux_total_updates()`. Per-site rather
  than one lumped total because the sites diverge independently and for
  different reasons — a critic blowing up is a different diagnosis from an actor
  blowing up — and the aggregate is what the metric emits.

  These pair with ADR 0059's `gradient_updates()` / `critic_updates()`, which
  advance **unconditionally, including on a skip**: those count *attempts*, so
  the applied-update count is $\text{attempts} - \text{skipped}$, and neither number means
  what a reader expects without the other. `n_updates` and the new
  `skipped_updates` metric row carry the same relationship into the record.

- **`DdpgAgent::critic_updates()`** (for #346). Unrelated-looking, and exposed by
  the work above: DDPG tracked `critic_updates` as a private field with no
  accessor, unlike `SacAgent` and `Td3Agent`, which both expose theirs. So DDPG
  alone had a numerator (`skipped_critic_updates()`) with no publicly readable
  denominator — the $\text{applied} = \text{attempts} - \text{skipped}$ identity was unevaluable on
  exactly one of the eight agents. Additive; it restores parity across the
  off-policy family.

- **`AgentStats` is deliberately untouched by all of the above.** #346's title
  proposed putting the skip counter there, and that is a scope error worth
  recording so it is not re-proposed: `AgentStats` is **episode-scoped** — it
  records one row per finished episode — while a loss skip is **per-update, per
  loss site**, and several sites can skip within a single episode on agents that
  update more than once per step. There is no rate at which the two can be
  reconciled without inventing one. Adding the field would also have fired ADR
  0071 §Reopen trigger 1. The counter lives on the guard, is read through the
  agent, and reaches the record as a metric; the stats type keeps its meaning.

- **`AgentStats::finite_best_score` and `AgentStats::non_finite_episodes`**
  (resolves #1078, ADR 0071). An earlier review claimed "`NaN` permanently
  poisons `best_score`"; that claim was refuted, and #1078 opens by conceding
  it — `record()` folds the score with `f32::max`, which **discards** a `NaN`
  operand in either position. What it
  does *not* discard is $+\infty$, which it propagates from either position because
  $+\infty$ compares greater than every finite value, and `best_score` is never
  evicted by the sliding window. One $+\infty$ episode therefore pins the accessor
  at $+\infty$ for the agent's entire remaining lifetime, with no self-healing at
  all — strictly worse than the `avg_score` case #409 was about, which recovers
  within one `window_size` as the offending episode rolls out. The existing
  tests missed it because the two `NaN` tests pin `f32::max`'s discarding
  behaviour in both operand positions and were read as covering "non-finite
  scores"; they cover `NaN` only, and $+\infty$ is the one non-finite value
  `f32::max` propagates rather than discards. Nothing else gated it either —
  `rlevo-test-support`'s `assert_reaches` and `assert_improves_over_random`
  both read `avg_score` and never `best_score`, so a latched $+\infty$ survives a
  fully green suite. It is also more reachable than it looks: ADR 0065's
  `FiniteRewardGuard` refuses to *store* a non-finite per-step reward, but all
  eight training loops still accumulate `episode_reward += reward_f32`
  unconditionally and by design (ADR 0065 §Decision 4), so a single $+\infty$
  environment reward reaches `record()` on a fully guarded agent with
  `dropped_transitions()` reading 1 — and separately, a long episode of
  entirely *finite* rewards can saturate the `f32` accumulator with no
  non-finite reward anywhere and `dropped_transitions()` reading zero.
  `best_score` is nevertheless byte-for-byte unchanged: $+\infty$ genuinely *is* the
  maximum score observed, and filtering it under that name would report a
  number the run contradicts — the same fabrication ADR 0061 rules out and ADR
  0070 refused for the mean. Two additive accessors close the gap instead:
  `finite_best_score()` returns the lifetime maximum over `is_finite()` scores
  (`None` until something finite is recorded), and `non_finite_episodes()`
  counts the episodes it excluded. The predicate is `is_finite()` rather than
  #409's `!is_nan()` for a reason sharper than the mean's: `f32::max` already
  discards `NaN` for free, so a `!is_nan()` version of this accessor would be
  indistinguishable from `best_score` at every input *except* the one that
  motivated the issue. `non_finite_episodes()` parallels `total_episodes()` and
  is a **monotone lifetime** counter that never heals — deliberately unlike
  `non_finite_recent_len()`, which parallels `recent_len()`, is derived per
  call, and returns to zero once the window rolls past; the two disagree on a
  run that went bad early and recovered, and that disagreement is the point.
  Unlike the #409 change, this one *does* add state: a lifetime maximum cannot
  be derived from a window that evicted the record which set it. ADR 0070
  declined a stored counter because it would need decrementing on eviction; a
  lifetime counter has no eviction coupling to get wrong. It saturates at
  `usize::MAX` alongside `total_episodes`/`total_steps`.

- **`AgentStats::finite_avg_score` and `AgentStats::non_finite_recent_len`**
  (resolves #409, ADR 0070). #409 asked for `avg_score` to filter `NaN` out of
  its mean; that change is rejected — `avg_score` is byte-for-byte unchanged,
  and the non-finite score it transits is a recorded contract (ADR 0065
  §Decision 4): a training loop deliberately accumulates a non-finite
  per-step reward into `episode_reward` unconditionally, so the reported
  curve — not just `dropped_transitions()` — surfaces a poisoned run, and
  `rlevo-test-support`'s `assert_improves_over_random`/`assert_reaches` both
  gate a run's convergence check on that same value being finite; filtering
  it there would let a `NaN`-poisoned run silently pass a threshold it never
  met. What #409 actually found is real, just misdiagnosed: the crate offered
  no *reporting* counterpart for a caller drawing a learning curve, where one
  bad episode should not blank the mean for the next `window_size` episodes,
  and the accepted contract that transiting is fine lived only inside a
  `#[cfg(test)]` doc comment — not in the rustdoc, not on docs.rs — which is
  how #409 came to be filed asserting the opposite of what the code already
  did. Two additive accessors close both gaps, mirroring
  `StrategyMetrics::mean_fitness`/`broken_count` in `rlevo-evolution` (ADR
  0034 §Decision 4): `finite_avg_score()` returns the mean over the window's
  finite entries (`None` when the window is empty or every entry is
  non-finite), and `non_finite_recent_len()` reports how many entries it
  excluded — shipped as a pair, since a hardened mean without its exclusion
  count is the same silent sanitization ADR 0065 already refuses. The
  predicate is `is_finite()`, deliberately stronger than #409's proposed
  `!is_nan()`: `episode_reward` is an `f32` accumulator over a whole episode,
  and a long episode of entirely *finite* per-step rewards can saturate it to
  $\pm\infty$ with no `NaN` anywhere and no reward-ingestion guard on that path —
  `!is_nan()` would let that value straight into a mean advertised as
  hardened.

- **`utils::compute_target_quantiles`**, the rank-2 sibling of
  `compute_target_q_values`, backing up a whole `(B, N)` quantile vector per
  sample instead of a single bootstrap value. Introduced by the #357 fix above;
  it is public for the same reason its rank-1 sibling is, and its docs carry
  the terminal-bootstrap convention, the masking rationale, and the C51
  exclusion so both forms of the convention are findable from one place.

**Changed**

- **`AgentStats` now demonstrates its window contract instead of asserting it in
  prose** (for #407). The type carried no doc example, so the one behaviour a
  caller has to internalise — the recent window evicts, the lifetime counters
  never do — was discoverable only by reading `record()`. It gains a runnable
  example showing both halves, and in-source unit tests for the two edges the
  existing suite left open: an empty `AgentStats` (no average, no best) and
  eviction at *exactly* `window_size`, the off-by-one the previous tests
  straddled without pinning.

- **`experience.rs` now says it is not the replay integration path** (for #392).
  A reader landing on `ExperienceTuple` had no signal that it, `History`,
  `HistoryRepresentation` and `SufficientStatistic` are zero-consumer ADR 0003
  roadmap markers rather than the type family an agent writes transitions
  into — `crate::replay::Transition` is the live stored-transition model, and
  nothing in the module said so. That mistake is exactly the complaint #188
  raised, and ADR 0050 §9 answered it by promising the pointer in these module
  docs while deliberately leaving the code untouched — the doc pointer *was*
  the deliverable, and it never landed, so the module has read as the
  integration path ever since. The module docs now carry the signpost and
  name #95 as the issue that decides whether the four items survive at all.

  Two `History` contracts that were previously legible only from the source are
  now written down. Indexing panics at `idx >= len()` and `get()` is the
  fallible alternative — documented on the `index` method and listed in
  `docs/rules.md` §4 alongside `History::new`, which §4 requires of every panic
  site. And `trace()` is an O(n) deep clone of every stored transition, not a
  view; read-only callers should reach for `iter()`. The suggested
  `as_trace()`/`&VecDeque` reshaping was declined: `iter()` already serves the
  borrowed case, and returning a reference would pin `VecDeque` into the public
  API in exchange for renaming a method with no callers.

**Removed**

- **Two `ReplayBufferError` variants that advertised failure modes the replay
  seam cannot have** (resolves #411). `TensorConversionError(String)` and
  `BatchError(String)` were residue of the pre-ADR-0050 `TrainingBatch`, which
  assembled tensors inside the buffer. ADR 0050 §3 moved that out — a
  `ReplayStrategy` "never sees a `Tensor`, a `Backend`, or a device" — and
  `sample` is the seam's only fallible method, so after the rewrite there was
  nowhere left for either variant to be returned from. Neither was ever
  constructed, in `replay/` or in the `memory.rs` it replaced.

  No test could have caught this, and none was missing: nothing behaved
  incorrectly. The defect was the API surface itself. Read as an error domain,
  the enum told an implementor that a strategy may fail at tensor conversion or
  batch assembly, which is precisely the boundary ADR 0050 §3 draws — so the
  issue's suggested remedy of a typed `#[from] rlevo_core::base::TensorConversionError`
  payload was rejected: it would have handed out-of-crate implementors `?`
  ergonomics for the crossing, advertising it as supported.

  This mirrors the reasoning already recorded on `ReplayStrategy::sample`, where
  ADR 0051 §2 kept a bad-$\beta$ variant out of the enum so `UniformReplay` "is not
  made to carry an error variant it could never produce"; and it is consistent
  with `SampledBatch::weighted`, which treats the one *real* batch-assembly
  failure (`weights.len() != ids.len()`) as a deliberate panic rather than an
  `Err`. The enum's rustdoc now carries this rationale, so the absence reads as
  a decision rather than an oversight.

  The same shape one layer up — `TensorConversionFailed(String)`, declared and
  unconstructed on all eight agent error enums — is **not** fixed in this entry
  and was filed as #1070, which the next entry resolves. It is deliberately a separate call: agents *are* where
  staging happens, so deletion is not automatically the right remedy there.

- **Twenty-four agent error variants that advertised failure modes the agents
  cannot reach** (resolves #1070 — the deferral recorded in the entry above —
  and subsumes #467 and #484, which are per-agent slices of the same finding).
  The issue was filed against `TensorConversionFailed(String)` on all eight
  enums; verifying it turned up two more dead shapes on the same family, plus a
  third on PPO and PPG. Three arguments, one per shape.

  `TensorConversionFailed(String)` is unconstructible by signature, not by
  accident. `act`, `act_greedy`, `act_with` and `act_greedy_with` all return a
  bare action, not a `Result`, so the host-read that could fail has no channel
  to return through. What is there instead is
  `.expect("actor output is f32")` — an `.expect` on a named invariant, which
  is the form `docs/rules.md` §4 sanctions for a read that cannot fail by
  construction. So the issue's second candidate remedy, wiring the staging
  sites to return the variant, is not a fix to this enum at all: it is a change
  to four public signatures, which #317 explicitly defers. The first candidate,
  `#[from]`-ing the core error, fails for the same reason — there is nothing to
  convert *into a return value* from a function that does not return one. Each
  enum's rustdoc now records that when #317 lands the variant must come back as
  `#[from] rlevo_core::base::TensorConversionError`, not as a `String`, since
  §4 prefers structured variants and names that type as the tensor-op domain; a
  re-introduced `String` payload would reproduce exactly the defect this entry
  closes.

  `Buffer(#[from] ReplayBufferError)` was unreachable by design. Every
  `learn_step` writes
  `let Ok(batch) = self.buffer.sample(..) else { return Ok(None) };`, and after
  the removal above the only variant `sample` can produce is
  `InsufficientData` — which means "skip this learn step", not "the step
  failed". Propagating it would misreport a warm-up buffer as an error.

  `Io(#[from] std::io::Error)` anticipated checkpointing that does not exist:
  there is no `save`, `load`, `Recorder` or `std::fs` anywhere under
  `algorithms/`, and ADR 0014 defers checkpointing to Tier D. On PPO and PPG,
  `InvalidConfig(String)` duplicated validation another type already performs —
  `new` returns `rlevo_core::config::ConfigError`, so a bad config is rejected
  before an agent exists and never reaches the agent's own error type.

  As with `ReplayBufferError`, no test could have caught this and none was
  missing: nothing behaved incorrectly. The defect was the API surface. Read as
  an error domain, these enums told a caller that action selection may fail,
  which the signatures say it cannot. `PpoAgentError` and `PpgAgentError` are
  left one variant wide, which is the honest width — `Environment` is the only
  failure their train loops surface. No new ADR is written; the rationale lives
  in each enum's rustdoc, so the absence reads as a decision rather than an
  oversight, and `#[non_exhaustive]` keeps the door open at no cost. The bar
  for reopening it is a real construction site, not an anticipated failure
  mode.

---

## [0.4.0] – 2026-08-02

Minor release: contains breaking changes since 0.3.1. See the
`rlevo-core`, `rlevo-environments`, and `rlevo-reinforcement-learning`
**Breaking changes** subsections below for the full list and migration
notes; there are no changes to `rlevo-evolution`, `rlevo-hybrid`,
`rlevo-benchmarks`, or `rlevo-metrics-registry` this cycle.

### `rlevo-core`

**Breaking changes**

- **Observation production moved off `State` to a new env-side `Sensor` trait**
  (ADR 0047, supersedes ADR 0019, resolves #329). In the POMDP tuple
  $\langle$S, A, T, R, $\Omega$, O$\rangle$ the emission model `O` is a property of the environment,
  not of a state value, so it no longer lives on `State`. `State<R>` **loses**
  its `type Observation: Observation<R>` associated type and its
  `fn observe(&self) -> Self::Observation` method; a `State` now carries only
  `RANK`, `shape()`, `numel()`, and `is_valid()`. Observation production moves to
  the new `rlevo_core::environment::Sensor<OR, AR, SR>`:

  ```rust
  pub trait Sensor<const OR: usize, const AR: usize, const SR: usize> {
      type Action: Action<AR>;
      type State: State<SR>;
      type Observation: Observation<OR>;
      fn observe(&self, action: &Self::Action, next_state: &Self::State) -> Self::Observation;
      fn observe_reset(&self, state: &Self::State) -> Self::Observation;
  }
  ```

  *Migration.* For each environment: delete `type Observation`/`fn observe` from
  its `State` impl, and implement `Sensor` on the **environment** struct (the
  same three associated types the env already names for `Environment`, with the
  ranks from its `Environment<R, SR, AR>` bound). Move the old `observe` body
  into `Sensor::observe`/`observe_reset`, taking the passed-in `next_state` /
  `state` instead of `&self`. In `step`, build the snapshot observation with
  `self.observe(&action, &next_state)`; in `reset`, with
  `self.observe_reset(&next_state)` (reset has no action). Because `&self` is now
  the environment, world-derived sensors (physics raycasts, rendered frames) read
  the simulator directly and no longer need to be cached onto the state — the
  ADR-0039 cached-sensor pattern is retired. Where an observation is a pure
  function of the state, the `Sensor` body may delegate to
  `Observable::project` (see the `pixel_grid` environment).
- **`Observable<OR>` is demoted, not removed.** It is retained as an optional
  pure-projection helper a `Sensor` may delegate to; it is no longer the
  documented home for observation or for modality change. No code change is
  required for existing `Observable` impls — only the docs changed.
- **`BeliefState` signature changed.** `BeliefState<SR, AR, S, A>` becomes
  `BeliefState<OR, SR, AR, S, A>` and gains an associated
  `type Observation: Observation<OR>`; `update`'s second parameter changes from
  `&S::Observation` to `&Self::Observation` (mirroring `HiddenState`/
  `LatentState`). No `BeliefState` implementors exist in the workspace, so this
  is a contract-only change for downstream callers.
- **`TensorConvertible` splits its row-writer onto a new backend-independent
  `HostRow<R>` supertrait** (ADR 0052, extends ADR 0028). `row_shape()` and
  `write_host_row()` move to `HostRow<R>`; `TensorConvertible<R, B>` becomes
  `TensorConvertible<R, B>: HostRow<R> + Sized` and keeps only `to_tensor` (still
  derived, still not to be overridden) and `from_tensor`. ADR 0028's decisions are
  unchanged — this moves the two methods, it does not redefine them.

  *Why.* ADR 0028 required `write_host_row` to push **plain `f32`** and never
  pre-convert to a backend element type, but the method sat on a `B`-parameterised
  trait, so that contract was prose the compiler could not check — a
  backend-specialised row-writer was permitted by the signature. Under the
  off-policy agents' `TensorConvertible<DO, B> + TensorConvertible<DO,
  B::InnerBackend>` bound, an unqualified call was ambiguous (E0284), so six
  staging sites named a backend that provably could not affect the result. Had
  anyone ever specialised a row-writer on `B`, the two qualified spellings would
  have staged **different bytes** silently: 0028's `debug_assert` checks a row's
  length, not its contents. `HostRow` has no `B`, so that divergence is now
  unrepresentable — the same invariants-in-types move as `Bounds` (ADR 0027), the
  rate newtypes (ADR 0031), and `Slot` (ADR 0046). `stack_to_tensor`'s bound
  relaxes to `T: HostRow<R>` accordingly: host-side staging never touches a
  device, so it should never have demanded a decode impl. There is **no
  performance change** — no byte moves differently and no upload count changes.

  *Migration.* Split each existing impl in two, dropping `B` from the `HostRow`
  half:

  ```rust
  // Before
  impl<B: Backend> TensorConvertible<1, B> for MyObservation {
      fn row_shape() -> [usize; 1] { [4] }
      fn write_host_row(&self, buf: &mut Vec<f32>) { /* ... */ }
      fn from_tensor(t: Tensor<B, 1>) -> Result<Self, TensorConversionError> { /* ... */ }
  }

  // After
  impl HostRow<1> for MyObservation {
      fn row_shape() -> [usize; 1] { [4] }
      fn write_host_row(&self, buf: &mut Vec<f32>) { /* ... */ }
  }

  impl<B: Backend> TensorConvertible<1, B> for MyObservation {
      fn from_tensor(t: Tensor<B, 1>) -> Result<Self, TensorConversionError> { /* ... */ }
  }
  ```

  Method bodies are unchanged; only the impl blocks move. Writing
  `impl<B: Backend> HostRow<1> for MyObservation` fails with **E0207** (`B` is
  unconstrained, since `HostRow` never mentions it) — the `HostRow` half must not
  carry a backend parameter at all. Any turbofish previously needed to
  disambiguate `write_host_row` across two backends can be deleted. `HostRow` is
  re-exported from `rlevo::prelude`. Note the new documented invariant: a domain
  type implements `HostRow` at exactly **one** rank (two ranks makes unqualified
  calls ambiguous again, E0283). **No persisted data format changes** — nothing in
  this path derives serde, and no record schema is affected.
- **`BoundedAction::low()`/`high()` return `&'static [f32]` instead of
  `[f32; R]`** (ADR 0053, resolves #253). The bounds were keyed on the tensor
  **rank** `R`, not on `ContinuousAction::COMPONENTS` — the same rank-vs-component
  conflation as #100, one layer up. A rank-1 action with `C > 1` components could
  therefore express only a *single* bound for all `C` of them, which is not
  representable for an asymmetric space such as CarRacing's
  `Box([-1,0,0], [1,1,1])`. Keying on `COMPONENTS` needs `[f32; Self::COMPONENTS]`,
  which requires unstable `generic_const_exprs`, so the length moves to the slice
  instead; the trait keeps its single const generic parameter.

  *Migration.* Change each impl's return type and wrap the array literal in a
  borrow — `fn low() -> [f32; 1] { [-2.0] }` becomes
  `fn low() -> &'static [f32] { &[-2.0] }`. Impls that must compute bounds can
  use a `OnceLock` or `Box::leak`. Generic code bounded as `A: BoundedAction<AR>`
  is **unaffected** — the trait arity is unchanged, so no downstream signature
  moves. New documented invariants: `low().len() == high().len() ==
  Self::COMPONENTS`, and `low()[i] < high()[i]` for every `i`. **No persisted data
  format changes.**
- **Also on `BoundedAction`:** the trait's doc claim that bounds may be derived
  from "a runtime env config (e.g. a `max_torque` field)" is **removed as
  false** — `low()`/`high()` are
  static methods with no `self` and cannot reach instance state. `from_slice`'s
  docs (and the matching row in `docs/rules.md`) said the slice must have exactly
  `RANK` elements; the contract has been `COMPONENTS` since ADR 0038.
- **`config::positive` and `config::in_range` reject a non-finite value; the
  paired-value checks `config::ordered` and `config::distinct` now require
  *both* arguments finite** (ADR 0060, resolves #353). The rule is now
  explicit and enforced in one place: a config **value** must be finite, a
  config **bound** may be $\pm\infty$. `positive(f64::INFINITY)` returned `Ok`
  — `f64::INFINITY > 0.0` is true — and the same comparison-vs-usable-number
  gap ran through the sibling predicates, across call sites spanning learning
  rates, physics constants, and evolution parameters. A new
  `ConstraintKind::NotFinite { got: f64 }` is checked *before* every other
  float constraint, and `ConstraintKind` is now `#[non_exhaustive]`. No call
  site changed — the fix sits entirely inside the four predicates.
  `in_range(C, f, 0.0, f64::INFINITY, x)` is unaffected and remains the
  blessed spelling of "non-negative, unbounded above": $\text{hi} = \infty$ is a bound,
  not a value.

  This is a **breaking**, not a bugfix-only, change because a downstream
  `Validate` impl inherits the stricter behaviour with no source change of its
  own. It breaks in four distinct ways:

  1. **Previously-accepted configs are now rejected.** $\text{positive}(+\infty)$:
     `Ok` → `Err(NotFinite)`. $\text{in\_range}(\text{lo}, \infty, \infty)$: `Ok` → `Err(NotFinite)`
     for any `lo`. $\text{ordered}(-\infty, \infty)$, $\text{ordered}(x, \infty)$, $\text{ordered}(-\infty, x)$:
     `Ok` → `Err(NotFinite)`.
  2. **The error *kind* changes for inputs that already failed** —
     source-compatible, but assertion-breaking. `positive(NaN)` /
     $\text{positive}(-\infty)$: `NotPositive` → `NotFinite`. $\text{in\_range}(0, 1, \pm\infty)$ and
     `in_range(.., NaN)`: `OutOfRange` → `NotFinite`. `distinct(NaN, x)` and
     $\text{distinct}(\infty, \infty)$: `DegenerateInterval` → `NotFinite`. $\text{ordered}(\infty, \infty)$:
     `NotOrdered` → `NotFinite`.
  3. **Type-level.** The new `ConstraintKind::NotFinite { got: f64 }` variant
     and the enum's new `#[non_exhaustive]` both break a downstream `match`
     with no trailing wildcard arm. Variant *construction*, including
     `Custom`, is unaffected.
  4. **`Display` text changes** for every input in (1) and (2), which breaks
     any downstream code string-matching on error messages.

  *Migration.* If you genuinely wanted an unbounded **value** rather than a
  bound, spell it with `f32::MAX` / `f64::MAX` instead of infinity — the two
  in-workspace parameters where $+\infty$ was a meaningful sentinel, TD3's
  `noise_clip` and CMSA-ES's `tau_c`, both mean "effectively
  unclipped/frozen", and `f32::MAX` expresses that exactly, since
  $\text{clip}(x, -\text{f32::MAX}, \text{f32::MAX}) \equiv x$ for any finite `x`. **No persisted-data
  format changed, and no call site in the workspace needed editing.**

  *Why the existing tests missed it.* `positive` had a `positive_rejects_nan`
  test but no infinity test in either direction. `NaN` is rejected by
  `got > 0.0` for free — `NaN` compares false against everything — so that
  test passed without the predicate ever having a finiteness concept.
  Infinity is the one input where "greater than zero" and "usable as a
  number" diverge, and nothing exercised it. Separately, `qrdqn_config.rs`
  had already hand-rolled its own `is_finite()` guard on $\kappa$ (see #345, below)
  — a call site working around the missing shared-layer rule rather than
  reporting it.
- **`Observation<R>` loses its `Serialize + for<'de> Deserialize<'de>`
  supertraits; the contract is now exactly `Debug + Clone + Send + Sync`**
  (ADR 0064, resolves #405). The bound's own doc comment claimed it existed "for
  storage in a replay buffer" — a capability the type system never delivered to
  anyone. No function, struct, or trait in the workspace generically requires
  `O: Serialize`; `ExperienceTuple`/`History` derive only `Clone, Debug`; and the
  replay seam (ADR 0050) derives no serde at all and *erases* the action payload
  specifically so it need not impose bounds. The workspace's one real persistence
  consumer of a domain type, `RecordingTap`, asks for
  `where E::ActionType: Serialize + Clone` explicitly and asks nothing of the
  observation. So the bound constrained neither a wire format nor round-trip
  fidelity, while taxing every implementor: two hand-written serde impls exist
  only to satisfy it — `ContextualBanditObservation`'s validating `Deserialize`
  and `CarRacingObservation`'s `Visitor` over 27,648 bytes (serde derives no array
  impl above length 32) — and no consumer exercises either. It also left the real
  bound set invisible where callers read for it: `experience.rs`'s bounds doc on
  `ExperienceTuple`/`History` reasons carefully, citing the Rust API Guidelines'
  C-STRUCT-BOUNDS, about declaring no `Send`/`Sync` bounds — a narrow claim that
  was and remains correct — while the `O: Observation<D>` header silently imported
  a `Serialize + Deserialize` obligation that doc never mentions.

  This is **breaking despite being a strict relaxation for implementors.** Every
  existing `impl Observation<R>` still compiles unchanged — verified. What breaks
  is downstream *generic* code that relied on the implied bound:

  ```rust
  // Compiles today; does not compile after.
  fn save<const D: usize, O: Observation<D>>(o: &O) -> String {
      serde_json::to_string(o).unwrap()
  }
  ```

  **In-tree affected sites: 0.**

  *Migration.* Add the requirement at your own call site — `fn save<const D:
  usize, O: Observation<D> + Serialize>(..)`, or a `where O: Serialize + for<'de>
  Deserialize<'de>` clause on the type or function that persists. That is the
  shape `RecordingTap` already uses, and it is additive and reversible in a way a
  supertrait is not. **All concrete observation types keep their serde derives and
  both hand-written impls**, so `serde_json::to_string(&concrete_obs)` is
  unaffected. **No persisted data changes format** — no observation was ever
  present in any persisted payload (`capture_frame` writes action bytes, reward,
  ascii, styled, and the family payload), so there is no record-schema
  `FORMAT_VERSION` bump.

  *Why no test caught it.* There was nothing to test. No code path in the
  workspace ever serialized an observation, so the bound had no observable
  behaviour to assert on — the defect was a doc comment promising a capability
  nothing requested, which only a bound-versus-consumer audit finds.

**Added**

- **`HostRow::row_is_finite`, a provided method for detecting non-finite rows**
  (ADR 0067, resolves #1043). Every observation reaching an agent was passed to
  the network unchecked. The method is *provided*, so every existing `HostRow`
  implementor compiles unchanged; it takes a `scratch: &mut Vec<f32>` rather
  than allocating internally, because an f32-backed image observation would
  otherwise cost a ~110 KB allocation on every environment step and widening
  the signature afterwards would break every impl.

  The predicate is a branchless `u32::max` reduction over the IEEE-754 exponent
  field, not `iter().all(f32::is_finite)`, and the difference is not stylistic.
  `0x7F80_0000` is the largest value the masked field can take, so the
  reduction equals it exactly when some element is non-finite; because `max` is
  associative, LLVM lowers it to a horizontal reduction. `Iterator::all` must
  short-circuit and cannot be lowered that way — measured at ~9 GB/s against a
  ~62 GB/s memcpy, roughly seven times the cost of the write it rides — and its timing
  depends on *where* the poison sits, which quietly confounds any
  clean-versus-poisoned benchmark control.

  The four integer-backed observation types (`PixelObservation`,
  `CarRacingObservation`, `GridObservation`, `GoToDoorObservation`) override it
  to `true`, since `u8 -> f32` cannot produce a non-finite value. Each override
  carries a compile-time witness — e.g. `PixelObservation`'s
  `let _: &[u8] = &self.pixels;`, or a nested-array ascription over the field
  for the grid types — so that re-backing one of them with `f32` fails to
  compile at the site whose reasoning it invalidates, rather than silently
  turning the override into a lie. The witness must stay a concrete type
  ascription: written as an
  `Into<f32>` bound it would keep compiling forever, because
  `impl<T> From<T> for T` gives `f32: Into<f32>`.
- **Kind-level tests for `config::in_range`'s rejection of non-finite values**
  (resolves #335). `in_range` is written as `got >= lo && got <= hi`, so `NaN`
  fails both comparisons and lands in the `Err` branch — behaviour its rustdoc
  already promised. A refactor to the superficially equivalent
  `!(got < lo || got > hi)` would silently start *accepting* `NaN`.

  The issue as filed overstated the gap, and the correction is worth recording:
  `in_range_boundaries_are_inclusive` **did** already pass a `NaN`, but only
  through an `is_err()` assertion. What was genuinely missing was a
  **kind-level** assertion distinguishing "rejected as `OutOfRange`" from
  "rejected for some other reason", coverage of the infinity branches, and a
  test pinning the construction path: config fields are `pub`, so
  `DqnTrainingConfig { tau: f64::NAN, ..Default::default() }` is constructible,
  and only `DqnAgent::new`'s `validate()?` stops it from reaching an agent.
  That constructor was confirmed to be the sole entry point — there is no
  `config_mut()` and the `config` field is private — so a `NaN` `tau` remains
  unreachable in practice. This matters more since #182 made `tau` a
  control-flow switch rather than a plain coefficient: `NaN > 0.0` is `false`,
  so a `NaN` `tau` would silently select pure hard-sync mode instead of
  erroring.
- **`config::nondegenerate_bounds`, a named spelling for the strictness a
  `Bounds` field does not carry** (ADR 0068, resolves #387). Migrating a
  `config::ordered(C, field, lo, hi)` pair to a single `Bounds` field discharges
  the *ordering* half of that check — inverted is unrepresentable (ADR 0027) —
  but not the *strictness* half: `ordered` is a strict `<` and rejected
  `lo == hi`, while `Bounds` deliberately permits the degenerate zero-width
  range. So every such migration reads as a pure refactor while loosening
  validation by exactly one case, and nothing marked the choice at the call
  site.

  *Why no test caught it.* A zero-width range is *legitimate* for 30 of the
  workspace's 32 `Bounds` fields — clamping or sampling to a constant is
  well-defined — so there was no invariant to assert generally. The two fields
  where it is a misconfiguration are both a policy head's $\log \sigma$, where zero
  width collapses $\sigma$ to a constant that still trains and still reports finite
  numbers. It was caught once, on SAC, only because PPO happened to be a
  sibling to diff against; the next migration would have had no sibling.

  The helper delegates to `config::distinct` rather than testing
  `bounds.span() > 0.0`, and that is load-bearing: a span check accepts
  `Bounds::new(-20.0, f32::INFINITY)` (span is `inf`, which is `> 0.0`) and the
  SAC head has no downstream span check to catch it — the obvious
  simplification would reintroduce a loosening of exactly the kind being fixed.
  A unit test pins this, so the shortcut fails CI. Enforcement is deliberately
  asymmetric: a mechanical guard test covers `rlevo-reinforcement-learning`,
  where both strictness-needing fields live, while `rlevo-evolution` and
  `rlevo-environments` keep convention, since zero width is correct for
  essentially every `Bounds` field there.

**Changed**

- **The workspace lint table is now enforced on `rlevo-core`** (#391), adding
  `#[must_use]` to 15 public items — including trait methods
  (`ContinuousAction::clip`, `DiscreteAction::random`/`enumerate`,
  `MarkovState::is_markov`/`predict_next`, `BeliefState::update`) and inherent
  methods (`EpisodeStatus::is_done`/`is_terminated`/`is_truncated`,
  `RenderPayload::new`/`with`/`with_position`, `util::combinations`). Not
  breaking — downstream code still compiles — but a caller discarding one of
  these return values now gets a new `unused_must_use` warning.
- **`TensorConvertible`'s round-trip contract is now two clauses instead of
  one** (ADR 0061, resolves #286). The old text — *"round-trip:
  `from_tensor(x.to_tensor(device))` equals `Ok(x)` for any valid `x`"* —
  silently assumed every implementor's row covers every field, and said
  nothing about what an implementor with a partial row must do. Now:
  **(1) tensor-image fidelity** — `from_tensor(x.to_tensor(d))?.to_tensor(d)
  == x.to_tensor(d)`, decode-then-re-encode is a no-op *on the tensor* — and
  **(2) no fabrication** — any field `write_host_row` omits must decode to an
  explicit absence (`None`, or a dedicated "unknown" variant), never a
  plausible in-domain value. A type whose row covers every field gets the
  stronger `from_tensor(x.to_tensor(d)) == Ok(x)` for free and satisfies (2)
  vacuously — the expected case, and (1) is a **floor**, not a licence to be
  partial. `docs/rules.md`'s Core Trait Invariants table and §10 carry the
  matching text.

  This is **doc-only**: no signature on `HostRow` or `TensorConvertible`
  changes, and none of the ~33 other impls in the workspace needs to change —
  each already writes every field its type declares, so clause 1's stronger
  form and clause 2's vacuous case already held for them. The two grid
  observation types that motivated the amendment are the `rlevo-environments`
  entries below.
- **`Environment::step`'s post-terminal contract is now unconditional** (ADR
  0044 §8, closes #289). The rustdoc's alpha migration note — which disclosed
  that only some families enforced the contract and that post-terminal
  behaviour was **undefined** everywhere else, so callers must not rely on it —
  is deleted: with the bandit family guarded, every `Environment` implementation
  in the workspace now holds an `EpisodeGuard` and rejects a post-terminal
  `step()`. The normative "implementations **must** return
  `EnvironmentError::StepAfterEpisodeEnd`" text is unchanged; what changes is
  that it is now true of the whole workspace rather than aspirational, so
  callers may rely on it. The same section also now says the check belongs
  ahead of any state mutation **or RNG draw** — a rejected step must not
  advance the environment's RNG stream either, which ADR 0029 makes persistent,
  observable state; `EpisodeGuard`'s own docs carry the matching wording.

  This is **doc-only**: no signature changes and no behavioural change in
  `rlevo-core`. Fixture and stub environments (`rlevo-test-support`, the
  in-crate `StubEnv`/`MockEnvironment` types) remain exempt by ADR 0044 §9 —
  `TimeLimit`'s `StubEnv` is unguarded on purpose so the wrapper's tests
  exercise the wrapper's own guard.

### `rlevo-environments`

**Breaking changes**

- Every environment now implements `rlevo_core::environment::Sensor` and builds
  its `reset`/`step` snapshots through it instead of `State::observe` (ADR 0047,
  #329). For the box2d family the observation is no longer *produced* from a state
  cache — the env-side sensor reads the world directly (BipedalWalker lidar,
  CarRacing pixels). `CarRacing` drops its cached pixel buffer entirely;
  `BipedalWalker`/`LunarLander` retain only a finiteness signal for `is_valid`
  (`last_obs`/`prev_shaping` respectively), matching the locomotion states, so
  `is_valid` is unchanged. `pixel_grid` keeps `Observable<3>` and delegates its
  `Sensor` to `project()`. Behaviour (observations, rewards, termination) is
  unchanged for every family except the grids, which this same unreleased cycle
  revisits below: ADR 0047 §5 initially kept the grid family routing its shared
  egocentric projection through `GridState: Observable<3>` and the
  `build_snapshot` chokepoint, with only `GoToDoorEnv` implementing `Sensor` for
  its goal-conditioned observation. That exemption's stated premise — one
  shared, state-pure projection covers all eleven other envs — turned out to be
  false (canonical Minigrid sets `see_through_walls` per environment, not per
  family) and is reversed later in this section (ADR 0063): `Observable<3>` is
  removed from `GridState` entirely, and all twelve grid environments implement
  `Sensor`. Neither state shipped to a user, so there is one migration path
  below, not two.
- **Nine grid environments now reject sub-minimum configs at construction**
  (#106): `CrossingEnv`, `DoorKeyEnv`, `DynamicObstaclesEnv`, `EmptyEnv`,
  `FourRoomsEnv`, `LavaGapEnv`, `MultiRoomEnv`, `UnlockEnv`, `UnlockPickupEnv`.
  Each declared a minimum but enforced it only in `FromStr`, so `with_config` and
  `ConstructableEnv::new` accepted values that `from_str` refused. Configs that
  previously built — `EmptyConfig { size: 3, .. }`, `MultiRoomConfig { num_rooms:
  1, .. }`, and every other sub-floor value — now return `Err(ConfigError)`.

  *Migration.* Raise the offending field to the environment's documented minimum:
  `Empty`/`Unlock` 4, `DoorKey`/`DynamicObstacles`/`LavaGap` 5,
  `Crossing`/`UnlockPickup` 7, `FourRooms` 11 **and odd**, `MultiRoom`
  $\text{num\_rooms} \geq 2$, $\text{room\_width} \geq 3$, $\text{height} \geq 5$. Every `Default` config already
  satisfies its floor, so `ConstructableEnv::new` is unaffected. No persisted data
  is involved — `Deserialize` remains non-validating by design (ADR 0026 §2), and
  the constructor is where the rejection now happens for a deserialized config too.
- **`ConfigError::kind` for a zero-valued grid dimension changes from
  `ConstraintKind::Zero` to `ConstraintKind::TooSmall { min, got }`** on the same
  nine environments, because a single `config::at_least` guard replaces the
  `config::nonzero` it subsumes. Code matching on `Zero` for these fields must
  match `TooSmall` instead; the new variant carries strictly more information.
  `max_steps` keeps `nonzero`/`Zero` throughout — it has no floor above 1.
  `FromStr`'s `String` error text changes correspondingly, from
  `"size must be >= 5, got 1"` to `ConfigError`'s `Display` form.
- **`GridObservation`/`GoToDoorObservation::agent_direction` changes from
  `u8` to `Option<Direction>`** (ADR 0061, resolves #286, closes #844). The
  field is public on both types, which every one of the 12 grid environments
  emits, so this reaches every caller that reads it.

  *Migration.* `obs.agent_direction` is no longer directly comparable to a
  `u8` or to `Direction::to_u8()`'s output. Compare it against
  `Some(Direction::East)` (etc.) instead of `Direction::East.to_u8()`. A
  tensor-decoded observation — `from_tensor`, the path a decode goes through
  — now reports `agent_direction: None` rather than the fabricated `North`
  it silently reported before; a real observation, from any environment's
  `reset`/`step`, always reports `Some(direction)`. **No persisted data
  breaks**: nothing in-tree serializes a grid observation — `ExperienceTuple`
  holds it by value with no persistence path, `BenchStep` isn't `Serialize`,
  and the report client's wire format carries steps and metrics, not raw
  observations. An **externally**-serialized observation's wire form does
  change, though, since both types still derive `Serialize`/`Deserialize`:
  the field was a plain integer and is now an `Option`-wrapped enum tag —
  in JSON, `3` becomes `"North"` or `null`. The exact bytes depend on the
  format (bincode, MessagePack, and JSON each encode the change differently),
  so re-serialize rather than hand-patching a stored payload.
- **Five grid environments draw a fresh layout on every `reset()`** (ADR 0062,
  which partially supersedes ADR 0029; refs #282, closes #108): `CrossingEnv`,
  `DoorKeyEnv`, `LavaGapEnv`, `FourRoomsEnv`, `UnlockPickupEnv`. Each previously
  rebuilt one board that was a pure function of `size`, so a training run was a
  single board repeated for however many episodes it lasted, and a policy could
  score well on it by memorizing one route. `reset()` now samples from the
  environment's persistent RNG and lets the stream advance — what ADR 0029
  already required of every stochastic environment — so a fixed `seed`
  reproduces a fixed *sequence* of episodes rather than one repeated episode.
  Semver-relevant in the same class as ADR 0029's own `reset()` change.

  *Migration.* Where you relied on consecutive resets returning the same board —
  a scripted rollout, a fixture, a test pinning a coordinate — call the new
  inherent `reset_with_seed(seed)` instead of `reset()`: it re-seeds the
  persistent stream and then resets, so one nominated episode replays
  bit-for-bit. Run-level reproducibility is unchanged; construct with a fixed
  `config.seed` and the whole episode sequence is reproducible exactly as
  before. The accessors that survived unchanged in signature — `DoorKeyEnv::split_col`,
  `LavaGapEnv::lava_col`, `LavaGapEnv::gap_row` and `UnlockPickupEnv::target` —
  now report *this episode's* sampled value instead of a constant, so any caller
  that recomputed one from `size` (`size / 2` and friends) or hard-coded the
  target box will now disagree with the board; read them from the environment.
  `target` in particular was never re-derived in `reset()`, which was harmless
  only while the box colour was a `const`. **No persisted config breaks.** Every grid
  `*Config` keeps its `seed: u64` field, retained for precisely this reason
  (ADR 0062 §2), and no grid config gained, lost or renamed a field, so a
  payload serialized before this change still deserializes.
- **`CrossingEnv::gap_col` returns `Vec<i32>` instead of `i32`**, and
  `strip_rows()` narrows in meaning. The old board was two horizontal strips at
  $\text{size}/2 \pm 1$ sharing a single opening at `size / 2`, which one column
  described completely. Upstream `CrossingEnv` shuffles its candidate rivers and
  punches one opening per river, and a river may be vertical as easily as
  horizontal, so neither the count nor the orientation is fixed: `gap_col()[k]`
  is the opening of the horizontal river at `strip_rows()[k]`, and the vector is
  empty on an episode whose two sampled rivers are both vertical.

  *Migration.* Pair `gap_col()[k]` with `strip_rows()[k]` rather than treating
  the gap as one shared column, and read the vertical rivers through the new
  `strip_cols()`/`gap_rows()` pair — `strip_rows()` alone no longer describes the
  board. A caller that only wants to know whether a cell is passable should read
  `env.state().grid` instead of reconstructing the layout from accessors at all.
- **All 12 grid environments implement `Sensor` (ADR 0063, resolves #281);
  `impl Observable<3> for GridState` is removed.** Each environment's
  `observe`/`observe_reset` forwards to the shared public `observe_grid`
  (backed by an internal `mask_view` helper), parameterised by that
  environment's own `const VISIBILITY`, so the per-env
  difference is one constant, not eleven near-duplicated projections.
  `build_snapshot` now **takes** an already-produced `GridObservation` instead
  of producing one — its signature changes from `build_snapshot(reward, done)`
  to `build_snapshot(observation, reward, done)`. `egocentric_view` is demoted
  to `pub(crate)` and dropped from the `grids::core` re-export entirely: a raw,
  unoccluded view is semantically wrong for eight of the twelve environments
  once visibility is per-env, so it is no longer public API. No in-tree caller
  outside `grids/` used any of these, so this is a zero-migration break for
  every consumer of the public crate.
- **`Entity::type_u8` is renumbered to canonical Minigrid's `OBJECT_TO_IDX`**
  (ADR 0063, #281): `Empty` 0→1, `Wall` 1→2, `Floor` 2→3, `Door` 5→4, `Key`
  6→5, `Ball` 7→6, `Box` 8→7, `Goal` 3→8, `Lava` 4→9, with `0` now reserved for
  an unseen (masked) cell rather than doubling as `Empty`. This is channel 0 of
  every grid observation's encoding, across all 12 environments.

  *Migration.* **Persisted configs and recorded runs still load** — `Entity`
  derives `Serialize`/`Deserialize` by variant name, not by `type_u8`, and
  `render.rs`/the WASM report client match on the `Entity`/`GridTile` variant,
  never on the raw byte — so nothing in the existing record/report pipeline
  needs to change. What does not survive is anything keyed to the **byte
  table** itself: a saved observation tensor, a trained checkpoint whose input
  layer learned the old numbering, or an external baseline comparing raw
  channel-0 values must be regenerated against the new table. Note channel 1
  (color) is unaffected and therefore now **mixed-parity** with channel 0:
  `Entity::color_u8` still reserves `0` for "no color" rather than shifting by
  one the way `type_u8` did (`Color::to_u8`'s own indices are unchanged), which
  will surprise anyone porting a Minigrid baseline expecting both channels to
  move together.
- **The inherent `KArmedBandit::is_done()` is removed** (ADR 0044, #295). It was
  a second source of truth for episode termination, which `docs/rules.md` §10
  forbids: done-ness is read from the snapshot, never from the environment by
  other means. The method could not have been the real answer in any case — it
  returned a private `done: bool` that `step()` wrote and nothing ever read, so
  it reported termination from a field the episode's actual lifecycle had no
  dependence on. The three sibling bandits never exposed an equivalent, so the
  removal also ends an inconsistency inside the family.

  *Migration.* Read done-ness from the snapshot: `snapshot.is_done()`
  (`rlevo_core::environment::Snapshot::is_done`), which is what every in-tree
  caller already did. No in-workspace caller of the inherent method existed, so
  the break is nominal for anyone not depending on it externally.

**Added**

- **`BoundedAction<1>` for the five multi-component continuous actions**
  (`BipedalWalkerAction`, `CarRacingAction`, `LunarLanderContinuousAction`,
  `ReacherAction`, `SwimmerAction`; ADR 0053, #253). These were the environments
  the rank-keyed bounds representation had kept out of DDPG/TD3/SAC: each is
  rank-1 with more than one component, so it could not state its bounds at all
  under the old signature. `CarRacingAction` is the workspace's only action whose
  components disagree — steering $\in$ [-1, 1] but gas and brake $\in$ [0, 1].
- **`reset_with_seed(seed)` on `CrossingEnv`, `DoorKeyEnv`, `LavaGapEnv`,
  `FourRoomsEnv` and `UnlockPickupEnv`** — the inherent replay hatch ADR 0029 §1
  mandates, matching the three grid environments that already had it
  (`GoToDoorEnv`, `MemoryEnv`, `DynamicObstaclesEnv`). It re-seeds the persistent
  stream and then resets, which is the only way to reproduce one *specific*
  episode now that plain `reset()` advances the stream.
- **Accessors that read the sampled board instead of recomputing it**:
  `DoorKeyEnv::door_row`, `FourRoomsEnv::openings` (with the public
  `OPENING_COUNT`), `UnlockPickupEnv::door_pos` and `::door_color`, and
  `CrossingEnv::strip_cols`/`gap_rows`. A layout that varies per episode is no
  longer derivable from `size`, so anything that needs to locate the door, the
  doorways or the one passable cell — a scripted rollout, a planner, a test —
  must ask the environment rather than recompute.
- **`grids::core::Visibility`** (pub enum) and **`grids::core::observe_grid`**
  (pub fn) — the per-environment occlusion mode and the shared
  observation-building helper behind the `Sensor` migration above (ADR 0063,
  #281). Every grid environment's `Sensor` impl now reduces to one
  `const VISIBILITY: Visibility` plus a call into `observe_grid`, which is the
  new public surface an external environment implementor following the same
  pattern would need to name.
- **`grids::core::placement`**, the shared placement sampler the family never
  had: `is_free`, `sample_pos`, `place_obj`, `place_agent`, `random_direction`,
  `no_reject`, a `Rect` region type and a `PlacementError`. `grids/core/`
  previously offered
  `Grid::{new, in_bounds, get, set, draw_walls}` and nothing else — no free-cell
  predicate, no position sampler — so the only sampling code in the family was
  `GoToDoorEnv::sample_door_colors`, a hand-rolled rejection loop. Randomizing
  several environments at once off that base means one chance per environment to
  get the free-cell predicate wrong. `DoorKeyEnv`, `FourRoomsEnv` and
  `UnlockPickupEnv` place through it; `CrossingEnv` and `LavaGapEnv` deliberately
  do not, and say why in-file — `Crossing` draws lines rather than cells and
  punches openings *into* obstacle rows that `is_free` would reject outright,
  while `LavaGap`'s column and row are two independent range draws that
  `sample_pos` would collapse into one draw over a rectangle and silently
  re-weight. Two design choices are documented at the sampler: exhaustion returns
  `Result` and converts to `ConfigError` at the environment boundary rather than
  panicking, because a region can exhaust on an unlucky draw from an entirely
  valid config (`DoorKey` at `size = 5` has a $3 \times 3$ interior and the draws consume
  two cells of it), so the ADR 0026 chokepoint cannot rule it out; and the sampler
  materializes the candidate cells and draws a uniform index rather than porting
  upstream's unbounded rejection loop, whose failure mode is a `reset()` that
  never returns.
- **`tests/rng_seeding_guards.rs`**, a source-text guard over the **whole**
  crate's `src/`: every `seed_from_u64` must sit inside an allowlisted
  constructor or replay hatch, and the allowlist is checked in both directions so
  a row matching nothing on disk fails too. The guard exists because the two
  halves of #282 were only dangerous together — a re-seed in `reset()` is a
  genuine no-op while the RNG is unread, and silently pins every episode the
  moment sampling is added, and *both* states pass a test that asserts only "the
  environment draws from its RNG". Resolving the enclosing `fn` is the mechanism,
  not an optimization: `reset_with_seed` carries `seed_from_u64` three lines above
  `self.reset()`, so a line-level grep flags the very method the convention
  mandates. Scope is crate-wide rather than `grids/`-only because #104 was
  crate-wide, and the limits are recorded in-file — it reads source text, so it
  is defeated by aliasing or by a constructor invoked *from* `reset`, and it
  catches the accident rather than the adversary.

**Changed**

- **Eight of twelve grid environments now occlude; four stay see-through,
  matching upstream exactly** (ADR 0063, #281): `crossing`, `door_key`,
  `four_rooms`, `lava_gap`, `memory`, `multi_room`, `unlock`, and
  `unlock_pickup` run the canonical shadow cast; `empty`, `dist_shift`,
  `dynamic_obstacles`, and `go_to_door` stay fully visible, per canonical
  Minigrid's own per-env `see_through_walls` values (whose default is
  occlusion — an environment opts *out*, not in). `FourRoomsEnv`,
  `MultiRoomEnv`, `DoorKeyEnv`, and `UnlockPickupEnv` get harder, since the
  agent can no longer see into a room it has not entered — but say this
  honestly, not from the floor plan alone: `FourRooms`'s four cross openings
  let the shadow cast's flood fill spread sideways into a neighbouring room,
  so from most poses the goal in an unentered room stays visible exactly as
  before, and across 12 seeds the goal was maskable from any pose in only 2 of
  them. Stronger still, and measured while writing the per-env tests: **three
  of the eight occluding environments mask no in-grid cell in any pose at
  all.** `LavaGapEnv` and `CrossingEnv` at its default lava kind hide nothing,
  because lava is transparent to the shadow cast (canonical `see_behind()` is
  overridden only by `Wall`, and by `Door` when shut) and a convex room of
  transparent cells is entirely lit by a flood fill — only
  `CrossingKind::Wall`, the `SimpleCrossing` family, occludes anything.
  `UnlockEnv` hides nothing for a different reason: rlevo draws one perimeter
  room with the door in the outer wall, where upstream `RoomGrid` has two
  rooms with the door between them (#1020). In all three the shadow cast is
  running and correct; there is simply nothing positioned for it to hide. So
  "eight environments now occlude" describes what they *run*, not what any of
  them *hides*. `grid_memory_rl`'s bench numbers are not comparable across
  this change — they now measure a different (occluded) task, not a
  regression.
- **`EmptyEnv` and `DistShiftEnv` are deterministic on purpose, and their docs
  now say so** (ADR 0062 §1, §2b); the unread `_rng` field is deleted from both.
  Each was reconciled against upstream and found faithful: `MiniGrid-Empty-*`'s
  `_gen_grid` makes no draws at all — only the separately registered
  `-Empty-Random-*` ids call `place_agent` — and `DistShift`'s lava row is a
  registration constant because determinism *is* the experiment, a train/test
  distributional-shift probe over two fixed, known boards that randomizing either
  half would destroy. Both keep their `seed` field for config-surface uniformity
  across the family, and each doc now states outright that the stored value
  cannot affect any observation, reward or transition, in place of the
  "reserved for future stochastic variants" promise that had no owner.
- **`MultiRoomEnv` and `UnlockEnv` ship knowingly non-conformant with ADR 0062
  §1, and now record it at the call site** (#1021, #1020). `MultiRoom` keeps its
  fixed equal-width strip: upstream resamples the room count and every room's
  size and position through a recursive placer with backtracking, which is
  procedural generation rather than a handful of draws, and bundling it would
  have held the five tractable environments hostage. `Unlock` keeps its fixed
  board pending a two-room topology change that moves `MIN_SIZE`, the layout and
  the solvability oracle together — and its `seed` doc now also carries the
  placement defect found on the way past: upstream `Unlock` puts the locked door
  on the wall *between* two rooms, whereas `UnlockEnv` draws one
  perimeter-walled room and then writes the door into that perimeter at
  `(1, 0)`. A door in the perimeter is not the `Unlock` task. Both deviations are
  stated in the config's `seed` doc rather than only in a tracker, which is why
  #282 stays open on a 7/9 checklist instead of closing against work that was
  not done.
- **The six planner-driven solvability oracles became seed loops over sampled
  boards**, each sweeping `PLANNED_SEEDS` episodes at two board sizes, and gained
  an `assert_boards_varied` guard that fails a run whose seeds all produced one
  board. The per-env `build_places_*` assertions they replace pinned exact cells
  on a fixed board and never asked the question procedural generation actually
  fails — whether a board the environment *generates* can be solved at all.
- **`grid_door_key_scripted` pins its seed**, and its module docs explain why: a
  fixed action script is a property of one board, not of the environment, so an
  example built around a script has to nominate its episode through
  `reset_with_seed`. The documented run command was also wrong
  (`-p rlevo-environments`, where the example does not live) and is now
  `-p rlevo`.

**Fixed**

- **Post-terminal `step()` drew a fresh random reward and re-emitted
  `Terminated` across the whole bandit family** (ADR 0044, resolves #295 and
  closes the #289 sweep) — `KArmedBandit`, `AdversarialBandit`,
  `ContextualBandit` and `NonStationaryBandit`. Each already carried a
  `done: bool` that `step()` **wrote and nothing read**, so the guard was
  half-built and inert: a call made after `max_steps` kept incrementing the
  step counter, produced a **fresh reward** — a new draw from the arm's
  distribution for the three stochastic bandits, a further slide along the
  adversary's `steps`-indexed schedule for `AdversarialBandit` — and emitted a
  **new `Terminated` snapshot** — every time, without bound. A
  trainer that stepped one call past the budget did not get an error and did
  not get a repeat of the terminal transition; it got fabricated experience
  that looks indistinguishable from real experience once it is in a replay
  buffer. This is exactly the silent data contamination ADR 0044 rejects
  absorbing semantics to avoid, except here it was not even absorbing — the
  reward was freshly random on each call.

  All four now hold an `episode::EpisodeGuard`, `check()` it as the **first**
  statement of `step()`, and `record()` the emitted snapshot's own
  `EpisodeStatus` on a single exit, so the guard and the snapshot cannot drift
  apart. The `done: bool` field is gone from all four, along with the inherent
  `KArmedBandit::is_done()` accessor it backed (see *Breaking changes* above):
  `EpisodeStatus` is the single source of truth (`docs/rules.md` §10), and a
  bool could not have carried the `Terminated`/`Truncated` distinction the
  error reports anyway.

  The guard sits **ahead of** the action-validity check, because the episode
  being over is a fact about the call sequence and is independent of whether
  the action was well-formed. One observable consequence: an out-of-range arm
  index replayed past a terminal snapshot now reports `StepAfterEpisodeEnd`
  rather than `InvalidAction` — the caller is told about the sequencing bug
  they have, not handed the wrong diagnosis.

  The existing tests missed all of this for two compounding reasons. Nothing
  asserted on post-terminal behaviour — every test stopped on the terminal call
  and checked its status, never asking what a further step returns — and
  because `done` was **write-only**, no test *could* have observed that the
  lifecycle tracking was half-implemented; the field's value was correct and
  simply never consulted. A dead field is invisible to behavioural testing by
  construction. Each environment gained the shared
  `assert_rejects_post_terminal_step` conformance check, a
  rejected-before-`is_valid()` test, a reset-reopens-the-episode test, and a
  no-mutation regression: the three stochastic bandits pin that a rejected step
  does not advance the **RNG stream** (ADR 0029 makes that stream persistent,
  observable state, so consuming a draw on a rejected call would desynchronise
  every subsequent episode), and `AdversarialBandit` — whose reward is a pure
  function of `steps` — pins the deterministic analogue, that the schedule does
  not slide.
- **Post-terminal `step()` kept moving the agent — and paid a *negative* goal
  reward — in `pixel_grid`** (ADR 0044, resolves #294). `PixelGridEnv::step`
  opened with `self.steps += 1; self.state.apply_move(action);` and had no
  terminal check at all, so a step taken past a done snapshot advanced the
  latent, ticked the counter and emitted a fresh reward.

  Neither ending is self-limiting. An agent standing on the goal keeps
  satisfying `at_goal()` — it is a live read, not a latch — so a finished
  episode re-emitted `Terminated` with a fresh success reward on every
  subsequent call. Past `max_steps` the truncation predicate keeps holding
  while `steps` climbs beyond the budget the caller asked for. The two
  compound into the real defect: Minigrid's success formula
  `1 - 0.9 * (step / max_steps)` is only non-negative for `step <= max_steps`,
  so walking onto the goal *after* truncation paid a **penalty** for reaching
  it. Measured on the pre-fix code with `max_steps = 3`, fixed placement: the
  episode truncated at step 3, a further 16 steps to the goal terminated at
  step 19 with reward **$-$4.7**.

  `PixelGridEnv` now holds an `episode::EpisodeGuard`, `check()`s it as the
  **first** statement of `step()` — ahead of every mutation — and `record()`s
  the emitted snapshot's own `EpisodeStatus` on a single exit. Because the
  counter can no longer climb past `max_steps`, the negative branch of
  `success_reward` is unreachable **by construction**; the separately-tracked
  `success_reward` negativity is resolved without a `step.min(max_steps)`
  clamp, which would have hidden the call-sequence bug rather than rejecting
  it. `reset_with_seed` reseeds and then delegates to `Environment::reset`, so
  there is exactly one `guard.reset()` site and a future reset variant cannot
  forget it.

  Existing tests missed the defect because none of them stepped past a done
  snapshot: `reaching_goal_terminates_with_positive_reward` and
  `step_limit_truncates_with_zero_reward` both stop on the terminal call and
  assert its status, never asking what a further step does. Six new tests
  cover it — the shared `assert_rejects_post_terminal_step` conformance check
  on **both** done paths, a no-mutation regression, the `success_reward`
  reachability bound, and reset/`reset_with_seed` re-opening the episode.
- **Post-terminal `step()` kept integrating the Rapier sim across the whole
  `locomotion` family** (ADR 0044, resolves #292) — `InvertedPendulum`,
  `InvertedDoublePendulum`, `Reacher` and `Swimmer` gated `step()` only on
  `action.is_valid()`, so a step taken past a done snapshot ran another
  physics tick and the observation drifted past termination.

  The two pendulums are the sharp case: their healthiness predicates are live
  reads of the current pose, not latches. A toppled pole that swings back
  through $\lvert\theta\rvert < 0.2$ (`InvertedPendulum`) or a tip that swings back above the
  healthy z floor (`InvertedDoublePendulum`) re-earns the alive bonus (+1,
  +10 respectively) on a **`Running`** snapshot — a finished episode was
  silently resurrected, not merely drifted. `Reacher` and `Swimmer` have no
  `Terminated` path at all — their only done status is `Truncated` at `steps
  >= max_steps` — so for them the defect was unbounded stepping past the
  truncation boundary rather than reward re-firing.

  All four now hold an `episode::EpisodeGuard`, `check()` it as the **first**
  statement of `step()` — ahead of the `action.is_valid()` bounds check,
  because the episode being over is a call-sequence fact independent of
  whether the action was well-formed — and `record()` the emitted snapshot's
  own status on a single exit. One observable side effect of the ordering: a
  replayed malformed action taken past a terminal now reports
  `StepAfterEpisodeEnd` rather than `InvalidAction`.

  Each environment gained an `assert_rejects_post_terminal_step` conformance
  test and a reset-reopens-the-episode test. Existing tests missed the defect
  because none of them stepped past a done snapshot; `Reacher`'s
  `reward_distance_is_nonpositive` and `reward_control_is_nonpositive` each
  drive exactly 50 unconditional steps against a default `max_steps == 50` —
  they land precisely **on** the truncation boundary, and one more iteration
  in either would have caught it.
- **Post-terminal `step()` kept integrating the physics sim across the whole
  `box2d` family** (ADR 0044, resolves #293) — `BipedalWalker`, `CarRacing`,
  `LunarLanderDiscrete` and `LunarLanderContinuous` checked only
  `action.is_valid()`, so a `step()` taken past a done snapshot ran another
  Rapier tick and emitted a fresh reward. The four terminal predicates are live
  tests over the world, not latches, and every one of them keeps holding after
  the episode ends, so the environments did not merely drift — they re-fired.

  `LunarLander` is the sharp case, and the one #122 left exposed. That issue
  made the terminal reward *overwritten* rather than accumulated: a crash sets
  `reward = -100.0` exactly, discarding the shaping delta. A crashed hull stays
  in ground contact, so `hull_in_contact()` was still `true` on the next call
  and the unguarded environment re-emitted `Terminated` with a **fresh $-$100
  every time**. Measured on the default config at `seed = 0`, free fall,
  `DoNothing`: terminal at step 135 with $-$100, then $-$100 on each of five further
  steps — **$-$600 banked for a single crash**, identically for both the discrete
  and continuous variants, and unbounded because the contact never clears. A
  rollout loop that steps once more before checking `is_done()` pays that
  penalty again with no signal that anything went wrong. `BipedalWalker` had the
  same shape one level deeper: a fallen hull re-pays the $-$100 fall penalty into
  `total_reward`, which is itself the accumulator its `total_reward < -100.0`
  termination rule reads.

  All four now hold an `episode::EpisodeGuard`, `check()` it as the **first**
  statement of `step()` — ahead of the `action.is_valid()` bounds check, because
  the episode being over is a call-sequence fact independent of whether the
  action was well-formed, and ahead of `world.step()`, the step counter and
  `prev_shaping` — and `record()` the emitted snapshot's own status on a single
  exit. Ordering the guard first also matters for `LunarLander`'s
  `WindMode::Stochastic`: `step_common` calls `apply_wind` before anything else,
  which draws from `wind_rng`, and ADR 0029 requires a rejected step to leave
  every seed stream where it was. `BipedalWalker::reset` clears the guard only
  *after* its fallible `rebuild_world()?` succeeds (ADR 0044 §6, the
  `TimeLimit::reset` precedent); `LunarLander` clears it in the infallible
  `LunarLanderCore::rebuild`, the single point both variants' `reset` funnels
  through, so a future third variant cannot forget.

  Each environment gained a `assert_rejects_post_terminal_step` conformance
  test, a reset-reopens-the-episode test, and a state-untouched test that
  compares the observation across the rejected call — for `CarRacing` that is
  the full $96 \times 96 \times 3$ frame, which is the direct evidence the world did not
  integrate. `LunarLander` additionally pins the #122 regression on both
  variants. Existing tests missed all of this because none of them stepped past
  a terminal snapshot — they unwrapped every call and never asked what the
  status was. `test_joint_obs_not_dead` is the one that shows it: it drove 30
  unconditional `.unwrap()`ed steps with an asymmetric action that topples the
  walker inside those 30, and only the absence of the guard kept it green. It
  now breaks on `is_done()`, with both assertions intact on the terminal
  snapshot.
- **Post-terminal `step()` was an unbounded reward pump across the whole `grids`
  family** (ADR 0044, resolves #291) — all twelve gridworlds derived termination
  from a predicate over the *current* board rather than latching it, and the
  shared dynamics consume nothing on success: `step_forward` moves the agent
  **onto** `Entity::Goal` and leaves the cell intact. So a finished episode was
  re-enterable. Stepping off the goal and back on re-raised
  `StepOutcome::ReachedGoal` and paid `success_reward` again, on a loop as short
  as two steps. Measured, not inferred: `EmptyEnv` banked `0.955 + 0.901 = 1.856`
  for a single goal; `GoToDoorEnv` returned **5.649 on a task whose maximum is
  1.0** (one win plus five replayed `Done`s). Because `success_reward` is
  step-count-discounted and deliberately unclamped, replays past `max_steps` go
  **negative** — a below-zero reward on a snapshot the caller reads as a win.
  The intermediate calls emitted **`Running`** snapshots *after* a `Terminated`
  one, so any rollout loop watching `is_done()` simply kept collecting.

  Several envs lost a task-defining property rather than just reward hygiene. A
  `LavaGapEnv` / `CrossingEnv` death was reversible — the agent stands *on* the
  lava, and one more `Forward` walks it off and re-emits `Running`, converting a
  `0.0` death into a positive-return episode. In `MemoryEnv` a wrong commit could
  be retracted and the other object taken for full reward, making guessing free
  and dissolving the recall property the 11-cell layout exists to enforce; the
  same retry defeated `GoToDoorEnv`'s 25% cap on a mission-blind policy.
  `UnlockEnv` was farmable because `toggle` maps `Open -> Closed` with no key
  check, and `UnlockPickupEnv` because `Drop` returned the box and flipped
  `has_target()` false. `DynamicObstaclesEnv` is the one that broke a documented
  *invariant*: a collision-terminal step leaves an obstacle tracked on the
  agent's cell with no `Ball` drawn, so re-entering `move_obstacles` violates its
  SOUNDNESS premise and obstacles merge — reproduced at `seed = 37`,
  `size = 5`, `num_obstacles = 4`, where `[(2,2),(2,1),(1,1),(1,3)]` becomes
  `[(1,2),(1,1),(1,1),(2,3)]` on the *first* post-terminal step. #125 shipped
  with that caveat documented rather than fixed; the guard now makes the
  invariant unconditional, and the hedged prose on `obstacles()` and
  `move_obstacles` has been tightened accordingly.

  Every one of the twelve now holds an `episode::EpisodeGuard`, `check()`s it as
  the first statement of `step()` — before the step counter, before
  `apply_action`, and before `move_obstacles` draws (ADR 0029: a rejected step
  must not advance the seed stream) — and `record()`s the emitted snapshot's own
  status on a single exit. `DynamicObstaclesEnv`'s three return paths were
  collapsed to one to make that reachable. Where `reset()` runs a fallible
  `Self::build(..)?` (`FourRoomsEnv`, `DoorKeyEnv`, `UnlockPickupEnv`) the guard
  is cleared **only on success**, per ADR 0044 §6 and the `TimeLimit::reset`
  precedent: clearing first would re-open a finished episode over a board that
  never returned to its initial state.

  Note the guard is orthogonal to #1028, still open: `build_snapshot` maps a
  step-limit cutoff to `Terminated` rather than `Truncated`, so the grids family
  still disagrees with `SantaFeAnt`, which emits `Truncated` for its time limit.
  The new conformance tests deliberately end their episodes on a task terminal
  (goal, lava, mission, collision) rather than the step limit, so fixing #1028
  will not require rewriting them.
- **Post-terminal `step()` silently resurrected a finished episode across the
  whole `classic` family** (ADR 0044, resolves #290) — the contract #105 made
  normative on `Environment::step` was enforced only by `toy_text` and
  `TimeLimit`; the six `classic` environments each recomputed terminality from
  the *current* state on every call, with no memory that the episode had already
  ended. Because that test is a predicate and not a latch, the failure was not a
  benign no-op: a post-terminal `step()` on `CartPole` re-emitted a fresh
  `Terminated` snapshot and paid the `+1.0` again while advancing `steps` past
  the true episode length, and on `MountainCarContinuous` it re-paid the `+100`
  goal bonus on every extra call. `Acrobot` was worse still — the RK4 integrator
  keeps running past the goal, the tip swings back *below* the height threshold,
  and the next snapshot reads **`Running`** with reward $-1$, so a finished
  episode came back to life with a corrupted return. `SantaFeAnt` could keep
  eating pellets past a budget it had already exhausted. Every one of these
  environments now holds an `episode::EpisodeGuard`, `check()`s it before any
  state mutation or RNG draw (so a rejected step cannot desynchronise the seed
  stream — ADR 0029), and `record()`s the emitted status on a single exit path.
  The existing tests missed it because they all stopped at the first `is_done()`
  snapshot — the standard rollout shape — and so never exercised the one call
  sequence that fails; the regression tests now step deliberately past it via
  the shared `assert_rejects_post_terminal_step` conformance helper.
  `Pendulum` has no terminal condition and so cannot be covered by that helper;
  it takes the guard for family uniformity, verified only to stay open, so a
  future termination rule cannot reintroduce the hole. The remaining families
  (`grids`, `locomotion`, `box2d`, `pixel_grid`, bandits) were still unguarded
  at this point in the cycle, tracked by #289 — all five land later in this
  same `[Unreleased]` section (below), closing out the sweep and making the
  `rlevo-core` migration-note removal (above) true workspace-wide.
- **`ContinuousAction::from_slice` now accepts exactly `COMPONENTS` values on all
  five multi-component continuous actions**, matching what the trait and
  `docs/rules.md` §3 have always documented. `ReacherAction` and `SwimmerAction`
  had **no** length check at all — a short slice panicked with a bare
  index-out-of-bounds and a long one was silently truncated — while
  `CarRacingAction`, `BipedalWalkerAction` and `LunarLanderContinuousAction`
  asserted only `len() >= COMPONENTS` and so accepted (and truncated) a long
  slice. All five now `assert_eq!` and carry a matching `# Panics` line. No
  in-workspace caller passed a non-exact slice, so nothing else changes.
- **`from_tensor` no longer fabricates the agent's facing on decode**
  (ADR 0061, resolves #286). `write_host_row` on both `GridObservation` and
  `GoToDoorObservation` never wrote a facing byte at all — `row_shape()` is
  `[7,7,3]`/`[7,7,4]`, sized for the view alone — yet `from_tensor` on both
  types hard-coded `agent_direction: Direction::North.to_u8()` on every
  decode: a value indistinguishable from a real measurement that was never
  one. `GoToDoorObservation` carried the identical, previously unfiled
  defect. Both now report `agent_direction: None` on decode (see the
  breaking-change entry above).

  *Why the existing tests missed it.* Each type's `view_round_trips_through_tensor`
  test asserted the lossiness directly —
  `assert_eq!(round_tripped.agent_direction, Direction::North.to_u8())` —
  so the test could not fail on the exact defect it sat on top of; it
  encoded the bug as the expected value. Nothing in the workspace decodes a
  grid observation outside tests or doc examples (`ExperienceTuple` stores
  observations by value, and the replay modules never call `from_tensor`),
  which is also why this was never corrupting a live training run.
- **Grid construction no longer panics or silently builds a corrupt board for an
  undersized config** (#106). The nine environments above split their invariant
  across two doors: `FromStr` checked the minimum, `Validate::validate` — the one
  the ADR 0026 chokepoint actually calls — checked only `nonzero`. Anything
  reaching `with_config` by struct literal, `..Default::default()`, or
  `Deserialize` therefore skipped the guard entirely and ran `build()` on a size
  the layout code cannot express. The failure was inconsistent, which is why it
  survived: `EmptyEnv`/`LavaGapEnv` at `size = 1` panicked with a `usize`
  underflow, `DoorKeyEnv`/`UnlockEnv`/`UnlockPickupEnv` panicked on an
  out-of-bounds `Grid::set`, and the rest built quietly broken boards —
  `UnlockPickupEnv` at `size = 3` produced a board with **no door at all** (the
  key overwrote it), `FourRoomsEnv` at `size = 7` punched a hole through all four
  perimeter walls, and `MultiRoomEnv` at `num_rooms = 1` returned a single-room
  environment. The floors now live in `Validate`, so all four construction paths
  share one guard, and `FourRoomsEnv` gained `const _` assertions pinning the
  derivation of its bound at compile time.

  The existing conformance test could not have caught this: every grid case in
  `tests/config_validation_chokepoint.rs` used a **zero** value, which trips the
  generic `nonzero` guard and so cannot distinguish a real minimum from an
  incidental one. Each environment now also has a non-zero below-floor case,
  which is the input that actually pins the constraint.
- **Nine grid environments held an RNG they never read, and re-seeded it on every
  `reset()`** (#282, closes #108; ADR 0062). `rg 'self\._rng\.'` over `grids/`
  returned zero hits: all nine stored an `_rng: StdRng`, rebuilt it from
  `config.seed` inside `reset()`, and never drew a value from it. Their
  `build(config)` functions took no RNG parameter at all, so they were
  structurally incapable of sampling — the `seed` field was inert across almost
  the whole family while the docs said otherwise. `crossing`, `door_key` and
  `four_rooms` promised that "using the same seed always produces the same
  episode layout" on a layout no seed could reach, and `empty`, `lava_gap`,
  `multi_room`, `unlock` and `unlock_pickup` held a `seed` "reserved for future
  stochastic variants" — a promise with no owner. Both wordings are gone; every
  `seed` doc now states what its environment does, naming the upstream id it
  departs from where it departs.

  *Why this survived two reviews.* ADR 0029 carved the family out on the
  reasoning that re-seeding an unread RNG is a no-op. That is true, and it was
  the wrong question — it classified nine environments as deterministic on the
  evidence that their code does not sample, without asking whether their upstream
  `_gen_grid` does. Reconciled env by env against Farama Minigrid, seven of the
  nine deviate. The reading behind the carve-out was a category error worth
  naming: the Minigrid paper's determinism claim is about the *transition
  function* — `step` has no slip probability, which `grids/core/dynamics.rs`
  reproduces correctly and this change does not touch — not about `reset`, whose
  shipped `_gen_grid` implementations sample.

  *Why the existing tests missed it.* Each of the five randomized environments had
  a `reset_is_deterministic` test that constructed two environments from one
  config and compared **one** `reset()` each. A fixed board satisfies that, and so
  does a correct persistent stream — the assertion cannot distinguish them, and it
  never looked at a *second* `reset()` on the same environment, which is where the
  defect lived. Those tests still pass unmodified and are now meaningful rather
  than tautological, joined by consecutive-reset and board-variability assertions
  that the old code would have failed.
- **The grid solvability oracles could pass on an episode the agent died in**
  (#282). `assert_solvable!` and `run_script` both ran the entire action list and
  asserted only the *final* snapshot's reward. At the time this was written, no
  environment in the grid family rejected a post-terminal `step` (ADR 0044
  recorded ~44 non-conformant environments workspace-wide) — the grid family's
  own `EpisodeGuard` sweep lands later in this section (above) — so an episode
  could end badly mid-script, keep stepping on a finished episode, and hand
  back a healthy last snapshot. This was observed, not
  hypothesized: a `DistShift` script that walked into lava at action 5 — `done`,
  reward `0.0` — and then strolled on to the goal for `0.874` passed the old
  helper. Both now stop at the first snapshot reporting `is_done()` and assert on
  that one, and treat any action left in the script after termination as a defect
  in the script or the planner rather than tolerating it.
- **`egocentric_view` applied no masking at all, so `see_through_walls` was
  effectively `true` crate-wide** (ADR 0063, resolves #281). Every cell of the
  rotated $7 \times 7$ window was read straight from the grid, walls included, the
  opposite of canonical Minigrid's own default. A new crate-private
  `grid::process_vis` — a direct port of `Grid.process_vis` — flood-fills from
  the agent's own cell outward and masks any cell an opaque cell (a wall, or a
  closed door) stands in front of; `mask_view` is the one place that dispatches
  on each environment's `Visibility`.

  *Why the existing tests missed it, and why this shipped safely anyway.*
  Commit 040e057 changed eight environments' observations on every single
  step and broke **zero** existing tests. `memory.rs`'s Invariant-M tests —
  the ones written to prove the cue is unreadable from the decision region —
  called `egocentric_view` directly rather than the observation an environment
  actually emits, so they were asserting a property of a raw projection no
  environment ever produces; nothing anywhere asserted that the *emitted*
  observation was occlusion-free, because nothing expected occlusion to exist.
- **Masked cells were briefly encoded identically to seen-empty cells**, which
  made the fix above invisible to any policy at exactly the pose it mattered
  most. Because `UNSEEN_TYPE == Entity::Empty.type_u8() == 0` under the byte
  table in place before this cycle's renumbering (see the Breaking changes
  entry above), a masked `Empty` cell and a confirmed-empty cell wrote the same
  bytes. Measured on `MemoryEnv`'s default board: of 9,053 masked cells across
  its occlusion sweep, 2,928 were `Entity::Empty`, and at the fork decision
  cell facing West — the pose at which the agent must actually answer — the
  occluded and unoccluded observations were **byte-identical**. Occlusion was
  running correctly and encoding it wrong made it disappear on the wire; the
  `type_u8` renumbering above is what makes it observable.
- **ADR 0043's predicted `MemoryEnv::MIN_SIZE` 11→7 relaxation was tested and
  refuted, not merely left undone.** ADR 0043 called the relaxation "a
  one-line change" once occlusion landed. An executed sweep over every
  decision-region cell and facing, at sizes 7, 9, 11, and 13, found the
  occluded and see-through violation sets **identical** at every size (5
  violating poses at 7 and 9, none at 11 or 13) — the shadow cast reaches the
  cue by routing around the corridor's walls through the open start room, so
  occlusion buys this environment nothing. `MIN_SIZE` is therefore unchanged at
  `11`, and canonical `MiniGrid-MemoryS7-v0`/`S9-v0` remain unreproducible in
  rlevo. Recorded explicitly because a reader of ADR 0043 alone would expect
  S7/S9 to have arrived in this cycle; they have not.

### `rlevo-reinforcement-learning`

**Breaking changes**

- **`PpoUpdateStats` gains a `max_log_std` field and becomes
  `#[non_exhaustive]`** (part of the #347 fix, below). The struct is a
  report-only type — the agents write it, callers read it — so the
  exhaustiveness break is taken now, while the type is already breaking for the
  new field, rather than paying for it again at the next diagnostic. This
  follows ADR 0060's `ConstraintKind` precedent.

  *Migration.* Read-only consumers that destructure exhaustively add `..` to the
  pattern. Code that **constructs** the struct with a literal — test fixtures and
  mocks, mostly — uses the new `PpoUpdateStats::default()` (all counters zero,
  both `log_std` fields `None`) plus field assignment. Nothing persisted changes:
  the type derives neither `Serialize` nor `Deserialize`, so no records need
  migrating. All four in-workspace construction sites are inside
  `rlevo-reinforcement-learning` itself, where `#[non_exhaustive]` does not
  apply, so there is no in-repo migration.

- **`tau` and `target_update_frequency` are replaced by a single
  `target_update: TargetUpdate` field on all six off-policy configs** (ADR 0058
  + ADR 0059, resolves #334, closes #455). The two fields did not describe two
  mechanisms — they described one, badly, and they did not agree on what they
  meant. `target_update_frequency` gated a **hard copy** in DQN/C51/QR-DQN but
  the **soft** Polyak update in SAC, so a $\tau$ carried from one family to the other
  silently produced a different training regime. Worse, and not what the issue
  reported: DDPG and TD3 had no such field at all but gated their Polyak update
  on `policy_frequency`, making the actor-delay knob an *undeclared alias* for
  target cadence — you could not change how often the actor updated without also
  changing how often the target moved. Three regimes, one field name, no error.

  The new type says it once: the cadence decides *when* an update fires, $\tau$
  decides *how far* the target moves, and $\tau = 1.0$ is a hard copy by degeneracy
  rather than a separate mode. That formulation is not borrowed from
  Stable-Baselines3 — it is Haarnoja et al. 2018a's own "SAC (hard target
  update)" ablation ($\tau = 1$, interval = 1000) and TD3's Algorithm 1, which gates
  the soft update on a period. What was rejected is SB3's *two-flat-fields
  shape*, which is the mechanism by which the three families drifted apart.

  ```rust
  // before
  .tau(0.005).target_update_frequency(500)
  // after
  .target_update(TargetUpdate::polyak(0.005, 1))   // soft, every gradient update
  .target_update(TargetUpdate::hard(10_000))       // full copy, τ = 1.0
  ```

  *Migration.* Replace the paired `.tau(..)` / `.target_update_frequency(..)`
  builder setters with one `.target_update(..)`, and the paired struct fields
  with `target_update`. Every existing call site becomes a **compile error**
  rather than silently changing meaning — no config in the workspace derives
  `Serialize`/`Deserialize`, so there is no persisted data to migrate and no
  record `FORMAT_VERSION` bump. **Defaults are bit-identical to the previous
  behaviour** (`polyak(0.005, 1)` for DQN/C51/QR-DQN/SAC, `polyak(0.005, 2)` for
  DDPG/TD3, matching the `policy_frequency` it decouples from), so a run left at
  defaults is unchanged. Do **not** transcribe an old `target_update_frequency`
  literally: under `tau > 0.0` it was inert, so carrying `10_000` across would
  collapse the Polyak cadence 10,000-fold. The default-*value* question is
  tracked separately by #337.

  This also makes a frozen target unrepresentable rather than merely rejected.
  `PolyakTau`'s invariant is the half-open `(0, 1]` and the cadence is a
  `NonZeroUsize`, so $\tau = 0.0$ — which passed `config::in_range`'s closed
  interval and froze the target network (#455) — no longer type-checks, in all
  six configs and including via struct-literal `..Default::default()`
  construction. Six `config::in_range("tau", ..)` checks, SAC's
  `config::at_least("target_update_frequency", .., 1)`, and three cross-field
  frozen-target guards are deleted as redundant (ADR 0027 §3).
- **`sync_target()` is removed from `DqnAgent`, `C51Agent` and `QrDqnAgent`**
  (ADR 0059). The target update now happens inside `learn_step`, so the three
  train loops no longer call it and a hand-written loop has no target-sync stage
  to forget. This comes with a unit change that is easy to miss: the cadence now
  counts **gradient (optimizer) updates**, not environment steps. Every
  canonical source counts it that way — Nature DQN's `C` is "measured in the
  number of parameter updates", SAC's interval sits inside "for each gradient
  step do", TD3's `d` is "updates to the critic" — and the env-step reading was
  the reason the shipped default was $4\times$ more frequent than the Nature value it
  claimed to match. `learning_starts` and `train_frequency` still count
  environment steps, so a config now deliberately carries two units; the field
  rustdoc says which is which. The counter advances even when the ADR-0056
  non-finite-loss guard skips an optimizer step, so a diverging run cannot drift
  the cadence.

  *Why the old tests missed all of this.* Nothing in the workspace could read a
  target network — there was no accessor — so the three integration tests
  asserted only that rewards were finite and that two seeded runs agreed. A
  wrongly-scheduled target update is finite and perfectly deterministic, so both
  the correct and the defective regimes passed. The agents now expose a
  target-network observation seam, and the new tests assert the arithmetic
  directly: that a fired update moves each parameter to exactly
  $(1 - \tau)\,\text{target} + \tau\,\text{live}$, that no update fires between cadence boundaries,
  and — the configuration that was previously unexpressible — that an actor
  cadence of 1 and a target cadence of 2 are now independent.
- **The target soft-update path is now fallible** (ADR 0057, resolves #341,
  partially #317). A `ParamId`-topology mismatch between a network and its target
  is a recoverable configuration error — the target was built wrong — so it is
  now surfaced as a typed `Result` instead of a panic, matching ADR 0056's
  skip-don't-crash posture. Three signatures change:
  - `polyak_update` now returns `Result<M, PolyakError>` (was `M`).
  - the `soft_update` trait method on `DqnModel`, `C51Model`, `QrDqnModel`, and
    the DDPG actor (`DeterministicPolicy`) and critic (`ContinuousQ`) traits now
    returns `Result<Self::InnerModule, PolyakError>` (was `Self::InnerModule`);
    SAC and TD3 reuse the DDPG traits, so no new decls.
  - `learn_step` on all six off-policy agents (DQN, C51, QR-DQN, DDPG, TD3, SAC)
    now returns `Result<Option<LearnOutcome>, XAgentError>` (was
    `Option<LearnOutcome>`). Each agent error enum gains one
    `#[error(transparent)] Polyak(#[from] PolyakError)` variant. `Ok(None)` still
    means "step skipped" (warm-up or non-finite loss, ADR 0056); `Ok(Some(o))`
    means applied; `Err` means the update failed.

  Every in-tree target is built by cloning its active network, so the `Err`
  paths are unreachable in practice and the healthy-path behaviour is unchanged.
  `act()` and the on-policy PPO/PPG agents stay panic-based (residual under
  #317).

  *Migration.* Callers of `learn_step` add `?` — the training loops already
  return the agent error type, so they need only the `?`. Direct callers that
  cannot propagate double-unwrap: `agent.learn_step(rng).expect("no polyak
  error")` yields the `Option<LearnOutcome>` you handled before. `soft_update`
  and `polyak_update` implementors/callers likewise propagate or unwrap the
  `Result`. No persisted data or on-disk format is affected.

- **`DqnMetrics::value_loss` removed — it was an exact mirror of `policy_loss`**
  (resolves #415). DQN optimizes a single TD loss; unlike the actor-critic
  algorithms there is no separate policy/value pair to report. The field was
  populated with `last_loss`, the same value already assigned to `policy_loss`
  on the line above it, and its own doc-comment described it as a "mirror ...
  kept for parity with actor-critic algorithms". Dashboards consuming
  `DqnMetrics` therefore plotted one curve twice under two names.

  `QrDqnMetrics` never carried the field, so this removal brings the two
  Q-learning metric structs into agreement rather than splitting them.

  *Migration.* Read `policy_loss` instead — it holds the TD loss and always did.
  Delete any `value_loss:` initializer from struct literals; those call sites
  fail to compile. No persisted data or on-disk format is affected.

- **`PpoTrainingConfig::max_grad_norm` removed — it was dead state advertising a
  feature the crate does not have** (resolves #183). The field defaulted to
  `0.5`, was validated as positive, and had a public builder setter, but nothing
  in the workspace ever read it: `PpoAgent::update` and `PpgAgent` build their
  optimizers from `clip_grad` alone. A user reading `max_grad_norm: 0.5` in the
  default config reasonably concluded gradient clipping was on. It never was —
  `clip_grad` is the only functional knob and it defaults to `None`, so **stock
  PPO and PPG perform no gradient clipping whatsoever**.

  PPG inherited the defect verbatim through `PpgConfig::ppo`, and the deletion
  propagates to it automatically.

  Setting `clip_grad` is *not* an equivalent substitute for what the field
  claimed. Burn's `GradientClipping::Norm` rescales **each parameter tensor
  independently** (`burn-optim`'s `clip_by_norm` takes the L2 norm of one
  tensor; `SimpleOptimizerMapper` applies it per-parameter), whereas Huang et
  al. detail #10 clips the **global** norm across the whole flattened parameter
  vector. The per-tensor form neither bounds the global norm nor preserves the
  gradient's direction, so wiring the old field into the optimizer would have
  been a different algorithm wearing the documented name. True global-norm
  clipping needs a reduction over `GradientsParams` before `step_with` and is
  tracked separately in #328.

  *Migration.* Delete any `.max_grad_norm(..)` builder call or struct-literal
  field — the call sites fail to compile, which is the point, since they were
  silently no-ops. To opt into per-tensor clipping, set `clip_grad`, but do not
  record it as detail #10. No persisted data is affected.

  Four doc sites that asserted the missing behavior were corrected: the crate
  README's defaults table (which also miscited the detail as #11), both
  `max_grad_norm` and `clip_grad` doc-comments in `ppo_config.rs`, and the
  `ppo/README.md` implementation-details table, where #10 moves from
  "Implemented" to the documented-gaps list. The tests missed this because no
  test asserted that a configured clip actually changes a gradient — the field
  was only ever exercised through its own validator.

- **GAE read episode done-ness one step late, mis-timing the bootstrap cut for
  *every* PPO/PPG run** (resolves #170, part 1). `RolloutBuffer::push_step`
  stores `obs[t]` alongside the status of the transition *out of* `obs[t]`, so
  `terminated[t]` means "transition `t` ended the episode" — which is exactly
  what decides whether `values[t + 1]` belongs to the same episode.
  `compute_gae` instead consulted `terminated[t + 1] || truncated[t + 1]`, while
  its own final-step branch used `last_done` on the *correct* `[t]` convention.
  Two conventions in one loop; only `[t]` is right. Every episode boundary
  zeroed the bootstrap one step early and the true terminal step kept a
  bootstrap it should not have had.

  This is **not** confined to time-limited environments — it mis-weights
  genuinely *terminated* episodes too, so it affects every PPO and PPG user.

  `compute_gae` and `RolloutBuffer::finish` **lose their `last_done`
  parameter**. Once each step's status is read at `[t]`, the final step's
  done-ness is already recorded in the buffer; the parameter existed only to
  paper over `[t + 1]` running off the end, and was the precise site where the
  two conventions collided. `RolloutBuffer::last_step_ended()` replaces it.

  *Migration.* Drop the `last_done` argument from any `compute_gae` or
  `finish` call. **All seeded PPO/PPG results change — re-measure baselines
  rather than re-fitting thresholds to them.**

  The existing `gae_handles_terminated_mid_rollout` test asserted the wrong
  values and its comment recorded the author reasoning toward them ("Wait — the
  convention is…"), which is why the defect survived review; it has been
  rewritten from a fresh hand-computed expectation rather than adjusted.

- **Truncated steps now bootstrap `V(s_continuation)` instead of being treated
  as terminations** (ADR 0048, resolves #170, part 2). Per Pardo et al.,
  "Time Limits in Reinforcement Learning" (ICML 2018) Eq. 6, a time-limit
  cutoff ends the *trajectory*, not the *task*: the GAE delta must bootstrap
  from the value of the state the episode was cut at, while the $\lambda$-recursion is
  still cut at the boundary. These are two distinct masks, and the single
  `next_nonterminal` term could not express both — which is why the previous
  code could not be fixed by reworking the existing flags alone.

  This is a **deliberate divergence from CleanRL's default PPO**, which ORs
  `terminations` and `truncations` before the recursion; `rlevo` now follows
  Stable-Baselines3 and the source literature instead. Results on
  `TimeLimit`-wrapped environments are no longer directly comparable to
  CleanRL's. The prior behaviour was a documented, accepted tradeoff rather
  than an oversight — ADR 0048 records the reversal and its justification.

  `RolloutBuffer` replaces `truncated: Vec<bool>` with
  `truncation_value: Vec<Option<f32>>`, so "is truncated" and "has a bootstrap
  value" cannot disagree by construction — a parallel `Vec<f32>` would make an
  unset `0.0` indistinguishable from a legitimate zero bootstrap, reproducing
  the very bug being fixed. `push_step` correspondingly takes a new
  `StepEnd { Running, Terminated, Truncated { bootstrap_value } }` rather than a
  `(EpisodeStatus, Option<f32>)` pair, which would still admit `Truncated` with
  no value. `compute_gae`'s `truncated: &[bool]` becomes
  `truncation_value: &[Option<f32>]`.

  *Migration.* `PpoAgent::record_step` and `PpgAgent::record_step` gain a new
  `next_obs: &O` parameter, inserted before the trailing `status`. Pass the
  observation from the snapshot the
  environment just returned — **not** the observation from a subsequent
  `reset()`. The agent computes the continuation value itself, and only when
  the status is `Truncated`, so a hand-written loop cannot forget to: it never
  computes a value at all. Cost is one extra value forward per truncation and
  none per ordinary step.

- **`ExperienceTuple.is_done` renamed to `terminated`** (resolves #170, part 4).
  The field is the Bellman bootstrap mask, so it may only ever hold
  `Snapshot::is_terminated` — but it was named after `is_done`, and its one
  caller obligingly passed `is_done()`. Parts 1–3 corrected the semantics and
  the rustdoc; leaving the name behind would have left the module `CLAUDE.md`
  cites as *the* RL replay buffer telling the next reader two different things
  at once, with the name winning at the call site every time. A bootstrap mask
  that says "done" collects truncations, and every Q-value learned through it is
  biased toward the pessimistic assumption that time running out is the same as
  the task ending.

  `PrioritizedExperienceReplay::add` and `History::add` rename their
  corresponding `is_done` parameter to `terminated`, and `TrainingBatch.dones`
  becomes `TrainingBatch.terminated` — the sampled tensor is the same mask one
  hop downstream, and a bundle whose field still said "done" would hand the
  learning algorithms back the misreading the rest of this entry removes.

  *Migration.* Rename both fields in any `ExperienceTuple` or `TrainingBatch`
  struct literal or field read, and — this is the part that changes results,
  not just compilation — pass
  `snapshot.is_terminated()` rather than `snapshot.is_done()` at every `add`
  call site. The parameters are positional `bool`s, so a call site left
  unexamined still compiles and still trains, just wrongly.

  **No production agent used PER**, so the blast radius was latent rather than
  live: each of the six off-policy agents carries its own private `Transition` +
  `VecDeque`, all six corrected in part 3. The only caller was an integration
  test asserting batch tensor shapes, which never read the flag back. This is a
  trap disarmed before anyone wired PER into an agent, not a bug that was
  corrupting shipped training runs.

- **`TanhGaussianPolicyHeadConfig` gains required `log_std_min` / `log_std_max`
  fields** (resolves #173, ADR 0049). The bounds live on the policy-head config
  — the one actually consumed to build the head — rather than on
  `PpoTrainingConfig`, following the convention #185 names for SAC. The struct
  has no `Default` and every construction site uses a full struct literal, so
  there is no partial migration.

  *Migration.* Add the bounds to every `TanhGaussianPolicyHeadConfig` literal.
  (Later in this same release, #386 collapsed the two fields into a single
  `log_std: Bounds` — write `log_std: Bounds::new(-20.0, 2.0)`.) `validate()` now rejects an inverted
  interval, a `log_std_min` below `-35`, a span of `40` or more, and a
  `log_std_init` outside the bounds — all four are construction-time errors,
  not silent coercions. The floor and the span guard **different** failures and
  neither implies the other: the span bounds the ratio $\sigma_{old}/\sigma_{new}$, while the
  floor bounds $\sigma$ itself, so `(-120, -100)` — ordered, spanning only `20` — is
  rejected because `exp(-110)` is exactly `0.0` in f32. `-35` is derived from
  $\lvert z - \mu\rvert/\sigma \leq \sqrt{\text{f32::MAX}}$; it sits six orders of magnitude below the
  default `-20` and constrains no usable configuration. Note the two numerical
  checks jointly imply `log_std_max < 5`. **Persisted
  records still load**: the bounds are plain `f32` constants on the head, not
  `Param`s, so no saved weights are invalidated. Seeded results are unchanged
  at the default bounds, which never bind on a healthy run (verified: the
  Pendulum end-to-end run passes unchanged at avg $-$1167.78).

- **`SacTrainingConfig::log_std_min` / `log_std_max` removed — they were dead
  state that silently did nothing** (resolves #185). Both fields were public,
  defaulted to CleanRL's `-5.0` / `2.0`, were ordering-validated against each
  other, and had public builder setters — but **no runtime path ever read
  them**. `SacAgent`, `sac/train.rs`, and `SacModel` never touch them; the only
  reads were `validate()` and the config's own tests. A user who called
  `.log_std_min(-10.0)` got a config that accepted the value, reported it back
  on the struct, and trained with the bounds entirely unchanged.

  The clamp that actually runs has always come from
  `SquashedGaussianPolicyHeadConfig` (`sac_policy.rs`), which carries its own
  copy of the same two names — and that copy is untouched here. The duplication
  was the defect; the head is the surviving owner, matching the convention ADR
  0049 established for PPO's `TanhGaussianPolicyHeadConfig`. There was no seam
  to wire the training-config fields through in the first place:
  `SacAgent::new` takes an already-built `actor`, so the head's bounds are
  fixed before the training config is ever consulted.

  *Migration.* Set the bounds on the `SquashedGaussianPolicyHeadConfig` you use
  to build the actor passed to `SacAgent::new`, and drop any
  `.log_std_min(..)` / `.log_std_max(..)` calls on
  `SacTrainingConfigBuilder`. Because the removed setters never had an effect,
  this changes no training behaviour — code that compiled and trained before
  trains identically after. `SacTrainingConfig::validate()` no longer emits a
  `log_std_max` ordering error. `SquashedGaussianPolicyHeadConfig` carries the
  equivalent check — after #386 below, an inverted range is unrepresentable
  (`Bounds`) and a zero-width one is rejected (`config::distinct`), which
  together match the removed strict-`<` check exactly. When #185 landed that
  check was only reached if a caller
  invoked `.validate()` on the head config explicitly — neither `init()` nor
  `SacAgent::new` did. **That gap is closed later in this same release** by
  #386, which replaced `init()` with a validating `try_init()`; see the entry
  below. **Persisted configs are unaffected**: `SacTrainingConfig` derives only
  `Clone, Debug` and has no serde impl, so nothing on disk encodes these
  fields.

- **`PpoTrainingConfig::action_log_std_init` / `action_scale` removed — the same
  write-only defect, one algorithm over** (resolves #385). Both fields were
  public, defaulted (`0.0` / `1.0`), had public builder setters, and
  `action_scale` was even positivity-validated — but **no runtime path ever read
  them**. `PpoAgent`, `PpgAgent`, `ppo/train.rs`, and every policy head left
  them untouched; the only reads were `validate()` and the config's own
  round-trip test. Calling `.action_scale(2.0)` returned a config that accepted
  and reported the value while the actions reaching the env were scaled by
  whatever the *head* said. `PpgConfig` embeds `PpoTrainingConfig` verbatim, so
  it inherited both dead fields and is fixed by the same removal.

  The values that actually run have always come from
  `TanhGaussianPolicyHeadConfig` (`ppo/policies/gaussian.rs`), which carries its
  own `log_std_init` and `action_scale` — and that copy is untouched here. The
  duplication was the defect; the head is the surviving owner, which is what ADR
  0049 already established for PPO's $\log \sigma$ bounds. As with SAC, removal rather
  than delegation is the only viable fix: `PpoAgent::new` and `PpgAgent::new`
  both take an already-built `policy`, so the head's scale is fixed before the
  training config is ever consulted — there is no seam to wire through.

  *Migration.* Set `log_std_init` and `action_scale` on the
  `TanhGaussianPolicyHeadConfig` you use to build the policy passed to
  `PpoAgent::new` / `PpgAgent::new`, and drop any `.action_log_std_init(..)` /
  `.action_scale(..)` calls on `PpoTrainingConfigBuilder`. Because the removed
  setters never had an effect, this changes no training behaviour — code that
  compiled and trained before trains identically after.
  `PpoTrainingConfig::validate()` no longer emits an `action_scale` error; the
  head config carries the equivalent check. **The trap this closes is worth
  naming**: both in-repo call sites (`crates/rlevo/tests/ppo_integration.rs`,
  `crates/rlevo/benches/pendulum_rl.rs`) set the identical value on *both* the
  dead builder and the live head literal, so they were correct by accident. A
  maintainer retuning the Pendulum torque limit through the prominent, fluently
  named builder alone would have silently no-op'd while the head kept the old
  scale. **Persisted configs are unaffected**: `PpoTrainingConfig` derives only
  `Clone, Debug` and has no serde impl, so nothing on disk encodes these fields.

- **Policy-head configs now validate on the construction path: `init()` is
  replaced by `try_init()`, and the Gaussian heads' `log_std_min` /
  `log_std_max` pair becomes a single `log_std: Bounds`** (resolves #386,
  ADR 0026, ADR 0027, ADR 0049).

  **The defect.** All four policy-head configs implemented `Validate`, and the
  checks were correct — but **no production path ever called them**. `init()`
  did not validate, and the agent constructors validate only the *training*
  config, so every call to `validate()` on a head config in the entire
  workspace sat inside a `#[cfg(test)]` module. The bounds that feed the live
  $\log \sigma$ clamp were therefore unenforced: `validate()` was, in effect,
  documentation that happened to compile. #185 and #385 above removed the dead
  *duplicates* of these fields; this entry closes the gap on the *surviving*
  copy, the one that actually feeds the clamp.

  **The failure was backend-divergent**, which is why it merits a breaking
  change rather than a doc note. Building a head with inverted bounds
  (`log_std_min: 5.0, log_std_max: -5.0`) reaches `Tensor::clamp`, and the two
  backends disagree about what that means. On the actor path (`Autodiff<Flex>`)
  the default `float_clamp` is `clamp_min(clamp_max(x, max), min)`, which with
  an inverted range pins **every** $\log \sigma$ to the constant `log_std_min` — a
  deterministic, gradient-dead collapse with no NaN, no panic, and no signal.
  On the target/critic path (raw `Flex`) `float_clamp` delegates to
  `core::f32::clamp`, which asserts `min <= max` and **panics**. Same config,
  same op: silent corruption on one backend, a crash on the other.

  *Migration, part 1 — `init` → `try_init`.* Every head config's `init()` is
  **removed** and replaced by
  `try_init<B>(&device) -> Result<Head<B>, ConfigError>`, whose first statement
  is `self.validate()?`. `init()` is not kept alongside it: an unvalidated
  constructor would simply reinstate the bypass. Applies uniformly to all four
  heads — `SquashedGaussianPolicyHeadConfig`, `TanhGaussianPolicyHeadConfig`,
  and both `CategoricalPolicyHeadConfig`s. The categorical heads have no
  `log_std`, but they share the *structural* bypass: `LinearConfig::new(0,
  hidden)` builds a zero-width layer without complaint, so a zero `obs_dim`
  produced a silently degenerate head. A "Gaussian heads validate, categorical
  ones don't" carve-out is a convention nobody retains. Replace
  `cfg.init::<B>(&device)` with `cfg.try_init::<B>(&device)?` where a `Result`
  is available, or `.expect("valid head config")` in benches, examples, and
  other non-`Result` contexts. The `try_` prefix is deliberate: Burn's own
  `*Config::init` methods are all infallible, and this crate does not
  contradict that idiom under its own name.

  *Migration, part 2 — `log_std: Bounds`.* On the two Gaussian head configs the
  `log_std_min: f32` / `log_std_max: f32` **pair is replaced by a single
  `log_std: rlevo_core::bounds::Bounds`** field. Write
  `log_std: Bounds::new(-20.0, 2.0)` (PPO) or `Bounds::new(-5.0, 2.0)` (SAC)
  in place of the two scalars. `Bounds` exists precisely because `f32::clamp`
  panics when `min > max`, so this makes the inverted case **unrepresentable**
  rather than merely rejected — the invariant travels with the value instead of
  being re-checked at each boundary (ADR 0027).

  **`Bounds` does not replace `validate()`.** It subsumes exactly one check —
  ordering — which is why `config::ordered` is gone from both Gaussian
  `validate()` impls. It subsumes only *half* of it: `config::ordered` was
  strict (`lo < hi`) and so also rejected a zero-width range, whereas
  `Bounds::try_new` deliberately permits `lo == hi`. **Both** Gaussian head
  configs therefore carry an explicit
  `config::nondegenerate_bounds(C, "log_std", self.log_std)` check (the named
  helper introduced in the `rlevo-core` section above) to preserve the old
  semantics; a degenerate range reports `field: "log_std"` with
  `ConstraintKind::DegenerateInterval`. The
  consequence differs by algorithm — on PPO a zero-width range freezes the
  shared `log_std` parameter and its gradient from step 0 with no path back,
  while on SAC it pins the per-observation $\sigma$ to a constant and flattens the
  entropy term the temperature is tuned against — but in both cases it is a
  silent collapse, not a usable setting.

  Every other invariant remains and is now, for the first
  time, actually reached: ADR 0049's absolute floor (`log_std_min >= -35`) and
  span (`log_std_max - log_std_min < 40`, now expressed via `Bounds::span()`),
  the `log_std_init`-within-bounds range check, `action_scale > 0`, and the
  non-zero dimension checks. The floor and span are *not* expressible as an
  ordering: ADR 0049's own counterexample `(-120, -100)` is a perfectly
  well-ordered range that still reaches `NaN`, because `exp(-110)` is exactly
  `0.0` in f32.

  Two `ConfigError::field` values change on `TanhGaussianPolicyHeadConfig`: the
  floor and span violations now report `"log_std"` rather than `"log_std_min"`
  / `"log_std_max"`, since there is one field where there were two.

  **Behaviour is unchanged for every valid configuration.** No construction
  site in the repo used inverted bounds, so nothing that trained before trains
  differently now — the change converts a reachable-but-unreached check into an
  enforced one. **Persisted records still load**: the bounds remain plain `f32`
  constants on the built head (the clamp site takes two scalars, and keeping
  them as `f32` leaves `#[derive(Module)]`'s plain-data classification and the
  module record untouched), so no saved weights are invalidated.

- **The `memory` module — `PrioritizedExperienceReplay`, its builder, and
  `TrainingBatch` — is removed outright, with no deprecation shim** (ADR 0050,
  resolves #188). The docs advertised the module as the sanctioned
  replay-integration path, but nothing in the workspace constructed it beyond
  one shape-assertion test, and it carried four independent defects: no
  `update_priorities`, so priorities were insert-time constants never fed back
  from TD error — alpha-weighted sampling over static values, not PER; an
  internal `rand::rng()` no seed could reach; a one-hot `Float` action tensor
  that cannot express DQN's `Int` gather index; and without-replacement
  sampling where every agent draws with replacement. A `#[deprecated]` shim
  would assert "this works, prefer the new thing" — it did not work. The gap
  survived because the only usage example was an ```` ```ignore ```` doctest
  that nothing ever compiled; its replacement on `PrioritizedReplaySettings`
  is a real, running doctest.

  *Migration.* The `replay` module is the integration path: `UniformReplay`
  is what every agent already does by default, and prioritization is enabled
  per agent via the DQN/C51/QR-DQN config builders'
  `prioritized_replay(PrioritizedReplaySettings)`. `crate::memory::ReplayBufferError`
  is gone with the module — import it from `crate::replay` instead. No
  persisted data is affected; the removed types never serialized anything.

- **`buffer_capacity` is renamed `replay_buffer_capacity` on the DDPG, TD3,
  and SAC configs and their builder setters** (ADR 0050). The discrete three
  already spelled the same knob `replay_buffer_capacity`; six agents feeding
  one replay seam should not name it two ways. *Migration.* Rename the field
  or setter call — capacity semantics are unchanged.

- **`categorical_cross_entropy` and `quantile_huber_loss` are renamed
  `categorical_cross_entropy_per_sample` and `quantile_huber_loss_per_sample`
  and return the unreduced `[batch]` loss** (ADR 0050). Callers reduce with
  `.mean()` — or with an importance-weighted mean, which is the point: a
  per-sample loss is what an IS weight can scale. The rename is load-bearing,
  not cosmetic. The signature is `Tensor<B, 1>` before and after, so a stale
  caller would compile clean and silently backpropagate a different gradient;
  the new name turns that into a compile error. *Migration.* Append `.mean()`
  to restore the previous value bit-for-bit.

**Added**

- **`dropped_transitions()` on all six off-policy agents** (ADR 0065, part of
  the #352 fix above). Returns how many transitions `remember` discarded for
  carrying a non-finite reward. Public rather than test-only because
  `remember` is public API driven directly from outside the crate (the
  cross-crate integration tests and the benches all call it), so a caller
  hand-driving the agent would otherwise have data silently dropped with no
  programmatic way to detect it. A non-zero count means those environment
  steps never entered the buffer.

- **A replay-strategy seam — `replay::ReplayStrategy<T>` — with uniform and
  prioritized implementations, and opt-in prioritized replay for the
  value-based agents** (ADR 0050, ADR 0051, resolves #188). `UniformReplay`
  absorbs the six agents' hand-rolled `VecDeque` buffers bit-identically —
  the guarantee is a pinned contract test asserting the sampler leaves the
  RNG in the same state as the verbatim pre-seam expression, so seeded
  baselines did not move. `PrioritizedReplay` is a paper-faithful rebuild of
  Schaul et al. 2016's proportional variant: sum-tree storage, stratified
  one-draw-per-equal-mass-segment sampling (not k i.i.d. draws — the paper
  presents the balancing as deliberate variance reduction), running-max
  insert priority, IS weights max-normalized over the sampled minibatch, and
  `Priority`/`ImportanceExponent` newtypes that make the old
  NaN-into-`powf` path unrepresentable.

  Enable it per agent with the DQN/C51/QR-DQN builders'
  `.prioritized_replay(PrioritizedReplaySettings::default())` — defaults
  `priority_exponent 0.6`, $\beta$ annealing `0.4 → 1.0` (Schaul Table 3,
  proportional). Two fidelity notes are encoded in code and rustdoc rather
  than left to convention: C51 prioritizes by the **KL divergence** — what
  the algorithm minimizes, per Rainbow — not by its cross-entropy loss (they
  differ by the target entropy, which is theta-constant but varies per
  sample, so it changes replay ranking; a test pins a case where CE and KL
  rank two transitions in opposite order). QR-DQN's quantile-Huber priority
  is an **uncited extrapolation** of Rainbow's principle — Dabney et al.
  explicitly evaluated QR-DQN without prioritization — and its rustdoc says
  so instead of inventing a citation. DDPG/TD3/SAC deliberately keep uniform
  replay: Panahi et al. (RLJ 2024) find no prioritized variant consistently
  beats uniform in control, and Saglam et al. (JAIR 2022) give the
  actor-gradient mechanism, so prioritization there would be a fidelity
  defect, not a feature.

- **`algorithms::c51::projection::atom_spacing`** — the single source of truth
  for the atom spacing $\Delta z = (v_{max} - v_{min})/(N - 1)$ (Bellemare et al. 2017,
  §4.1). `C51TrainingConfig::delta_z()` now delegates to it, so the support
  tensor built in `C51Agent` and the index scale used by the projection can no
  longer drift apart. Exposed as a free function taking scalars rather than a
  `C51TrainingConfig` method, so a future Rainbow agent can call
  `project_distribution` without depending on C51's config type.

**Changed**

- **`C51TrainingConfig::delta_z()` returns `f32::NAN` for `num_atoms < 2`,
  where it previously returned $\pm\infty$.** The old body divided by
  `num_atoms.saturating_sub(1)`, i.e. by zero. Both values are degenerate and
  the builder's `validate()` rejects `num_atoms < 2` before either can be
  observed, but `NaN` propagates visibly through downstream arithmetic whereas
  `inf` silently yields a `b` coordinate of `0`. Reachable only by constructing
  the config through a struct literal, which bypasses `validate()` — the
  general problem tracked as #326. The signature and `#[must_use]` are
  unchanged.

- **`target_update_frequency` default tuning — superseded within this same
  release.** An interim change here raised the DQN/C51/QR-DQN default from
  `100` to `10_000`, on the reasoning that it should match Stable-Baselines3's
  `target_update_interval` (measured in environment steps, $\approx$$4\times$ more frequent
  than Nature DQN's `C = 10,000` parameter-update figure once `train_frequency:
  4` is accounted for). That field no longer exists: the ADR 0058/0059
  `tau`/`target_update_frequency` → `TargetUpdate` unification (above)
  replaces it and the shipped default for DQN/C51/QR-DQN is
  `TargetUpdate::polyak(0.005, 1)` — bit-identical to the *pre-this-cycle*
  Polyak behavior, not the `10_000`-step hard-sync value this entry describes.
  See that entry for the actual migration. The default-*value* question
  (Atari- vs classic-control-scaled cadence) remains open, tracked by #337.

- **`polyak_update` now keeps every soft update on-device instead of
  round-tripping each parameter through host memory** (resolves #322). The
  collector materialised every active parameter with `param.val().to_data()` — a
  blocking device→host readback — and the mapper rebuilt each one with
  `Tensor::from_data(.., &device)`, an upload straight back to the same device.
  Both networks always share one backend and device, so the entire host
  round-trip was gratuitous. It now stores the rank-erased on-device
  `TensorPrimitive<B>` handle (`into_primitive`) and rewraps it with
  `from_primitive`, so the value never leaves the device. Every off-policy agent
  that maintains a target network (DQN, C51, QR-DQN, DDPG, TD3, SAC) soft-updates
  on its configured cadence, so this fired on essentially every training step —
  twice per step for the twin-critic agents (SAC, TD3). The update is
  numerically identical (the blend arithmetic is unchanged). The mechanism is the
  removal of a per-parameter host round trip — a blocking device→host readback and
  matching upload — on every soft update; on any future accelerator backend it also
  removes a per-parameter GPU sync stall. A standalone benchmark on the `Flex` CPU
  backend measured ~1.4–$1.9\times$ on the soft-update step (see issue #322). The public
  signature and `PolyakError` are unchanged.

**Fixed**

- **A non-finite observation entered the replay buffer and was fed to the
  network, and on the CPU backend nothing downstream could ever detect it**
  (ADR 0067, resolves #1043). ADR 0065 closed reward finiteness at `remember`;
  the observations passing through the same call, in the same struct literal,
  were still unvalidated across all six off-policy agents. `remember` now drops
  and counts a transition whose `obs` or `next_obs` is non-finite, exposing
  `dropped_observations()`, and the action-selection path reports and counts
  through `degenerate_action_selections()` without substituting an action.

  The reason existing tests could not have caught this is the whole point of
  the fix. The issue predicted a NaN observation would produce a NaN action.
  Measured, that only happens on wgpu/Metal. On `flex` — the backend CI runs —
  `relu` *rescues* NaN to `0.0`, so a fully non-finite observation yields a
  finite, in-bounds, `is_valid() == true` action from a bias-only Q row; the
  one-NaN and all-NaN rows come out bit-identical, because the first ReLU
  erased the observation entirely. There is no NaN left anywhere downstream,
  so ADR 0056's `FiniteLossGuard` cannot fire, a Q-value check cannot fire, and
  an action check cannot fire. Only a check on the observation itself, before
  it becomes a tensor, can observe this at all. For discrete agents there is a
  second silent path: `argmax` over a *partly* NaN row returns the index of the
  first NaN rather than the finite maximum on flex, while wgpu returns the
  correct index — so the same input is silently wrong on CPU and correct on GPU.

  The guard runs at `remember` and not at batch staging. Issue #1043 assumed
  the check could ride the existing `write_host_row` traversal at near-zero
  cost; benchmarking refuted that, because `remember` stores the typed
  observation and never flattens, so there is no traversal there to ride.

  `act` deliberately does **not** substitute a fallback action. A plausible
  in-domain substitute is the same failure this entry describes — a
  legal-looking action that makes a broken run appear healthy — so the guard's
  value there is attribution, not correction.
- **The C51 projection produced a clean, plausible, and wrong target
  distribution on a GPU backend where the host backend failed loudly, because
  `Tensor::clamp`'s NaN behaviour differs between them** (ADR 0066, resolves
  #1044). `burn-flex` clamps with `f32::clamp` and propagates a NaN;
  `burn-cubecl`/wgpu lowers to the WGSL `clamp` builtin, which on Metal
  *rescues* a NaN to the lower bound. Neither behaviour is documented —
  `Ordered::clamp` says nothing about NaN — and `project_distribution` was
  relying on the host one. Measured on an Apple M2 Pro: a NaN reward yields a
  row of `[NaN, 0, …]` summing to `NaN` on Flex, which ADR 0056's
  `FiniteLossGuard` catches, but `[1.0, 0, …]` summing to **exactly 1.0** on
  Metal — a well-formed probability vector asserting certainty of the worst
  representable return, containing no NaN for any guard to fire on. Both
  clamps now go through a shared `clamp_preserving_nan`, so the failure is
  loud on every backend.

  The issue's own hypothesis was **refuted**, and the refutation is the
  interesting part. It predicted that a NaN index would reach `scatter` and
  panic on GPU. It does not — the clamps hold on both backends. But once the
  NaN is *preserved* through them, it does: on Metal `NaN.floor().int()` is
  `i32::MIN`, not the host's saturating `0`. So the fix creates the very
  out-of-range index the issue feared, and the derived `Int` indices are now
  clamped to `[0, num_atoms-1]` as well — the two halves are only correct
  together. That guard matters more than a panic would suggest: `burn-cubecl`'s
  scatter kernel is `launch_unchecked` and `cubecl-wgpu` sets
  `bounds_checks: false`, so an out-of-range index does not panic on wgpu, it
  writes into whatever tensor occupies that address. Deleting just the index
  clamp was measured to do exactly that.

  Nothing caught this because nothing could: every CI workflow is
  `ubuntu-latest` with no GPU, and the workspace's only cross-backend test is
  `#[ignore]`d for that reason. The obvious postcondition would not have
  helped either — the corrupted row sums to exactly 1.0, so a row-sum check
  passes it. The new tests assert *finiteness*, not sums, and the added
  cross-backend parity test is likewise `#[ignore]`d: regression protection
  for this class is a manual GPU run, not CI.

  Exposure is narrow and was already narrowing: ADR 0065's `FiniteRewardGuard`
  closed the reward ingress at `remember`, and `tz` is structurally derived
  only from the reward, terminal mask, and fixed support — never from network
  output — so a NaN *observation* cannot reach it. What remains is a direct
  `Transition` push bypassing `remember`, a future offline-RL loader, and
  direct callers of the `pub fn` such as the bench. ADR 0066 also corrects the
  record in ADR 0065 §Context and ADR 0056 §Out-of-scope, both of which assert
  the host clamp's NaN semantics as universal fact; both ADRs are immutable, so
  the correction lives in 0066.

- **A non-finite reward from the environment was stored in the replay buffer
  unchecked, where it silently cost every future minibatch that resampled it —
  it is now dropped at ingestion, counted, and warned on an escalating
  schedule** (ADR 0065, resolves #352). All six off-policy agents' `remember`
  pushed the caller's `f32` straight into the buffer with no finiteness
  contract anywhere between the environment and the Bellman target. The
  defect's *shape* is not what the issue reported: ADR 0056's `FiniteLossGuard`
  already stops a NaN reward from reaching `backward()`, so weights and the
  target network are **not** corrupted. What remained is quieter and lasts
  longer — the poisoned transition sits in the FIFO buffer until capacity
  eviction, and every minibatch that resamples it produces a non-finite loss
  whose update 0056 skips. Because that guard's `warn!` is a one-shot latch,
  only the *first* such skip is ever logged, so the run bleeds training steps
  while reporting nothing, and the reward that caused it is never surfaced at
  all.

  Nothing caught this because no test has ever asserted anything about replay
  buffer *contents*. The cross-crate suite asserts `*_produces_finite_rewards`
  — the *environment's* output, which is the input side of this very boundary —
  and the reproducibility tests assert same-seed self-consistency, which a
  deterministic NaN satisfies perfectly.

  The issue named four agents; there are **six**. C51 (`c51_agent.rs`) and
  QR-DQN (`qrdqn_agent.rs`) were added later by copying an unguarded
  `remember` and had the identical hole, which is why the guard is one shared
  `FiniteRewardGuard` with a test in each of the six files rather than six
  inline checks. A non-finite reward's transition is not pushed; the drop
  fires on **every** occurrence and is never latched, while the warning
  escalates at 1, 10, 100, … drops carrying the running total — a dropped
  transition is unbounded data loss, so unlike 0056's self-limiting skip the
  operator needs the magnitude, not just the fact.

  Deliberately unchanged, so they are not later "fixed": `remember`'s
  signature (fallibility is #317's), `ScalarReward::new` (a core check cannot
  close the hole — `Reward` is a trait and an environment may ship a type that
  never touches `ScalarReward`), and the episode-return accumulator, which
  still adds the NaN because an episode return is the primary scientific
  measurement and omitting a step from it would report a return the agent
  never earned.

- **PPO's `log_std` clamp warning latched once per *head*, so a second bound
  crossing on another action dimension was silent — it now latches once per
  *bound*, and a ceiling-pinned dimension is finally visible in the metrics**
  (resolves #347). ADR 0049 §4 shipped telemetry alongside the clamp precisely
  because the clamp trades a loud failure (`NaN`) for a quiet one (a
  state-independent `log_std` pinned at a bound, its gradient permanently zeroed,
  with no path back). Three independent defects each partly reinstated that quiet
  failure. Verified by execution with a counting `tracing::Subscriber`, not by
  reading the source.

  The `swap` on a single `Arc<AtomicBool>` meant the latch was spent by whichever
  dimension crossed whichever bound first. A 2-dim head driven through four
  crossings — dim0 below the floor, dim1 above the ceiling, dim1 above again,
  then both bounds at once — emitted **exactly one** warning; the other three were
  silent. Second, and not what the issue reported: the `if below { … } else { … }`
  arm meant that even on a *fresh* latch, a call violating both bounds at once
  named only the floor. A $\sigma$ of $\exp(9) \approx 8103$ was dropped from the very first
  warning, so the defect never needed a prior crossing to lose information.
  Third, `min_log_std` is a *minimum* and is therefore structurally blind to
  ceiling drift: while dim1 sat pinned at `log_std_max`, the metric reported a
  healthy-looking `0.0`. Both telemetry channels were blind to the same
  dimension simultaneously — which is exactly the state ADR 0049 argues must not
  be reachable.

  The latch is now a two-field `ClampWarnLatch { below, above }`, one `swap` per
  bound, so the floor and the ceiling warn independently and each still warns at
  most once. Per-`(dim, bound)` latching — what the issue proposed — was
  rejected: the clamp's zeroed gradient is a one-way door per dimension, so a
  floor-pinned dim can never later reach the ceiling and half those latches are
  unreachable by construction; worse, a 17-DoF head collapsing across all dims
  would emit 17 copies of a six-line warning, and log volume that large is itself
  a signal-loss mechanism. The offending dimension indices are emitted as a
  structured `dims` field on the single per-bound event instead, which is
  strictly more information at none of the cost. The two messages are now
  distinct prose — $\sigma$ collapsing and $\sigma$ diverging are different pathologies with
  different remedies — and the floor message no longer asserts that the whole run
  is dead, which overclaimed for any head with more than one action dimension.

  `PpoUpdateStats` gains `max_log_std` (see Breaking changes) and `PpoPolicy` a
  defaulted `max_log_std()`; the value costs no extra device→host traffic,
  because the existing read already computed the maximum and discarded it.

  **Why no existing test caught any of this**, and it is two failures, not one.
  Every `log_std` telemetry test drove a single dimension, or drove several to
  the *same* bound — none drove two dimensions to *different* bounds, which is
  the only configuration in which any of the three defects is observable. More
  importantly, the tests asserted on a `#[cfg(test)]` accessor for the latch
  *flag*, never on the emitted event, and two opaque booleans cannot distinguish
  two atomics from one atomic exposed under two names. A merged latch therefore
  survived the obvious regression test. The tests now install a hand-rolled
  `tracing::Subscriber` and assert on the events themselves — their count, their
  `bound`, and the `dims` payload — which needs no new dependency, since
  `tracing` is already a direct one. Each was confirmed to fail against a
  deliberately reverted implementation rather than assumed to cover it.

- **PPO and PPG training loops now emit `min_log_std` / `max_log_std` in their
  periodic progress events** (found while fixing #347). ADR 0049 §4 named two
  telemetry channels, a one-shot warning and a per-update metric, the metric's
  stated purpose being to make drift visible *before* the bound pins. The metric
  was written to `PpoUpdateStats` on every update and then read by nothing:
  `emit_progress` enumerated eighteen fields in each of the two loops and omitted
  this one. So the second channel existed on the struct but was unreachable to
  anyone who did not call `agent.update()` by hand and inspect the return value —
  the drift-warning half of ADR 0049 §4 was, as shipped, not delivered.

- **QR-DQN's Huber threshold $\kappa$ is now required to be finite and strictly
  positive, closing two NaN paths that `validate()` waved through** (resolves
  #345). `QrDqnTrainingConfig::validate` checked $\kappa$ with
  `config::in_range("kappa", 0.0, f64::INFINITY, …)`, and `config::in_range` is
  inclusive at *both* ends — so the one value that must never reach the loss was
  the one the check explicitly admitted. $\kappa$ is the divisor of Dabney et al.
  (2018) Eq. (10), $\rho^\kappa_\tau(u) = \lvert \tau - \mathbb{1}\{u<0\}\rvert \cdot L_\kappa(u)/\kappa$, which
  `quantile_loss.rs` implements literally as $(\text{weight} \cdot \text{huber\_u})\text{.div\_scalar}(\kappa)$.
  Correcting the issue as filed: $\kappa$ = 0 does **not** produce `inf`. `huber()`
  returns exactly `0.0` at $\kappa$ = 0 (the $\lvert u\rvert \leq 0$ mask is false for nonzero `u`,
  leaving the linear branch $(\lvert u\rvert - 0)\cdot 0$), so the division is `0/0` and the
  loss is `NaN` — verified by execution, not by reading. The inclusive *upper*
  bound was the second hole and went unreported: the Huber mask selects the
  quadratic branch everywhere, but the masked-out linear branch $(\lvert u\rvert - 0.5\kappa)\kappa$
  is still evaluated eagerly, so once it overflows f32 the blend computes
  $0 \cdot (-\infty)$ = `NaN` in **every** element, including at `u = 0`. That happens
  at $\kappa$ = $+\infty$ and also at any $\kappa$ large enough that $0.5\kappa^2$ exceeds `f32::MAX`,
  so an `is_finite` check alone is not sufficient. `NaN` itself was never
  reachable — `NaN >= lo` is false, so `in_range` already rejected it.
  Also correcting the severity this issue was filed under: an invalid $\kappa$ does
  **not** corrupt weights. `FiniteLossGuard` (ADR 0056, #318) checks the loss
  scalar in `qrdqn_agent.rs` before `backward()`, skips the optimizer step, and
  fires a one-shot `tracing::warn!` — so the actual pre-fix consequence was a
  QR-DQN run that *silently stalled*, every update a no-op while the step
  counter advanced, discoverable only from a single warn line. That is a milder
  and quite different failure from the silent poisoning the issue describes, and
  it is what makes the config-boundary rejection the right fix: fail fast with a
  named field error instead of leaning on a downstream generic guard and a
  stalled run. Validation now uses `config::positive` plus an explicit
  finiteness-and-overflow guard, and the fix sits at the config boundary rather
  than inside the loss: both
  `QrDqnTrainingConfigBuilder::build` and `QrDqnAgent::new` call `validate()`,
  so a hand-constructed config with `pub` fields cannot route around it. No
  behavior changes for any valid $\kappa$, and no call site in the repo moved — every
  one already passed `1.0`. The existing tests missed this because the config
  suite covered `num_quantiles == 0` and the $\tau$/cadence cross-field case but had
  no $\kappa$ boundary test at all; the new `rejects_*_kappa` tests fence the whole
  invalid domain, and were confirmed to fail against the pre-fix validator
  before the fix landed. The root cause of the upper-bound half lives in
  `huber()`'s eagerly-evaluated masked-out branch, not in $\kappa$ — that pattern is
  filed separately, since it is reachable through the public
  `quantile_huber_loss_per_sample` regardless of what the config accepts. Note
  for anyone expecting the paper's $\kappa$ = 0 variant: QR-DQN-0 is *not* Eq. (10)
  evaluated at zero. The paper's "as $\kappa$ → 0 the quantile Huber loss reverts to
  the quantile regression loss" is a limit statement, and its $\kappa$ = 0 experiments
  substitute the separate unsmoothed Eq. (8), $\rho_\tau(u) = u(\tau - \mathbb{1}\{u<0\})$, which
  this crate does not implement — so `kappa = 0.0` was never a way to select it.
  The field docs and the crate README now say so.

- **PPG's auxiliary phase no longer anneals one iteration ahead of the policy
  phase it accompanies** (resolves #324). `maybe_aux_phase` read
  `current_learning_rate()`, but `policy_phase_update` had already incremented
  the iteration counter on its way out — so every auxiliary phase stepped at the
  *next* tick's rate, and whenever `total_iterations % n_iteration == 0` the
  final one landed on `iteration == total_iterations`, where the linear anneal
  is exactly `0.0`. That closing phase ran its full complement of forward and
  backward passes and moved no parameter at all: wasted compute, plus a
  `last_aux_phase().policy_kl` of bit-exactly `0x00000000` that reads as a
  broken auxiliary phase to anyone instrumenting it (it is what raised the false
  alarm in #319). The rate the policy phase applies is now snapshotted before
  the increment and reused by the auxiliary phase, matching CleanRL's
  `ppg_procgen.py` — whose `# AUXILIARY PHASE` block is nested inside the phase
  body, shares the policy optimizer, and never rewrites its `lr` — and Algorithm
  1 of Cobbe et al. (2021), which places the auxiliary phase inside the phase
  rather than after a schedule tick. `current_learning_rate()` is unchanged and
  still reports the rate the *next* policy phase will use; its doc now says so.
  The existing tests missed this because the PPG suite asserts that the
  auxiliary phase *fires* and that its metrics are *finite* — and zero is
  finite — while the annealing tests live in `ppo_config` and only check the
  arithmetic, never the phase ordering that consumes it. `ppg_aux_phase_actually_runs`
  demonstrably passed against the bug it was positioned to guard; it and the new
  regression test now assert `policy_kl > 0.0`, guarded by an explicit
  `minibatches > 1` precondition (the first minibatch of the first auxiliary
  epoch forward-passes the same weights $\pi_{old}$ was snapshotted from, so its KL
  term is structurally zero and a single-minibatch phase would report `0.0` at a
  perfectly healthy rate). Training impact is one phase per run and small in
  absolute terms; the diagnostic trap was the real cost.
- **`polyak_update` no longer mis-updates target networks with tied or subset
  parameter topologies** (ADR 0057, resolves #341, partially #317). The mapper
  pairs `active` and `target` parameters by [`ParamId`], and its bookkeeping was
  wrong for two topologies and uninformative on a mismatch — a real *tied-weights*
  module (two fields holding clones of one `Param`, sharing one id) hit every
  defect at once. First, it consumed each active entry with `.remove()`, so tied
  weights panicked when the second field's lookup found the id already gone;
  lookup now uses `.get().cloned()`, letting one active entry blend into every
  field that references it. Second, a `target` parameter absent from `active`
  panicked; it is now the typed `PolyakError::MissingActive(ParamId)`, naming the
  offending id and explaining the independent-init cause. Third, a `target` that
  was a **strict subset** of `active` (some active parameters had no counterpart)
  silently applied a partial update; unconsumed active parameters are tracked in a
  `seen` set and the smallest leftover is now the typed
  `PolyakError::MissingTarget(ParamId)` (deterministic via `ParamId: Ord`) instead
  of vanishing without a signal. The existing polyak tests missed all three
  because they only exercised the blend arithmetic (`tau = 0`/`1`/fractional) over
  a single same-`ParamId` two-field fixture — the id-topology paths were never
  entered, so no value assertion could observe the defect, which lived entirely in
  how *mismatched* modules were handled. Unlike the interim #341 landing, the
  detection is now reported as a recoverable `Result` rather than a panic: see the
  **Breaking changes** entry above for `polyak_update` / `soft_update` /
  `learn_step`. `act()` and the on-policy agents keep the panic shape, so #317 is
  only partially addressed here.
- **A non-finite loss no longer silently poisons the weights** (ADR 0056,
  resolves #318). Burn does not panic on `NaN`/$\pm\infty$ — it propagates it. A loss
  that went non-finite (a PPO $\text{ratio} = \exp(\text{new} - \text{old})$ overflow when
  $\text{new} - \text{old} > \sim 88$, a degenerate `log`/`div` in an entropy or log-prob term, an
  exploding gradient) was fed straight into `backward()` and the optimizer step,
  corrupting every weight while training continued and reported finite-looking
  bookkeeping. Every agent now runs its already-host-resident loss scalar through
  a `FiniteLossGuard` *before* `backward()`; on a non-finite value it **skips the
  backward pass and the optimizer step** (the skip re-fires every occurrence, so
  a persistently-diverging run is protected every step, not just once) and emits a
  **one-shot** `tracing::warn!` naming the site and the likely cause. The check
  rides the read every agent already did for metrics, so it adds no device→host
  sync and runs unconditionally in release. Skipped values are excluded from the
  reported loss means, so a single `NaN` can no longer masquerade as a finite
  average. Covers all eight agents (PPO, PPG, DQN, C51, QR-DQN, SAC, DDPG, TD3),
  generalizing the SAC-$\alpha$ guard from #184. The existing tests missed this because
  the cross-crate suite asserts *reward* finiteness (a fully `NaN`-poisoned
  network still emits finite rewards) and the reproducibility suite only checks
  same-seed self-consistency (a deterministic `NaN` reproduces perfectly). This
  is a loss-level guard: it fully prevents *loss-origin* `NaN` but only surfaces
  (does not recover from) the rarer *finite-loss → `NaN`-gradient* case, which is
  tracked separately under #328; reward-ingress finiteness (#352) is fixed
  above by ADR 0065.
- **The `BoundedAction` construction-time check now enforces the ordering half of
  the contract too**, not just the length half. `low()[i] < high()[i]` is stated
  in the trait docs and in `docs/rules.md` §3, but only the lengths were verified
  at agent construction; an inverted pair surfaced mid-episode as an empty-range
  panic inside `Rng::random_range` or a `min > max` panic inside `f32::clamp`,
  naming the agent rather than the offending impl, and an *equal* pair produced a
  degenerate action space that reported nothing at all.
- **DDPG, TD3 and SAC truncated every action to its tensor rank** (ADR 0053,
  resolves #253). The `act`/`act_with` paths looped `0..A::RANK` and
  `.take(A::RANK)` over the actor's output — the rank is the number of *axes*,
  not the number of scalar components — so for any rank-1 action with `C > 1`
  components the warm-up sample, the policy mean, and the greedy action were each
  cut to a single value before `from_slice` asserted the true length and panicked.
  This is #100's panic resurfacing inside three algorithms. All eight sites now
  key on `A::COMPONENTS`, and the three constructors assert
  `A::low().len() == A::COMPONENTS` so a mis-declared impl fails at construction
  rather than mid-episode.

  No shipped configuration could reach it: every `BoundedAction` impl that existed
  had `RANK == COMPONENTS`, which is also why the tests missed it — the fixtures
  were rank-1/1-component and rank-3/3-component, so rank and component count were
  numerically equal in every case exercised. The regression test is now a
  deliberately rank-1, 3-component fixture, the one shape that distinguishes them.
- **DDPG and TD3 clipped target actions against a single scalar bound** (ADR
  0053, #253). Both collapsed the bound vector to `low[0]`/`high[0]`, citing
  CleanRL convention. That is correct only while every component shares a bound;
  for an asymmetric space such as CarRacing's `Box([-1,0,0], [1,1,1])` it admits
  negative gas and brake into the target action — precisely the "values of
  impossible actions" that TD3's clip exists to exclude (Fujimoto et al. 2018,
  arXiv:1802.09477, Eq. 14). Clipping is now per-component via `max_pair`/
  `min_pair` against `[1, C]` bound tensors cached at construction. TD3's
  `noise_clip` stays scalar by design: it bounds noise *magnitude*, which is a
  property of the smoothing rather than of the action space.
- **`AgentStats::new(0)` silently degenerated into a one-record window instead
  of rejecting the argument** (resolves #191). `record` pops the front whenever
  `recent_history.len() >= window_size`, so with `window_size == 0` the pop
  fires on every call and the window pins at exactly one entry forever.
  `avg_score` then divides that single score by one and returns the *latest*
  episode's score under the name "moving average" — a plausible-looking number
  with none of the smoothing a caller asked for, and no error to signal it.
  `new` now asserts `window_size > 0` and documents the panic.

  No call site is affected: all eight agents construct their stats with a
  hardcoded `100`. The guard matters because `AgentStats` is genuinely wired
  into every agent, so the first call site that takes a window from user
  config would otherwise inherit a silent misreport rather than a loud failure.
  The existing tests missed it because none constructed a zero window, and the
  degenerate case is invisible from `avg_score`'s return type — `Some(f32)`
  looks identical whether it averaged one record or a hundred.

  The companion claim filed against this module — that a single `NaN` score
  permanently poisons `best_score` — was **refuted** and no change was made:
  `f32::max` is NaN-ignoring, so `best_score` self-heals on the very next
  record, and the proposed "sanitize `NaN` to $-$$\infty$" fix would have been a no-op.
  `avg_score` does propagate a `NaN` through its sum, but only until the value
  slides out of the window; filtering it there stays out of scope because both
  upstream NaN origins are already guarded (#184's SAC alpha optimizer, #173's
  Gaussian `log_std` clamp — both closed), which makes the filter a backstop
  against sources that no longer produce, not a deferred repair.
- **`History::new(0)` silently degenerated into a one-record buffer instead of
  rejecting the argument** (resolves #190). The same eviction arithmetic as
  `AgentStats` above: `add` pops the front whenever `trace.len() >= capacity`,
  so with `capacity == 0` the pop fires on every call and the buffer pins at
  exactly one transition forever — while `capacity()` keeps reporting `0` and
  `is_full()` returns `true` from the first insert. That is a standing violation
  of the `len() <= capacity` invariant `docs/rules.md` §3 states for this crate's
  buffers, and it discards every experience the caller collects without
  signalling anything. `new` now asserts `capacity > 0` and documents the panic.

  `History` has no call sites at all today — `memory.rs`, its only former
  consumer, was deleted by ADR 0050 — which is why no test caught it and why the
  fix is cheap now. It is reachable from user code the moment the POMDP work
  adopts `HistoryRepresentation` or `SufficientStatistic`, both of which take
  `&History` in their signatures; fixing it before a call site exists is the
  point, not an argument against it.

  The companion claim — that `Send`/`Sync` "isn't guaranteed" for the stored
  `A`/`R` and needs explicit bounds plus an ADR — was **refuted**. `Send` and
  `Sync` are auto-traits: `History` and `ExperienceTuple` hold owned fields in a
  plain `VecDeque` with no interior mutability, so both are already `Send`/`Sync`
  exactly when `O`, `A`, and `R` are. Declaring the bounds on the struct would
  have *restricted* the types without adding a guarantee, against Rust API
  Guidelines C-STRUCT-BOUNDS. What was genuinely missing is that the property was
  neither documented nor pinned, so a later field addition (an `Rc` for cheap
  clones, a `Cell` for a cached statistic) could strip it silently; both types now
  document the propagation and a static assertion in the test module holds it.

- **A non-finite `next_q_max` survived terminal transitions in
  `compute_target_q_values`, defeating the terminal-bootstrap convention**
  (resolves #192). The target was computed by *scaling* the bootstrap term,
  `rewards + gamma * next_q_max * (1.0 - terminated)`, and because
  `NaN * 0.0 == NaN` (as does `Inf * 0.0`), a poisoned `next_q_max` propagated
  into the target on exactly the samples where the convention says the
  bootstrap must vanish. The term is now genuinely masked to `0` wherever
  `terminated == 1.0`, so a terminal target is the reward regardless of what
  the next-state estimate holds.

  This is hardening, not a repair of live divergence: the expression cannot
  *originate* a NaN, and for all-finite inputs the new form is numerically
  identical, so no algorithm's behaviour changes. It amplified a defect whose
  only known trigger — SAC's alpha optimizer poisoning itself on a single
  non-finite gradient — was fixed in #184. The existing tests missed it because
  they only ever fed finite Q-values, where the two formulations agree
  exactly. The four affected call sites are DQN, DDPG, TD3, and SAC; C51 and
  QR-DQN never used this helper (they mask in their own projection step).

- **PPO/PPG progress logging fired at `lcm(num_steps, log_every)`, not
  `log_every` — and not at all for plausible configs** (resolves #321). Both
  loops gated on `global_step.is_multiple_of(log_every)`, but the check sits
  *after* the inner rollout `for` loop, so `global_step` was only ever observed
  at multiples of `num_steps` (default `128`). Logging therefore required
  `log_every` to divide the rollout stride. With `log_every = 100` the first
  line landed at step 3200 instead of 100 — $32\times$ too sparse — and with
  `log_every = 500` at step 16000, so any run shorter than that emitted
  **nothing at all**, silently, while the rustdoc promised "a progress line
  every this many global steps". The six off-policy loops were never affected:
  they check `(step + 1) % log_every == 0` *inside* the step loop.

  The trigger is now a last-logged watermark
  ($\text{global\_step} - \text{last} \geq \text{log\_every}$), which is robust to the stride instead of
  depending on divisibility. It stays at the rollout boundary by necessity —
  the log payload reports `PpoUpdateStats` from `update()`, which does not
  exist mid-rollout — so the realised cadence is bounded by
  `[log_every, log_every + num_steps)` rather than being exactly `log_every`.
  Rounding *up* to the next boundary is the deliberate choice: advancing the
  watermark by `log_every` instead of to `global_step` would let it fall behind
  and then fire on consecutive boundaries to catch up, which is burstier.

  A second defect surfaced while fixing the first: because the final rollout is
  usually partial, the terminal boundary can sit less than `log_every` past the
  watermark and never fire, dropping the last `update()`'s statistics
  (`total_timesteps = 10000, log_every = 500` logged last at 9728 and reported
  nothing for 10000). Both loops now emit a final progress line when the run
  ends, unless the boundary already logged it.

  Existing tests missed all of this because nothing anywhere observed a log
  line: there was no log-capture test in the workspace, and every integration
  call site passed `log_every = 0`, so the trigger was pure control flow that
  no assertion touched. Both halves are now closed. The decision itself moved
  into a `LogWatermark` helper in `algorithms::shared` with direct unit tests,
  and `crates/rlevo/tests/` gained `tracing`-subscriber capture tests for PPO
  and PPG that run the real training loops with logging on and assert a line is
  emitted, that the last one reports `total_timesteps`, and that spacing stays
  within `[log_every, log_every + num_steps)`. Those tests were verified to
  fail against the old gate — the first draft used a 700-step budget, which the
  old divisibility check satisfied by coincidence at the terminal boundary, so
  the run length is deliberately 650 (no boundary of which is a multiple of
  `log_every = 100`). `log_every == 0` still disables logging.
- **One non-finite gradient permanently bricked SAC's temperature controller for
  the rest of the run** (resolves #184). `LogAlpha::adam_step` folded
  $g = -(\log \bar{\pi} + \bar{H})$ straight into its hand-rolled Adam moments with no
  finiteness check. Those moments are exponential moving averages, so
  $\beta_1 \cdot \text{NaN} = \text{NaN}$: a single pathological batch poisoned `m` and `v`
  **permanently**, and every subsequent $\alpha$ was NaN no matter how healthy later
  gradients were. The actor and critic optimizers rebuild from fresh gradients
  each step and self-heal; `m`/`v` carry state across steps and never recover.

  A collapsed squashed-Gaussian policy legitimately emits $\log \pi \to -\infty$ on
  out-of-distribution actions and a diverging critic can feed NaN back through
  the reparameterised actor, so this needed no exotic configuration to fire —
  and it fired on the *first* bad gradient. From there the NaN $\alpha$ propagated into
  both critic losses via the Bellman target and into the actor loss, taking down
  the rest of the agent with it. The run kept reporting finite-looking
  bookkeeping throughout.

  `adam_step` now skips the update in full when `g` is not finite — `m`, `v`,
  `t` and $\log \alpha$ are all left untouched — and emits a one-shot `tracing::warn!`
  naming the likely cause. A separate backstop clamps $\log \alpha$ to $[-88, 88]$ so
  $\alpha = \exp(\log \alpha)$ cannot overflow to `+Inf` down the *other* path into those
  same losses. The two are independent: clamping the parameter does nothing for
  already-poisoned moments, which is why the guard is the actual fix.

  **A finite gradient is not enough**, and review of the first guard turned up a
  second route to the same permanent corruption. $(1 - \beta_2) \cdot g \cdot g$ is
  left-associative, so it overflows to `+Inf` from about `|g| ≳ 1e21` while `g`
  itself is still an ordinary finite float and the finiteness check passes.
  `v = +Inf` is absorbing under the moving average, so `v̂.sqrt()` is `Inf` and
  every later step size is exactly `0`: the controller freezes **silently** —
  no NaN, no odd-looking $\log \alpha$, nothing to notice — which is strictly harder
  to diagnose than the NaN it replaces. This is reachable rather than
  adversarial: the policy's $\log \sigma$ is clamped but its Gaussian *mean* is an
  unclamped `Linear` output, so a mean that has run away against a near-floor $\sigma$
  makes $((a - \mu)/\sigma)^2$ huge but finite and $\log \pi$ follows. Both moments are
  now computed into locals and committed only once known finite, under their own
  one-shot warning — a separate latch, so whichever failure fires first cannot
  silence the other.

  A non-finite `alpha_lr` is rejected by the same guard. The $[-88, 88]$ clamp
  appears to cover it, but only for $g \neq 0$: at $g = 0$ the step is
  $\infty \cdot 0 = \text{NaN}$, and `NaN.clamp(..)` propagates rather than rescuing. (Such a value
  could reach the optimizer at all because `config::positive` treated `+Inf`
  as positive — fixed by #353, see the `rlevo-core` finiteness entry above.)

  A third variant sits one level further down, in the **bias-corrected** values:
  $\hat{v} = v/(1 - \beta_2^t)$ can overflow to `+Inf` while `g`, `lr` and both raw
  moments are finite, because the divisor is only ~`0.001` at `t = 1`. Same
  silent-freeze signature. This one is *bounded* rather than permanent — the
  divisor grows and the controller recovers on its own — but the reachable band
  $\lvert g\rvert \in (1.84 \times 10^{19}, 5.83 \times 10^{20})$ drops between 27 and 686 consecutive updates, and
  the band's lower edge moves with `t`. Guarded by rolling the whole step back;
  keeping the raw moment update and skipping only the parameter subtraction was
  measured to be bit-for-bit identical to no guard at all, since the freeze is
  caused by the committed finite-but-large `v` rather than by the skipped
  subtraction.

  Each of the three failures carries its own warning latch, so whichever fires
  first cannot silence the others — they point at different subsystems and only
  the second indicates a NaN source.

  Both hardenings are deliberate `rlevo` deviations — softlearning (the SAC
  authors' own code), rlkit, CleanRL and Stable-Baselines3 all leave $\log \alpha$
  unbounded and none guards the $\alpha$ optimizer against a non-finite gradient. The
  bounds are wide enough to be provably non-binding in a healthy run (SAC's
  legitimate $\alpha$ range is ~`[0, 10]`, i.e. $\log \alpha \leq 2.3$), so no converging run's
  numbers change. The module docs record the deviation against Haarnoja et al.
  (arXiv:1812.05905) Eq. 18 rather than presenting it as standard practice.

  The three existing tests only ever drove `adam_step` with finite log-probs and
  asserted the *direction* $\alpha$ moved, so nothing exercised the failure path at
  all. The new coverage asserts that the controller still **moves** after a
  poisoned step, not merely that its state is finite — a frozen controller is
  perfectly finite, which is exactly how the overflow variant would have slipped
  past a finiteness-only assertion.

- **C51 crashed on roughly 4% of valid atom supports — f32 rounding pushed the
  projection's atom index one past the end of the support** (resolves #180).
  `project_distribution` clamps the Bellman shift `Tz` to `[v_min, v_max]`, so
  the continuous atom coordinate $b = (Tz - v_{min})/\Delta z$ is *mathematically*
  confined to $[0, N-1]$. Bellemare et al. 2017 assert exactly that, as an
  inline comment in Algorithm 1 — and it is exact in $\mathbb{R}$. It is not exact in
  IEEE-754. When `Tz` saturates at `v_max`, the division can round `b` a few
  ULPs **above** $N-1$, `ceil` then yields `N`, and the `scatter` indexes off
  the end of a size-`N` axis and panics.

  With $v_{min} = -10, v_{max} = 0.1, N = 8$, `b = 7.000000477` and any reward
  $\geq 0.1$ panics with `index 8 out of bounds for dimension of size 8`. A sweep
  over $v_{min} \in [-20, 0)$, $v_{max} \in (v_{min}, 20]$ and $N \in [2, 64]$ found
  **165,092 of 3,786,300 supports** affected. Every one of them passes
  `validate()`; none is exotic. `b` is now clamped to $[0, N-1]$ before
  `floor`/`ceil` — a no-op in real arithmetic, and the same guard CleanRL's
  `c51.py` carries.

  **Why the tests missed it.** The default support $(-10, 10, 51)$ lands on
  `b = 50.0` exactly, and so do every unit test's $(-1, 1, 3)$ and $(-2, 2, n)$
  and every benchmark's $(-10, 10, \{21, 51, 101\})$. The suite contained a
  `projection_clamps_above_support` test aimed squarely at this boundary, but on
  an exactly-landing support it cannot observe the defect no matter how it is
  written. The regression tests added here use non-default supports chosen
  *because* they round badly.

  Note this is distinct from the exact-atom-landing case (`l == u`, where both
  distance weights are zero and mass would be dropped), which the existing
  `l_eq_u_mask` already handled correctly and which is unchanged.

- **`project_distribution` silently returned a corrupted target distribution
  for a degenerate support, instead of failing** (found while fixing #180).
  With `v_min == v_max` the spacing $\Delta z$ is `0`, so $b = (Tz - v_{min})/0$ is
  `NaN`. `f32::clamp` **propagates** `NaN` rather than rescuing it, and Rust's
  saturating float→int cast maps `NaN` to `0` — so every index collapsed to
  atom 0 and the function returned a plausible-looking distribution with all
  mass on the bottom atom. No panic, and no `NaN` in the output to signal it.
  Silent corruption is a worse failure than the out-of-bounds panic above.

  The pre-existing `assert!(num_atoms >= 2)` does not cover this: `num_atoms`
  can be perfectly valid while $v_{max} - v_{min} = 0$. `project_distribution` now
  asserts that the spacing is finite and strictly positive, and documents both
  panic conditions under `# Panics`.

  This is guarded in the projection operator rather than only in config
  validation because `project_distribution` is public, re-exported, and takes
  **raw `f32` scalars** — it is reachable with no `C51TrainingConfig` involved,
  so it has to defend its own contract. The related gap where a config struct
  literal bypasses `validate()` entirely is tracked as #326.

- **PPO's Gaussian `log_std` was unbounded, so a long continuous-control run
  could collapse it until $\sigma$ underflowed to zero and NaN poisoned every
  weight** (resolves #173, ADR 0049). The gradient of the Gaussian log-prob
  w.r.t. `log_std` is $((z - \mu)/\sigma)^2 - 1$, which is $\approx -1$ for a high-advantage
  action near the mean — exactly the case the surrogate rewards. Every such
  update pushed `log_std` down, linearly and without limit. Below $\approx -87$,
  $\sigma = \exp(\text{log\_std})$ underflows f32 to exactly `0.0`, $\text{centered}/\sigma$ becomes
  $\pm\infty$, and `backward()` corrupts the parameters permanently. At the Pendulum
  benchmark's `lr = 3e-4` that is on the order of 290k updates — inside a normal
  training budget, and with no error signal until the run visibly diverges.

  **The entropy bonus does not save it.** Gaussian entropy here is linear in
  $\log \sigma$, so its restoring force is a constant $\text{entropy\_coef} \cdot \text{lr}$ — roughly
  $300\times$ weaker than the drift at the default `entropy_coef = 0.01`, and *zero*
  in the workspace's only continuous-control benchmark. That zero is correct,
  not an oversight: it is the published SB3 rl-zoo tuned Pendulum-v1 config, and
  PPO's own MuJoCo benchmark (Schulman et al. 2017, Table 3) also ran without an
  entropy bonus. The reference-faithful configuration is precisely the one with
  no restoring force.

  **Why the tests missed it.** Every existing test evaluated the head at or near
  `log_std_init = 0.0`, where the arithmetic is unremarkable; nothing exercised a
  collapsed `log_std`, and nothing ran long enough to reach one. The failure is a
  slow drift over tens of thousands of updates, which no unit test and no
  non-`#[ignore]`d integration test covers.

  Note this is a **deliberate deviation from reference PPO**, not a correction of
  an oversight: CleanRL, Stable-Baselines3 (`DiagGaussianDistribution`) and
  Spinning Up all leave PPO's `log_std` unclamped, and SB3 clamps only in its
  SAC path — so the previous PPO-unclamped/SAC-clamped asymmetry *matched* both
  references. (Issue #173 as filed asserted the asymmetry existed "for no stated
  reason"; it did have one.) The bound is justified by numerical totality — it
  makes `log_prob` a total function on f32 — not by a claim that bounding trains
  better. Andrychowicz et al. 2021 found a minimum std "matters little, if it is
  not set too large," and separately observed that exponentiating an unbounded
  `log_std` "occasionally produced NaN values". The default `[-20, 2]` is far
  below any healthy policy, so the only runs it changes are runs already
  producing garbage. Issue #173's claim that PPG inherits the defect is also
  false — PPG is discrete-only in v1 and has no Gaussian head.

- **DQN, C51, QR-DQN, DDPG, TD3 and SAC zeroed the Bellman bootstrap on
  time-limit truncation, biasing Q-values downward on every time-limited
  environment** (resolves #170, part 3). All six training loops masked the
  target with `snapshot.is_done()`, which is true for `Truncated` as well as
  `Terminated`. Zeroing on truncation tells the agent the trajectory genuinely
  ended with no future value; the error is systematic, always downward, and
  compounds silently over long runs. The canonical target is
  $r + \gamma \cdot \lnot\text{terminated} \cdot \max_a Q(s', a)$ (Pardo et al. 2018 Eq. 6; Gymnasium
  Eq. 2) — the mask is `¬terminated`, never `¬done`. TD3's own paper specified
  this in 2018 (Fujimoto et al., Appendix D), so the implementation diverged
  from its own primary source.

  The loops now bind `terminated` for the replay mask and keep `done` for
  episode bookkeeping and `env.reset()`. The private `Transition.done` field is
  renamed `terminated` throughout the batch path, so nothing downstream still
  calls a terminated-mask "dones".

  **No signature or storage change was required.** Each loop already cloned
  `next_snapshot.observation()` *before* the `env.reset()` inside its `if done`
  branch, so the replay buffer was already storing the true continuation state
  — `max_a Q(next_obs, a)` was already `V(s_continuation)`. Only the mask was
  wrong. (Issue #170 as filed asserted the opposite, claiming the fix required
  plumbing a continuation observation through `remember` and `Transition`;
  triage refuted that.)

  Nothing caught this because none of the six training loops had a
  `#[cfg(test)]` module at all, and every replay-level test used an environment
  that terminates rather than truncates — so no test could distinguish the two
  masks. The new coverage pins the episode-end *cadence* alongside the mask, so
  a truncation assertion cannot pass vacuously by the episode simply never
  ending.

- **The default DQN, C51 and QR-DQN config ran two target-update mechanisms at
  once, and the hard one erased the soft one** (resolves #182) — `sync_target`
  gated its full `target ← policy` copy on `target_update_frequency` alone and
  never read `tau`, despite every config doc promising the opposite ("When
  `tau > 0.0` … this field is ignored"). Because the `Default` shipped at the
  time set **both** `tau = 0.005` and `target_update_frequency = 100`, and each
  `train` loop called `sync_target()` unconditionally, a default run performed
  a Polyak soft update every learn step *and* slammed the target onto the
  policy every 100 steps — destroying the target lag that Polyak exists to
  provide, which is the whole mechanism these algorithms rely on for bootstrap
  stability. This was not a config-exotic edge case; it was the default path
  for all three agents.

  No published algorithm runs both schemes on one target network: Mnih et al.
  2015 (DQN), Bellemare et al. 2017 (C51) and Dabney et al. 2018 (QR-DQN) all
  specify a *pure* periodic hard copy, while Lillicrap et al. 2015 (DDPG)
  specifies pure Polyak explicitly as a **replacement** for it — the point of
  soft updates being that targets are "constrained to change slowly". Stable-
  Baselines3 and CleanRL expose both knobs but as a *single* gated mechanism
  (frequency says when, `tau` says how far), never as two independent schedules.

  The tests could not catch it, for a sharper reason than #167/#168: nothing in
  the workspace ever reads `target_net` — there is no accessor and never was
  one. The three integration tests set **both** knobs (e.g. `.tau(0.005)` with
  `.target_update_frequency(500)`), thereby *encoding the defective config*,
  then assert only that rewards are finite and that two seeded runs agree. A
  scheduled hard copy is both finite and perfectly deterministic, so those
  assertions hold identically under either regime.

  **Superseded within this same release.** The interim fix here made
  `sync_target` return early whenever `tau > 0.0`, and added regression tests
  pinning that no-op plus the `tau == 0.0` hard-sync branch. Neither
  `sync_target` nor the `tau`/`target_update_frequency` pair it read exist
  anymore: ADR 0058/0059 (the `target_update: TargetUpdate` entry above)
  replaces both fields with a single cadence+$\tau$ type under which this
  dual-mechanism bug — and the `tau == 0.0` / `target_update_frequency == 0`
  frozen-target case this entry also fixed — are structurally unrepresentable,
  and folds in the #334 cross-family (SAC vs. DQN/C51/QR-DQN) divergence this
  entry originally left open. Read that entry for the shipped mechanism and
  its own regression tests; the two `sync_target`-specific tests described
  above were removed along with `sync_target` itself.
- **A panic inside a learn step could permanently brick an agent** (ADR 0046,
  resolves #167) — all eight gradient-based agents (`dqn`, `c51`, `qrdqn`,
  `ddpg`, `td3`, `sac`, `ppo`, `ppg`) stored their trainable networks as
  `Option<M>` and `.take()`d the field for the *entire* learn step: forward
  pass, loss, `backward()`, and gradient reduction all ran while the field
  was `None`. Any panic in that window — a malformed batch, a shape
  mismatch, a device transfer failure — left the field `None` forever.
  Every subsequent `act()` and learn call hit its own `.expect(...)` on an
  empty `Option` and re-panicked; only killing the process and rebuilding
  the agent from scratch recovered it. 17 call sites across the eight
  agents shared this shape. On TD3 and SAC the blast radius was wider than
  a single field: both critics were taken out of their fields up front and
  stepped sequentially from the same wide window, so a panic stepping
  `critic_1` also destroyed `critic_2` in the same unwind — a single fault
  bricking two networks. The existing test suite could not see any of this:
  the in-crate unit tests cover only pure functions, config validation, and
  metrics bookkeeping and never drive a numeric `learn_step`; the
  cross-crate integration tests that actually exercise training
  (`crates/rlevo/tests/*_integration.rs`) are `#[ignore]`d by default; and
  the reproducibility tests only assert that the *same* seed reproduces the
  *same* output on a clean run — none of the three drives a panic path at
  all. All eight agents now hold their networks in a crate-internal
  `Slot<M>` newtype: `forward`/loss/`backward` run against a borrow, and the
  module leaves the field only for the single Burn `Optimizer::step` call
  itself, so `critic_1` and `critic_2` now step through disjoint windows. A
  panic strictly inside that one `step` call remains unrecoverable **by
  design** — Burn's `Optimizer::step` consumes the module by value, so
  neither a drop-guard nor `catch_unwind` can hand it back once `step` has
  been entered and the module has moved into its frame — but the
  poisoned-slot panic message now says so plainly and tells you to rebuild
  the agent, instead of pointing at `learn_step`, a method that does not
  even exist on PPO or PPG (theirs are `update()` and
  `policy_phase_update()`). `ppg` was not named in issue #167 but carried
  the identical defect at 5 call sites and is fixed under the same change.
- **A panic during a target soft update silently hard-synced the target onto
  its live network** (resolves #168) — the six off-policy agents (`dqn`,
  `c51`, `qrdqn`, `ddpg`, `sac`, `td3`) built a throwaway `.valid()` snapshot
  of the *active* network and `std::mem::replace`d it into the target field
  purely to keep the field populated while `soft_update` consumed the target
  by value. On the happy path the placeholder was overwritten on the very next
  line and cost nothing observable. On a panic inside `soft_update` it was
  never overwritten, so the agent unwound with the target field holding a full
  copy of the policy — a hard sync the caller never asked for, and the exact
  failure mode $\tau$ exists to avoid. On TD3 the window spanned three fields, so
  one fault could corrupt the target actor and both target critics. The tests
  could not catch it for the same reason they missed #167: nothing in the
  suite drives a panic through a learn step. `M::InnerModule` is `Clone`
  (`Module<B>: Clone` is a supertrait in Burn 0.21), so all 10 call sites now
  pass `self.<target>.clone()` and leave the field untouched until
  `soft_update` returns. Numerics are unchanged — the discarded snapshot never
  reached the Polyak average.

  Note that the *performance* premise in the original text of #168 was wrong
  and has been retracted: `.valid()` is not a deep copy (it moves refcounted
  backend primitives), so its cost scales with `Param` count, not network
  size. The device→host→device round-trip in `polyak_update` is where the
  real per-step cost lives — fixed later in this same release, resolving
  #322 (see the `polyak_update`/on-device entry under **Changed**, above).

- **Every agent's minibatch staging round-tripped each observation through the
  device before ever using it** (resolves #362, completing the #187 sweep).
  `stack_to_tensor` was added in #195 as the single batched host→device upload
  path, nominally consumed by `memory.rs::sample_batch` — but no agent ever
  called `sample_batch` (the dead-`PrioritizedExperienceReplay` defect tracked
  as #188), so the helper had no live caller from the day it landed. ADR 0050
  retired that consumer deliberately, leaving staging to each agent because
  "each agent stages differently". Eight agents — `dqn`, `c51`, `qrdqn`,
  `ddpg`, `td3`, `sac`, `ppo`, and `ppg` — had always kept a hand-rolled
  staging loop that called
  `TensorConvertible::to_tensor` on one sampled transition, immediately called
  `.into_data()` on the result, and copied the floats back into a host `Vec`.
  The observation was already on the host: the loop uploaded it to the
  accelerator and downloaded it unchanged, then dropped the tensor without a
  single operation ever running on it. The staging loops now write straight
  into the preallocated flat buffer with `write_host_row` — the same primitive
  `to_tensor` and `stack_to_tensor` are both built on — and the one batched
  `Tensor::from_data` upload per minibatch is unchanged.

  The cost is worst on `wgpu`, where `into_data()` is a synchronization point:
  a `learn_step` at `batch_size = 64` stalled the pipeline 128 times (state and
  next-state) before any real work began, on top of 128 discarded buffer
  allocations. The `.expect("float data")` panic each read carried is gone from
  the hot loop with it.

  No test caught this because there was nothing to catch: `write_host_row` is
  the primitive `to_tensor` itself uses, so the staged bytes are bit-identical
  either way. The defect was pure throughput, invisible to any correctness
  assertion, and the existing tests pass unmodified — which is the acceptance
  criterion here rather than evidence of a gap.
- **`PpoTrainingConfig::minibatch_size()` could return `0`** (#166). The accessor
  guarded only the divisor (`num_minibatches.max(1)`) but not the quotient, so a
  config with `num_minibatches > batch_size` (e.g. `num_steps = 10,
  num_minibatches = 20`) reported a minibatch size of `0` while `PpoAgent::update`
  clamped its own `mb_size` to `1` — the public API and the training loop
  disagreed, and a caller pre-sizing a buffer from the accessor got a zero-length
  allocation. The quotient is now floored to `1`, matching the loop. The existing
  config tests only exercised the well-formed case (`batch_size` a multiple of
  `num_minibatches`), where the two agree, so the divergence never surfaced. PPG
  inherits the fix through its wrapped `PpoTrainingConfig`.

**Added**

- **`AuxPhaseStats::learning_rate`** — the rate a PPG auxiliary phase's two
  optimizer steps actually ran at, carried alongside the existing loss fields.
  Lets a caller distinguish a phase that *ran but moved nothing* (`0.0`, the
  #324 defect) from one that moved the policy imperceptibly; the loss fields
  cannot, because at `lr == 0.0` every parameter is bit-exactly unchanged and
  `policy_kl` collapses to `0.0` — which is also its value on a healthy
  single-minibatch phase. Additive: `AuxPhaseStats` is constructed only inside
  `maybe_aux_phase`.

  This replaces the load-bearing assertion in `ppg_integration.rs`'s #324
  regression test, which previously decided the bug through
  `policy_kl > 0.0`. That form is correct but is an `f32` mean of
  log-differences between near-identical logits, measured at ~4.1e-7 — about
  $3.4\times$ `f32::EPSILON` — so a backend with a different reduction order could
  round a *healthy* phase to zero. Exposure that mattered once #519 put the
  crate on shared CI hardware. The behavioral half of the check moved to a new
  in-crate test, `ppg_aux_phase_at_nonzero_lr_moves_policy_parameters`, which
  measures a host-side weight delta across the terminal auxiliary phase —
  $\text{lr} \cdot \text{step}$, linear in the rate and clear of `f32` resolution by orders of
  magnitude. Both assertions were verified to fail against a deliberately
  reintroduced #324 ($\max \lvert\Delta w\rvert = 0$ exactly).

- **`PpoUpdateStats::min_log_std` and a one-shot warning when the `log_std`
  bound binds** (resolves #173, ADR 0049). Bounding `log_std` trades a *loud*
  failure for a *quiet* one: before, a collapsing policy produced NaN and the run
  visibly died; now it can sit silently pinned at $\sigma \approx 2 \times 10^{-9}$, emitting
  near-deterministic actions with no crash. Worse, because `log_std` is a
  state-independent `Param` rather than a per-state network output, `clamp`
  zeroes its gradient **permanently** once it crosses — there is no recovery
  path, unlike SAC, where the `Linear` layer keeps learning from in-range
  observations. Shipping the clamp without telemetry would have been a net
  downgrade in debuggability, so the two land together.

  `PpoPolicy` gains a defaulted `min_log_std() -> Option<f32>`; the categorical
  head keeps the `None` default, the Gaussian head reports its clamped minimum
  across action dims. It is read **once per update**, not per forward pass —
  detecting a bind needs a host-side read, and doing that in the forward pass
  would force a device→host sync every step on wgpu. Deferring costs nothing:
  the bound is reported at the end of the update in which it binds, and since
  the parameter can never leave the bound, no crossing is missed.

  Not yet surfaced in `PpoMetrics`, so the value does not reach the TUI or the
  recorded metric stream — it is returned from `update()` only. Tracked
  separately.

- **Contract tests for `polyak_update`** (resolves #336). `utils.rs` had no
  `mod tests` at all, leaving the single arithmetic primitive beneath every
  off-policy agent's target update — `dqn`, `c51`, `qrdqn`, `ddpg`, `sac`,
  `td3` — entirely unexercised. The `soft_update` impls in the integration
  fixtures merely delegate to it and assert nothing about it, and the tests
  that use them check only finite rewards and seeded reproducibility, both of
  which hold for any deterministic update rule, correct or not. An
  implementation returning `target` unchanged — or returning `active` outright,
  which is the #182 defect expressed one layer down — passed the entire suite.

  Five tests now pin the contract on constant-weight fixtures with
  hand-computed expected values: `tau = 0.0` is identity, `tau = 1.0` is an
  exact hard copy (a promise `utils.rs`'s own rustdoc already made and nothing
  checked), fractional `tau` is the exact convex combination, shapes and
  parameter counts are preserved, and repeated application converges
  monotonically toward `active` without overshoot. Each test asserts that
  `active` and `target` genuinely differ *before* the update, so none can go
  vacuous — without that precondition a do-nothing implementation satisfies the
  `tau = 0`, `tau = 1` and blend cases simultaneously. Both mutations above
  were confirmed to fail three tests each.

  One non-obvious constraint surfaced while writing the fixtures, recorded here
  because it is easy to trip over: `PolyakMapper` looks parameters up by
  `ParamId`, so a target net built independently of the active net does not
  blend cleanly. *At the time these tests were written a `ParamId` mismatch
  panicked; ADR 0057 (above) later made the whole soft-update path fallible,
  so the same mismatch is now reported as `Err(PolyakError)` instead of
  aborting.* Real agents get the matching IDs for free by cloning the policy
  net; hand-built fixtures must reuse the active net's `ParamId`s explicitly.

  A second qualification, added when #182 landed: the phrase "the exact
  failure mode $\tau$ exists to avoid" above overstates the practical exposure on
  `dqn`, `c51` and `qrdqn` specifically. Under the `tau`/`target_update_frequency`
  field pair that existed at the time — since replaced by `TargetUpdate` (see
  above) — those three hard-synced the target on schedule anyway whenever a
  hard-sync cadence was configured, so under the shipped `Default` the
  panic-path residue was byte-identical to what the scheduled hard sync was
  about to do regardless. The fix was nonetheless fully load-bearing on
  `ddpg`, `sac` and `td3` — which have no hard-sync path at all, so nothing
  would ever have overwritten the residue — and on pure-Polyak configs of all
  six agents.

### Docs

**Changed**

- **`*Config` types keep their `pub` fields — this is now a recorded decision,
  not an accident** (ADR 0055, closes #326). All 71 workspace `*Config` structs
  expose `pub` fields, so `Config { lr: 3e-4, ..Default::default() }` compiles
  without ever calling `validate()`. That was read as a validation hole, but
  ADR 0026 deliberately placed the obligation on the **consumer**: the
  constructor that takes the config by value calls `validate()?`. ADR 0055
  writes down the allocation rule that was previously spread across
  `docs/rules.md` §2/§4 and ADRs 0026/0027/0031 — `*Config` keeps `pub` fields
  and is validated at consumption; `*State`/`*Params`/`*Genome` encapsulate;
  an invariant that must survive struct-literal construction is encoded in a
  validated newtype (`Bounds`, `Probability`, `NonNegativeRate`) rather than by
  hiding the field; `#[non_exhaustive]` is reserved for enums. **No API
  changes** — the struct-update idiom is explicitly supported and stays
  supported. `docs/rules.md` §2 previously left the `*Config` exemption
  inferable only from its absence in a list of three suffixes, which is why the
  rule could not be reconstructed and the issue was filed.

**Added**

- Conformance test pinning the ADR 0026 consumption chokepoint across 31
  `rlevo-environments` configs, asserting each `with_config` rejects an invalid
  config with the expected structured `ConfigError` field and `ConstraintKind`.
  Adding an environment now means adding a case here. `Taxi`/`Blackjack`/
  `CliffWalking` are excluded with a stated reason — their `Validate` is
  unconditionally `Ok(())`, having no numeric invariant to check.
  Nothing previously failed if a new environment's constructor forgot
  `validate()?` — that silent-regression risk is what #326 was groping at, and
  it is the part of the issue that was real. Also characterizes the dormant
  `Deserialize` gap: plain `derive(Deserialize)` accepts an out-of-domain
  config (executed: `bincode` decodes `GoToDoorConfig { size: 1 }` below its
  `MIN_SIZE = 5`), which is per ADR 0026 the loader's obligation — and no
  config loader exists in the workspace today.

### Infrastructure

**Fixed**

- **Every workspace crate now runs its tests in the pull-request gate, and a
  meta-check keeps it that way** (resolves #519). `crate-tests.yml`'s matrix was
  hand-maintained and named five crates; six were missing. The consequence was
  worst for `rlevo`, whose 22 `crates/rlevo/tests/*.rs` binaries were reachable
  only through `weekly-tests.yml` — which runs `-- --ignored` and therefore
  *filters out* every non-ignored test in them. 38 non-ignored tests across 16
  binaries executed in no workflow at all, including the regression tests
  written for #321 and #324 specifically so they would gate pull requests.
  Un-ignoring a test never made it run.

  The gap was not `rlevo`-only: `rlevo-benchmarks-report-client` (80 tests),
  `rlevo-metrics-registry` (17), `rlevo-test-support` (6),
  `rlevo-hybrid` (6) and `rlevo-examples` (5) were absent from the matrix for no
  recorded reason. All six crates are now in it; `rlevo` carries
  `--features viz-report`, without which `recording_episode_count.rs` and
  `cartpole_report_smoke.rs` fail to *compile* (neither is `#![cfg]`-gated, and
  the feature is not in `rlevo`'s defaults). Measured cost of the added
  coverage: ~55 s of test execution for `rlevo`, under a second each for the
  other five.

  The new `test-matrix-coverage` job fails the build when a crate under
  `crates/` is absent from the matrix, on the model of the #391 lint-opt-in
  job — the omission itself is the bug, and nothing in cargo reports it.

---

## [0.3.1] – 2026-07-17

Patch release: no breaking changes since 0.3.0.

### `rlevo-metrics-registry`

**Added**

- `Trend` reading (`HigherIsBetter` / `LowerIsBetter` / `Diagnostic`) and a
  one-line interpretation hint per canonical metric (`trend_for`, `hint_for`),
  surfaced above each plot in the benchmarks TUI's Separate layout so a
  reader can tell whether a rising sparkline is good news without leaving the
  dashboard. `MetricDescriptor` gains two fields with const-default
  constructors; existing consumers stay source-compatible.

### `rlevo-benchmarks`

**Added**

- Combined-layout TUI metric labels are now prefixed with a trend glyph
  (↑ / ↓ / •), matching the Separate layout's enriched titles.

### `rlevo-reinforcement-learning`

**Fixed**

- `SacAgent`'s default target entropy now uses `COMPONENTS` instead of
  `RANK` — the Haarnoja et al. (2018b) heuristic it cites is
  `-dim(action_space)`, not `-rank`. Behavior-identical today, since every
  existing `BoundedAction` impl has `RANK == COMPONENTS`; this closes a
  latent bug for any future multi-component bounded action type (part of
  the ADR 0038 RANK/COMPONENTS blast radius).

### Docs

**Fixed**

- KaTeX now renders backtick-wrapped inline `` $...$ `` math and fenced
  ` ```math ` blocks correctly on docs.rs; both forms previously rendered as
  raw, unprocessed LaTeX text (rustdoc emits them as `<code>` /
  `<pre class="language-math"><code>`, which the header's original selectors
  missed).
- Sub-crate `readme` fields now resolve to each crate's own `README.md`
  instead of all inheriting the workspace-root `README.md` via
  `readme.workspace = true` (which does not re-relativize per member).
- Over 20 misattributed or inaccurate citations corrected across crate
  READMEs, ADRs 0043 and 0045, and the user-book (reference-verification
  audit, issue #313).

### Examples & user-book

**Added**

- `backend_sweep_neuroevolution` example and a "Choosing a Backend"
  user-book chapter, illustrating CPU-vs-GPU backend selection via Burn's
  backend genericity on a batched neuroevolution fitness function.

### Infrastructure

- Project logo migrated from SVG to PNG for consistent rendering on GitHub
  and crates.io.
- `justfile`'s report-client build recipe self-heals a missing
  `wasm32-unknown-unknown` target after toolchain updates.

---

## [0.3.0] – 2026-07-13

### Breaking changes

- **`rlevo-evolution` switches to a maximise-native convention** (ADR 0023) —
  `ObjectiveSense { Minimize, Maximize }` is introduced; `BatchFitnessFn`
  gains a required `sense()` method (no default) and `CoupledFitness` (used by
  `coevolution`) later gains the same requirement for parity (ADR 0035,
  resolves #160). `Landscape::sense()` defaults to `Minimize`. A cost
  objective now declares its sense once instead of every caller hand-negating
  fitness. `rlevo-benchmarks`' record schema bumps **v6 → v7**:
  `RunManifest` gains `objective_sense` (absent $\Rightarrow$ `Maximize`).
- **`Probability` and `NonNegativeRate` newtypes replace bare `f32` rate
  fields** (ADR 0031) across `rlevo-evolution` config and operator signatures
  — `GaConfig`/`BinaryGaConfig`/`CgpConfig`/`GepConfig`, `GaCrossover`,
  `WritebackPolicy` fields now take these validated types instead of `f32`.
- **NEAT's `NodeId`/`InnovationId`/`SpeciesId` become opaque newtypes**
  (ADR 0032), no longer interchangeable with `u64` or each other; construct
  with `::new`, read with `.get()`.
- **`rlevo-evolution` state/params/genome structs lose their public fields**
  (issue #141 sweep) — `StrategyMetrics`, `CmaEsState`/`CmsaEsState`,
  `EsState`, `GepState`, `MemeticState`, the metaheuristic states
  (Abc/Bat/Cuckoo/Firefly/Gwo/Woa), the EDA states (CompactGenetic/
  UnivariateBernoulli/UnivariateGaussian), `HillClimbingParams`/
  `SimulatedAnnealingParams`, `NasGenome`/`NasParams`, `Species`/
  `TopologyGenome`, and `function_set::Symbol`'s inner id are now private (or
  `pub(crate)` for in-place-mutated NEAT types) behind accessors and
  validating constructors.
- **`Population::new` and related constructors now return
  `Result<Self, ConfigError>`** (ADR 0030), rejecting a zero-row/zero-column
  tensor instead of yielding an inhabitable-but-invalid population.
- **`ContinuousAction` gains a required `const COMPONENTS: usize`** (ADR
  0038, resolves #100) — the previous default `random()` sampled `Self::RANK`
  values instead of the flattened component count, so any multi-component
  rank-1 action (e.g. BipedalWalker's 4-dim action) panicked unconditionally.
  All 11 impls now declare `COMPONENTS` explicitly; no default is provided so
  the gap is a compile error, not a runtime one.
- **box2d `State` structs (bipedal_walker, car_racing, lunar_lander) are now
  encapsulated** (ADR 0039, resolves #117) — fields that used to be `pub`
  aliases over external Rapier handles are now `pub(crate)` behind
  `#[must_use]` accessors, and `is_valid()` now genuinely validates handle
  liveness, finiteness, and structural invariants instead of rubber-stamping
  `true`. `CarRacingState::current_tile` becomes `Option<usize>`.
- **`LunarLander`'s terminal reward is now overwritten, not accumulated**
  (resolves #122) — crash/out-of-bounds is a flat $-$100 and landing is a flat
  +100 (matching Gymnasium), replacing that step's shaping delta and control
  cost. Previously a hard crash could net a positive reward via Rapier's
  stiff-contact shaping spike; recorded LunarLander benchmark numbers will
  shift. `Running`/`Truncated` rewards are unchanged.
- **`SnapshotBase` gains `metadata: Option<SnapshotMetadata>`** (ADR 0042,
  resolves #128) — `SnapshotBase<R, ObservationType, RewardType>` now carries
  an optional `SnapshotMetadata` field and a fluent `#[must_use]
  with_metadata(self, SnapshotMetadata) -> Self` builder; `Snapshot::metadata()`
  is overridden on `SnapshotBase` to return it instead of the inherited `None`
  default. `running`/`terminated`/`truncated` now construct with `metadata:
  None`; attach metadata with a `.with_metadata(...)` tail. The two bespoke
  hand-rolled `impl Snapshot<1>` types collapse to type aliases over
  `SnapshotBase` — `LocomotionSnapshot<O>` (`rlevo-environments::locomotion::common`)
  and `LunarLanderSnapshot` (`rlevo-environments::box2d::lunar_lander::snapshot`) —
  so their type names are unaffected, but their constructors' metadata
  arguments move to the `.with_metadata()` tail (no `#[deprecated]` shim: a
  constructor cannot be deprecated-and-retained on a type that is now a
  foreign alias). This unblocks `TimeLimit` composition for all six
  previously-locked-out environments (4 locomotion + `LunarLanderDiscrete` /
  `LunarLanderContinuous`).

- **`MemoryEnv` and `GoToDoorEnv` config and observation surfaces change**
  (ADR 0043, resolves #109) — both environments claimed properties they did not
  have, and fixing them removes the config fields that caused the defect.
  - `MemoryConfig::swap_fork` is **removed**, and `MemoryConfig::new` changes
    arity: `new(size, max_steps, seed)` (was `new(max_steps, seed, swap_fork)`).
    `size` is a new field — odd and `>= 11`, rejected by `Validate` otherwise.
    Defaults are `size = 13`, `max_steps = 845` ($5\,\text{size}^2$), `seed = 0`.
    The default sits deliberately **above** the minimum: `11` is the smallest
    size at which the cue is unobservable from the fork (Invariant M), but it is
    also the size at which the cue-free corridor run collapses to a single cell,
    so it is the *weakest* recall task the layout supports. `13` gives a
    three-cell cue-free run for ~40% more step budget.
    A `swap_fork=…` key in a `MemoryConfig` config string is now an error, not
    a silently ignored no-op.
  - `GoToDoorConfig::target_color` is **removed**, and `GoToDoorConfig::new`
    changes arity: `new(size, max_steps, seed)` (was
    `new(size, max_steps, seed, target_color)`). The target is sampled per
    episode. `target_color=…` / `color=…` config-string keys are now errors.
  - **`GoToDoorEnv`'s observation and snapshot types change.** It no longer
    emits the shared `GridObservation` / `GridSnapshot`; it emits
    `GoToDoorObservation` (`[7, 7, 4]`) and `GoToDoorSnapshot`. Rank is still
    `3`, so `Environment<3, 3, 1>` is unchanged, but any code naming its
    `ObservationType` / `SnapshotType`, or feeding a $7 \times 7 \times 3$ model, must be
    updated. This is the grid family's only 4-channel observation.
  - Both configs pinned a quantity the environment is supposed to sample every
    episode; determinism for tests is served by the new `reset_with_seed` (ADR
    0029) instead, which exercises the real sampling environment.

- **`ContextualBanditObservation` closes its construction surface** (resolves
  #124) — the `pub context: usize` field is **private**; read it with the new
  `context()` accessor and build one with the fallible
  `ContextualBanditObservation::<C>::new(context) -> Result<Self, StateError>`,
  which rejects `context >= C` with `StateError::InvalidData`. The public field
  let a caller construct an out-of-range context that then panicked with an
  index-out-of-bounds inside `TensorConvertible::write_host_row`'s one-hot
  encoder — a panic on user-supplied data, which `docs/rules.md` §4 forbids.
  `Deserialize` is now hand-written and validates through the same constructor,
  so the identical hole is closed on the serde path (the wire format is
  byte-identical — a single `context` field — so existing persisted
  observations still load; an out-of-range one now errors instead of panicking
  later). The **`Default` derive is removed**: it yielded `context: 0`, which is
  out of range at `C == 0` and was the only construction path that skipped
  validation. `context < C` is now an invariant no public API can break.
- **`EnvironmentError` is now `#[non_exhaustive]` and gains a
  `StepAfterEpisodeEnd { status: EpisodeStatus }` variant** (ADR 0044, resolves
  #105). Downstream code can no longer `match` on `EnvironmentError`
  exhaustively — add a `_` arm. Calling `step()` after a snapshot whose
  `is_done()` is `true` now returns `Err(StepAfterEpisodeEnd { .. })` instead
  of silently continuing; the carried `status` says whether the episode ended
  by intrinsic MDP termination (`Terminated`) or wrapper-imposed truncation
  (`Truncated`). Any rollout loop that already breaks or resets on `is_done()`
  is unaffected — every loop in this workspace already did. A loop that stepped
  past termination was corrupting its own trajectory and now fails loudly;
  call `reset()` to start a new episode. So far only the `toy_text` family and
  the `TimeLimit` wrapper enforce this — the remaining environments are tracked
  in #289.
- **Every n-dimensional landscape constructor is now fallible and its `dim` is
  private** (resolves #110) — `Sphere::new(dim)` and its 14 siblings return
  `Result<Self, ConfigError>` instead of `Self`, rejecting a degenerate `dim`
  at construction via the ADR 0026 `config::nonzero` / `config::at_least`
  helpers, exactly as ADR 0030 did for `Population`. Ten landscapes require
  `dim >= 1` (`Sphere`, `Rastrigin`, `Ackley`, `Griewank`, `Schwefel`,
  `Alpine1`, `Deb1`, `Needle`, `Michalewicz`, `Penalized1`); four require
  `dim >= 2` because their sum runs over adjacent coordinate pairs and is empty
  at `n = 1` (`Rosenbrock`, `RosenbrockFlat`, `Eggholder`,
  `LunacekBiRastrigin`); `ConcatenatedTrap::new` requires both `num_blocks` and
  `block_size` to be non-zero and their product to not overflow `usize`.
  Migration: `Sphere::new(d)` becomes `Sphere::new(d).expect("dim >= 1")` at a
  setup boundary (`main`, a test), or `?` where a `Result` is already threaded.
  The `dim` field is no longer `pub` — read it through the new
  `#[must_use] pub const fn dim(&self) -> usize`, and construct through `new`
  rather than a struct literal. `new` is also no longer `const`; no `const` or
  `static` landscape item existed in the workspace, so nothing else moves. No
  persisted data is affected — landscapes carry no serialized form.

### `rlevo-core`

**Added**

- `Observable<OR>` projection trait decoupling observation tensor order from
  state rank, for modality-changing POMDPs such as a pixel-over-compact-state
  environment (ADR 0019); `Environment<R, SR, AR>` permits `R != SR`.
- `config::Validate` trait with `ConfigError` and check helpers
  (`positive`/`in_range`/`ordered`/`distinct`/`nonzero`/`at_least`) as the
  shared, fail-fast hyperparameter-validation convention (ADR 0026); adopted
  by config structs across `rlevo-evolution`, `rlevo-reinforcement-learning`,
  and `rlevo-hybrid`.
- `Bounds<f32>` — validated-by-construction inclusive `[lo, hi]` range newtype
  (rejects `lo > hi` and NaN) replacing raw `(f32, f32)` pairs across
  range-shaped config/state fields (ADR 0027).
- `stack_to_tensor` host-row batch-conversion seam: `TensorConvertible` now
  derives `to_tensor` from a `row_shape`/`write_host_row` primitive so a
  batch uploads as one `Tensor::from_data` instead of per-item transfers +
  `cat` (ADR 0028); migrated across ~27 impls.
- `Probability` ([0,1]) and `NonNegativeRate` (finite, $\geq$0) validated newtypes
  (ADR 0031).
- Public `splitmix64` mixer, promoted from a duplicated private copy (ADR
  0033).
- `EnvironmentError::Config(#[from] ConfigError)` variant (ADR 0040) — gives
  reset-time config-domain failures (e.g. invalid terrain roughness) one
  shared, structured error channel instead of a panic.
- `EnvironmentError::StepAfterEpisodeEnd { status }` variant (ADR 0044) — a
  structured channel for a *sequencing* fault, kept distinct from
  `InvalidAction` because the action is legal and only the call order is
  wrong. `Environment::step`'s rustdoc now states the post-terminal contract
  normatively, with a migration note disclosing which environments do not yet
  enforce it (#289).

**Fixed**

- Environments re-seeded their RNG from `config.seed` inside `reset()`,
  replaying bit-identical episode noise instead of drawing fresh randomness;
  swept across all 11 stochastic environments so the persistent RNG stream
  now advances across resets (seeding happens once, at construction). New
  inherent `reset_with_seed` gives deterministic single-episode replay (ADR
  0029). Successive episodes now differ where they previously repeated.

**Changed**

- `SnapshotBase` struct gains a `pub metadata: Option<SnapshotMetadata>` field
  and a `with_metadata` builder; `Snapshot::metadata()` is now overridden on
  `SnapshotBase` (ADR 0042).

### `rlevo-environments`

**Added**

- `PixelGridEnv` — first production consumer of `Observable<OR>`, projecting a
  compact rank-1 grid latent into a rank-3 `[20, 20, 3]` RGB image (ADR 0020).
- `SantaFeAntEnv` — canonical GP/POMDP benchmark: artificial-ant trail
  following with a one-bit `food_ahead` percept on a $32 \times 32$ toroidal grid, plus
  a structured render path and optional `AsciiRenderable` debug helper.
- Three-tier benchmark landscape function suite (unimodal / multimodal /
  deceptive) for evolutionary-algorithm evaluation.
- `TensorConvertible` impls for `BipedalWalkerObservation` and
  `CarRacingObservation`, previously missing/self-contradicting and blocking
  DRL usage of both environments entirely (resolves #116).
- `GoToDoorObservation` (`[7, 7, 4]`), `GoToDoorSnapshot`, and the consts
  `MISSION_CHANNEL`, `GO_TO_DOOR_OBS_CHANNELS`, `DOOR_COUNT` — re-exported from
  `grids` alongside `GoToDoorEnv` (ADR 0043).
- `MemoryEnv::reset_with_seed`, `MemoryEnv::cue`, `MemoryEnv::size`, and
  `GoToDoorEnv::reset_with_seed`, `GoToDoorEnv::doors` — the accessors a
  scripted oracle or a replay needs now that both envs sample per episode.
- `episode::EpisodeGuard` — the reusable post-terminal guard env authors hold
  on their struct (ADR 0044). It stores an `EpisodeStatus`, never a
  `done: bool`, so termination keeps a single source of truth (`docs/rules.md`
  §10). Call `check()?` as the first statement of `step()`, `record()` the
  emitted status on a single exit path, and `reset()` it once a reset has
  actually succeeded.
- **`RecordedEnvFamily` now covers every built-in environment** (resolves #126)
  — `bench::family` previously carried impls for only six envs, so
  `RecordingConfig::for_env::<Pendulum>(seed)` simply did not compile and a
  driver had to fall back to `RecordingConfig::new(EnvFamily::Classic, seed)`.
  That literal is exactly the footgun the trait exists to remove: it can
  disagree with the env being recorded, which compiles fine and silently emits
  the wrong report-tier adapter. The remaining classic, bandit, grid, toy-text,
  `box2d`, and locomotion envs now carry impls, as does `TimeLimit<E>` (it
  forwards its inner env's family, so wrapping an env in a step cap no longer
  loses it). The bandits are generic over their arm count, so the impls are
  too — `TenArmedBandit` is a transparent alias for `KArmedBandit<10>` and is
  covered by the generic impl rather than one of its own.

**Fixed**

- **Two `DynamicObstacles` balls could merge into a single cell** (resolves
  #125) — `move_obstacles` decides every obstacle's target against a stable
  *pre-move* snapshot of the grid and only then applies the moves, so two
  obstacles adjacent to the same free cell each saw it as empty and both took
  it. The merged pair left a duplicate entry in `obstacles()` while the grid
  drew only one ball, so the environment's difficulty contract — `N`
  *independent* hazards — silently decayed toward fewer, and the tracked
  obstacle list disagreed with the rendered grid. The existing tests missed it
  because the defect is arithmetically unreachable at the default
  `num_obstacles = 1`, and no test drove a multi-obstacle episode far enough
  for two random walks to contend for one cell. Obstacle targets are now
  reconciled in index order against a claimed set: the first obstacle to claim
  a cell keeps it, and any later obstacle whose draw lands on a claimed cell
  stays at its old position — the standard vertex-conflict rule, and the same
  no-merge guarantee Farama Minigrid gets from its `place_obj` rejection loop.
  The agent's cell is claimed like every other, so exactly one obstacle can
  collide with the agent on a step (the $-$1.0 terminal collision is unchanged);
  `obstacles()` positions are now pairwise distinct throughout any episode
  driven per the `Environment` contract (`reset` → `step` until `done` →
  `reset`), including on the terminal collision step. (Stepping *past* a
  terminal snapshot without resetting still desyncs the tracked obstacles from
  the grid; that is the grids family's separately tracked missing
  post-terminal-`step` guard, not a property of this fix.) **Note for anyone
  comparing against earlier runs:** multi-obstacle seeded trajectories shift, so `num_obstacles >= 2`
  baselines from before #125 are not comparable. `num_obstacles = 1` is
  bit-for-bit unchanged — a conflict is impossible with one obstacle, and each
  obstacle still consumes exactly one RNG draw per step.
- **A landscape's search box could exclude its own global optimum** (resolves
  #113, ADR 0045) — `bounds()` returns a single `(lo, hi)` pair that every
  consumer applies to *each* coordinate, so for a landscape whose true domain is
  a rectangle the only correct value is the **square hull** of that rectangle.
  `Branin` instead returned the $x_1$ range `(-5, 10)`, and `Trefethen` the $x_2$
  range `(-4.5, 4.5)`. Branin's box therefore **excluded the certified global
  minimum $(-\pi, 12.275)$** outright — $x_2 = 12.275 > 10$, so no search
  constrained to `bounds()` could ever reach one of its three equal optima, and
  a run that never found it looked like an algorithm that had converged rather
  than a box that was wrong. `Trefethen` clipped $x_1 \in [-6.5, 6.5]$ to $\pm 4.5$.
  Both now return the hull (`(-5, 15)` and `(-6.5, 6.5)`); `Bukin6` had this
  right already and is now the documented model. The existing tests missed it
  because they only ever asserted that `evaluate` returns `f*` **at** each
  optimum — never that `bounds()` could **reach** it. That gap is now closed by
  two obligations tested on every 2-D landscape: **O1**, the box contains every
  certified optimum on every axis (this is the test that catches #113), and
  **O2**, the box contains no point beating `f*` — the guard that makes widening
  a box safe rather than a silent way to invent a better optimum. Both widenings
  are provably safe: Branin's $f^* = 10/(8\pi)$ is the global infimum over all of
  $\mathbb{R}^2$, and any point beating Trefethen's `f*` must lie within radius $\approx$0.817 of
  the origin. **Note for anyone comparing against earlier runs:** Branin and
  Trefethen results are now obtained over a larger box, so their baselines shift
  and are not comparable to pre-#113 numbers.
- **The Sphere showcase was running Rastrigin** — `sphere_showcase.rs` imported
  and constructed `Rastrigin`, not just mislabelled its title, so the example
  advertised as the convex-bowl baseline was in fact demonstrating a multimodal
  landscape. It now runs `Sphere` and converges to `~1e-16`, as its own docs
  promise.
- **A zero-dimensional landscape reported itself as *solved*** (resolves #110) —
  every n-D landscape constructor accepted `dim == 0` unchecked, and the
  resulting evaluator did not fail: it lied. `Sphere`, `Rastrigin`, `Alpine1`,
  `Schwefel`, `Needle` and `Griewank` evaluated over an empty slice and returned
  their own **global optimum**, so a misconfigured run read as converged —
  `Griewank` via $\text{sum} - \text{prod} + 1 = 0 - 1 + 1 = 0$, where the empty product is
  `1`. `Ackley` and `Deb1` divided by `n` and returned `NaN`, and
  `Penalized1` was worse still — `y[0]`
  indexed an empty `Vec` and `self.dim - 1` underflowed `usize`, panicking in
  debug but *wrapping* in release. `ConcatenatedTrap` accepted a zero
  `block_size`, where `chunks_exact(0)` panicked with std's anonymous "chunk
  size must be non-zero" and an all-zeros genome scored the optimum.
  `LunacekBiRastrigin` was the sharpest case: its `dim >= 2` assert lived inside
  `evaluate`, but the *public* `s()` and `mu2()` accessors bypass `evaluate`
  entirely, and below `n = 2` the depth-scaling parameter
  $s = 1 - 1/(2\sqrt{n+20} - 8.2)$ goes non-positive ($s(1) \approx -0.036$), making
  $\text{mu2} = -\sqrt{(\mu_1^2 - d)/s}$ a silent `NaN` that no assert could reach. The
  existing tests missed all of this because they only ever constructed
  *sensible* dimensions, and — per ADR 0034 — the fitness-hygiene chokepoint
  maps $\text{NaN} \to -\infty$, so even the NaN cases surfaced as "the optimizer failed to
  converge" rather than "the landscape is misconfigured". The guard now lives at
  construction, where it is unreachable-by-design rather than merely asserted,
  and a table-driven regression test pins all 15 constructors so a future
  landscape cannot land unguarded.
- **Post-terminal `step()` silently resurrected a finished episode across the
  whole `toy_text` family** (ADR 0044, resolves #105) — no environment tracked
  terminality, so a `step()` after a terminal snapshot kept mutating state.
  This was not a benign no-op. In `CliffWalking` the goal `(3, 11)` sits
  *adjacent to the cliff*, so a post-terminal `Left` landed on `(3, 10)`,
  teleported the agent back to the start, and emitted $-$100 on a **`Running`**
  snapshot — a finished episode brought back to life with a corrupted
  trajectory. In `Blackjack` a post-terminal `Hit` kept pushing cards onto the
  player's hand, and `hand_value` summed them into a `u8`: ~26 ten-valued cards
  overflowed it, panicking in debug and *wrapping* in release, where a wrapped
  sum (260 → 4) re-entered the valid range and emitted a nonsense non-terminal
  reward. `FrozenLake` walked the agent back off a hole or goal tile; `Taxi`
  kept driving after a completed dropoff. The existing tests missed all of this
  because every one of them stopped at the terminal snapshot — the bug lived
  entirely past the point the suite bothered to look. `hand_value` now
  accumulates in a `u16` and saturates, so even an unreachable oversized hand
  classifies as a bust instead of panicking.
- **`TimeLimit` manufactured a second terminal snapshot after truncation**
  (ADR 0044, resolves #105) — the wrapper delegated to the inner environment
  *before* stamping `Truncated`, so the inner env never learned it had been
  truncated and no guard it held could fire. A post-truncation `step()` mutated
  the inner env and returned a fresh, fabricated `Truncated` snapshot. The
  wrapper now owns its own guard and checks it *before* delegating; any wrapper
  that synthesizes a terminal status must do the same (ADR 0044).
- **Rapier `user_force`/`user_torque` were never cleared after a physics
  step** (ADR 0037, resolves #98) — despite rapier2d/3d 0.32's doc comment
  claiming auto-clear, forces/torques silently accumulated across steps for
  any env driving control via `add_force`/`add_torque`, corrupting control
  dynamics in a way existing determinism tests could not detect. Now cleared
  once per integration step; `bipedal_walker` (motor-driven) is unaffected.
- **`bipedal_walker`'s joint angle/speed observations were dead** (resolves
  #119) — angle read a build-time-constant local anchor and speed was
  hardcoded to `0.0`, so 8 of 24 observation dims carried no posture
  information and no policy could learn to walk; now reads live joint state.
  `with_config` also silently ignored `config.terrain`, always building flat
  ground regardless of the Rough/Hardcore preset — now dispatches correctly.
- **`HardcoreTerrain` could generate invalid geometry** (resolves #120) — a
  non-monotonic terminal point, a spawn pad that didn't span the spawn point,
  and a panic on negative/NaN roughness. Terrain fields are now private with
  validating constructors; invalid roughness now surfaces as
  `EnvironmentError::Config` instead of panicking.
- **`car_racing`'s reward and termination were miscalibrated** (resolves
  #121) — the default per-tile reward was calibrated to a phantom 200-tile
  track (the generator actually produces 60), understating a full-lap payout
  by ~$3.5\times$; the config field is renamed `lap_reward` (default 1000) and
  per-tile reward is now derived from it. The per-step progress scan also
  marked only the single nearest tile, letting a fast car skip tiles and
  making the 95%-lap-complete termination unreachable; replaced with a
  bounded contiguous forward sweep.
- **`car_racing`'s 27 KB pixel framebuffer was deep-copied ~3–$4\times$ per step**
  (resolves #115) — `Rasterizer::take_pixels()` now moves the buffer out and
  it's stored as `Arc<[u8; N]>` instead of `Box`, dropping the hot path to
  one copy plus atomic-refcount clones.
- **`lunar_lander`'s crash termination was unreachable** (resolves #122) —
  gated on `pos.y < 0.1`, a height the hull collider never reaches (it rests
  at $y \approx 0.78$), so crashes never terminated the episode; replaced with a
  hull-ground contact query matching Gymnasium's `game_over` semantics.
- **Locomotion `rapier3d` backend's `apply_joint_torque` was
  `unimplemented!()`** (ADR 0041, resolves #123) — now dispatches by joint
  kind and returns `Result<(), BackendError>`; `contact_force`'s wrench sign
  was also inverted (Rapier applies contact impulses along `-normal`), which
  produced a spurious ~675 N permanent internal wrench on jointed neighbors —
  fixed and jointed-neighbor contacts are now disabled for MuJoCo parent-child
  filter parity.
- `mountain_car`/`acrobot`/`cartpole` action decoders panicked on a NaN
  policy logit via `partial_cmp().unwrap()`; routed through a NaN-safe argmax
  helper that falls back to index 0.
- **`MemoryEnv` now actually requires memory** (ADR 0043, #109). The cue was a
  compile-time constant (`Key(Yellow)`), the stored RNG was never read, and the
  reward was keyed to a coordinate independent of the cue — a reactive
  feedforward policy solved it outright. The cue type and the fork order are now
  drawn from a live persistent RNG each episode, all three objects are green so
  colour cannot leak the answer, `match_pos()` is derived from the sampled cue,
  and the layout is size-configurable on the canonical Minigrid geometry with a
  `Validate`-enforced `size >= 11` (Invariant M: with no occlusion in
  `egocentric_view`, only distance can hide the cue from the fork). A reactive
  policy is now capped at chance on the binary fork.
- **`GoToDoorEnv`'s mission now reaches the policy** (ADR 0043, #109). The
  instruction previously existed only on the env — `mission()` had zero callers
  workspace-wide — so simply sampling the target (what #109 asked for) would have
  made the task unsolvable at 25%. The mission colour is now broadcast into
  channel 3 of every observation cell, in the same ordinal encoding
  `Entity::color_u8` uses for perceived door colours, so a network can learn
  equality between the two. The four door colours are rejection-sampled distinct
  per episode and the fixed Red=North / Green=East / Blue=South / Yellow=West map
  is gone.
- Both envs re-seeded their RNG from `config.seed` inside `reset()`, violating
  ADR 0029 — harmless only because the RNG was never read, and a live landmine
  the moment sampling was added. Both re-seed lines are deleted; `reset()` draws
  from the persistent stream and `reset_with_seed` covers deterministic replay.
- **`ContextualBandit`'s ASCII render no longer transposes its arm and context
  counts** (#124). The `AsciiRenderable` impl was declared
  `impl<const K, const C> … for ContextualBandit<K, C>` while the struct is
  `ContextualBandit<C, K>`, so inside the impl `K` was bound to the context
  count and `C` to the arm count and the `"Contextual (K=…, C=…)"` label printed
  them backwards: `ContextualBandit<10, 4>` (10 contexts, 4 arms) rendered as
  `K=10, C=4`. Only the labels lied — the arm-mean lookup and `best@ctx` are
  indexed positionally and were always correct — and no test asserted on the
  label text, so the existing suite could not catch it. The impl now matches the
  struct's `<C, K>` order (as `Display` already did) and a regression test pins
  the labels to the const generics.

**Changed**

- `LocomotionSnapshot<O>` and `LunarLanderSnapshot` are now type aliases over
  `SnapshotBase` instead of hand-rolled `Snapshot` impls; construction moves
  metadata onto a `.with_metadata(...)` builder call (ADR 0042).
- `grids_solvable` integration tests for `MemoryEnv` and `GoToDoorEnv` are now
  **seed-driven oracles**: they read the sampled cue / mission back from the env
  after `reset` and derive the script, across a range of seeds. The old
  hard-coded scripts ("walk north to the Red door", "the match is on the top
  fork") encode answers that are now per-episode random — they would pass by luck.
- `Direction` moved out of `grids::core` to a crate-level module so non-grid
  classic environments (e.g. `SantaFeAntEnv`) don't depend on the Minigrid
  framework; `grids::core` re-exports it for source compatibility.
- Range-shaped config/state fields across the crate adopted `Bounds` in place
  of raw `(f32, f32)` pairs (ADR 0027).

### `rlevo-evolution`

**Added**

- Memetic algorithms — `LocalSearch<B>` trait (hill-climb, random-restart,
  simulated-annealing-style, pattern search) and `MemeticWrapper<B, S, L, F>`
  refining offspring inside `tell` (ADR 0016).
- Estimation-of-distribution algorithms — `ProbabilityModel<B>` trait and
  generic `EdaStrategy<B, M>` with four models (UMDA, PBIL, cGA, MIMIC, ADR
  0017), plus a fifth, `BayesianNetwork` (BOA), using BIC-scored greedy
  structure learning (ADR 0018).
- Co-evolutionary algorithms module — cooperative/competitive coupled-
  population evolution.
- Neuroevolution: weight-only evolution of Burn `Module` weights, bounded
  architecture NAS via enum-dispatched module variants, interpreted NEAT with
  speciation, and a tensorized/GPU-accelerated NEAT batch evaluator that
  forward-passes a whole population on-device (the interpreted path remains
  the numerical-parity oracle).
- Gene Expression Programming (GEP).
- CMA-ES and CMSA-ES strategies — host-side Jacobi eigensolver + Cholesky,
  no external linear-algebra dependency (ADR 0021).
- `proptest` adopted as a dev-dependency for input-space invariant testing
  (roundtrips, shape/length invariants, no-panic/no-NaN, `Validate`
  accept/reject boundaries), complementing rather than replacing seeded-
  `StdRng` example tests; all algorithm randomness still routes through
  `seed_stream` (ADR 0029) — proptest's own PRNG never touches Burn (ADR
  0036).

**Fixed**

- A central fitness-hygiene chokepoint sanitizes NaN/Inf fitness (NaN → -inf,
  +inf → `f32::MAX`) before every `Strategy::tell` inside
  `EvolutionaryHarness::step` (ADR 0034), closing holes previously found
  independently in EDA probability models (#129), GEP (#130), `local_search`,
  `ep`/`es_classical` sigma self-adaptation, `gp_cgp`'s uninitialized-vs.
  sanitized parent fitness, GWO's leader selector, and the non-harness NEAT /
  ArchNAS / coevolution driver seams.
- CMA-ES/CMSA-ES numerical stability: a NaN Cholesky pivot could return a
  poisoned factor past the existing guard; `sigma_i` could underflow to `0.0`
  and poison the rank-$\mu$ blend via `0/0`; a generation with fewer than `mu`
  finite fitness values could corrupt the rank-$\mu$ update; rank-$\mu$ covariance
  accumulation could drift a few ULPs off symmetric under float
  non-associativity (resolves #241, closed by a new proptest property).
- `gp_cgp` (Cartesian GP) panicked on an empty candidate pool or an empty
  fitness batch (`lambda == 0`), and an `Inf` fitness sentinel could collapse
  the $(1+\lambda)$ loop; all three now degrade gracefully.
- `memetic.rs` had a NaN-selection bug in hall-of-fame/coverage selection
  (fitness now sanitized before `total_cmp`) and a per-row writeback upload
  that's now coalesced per contiguous covered-index run.
- Metaheuristics gained algorithm-specific divergence/overflow guards
  (resolves #156): WOA clamps its spiral exponent before `exp()`; Firefly
  derives `gamma` from the bounds extent instead of a hardcoded constant;
  Bat clamps velocity like PSO's `v_max`; Cuckoo folds a non-finite Lévy
  denominator to `0`; ACO_R falls back to uniform weights on a non-finite
  weight sum.
- `aco_r`/`firefly` panicked when `genome_dim == 1` — Burn's `squeeze::<2>()`
  strips every size-1 axis, collapsing rank below 2; fixed via axis-targeted
  `squeeze_dim` (resolves #233).
- `Normal::new(...).expect(...)` Gaussian sampling could abort evolution on a
  non-finite `std`; replaced with a NaN-safe sampling module that falls back
  to `mean` (resolves #145).
- Weight-only/NEAT neuroevolution's `ModuleReshaper` could desync between the
  strategy's reshaper and a second, convention-only instance on template
  drift; `ModuleReshaper` is now `Clone` and shared (resolves #157).
- Crate-wide sweep replacing `.unwrap_or_default()` / bare `.unwrap()` on
  tensor host-reads with `.expect(...)` — a dtype/device transfer failure
  previously substituted an empty `Vec` silently, surfacing generations later
  as a misleading out-of-bounds panic (resolves #136).

**Changed**

- Duplicated per-algorithm argmax/tournament-selection helpers (10+ copies)
  consolidated into shared `ops::selection` functions.
- `PopulationObserver` dispatch wrapped in `catch_unwind` — a panicking
  observer no longer aborts the run.
- `InterpretedPhenotype::new` rewritten from $O(n^2)+O(n e)$ to $O(n+e)$; `forward`'s
  per-column input clone cut from $O(I^2 B)$ to $O(I B)$ — no behavior change,
  removes a performance cliff on larger genomes.

### `rlevo-hybrid`

**Added**

- `StatefulPolicy<B, E>` trait (`type Hidden`, `reset`, `act`) so recurrent/
  memory policies are first-class in `RolloutFitness`, plus a `ReactivePolicy`
  blanket convenience for Markov (stateless) policies (ADR 0025).

### `rlevo-benchmarks`

**Changed**

- Record schema **v6 → v7**: `RunManifest` gains `objective_sense` (ADR 0023).

### Infrastructure

**Added**

- CI: `rlevo-environments` feature-orthogonality check — `cargo check
  --no-default-features --features box2d` and `--features locomotion` run in
  isolation to catch a type gated behind only one of the two orthogonal
  features silently breaking the other (`.github/workflows/crate-tests.yml`).
- `rustfmt.toml` added; `cargo fmt --all --check` is now enforced in CI.
- `rlevo-test-support` — dev-only, unpublished crate consolidating duplicated
  RL integration-test fixtures (ADR 0024).

**Changed**

- CI toolchain-install steps reconciled with `rust-toolchain.toml` (redundant
  explicit installs removed; the pin auto-installs on first cargo/rustc
  invocation).
- Long-running RL integration tests (DQN, C51, QR-DQN, PPO, PPG, DDPG, TD3,
  SAC) gated behind manual/weekly CI runs instead of the default suite.
- `docs/rules.md` codifies: NaN-safe fitness comparison (sanitize-then-
  `total_cmp`), the host-RNG `seed_stream` seeding convention — sample once
  at construction, never re-seed in `reset()` (ADR 0029), a CI grep guard
  against `unwrap_or_default()` masking tensor host-read failures (ADR 0028),
  the state/params/genome struct-field-encapsulation convention, and a rule
  that deferred work must be filed as a GitHub issue before the deferring
  change lands.
- 28 new ADRs (0016–0043) recording the design decisions above; see
  [`docs/adr/README.md`](docs/adr/README.md) for the annotated index.

---

## [0.2.0] – 2026-06-07

### Breaking changes

- **`DIM` → `RANK`** — the const generic parameter on `State<D>`, `Observation<D>`, `Action<D>`, and `Environment<D, SD, AD>` is renamed to `RANK` (or `R`, `SR`, `AR` at usage sites) across all crates. Update any downstream `impl State<D>` / `impl Environment<D, …>` declarations accordingly.
- **`fn new` removed from `Environment` trait** (ADR 0011) — construction is no longer part of the shared trait contract. Replace call sites with the new `ConstructableEnv` factory trait or a concrete `new` method.

### New crates

- **`rlevo-examples`** — heavy visualisation, recording, and report examples extracted from the `rlevo` umbrella (ADR 0012). Lightweight environment/algorithm examples stay in `crates/rlevo/`.
- **`rlevo-metrics-registry`** — wasm32-compatible leaf crate that owns the canonical metric descriptor list (`CANONICAL_METRICS`, `MetricDescriptor`, domain grouping). Eliminates the hand-copied duplicate that previously existed between `rlevo-benchmarks` and `rlevo-benchmarks-report-client` (ADR 0015).
- **`rlevo-benchmarks-report-client`** — Leptos/WASM static-HTML post-run report viewer. Served from an embedded `axum` server. Shares the metric registry with `rlevo-benchmarks` without pulling in `burn` or `rand`.

### Dependency upgrades

- **burn** `0.20.0` → `0.21.0`; migrated `ndarray` backend to the new `flex` backend.
- **rand** `0.9.x` → `0.10.1`, **rand_distr** → `0.6.0`.

### `rlevo-core`

**Added**

- `ConstructableEnv` factory trait — standalone `fn new(render: bool) -> Self` replacement for the removed `Environment::new` (ADR 0011).
- `StyledFrame`, `StyledLine`, `StyledSpan`, `SpanStyle`, `Color`, `Modifier`, semantic `palette` module, and `AsciiRenderable`/`AsciiRenderer` hoisted from `rlevo-environments::render` into `rlevo-core::render` (ADR 0009). Import paths inside `rlevo-environments` are preserved via a re-export shim.

**Changed**

- `AsciiRenderable` demoted from a required library invariant to an optional debug helper; implementing it is no longer implied by `Environment` (ADR 0013).

### `rlevo-environments`

**Changed**

- Render types (`StyledFrame`, `AsciiRenderable`, etc.) re-exported from `rlevo-core::render`; originals removed (ADR 0009).
- `Environment::new` removed; each environment exposes its own `new` constructor and may opt into `ConstructableEnv` (ADR 0011).

### `rlevo-evolution`

**Changed**

- All EA algorithms and shared ops (`selection`, `crossover`, `mutation`, `replacement`) now draw random values through `seed_stream` on the host CPU rather than calling `B::seed + Tensor::random`, eliminating the process-wide RNG mutex contention that caused non-determinism in parallel tests.
- `SharedPopulationObserver` unified to `parking_lot::Mutex` (was split between `std::sync` and `parking_lot` lock types, causing type mismatches in recording examples) (ADR 0010).

### `rlevo-reinforcement-learning`

**Added**

- `polyak_update` hoisted as a shared utility function available to all RL algorithm crates.

### `rlevo-benchmarks`

**Added**

- Record schema **v6** (`FORMAT_VERSION` bumped `5 → 6`, ADR 0014):
  - Expanded `CANONICAL_METRICS` (explained variance, per-iteration episode-return statistics, DQN/SAC loss terms) — list now owned by `rlevo-metrics-registry`.
  - Typed run-provenance fields on `RunManifest`: algorithm name, crate versions, git ref, device, seed count, success threshold.
  - `EpisodeKind { Training, Evaluation }` field in episode headers.
  - Episode wall-clock duration as a terminal metric.
  - `checkpoints: Vec<CheckpointRef>` seam for deep-RL Burn-`Recorder` model files (EA runs unaffected).
- Metrics-only live `ratatui` TUI replaces the earlier three-tier visualisation plan (ADR 0013 supersedes ADR 0008); no environment render panel in the TUI.

**Changed**

- `CANONICAL_METRICS` constant moved to `rlevo-metrics-registry`; `rlevo-benchmarks` re-exports it for back-compat.

### `rlevo-benchmarks-report-client`

**Added**

- Interactive post-run static HTML report (Leptos + WASM):
  - Min/max downsampling for long metric series (ADR 0013 / M8.2).
  - Multi-seed mean $\pm$ std band aggregation.
  - Hover crosshair with exact raw-value tooltip.
  - Per-panel SVG export buttons.
  - Step / episode / wall-clock x-axis toggle for episode panels.
  - Eval/training split via `EpisodeKind` in the episode index and table badge.
  - Landscape heatmap background for EA optimisation landscape runs.
  - Diversity-threshold guideline line with breach-pulse highlight.
  - Strip-plot overlay toggle on the population box-plot panel.

### `rlevo` (umbrella)

**Changed**

- Lightweight examples retained; heavy viz/record/report examples migrated to `rlevo-examples` (ADR 0012).

### Infrastructure

**Added**

- GitHub Actions CI: integration-test matrix (Linux $\times$ stable toolchain) and weekly full-workspace test run.
- `BACKEND_LOCK` per-binary synchronisation for wgpu-backed integration tests; removes the previous `--test-threads=1` requirement.

---

## [0.1.0] – 2026-04-28

Initial alpha release. All crates are published together at the same version.

### `rlevo-core`

**Added**

- `State<D>` / `Observation<D>` traits for typed, const-generic environment state and agent perception.
- `Action<D>` trait hierarchy (`DiscreteAction`, `ContinuousAction`, `MultiDiscreteAction`, `MultiBinaryAction`) for compile-time action-space safety.
- `Environment<D, SD, AD>` trait with `reset` / `step` / `render` contract; `Snapshot<D>` trait with `SnapshotBase<D, O, R>` concrete type.
- `Reward` trait with `ScalarReward` and `VectorReward` implementations.
- `TensorConvertible<B, D>` bridge trait for lifting state/action types onto Burn tensors.
- `Agent` and `BenchableAgent` traits for uniform agent interaction.
- `FitnessEvaluable` and `Landscape` traits for benchmarking evolutionary algorithms.
- `BenchEnv`, `BenchError`, `BenchStep`, `Metric`, `MetricsProvider`, and `SeedStream` (moved from `rlevo-benchmarks` per ADR-0004).
- `util::seed` — deterministic `SeedStream` for reproducible multi-run experiments.
- `EnvironmentError` and `StateError` error types with `thiserror` derives.

### `rlevo-environments`

**Added**

- **Classic control** — `CartPole`, `MountainCar`, `MountainCarContinuous`, `Pendulum`, `Acrobot`.
- **Bandits** — `KArmedBandit<K>`, `ContextualBandit`, `NonStationaryBandit`, `AdversarialBandit`.
- **Toy text** — `Blackjack`, `CliffWalking`, `FrozenLake`, `Taxi`.
- **Gridworlds** (MiniGrid-style) — `Empty`, `DoorKey`, `Memory`, `FourRooms`, `Crossing`, `LavaGap`, `MultiRoom`, `Unlock`, `UnlockPickup`, `GoToDoor`, `DistShift`, `DynamicObstacles`; shared `GridCore` (grid, entity, action, direction, observation, render, reward, dynamics).
- **Box2D physics** (`box2d` feature, rapier2d) — `BipedalWalker`, `LunarLander` (discrete and continuous action spaces), `CarRacing`.
- **Locomotion** (`locomotion` feature, rapier3d) — `Reacher`, `Swimmer`, `InvertedPendulum`, `InvertedDoublePendulum`.
- **Games** — `Chess` (full move generation and board state), `ConnectFour`.
- **Optimisation landscapes** — `Sphere`, `Ackley`, `Rastrigin` for benchmarking evolutionary algorithms.
- **Wrappers** — `TimeLimit` wraps any `Environment` with an episode step cap.
- **Bench adapter** (`bench` feature) — `BenchAdapter` and preset `Suite` factories to drive any environment from `rlevo-benchmarks`.
- ASCII render backend for text-based environments.

### `rlevo-evolution`

**Added**

- `Strategy<B>` pure trait (`init` / `ask` / `tell` / `best`) — stateless, parallelism-friendly, trivially checkpointable.
- `EvolutionaryHarness<B, S, F>` — wraps any `Strategy` as a `BenchEnv`.
- `BatchFitnessFn` trait with `FromFitnessEvaluable` adapter.
- `GenomeKind` enum (`RealValued`, `Binary`, `Integer`, `Program`).
- **Classical families** — `GeneticAlgorithm` (real-valued, SBX crossover + polynomial mutation), `BinaryGeneticAlgorithm` (one-point/uniform crossover + bit-flip mutation), `EvolutionStrategy` (`(1+1)`, $(1+\lambda)$, $(\mu,\lambda)$, $(\mu+\lambda)$ with self-adaptive $\sigma$), `EvolutionaryProgramming` (Gaussian perturbation + tournament), `DifferentialEvolution` (Rand/1/Bin, Best/1/Bin, CurrentToBest/1/Bin), `CartesianGeneticProgramming` (symbolic regression via CGP graph).
- **Metaheuristics** — `ParticleSwarmOptimization`, `AntColonyOptimizationReal`, `AntColonyOptimizationPermutation`, `ArtificialBeeColony`, `FireflyAlgorithm`, `BatAlgorithm`, `CuckooSearch` (Lévy flights via Mantegna), `GreyWolfOptimizer`, `SalpSwarmAlgorithm`, `WhaleOptimizationAlgorithm`.
- **Genetic operators** (`ops`) — selection (tournament, roulette, rank, SUS, elitism, NSGA-II crowding), crossover (uniform, one-point, multi-point, SBX, BLX-$\alpha$, intermediate), mutation (Gaussian, uniform, polynomial, bit-flip, inversion), replacement (generational, steady-state, elitist, comma, plus).
- **Custom CubeCL kernels** (`custom-kernels` feature) — fused pairwise-attract (Firefly large-N path) and fused Lévy-flight (Cuckoo/Bat) kernels; pure-tensor fallbacks used when feature is off.
- `PopulationState` tensor wrapper; `ShapingFn` fitness shaping (linear rank, exponential rank, truncation).

### `rlevo-reinforcement-learning`

**Added**

- **Replay memory** — `PrioritizedExperienceReplay` (uniform-sampling mode in v0.1.0); `TrainingBatch` typed container.
- **Experience** — `ExperienceTuple` (s, a, r, s', done), `History` trajectory buffer.
- **Metrics** — `AgentStats` (per-step), `PerformanceRecord` (per-episode).
- **DQN** — `DqnModel`, `DqnAgent`, `DqnTrainingConfig`; $\epsilon$-greedy exploration schedule; Double-DQN target option.
- **C51** — `C51Model`, `C51Agent`, `C51TrainingConfig`; Bellman projection onto N-atom support; categorical cross-entropy loss.
- **QR-DQN** — `QrDqnModel`, `QrDqnAgent`, `QrDqnTrainingConfig`; quantile Huber loss; no `[v_min, v_max]` required.
- **PPO** — `PpoAgent`, `PpoTrainingConfig`, `RolloutBuffer`, GAE advantages, `CategoricalPolicyHead` (discrete), `TanhGaussianPolicyHead` (continuous), clipped surrogate + value loss, early-stop on `approx_kl`.
- **PPG** — `PpgAgent`, `PpgConfig`, `AuxBuffer`, `PpgCategoricalPolicyHead`; interleaved policy-phase + auxiliary-phase with KL distillation.
- **DDPG** — `DdpgAgent`, `DdpgTrainingConfig`; deterministic actor + Q-critic; Polyak target sync; Gaussian exploration noise.
- **TD3** — `Td3Agent`, `Td3TrainingConfig`; twin-critic min-bootstrap; delayed actor updates; target-policy smoothing.
- **SAC** — `SacAgent`, `SacTrainingConfig`; squashed-Gaussian stochastic actor; twin critics; learnable temperature $\alpha$ with auto-tuning toward `-|A|`.
- Shared `EpsilonGreedy` schedule (DQN / C51 / QR-DQN) and `GaussianNoise` exploration (DDPG / TD3).

### `rlevo-benchmarks`

**Added**

- `Evaluator` — drives any `BenchEnv` for N episodes, collecting per-step and per-episode metrics.
- `Suite` — ordered sequence of `(env, evaluator)` pairs with shared reporter.
- **Metrics** — `EaMetrics` (best fitness, population diversity, convergence rate), `RlMetrics` (episode return, episode length, sample efficiency).
- **Reporters** — `JsonReporter` (newline-delimited JSON), `LoggingReporter` (tracing spans), `TuiReporter` (ratatui live dashboard, `tui` feature).
- `Checkpoint` and `Storage` traits for saving/resuming benchmark state.
- `rayon`-parallel episode evaluation for multi-seed sweeps.

### `rlevo-hybrid`

**Added**

- Stub crate establishing the dependency wiring between `rlevo-evolution` and `rlevo-reinforcement-learning`. No hybrid strategies are implemented in v0.1.0; see the crate README for the v0.2.0 roadmap.

### `rlevo` (umbrella)

**Added**

- Re-exports all public APIs from every workspace crate behind a single `rlevo` entry point.
- `keywords`: `reinforcement-learning`, `evolutionary`, `deep-learning`, `burn`, `neural-network`.
- `categories`: `science`, `algorithms`, `simulation`.
- Full example suite (35 examples across gridworlds, classic control, Box2D, locomotion, evolutionary showcases, RL algorithms, and benchmarks harness).
- Cross-crate integration tests.

---

[0.2.0]: https://github.com/anthonytorlucci/rlevo/releases/tag/v0.2.0
[0.1.0]: https://github.com/anthonytorlucci/rlevo/releases/tag/v0.1.0
