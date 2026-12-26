//! A fan, read back: five metrics named `<family>/{whisker_lo,q25,median,
//! q75,whisker_hi}` get one view per trial listing them, styled as one fan,
//! and no view or band of their own.

mod common;

use std::path::Path;

use burn::tensor::Device;
use rlevo_core::bounds::Bounds;
use rlevo_core::rate::NonNegativeRate;
use rlevo_environments::landscapes::sphere::Sphere;
use rlevo_evolution::algorithms::ga::{
    GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::strategy::{EvolutionaryLoop, StrategyMetrics};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::metrics::Metric;
use rlevo_harness::sink::{Boundary, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{
    Layout, assert_views_match_data, blueprint_file, path, read, read_blueprint, trial_file,
};

const RUN_ID: &str = "00000000000000f1";
const MEMBERS: [&str; 5] = ["whisker_lo", "q25", "median", "q75", "whisker_hi"];

fn scalar(name: &str, value: f64) -> Metric {
    Metric::Scalar {
        name: name.to_string(),
        value,
    }
}

/// Runs `trials` trials of one environment through the sink, each logging
/// `names` at three boundaries, by generation or by training episode.
fn run(dir: &Path, env: &str, trials: usize, names: &[&str], generations: bool) -> Layout {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "fan".to_string(),
        vec![env.to_string()],
        trials,
        None,
        RUN_ID.to_string(),
    ));
    let mut report = SuiteSummary::new("fan".to_string(), 0);
    for idx in 0..trials {
        let key = TrialKey {
            env_idx: 0,
            trial_idx: idx,
        };
        let info = TrialInfo::new(key, env.to_string(), idx as u64);
        sink.on_trial_start(&info);
        for (index, at) in [1_u32, 2, 3].into_iter().enumerate() {
            let boundary = if generations {
                Boundary::Generation {
                    generation: index + 1,
                }
            } else {
                Boundary::TrainingEpisode {
                    index,
                    step: u64::from(at) * 10,
                }
            };
            let metrics: Vec<Metric> = names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    scalar(
                        name,
                        f64::from(at) + f64::from(u32::try_from(i).expect("few")),
                    )
                })
                .collect();
            sink.on_metrics(&info, boundary, &metrics);
        }
        let trial = TrialSummary::new(key, env.to_string(), idx as u64);
        sink.on_trial_end(&info, &trial);
        report.trials.push(trial);
    }
    sink.on_suite_end(&report);
    read_blueprint(&blueprint_file(dir, RUN_ID, "ppo"))
}

fn fan_names(family: &str) -> Vec<String> {
    MEMBERS.iter().map(|m| format!("{family}/{m}")).collect()
}

/// Three seeds of a generation run: a fan view per trial listing exactly
/// that trial's five members, no view titled after a member, and the
/// blueprint matching the data. Best fitness keeps its view and its band;
/// the members have no band.
#[test]
fn each_trial_gets_a_fan_and_a_member_no_view_or_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut names = fan_names("ea/fitness");
    names.push("ea/best_fitness".to_string());
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let layout = run(dir.path(), "sphere", 3, &refs, true);

    for idx in 0..3 {
        let views = layout.titled(&format!("ea/fitness, trial {idx}"));
        assert_eq!(views.len(), 1, "{layout:#?}");
        let expected: Vec<String> = MEMBERS
            .iter()
            .map(|m| format!("+ /metrics/ea/fitness/{m}/sphere/ppo/{idx}"))
            .collect();
        assert_eq!(views[0].contents, expected);
        assert_eq!(views[0].origin, "/metrics/ea/fitness");
    }
    for m in MEMBERS {
        assert!(
            layout.titled(&format!("ea/fitness/{m}")).is_empty(),
            "a member has no view of its own"
        );
    }
    assert_eq!(layout.titled("ea/best_fitness").len(), 1);
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let band = read(&dir.path().join(RUN_ID).join("ppo.0-sphere.band.rrd"));
    let entities = band.entities();
    assert!(entities.contains("/metrics/ea/best_fitness/sphere/ppo/band/mean"));
    assert!(
        !entities
            .iter()
            .any(|e| e.starts_with("/metrics/ea/fitness/")),
        "{entities:?}"
    );
}

/// A family with three of the five members still draws, listing three.
#[test]
fn a_partial_family_lists_what_it_logged() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let layout = run(dir.path(), "env", 1, &["x/q25", "x/median", "x/q75"], true);
    let views = layout.titled("x, trial 0");
    assert_eq!(views.len(), 1, "{layout:#?}");
    assert_eq!(
        views[0].contents,
        [
            "+ /metrics/x/q25/env/ppo/0",
            "+ /metrics/x/median/env/ppo/0",
            "+ /metrics/x/q75/env/ppo/0",
        ]
    );
}

/// The rule is the names', not the kind's: an episodic trial's metrics
/// named so get a fan too.
#[test]
fn an_episodic_family_gets_a_fan() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let names = fan_names("rl/return");
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let layout = run(dir.path(), "env", 2, &refs, false);
    assert_eq!(layout.titled("rl/return, trial 1").len(), 1, "{layout:#?}");
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Each member is drawn in its trial's colour, the median widest, and
/// named in the legend.
#[test]
fn a_fans_members_are_styled_as_one() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let names = fan_names("ea/fitness");
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    run(dir.path(), "env", 2, &refs, true);
    let rec = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 1));
    let mut seen = Vec::new();
    for (m, legend, width) in [
        ("whisker_lo", "whisker", 1.0),
        ("q25", "q25", 1.5),
        ("median", "median", 2.5),
        ("q75", "q75", 1.5),
        ("whisker_hi", "whisker", 1.0),
    ] {
        let entity = path(&format!("/metrics/ea/fitness/{m}/env/ppo/1"));
        let names = common::frame_strings(
            &rec,
            &entity,
            rerun::SeriesLines::descriptor_names().component,
        );
        assert_eq!(names, [legend], "{m}");
        let widths = widths(&rec, &entity);
        assert_eq!(widths.len(), 1, "{m}");
        assert!((widths[0] - width).abs() < 1e-6, "{m}: {widths:?}");
        seen.extend(colours(&rec, &entity));
    }
    assert_eq!(seen.len(), 5);
    assert!(seen.iter().all(|c| *c == seen[0]), "one colour: {seen:?}");
    let other = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 0));
    let first = colours(&other, &path("/metrics/ea/fitness/median/env/ppo/0"));
    assert_ne!(first, [seen[0]], "another trial, another colour");
}

/// Every width a series entity holds.
fn widths(rec: &common::Recorded, entity: &rerun::EntityPath) -> Vec<f32> {
    let component = rerun::SeriesLines::descriptor_widths().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<f32>(component)
                .flat_map(<[_]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Every colour a series entity holds, as packed RGBA.
fn colours(rec: &common::Recorded, entity: &rerun::EntityPath) -> Vec<u32> {
    let component = rerun::SeriesLines::descriptor_colors().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<u32>(component)
                .flat_map(<[_]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Through the harness: three seeds of a GA on `Sphere`. Each trial's fan
/// is drawn from the loop's own `ea/fitness/...` metrics, and every view
/// matches the data.
#[test]
fn a_real_generation_run_draws_its_fans() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let sphere = || Sphere::new(4).expect("a positive dimension");
    let cfg = EvaluatorConfig {
        num_trials_per_env: 3,
        max_generations: 6,
        num_threads: Some(3),
        ..EvaluatorConfig::default()
    };
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ga")).expect("a sink");
    let report = Evaluator::new(cfg).run_trials(
        "fan",
        &["sphere".into()],
        |_key, seed, _agent| GenerationTrial {
            probe: EvolutionaryLoop::new(
                GeneticAlgorithm::new(),
                GaConfig {
                    pop_size: 16,
                    genome_dim: 4,
                    bounds: Bounds::new(-5.0, 5.0),
                    mutation_sigma: NonNegativeRate::new(0.3),
                    selection: GaSelection::Tournament { size: 2 },
                    crossover: GaCrossover::BlxAlpha {
                        alpha: NonNegativeRate::new(0.5),
                    },
                    replacement: GaReplacement::Elitist { elitism_k: 1 },
                },
                FromLandscape::new(sphere()),
                seed,
                Device::flex(),
                6,
            )
            .expect("valid parameters"),
        },
        &mut sink,
    );
    let run_id = report.run_id.as_deref().expect("a run ID");
    let layout = read_blueprint(&blueprint_file(dir.path(), run_id, "ga"));
    for idx in 0..3 {
        assert_eq!(
            layout.titled(&format!("ea/fitness, trial {idx}")).len(),
            1,
            "{layout:#?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(run_id));
    // The fan ascends at every generation, and its median is the report's.
    let rec = read(&trial_file(dir.path(), run_id, "ga", 0, "sphere", 0));
    let series: Vec<Vec<(i64, f64)>> = MEMBERS
        .iter()
        .map(|m| {
            rec.series(
                &path(&format!("/metrics/ea/fitness/{m}/sphere/ga/0")),
                "generation",
            )
        })
        .collect();
    assert_eq!(series[2].len(), 6, "a median per generation");
    for g in 0..6 {
        let at: Vec<f64> = series.iter().map(|s| s[g].1).collect();
        assert!(
            at.windows(2).all(|w| w[0] <= w[1]),
            "generation {}: {at:?}",
            g + 1
        );
    }
    let trial = report
        .trials
        .iter()
        .find(|t| t.key.trial_idx == 0)
        .expect("trial 0");
    let reported = trial.scalars[StrategyMetrics::FITNESS_MEDIAN];
    assert!((series[2][5].1 - reported).abs() < 1e-9);
}

/// A sink on `RUN_ID` with one environment of `trials` trials.
fn sink_on(dir: &Path, env: &str, trials: usize) -> RerunSink {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "fan".to_string(),
        vec![env.to_string()],
        trials,
        None,
        RUN_ID.to_string(),
    ));
    sink
}

/// Runs trial `idx` of `env` on `sink`, logging `names` at two generations,
/// and returns its report.
fn generation_trial(sink: &mut RerunSink, env: &str, idx: usize, names: &[String]) -> TrialSummary {
    let key = TrialKey {
        env_idx: 0,
        trial_idx: idx,
    };
    let info = TrialInfo::new(key, env.to_string(), idx as u64);
    sink.on_trial_start(&info);
    for generation in 1..=2 {
        let metrics: Vec<Metric> = names.iter().map(|n| scalar(n, 1.0)).collect();
        sink.on_metrics(&info, Boundary::Generation { generation }, &metrics);
    }
    let report = TrialSummary::new(key, env.to_string(), idx as u64);
    sink.on_trial_end(&info, &report);
    report
}

/// The titles of the views in the first grid, in the grid's order.
fn grid_titles(layout: &Layout) -> Vec<String> {
    let grid = layout
        .containers
        .iter()
        .find(|c| c.kind == "Grid")
        .expect("a grid");
    grid.contents
        .iter()
        .map(|entity| {
            layout
                .views
                .iter()
                .find(|v| v.entity == *entity)
                .map_or_else(|| format!("? {entity}"), |v| v.title.clone())
        })
        .collect()
}

/// A run resumed after trial 0: the second process rewrites the blueprint,
/// and trial 0's fan, written by the first, still has its view.
#[test]
fn a_resumed_run_keeps_the_earlier_trials_fans() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let names = fan_names("ea/fitness");
    let mut first = sink_on(dir.path(), "sphere", 2);
    let earlier = generation_trial(&mut first, "sphere", 0, &names);
    // The first process stops here; nothing writes its suite's end.
    drop(first);
    let mut resumed = sink_on(dir.path(), "sphere", 2);
    let later = generation_trial(&mut resumed, "sphere", 1, &names);
    let mut report = SuiteSummary::new("fan".to_string(), 0);
    report.trials.extend([earlier, later]);
    resumed.on_suite_end(&report);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    for idx in 0..2 {
        assert_eq!(
            layout.titled(&format!("ea/fitness, trial {idx}")).len(),
            1,
            "{layout:#?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Fans are laid out by family, then trial, however the trials ended.
#[test]
fn fans_are_in_family_then_trial_order() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut names = fan_names("ea/fitness");
    names.extend(fan_names("ea/novelty"));
    let mut sink = sink_on(dir.path(), "env", 3);
    let mut report = SuiteSummary::new("fan".to_string(), 0);
    for idx in [2, 0, 1] {
        report
            .trials
            .push(generation_trial(&mut sink, "env", idx, &names));
    }
    sink.on_suite_end(&report);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    let fans: Vec<String> = grid_titles(&layout)
        .into_iter()
        .filter(|t| t.contains(", trial "))
        .collect();
    assert_eq!(
        fans,
        [
            "ea/fitness, trial 0",
            "ea/fitness, trial 1",
            "ea/fitness, trial 2",
            "ea/novelty, trial 0",
            "ea/novelty, trial 1",
            "ea/novelty, trial 2",
        ]
    );
}

/// A scene's scalar part named `median` is a frame series under `env/`, not
/// a fan's member: it keeps its own view, and no fan is drawn.
#[test]
fn a_scene_scalar_called_median_is_not_a_fan() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut sink = sink_on(dir.path(), "env", 1);
    let key = TrialKey {
        env_idx: 0,
        trial_idx: 0,
    };
    let info = TrialInfo::new(key, "env".to_string(), 0);
    sink.on_trial_start(&info);
    let scene = rlevo_core::render::Scene::new().with_scalar("median", 2.0);
    let none = std::collections::BTreeMap::new();
    for step in 0..3 {
        let frame = rlevo_harness::sink::Frame::new(
            rlevo_harness::summary::Phase::Evaluation,
            0,
            0,
            step,
            None,
            &none,
            Some(&scene),
        );
        sink.on_frame(&info, &frame);
    }
    let report = TrialSummary::new(key, "env".to_string(), 0);
    sink.on_trial_end(&info, &report);
    let mut run = SuiteSummary::new("fan".to_string(), 0);
    run.trials.push(report);
    sink.on_suite_end(&run);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_eq!(layout.titled("env/median").len(), 1, "{layout:#?}");
    assert!(layout.titled("env, trial 0").is_empty(), "{layout:#?}");
}

/// A fan whose family is its environment's name has the frame view's title,
/// `<env>, trial <n>`, and still a view of its own.
#[test]
fn a_fan_named_as_its_environment_keeps_its_own_view() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut sink = sink_on(dir.path(), "cartpole", 1);
    let key = TrialKey {
        env_idx: 0,
        trial_idx: 0,
    };
    let info = TrialInfo::new(key, "cartpole".to_string(), 0);
    sink.on_trial_start(&info);
    let scene = rlevo_core::render::Scene::new()
        .with_points("cart", [rlevo_core::render::Point2::new(0.0, 0.0)]);
    let none = std::collections::BTreeMap::new();
    for step in 0..2_usize {
        let frame = rlevo_harness::sink::Frame::new(
            rlevo_harness::summary::Phase::Training,
            0,
            step,
            step as u64,
            None,
            &none,
            Some(&scene),
        );
        sink.on_frame(&info, &frame);
        let metrics: Vec<Metric> = fan_names("cartpole")
            .iter()
            .map(|n| scalar(n, 1.0))
            .collect();
        sink.on_metrics(
            &info,
            Boundary::TrainingEpisode {
                index: step,
                step: step as u64,
            },
            &metrics,
        );
    }
    let report = TrialSummary::new(key, "cartpole".to_string(), 0);
    sink.on_trial_end(&info, &report);
    let mut run = SuiteSummary::new("fan".to_string(), 0);
    run.trials.push(report);
    sink.on_suite_end(&run);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    let views = layout.titled("cartpole, trial 0");
    assert_eq!(views.len(), 2, "{layout:#?}");
    assert_ne!(views[0].entity, views[1].entity);
    let mut classes: Vec<&str> = views.iter().map(|v| v.class.as_str()).collect();
    classes.sort_unstable();
    assert_eq!(classes, ["2D", "TimeSeries"]);
}

/// Verifies both `coea/fitness_{a,b}` fan views, their absence from the band
/// file, and their ascending per-generation series against the trial report.
fn assert_coea_fans(
    layout: &Layout,
    run_dir: &Path,
    report: &SuiteSummary,
    dir: &Path,
    run_id: &str,
) {
    use rlevo_evolution::coevolution::CoEAMetrics;

    for family in ["coea/fitness_a", "coea/fitness_b"] {
        for m in MEMBERS {
            assert!(
                layout.titled(&format!("{family}/{m}")).is_empty(),
                "a fan member has no standalone view: {family}/{m}"
            );
        }
        for idx in 0..2 {
            let views = layout.titled(&format!("{family}, trial {idx}"));
            assert_eq!(views.len(), 1, "{family} trial {idx}: {layout:#?}");
            let expected: Vec<String> = MEMBERS
                .iter()
                .map(|m| format!("+ /metrics/{family}/{m}/ramp/coea/{idx}"))
                .collect();
            assert_eq!(views[0].contents, expected);
            assert_eq!(views[0].origin, format!("/metrics/{family}"));
        }
    }

    let band = read(&run_dir.join("coea.0-ramp.band.rrd"));
    let band_entities = band.entities();
    assert!(
        band_entities.contains("/metrics/coea/binding_fitness/ramp/coea/band/mean"),
        "{band_entities:?}"
    );
    assert!(
        !band_entities.iter().any(|e| {
            e.starts_with("/metrics/coea/fitness_a/") || e.starts_with("/metrics/coea/fitness_b/")
        }),
        "fan members must have no cross-seed band: {band_entities:?}"
    );

    for trial in &report.trials {
        let idx = trial.key.trial_idx;
        let rec = read(&trial_file(dir, run_id, "coea", 0, "ramp", idx));
        for (family, median_const) in [
            ("coea/fitness_a", CoEAMetrics::FITNESS_A_MEDIAN),
            ("coea/fitness_b", CoEAMetrics::FITNESS_B_MEDIAN),
        ] {
            let series: Vec<Vec<(i64, f64)>> = MEMBERS
                .iter()
                .map(|m| {
                    rec.series(
                        &path(&format!("/metrics/{family}/{m}/ramp/coea/{idx}")),
                        "generation",
                    )
                })
                .collect();
            assert_eq!(series[2].len(), 4, "{family} median per generation");
            for g in 0..4 {
                let at: Vec<f64> = series.iter().map(|s| s[g].1).collect();
                assert!(
                    at.windows(2).all(|w| w[0] <= w[1]),
                    "{family} trial {idx} gen {}: {at:?}",
                    g + 1
                );
            }
            assert!(
                (series[2][3].1 - trial.scalars[median_const]).abs() < 1e-9,
                "{family} trial {idx}: recorded median {} != report {}",
                series[2][3].1,
                trial.scalars[median_const]
            );
        }
    }
}

/// Row 12: a real `CoEvolutionaryLoop` run through `Evaluator::run_trials`
/// records `coea/*` metrics and `coea/fitness_{a,b}/*` fans per trial on
/// `generation`, matching the report.
#[test]
fn a_real_coevolution_run_records_coea_metrics() {
    use burn::tensor::{Tensor, TensorData};
    use rlevo_core::objective::ObjectiveSense;
    use rlevo_evolution::coevolution::{
        CoEAMetrics, CoEvolutionaryLoop, CompetitiveCoEA, CompetitiveCoEAParams, CoupledFitness,
    };

    struct RowRamp;
    impl CoupledFitness for RowRamp {
        fn evaluate_coupled(&self, populations: &[Tensor<2>]) -> Vec<Tensor<1>> {
            populations
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let n = p.dims()[0];
                    #[allow(clippy::cast_precision_loss)]
                    let v: Vec<f32> = (0..n).map(|i| (k * 10 + i) as f32).collect();
                    Tensor::<1>::from_data(TensorData::new(v, [n]), &p.device())
                })
                .collect()
        }

        fn sense(&self) -> ObjectiveSense {
            ObjectiveSense::Maximize
        }
    }

    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let cfg = EvaluatorConfig {
        num_trials_per_env: 2,
        max_generations: 4,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let ga = || GaConfig {
        pop_size: 4,
        genome_dim: 2,
        bounds: Bounds::new(0.0, 1.0),
        mutation_sigma: NonNegativeRate::new(0.1),
        selection: GaSelection::Tournament { size: 2 },
        crossover: GaCrossover::BlxAlpha {
            alpha: NonNegativeRate::new(0.5),
        },
        replacement: GaReplacement::Elitist { elitism_k: 1 },
    };
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "coea")).expect("a sink");
    let report = Evaluator::new(cfg).run_trials(
        "coea-suite",
        &["ramp".into()],
        |_key, seed, _agent| {
            let algo =
                CompetitiveCoEA::new(GeneticAlgorithm::new(), GeneticAlgorithm::new(), RowRamp);
            let params = CompetitiveCoEAParams {
                params_a: ga(),
                params_b: ga(),
            };
            GenerationTrial {
                probe: CoEvolutionaryLoop::new(algo, params, seed, Device::flex(), 4)
                    .expect("valid params"),
            }
        },
        &mut sink,
    );
    let run_id = report.run_id.as_deref().expect("a run ID");
    let layout = read_blueprint(&blueprint_file(dir.path(), run_id, "coea"));
    assert_eq!(layout.application_id, "rlevo-generation:ramp");
    assert_views_match_data(&layout, &dir.path().join(run_id));

    for trial in &report.trials {
        let idx = trial.key.trial_idx;
        let rec = read(&trial_file(dir.path(), run_id, "coea", 0, "ramp", idx));
        assert_eq!(rec.application_id, "rlevo-generation:ramp");
        for metric in [
            CoEAMetrics::BEST_FITNESS_A,
            CoEAMetrics::BEST_FITNESS_B,
            CoEAMetrics::BINDING_FITNESS,
        ] {
            let rows = rec.series(
                &path(&format!("/metrics/{metric}/ramp/coea/{idx}")),
                "generation",
            );
            assert_eq!(rows.len(), 4, "{metric} trial {idx}: {rows:?}");
            assert!((rows[3].1 - trial.scalars[metric]).abs() < 1e-9);
        }
    }
    assert_coea_fans(
        &layout,
        &dir.path().join(run_id),
        &report,
        dir.path(),
        run_id,
    );
}
