//! Fast tier — every crate's default test set, the pull-request gate.
//!
//! One `cargo test -p <crate>` per workspace crate, and a second under
//! `--release` for a crate with release-only code. [`FAST_CRATES`] is the
//! gate's source of truth: `.github/workflows/crate-tests.yml` builds its `test`
//! matrix from `--list` rather than restating the crates in YAML. Two properties
//! are load-bearing and are enforced here rather than left to convention:
//!
//! 1. **The tier is total over the workspace.** A crate absent from the tier
//!    has its tests run by nothing. `assert_tier_is_total` compares the table
//!    below against `cargo metadata` on every invocation, so a newly added
//!    crate fails the tier instead of quietly falling out of it.
//! 2. **Features are per-crate.** A bare `cargo test -p <crate>` *skips* a test
//!    target whose `required-features` are unmet, and compiles a
//!    `#![cfg(feature = ...)]` file to nothing — in both cases silently, with a
//!    zero exit code. The `features` column records what each crate needs.
//! 3. **Release-only code gets a release run.** An item under
//!    `#[cfg(not(debug_assertions))]` is compiled to nothing by a plain
//!    `cargo test`, as silently as an unmet feature. A crate with such an item
//!    is tested twice, the second time with `--release`; the `release` column
//!    records which, and `assert_release_only_code_is_run` compares it against
//!    the sources on every invocation, in both directions.
//!
//! # Examples
//!
//! ```ignore
//! cargo xtask test-fast
//! cargo xtask test-fast rlevo-core
//! cargo xtask test-fast -x rlevo-examples
//! cargo xtask test-fast --list
//! ```

use std::path::Path;

use anyhow::Result;
use tracel_xtask::prelude::*;
use tracel_xtask::utils::workspace::{WorkspaceMemberType, get_workspace_members};

use super::tiers;

/// A crate in the fast tier and the features its test targets need.
struct FastCrate {
    /// Package name, as `cargo -p` spells it.
    name: &'static str,
    /// Features to enable on top of the crate's defaults.
    ///
    /// Empty means every test target is reachable from the default feature set.
    /// A non-empty list means a bare `cargo test -p <crate>` under-tests the
    /// crate without saying so.
    features: &'static [&'static str],
    /// Whether to run the crate's tests a second time under `--release`.
    ///
    /// `true` exactly when the crate has an item gated on
    /// `not(debug_assertions)`, which the debug run compiles to nothing.
    release: bool,
}

/// The tier. Keep total over the workspace members — `assert_tier_is_total`
/// enforces it.
const FAST_CRATES: &[FastCrate] = &[
    FastCrate {
        name: "rlevo-core",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-harness",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-environments",
        features: &[],
        release: true,
    },
    FastCrate {
        name: "rlevo-evolution",
        features: &[],
        release: false,
    },
    // The `rerun_*` examples carry `required-features` (`rerun`, plus `box2d`
    // or `locomotion`) that this tier does not enable; `.github/workflows/viz-examples.yml`
    // builds and lints all of them with `--features rerun,box2d,locomotion`.
    FastCrate {
        name: "rlevo-examples",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-hybrid",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-reinforcement-learning",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-rerun",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo-test-support",
        features: &[],
        release: false,
    },
    FastCrate {
        name: "rlevo",
        features: &[],
        release: false,
    },
    // The probe runner's own logic: what counts as a hand-added crate, which
    // paths leave the contract crate, how step lines become a verdict. A
    // defect in any of them is a probe that passes when it should not.
    FastCrate {
        name: "xtask",
        features: &[],
        release: false,
    },
];

/// Workspace members deliberately outside the tier, each with its reason.
///
/// Add here rather than dropping a member from `FAST_CRATES` — a silent
/// omission is the failure mode `assert_tier_is_total` exists to prevent.
const NOT_TESTED: &[(&str, &str)] = &[];

#[macros::declare_command_args(None, None)]
pub struct TestFastCmdArgs {
    /// Crates to test. Defaults to every crate in the tier.
    #[arg(value_name = "CRATE")]
    pub only: Vec<String>,
    /// Comma-separated list of crates to skip.
    #[arg(
        short = 'x',
        long,
        value_name = "CRATE,CRATE,...",
        value_delimiter = ',',
        required = false
    )]
    pub exclude: Vec<String>,
    /// Print the tier's crates as a JSON array and exit, running nothing.
    ///
    /// `crate-tests.yml` builds its matrix from this with `fromJSON`, so the
    /// tier table is the workflow's single source of truth rather than a list
    /// the YAML restates and then drifts from.
    #[arg(long, default_value_t = false)]
    pub list: bool,
}

/// Run the fast tier, stopping at the first crate that fails.
///
/// `args` is taken by reference, unlike the by-value base `tracel-xtask`
/// handlers — nothing here consumes it, and `clippy::pedantic` is warned
/// workspace-wide.
///
/// # Errors
///
/// Returns an error if the tier has drifted from the workspace, if the caller
/// named a crate outside the tier, or if any crate's tests fail.
pub fn handle_command(args: &TestFastCmdArgs, _env: Environment, _ctx: Context) -> Result<()> {
    assert_tier_is_total()?;
    assert_release_only_code_is_run()?;

    if args.list {
        tiers::print_json_list(FAST_CRATES.iter().map(|entry| entry.name.to_string()));
        return Ok(());
    }

    reject_unknown_selection(args)?;

    for entry in FAST_CRATES {
        run_fast_test(entry, Profile::Debug, args)?;
        if entry.release {
            run_fast_test(entry, Profile::Release, args)?;
        }
    }
    Ok(())
}

/// The cargo profile a tier run builds with.
#[derive(Clone, Copy)]
enum Profile {
    Debug,
    Release,
}

/// Whether `line` is an attribute gating an item on `not(debug_assertions)`.
///
/// An attribute line, `#[...]` or `#![...]`, that names the predicate: the
/// plain `cfg`, a `cfg_attr`, or the predicate inside `all(..)` or `any(..)`.
/// A comment that mentions one is not an attribute. A `cfg!(..)` expression
/// in a function body is not seen: the function still compiles in both
/// profiles, so there is a test to run in each.
fn is_release_gate(line: &str) -> bool {
    line.trim_start().starts_with('#') && line.contains("not(debug_assertions)")
}

/// What is wrong with one crate's `release` flag, given whether its sources
/// hold release-only code, or `None` if the two agree.
fn release_flag_defect(name: &str, release: bool, gated: Option<&Path>) -> Option<String> {
    match (release, gated) {
        (false, Some(file)) => Some(format!(
            "{name}: {} has an item under `not(debug_assertions)`, which no run compiles. \
             Set `release: true` for the crate in FAST_CRATES.",
            file.display()
        )),
        (true, None) => Some(format!(
            "{name}: `release: true`, but no item in the crate is under \
             `not(debug_assertions)`. Set it to `false`; the second run tests nothing the \
             first did not."
        )),
        _ => None,
    }
}

/// Fail unless the crates run under `--release` are exactly the crates with
/// release-only code.
///
/// Reads each member's `src/` and `tests/` trees for an attribute
/// [`is_release_gate`] accepts. A crate with one and no release run has code no
/// pull-request check compiles, and a test under it passes by never existing.
/// A crate with a release run and no such code builds twice for nothing.
fn assert_release_only_code_is_run() -> Result<()> {
    let mut defects: Vec<String> = Vec::new();

    for member in get_workspace_members(WorkspaceMemberType::Crate) {
        let Some(entry) = FAST_CRATES.iter().find(|entry| entry.name == member.name) else {
            // Not in the tier: `assert_tier_is_total` has already excused it.
            continue;
        };
        let root = Path::new(&member.path);
        let gated = match tiers::first_file_with_line(&root.join("src"), is_release_gate)? {
            Some(file) => Some(file),
            None => tiers::first_file_with_line(&root.join("tests"), is_release_gate)?,
        };
        defects.extend(release_flag_defect(
            entry.name,
            entry.release,
            gated.as_deref(),
        ));
    }

    if defects.is_empty() {
        return Ok(());
    }

    anyhow::bail!(
        "the fast tier's release runs do not match the sources:\n  {}",
        defects.join("\n  ")
    )
}

/// Fail if any workspace member is neither in the tier nor explicitly excused.
///
/// This replaced a `crate-tests.yml` job that grepped the workflow YAML for each
/// `crates/*/` directory name. Reading `cargo metadata` makes the check exact:
/// it sees the real member list, not a directory listing that happens to
/// resemble one — `xtask` itself is a member and `crates/*/` never saw it.
fn assert_tier_is_total() -> Result<()> {
    let missing: Vec<String> = get_workspace_members(WorkspaceMemberType::Crate)
        .into_iter()
        .map(|member| member.name)
        .filter(|name| {
            !FAST_CRATES.iter().any(|entry| entry.name == name)
                && !NOT_TESTED.iter().any(|(excused, _)| excused == name)
        })
        .collect();

    if missing.is_empty() {
        return Ok(());
    }

    anyhow::bail!(
        "workspace crates absent from the fast tier: {}\n\
         A crate outside the tier has its tests run by no pull-request check.\n\
         Add it to FAST_CRATES, or to NOT_TESTED with a reason.",
        missing.join(", ")
    )
}

/// Fail if the user named a crate the tier does not contain.
///
/// Without this, a typo selects nothing, every crate is skipped, and the tier
/// exits zero having tested nothing at all.
fn reject_unknown_selection(args: &TestFastCmdArgs) -> Result<()> {
    let unknown: Vec<&str> = args
        .only
        .iter()
        .chain(args.exclude.iter())
        .map(String::as_str)
        .filter(|name| !FAST_CRATES.iter().any(|entry| entry.name == *name))
        .collect();

    if unknown.is_empty() {
        return Ok(());
    }

    anyhow::bail!(
        "not in the fast tier: {}\nAvailable crates: {}",
        unknown.join(", "),
        FAST_CRATES
            .iter()
            .map(|entry| entry.name)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn run_fast_test(entry: &FastCrate, profile: Profile, args: &TestFastCmdArgs) -> Result<()> {
    let label = match profile {
        Profile::Debug => entry.name.to_string(),
        Profile::Release => format!("{} (release)", entry.name),
    };
    group!("Fast Tests: {label}");

    let mut cmd_args = vec!["test".to_string()];
    if matches!(profile, Profile::Release) {
        cmd_args.push("--release".to_string());
    }
    cmd_args.extend(["-p".to_string(), entry.name.to_string()]);
    if !entry.features.is_empty() {
        cmd_args.extend(["--features".to_string(), entry.features.join(",")]);
    }
    cmd_args.extend(["--".to_string(), "--color=always".to_string()]);

    // `ignore_log` is deliberately `None`. The base `test` command passes
    // `--lib` and tolerates "no library targets found" so that a bin-only
    // member does not fail the run. This tier passes no target filter, so a
    // bin-only member (`xtask`) is tested through its binary and the message
    // never arises; nothing is tolerated, and any non-zero exit fails the run.
    run_process_for_package(
        "cargo",
        &entry.name.to_string(),
        &cmd_args.iter().map(String::as_str).collect::<Vec<_>>(),
        None,
        &args.exclude,
        &args.only,
        &format!("Fast tests failed for '{label}'"),
        None,
        None,
    )?;

    endgroup!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{is_release_gate, release_flag_defect};

    #[test]
    fn a_release_gate_is_an_attribute_naming_the_predicate() {
        // Built from parts so that this file holds no line the tier's own scan
        // of `xtask` would read as a gate.
        let predicate = "not(debug_assertions)";
        for gate in [
            format!("#[cfg({predicate})]"),
            format!("    #[cfg({predicate})]"),
            format!("#![cfg({predicate})]"),
            format!("#[cfg(all(test, {predicate}))]"),
            format!("#[cfg_attr({predicate}, ignore)]"),
        ] {
            assert!(is_release_gate(&gate), "{gate}");
        }
        for other in [
            format!("// #[cfg({predicate})] would hide this"),
            format!("/// gated on `{predicate}`"),
            format!("if cfg!({predicate}) {{"),
            "#[cfg(debug_assertions)]".to_string(),
            "#[test]".to_string(),
            String::new(),
        ] {
            assert!(!is_release_gate(&other), "{other}");
        }
    }

    #[test]
    fn the_release_flag_must_match_the_sources_in_both_directions() {
        let file = Path::new("crates/x/src/lib.rs");
        assert_eq!(release_flag_defect("x", true, Some(file)), None);
        assert_eq!(release_flag_defect("x", false, None), None);

        let unrun = release_flag_defect("x", false, Some(file)).expect("gated code with no run");
        assert!(unrun.contains("crates/x/src/lib.rs") && unrun.contains("release: true"));

        let idle = release_flag_defect("x", true, None).expect("a run with nothing gated");
        assert!(idle.contains("`release: true`, but no item"));
    }
}
