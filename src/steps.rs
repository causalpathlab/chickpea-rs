//! chickpea's steps as their command lines say: each step's name, its
//! command line built from clap, the files a line of it writes, and the
//! rules every front end checks a line by before it runs (`chickpea run`'s
//! screen, `chickpea mcp`'s tools, and the steps themselves): the files it
//! reads are there, and it writes over no run.

use crate::embed_peak_to_gene::link_tables::{is_run, prefix_of};
use crate::embed_peak_to_gene::{EmbedPeakToGeneArgs, RegroupArgs};
use crate::link::LinkArgs;
use crate::peak_to_gene::job_array::{is_job_file, is_job_record, unjoined, JoinArgs};
use crate::peak_to_gene::pair_scores::ScoredMethodArgs;
use crate::peak_to_gene::{CorrBgArgs, NattoArgs, OlsArgs, PeakToGeneArgs, ScoredMethod};
use clap::{Arg, ArgMatches, Args, Command, FromArgMatches, ValueHint};
use legume_mcp::cli::settable;
use std::path::{Path, PathBuf};

/// A step chickpea runs: its subcommand and what it writes.
pub struct Step {
    /// The subcommand, as typed after `chickpea`: its words, by spaces
    /// (`peak-to-gene natto`).
    pub name: &'static str,
    /// Its other names on the command line, so typed.
    pub aliases: &'static [&'static str],
    /// What it does, in a line.
    pub about: &'static str,
    /// Its command line, built, under the name given.
    pub build: fn(&'static str) -> Command,
    /// The files a run of it with these arguments writes.
    pub outputs: fn(&ArgMatches) -> anyhow::Result<Vec<PathBuf>>,
    /// The flags (long names) listed first: what the step reads and writes.
    pub inputs: &'static [&'static str],
    /// Whether it reads each sample's RNA and ATAC, which `chickpea run`
    /// sets on its data pane rather than as flags.
    pub data: bool,
}

impl Step {
    /// Its command line, built, named after the subcommand.
    #[must_use]
    pub fn command(&self) -> Command {
        (self.build)(self.name)
    }

    /// The line that runs it with `argv` (its flags), as typed after
    /// `chickpea`: its name's words, then `argv`.
    #[must_use]
    pub fn line(&self, argv: &[String]) -> Vec<String> {
        self.name
            .split(' ')
            .map(String::from)
            .chain(argv.iter().cloned())
            .collect()
    }
}

/// embed-peak-to-gene's other names on the command line.
pub const EMBED_P2G_ALIASES: [&str; 1] = ["embed-p2g"];

/// embed-peak-to-gene.
pub const EMBED_P2G: Step = Step {
    name: "embed-peak-to-gene",
    aliases: &EMBED_P2G_ALIASES,
    about: "Embed genes and peaks together; link cis peaks over the embedding",
    build: built::<EmbedPeakToGeneArgs>,
    outputs: embed_p2g_outputs,
    inputs: &["gene-coords", "gff-file", "batch", "groups", "out"],
    data: true,
};

/// peak-to-gene's other names on the command line.
pub const P2G_ALIASES: [&str; 1] = ["p2g"];

/// What every peak-to-gene method reads and writes, listed first.
const P2G_INPUTS: &[&str] = &["gene-coords", "gff-file", "batch", "out"];

/// peak-to-gene natto: causal cis links.
pub const P2G_NATTO: Step = Step {
    name: "peak-to-gene natto",
    aliases: &["p2g natto"],
    about: "Causal cis links: fine-map each gene's cis peaks on cells (NATTO)",
    build: built::<NattoArgs>,
    outputs: natto_outputs,
    inputs: P2G_INPUTS,
    data: true,
};

/// The step `peak-to-gene {$word}` (alias `p2g {$word}`), the method
/// `$method` with arguments `$args`.
macro_rules! scored_step {
    ($word:literal, $about:literal, $args:ty, $method:expr) => {
        Step {
            name: concat!("peak-to-gene ", $word),
            aliases: &[concat!("p2g ", $word)],
            about: $about,
            build: built::<$args>,
            outputs: |m| scored_outputs($method, &<$args>::from_arg_matches(m)?),
            inputs: P2G_INPUTS,
            data: true,
        }
    };
}

pub const P2G_SCARLINK: Step = scored_step!(
    "scarlink",
    "SCARlink's gene model over each gene's cis peaks",
    PeakToGeneArgs,
    ScoredMethod::Scarlink
);
pub const P2G_SNAPATAC: Step = scored_step!(
    "snapatac",
    "SnapATAC's logistic regression of each cis peak, binarized, on expression",
    PeakToGeneArgs,
    ScoredMethod::SnapAtac
);
pub const P2G_OLS: Step = scored_step!(
    "ols",
    "Least squares of expression on each cis peak (--adjust: and the confounders)",
    OlsArgs,
    ScoredMethod::Ols
);
pub const P2G_CORR: Step = scored_step!(
    "corr",
    "Correlation of expression and accessibility over cells",
    PeakToGeneArgs,
    ScoredMethod::Corr
);
pub const P2G_CORR_BG: Step = scored_step!(
    "corr-bg",
    "Correlation against matched background peaks, as Signac's LinkPeaks",
    CorrBgArgs,
    ScoredMethod::CorrBg
);
pub const P2G_ABC: Step = scored_step!(
    "abc",
    "The ABC contact share of each cis pair: distance alone",
    PeakToGeneArgs,
    ScoredMethod::Abc
);

/// peak-to-gene join: the jobs of a split run as one.
pub const P2G_JOIN: Step = Step {
    name: "peak-to-gene join",
    aliases: &["p2g join"],
    about: "Join the jobs of a split peak-to-gene run (--job K/N) into one run",
    build: built::<JoinArgs>,
    outputs: |m| JoinArgs::from_arg_matches(m)?.outputs(),
    inputs: &["out", "method"],
    data: false,
};

/// link: peak-to-gene, then the embedding over its causal links.
pub const LINK: Step = Step {
    name: "link",
    aliases: &[],
    about: "Causal cis links, then the embedding with them as its gate prior",
    build: built::<LinkArgs>,
    outputs: link_outputs,
    inputs: EMBED_P2G.inputs,
    data: true,
};

/// regroup.
pub const REGROUP: Step = Step {
    name: "regroup",
    aliases: &[],
    about: "A finished run's per-group tables again, for other cell groups",
    build: built::<RegroupArgs>,
    outputs: regroup_outputs,
    inputs: &["run", "groups", "atac", "out"],
    data: false,
};

/// The steps, in the order `chickpea run` offers them.
pub const STEPS: &[Step] = &[
    EMBED_P2G,
    REGROUP,
    P2G_NATTO,
    P2G_SCARLINK,
    P2G_SNAPATAC,
    P2G_OLS,
    P2G_CORR,
    P2G_CORR_BG,
    P2G_ABC,
    P2G_JOIN,
    LINK,
];

/// The step named `name` (a subcommand or one of its aliases, its words
/// by spaces).
pub fn step(name: &str) -> anyhow::Result<&'static Step> {
    STEPS
        .iter()
        .find(|s| s.name == name || s.aliases.contains(&name))
        .ok_or_else(|| no_step(name))
}

/// The step a line (as typed after `chickpea`) runs, and its flags: the
/// step whose name, or one of its aliases, the line's first words spell
/// (two at most: `peak-to-gene natto`).
pub fn step_of_line(line: &[String]) -> anyhow::Result<(&'static Step, &[String])> {
    (1..=line.len().min(2))
        .rev()
        .find_map(|k| Some((step(&line[..k].join(" ")).ok()?, &line[k..])))
        .ok_or_else(|| no_step(line.first().map_or("", String::as_str)))
}

fn no_step(name: &str) -> anyhow::Error {
    let names: Vec<&str> = STEPS.iter().map(|s| s.name).collect();
    anyhow::anyhow!("no step {name:?}: one of {}", names.join(", "))
}

/// The command line of `A`, built, named `name`.
#[must_use]
pub fn built<A: Args>(name: &'static str) -> Command {
    let mut cmd = A::augment_args(Command::new(name));
    cmd.build();
    cmd
}

/// The files an embed-peak-to-gene line, parsed as `m`, writes: checked as
/// before a run, its `--rna` and `--atac` paired.
pub fn embed_p2g_outputs(m: &ArgMatches) -> anyhow::Result<Vec<PathBuf>> {
    let args = EmbedPeakToGeneArgs::from_arg_matches(m)?;
    args.inputs.check_pairs()?;
    Ok(args.outputs())
}

/// The files a peak-to-gene natto line, parsed as `m`, writes: checked as
/// before a run, its `--rna` and `--atac` paired.
pub fn natto_outputs(m: &ArgMatches) -> anyhow::Result<Vec<PathBuf>> {
    let args = NattoArgs::from_arg_matches(m)?;
    args.common.inputs.check_pairs()?;
    Ok(args.outputs())
}

/// The files a line of `method` with arguments `args` writes: checked as
/// before a run, its `--rna` and `--atac` paired.
fn scored_outputs(
    method: ScoredMethod,
    args: &impl ScoredMethodArgs,
) -> anyhow::Result<Vec<PathBuf>> {
    args.common().inputs.check_pairs()?;
    Ok(args.outputs(method))
}

/// The files a link line, parsed as `m`, writes: both steps' files,
/// checked as before a run, its `--rna` and `--atac` paired.
pub fn link_outputs(m: &ArgMatches) -> anyhow::Result<Vec<PathBuf>> {
    let args = LinkArgs::from_arg_matches(m)?;
    args.inputs.check_pairs()?;
    Ok(args.outputs())
}

/// The files a regroup line, parsed as `m`, writes.
pub fn regroup_outputs(m: &ArgMatches) -> anyhow::Result<Vec<PathBuf>> {
    Ok(RegroupArgs::from_arg_matches(m)?.outputs())
}

/// Refuse a run that would write over one: the first of `made` there,
/// and what to do `instead`. A job of a split run is one only once its
/// record is there: one that died runs again over its own files.
pub fn not_over(made: &[PathBuf], instead: &str) -> anyhow::Result<()> {
    let record = made.iter().find(|f| is_job_record(f));
    if let Some(record) = record {
        anyhow::ensure!(
            !record.exists(),
            "{} exists: this job has finished; to run it again, with the same out, remove \
             that file first",
            record.display()
        );
    }
    let instead = if record.is_some() {
        "if this job wrote it, remove it to run the job again; else give it another path"
    } else {
        instead
    };
    match made.iter().find(|p| p.exists() && !is_job_file(p)) {
        Some(there) => anyhow::bail!(
            "{} exists: a run is not written over; {instead}",
            there.display()
        ),
        None => Ok(()),
    }
}

/// Whether a value with clap's value `hint` and value name `name` is a
/// path: a file, a folder or either by its hint, or by its name (`FILE`,
/// `PATH`, `DIR`). The name counts because flags of crates chickpea does
/// not own name their files only so (legume-genomic-types'
/// `--covariate-genes FILE`). `chickpea run`'s form browses for such a
/// flag's file, and every front end checks it is there when the run reads it.
#[must_use]
pub fn is_path(hint: ValueHint, name: &str) -> bool {
    matches!(
        hint,
        ValueHint::FilePath | ValueHint::AnyPath | ValueHint::DirPath
    ) || matches!(name, "FILE" | "PATH" | "DIR")
}

/// Whether `arg` takes a path, as its declaration says ([`is_path`]): by
/// its hint, or by any of its value names.
#[must_use]
pub fn takes_path(arg: &Arg) -> bool {
    let hint = arg.get_value_hint();
    match arg.get_value_names() {
        Some(ns) if !ns.is_empty() => ns.iter().any(|n| is_path(hint, n.as_str())),
        _ => is_path(hint, ""),
    }
}

/// Whether `path` is there to read: a file or folder, or a run's prefix
/// (an embedding's or a peak-to-gene's).
fn is_there(path: &str) -> bool {
    use crate::peak_to_gene::natto::causal_links;
    Path::new(path).exists() || is_run(&prefix_of(path)) || causal_links::is_run(path)
}

/// Why a line parsed as `m` by `cmd` cannot start: the first file given on
/// it to read that is not there. A file is read when its flag takes a path
/// ([`takes_path`]) and the line does not write it (one of `made`, the
/// files the line writes).
#[must_use]
pub fn missing_input(cmd: &Command, m: &ArgMatches, made: &[PathBuf]) -> Option<String> {
    settable(cmd).filter(|a| takes_path(a)).find_map(|a| {
        let id = a.get_id().as_str();
        // legume-tui's `given_words`, but this is built without the tui.
        if m.value_source(id) != Some(clap::parser::ValueSource::CommandLine) {
            return None;
        }
        let path = m
            .get_raw(id)?
            .map(|v| v.to_string_lossy())
            .filter(|p| !made.iter().any(|w| w == Path::new(p.as_ref())))
            .find(|p| !is_there(p))?;
        let flag = a.get_long().unwrap_or(id);
        Some(unjoined(&path).unwrap_or_else(|| format!("--{flag} {path} does not exist")))
    })
}

/// What `step`'s line `m` (parsed by `cmd`) writes, once it may start: its
/// files to read there.
pub fn checked(step: &Step, cmd: &Command, m: &ArgMatches) -> Result<Vec<PathBuf>, String> {
    let made = (step.outputs)(m).map_err(|e| format!("{e:#}"))?;
    match missing_input(cmd, m, &made) {
        Some(why) => Err(why),
        None => Ok(made),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_found_by_its_alias() {
        assert_eq!(step("embed-p2g").unwrap().name, "embed-peak-to-gene");
        assert_eq!(step("p2g natto").unwrap().name, "peak-to-gene natto");
        assert!(step("nope").is_err());
        let line: Vec<String> = ["p2g", "corr-bg", "--rna", "r"].map(String::from).into();
        let (s, argv) = step_of_line(&line).unwrap();
        assert_eq!(s.name, "peak-to-gene corr-bg");
        assert_eq!(argv, ["--rna", "r"]);
        let line: Vec<String> = ["embed-p2g", "--rna", "r"].map(String::from).into();
        assert_eq!(step_of_line(&line).unwrap().0.name, "embed-peak-to-gene");
        assert!(step_of_line(&["peak-to-gene".into()]).is_err());
        // each method's alias is peak-to-gene's
        for s in STEPS {
            if let Some(word) = s.name.strip_prefix("peak-to-gene ") {
                assert_eq!(
                    s.aliases,
                    [format!("{} {word}", P2G_ALIASES[0])],
                    "{}",
                    s.name
                );
            }
        }
    }

    #[test]
    fn a_job_that_died_runs_again_and_one_that_finished_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let there = |name: &str| {
            let file = dir.path().join(name);
            std::fs::write(&file, "").unwrap();
            file
        };
        // of a whole run, any file there is refused
        let whole = [
            there("r.corr_links.parquet"),
            dir.path().join("r.corr.run.json"),
        ];
        assert!(not_over(&whole, "").is_err());
        let job = [
            there("r.job1of2.corr_links.parquet"),
            dir.path().join("r.job1of2.corr.run.json"),
        ];
        assert!(not_over(&job, "").is_ok());
        // but a file that is not its own, as a QC report, is kept
        let report = [&job[..], &[there("qc.tsv")]].concat();
        let err = not_over(&report, "").unwrap_err().to_string();
        assert!(err.contains("qc.tsv") && err.contains("remove it"), "{err}");
        there("r.job1of2.corr.run.json");
        let err = not_over(&job, "").unwrap_err().to_string();
        assert!(err.contains("has finished"), "{err}");
    }

    #[test]
    fn the_count_files_take_paths() {
        let cmd = EMBED_P2G.command();
        for long in ["data", "rna", "atac", "gene-coords", "covariate-genes"] {
            let a = cmd.get_arguments().find(|a| a.get_long() == Some(long));
            assert!(a.is_some_and(takes_path), "--{long}");
        }
        let out = cmd.get_arguments().find(|a| a.get_long() == Some("out"));
        assert!(!out.is_some_and(takes_path));
    }
}
