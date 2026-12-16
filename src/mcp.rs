//! `chickpea mcp`: chickpea as a Model Context Protocol server. Its tools
//! list each step's flags (embed-peak-to-gene, each peak-to-gene method,
//! link), run it
//! as a child `chickpea` (a background job unless asked otherwise, since a
//! run takes minutes to hours) in the project's records, and read the links
//! a run wrote.

use crate::embed_peak_to_gene::link_tables::{prefix_of, read_links, table, trained_run, LINKS};
use crate::embed_peak_to_gene::{EmbedPeakToGeneArgs, RegroupArgs};
use crate::link::LinkArgs;
use crate::peak_to_gene::method_files::Method;
use crate::peak_to_gene::pair_scores;
use crate::peak_to_gene::{NattoArgs, ScoredMethod};
use crate::run_record::tidy;
use crate::steps::{
    self, not_over, takes_path, Step, EMBED_P2G, LINK, P2G_ABC, P2G_CORR, P2G_CORR_BG, P2G_JOIN,
    P2G_NATTO, P2G_OLS, P2G_SCARLINK, P2G_SNAPATAC, REGROUP,
};
use anyhow::Context;
use legume_mcp::cli::{check, describe, find, settable, to_argv};
use legume_mcp::{command_line, parse_args, shown_path, Call, Content, Handler, ToolSpec};
use rustc_hash::FxHashSet;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

mod tool_specs;
use tool_specs::specs;

/// The view tools: the `tui` feature's viewer, or none without it.
#[cfg(feature = "tui")]
use crate::view::mcp as viewer;

#[cfg(not(feature = "tui"))]
mod viewer {
    use legume_mcp::{Call, Content, ToolSpec};
    use serde_json::Value;

    /// No viewer: it lists no tools and answers none.
    #[derive(Default)]
    pub struct Viewer;

    impl Viewer {
        pub fn call(&mut self, name: &str, _: Value, _: &Call) -> anyhow::Result<Vec<Content>> {
            unreachable!("{name}: no view tool is listed without the tui feature")
        }

        #[must_use]
        pub fn answers(_: &str) -> bool {
            false
        }
    }

    #[must_use]
    pub fn specs() -> Vec<ToolSpec> {
        Vec::new()
    }
}

/// The server's name, as `initialize` reports it.
pub const SERVER: &str = "chickpea";

/// What the agent is told when it connects: what the tools are for, and in
/// which order to call them.
pub const INSTRUCTIONS: &str = "\
Use chickpea's MCP tools to link ATAC peaks to RNA genes in paired single-cell \
RNA + ATAC data. `embed_p2g_flags` lists embed-peak-to-gene's flags (help, default, \
choices). `embed_p2g_run` runs it on each sample's RNA and ATAC counts for the \
same barcodes (rna and atac, one file each per sample; or data, the files in \
any order, paired by name, a file of genes and peaks together a sample by \
itself), with gene positions from gene_coords (a gene, chr, tss TSV) or \
gff_file: checked as chickpea parses it, in the background (follow its job \
with `job_status` / `job_wait`), and never over a run. A background run \
goes on `chickpea run`'s screen in a session of its own: tell the user the \
`chickpea attach` command its status names, which shows it. When it is done, \
`embed_p2g_links` reads the run's links (gene, peak, distance, abc, gate, corr, \
score), the best first, for all genes or the ones named. Per-group links come \
from chickpea's own Leiden clusters, or from cell types: give embed_p2g_run `groups` \
(a lupin round's manifest, its argmax table, or a cell, group table), or redo \
a finished run's groups in minutes with `embed_p2g_regroup`. To look at a run as \
`chickpea view` does: `view_open` it, then `view_genome` ranks its genes by \
their links and `view_locus` shows one gene's cis peaks; `view_export` writes \
either as PDF or PNG.\n\
\n\
Peak-to-gene links by one method each, on the same inputs: `p2g_natto_run` \
fine-maps each gene's cis peaks on cells (causal links: theta, se, z, z_test, \
pvalue, pip, effect), and `p2g_scarlink_run`, `p2g_snapatac_run`, \
`p2g_ols_run`, `p2g_corr_run`, `p2g_corr_bg_run` and `p2g_abc_run` score every \
cis pair by SCARlink's gene model, SnapATAC's logistic regression of the \
binarized peak on expression, least squares (on the confounders with `adjust`), correlation, \
correlation against matched background peaks, and the ABC contact share (score, z); each step's \
flags from its `_flags` tool. `p2g_links` reads any of their links, the best \
first. A genome-wide run splits into jobs that need nothing of each other, for a \
cluster: every job the same call or command and out, with the flag `job` (`--job K/N`, K \
from 1), in a Slurm array of 50 `#SBATCH --array=1-50` and `--job \
$SLURM_ARRAY_TASK_ID/50`; then `p2g_join` makes them the one run the other tools \
read, and says which to run again if some have not finished. `link_run` runs peak-to-gene natto, then embed-peak-to-gene with its \
causal links as the gate prior, under one out prefix (its flags from \
`link_flags`); read its causal links with `p2g_links` and the embedding's \
with `embed_p2g_links`.";

/// A run's own arguments, by clap id, which is also how the run tools
/// (`embed_p2g_run`, `p2g_natto_run`, ..., `link_run`) name them: given by name, never
/// as flags.
const OWN: [&str; 8] = [
    "data",
    "rna",
    "atac",
    "gene_coords",
    "gff_file",
    "batch",
    "groups",
    "out",
];

/// A step an agent runs on paired RNA and ATAC: its tools and what its run
/// needs.
struct Runnable {
    step: &'static Step,
    /// Its tools' stem: `{tool}_flags` lists its flags, `{tool}_run` runs
    /// it; also the name of its default out prefix.
    tool: &'static str,
    /// Every file a run at a prefix may write.
    outputs_of: fn(&str) -> Vec<PathBuf>,
    /// The calls that read what a run of it wrote: each a tool and its
    /// argument, `{out}` its out prefix.
    read_with: &'static [&'static str],
    /// What a run does, and what its out prefix names: its tools' help.
    about: &'static str,
    writes: &'static str,
}

impl Runnable {
    /// Whether it takes cell groups.
    fn groups(&self) -> bool {
        self.step.inputs.contains(&"groups")
    }
}

const EMBED_RUN: Runnable = Runnable {
    step: &EMBED_P2G,
    tool: "embed_p2g",
    outputs_of: EmbedPeakToGeneArgs::outputs_of,
    read_with: &EMBED_READERS,
    about: "Link cis peaks to genes: chickpea embed-peak-to-gene on paired RNA and ATAC counts",
    writes: "{out}.links.parquet and the rest",
};

const P2G_NATTO_RUN: Runnable = Runnable {
    step: &P2G_NATTO,
    tool: "p2g_natto",
    outputs_of: NattoArgs::outputs_of,
    read_with: &["p2g_links {out}"],
    about: "Causal cis links: chickpea peak-to-gene natto, fine-mapping each gene's cis peaks \
            on the cells of paired RNA and ATAC counts (PIPs and credible sets)",
    writes: "{out}.causal_links.parquet and the rest",
};

/// The run of a method that scores pairs, `$method`, whose files' stem is
/// `$stem` (its `stem()`): tools `p2g_{stem}_*`, read from its links table.
macro_rules! scored_runnable {
    ($step:expr, $stem:literal, $method:expr, $about:literal) => {
        Runnable {
            step: &$step,
            tool: concat!("p2g_", $stem),
            outputs_of: |out| pair_scores::outputs_of($method, out),
            read_with: &[concat!("p2g_links {out}.", $stem, "_links.parquet")],
            about: $about,
            writes: concat!("{out}.", $stem, "_links.parquet"),
        }
    };
}

const P2G_SCARLINK_RUN: Runnable = scored_runnable!(
    P2G_SCARLINK,
    "scarlink",
    ScoredMethod::Scarlink,
    "Cis links by SCARlink's gene model: chickpea peak-to-gene scarlink, a non-negative \
     Poisson regression of each gene's expression on its cis peaks over the cells of paired \
     RNA and ATAC counts; each pair's mean absolute Shapley value, the gene's held-out \
     Spearman fit"
);
const P2G_SNAPATAC_RUN: Runnable = scored_runnable!(
    P2G_SNAPATAC,
    "snapatac",
    ScoredMethod::SnapAtac,
    "Cis links by SnapATAC's model: chickpea peak-to-gene snapatac, a logistic regression of \
     each cis peak, binarized (counts above the 99.9th percentile of every peak's nonzero counts set to 0), on each \
     gene's expression over the cells of paired RNA and ATAC counts; its coefficient and \
     Wald z (SnapATAC counts only a positive z as a link)"
);
const P2G_OLS_RUN: Runnable = scored_runnable!(
    P2G_OLS,
    "ols",
    ScoredMethod::Ols,
    "Cis links by least squares: chickpea peak-to-gene ols, each gene's expression on each \
     cis peak open or not over the cells of paired RNA and ATAC counts, with an intercept \
     (with the flag adjust, also on natto's confounders); its effect and Wald z"
);
const P2G_CORR_RUN: Runnable = scored_runnable!(
    P2G_CORR,
    "corr",
    ScoredMethod::Corr,
    "Cis links by correlation: chickpea peak-to-gene corr, Pearson's r of each gene's \
     expression with each cis peak's counts over the cells of paired RNA and ATAC counts, \
     and Fisher's z"
);
const P2G_CORR_BG_RUN: Runnable = scored_runnable!(
    P2G_CORR_BG,
    "corr_bg",
    ScoredMethod::CorrBg,
    "Cis links by correlation against a background, as Signac's LinkPeaks: chickpea \
     peak-to-gene corr-bg, each pair's r set against peaks on other chromosomes matched on \
     openness and width"
);
const P2G_ABC_RUN: Runnable = scored_runnable!(
    P2G_ABC,
    "abc",
    ScoredMethod::Abc,
    "Cis links by distance alone: chickpea peak-to-gene abc, each open pair's ABC contact \
     share among its gene's cis candidates"
);

const LINK_RUN: Runnable = Runnable {
    step: &LINK,
    tool: "link",
    outputs_of: LinkArgs::outputs_of,
    read_with: &[
        "p2g_links {out}",
        "embed_p2g_links {out}",
        "view_open {out}",
    ],
    about: "Causal cis links, then the embedding with them as its gate prior: chickpea link \
            runs peak-to-gene natto, then embed-peak-to-gene --links, under one out prefix \
            (its flags both steps')",
    writes: "both steps' tables",
};

/// The steps an agent runs.
const RUNNABLE: [&Runnable; 9] = [
    &EMBED_RUN,
    &P2G_NATTO_RUN,
    &P2G_SCARLINK_RUN,
    &P2G_SNAPATAC_RUN,
    &P2G_OLS_RUN,
    &P2G_CORR_RUN,
    &P2G_CORR_BG_RUN,
    &P2G_ABC_RUN,
    &LINK_RUN,
];

/// The tools that read an embed-peak-to-gene (or regrouped) run.
const EMBED_READERS: [&str; 2] = ["embed_p2g_links {out}", "view_open {out}"];

/// The tools, and each step's command line to read the flags from and
/// check a run against.
pub struct Server {
    runs: Vec<(&'static Runnable, clap::Command)>,
    regroup: clap::Command,
    join: clap::Command,
    viewer: viewer::Viewer,
}

impl Default for Server {
    fn default() -> Self {
        // Named `chickpea {step}`, as its messages show it: a name clap
        // keeps for good, made once per server.
        let built = |s: &Step| (s.build)(Box::leak(format!("chickpea {}", s.name).into()));
        Server {
            runs: RUNNABLE.map(|r| (r, built(r.step))).into(),
            regroup: built(&REGROUP),
            join: built(&P2G_JOIN),
            viewer: Default::default(),
        }
    }
}

/// The flags (clap ids) whose value names a file a run writes, though
/// their declaration does not say it is a path (data-beans' `--qc-report`):
/// made absolute as the agent's flags come in, before the line is parsed,
/// so before its outputs are known.
const WRITES: [&str; 1] = ["qc_report"];

/// `flags` (an agent's map of flag to value) with each path from the
/// project's root, as [`push_paths`] gives the run's own: the values of
/// every flag that takes one, or that names a file the run writes. Unknown
/// flags and those of `own` (the tool's own arguments) are left for
/// [`to_argv`] to refuse.
fn absolute_flags(
    cmd: &clap::Command,
    flags: &Map<String, Value>,
    own: &[&str],
) -> Map<String, Value> {
    let mut out = flags.clone();
    for (key, value) in &mut out {
        let Some(arg) = find(cmd, key) else { continue };
        let id = arg.get_id().as_str();
        if own.contains(&id) || (!takes_path(arg) && !WRITES.contains(&id)) {
            continue;
        }
        let absolute = |v: &mut Value| {
            if let Value::String(p) = v {
                *p = shown_path(Path::new(p.as_str()));
            }
        };
        match value {
            Value::Array(vs) => vs.iter_mut().for_each(absolute),
            v => absolute(v),
        }
    }
    out
}

/// `out` as given, from the project's root; else the first prefix named
/// `name` under the project's results at which `outputs_of` finds nothing.
fn out_prefix(
    cx: &Call,
    out: Option<&str>,
    name: &str,
    outputs_of: fn(&str) -> Vec<PathBuf>,
) -> anyhow::Result<String> {
    Ok(match out.map(str::trim) {
        Some(out) if !out.is_empty() => shown_path(Path::new(out)),
        _ => {
            cx.free_prefix(name, |out| Ok(outputs_of(out)), |_| false)
                .context("give out, the output prefix")?
                .0
        }
    })
}

/// What `argv` writes, checked as `step` (whose command line is `cmd`)
/// parses it, its files to read there, each from the project's root;
/// refused when it would write over a run, with what to do `instead`.
fn checked_outputs(
    step: &Step,
    cmd: &clap::Command,
    argv: &[String],
    instead: &str,
) -> anyhow::Result<Vec<PathBuf>> {
    let m = check(cmd, argv)?;
    let made: Vec<PathBuf> = steps::checked(step, cmd, &m)
        .map_err(anyhow::Error::msg)?
        .iter()
        .map(|p| shown_path(p).into())
        .collect();
    not_over(&made, instead)?;
    Ok(made)
}

impl Handler for Server {
    fn tools(&self) -> Vec<ToolSpec> {
        [specs(), viewer::specs()].concat()
    }

    fn call(&mut self, name: &str, args: Value, cx: &Call) -> anyhow::Result<Vec<Content>> {
        if viewer::Viewer::answers(name) {
            return self.viewer.call(name, args, cx);
        }
        // A step's `{tool}_flags` or `{tool}_run`.
        let step = |suffix: &str| {
            let tool = name.strip_suffix(suffix)?;
            self.runs.iter().find(|(r, _)| r.tool == tool)
        };
        if let Some((_, cli)) = step("_flags") {
            return Ok(vec![Content::Json(flags(cli))]);
        }
        if let Some((r, cli)) = step("_run") {
            return Ok(vec![Content::Json(run(r, cli, parse_args(args)?, cx)?)]);
        }
        let reply = match name {
            "p2g_links" => p2g_links(parse_args(args)?)?,
            "p2g_join" => self.join(parse_args(args)?, cx)?,
            "embed_p2g_regroup" => self.regroup(parse_args(args)?, cx)?,
            "embed_p2g_links" => links(parse_args(args)?)?,
            _ => unreachable!("the server answers unknown tools itself"),
        };
        Ok(vec![Content::Json(reply)])
    }
}

/// The flags an agent sees of the step whose command line is `cli`: the
/// visible ones, without the run's own.
fn flags(cli: &clap::Command) -> Value {
    let flags: Vec<Value> = settable(cli)
        .filter(|a| !a.is_hide_set() && !OWN.contains(&a.get_id().as_str()))
        .map(describe)
        .collect();
    json!({ "command": cli.get_name(), "flags": flags })
}

/// Run `r`'s step (whose command line is `cli`) as the agent's arguments
/// `a` say, checked first, in the project's records.
fn run(r: &Runnable, cli: &clap::Command, a: RunArgs, cx: &Call) -> anyhow::Result<Value> {
    anyhow::ensure!(
        r.groups() || a.groups.is_none(),
        "{} takes no groups",
        r.step.name
    );
    // The flags first, so a tool argument given among them (an input
    // named there) is refused as misplaced; the files the line reads
    // are checked once it is whole, in `checked_outputs`.
    let flags = absolute_flags(cli, &a.flags, &OWN);
    let flags = to_argv(
        cli,
        &flags,
        &OWN.map(|id| (id, id)),
        &format!("{}_flags", r.tool),
    )?;
    let positions = match (&a.gene_coords, &a.gff_file) {
        (Some(tsv), None) => ("--gene-coords", tsv),
        (None, Some(gff)) => ("--gff-file", gff),
        _ => anyhow::bail!("give one of gene_coords (a gene, chr, tss TSV) or gff_file"),
    };
    let mut argv: Vec<String> = Vec::new();
    for (flag, paths) in [("--data", &a.data), ("--rna", &a.rna), ("--atac", &a.atac)] {
        if let Some(p) = paths {
            push_paths(&mut argv, flag, &p.0);
        }
    }
    for (flag, path) in [positions]
        .into_iter()
        .chain(a.batch.as_ref().map(|b| ("--batch", b)))
        .chain(a.groups.as_ref().map(|g| ("--groups", g)))
    {
        push_paths(&mut argv, flag, std::slice::from_ref(path));
    }
    // a job of a split run, whose tables are read once joined
    let job = flags.iter().any(|f| f.starts_with("--job="));
    anyhow::ensure!(
        !job || a.out.as_deref().is_some_and(|o| !o.trim().is_empty()),
        "give out: the jobs of a run share it"
    );
    let out = out_prefix(cx, a.out.as_deref(), r.tool, r.outputs_of)?;
    argv.extend(["--out".into(), out.clone()]);
    argv.extend(flags);
    let made = checked_outputs(r.step, cli, &argv, "give another out or path")?;

    let files: Vec<&str> = [&a.data, &a.rna, &a.atac]
        .into_iter()
        .flatten()
        .flat_map(|p| p.0.iter().map(String::as_str))
        .collect();
    let summary = format!("{} of {}", r.step.name, files.join(", "));
    let command = r.step.line(&argv);
    launch(
        cx,
        &out,
        &command,
        &made,
        &summary,
        a.background,
        if job {
            &["p2g_join {out} (once every job has ended)"]
        } else {
            r.read_with
        },
    )
}

impl Server {
    /// Join the jobs of a split run, waiting: it only copies their tables.
    fn join(&self, a: JoinCall, cx: &Call) -> anyhow::Result<Value> {
        let out = shown_path(Path::new(a.out.trim()));
        let mut argv = vec!["--out".to_string(), out.clone()];
        if let Some(method) = a.method {
            argv.extend(["--method".into(), method]);
        }
        let made = checked_outputs(&P2G_JOIN, &self.join, &argv, "it may be joined already")?;
        let read: Vec<String> = made
            .iter()
            .map(|file| file.to_string_lossy())
            .filter(|file| file.ends_with("_links.parquet"))
            .map(|file| format!("p2g_links {file}"))
            .collect();
        let read: Vec<&str> = read.iter().map(String::as_str).collect();
        let summary = format!("the jobs of {out} joined");
        launch(
            cx,
            &out,
            &P2G_JOIN.line(&argv),
            &made,
            &summary,
            false,
            &read,
        )
    }

    fn regroup(&self, a: RegroupCall, cx: &Call) -> anyhow::Result<Value> {
        let mut argv: Vec<String> = Vec::new();
        let run = prefix_of(&shown_path(Path::new(&a.run)));
        trained_run(&run)?;
        argv.extend(["--run".into(), run.clone()]);
        if !a.atac.0.is_empty() {
            push_paths(&mut argv, "--atac", &a.atac.0);
        }
        push_paths(&mut argv, "--groups", std::slice::from_ref(&a.groups));
        let name = format!("regroup.{}", groups_name(&a.groups));
        let out = out_prefix(cx, a.out.as_deref(), &name, RegroupArgs::outputs_of)?;
        argv.extend(["--out".into(), out.clone()]);
        let made = checked_outputs(&REGROUP, &self.regroup, &argv, "give another out")?;
        let summary = format!("{run}'s links regrouped by {}", a.groups);
        let command = REGROUP.line(&argv);
        launch(
            cx,
            &out,
            &command,
            &made,
            &summary,
            a.background,
            &EMBED_READERS,
        )
    }
}

/// This binary run with `argv`, at info logs unless `RUST_LOG` says
/// otherwise, so a run's progress reaches whoever follows it.
pub fn own_command<S: AsRef<std::ffi::OsStr>>(
    argv: impl IntoIterator<Item = S>,
) -> anyhow::Result<std::process::Command> {
    let mut cmd = legume_mcp::own_command(argv)?;
    if std::env::var_os("RUST_LOG").is_none() {
        cmd.env("RUST_LOG", "info");
    }
    Ok(cmd)
}

/// Run `chickpea {command}`, which writes `made`, in the project's records:
/// in the background (see [`background`]) or waiting for it; the reply
/// points to the calls that read what it wrote (`read_with`, `{out}` its
/// out prefix).
fn launch(
    cx: &Call,
    out: &str,
    command: &[String],
    made: &[PathBuf],
    summary: &str,
    in_background: bool,
    read_with: &[&str],
) -> anyhow::Result<Value> {
    let cmd = own_command(command)?;
    let read = read_with
        .iter()
        .map(|t| t.replace("{out}", out))
        .collect::<Vec<_>>()
        .join(" or ");
    let mut session: Option<String> = None;
    let (key, job, note) = if in_background {
        let job;
        (job, session) = background(cx, out, command, cmd, made, summary)?;
        let note = match &session {
            Some(s) => format!(
                "it runs on chickpea run's screen in session {s} (`chickpea attach {s}` shows it to the user) and goes on if this server ends; job_wait (id {job}) or job_status until it ends, then {read}"
            ),
            None => format!("job_wait (id {job}) or job_status until it ends, then {read}"),
        };
        ("writes", Some(job), note)
    } else {
        cx.run_making(cmd, made, summary)?;
        ("written", None, format!("{read} to read it"))
    };
    let mut reply = json!({
        "command": format!("chickpea {}", command_line(command)),
        "note": note,
    });
    reply[key] = made.iter().map(|p| p.to_string_lossy()).collect();
    if let Some(job) = job {
        reply["job"] = job.into();
    }
    if let Some(s) = session {
        reply["session"] = s.into();
    }
    Ok(reply)
}

/// A short name for a groups file, for a default out: its file name
/// without the extensions a labels table or a round has (`X.L1.json` is
/// `X.L1`, `X.L1.argmax.tsv.gz` too).
fn groups_name(path: &str) -> String {
    let mut name = Path::new(path)
        .file_name()
        .map_or_else(|| "groups".into(), |n| n.to_string_lossy().into_owned());
    loop {
        let before = name.len();
        for ext in [
            ".gz", ".json", ".tsv", ".csv", ".txt", ".parquet", ".argmax",
        ] {
            if let Some(n) = name.strip_suffix(ext) {
                name = n.to_string();
            }
        }
        if name.len() == before {
            break;
        }
    }
    let name: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.is_empty() {
        "groups".into()
    } else {
        name
    }
}

/// Run `chickpea {command}` in the background: on `chickpea run`'s screen
/// in a detached session, which a person can attach to and which outlives
/// this server; where there are no sessions, as a job of this server's
/// (`record`, the step itself). Its job, and its session if it has one.
fn background(
    cx: &Call,
    out: &str,
    command: &[String],
    record: std::process::Command,
    made: &[PathBuf],
    summary: &str,
) -> anyhow::Result<(String, Option<String>)> {
    #[cfg(all(unix, feature = "tui"))]
    {
        let mut watch = legume_mcp::own_command(["run", "--"])?;
        watch.args(command);
        let label = Path::new(out)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        let started = cx.start_session_job(legume_mcp::SessionJob {
            tool: crate::tui::TOOL,
            screen: "run".into(),
            label,
            watch,
            record,
            outputs: made.to_vec(),
            summary: summary.into(),
        })?;
        Ok((started.job, Some(started.session)))
    }
    #[cfg(not(all(unix, feature = "tui")))]
    {
        let _ = (out, command);
        Ok((cx.spawn_job(record, made, summary)?, None))
    }
}

/// Keep the `top` best of `rows` by `scores`, highest first and undefined
/// (NaN) last.
pub fn best_first(scores: &[f64], rows: &mut Vec<usize>, top: usize) {
    let key = |i: usize| match scores[i] {
        s if s.is_nan() => f64::NEG_INFINITY,
        s => s,
    };
    let order = |&i: &usize, &j: &usize| key(j).total_cmp(&key(i));
    if rows.len() > top {
        rows.select_nth_unstable_by(top, order);
        rows.truncate(top);
    }
    rows.sort_by(order);
}

/// A links tool's reply for the links table `file`, its genes `gene`:
/// the `top` rows best by `score` (each shown by `row`), of all genes or
/// those `wanted`; the number of pairs and of those matched; and the genes
/// wanted with none.
fn links_reply(
    file: &str,
    gene: &[Box<str>],
    score: &[f64],
    wanted: &[String],
    top: usize,
    row: impl Fn(usize) -> Value,
) -> Value {
    let want: FxHashSet<&str> = wanted.iter().map(String::as_str).collect();
    let mut rows: Vec<usize> = (0..gene.len())
        .filter(|&i| want.is_empty() || want.contains(&*gene[i]))
        .collect();
    let matched = rows.len();
    let linked: FxHashSet<&str> = if want.is_empty() {
        FxHashSet::default()
    } else {
        rows.iter().map(|&i| &*gene[i]).collect()
    };
    let missing: Vec<&String> = wanted
        .iter()
        .filter(|g| !linked.contains(g.as_str()))
        .collect();
    best_first(score, &mut rows, top);
    let mut reply = json!({
        "file": file,
        "pairs": gene.len(),
        "matched": matched,
        "links": rows.into_iter().map(row).collect::<Vec<_>>(),
    });
    if !missing.is_empty() {
        reply["no_links"] = json!(missing);
    }
    reply
}

/// A run's links, the best first: all genes', or those of `genes`.
fn links(a: LinksArgs) -> anyhow::Result<Value> {
    // A regrouped run's links are those of the run it regrouped.
    let prefix = prefix_of(&shown_path(Path::new(&a.out)));
    let file = table(&trained_run(&prefix)?, LINKS);
    let file = shown_path(&tidy(Path::new(&file)));
    let l = read_links(&file)?;
    Ok(links_reply(
        &file,
        &l.gene,
        &l.score,
        &a.genes,
        a.top,
        |i| {
            let mut row = json!({
                "gene": l.gene[i],
                "peak": l.peak[i],
                "distance": l.distance[i] as i64,
                "abc": l.abc[i],
                "gate": l.gate[i],
                "corr": l.corr[i],
                "score": l.score[i],
            });
            if let Some(pip) = &l.pip {
                row["pip"] = pip[i].into();
            }
            row
        },
    ))
}

/// A peak-to-gene run's links, the best first (natto's by PIP): all
/// genes', or those of `genes`. The method is the one its file names,
/// else `method`, else natto; the two must agree.
fn p2g_links(a: P2gLinksArgs) -> anyhow::Result<Value> {
    let given = shown_path(Path::new(&a.out));
    let method = |name: &str| {
        Method::named(name).with_context(|| {
            let names = Method::names().join(", ");
            format!("no peak-to-gene method {name:?}: {names}")
        })
    };
    let asked = a.method.as_deref().map(method).transpose()?;
    let (found, prefix) =
        Method::of_file(&given).map_or((None, &*given), |(m, prefix)| (Some(m), prefix));
    if let (Some(found), Some(asked)) = (found, asked) {
        anyhow::ensure!(
            found == asked,
            "{given} is a peak-to-gene {} run's, not {}'s",
            found.name(),
            asked.name()
        );
    }
    match found.or(asked).unwrap_or(Method::Natto) {
        Method::Scored(m) => scored_links(m, prefix, &a.genes, a.top),
        Method::Natto => causal_links(prefix, &a.genes, a.top),
    }
}

/// A scored peak-to-gene run's links, by the `|z|` each is called by
/// (negative links are as strong as positive ones, but `snapatac`'s
/// one-sided test calls none) or by `score` as `method` ranks them.
fn scored_links(
    method: ScoredMethod,
    prefix: &str,
    genes: &[String],
    top: usize,
) -> anyhow::Result<Value> {
    let file = pair_scores::links_table(method, prefix);
    let file = shown_path(&tidy(Path::new(&file)));
    let l = pair_scores::read_links(&file)?;
    let called_by = method.links_called_by();
    let rank: Vec<f64> = l
        .score
        .iter()
        .zip(&l.z)
        .map(|(&s, &z)| called_by.link_value(s, z).abs())
        .collect();
    let mut reply = links_reply(&file, &l.gene, &rank, genes, top, |i| {
        let mut row = json!({
            "gene": l.gene[i],
            "peak": l.peak[i],
            "distance": l.distance[i] as i64,
            "score": l.score[i],
            "z": l.z[i],
        });
        if let Some(fit) = &l.fit {
            row["fit"] = json!(fit[i]);
        }
        row
    });
    reply["method"] = json!(method.name());
    Ok(reply)
}

/// `p2g_join`'s arguments.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JoinCall {
    out: String,
    method: Option<String>,
}

/// A natto run's causal links, the highest PIP first.
fn causal_links(prefix: &str, genes: &[String], top: usize) -> anyhow::Result<Value> {
    use crate::peak_to_gene::natto::causal_links as causal;
    let file = causal::table(prefix, causal::LINKS);
    let file = shown_path(&tidy(Path::new(&file)));
    let l = causal::read_links(&file)?;
    Ok(links_reply(&file, &l.gene, &l.pip, genes, top, |i| {
        let mut row = json!({
            "gene": l.gene[i],
            "peak": l.peak[i],
            "distance": l.distance[i] as i64,
            "theta": l.theta[i],
            "se": l.se[i],
            "z": l.z[i],
            "pip": l.pip[i],
            "effect": l.effect[i] as i64,
        });
        for (name, of) in [("z_test", &l.z_test), ("pvalue", &l.pvalue)] {
            if let Some(of) = of {
                row[name] = json!(of[i]);
            }
        }
        row
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunArgs {
    data: Option<Paths>,
    rna: Option<Paths>,
    atac: Option<Paths>,
    gene_coords: Option<String>,
    gff_file: Option<String>,
    batch: Option<String>,
    groups: Option<String>,
    out: Option<String>,
    #[serde(default)]
    flags: Map<String, Value>,
    #[serde(default = "in_background")]
    background: bool,
}

/// `flag` and `paths`, each from the project's root: the records' replay
/// of a run reads the same files wherever it starts.
fn push_paths(argv: &mut Vec<String>, flag: &str, paths: &[String]) {
    argv.push(flag.into());
    argv.extend(paths.iter().map(|p| shown_path(Path::new(p))));
}

/// Paths, one per sample: a list, or one path as a string.
#[derive(Deserialize, Default)]
#[serde(from = "OneOrMany")]
struct Paths(Vec<String>);

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl From<OneOrMany> for Paths {
    fn from(v: OneOrMany) -> Self {
        match v {
            OneOrMany::One(p) => Self(vec![p]),
            OneOrMany::Many(ps) => Self(ps),
        }
    }
}

fn in_background() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegroupCall {
    run: String,
    #[serde(default)]
    atac: Paths,
    groups: String,
    out: Option<String>,
    #[serde(default)]
    background: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LinksArgs {
    out: String,
    #[serde(default)]
    genes: Vec<String>,
    #[serde(default = "top_links")]
    top: usize,
}

/// `p2g_links`' arguments: a links tool's, and the method.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct P2gLinksArgs {
    out: String,
    #[serde(default)]
    genes: Vec<String>,
    #[serde(default = "top_links")]
    top: usize,
    method: Option<String>,
}

fn top_links() -> usize {
    20
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scored_runs_tools_and_table_are_its_methods() {
        // every scored method has its tool among the runnable ones
        for m in ScoredMethod::ALL {
            let tool = format!("p2g_{}", m.stem());
            let r = RUNNABLE
                .iter()
                .find(|r| r.tool == tool)
                .unwrap_or_else(|| panic!("no tool {tool}"));
            assert_eq!(r.step.name, format!("peak-to-gene {}", m.name()));
            assert_eq!(r.writes, pair_scores::links_table(m, "{out}"));
            assert_eq!(r.read_with, [format!("p2g_links {}", r.writes)]);
        }
    }

    #[test]
    fn a_groups_file_names_its_regroup() {
        assert_eq!(groups_name("lupin/X.L1.json"), "X.L1");
        assert_eq!(groups_name("X.L1.argmax.tsv.gz"), "X.L1");
        assert_eq!(groups_name("my groups.csv"), "my_groups");
    }
}
