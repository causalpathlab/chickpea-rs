//! `chickpea mcp`: chickpea as a Model Context Protocol server. Its tools
//! list each step's flags (embed-peak-to-gene, peak-to-gene, link), run it
//! as a child `chickpea` (a background job unless asked otherwise, since a
//! run takes minutes to hours) in the project's records, and read the links
//! a run wrote.

use crate::embed_peak_to_gene::link_tables::{prefix_of, read_links, table, trained_run, LINKS};
use crate::embed_peak_to_gene::{EmbedPeakToGeneArgs, RegroupArgs};
use crate::link::LinkArgs;
use crate::peak_to_gene::PeakToGeneArgs;
use crate::run_record::tidy;
use crate::steps::{self, not_over, takes_path, Step, EMBED_P2G, LINK, P2G, REGROUP};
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
Causal links: `p2g_run` runs peak-to-gene on the same inputs, fine-mapping \
each gene's cis peaks on cells (its flags from `p2g_flags`), and `p2g_links` \
reads its links (theta, se, z, pip, effect), highest PIP first. `link_run` \
runs peak-to-gene, then embed-peak-to-gene with its causal links as the gate \
prior, under one out prefix (its flags from `link_flags`); read its causal \
links with `p2g_links` and the embedding's with `embed_p2g_links`.";

/// A run's own arguments, by clap id, which is also how the run tools
/// (`embed_p2g_run`, `p2g_run`, `link_run`) name them: given by name, never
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
    /// The tools that read what a run of it wrote.
    read_with: &'static [&'static str],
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
};

const P2G_RUN: Runnable = Runnable {
    step: &P2G,
    tool: "p2g",
    outputs_of: PeakToGeneArgs::outputs_of,
    read_with: &["p2g_links"],
};

const LINK_RUN: Runnable = Runnable {
    step: &LINK,
    tool: "link",
    outputs_of: LinkArgs::outputs_of,
    read_with: &["p2g_links", "embed_p2g_links", "view_open"],
};

/// The steps an agent runs.
const RUNNABLE: [&Runnable; 3] = [&EMBED_RUN, &P2G_RUN, &LINK_RUN];

/// The tools that read an embed-peak-to-gene (or regrouped) run.
const EMBED_READERS: [&str; 2] = ["embed_p2g_links", "view_open"];

/// The tools, and each step's command line to read the flags from and
/// check a run against.
pub struct Server {
    runs: Vec<(&'static Runnable, clap::Command)>,
    regroup: clap::Command,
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
            "p2g_links" => causal_links(parse_args(args)?)?,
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
    let command = [String::from(r.step.name)]
        .into_iter()
        .chain(argv)
        .collect::<Vec<_>>();
    launch(
        cx,
        &out,
        &command,
        &made,
        &summary,
        a.background,
        r.read_with,
    )
}

impl Server {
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
        let command = [String::from(REGROUP.name)]
            .into_iter()
            .chain(argv)
            .collect::<Vec<_>>();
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
/// points to the tools that read what it wrote (`read_with`).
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
        .map(|t| format!("{t} {out}"))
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

/// A peak-to-gene run's causal links, the highest PIP first: all genes',
/// or those of `genes`.
fn causal_links(a: LinksArgs) -> anyhow::Result<Value> {
    use crate::peak_to_gene::causal_links as causal;
    let given = shown_path(Path::new(&a.out));
    let file = causal::table(causal::prefix_of(&given), causal::LINKS);
    let file = shown_path(&tidy(Path::new(&file)));
    let l = causal::read_links(&file)?;
    Ok(links_reply(&file, &l.gene, &l.pip, &a.genes, a.top, |i| {
        json!({
            "gene": l.gene[i],
            "peak": l.peak[i],
            "distance": l.distance[i] as i64,
            "theta": l.theta[i],
            "se": l.se[i],
            "z": l.z[i],
            "pip": l.pip[i],
            "effect": l.effect[i] as i64,
        })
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

fn top_links() -> usize {
    20
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_groups_file_names_its_regroup() {
        assert_eq!(groups_name("lupin/X.L1.json"), "X.L1");
        assert_eq!(groups_name("X.L1.argmax.tsv.gz"), "X.L1");
        assert_eq!(groups_name("my groups.csv"), "my_groups");
    }
}
