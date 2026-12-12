//! The viewer's tools for `chickpea mcp`: open a run, then look at it
//! genome-wide or at a gene's locus. What is looked at stays set between
//! calls, as on `chickpea view`, so a call passes only what changes. The
//! argument names mean what they mean in pinto's and senna's view tools.

use super::data::{Run, Summary};
use super::State;
use legume_mcp::{shown_path, Call, Content, ToolSpec};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

/// Links a locus lists, and genes the genome-wide view lists, by default.
const DEFAULT_N: usize = 20;

/// The viewer, as the server holds it between calls.
#[derive(Default)]
pub struct Viewer {
    state: Option<State>,
}

impl Viewer {
    /// Answer `name`, one of [`specs`]'s tools.
    pub fn call(&mut self, name: &str, args: Value, cx: &Call) -> anyhow::Result<Vec<Content>> {
        let json = |v: anyhow::Result<Value>| Ok(vec![Content::Json(v?)]);
        match name {
            "view_open" => json(self.open(legume_mcp::parse_args(args)?)),
            "view_genome" => self.genome(legume_mcp::parse_args(args)?),
            "view_locus" => self.locus(legume_mcp::parse_args(args)?),
            "view_export" => json(self.export(legume_mcp::parse_args(args)?, cx)),
            _ => unreachable!("only the view tools reach the viewer"),
        }
    }

    /// Whether `name` is one of the viewer's tools.
    #[must_use]
    pub fn answers(name: &str) -> bool {
        name.starts_with("view_")
    }

    fn state(&mut self) -> anyhow::Result<&mut State> {
        self.state
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("no run open: view_open one first"))
    }

    fn open(&mut self, a: OpenArgs) -> anyhow::Result<Value> {
        let paths: Vec<String> = std::iter::once(&a.prefix)
            .chain(&a.with)
            .map(|p| shown_path(Path::new(p)))
            .collect();
        let run = Run::open(&paths)?;
        let mut reply = run.describe();
        self.state = Some(State::new(run));
        reply["next"] =
            "view_genome ranks the genes by their links; view_locus {gene} shows one gene's".into();
        Ok(reply)
    }

    fn genome(&mut self, a: GenomeArgs) -> anyhow::Result<Vec<Content>> {
        let state = self.state()?;
        all_or_nothing(state, |state| {
            set(
                state,
                a.measure.as_deref(),
                a.summary.as_deref(),
                a.count_cutoff,
                a.call_cutoff,
            )?;
            anyhow::ensure!(
                state.settings.summary.is_effect()
                    || (a.bar_se.is_none() && a.call_cutoff.is_none()),
                "bar_se and call_cutoff go with summary effect"
            );
            if let Some(k) = a.bar_se {
                state.set_bar_se(k)?;
            }
            if let Some(c) = &a.chr {
                state.show_chr(c)?;
            }
            if let Some(g) = &a.gene {
                state.set_gene(g)?;
            }
            Ok(())
        })?;
        state.settings.genome_view.focus = state.settings.gene;
        let genome = state.genome();
        let run = &state.run;
        let (from, span) = state.settings.genome_view.window();
        let in_sight: rustc_hash::FxHashSet<usize> = genome
            .in_view(&state.settings.genome_view)
            .map(|p| p.0)
            .collect();
        let ranked = run.ranked(state.settings.measure, state.settings.summary);
        let genes: Vec<Value> = ranked
            .iter()
            .filter(|&&(g, v)| in_sight.contains(&g) && genome.named(g, v))
            .take(a.n.unwrap_or(DEFAULT_N))
            .map(|&(g, v)| {
                let mut row = json!({
                    "gene": run.genes[g],
                    "value": finite(v),
                    "candidates": run.n_candidates(g),
                });
                if let Some(&se) = genome.calls.get(&g) {
                    row["se"] = finite(se);
                }
                if let Some(t) = &run.tss[g] {
                    row["chr"] = t.chr.to_string().into();
                    row["tss"] = t.tss.into();
                }
                row
            })
            .collect();
        let reply = json!({
            "run": run.prefix,
            "measure": run.measure_name(state.settings.measure),
            "summary": state.settings.summary.name(),
            "shown": shown_part(&genome, from, span),
            "genes": genes,
            "settings": settings(state),
            "next": "view_locus {gene} draws one gene's links; view_export {what: genome, pdf} writes this figure into the records",
        });
        let figure = match a.format.as_deref() {
            Some("text") => {
                let cols = a.width.unwrap_or(120).clamp(40, 400) as u16;
                let rows = a.height.unwrap_or(24).clamp(8, 200) as u16;
                Content::Text(super::text::genome_to_string(
                    &genome,
                    &run.genes,
                    &state.settings.genome_view,
                    cols,
                    rows,
                ))
            }
            None | Some("png") => {
                let w = a.width.unwrap_or(1200).clamp(200, MAX_WIDTH);
                let h = a.height.map(|h| h.clamp(100, MAX_WIDTH));
                Content::Png(state.png(&super::Figure::Genome(genome), w, h)?)
            }
            Some(other) => anyhow::bail!("format {other:?}: png or text"),
        };
        Ok(vec![Content::Json(reply), figure])
    }

    fn locus(&mut self, a: LocusArgs) -> anyhow::Result<Vec<Content>> {
        let state = self.state()?;
        all_or_nothing(state, |state| {
            set(state, a.measure.as_deref(), None, None, None)?;
            if let Some(g) = &a.gene {
                state.set_gene(g)?;
            }
            if let Some(h) = a.half_window {
                state.settings.half_window = (h > 0).then_some(h);
            }
            if let Some(c) = a.cutoff {
                state.settings.style.cutoff = c;
            }
            if let Some(l) = &a.layout {
                state.settings.style.layout = super::figure::Layout::parse(l)?;
            }
            if let Some(m) = &a.marks {
                state.settings.style.marks.clone_from(m);
            }
            if let Some(r) = &a.rows {
                state.settings.style.rows = r
                    .iter()
                    .map(|v| match v {
                        Value::String(s) => state.run.row_of(s),
                        other => state.run.row_of(&other.to_string()),
                    })
                    .collect::<anyhow::Result<_>>()?;
            }
            Ok(())
        })?;
        let g = state
            .settings
            .gene
            .ok_or_else(|| anyhow::anyhow!("give a gene: view_locus {{\"gene\": \"...\"}}"))?;
        let run = &state.run;
        let m = state.settings.measure;
        let links = run.ranked_links(g, m);
        let n = links.len();
        let rows: Vec<Value> = links
            .into_iter()
            .take(a.n.unwrap_or(DEFAULT_N))
            .map(|l| {
                let mut row = json!({"peak": l.peak, "distance": l.distance});
                for c in run.measures() {
                    row[run.measure_name(c).as_str()] = finite(l.get(c));
                }
                row
            })
            .collect();
        let mut reply = json!({
            "gene": run.genes[g],
            "measure": run.measure_name(m),
            "candidates": n,
            "links": rows,
            "settings": settings(state),
        });
        let mut out = Vec::new();
        match state.locus() {
            Some(locus) => {
                reply["chr"] = locus.tss.chr.to_string().into();
                reply["tss"] = locus.tss.tss.into();
                reply["window"] = json!([locus.lo, locus.hi]);
                reply["rows"] = state
                    .settings.style
                    .rows_of(&locus)
                    .into_iter()
                    .map(|i| {
                        let r = &locus.rows[i];
                        json!({"row": i, "name": run.row_name(i), "label": r.label, "cells": r.cells})
                    })
                    .collect();
                if locus.tss.inferred {
                    reply["tss_inferred"] = true.into();
                }
                if run.has_embedding && !run.has_rates() {
                    reply["note"] =
                        "this run kept no peak_rates: one embedding row, the run's own values"
                            .into();
                }
                if a.format.as_deref() == Some("text") {
                    let cols = a.width.unwrap_or(120).clamp(40, 400) as u16;
                    reply["next"] = "view_locus {format: png} draws it as a picture".into();
                    out.push(Content::Json(reply));
                    out.push(Content::Text(super::text::to_string(
                        &locus,
                        &state.settings.style,
                        cols,
                    )));
                    return Ok(out);
                }
                anyhow::ensure!(
                    a.format.as_deref().is_none_or(|f| f == "png"),
                    "format: png or text"
                );
                let w = a.width.unwrap_or(1200).clamp(200, MAX_WIDTH);
                let h = a.height.map(|h| h.clamp(100, MAX_WIDTH));
                let png = state.png(&super::Figure::Locus(locus), w, h)?;
                reply["next"] =
                    "view_export {pdf} writes this figure into the records; view_locus changes it"
                        .into();
                out.push(Content::Json(reply));
                out.push(Content::Png(png));
            }
            None => {
                reply["note"] = "the gene has no place on the genome: no figure".into();
                out.push(Content::Json(reply));
            }
        }
        Ok(out)
    }

    /// The locus figure as it is set, written by `chickpea view` as a step
    /// of the records, so the driver script draws it again.
    fn export(&mut self, a: ExportArgs, cx: &Call) -> anyhow::Result<Value> {
        let state = self.state()?;
        anyhow::ensure!(a.pdf.is_some() || a.png.is_some(), "give pdf, png or both");
        let genome = match a.what.as_deref() {
            None | Some("locus") => false,
            Some("genome") => true,
            Some(other) => anyhow::bail!("what {other:?}: locus or genome"),
        };
        let by_chr = a.by_chr == Some(true);
        anyhow::ensure!(
            !by_chr || genome,
            "by_chr draws the genome-wide view: what genome"
        );
        let mut argv: Vec<String> = vec!["view".into(), state.run.sources[0].clone()];
        for more in &state.run.sources[1..] {
            argv.extend(["--with".into(), more.clone()]);
        }
        argv.extend([
            "--measure".into(),
            state.run.measure_name(state.settings.measure),
        ]);
        if let Some(g) = state.settings.gene {
            argv.extend(["--gene".into(), state.run.genes[g].to_string()]);
        }
        if genome {
            argv.push("--genome".into());
            match state.settings.summary {
                Summary::Best => {}
                Summary::Count(c) => argv.extend([
                    "--summary".into(),
                    "count".into(),
                    "--count-cutoff".into(),
                    c.to_string(),
                ]),
                Summary::Effect(c) => argv.extend([
                    "--summary".into(),
                    "effect".into(),
                    "--call-cutoff".into(),
                    c.to_string(),
                    "--bar-se".into(),
                    state.settings.bar_se.to_string(),
                ]),
            }
            if by_chr {
                argv.push("--by-chr".into());
            }
            let (from, span) = state.settings.genome_view.window();
            if span < 0.999 && !by_chr {
                // Only a whole chromosome can be named on the line.
                let g = state.genome();
                let name = g.whole_chrom(from, span).ok_or_else(|| {
                    anyhow::anyhow!("the genome-wide view is zoomed to a part that is not one chromosome: view_genome {{chr}} or {{chr: \"\"}} first")
                })?;
                argv.extend(["--chr".into(), name.to_string()]);
            }
        } else {
            anyhow::ensure!(
                state.settings.gene.is_some(),
                "no gene shown: view_locus one first"
            );
        }
        argv.extend(["--cutoff".into(), state.settings.style.cutoff.to_string()]);
        argv.extend(["--layout".into(), state.settings.style.layout.name()]);
        if let Some(h) = state.settings.half_window {
            argv.extend(["--half-window".into(), h.to_string()]);
        }
        for m in &state.settings.style.marks {
            argv.extend(["--mark".into(), m.to_string()]);
        }
        if !state.settings.style.rows.is_empty() {
            // By name, unless a name would not survive the comma list.
            let names: Vec<String> = state
                .settings
                .style
                .rows
                .iter()
                .map(|&r| state.run.row_name(r))
                .collect();
            let rows: Vec<String> = if names.iter().any(|n| n.contains(',')) {
                state
                    .settings
                    .style
                    .rows
                    .iter()
                    .map(usize::to_string)
                    .collect()
            } else {
                names
            };
            argv.extend(["--rows".into(), rows.join(",")]);
        }
        let mut made = Vec::new();
        for (flag, path) in [("--pdf", &a.pdf), ("--png", &a.png)] {
            if let Some(p) = path {
                let p = shown_path(Path::new(p));
                argv.extend([flag.into(), p.clone()]);
                // With by_chr, a PNG for each chromosome instead of the one named.
                if flag == "--png" {
                    let views = super::genome_views(state, &state.genome(), by_chr);
                    made.extend(super::png_paths(Path::new(&p), &views, by_chr));
                } else {
                    made.push(std::path::PathBuf::from(p));
                }
            }
        }
        if let Some(w) = a.width_in {
            argv.extend(["--width-in".into(), w.to_string()]);
        }
        if let Some(h) = a.height_in {
            argv.extend(["--height-in".into(), h.to_string()]);
        }
        if let Some(d) = a.dpi {
            argv.extend(["--dpi".into(), d.to_string()]);
        }
        let summary = match (genome, state.settings.gene) {
            (true, _) => format!("genome-wide figure of {}", state.run.prefix),
            (false, Some(g)) => format!(
                "locus figure of {} in {}",
                state.run.genes[g], state.run.prefix
            ),
            (false, None) => unreachable!("checked above"),
        };
        cx.run_making(legume_mcp::own_command(&argv)?, &made, &summary)?;
        Ok(json!({
            "written": made.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
            "command": format!("chickpea {}", legume_mcp::command_line(&argv)),
            "settings": settings(state),
        }))
    }
}

/// The part of the genome a view shows, in words: the whole genome, a
/// chromosome, or a stretch from one place to another.
fn shown_part(genome: &super::data::Genome, from: f32, span: f32) -> String {
    if span >= 0.999 || genome.chroms.is_empty() {
        return "the whole genome".into();
    }
    if let Some(name) = genome.whole_chrom(from, span) {
        return format!("chromosome {name} ({:.1}% of the genome)", span * 100.0);
    }
    let at = |t: f32, end: bool| {
        let (name, bp) = genome.place_at(t, end);
        format!("{name}:{}", super::figure::bp_text(bp as f32))
    };
    format!(
        "{} to {} ({:.1}% of the genome)",
        at(from, false),
        at(from + span, true),
        span * 100.0
    )
}

/// The settings in effect, as every view_* reply echoes them: they carry
/// over from call to call, into view_export too.
fn settings(state: &State) -> Value {
    let rows: Value = if state.settings.style.rows.is_empty() {
        "all of them".into()
    } else {
        state
            .settings
            .style
            .rows
            .iter()
            .map(|&r| state.run.row_name(r))
            .collect()
    };
    json!({
        "measure": state.run.measure_name(state.settings.measure),
        "summary": state.settings.summary.name(),
        "bar_se": state.settings.bar_se,
        "gene": state.settings.gene.map(|g| state.run.genes[g].to_string()),
        "half_window": state.settings.half_window.map_or_else(|| Value::from("the farthest link"), Value::from),
        "cutoff": state.settings.style.cutoff,
        "layout": state.settings.style.layout.name(),
        "marks": state.settings.style.marks,
        "rows": rows,
        "genome_view": shown_part(&state.genome(), state.settings.genome_view.from, state.settings.genome_view.span),
    })
}

/// Change what the call names, and keep the rest.
fn set(
    state: &mut State,
    measure: Option<&str>,
    summary: Option<&str>,
    count_cutoff: Option<f32>,
    call_cutoff: Option<f32>,
) -> anyhow::Result<()> {
    if let Some(m) = measure {
        let m = state.run.measure(m)?;
        state.set_measure(m);
    }
    let now = state.settings.summary;
    let how = match summary {
        Some("best") => Summary::Best,
        Some("count") => Summary::Count(count_cutoff.unwrap_or(match now {
            Summary::Count(old) => old,
            _ => super::data::COUNT_CUTOFF,
        })),
        Some("effect") => Summary::Effect(call_cutoff.unwrap_or(match now {
            Summary::Effect(old) => old,
            _ => super::data::CALL_CUTOFF,
        })),
        Some(other) => anyhow::bail!("summary {other:?}: best, count or effect"),
        None => match now {
            Summary::Count(old) => Summary::Count(count_cutoff.unwrap_or(old)),
            Summary::Effect(old) => Summary::Effect(call_cutoff.unwrap_or(old)),
            Summary::Best => Summary::Best,
        },
    };
    state.set_summary(how)
}

/// `change` made to `state`'s settings whole, or not at all: a call that
/// is refused part way changes none of them.
fn all_or_nothing(
    state: &mut State,
    change: impl FnOnce(&mut State) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let before = state.settings.clone();
    let done = change(state);
    if done.is_err() {
        state.settings = before;
    }
    done
}

/// A number JSON can carry: NaN as null.
fn finite(x: f32) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenArgs {
    prefix: String,
    #[serde(default)]
    with: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenomeArgs {
    measure: Option<String>,
    summary: Option<String>,
    count_cutoff: Option<f32>,
    call_cutoff: Option<f32>,
    bar_se: Option<f32>,
    chr: Option<String>,
    gene: Option<String>,
    n: Option<usize>,
    format: Option<String>,
    width: Option<usize>,
    height: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LocusArgs {
    gene: Option<String>,
    measure: Option<String>,
    half_window: Option<i64>,
    cutoff: Option<f32>,
    layout: Option<String>,
    marks: Option<Vec<i64>>,
    rows: Option<Vec<Value>>,
    n: Option<usize>,
    width: Option<usize>,
    height: Option<usize>,
    format: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportArgs {
    what: Option<String>,
    pdf: Option<String>,
    png: Option<String>,
    width_in: Option<f32>,
    height_in: Option<f32>,
    dpi: Option<u32>,
    by_chr: Option<bool>,
}

/// The widest figure a call draws, in pixels.
const MAX_WIDTH: usize = 4096;

pub fn specs() -> Vec<ToolSpec> {
    let measure = json!({"type": "string", "description": "What a link is measured by: the embedding's score (gate × corr), gate, corr or abc (the fixed contact prior), or a method view_open lists (natto by PIP, ols, corr and corr-bg by |z|, snapatac by positive z, abc, archr, scarlink and snapatac2 by score) [default: score, or without an embedding the first method; stays set]"});
    vec![
        ToolSpec::new(
            "view_open",
            "Open finished runs to look at, as chickpea view does: an embed-peak-to-gene run, \
             peak-to-gene runs (natto, abc, archr, corr, corr-bg, ols, scarlink, snapatac, snapatac2), or both. Gives their \
             genes, pairs, placed peaks and genes, cell groups (Leiden clusters C0, C1, …, or \
             the cell types it was given) and methods. The view_* tools then look at them.",
            json!({
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "A run's out prefix, or one of its tables ({out}.links.parquet): every run written there is opened"},
                    "with": {"type": "array", "items": {"type": "string"}, "description": "More peak-to-gene runs to show beside it (out prefixes, or one method's table)"},
                },
                "required": ["prefix"],
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "view_genome",
            "The open run genome-wide, as a figure and a table: chromosomes end to end, each \
             linked gene at its TSS by its links in one number (summary best: its best link; \
             count: its links at or above count_cutoff; effect: the effect size of its lead \
             link by natto or ols, the calls with bars of bar_se standard errors each side and a tick at the foot, the \
             rest in gray; a sum is not offered, as it grows with a gene's number of \
             candidates), the best named and the gene in focus ringed. The table lists the \
             genes in sight, highest first (with effect: the calls, largest effect first, \
             with their se). Every setting stays set.",
            json!({
                "type": "object",
                "properties": {
                    "measure": measure,
                    "summary": {"enum": ["best", "count", "effect"], "description": "How a gene's links become one number; effect needs natto or ols as the measure [default: best]"},
                    "count_cutoff": {"type": "number", "description": "With summary count: the least value a link counts at [default: 0.1]"},
                    "bar_se": {"type": "number", "minimum": 0, "description": "With summary effect: how many standard errors each side a call's bars reach, 1.96 for a 95% interval [default: 1]"},
                    "call_cutoff": {"type": "number", "description": "With summary effect: the least PIP a gene's lead link is a call at; a z needs the gene's Bonferroni cutoff as well [default: 0.5]"},
                    "chr": {"type": "string", "description": "Show only this chromosome; \"\" the whole genome again"},
                    "gene": {"type": "string", "description": "The gene to ring (also the one view_locus shows)"},
                    "n": {"type": "integer", "minimum": 1, "description": "How many genes to list [default: 20]"},
                    "format": {"enum": ["png", "text"], "description": "png: the figure as a picture [default]; text: in characters (braille dots), for a client that shows no images"},
                    "width": {"type": "integer", "minimum": 40, "maximum": 4096, "description": "This call only: image width in pixels [default: 1200], or text width in columns [default: 120]"},
                    "height": {"type": "integer", "minimum": 8, "maximum": 4096, "description": "This call only: image height in pixels [default: the figure's own share of its width], or text height in rows [default: 24]"},
                },
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "view_locus",
            "One gene's locus in the open run, as a figure (PNG) and its numbers. The figure has \
             a row for each peak-to-gene method first, its links marginal, over all the cells \
             (natto's PIP from 0.1; a z from the gene's Bonferroni cutoff; a score by the \
             cutoff alone), each on its own scale; then the embedding's row for all the cells \
             and one per cell group: arcs from the TSS to the linked peaks, \
             darker where stronger, over each peak's accessibility in that row; dashed lines at \
             the TSS and at the marks; the window's genes and a scale at the foot. Layout \
             bipartite draws each row as a graph instead: the peaks along its top, under their \
             accessibility, and a straight line from each to the TSS at its foot. In a row a \
             link is its gate (or ABC prior) times its peak's accessibility there, over the \
             gene's candidates, times its corr for score; corr is marginal, so it is drawn in \
             the row of all the cells only. The numbers: the candidates, the best by the \
             measure first, with each method's value. Every setting stays set.",
            json!({
                "type": "object",
                "properties": {
                    "gene": {"type": "string", "description": "The gene, as the run names it"},
                    "measure": measure,
                    "half_window": {"type": "integer", "minimum": 0, "description": "bp each side of the TSS, at least 1000; 0: the gene's farthest link and a tenth more, at least 20 kb [default]"},
                    "cutoff": {"type": "number", "minimum": 0, "maximum": 1, "description": "Leave out links weaker than this share of their row's strongest [default: 0.05]"},
                    "layout": {"enum": super::figure::Layout::names(), "description": "How the picture draws the links: arcs from the gene's TSS, or straight lines from the peaks to the TSS, a bipartite graph [default: arcs]"},
                    "marks": {"type": "array", "items": {"type": "integer"}, "description": "Positions (bp) marked with a dashed line; [] for none"},
                    "rows": {"type": "array", "items": {"type": ["string", "integer"]}, "description": "Rows to show: methods by name, \"all\" (all the cells) and groups by name (as view_open lists them: C0, … or the run's cell types), or by number as view_locus lists them (the methods first); [] for all"},
                    "n": {"type": "integer", "minimum": 1, "description": "How many links to list [default: 20]"},
                    "format": {"enum": ["png", "text"], "description": "png: the figure as a picture [default]; text: a grid in characters, a line per linked peak and a column per row, the link's value there in blocks, for a client that shows no images"},
                    "width": {"type": "integer", "minimum": 40, "maximum": 4096, "description": "This call only: image width in pixels [default: 1200], or text width in columns [default: 120]"},
                    "height": {"type": "integer", "minimum": 100, "maximum": 4096, "description": "This call only: image height in pixels [default: the figure's own share of its width]"},
                },
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "view_export",
            "Write the figure as it is set, the locus (view_locus) or the genome-wide view \
             (view_genome), as a PDF (text kept as text) and/or a PNG, by chickpea view as a \
             step of the project's records. A file is never written over.",
            json!({
                "type": "object",
                "properties": {
                    "what": {"enum": ["locus", "genome"], "description": "Which figure [default: locus]"},
                    "pdf": {"type": "string", "description": "PDF path, ending .pdf"},
                    "png": {"type": "string", "description": "PNG path, ending .png"},
                    "width_in": {"type": "number", "exclusiveMinimum": 0, "description": "Page width in inches [default: 7]"},
                    "height_in": {"type": "number", "exclusiveMinimum": 0, "description": "Page height in inches [default: the figure's own share of its width]"},
                    "by_chr": {"type": "boolean", "description": "With what genome: chromosome by chromosome, a PDF page each and a PNG each ({stem}.{chr}.png) [default: false]"},
                    "dpi": {"type": "integer", "minimum": 72, "maximum": 1200, "description": "Resolution [default: 300]"},
                },
                "additionalProperties": false,
            }),
        ),
    ]
}
