//! The tools `chickpea mcp` lists, with their arguments.

use super::{Runnable, RUNNABLE};
use crate::peak_to_gene::method_files::Method;
use legume_mcp::ToolSpec;
use serde_json::{json, Value};

fn path(what: &str) -> Value {
    json!({ "type": "string", "description": what })
}

/// A schema for paths: one, or a list (one per sample).
fn paths(about: &str) -> Value {
    json!({
        "type": ["array", "string"],
        "items": {"type": "string"},
        "description": about,
    })
}

/// A step's two tools, `{tool}_flags` and `{tool}_run`.
fn run_tools(r: &Runnable) -> [ToolSpec; 2] {
    let (about, out) = (r.about, r.writes);
    let (flags_tool, run_tool) = (format!("{}_flags", r.tool), format!("{}_run", r.tool));
    let flags = ToolSpec::new(
        &flags_tool,
        &format!(
            "chickpea {}'s flags, read from chickpea's command line: name, help, default, \
             choices, and whether it is a switch. The inputs and out are {run_tool}'s own \
             arguments.",
            r.step.name
        ),
        json!({ "type": "object", "properties": {}, "additionalProperties": false }),
    );
    let mut properties = json!({
        "data": paths("Count files in any order, in place of rna and atac: each told RNA, ATAC or both (genes and peaks as rows of one file, a 10x multiome matrix) by its rows; RNA and ATAC files paired by the words of their names (s1_gex.h5 with s1_atac.h5), else in the order given"),
        "rna": paths("RNA gene counts (.zarr, .zarr.zip, .h5), one file per sample (a list, or a path for one sample); with several, cells are {barcode}@{sample}, the sample named after its files"),
        "atac": paths("ATAC peak counts for the same barcodes, one file per sample in rna's order; peaks named chr:start-end"),
        "gene_coords": path("Gene TSS table: gene, chr, tss, with a header (this or gff_file)"),
        "gff_file": path("GFF/GTF annotation for gene TSS (this or gene_coords)"),
        "batch": path("Batch labels, one per cell [default: each sample a batch]"),
        "out": path(&format!("Output prefix: {out} [default: results/<today>/{}]", r.tool)),
        "flags": {"type": "object", "description": format!("The step's flags by name, as {flags_tool} lists them (a switch takes true or false; null leaves a flag at its default): {{\"cis-window\": 250000}}")},
        "background": {"type": "boolean", "description": "Run as a background job and return at once [default: true]; false waits for the run"},
    });
    if r.groups() {
        properties["groups"] = path("Cell groups for the per-group tables, in place of the Leiden clusters: a lupin round's manifest (.json), its argmax table, or a cell, group table; unassigned cells are in no group");
    }
    let run = ToolSpec::new(
        &run_tool,
        &format!(
            "{about}, checked as chickpea parses it, then run as a child chickpea and kept in \
             the project's records. A run takes minutes to hours, so it runs as a background \
             job: the call returns the job at once, to follow with job_status / job_wait / \
             job_cancel (background: false waits for it, for a small data set). A run is never \
             written over. When it ends, {} reads what it wrote.",
            r.read_with.join(" or ")
        ),
        json!({
            "type": "object",
            "properties": properties,
            "required": [],
            "additionalProperties": false,
        }),
    );
    [flags, run]
}

/// Every tool but the viewer's.
pub(super) fn specs() -> Vec<ToolSpec> {
    let mut specs = Vec::new();
    for r in RUNNABLE {
        specs.extend(run_tools(r));
    }
    specs.extend([
        ToolSpec::new(
            "embed_p2g_regroup",
            "Redo a finished run's per-group tables for other cell groups (a lupin round's \
             cell types, say) without training it again: a group's link shares need only the \
             trained gates and the peaks' accessibility in its cells. Writes {out}.groups, \
             cell_clusters, peak_rates and links_by_cluster, and {out}.regroup.json naming the run \
             whose links it uses, so out opens as a run of its own (view_open, embed_p2g_links). \
             It reads each sample's ATAC counts once, from the files the run's record names: \
             minutes; waits unless background.",
            json!({
                "type": "object",
                "properties": {
                    "run": path("The finished run's out prefix, or one of its tables"),
                    "atac": paths("ATAC peak counts in place of the files the run's record ({run}.run.json, or a regrouped run's {run}.regroup.json) names, for a sample whose file has moved: each stands in for the sample its file name names (a list, or a path). A run without a record needs every sample's, in embed-peak-to-gene's order"),
                    "groups": path("The new groups: a lupin round's manifest (.json, read for annotate.argmax), its argmax table, or a cell, group table"),
                    "out": path("Output prefix for the regrouped run [default: results/<today>/regroup.{groups' name}]"),
                    "background": {"type": "boolean", "description": "Run as a background job and return at once [default: false]"},
                },
                "required": ["run", "groups"],
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "embed_p2g_links",
            "A finished run's embed-peak-to-gene links, highest score first: gene, peak, distance \
             (bp, peak midpoint to TSS), abc (contact prior share), gate (the gene's share of \
             the pair), corr (the correlation across pseudobulks of the gene's score and its peak's \
             ATAC module's, so peaks of one module share it) and score (gate × corr). With genes, \
             only theirs. Also the number of pairs in the run and of those matched.",
            json!({
                "type": "object",
                "properties": {
                    "out": path("The run's out prefix, or its .links.parquet"),
                    "genes": {"type": "array", "items": {"type": "string"}, "description": "Only these genes' links"},
                    "top": {"type": "integer", "minimum": 1, "description": "Links to return [default: 20]"},
                },
                "required": ["out"],
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "p2g_join",
            "Join the jobs of a peak-to-gene run split by the flag job (--job K/N) into the \
             tables and record one whole run would have written, for p2g_links and \
             embed_p2g_run's links to read. Refused while a job has not finished (naming \
             those to run again, as Slurm's --array takes them) or when the jobs were split \
             or set differently. Seconds: it copies the jobs' tables, and leaves them there.",
            json!({
                "type": "object",
                "properties": {
                    "out": path("The out the jobs were given, without their .job{K}of{N}"),
                    "method": {"type": "string", "enum": Method::names(), "description": "Join this method's jobs alone [default: every method's at out]"},
                },
                "required": ["out"],
                "additionalProperties": false,
            }),
        ),
        ToolSpec::new(
            "p2g_links",
            "A finished peak-to-gene run's links, the best first. natto's (causal), highest \
             PIP first: gene, peak, distance (bp, peak midpoint to TSS), theta and se (the \
             peak's effect on the gene's expression, adjusted for the lead peak of every \
             selected effect but one it leads), z (joint Wald), z_test and \
             pvalue (its permutation test's, pvalue 0 when too small to write: judge a pair \
             by them, not by z, which is skewed where few cells express the gene), pip, and effect (the credible \
             set holding the peak, its largest alpha's when several do, -1 for none). \
             The other methods': gene, peak, distance, score and z (scarlink's fit \
             too), highest |z| first (snapatac: highest positive z, its test one-sided; abc and \
             scarlink: highest |score|). With genes, only theirs. \
             Also the number of pairs in the run and of those matched.",
            json!({
                "type": "object",
                "properties": {
                    "out": path("The run's out prefix, or one of its links tables (.causal_links.parquet, .scarlink_links.parquet, ...)"),
                    "method": {"type": "string", "enum": Method::names(), "description": "The method whose run out is, when out is a prefix [default: natto]"},
                    "genes": {"type": "array", "items": {"type": "string"}, "description": "Only these genes' links"},
                    "top": {"type": "integer", "minimum": 1, "description": "Links to return [default: 20]"},
                },
                "required": ["out"],
                "additionalProperties": false,
            }),
        ),
    ]);
    specs
}
