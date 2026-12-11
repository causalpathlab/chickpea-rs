//! `chickpea view`'s reading of a finished run.

use crate::common::{assert_ok, chickpea, gene_names, run_embed_p2g};
use chickpea::view::data::{Measure, Run, Summary};
use serde_json::{json, Value};

/// A run on the fixture, its genes reaching their own peaks only.
fn run(dir: &std::path::Path) -> Run {
    Run::open(&[run_embed_p2g(dir, &[])]).unwrap()
}

#[test]
fn a_genes_activity_is_its_peaks_pooled_through_their_gates() {
    let dir = tempfile::tempdir().unwrap();
    let run = run(dir.path());
    let g = run.gene(&gene_names()[5]).unwrap();
    // Wide enough for every candidate of the gene.
    let locus = run.locus(g, Measure::Score, Some(50_000)).unwrap();
    assert_eq!(locus.links.len(), run.n_candidates(g));
    assert!(locus.rows.len() > 1, "groups to compare");
    assert!(
        locus.rows.iter().any(|r| r.activity > 0.0),
        "the gene's peaks open somewhere"
    );
    for row in &locus.rows {
        let pooled: f32 = locus
            .links
            .iter()
            .map(|l| {
                let p = locus.peaks.iter().position(|(n, _)| *n == l.peak).unwrap();
                l.gate * row.rate[p]
            })
            .sum();
        assert!(
            (row.activity - pooled).abs() <= 1e-5 * pooled.max(1e-6),
            "{}: {} against {pooled}",
            row.label,
            row.activity
        );
    }
}

#[test]
fn a_genes_neighbours_are_the_nearest_linked_genes_either_way() {
    let dir = tempfile::tempdir().unwrap();
    let run = run(dir.path());
    let names = gene_names();
    // The first of `at` the run kept.
    let kept = |at: &mut dyn Iterator<Item = usize>| {
        for i in at {
            if let Some(g) = run.gene(&names[i]) {
                return Some(g);
            }
        }
        None
    };
    let g = run.gene(&names[5]).unwrap();
    // A gene the run did not keep is stepped over.
    assert_eq!(run.neighbour(g, 1), kept(&mut (6..names.len())));
    assert_eq!(run.neighbour(g, -1), kept(&mut (0..5).rev()));
    // The locus names the genes ← and → step to.
    let locus = run.locus(g, Measure::Score, Some(250_000)).unwrap();
    let name = |o: Option<usize>| o.map(|o| run.genes[o].clone());
    assert_eq!(
        locus.steps,
        [name(run.neighbour(g, -1)), name(run.neighbour(g, 1))]
    );
    let first = kept(&mut (0..names.len())).unwrap();
    assert_eq!(run.neighbour(first, -1), None, "none before the first");
}

#[test]
fn a_refused_locus_call_changes_no_setting() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_embed_p2g(dir.path(), &[]);
    let names = gene_names();
    let mut s = crate::mcp::Session::start(dir.path());
    s.call("view_open", json!({"prefix": out})).unwrap();
    let text = |mut args: Value| {
        args["format"] = json!("text");
        args
    };
    let set = s
        .call(
            "view_locus",
            text(json!({"gene": &*names[5], "cutoff": 0.2})),
        )
        .unwrap()["settings"]
        .clone();
    for refused in [
        json!({"gene": &*names[7], "cutoff": 0.5, "layout": "tree"}),
        json!({"measure": "gate", "cutoff": 0.5, "gene": "NO_SUCH_GENE"}),
    ] {
        assert!(
            s.call("view_locus", text(refused.clone())).is_err(),
            "{refused}"
        );
        let now = s.call("view_locus", text(json!({}))).unwrap()["settings"].clone();
        assert_eq!(now, set, "after {refused}");
    }
}

/// natto's genome-wide view by effect: each gene at its lead link's θ, the
/// calls those whose lead PIP reaches the cutoff; and drawn chromosome by
/// chromosome.
#[test]
fn natto_genes_stand_at_their_lead_links_effect() {
    let dir = tempfile::tempdir().unwrap();
    let out = crate::peak_to_gene::run_p2g(dir.path(), &[]);
    let run = Run::open(std::slice::from_ref(&out)).unwrap();
    let m = run.first_measure();
    assert!(run.has_effect(m), "natto has effect sizes");
    assert!(!run.has_effect(Measure::Score));

    let links = chickpea::peak_to_gene::natto::causal_links::read_links(&out).unwrap();
    let cut = 0.5;
    let genome = run.genome(m, Summary::Effect(cut));
    assert!(!genome.points.is_empty());
    for &(g, _, v) in &genome.points {
        let name = &run.genes[g];
        // The gene's links with an effect; the lead is among those with
        // the highest PIP (PIPs can tie).
        let mine: Vec<usize> = (0..links.gene.len())
            .filter(|&i| links.gene[i] == *name && links.theta[i].is_finite())
            .collect();
        let top = mine.iter().map(|&i| links.pip[i]).fold(f64::MIN, f64::max);
        assert!(
            mine.iter()
                .any(|&i| links.pip[i] == top && (f64::from(v) - links.theta[i]).abs() < 1e-5),
            "{name}: {v}"
        );
        assert_eq!(
            genome.calls.contains_key(&g),
            top >= f64::from(cut),
            "{name}: PIP {top}"
        );
    }
    // A gene by its name in another case.
    let g = genome.points[0].0;
    assert_eq!(run.gene(&run.genes[g].to_lowercase()), Some(g));

    let png = dir.path().join("genome.png");
    let pdf = dir.path().join("genome.pdf");
    let st = chickpea()
        .args(["view", &out, "--genome", "--summary", "effect", "--by-chr"])
        .args(["--bar-se", "1.96", "--width-in", "5", "--height-in", "3"])
        .arg("--png")
        .arg(&png)
        .arg("--pdf")
        .arg(&pdf)
        .output()
        .unwrap();
    assert_ok(&st);
    // The fixture is all on chr1.
    let page = image::open(dir.path().join("genome.chr1.png")).unwrap();
    assert_eq!((page.width(), page.height()), (5 * 300, 3 * 300));
    assert!(pdf.exists() && !png.exists());
}

/// By the MCP tools: the effect view's settings, kept and reported, refused
/// with another summary; and a PNG each chromosome, as the record says.
#[test]
fn an_agent_exports_effects_chromosome_by_chromosome() {
    let dir = tempfile::tempdir().unwrap();
    let out = crate::peak_to_gene::run_p2g(dir.path(), &[]);
    let mut s = crate::mcp::Session::start(dir.path());
    s.call("view_open", json!({"prefix": out})).unwrap();
    let reply = s
        .call(
            "view_genome",
            json!({"summary": "effect", "call_cutoff": 0.3, "bar_se": 1.96, "format": "text"}),
        )
        .unwrap();
    assert_eq!(reply["settings"]["bar_se"], json!(1.96_f32));
    assert!(s
        .call(
            "view_genome",
            json!({"summary": "best", "call_cutoff": 0.9})
        )
        .is_err());
    s.call(
        "view_genome",
        json!({"summary": "effect", "format": "text"}),
    )
    .unwrap();
    let png = dir.path().join("effects.png");
    s.call(
        "view_export",
        json!({"what": "genome", "png": png, "by_chr": true}),
    )
    .unwrap();
    assert!(dir.path().join("effects.chr1.png").exists());
    assert!(!png.exists());
}
