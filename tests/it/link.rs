//! `chickpea link` as a user runs it, on the shared fixture.

use crate::common::{assert_ok, chickpea, small, write_fixture, write_gene_coords};

#[test]
fn link_runs_both_steps_under_one_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let (rna, atac) = write_fixture(dir.path());
    let genes = write_gene_coords(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let st = chickpea()
        .args(["link", "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
        .args([
            "--num-pcs",
            "2",
            "--min-arm",
            "5",
            "--min-effective",
            "5",
            "--min-in-overlap",
            "5",
        ])
        .args(small())
        .output()
        .unwrap();
    assert_ok(&st);
    for f in [
        "causal_links.parquet",
        "causal_genes.parquet",
        "causal.run.json",
        "links.parquet",
        "cell_clusters.parquet",
        "run.json",
    ] {
        let f = format!("{out}.{f}");
        assert!(std::path::Path::new(&f).exists(), "missing {f}");
    }
    let record = std::fs::read_to_string(format!("{out}.run.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&record).unwrap();
    assert_eq!(record["flags"]["links"], out.as_str());

    // The embedding's links carry each pair's PIP, as peak-to-gene wrote it.
    let causal = chickpea::peak_to_gene::natto::causal_links::read_links(&out).unwrap();
    let pip_of: std::collections::HashMap<(&str, &str), f64> = (0..causal.gene.len())
        .map(|i| ((&*causal.gene[i], &*causal.peak[i]), causal.pip[i]))
        .collect();
    let links =
        chickpea::embed_peak_to_gene::link_tables::read_links(&format!("{out}.links.parquet"))
            .unwrap();
    let pip = links.pip.expect("a pip column");
    assert!(!pip.is_empty());
    for i in 0..pip.len() {
        let want = pip_of[&(&*links.gene[i], &*links.peak[i])];
        assert!(
            (pip[i] - want).abs() < 1e-6,
            "{} {}",
            links.gene[i],
            links.peak[i]
        );
    }
    #[cfg(feature = "tui")]
    {
        // The prefix holds both runs: the embedding, and natto's row.
        let run = chickpea::view::data::Run::open(std::slice::from_ref(&out)).unwrap();
        assert!(run.has_embedding);
        assert_eq!(run.methods.len(), 1);
        assert_eq!(run.methods[0].name, "natto");
        let g = run.gene(&links.gene[0]).unwrap();
        assert!(run.links(g).iter().all(|l| l.methods[0].is_finite()));
    }
}

#[test]
fn link_has_no_region() {
    let st = chickpea()
        .args(["link", "--rna", "r.zarr", "--atac", "a.zarr"])
        .args(["--gene-coords", "g.tsv", "-o", "out", "--region", "chr1"])
        .output()
        .unwrap();
    assert!(!st.status.success());
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(err.contains("--region"), "{err}");
}
