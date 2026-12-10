//! `chickpea peak-to-gene` as a user runs it, on the shared fixture.

use crate::common::{self, assert_ok, chickpea, write_fixture, write_gene_coords};
use legume_numeric::matrix::parquet::read_table_columns;

/// `chickpea peak-to-gene` on the fixture written to `dir`, with a window
/// that reaches each gene's own two peaks only, then `extra`; the out prefix.
fn run_p2g(dir: &std::path::Path, extra: &[&str]) -> String {
    let (rna, atac) = write_fixture(dir);
    let genes = write_gene_coords(dir);
    let out = dir.join("run").to_string_lossy().into_owned();
    let st = chickpea()
        .args(["peak-to-gene", "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
        .args(["--num-pcs", "2", "--min-arm", "5", "--min-ess", "5"])
        .args(extra)
        .output()
        .unwrap();
    assert_ok(&st);
    out
}

/// Table `stem` of run `out`: its string and numeric columns.
fn read(
    out: &str,
    stem: &str,
    strs: &[&str],
    nums: &[&str],
) -> (Vec<Vec<Box<str>>>, Vec<Vec<f64>>) {
    read_table_columns(&format!("{out}.{stem}.parquet"), strs, nums).unwrap()
}

#[test]
fn peak_to_gene_writes_every_gene_and_cis_pair() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_p2g(dir.path(), &[]);

    let (s, n) = read(&out, "causal_genes", &["gene"], &["n_peaks"]);
    assert_eq!(s[0].len(), common::N_GENES);
    assert!(n[0].iter().all(|&p| p == common::PEAKS_PER_GENE as f64));

    let (_, n) = read(&out, "causal_links", &[], &["gene_idx", "peak_idx", "pip"]);
    assert_eq!(n[0].len(), common::N_GENES * common::PEAKS_PER_GENE);
    for i in 0..n[0].len() {
        assert_eq!(n[1][i] as usize / common::PEAKS_PER_GENE, n[0][i] as usize);
        assert!((0.0..=1.0).contains(&n[2][i]), "pip {}", n[2][i]);
    }

    let (_, n) = read(&out, "causal_break_points", &[], &["tau", "ess", "theta"]);
    assert_eq!(n[0].len(), common::N_GENES * common::PEAKS_PER_GENE);
    assert!(n[0].iter().all(|&t| t == 1.0), "one break point per peak");
    for i in 0..n[0].len() {
        // Below --min-ess a break point is listed, with no effect.
        let kept = n[1][i] >= 5.0;
        assert_eq!(
            n[2][i].is_finite(),
            kept,
            "ess {} theta {}",
            n[1][i],
            n[2][i]
        );
    }

    let record = std::fs::read_to_string(format!("{out}.causal.run.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&record).unwrap();
    assert_eq!(record["flags"]["break_points"], 1);
}

#[test]
fn region_fine_maps_only_its_genes() {
    let dir = tempfile::tempdir().unwrap();
    // GENE_1..GENE_3 have their TSS at 100, 200 and 300 kb.
    let out = run_p2g(dir.path(), &["--region", "chr1:50000-350000"]);
    let (_, n) = read(&out, "causal_genes", &[], &["gene_idx"]);
    assert_eq!(n[0], [0.0, 1.0, 2.0]);
}
