//! `chickpea peak-to-gene` as a user runs it, on the shared fixture.

use crate::common::{
    self, assert_ok, chickpea, write_fixture, write_fixture_with_background, write_gene_coords,
};
use legume_numeric::matrix::parquet::read_table_columns;

/// `chickpea peak-to-gene` on the fixture written to `dir`, with a window
/// that reaches each gene's own two peaks only, then `extra`; the out prefix.
fn run_p2g(dir: &std::path::Path, extra: &[&str]) -> String {
    run_p2g_on(dir, write_fixture(dir), extra)
}

/// [`run_p2g`] on the fixture `(rna, atac)` already written to `dir`.
fn run_p2g_on(dir: &std::path::Path, (rna, atac): (String, String), extra: &[&str]) -> String {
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
    for ((&g, &p), &pip) in n[0].iter().zip(&n[1]).zip(&n[2]) {
        assert_eq!(p as usize / common::PEAKS_PER_GENE, g as usize);
        assert!((0.0..=1.0).contains(&pip), "pip {pip}");
    }

    let (_, n) = read(&out, "causal_break_points", &[], &["tau", "ess", "theta"]);
    assert_eq!(n[0].len(), common::N_GENES * common::PEAKS_PER_GENE);
    assert!(n[0].iter().all(|&t| t == 1.0), "one break point per peak");
    for (&ess, &theta) in n[1].iter().zip(&n[2]) {
        // Below --min-ess a break point is listed, with no effect.
        assert_eq!(theta.is_finite(), ess >= 5.0, "ess {ess} theta {theta}");
    }

    let record = std::fs::read_to_string(format!("{out}.causal.run.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&record).unwrap();
    assert_eq!(record["flags"]["break_points"], 1);
}

#[test]
fn baselines_score_the_causal_runs_own_pairs() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_p2g(dir.path(), &["--baselines", "abc,corr,ols,scarlink"]);
    let (_, links) = read(&out, "causal_links", &[], &["gene_idx", "peak_idx"]);
    let pairs: std::collections::BTreeSet<(i64, i64)> = links[0]
        .iter()
        .zip(&links[1])
        .map(|(&g, &p)| (g as i64, p as i64))
        .collect();
    let (s, n) = read(
        &out,
        "causal_baselines",
        &["method"],
        &["gene_idx", "peak_idx", "score", "z", "fit"],
    );
    for method in ["abc", "corr", "ols", "scarlink"] {
        let rows: Vec<usize> = (0..s[0].len()).filter(|&i| &*s[0][i] == method).collect();
        let got: std::collections::BTreeSet<(i64, i64)> = rows
            .iter()
            .map(|&i| (n[0][i] as i64, n[1][i] as i64))
            .collect();
        assert_eq!(got, pairs, "{method}: the causal run's pairs");
        assert_eq!(rows.len(), pairs.len(), "{method}: each pair once");
        let finite = rows.iter().filter(|&&i| n[2][i].is_finite()).count();
        assert!(finite > 0, "{method}: no score");
        if method == "scarlink" {
            assert!(rows.iter().any(|&i| n[4][i].is_finite()), "no fit");
        } else {
            assert!(rows.iter().all(|&i| n[4][i].is_nan()), "{method}: a fit");
        }
    }
    let record = std::fs::read_to_string(format!("{out}.causal.run.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&record).unwrap();
    assert_eq!(
        record["flags"]["baselines"],
        serde_json::json!(["abc", "corr", "ols", "scarlink"])
    );
}

#[test]
fn corr_bg_sets_each_pair_against_background_peaks() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = write_fixture_with_background(dir.path(), 40);
    let out = run_p2g_on(
        dir.path(),
        fixture,
        &["--baselines", "corr,corr-bg", "--background-peaks", "10"],
    );
    let (s, n) = read(
        &out,
        "causal_baselines",
        &["method", "peak"],
        &["gene_idx", "peak_idx", "score", "z"],
    );
    let rows = |m: &str| -> Vec<usize> { (0..s[0].len()).filter(|&i| &*s[0][i] == m).collect() };
    let (corr, bg) = (rows("corr"), rows("corr-bg"));
    assert_eq!(corr.len(), bg.len());
    assert!(!bg.is_empty());
    for (&c, &b) in corr.iter().zip(&bg) {
        // the same pair, the same correlation
        assert_eq!((n[0][c], n[1][c]), (n[0][b], n[1][b]));
        assert_eq!(n[2][c], n[2][b]);
        // the pairs are the planted cis peaks, never the chr2 background
        assert!(s[1][b].starts_with("chr1:"), "{}", s[1][b]);
    }
    // each planted peak tracks its program; the background is open at
    // random, so each z stands far above it
    let z: Vec<f64> = bg.iter().map(|&i| n[3][i]).collect();
    assert!(z.iter().all(|z| z.is_finite()), "{z:?}");
    assert!(z.iter().all(|&z| z > 5.0), "{z:?}");
}

#[test]
fn corr_bg_needs_peaks_on_other_chromosomes() {
    // every fixture peak is on chr1
    let dir = tempfile::tempdir().unwrap();
    let (rna, atac) = write_fixture(dir.path());
    let genes = write_gene_coords(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let st = chickpea()
        .args(["peak-to-gene", "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
        .args(["--baselines", "corr-bg"])
        .output()
        .unwrap();
    assert!(!st.status.success());
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(err.contains("--background-peaks"), "{err}");
    assert!(!std::path::Path::new(&format!("{out}.causal_links.parquet")).exists());
}

#[test]
fn region_fine_maps_only_its_genes() {
    let dir = tempfile::tempdir().unwrap();
    // GENE_1..GENE_3 have their TSS at 100, 200 and 300 kb.
    let out = run_p2g(dir.path(), &["--region", "chr1:50000-350000"]);
    let (_, n) = read(&out, "causal_genes", &[], &["gene_idx"]);
    assert_eq!(n[0], [0.0, 1.0, 2.0]);
}

#[test]
fn the_embedding_takes_causal_links_as_its_prior() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_p2g(dir.path(), &[]);
    let (s, n) = read(&out, "causal_links", &["gene", "peak"], &["pip"]);
    let kept: std::collections::BTreeSet<(Box<str>, Box<str>)> = (0..n[0].len())
        .filter(|&i| n[0][i] >= 0.1)
        .map(|i| (s[0][i].clone(), s[1][i].clone()))
        .collect();
    assert!(!kept.is_empty(), "the fixture's peaks are causal");

    // the same prefix holds both runs
    let embedded = common::run_embed_p2g(dir.path(), &["--links", &out]);
    assert_eq!(embedded, out);
    let (s, n) = read(&out, "links", &["gene", "peak"], &["abc"]);
    let pairs: std::collections::BTreeSet<(Box<str>, Box<str>)> =
        s[0].iter().cloned().zip(s[1].iter().cloned()).collect();
    assert!(pairs.is_subset(&kept), "only causal pairs are pooled");
    let mut share: std::collections::HashMap<&str, f64> = Default::default();
    for (g, w) in s[0].iter().zip(&n[0]) {
        *share.entry(g).or_default() += w;
    }
    assert!(share.values().all(|t| (t - 1.0).abs() < 1e-4), "{share:?}");
    assert!(std::path::Path::new(&format!("{out}.run.json")).exists());
    assert!(std::path::Path::new(&format!("{out}.causal.run.json")).exists());
}

#[test]
fn an_embedding_with_no_pair_at_its_min_pip_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_p2g(dir.path(), &[]);
    let (mut cmd, _) = common::embed_p2g_cmd(dir.path(), &["--links", &out, "--min-pip", "1.5"]);
    let st = cmd.output().unwrap();
    assert!(!st.status.success());
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(err.contains("--min-pip"), "{err}");
}
