//! `chickpea peak-to-gene <method>` as a user runs it, on the shared fixture.

use crate::common::{
    self, assert_ok, chickpea, write_fixture, write_fixture_with_background, write_gene_coords,
};
use legume_numeric::matrix::parquet::read_table_columns;

/// `chickpea peak-to-gene natto` on the fixture written to `dir`, with a
/// window that reaches each gene's own two peaks only, then `extra`; the
/// out prefix.
fn run_p2g(dir: &std::path::Path, extra: &[&str]) -> String {
    let natto = ["--num-pcs", "2", "--min-arm", "5", "--min-ess", "5"];
    run_method(dir, write_fixture(dir), "natto", &[&natto, extra].concat())
}

/// `chickpea peak-to-gene {method}` on the fixture `(rna, atac)` already
/// written to `dir`, with that window, then `extra`; the out prefix.
fn run_method(
    dir: &std::path::Path,
    (rna, atac): (String, String),
    method: &str,
    extra: &[&str],
) -> String {
    let genes = write_gene_coords(dir);
    let out = dir.join("run").to_string_lossy().into_owned();
    let st = chickpea()
        .args(["peak-to-gene", method, "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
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
fn peak_to_gene_needs_a_method() {
    let dir = tempfile::tempdir().unwrap();
    let (rna, atac) = write_fixture(dir.path());
    let st = chickpea()
        .args(["peak-to-gene", "--rna", &rna, "--atac", &atac])
        .output()
        .unwrap();
    assert!(!st.status.success());
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(err.contains("<METHOD>"), "{err}");
    // named alone, it lists them
    let st = chickpea().arg("p2g").output().unwrap();
    let help = String::from_utf8_lossy(&st.stderr);
    for m in ["natto", "scarlink", "ols", "corr", "corr-bg", "abc"] {
        assert!(help.contains(m), "{m}: {help}");
    }
}

#[test]
fn every_method_scores_every_cis_pair() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = write_fixture(dir.path());
    let pairs = common::N_GENES * common::PEAKS_PER_GENE;
    for (method, stem, extra) in [
        ("abc", "abc", &[][..]),
        ("corr", "corr", &[]),
        ("ols", "ols", &[]),
        ("scarlink", "scarlink", &[]),
    ] {
        let out = run_method(dir.path(), fixture.clone(), method, extra);
        let mut nums = vec!["gene_idx", "peak_idx", "score", "z"];
        if method == "scarlink" {
            nums.push("fit");
        }
        let (_, n) = read(&out, &format!("{stem}_links"), &["gene", "peak"], &nums);
        assert_eq!(n[0].len(), pairs, "{method}: every pair");
        for (&g, &p) in n[0].iter().zip(&n[1]) {
            assert_eq!(p as usize / common::PEAKS_PER_GENE, g as usize, "{method}");
        }
        assert!(n[2].iter().all(|v| v.is_finite()), "{method}: {:?}", n[2]);
        if method == "scarlink" {
            assert!(n[4].iter().any(|f| f.is_finite()), "no fit");
        }
        let record = std::fs::read_to_string(format!("{out}.{stem}.run.json")).unwrap();
        let record: serde_json::Value = serde_json::from_str(&record).unwrap();
        // no confounders, so none recorded
        assert!(record["flags"]["num_pcs"].is_null(), "{method}");
        if method == "ols" {
            assert_eq!(record["flags"]["adjust"], false);
        }
        // no causal tables
        assert!(!std::path::Path::new(&format!("{out}.causal_links.parquet")).exists());
    }
}

#[test]
fn ols_adjusts_for_the_confounders_only_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = write_fixture(dir.path());
    let genes = write_gene_coords(dir.path());
    let ols = |out: &str, flags: &[&str]| {
        chickpea()
            .args(["p2g", "ols"])
            .args(flags)
            .args(["--rna", &fixture.0, "--atac", &fixture.1])
            .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", out])
            .output()
            .unwrap()
    };
    let path = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let (plain, adjusted) = (path("plain"), path("adjusted"));
    assert_ok(&ols(&plain, &[]));
    // the same confounder flags (their defaults), now used
    assert_ok(&ols(&adjusted, &["--adjust"]));
    let (_, p) = read(&plain, "ols_links", &[], &["score", "z"]);
    let (_, a) = read(&adjusted, "ols_links", &[], &["score", "z"]);
    assert_eq!(p[0].len(), a[0].len());
    assert!(p[0].iter().chain(&a[0]).all(|v| v.is_finite()));
    assert_ne!(p[0], a[0], "--adjust changes the effects");
    for (out, adjust) in [(&plain, false), (&adjusted, true)] {
        let record = std::fs::read_to_string(format!("{out}.ols.run.json")).unwrap();
        let record: serde_json::Value = serde_json::from_str(&record).unwrap();
        assert_eq!(record["flags"]["adjust"], adjust);
        assert_eq!(record["flags"]["num_pcs"].is_null(), !adjust);
    }
    // a confounder flag without --adjust is refused, not ignored
    let st = ols(&path("refused"), &["--num-pcs", "2"]);
    assert!(!st.status.success());
    assert!(String::from_utf8_lossy(&st.stderr).contains("--adjust"));
}

#[test]
fn corr_bg_sets_each_pair_against_background_peaks() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = write_fixture_with_background(dir.path(), 40);
    let out = run_method(dir.path(), fixture.clone(), "corr", &[]);
    run_method(
        dir.path(),
        fixture,
        "corr-bg",
        &["--background-peaks", "10"],
    );
    let (sc, c) = read(
        &out,
        "corr_links",
        &["peak"],
        &["gene_idx", "peak_idx", "score"],
    );
    let (sb, b) = read(
        &out,
        "corr_bg_links",
        &["peak"],
        &["gene_idx", "peak_idx", "score", "z"],
    );
    assert!(!b[0].is_empty());
    // the same pairs, the same correlations
    assert_eq!(c, b[..3]);
    assert_eq!(sc, sb);
    // the pairs are the planted cis peaks, never the chr2 background
    assert!(sb[0].iter().all(|p| p.starts_with("chr1:")), "{:?}", sb[0]);
    // each planted peak tracks its program; the background is open at
    // random, so each z stands far above it
    let z = &b[3];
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
        .args(["p2g", "corr-bg", "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
        .output()
        .unwrap();
    assert!(!st.status.success());
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(err.contains("--background-peaks"), "{err}");
    assert!(!std::path::Path::new(&format!("{out}.corr_bg_links.parquet")).exists());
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
