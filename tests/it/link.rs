//! `chickpea link` as a user runs it, on the shared fixture.

use crate::common::{assert_ok, chickpea, small, write_fixture, write_gene_coords};
use legume_numeric::matrix::parquet::read_table_columns;

#[test]
fn link_runs_both_steps_under_one_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let (rna, atac) = write_fixture(dir.path());
    let genes = write_gene_coords(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let st = chickpea()
        .args(["link", "--rna", &rna, "--atac", &atac])
        .args(["--gene-coords", &genes, "--cis-window", "10000", "-o", &out])
        .args(["--num-pcs", "2", "--min-arm-cells", "5"])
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
    let pvalue = causal.pvalue.expect("a pvalue column");
    assert!(pvalue.iter().all(|p| p.is_nan() || (0.0..=1.0).contains(p)));
    // the same test on the scale of its z, which no p-value is too small for
    let z_test = causal.z_test.expect("a z_test column");
    for ((p, z), theta) in pvalue.iter().zip(&z_test).zip(&causal.theta) {
        assert_eq!(p.is_nan(), z.is_nan());
        if z.abs() < 5.0 {
            let of_z = statrs::function::erf::erfc(z.abs() / std::f64::consts::SQRT_2);
            assert!((p - of_z).abs() <= 1e-4 * of_z, "p {p} of z {z}");
        }
        assert!(
            z.is_nan() || z * theta >= 0.0,
            "z_test {z} of theta {theta}"
        );
    }
    // and an effect's lead passes its gene's cutoff by it
    let (gene, n) = read_table_columns(
        &format!("{out}.causal_effects.parquet"),
        &["gene", "peak"],
        &["lead"],
    )
    .unwrap();
    let (of, cutoff) = read_table_columns(
        &format!("{out}.causal_genes.parquet"),
        &["gene"],
        &["cutoff"],
    )
    .unwrap();
    let mut leads = 0;
    for i in (0..n[0].len()).filter(|&i| n[0][i] == 1.0) {
        let pair = |k: &usize| causal.gene[*k] == gene[0][i] && causal.peak[*k] == gene[1][i];
        let k = (0..z_test.len()).find(pair).unwrap();
        let g = of[0].iter().position(|g| *g == gene[0][i]).unwrap();
        assert!(z_test[k].abs() >= cutoff[0][g] - 1e-5, "{}", gene[0][i]);
        leads += 1;
    }
    assert!(leads > 0, "no effect to check");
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
