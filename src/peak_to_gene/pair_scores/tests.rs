use super::scarlink::pearson_dense;
use super::*;
use crate::peak_to_gene::expected_outcome::OutcomeParams;
use crate::peak_to_gene::propensity_logistic::sigmoid;
use crate::peak_to_gene::test_data::{normal, rng};
use crate::peak_to_gene::{fine_map_gene, Confounders, FineMapParams, GeneInput, PeakExposures};
use rand::RngExt;

/// Cells whose state `W0` opens every peak and raises expression: peak
/// `causal` alone drives the gene. Peaks' counts are 0..=3.
struct Sim {
    y: Vec<f64>,
    peaks: Vec<SparseCounts>,
    w: DMatrix<f64>,
    causal: usize,
}

fn simulate(n: usize, p: usize, causal: usize, seed: u64) -> Sim {
    let mut r = rng(seed);
    let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
    let d = DMatrix::from_fn(n, p, |i, _| {
        let t = 0.8 * w[(i, 0)] - 0.3;
        (0..3).filter(|_| r.random::<f64>() < sigmoid(t)).count() as f64
    });
    let y = (0..n)
        .map(|i| {
            0.6 * f64::from(d[(i, causal)] >= 1.0)
                + 1.0 * w[(i, 0)]
                + 0.3 * w[(i, 1)]
                + normal(&mut r)
        })
        .collect();
    let peaks = d
        .column_iter()
        .map(|c| SparseCounts::from_dense(c.as_slice()).unwrap())
        .collect();
    Sim {
        y,
        peaks,
        w,
        causal,
    }
}

/// Each peak's features zero.
fn gene_data<'a>(
    y: &'a [f64],
    peaks: &'a [&'a SparseCounts],
    abc: &'a [f64],
    features: &'a [PeakFeatures],
) -> GeneData<'a> {
    GeneData {
        y_log: y,
        peaks,
        abc,
        features,
    }
}

fn scores(sim: &Sim, scorer: &Scorer) -> PairScores {
    let refs: Vec<&SparseCounts> = sim.peaks.iter().collect();
    let abc = vec![1.0 / refs.len() as f64; refs.len()];
    let features = vec![[0.0, 0.0]; refs.len()];
    scorer.score_gene(&gene_data(&sim.y, &refs, &abc, &features))
}

#[test]
fn corr_is_the_dense_pearson() {
    let sim = simulate(500, 4, 0, 1);
    let s = scores(&sim, &Scorer::Corr);
    for (j, p) in sim.peaks.iter().enumerate() {
        let want = pearson_dense(&sim.y, &p.dense());
        assert!((s.score[j] - want).abs() < 1e-12, "{j}");
    }
}

#[test]
fn ols_is_the_dense_least_squares() {
    let sim = simulate(400, 3, 1, 2);
    let n = 400;
    // with the confounders, and with an intercept alone
    for w in [sim.w.clone(), DMatrix::zeros(n, 0)] {
        let s = scores(&sim, &Scorer::Ols(OlsBasis::new(&w)));
        let q = w.ncols();
        for (j, p) in sim.peaks.iter().enumerate() {
            let x: Vec<f64> = p.dense().iter().map(|&v| f64::from(v >= 1.0)).collect();
            // [1, W, x]
            let d = DMatrix::from_fn(n, q + 2, |i, k| match k {
                0 => 1.0,
                k if k <= q => w[(i, k - 1)],
                _ => x[i],
            });
            let y = DVector::from_column_slice(&sim.y);
            let xtx = d.transpose() * &d;
            let inv = xtx.try_inverse().unwrap();
            let beta = &inv * d.transpose() * &y;
            let resid = &y - &d * &beta;
            let sigma2 = resid.norm_squared() / (n - q - 2) as f64;
            let se = (sigma2 * inv[(q + 1, q + 1)]).sqrt();
            assert!(
                (s.score[j] - beta[q + 1]).abs() < 1e-8,
                "q {q}, {j}: {} vs {}",
                s.score[j],
                beta[q + 1]
            );
            assert!((s.z[j] - beta[q + 1] / se).abs() < 1e-6, "q {q}, {j}");
        }
    }
}

#[test]
fn background_is_matched_on_features() {
    let counts = |v: f64| SparseCounts::from_dense(&[v, 0.0, 1.0]).unwrap();
    let site = |j: usize| Site {
        row: j,
        chr: "2".into(),
        features: [j as f64, 0.0],
    };
    let peaks: Vec<PoolPeak> = (0..5)
        .map(|j| PoolPeak::new(counts(j as f64), &site(j)))
        .collect();
    let pool = BackgroundPool::new(peaks.iter().collect(), 2);
    let mut m = pool.matched([3.1, 0.0]);
    m.sort_unstable();
    assert_eq!(m, [3, 4]);
    assert!((background_z(1.0, &[0, 1, 2], &[0.0, 1.0, 2.0]) - 0.0).abs() < 1e-12);
    assert!(background_z(1.0, &[0], &[0.0]).is_nan());
}

/// The benchmark: under confounding by cell state, correlation finds every
/// peak; the confounders adjusted for (OLS on `W`, and the causal
/// fine-mapping) leave the causal peak alone.
#[test]
fn adjusting_for_the_confounders_separates_the_causal_peak() {
    let (n, p) = (3000, 12);
    let sim = simulate(n, p, 4, 3);
    let corr = scores(&sim, &Scorer::Corr);
    let ols = scores(&sim, &Scorer::Ols(OlsBasis::new(&sim.w)));
    let nulls = |z: &[f64]| {
        (0..p)
            .filter(|&j| j != sim.causal && z[j].abs() > 4.0)
            .count()
    };
    assert!(nulls(&corr.z) >= p - 2, "corr: {:?}", corr.z);
    assert_eq!(nulls(&ols.z), 0, "ols: {:?}", ols.z);
    assert!(
        ols.z[sim.causal] > 6.0,
        "ols causal z {}",
        ols.z[sim.causal]
    );

    let params = FineMapParams::default();
    let confounders = Confounders::random_folds(&sim.w, 5, 42, OutcomeParams::default()).unwrap();
    let made: Vec<PeakExposures> = sim
        .peaks
        .iter()
        .map(|c| confounders.peak(c.clone(), vec![1.0], &params).unwrap())
        .collect();
    let refs: Vec<&PeakExposures> = made.iter().collect();
    let fm = fine_map_gene(
        &GeneInput {
            y: &sim.y,
            peaks: &refs,
        },
        &confounders,
        &params,
    )
    .unwrap();
    assert!(
        fm.pip[sim.causal] > 0.9,
        "causal PIP {}",
        fm.pip[sim.causal]
    );
    let max_null = (0..p)
        .filter(|&j| j != sim.causal)
        .map(|j| fm.pip[j])
        .fold(0.0, f64::max);
    assert!(max_null < 0.2, "max null PIP {max_null}");
}

#[test]
fn scarlink_scores_every_pair_and_abc_passes_its_shares() {
    let sim = simulate(1200, 4, 2, 4);
    // counts per 10^4-like: positive rates from the simulated expression
    let y_scaled: Vec<f64> = sim.y.iter().map(|v| (v + 3.0).max(0.0).round()).collect();
    let y_log: Vec<f64> = y_scaled.iter().map(|v| v.ln_1p()).collect();
    let refs: Vec<&SparseCounts> = sim.peaks.iter().collect();
    let split = CellSplit::new(1200, 9);
    let abc = [0.4, 0.3, 0.2, 0.1];
    let features = [[0.0, 0.0]; 4];
    let data = gene_data(&y_log, &refs, &abc, &features);
    let a = Scorer::Abc.score_gene(&data);
    assert_eq!(a.score, abc);
    assert!(a.z.iter().all(|z| z.is_nan()));
    let depth = vec![10.0; 1200];
    let scarlink = Scorer::Scarlink {
        split: &split,
        atac_depth: &depth,
    };
    let s = scarlink.score_gene(&data);
    assert_eq!(s.score.len(), 4);
    assert!(
        s.score.iter().all(|v| v.is_finite() && *v >= 0.0),
        "{:?}",
        s.score
    );
    assert!(s.fit.is_finite());
}

/// A two-sided test calls a link by its z; SnapATAC's, one-sided, by its
/// positive z alone; the methods with a coefficient give its standard error.
#[test]
fn snapatac_calls_only_a_positive_z_a_link() {
    let value = |m: ScoredMethod, z: f64| m.links_called_by().link_value(9.0, z);
    assert_eq!(value(ScoredMethod::Corr, -4.0), -4.0);
    assert_eq!(value(ScoredMethod::Ols, -4.0), -4.0);
    assert_eq!(value(ScoredMethod::Abc, -4.0), 9.0);
    assert_eq!(value(ScoredMethod::SnapAtac, -4.0), 0.0);
    assert_eq!(value(ScoredMethod::SnapAtac, 4.0), 4.0);
    assert!(value(ScoredMethod::SnapAtac, f64::NAN).is_nan());
    assert!(ScoredMethod::Ols.score_has_standard_error());
    assert!(ScoredMethod::SnapAtac.score_has_standard_error());
    assert!(!ScoredMethod::Corr.score_has_standard_error());
}

/// SnapATAC2 regresses expression on every cis peak at once by an elastic
/// net: each peak gets its coefficient, the gene its R², and no z.
#[test]
fn snapatac2_fits_one_elastic_net_per_gene() {
    let sim = simulate(1500, 4, 1, 7);
    let s = scores(&sim, &Scorer::SnapAtac2);
    let best = (0..4)
        .max_by(|&a, &b| s.score[a].total_cmp(&s.score[b]))
        .unwrap();
    assert_eq!(best, sim.causal, "{:?}", s.score);
    assert!(s.z.iter().all(|z| z.is_nan()));
    assert!(s.fit > 0.0 && s.fit < 1.0, "{}", s.fit);
    assert_eq!(
        ScoredMethod::SnapAtac2.links_called_by(),
        LinkCalledBy::Score
    );
    assert!(ScoredMethod::SnapAtac2.has_gene_fit() && ScoredMethod::Scarlink.has_gene_fit());
    assert!(!ScoredMethod::SnapAtac.has_gene_fit());
}

/// SnapATAC regresses each peak, binarized, on expression: the causal
/// peak's z is the largest, and its coefficient positive.
#[test]
fn snapatac_regresses_each_binarized_peak_on_expression() {
    let sim = simulate(1500, 4, 1, 6);
    // the counts are 0..=3: a cutoff of 2 drops the 3s
    let s = scores(&sim, &Scorer::SnapAtac(2.0));
    let best = (0..4).max_by(|&a, &b| s.z[a].total_cmp(&s.z[b])).unwrap();
    assert_eq!(best, sim.causal, "{:?}", s.z);
    assert!(s.score[sim.causal] > 0.0);
    assert!(s.z.iter().all(|z| z.is_finite()));
}

#[test]
fn corr_bg_sets_each_correlation_against_its_matched_pool() {
    let sim = simulate(600, 6, 0, 5);
    // the pool: peaks 2..6, matched on made-up features
    let pool_features: Vec<PeakFeatures> = (0..4).map(|j| [j as f64, 0.0]).collect();
    let peaks: Vec<PoolPeak> = sim.peaks[2..]
        .iter()
        .zip(pool_features)
        .enumerate()
        .map(|(j, (c, features))| {
            let site = Site {
                row: j,
                chr: "2".into(),
                features,
            };
            PoolPeak::new(c.clone(), &site)
        })
        .collect();
    let pool = BackgroundPool::new(peaks.iter().collect(), 3);
    let refs: Vec<&SparseCounts> = sim.peaks[..2].iter().collect();
    let data = gene_data(&sim.y, &refs, &[0.5, 0.5], &[[0.0, 0.0], [3.0, 0.0]]);
    let s = Scorer::CorrBg(pool).score_gene(&data);
    let r_pool: Vec<f64> = sim.peaks[2..]
        .iter()
        .map(|p| pearson_dense(&sim.y, &p.dense()))
        .collect();
    for (j, matched) in [[0, 1, 2], [1, 2, 3]].iter().enumerate() {
        let r = pearson_dense(&sim.y, &sim.peaks[j].dense());
        assert!((s.score[j] - r).abs() < 1e-12);
        let want = background_z(r, matched, &r_pool);
        assert!((s.z[j] - want).abs() < 1e-9, "{j}: {} vs {want}", s.z[j]);
    }
}

#[test]
fn the_genome_pool_leaves_each_chromosome_its_want() {
    // peak p on chr1 below `split`, chr2 from it; open in p cells
    let sites = |split: usize| -> Vec<Option<Site>> {
        (0..100)
            .map(|p| {
                Some(Site {
                    row: p,
                    chr: if p < split { "1" } else { "2" }.into(),
                    features: [p as f64, 0.0],
                })
            })
            .collect()
    };
    let off = |pool: &[&Site], chr: &str| pool.iter().filter(|s| &*s.chr != chr).count();
    // balanced: the want, spread evenly, with no more
    let even = sites(50);
    let pool = genome_pool(&even, &[("1", 10), ("2", 10)]);
    let rows: Vec<usize> = pool.iter().map(|s| s.row).collect();
    assert_eq!(
        rows,
        (0..20).map(|i| (2 * i + 1) * 100 / 40).collect::<Vec<_>>()
    );
    assert!(off(&pool, "1") >= 10 && off(&pool, "2") >= 10);
    // chr1 holds 90: the pool grows until chr1 has its 10 on chr2
    let skewed = sites(90);
    let pool = genome_pool(&skewed, &[("1", 10), ("2", 20)]);
    assert!(off(&pool, "1") >= 10, "{}", off(&pool, "1"));
    assert!(off(&pool, "2") >= 20);
}
