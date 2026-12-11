use super::*;
use crate::peak_to_gene::peak_exposures::SparseCounts;
use crate::peak_to_gene::propensity_logistic::sigmoid;
use crate::peak_to_gene::test_data::{normal, rng};
use nalgebra::DMatrix;
use rand::RngExt;

/// A simulated gene: `p` peaks in blocks of `block` correlated peaks (one
/// latent factor per block), each open with a probability that also depends
/// on the confounder `W0`, which acts on expression directly too.
struct Sim {
    y: Vec<f64>,
    d: DMatrix<f64>,
    w: DMatrix<f64>,
    causal: Vec<usize>,
}

/// `counts`: accessibility 0..=3 (three draws), else binary.
fn simulate(
    n: usize,
    p: usize,
    block: usize,
    beta: &[(usize, f64)],
    counts: bool,
    seed: u64,
) -> Sim {
    let mut r = rng(seed);
    let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
    let u = DMatrix::from_fn(n, p.div_ceil(block), |_, _| normal(&mut r));
    let loading: Vec<f64> = (0..p).map(|_| 0.8 + 0.8 * r.random::<f64>()).collect();
    let draws = if counts { 3 } else { 1 };
    let d = DMatrix::from_fn(n, p, |i, j| {
        let t = loading[j] * u[(i, j / block)] + 0.8 * w[(i, 0)] - 0.3;
        (0..draws)
            .filter(|_| r.random::<f64>() < sigmoid(t))
            .count() as f64
    });
    let y = (0..n)
        .map(|i| {
            let causal: f64 = beta
                .iter()
                .map(|&(j, b)| b * f64::from(d[(i, j)] >= 1.0))
                .sum();
            causal + 0.8 * w[(i, 0)] + 0.4 * w[(i, 1)] + normal(&mut r)
        })
        .collect();
    Sim {
        y,
        d,
        w,
        causal: beta.iter().map(|&(j, _)| j).collect(),
    }
}

/// Fine-map `y` on `d`, with 5 random folds of `w`.
fn run(
    y: &[f64],
    d: &DMatrix<f64>,
    w: &DMatrix<f64>,
    break_points: &[Vec<f64>],
    params: &FineMapParams,
) -> Result<FineMap> {
    let confounders = Confounders::random_folds(w, 5, 42, OutcomeParams::default())?;
    let peaks = peaks_of(d, break_points, &confounders, params)?;
    let refs: Vec<&PeakExposures> = peaks.iter().collect();
    fine_map_gene(&GeneInput { y, peaks: &refs }, &confounders, params)
}

fn peaks_of(
    d: &DMatrix<f64>,
    break_points: &[Vec<f64>],
    confounders: &Confounders,
    params: &FineMapParams,
) -> Result<Vec<PeakExposures>> {
    d.column_iter()
        .zip(break_points)
        .map(|(c, bp)| {
            let c: Vec<f64> = c.iter().copied().collect();
            confounders.peak(SparseCounts::from_dense(&c)?, bp.clone(), params)
        })
        .collect()
}

/// The simulated gene with one break point per peak at 1.
fn fine_map(sim: &Sim, params: &FineMapParams) -> FineMap {
    let bp = vec![vec![1.0]; sim.d.ncols()];
    run(&sim.y, &sim.d, &sim.w, &bp, params).unwrap()
}

#[test]
fn recovers_causal_peaks_among_correlated_ones_under_confounding() {
    let effects = [(3, 0.5), (14, -0.5), (25, 0.4)];
    let sim = simulate(3000, 30, 10, &effects, false, 12);
    let fm = fine_map(&sim, &FineMapParams::default());
    for &j in &sim.causal {
        assert!(fm.pip[j] > 0.9, "causal peak {j}: PIP {}", fm.pip[j]);
    }
    let max_null = (0..30)
        .filter(|j| !sim.causal.contains(j))
        .map(|j| fm.pip[j])
        .fold(0.0, f64::max);
    assert!(max_null < 0.2, "max null PIP {max_null}");
    // the reported round is adjusted for every effect: the causal effects
    // within 4 se
    let last = fm.last();
    for (j, b) in effects {
        let (t, se) = (last.theta[j], last.se[j]);
        assert!((t - b).abs() < 4.0 * se, "peak {j}: {t} vs {b}");
    }
}

#[test]
fn without_the_confounder_null_peaks_are_selected() {
    // the same gene with W left out: W0 opens every peak and raises
    // expression, so peaks that only track W0 look causal
    let sim = simulate(3000, 30, 10, &[(3, 0.5)], false, 13);
    let with = fine_map(&sim, &FineMapParams::default());
    let no_w = Sim {
        w: DMatrix::zeros(3000, 0),
        ..sim
    };
    let without = fine_map(&no_w, &FineMapParams::default());
    let nulls = |fm: &FineMap| (0..30).filter(|&j| j != 3 && fm.pip[j] > 0.5).count();
    assert_eq!(nulls(&with), 0);
    assert!(nulls(&without) > 0, "no null peak selected without W");
}

#[test]
fn a_gene_driven_by_its_confounders_alone_selects_nothing() {
    let sim = simulate(2000, 20, 10, &[], false, 14);
    let fm = fine_map(&sim, &FineMapParams::default());
    assert!(fm.credible_sets.is_empty(), "{:?}", fm.credible_sets);
    assert_eq!(fm.history.len(), 1);
    assert!(fm.pip.iter().all(|&v| v == 0.0));
}

#[test]
fn break_points_of_counts_find_the_peak() {
    let sim = simulate(3000, 20, 10, &[(4, 0.5)], true, 15);
    let bp = vec![vec![1.0, 2.0, 3.0]; 20];
    let fm = run(&sim.y, &sim.d, &sim.w, &bp, &FineMapParams::default()).unwrap();
    assert!(fm.pip[4] > 0.9, "PIP {}", fm.pip[4]);
    // the effect acts at D >= 1: that break point carries the weight
    let w = &fm.last().break_points[4];
    assert_eq!(w.len(), 3);
    assert!(w[0].weight > w[2].weight, "{w:?}");
}

#[test]
fn backfitting_keeps_a_correct_selection() {
    let sim = simulate(3000, 20, 10, &[(2, 0.5), (15, -0.5)], false, 16);
    let params = FineMapParams {
        backfit_sweeps: 2,
        ..FineMapParams::default()
    };
    let fm = fine_map(&sim, &params);
    assert!(fm.backfit_sweeps_run >= 1);
    let mut lead: Vec<usize> = fm.credible_sets.iter().map(|cs| cs[0]).collect();
    lead.sort_unstable();
    assert_eq!(lead, vec![2, 15]);
}

#[test]
fn eta_leaves_out_the_peaks_own_term() {
    // two cells: D = (1, 2) and (0, 0)
    let d = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 0.0]);
    let c =
        Confounders::random_folds(&DMatrix::zeros(2, 0), 2, 1, OutcomeParams::default()).unwrap();
    let peaks = peaks_of(&d, &[vec![1.0], vec![1.0]], &c, &FineMapParams::default()).unwrap();
    let refs: Vec<&PeakExposures> = peaks.iter().collect();
    let pr = Prediction::new(&refs, 2, &[1.0, 1.0], &[0.5, 2.0]);
    assert_eq!(pr.total, vec![4.5, 0.0]);
    assert_eq!(pr.without(0, refs[0]), vec![4.0, 0.0]);
    assert_eq!(pr.vanishes, vec![false, false]);
    // a negligible or unselected term vanishes
    let tiny = Prediction::new(&refs, 2, &[1.0, 0.0], &[1e-9, 2.0]);
    assert_eq!(tiny.vanishes, vec![true, true]);
}

#[test]
fn ess_is_the_thinner_arms() {
    // exposed: weights 0.5, 0.5 (ess 2); unexposed: 0.5, 0.9; a weight of 0
    // leaves its cell out
    let ess = arm_ess(
        &[true, true, false, false, false],
        &[0.5, 0.5, 0.5, 0.9, 0.0],
    );
    assert!((ess - 1.96 / 1.06).abs() < 1e-12, "{ess}");
    assert_eq!(arm_ess(&[true, true], &[0.5, 0.5]), 0.0);
}

#[test]
fn an_excluded_peak_gets_no_probability() {
    let a = softmax_alpha(&[10.0, 1.0, 0.5], &[false, true, true]);
    assert_eq!(a[0], 0.0);
    assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(credible_set(&[0.05, 0.6, 0.3, 0.05], 0.85), vec![1, 2]);
    let p = pip(&[&[0.7, 0.3], &[0.5, 0.5]], 2);
    assert!((p[0] - (1.0 - 0.3 * 0.5)).abs() < 1e-12);
}

#[test]
fn a_rare_break_point_is_dropped() {
    let n = 200;
    let mut d = DMatrix::zeros(n, 1);
    for i in 0..80 {
        d[(i, 0)] = 1.0;
    }
    d[(0, 0)] = 2.0; // one cell at 2: no arm for D >= 2
    let y: Vec<f64> = (0..n).map(|i| f64::from(i as u32 % 7)).collect();
    let w = DMatrix::zeros(n, 0);
    let fm = run(&y, &d, &w, &[vec![1.0, 2.0]], &FineMapParams::default()).unwrap();
    let cuts = &fm.history[0].break_points[0];
    assert!(cuts[0].theta.is_finite() && cuts[1].theta.is_nan());
    assert_eq!(cuts[1].weight, 0.0);
}

#[test]
fn bad_inputs_are_errors() {
    let d = DMatrix::from_element(20, 1, 1.0);
    let w = DMatrix::zeros(20, 0);
    let bp = vec![vec![1.0]];
    let y: Vec<f64> = (0..20).map(f64::from).collect();
    let default = FineMapParams::default();
    let err = |r: Result<FineMap>| r.unwrap_err().to_string();
    assert!(err(run(&[1.0; 20], &d, &w, &bp, &default)).contains("constant"));
    assert!(err(run(&[1.0; 19], &d, &w, &bp, &default)).contains("cells"));
    assert!(err(run(&y, &d, &w, &[vec![2.0, 1.0]], &default)).contains("increase"));
    assert!(err(run(&y, &d, &w, &[], &default)).contains("no peaks"));
    let trim0 = FineMapParams {
        trim: 0.0,
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &trim0)).contains("trim"));
    let kept0 = FineMapParams {
        min_kept: 0,
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &kept0)).contains("min_kept"));
    let arm0 = FineMapParams {
        min_arm: 0,
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &arm0)).contains("min_arm"));
    let nan = DMatrix::from_element(20, 1, f64::NAN);
    assert!(err(run(&y, &nan, &w, &bp, &default)).contains("non-finite"));
}

#[test]
fn a_peak_made_under_other_confounders_is_refused() {
    let d = DMatrix::from_fn(40, 1, |i, _| (i % 2) as f64);
    let w = DMatrix::zeros(40, 0);
    let y: Vec<f64> = (0..40).map(f64::from).collect();
    let params = FineMapParams::default();
    let [made, other] = [1, 2]
        .map(|seed| Confounders::random_folds(&w, 5, seed, OutcomeParams::default()).unwrap());
    let peaks = peaks_of(&d, &[vec![1.0]], &made, &params).unwrap();
    let refs: Vec<&PeakExposures> = peaks.iter().collect();
    let input = GeneInput {
        y: &y,
        peaks: &refs,
    };
    assert!(fine_map_gene(&input, &made, &params).is_ok());
    let err = fine_map_gene(&input, &other, &params).unwrap_err();
    assert!(err.to_string().contains("other confounders"), "{err}");
}

#[test]
fn a_break_point_with_too_few_kept_cells_in_an_arm_is_set_aside() {
    let sim = simulate(2000, 6, 3, &[(0, 0.5)], false, 21);
    let params = FineMapParams::default();
    let fm = fine_map(&sim, &params);
    let stats: Vec<&BreakPointStats> = fm.last().break_points.iter().flatten().collect();
    assert!(stats.iter().any(|s| s.theta.is_finite()));
    for s in &stats {
        let estimated = s.kept >= params.min_kept as f64 && s.ess >= params.min_ess;
        assert_eq!(
            s.theta.is_finite(),
            estimated,
            "kept {} ess {}",
            s.kept,
            s.ess
        );
    }
    // more kept cells asked than any arm has: every break point set aside
    let strict = FineMapParams {
        min_kept: 100_000,
        ..FineMapParams::default()
    };
    let fm = fine_map(&sim, &strict);
    assert!(fm
        .last()
        .break_points
        .iter()
        .flatten()
        .all(|s| s.theta.is_nan() && s.kept < 100_000.0));
    assert!(fm.credible_sets.is_empty());
}

#[test]
fn newly_trimmed_counts_the_cells_round_one_kept() {
    let base = TrimmedCells::of(&[true, false, true, true, false, true]);
    assert!(base.contains(1) && base.contains(4) && !base.contains(0));
    assert!(!base.contains(1000));
    // cells 1, 2 and 3 trimmed now; 1 was in round 1 too
    let keep = [true, false, false, false, true, true];
    assert!((newly_trimmed_fraction(&keep, Some(&base)) - 2.0 / 6.0).abs() < 1e-15);
    assert_eq!(newly_trimmed_fraction(&keep, None), 0.0);
    // across a word boundary
    let wide: Vec<bool> = (0..130).map(|i| i != 64 && i != 129).collect();
    let base = TrimmedCells::of(&wide);
    assert!(base.contains(64) && base.contains(129) && !base.contains(63));
}

/// fqtl-rs NATTO's `max_trimmed`: peak 1 is open wherever the causal peak
/// 0 is, and elsewhere with `W0`. Once peak 0 is selected, peak 1's
/// propensity on `eta` is near 1 where peak 0 is open, and trims those
/// cells, which round 1 kept; enough cells stay to estimate it, but they no
/// longer stand for the cells, so it is set aside. Round 1 never sets one
/// aside.
#[test]
fn a_proxy_trimmed_anew_by_eta_is_set_aside() {
    let n = 4000;
    let mut r = rng(21);
    let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
    let mut d = DMatrix::zeros(n, 3);
    for i in 0..n {
        let d0 = f64::from(r.random::<f64>() < sigmoid(0.6 * w[(i, 0)]));
        let alone = r.random::<f64>() < sigmoid(1.5 * w[(i, 0)] - 1.0);
        d[(i, 0)] = d0;
        d[(i, 1)] = f64::from(d0 == 1.0 || alone);
        d[(i, 2)] = f64::from(r.random::<f64>() < 0.4);
    }
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 * d[(i, 0)] + 0.8 * w[(i, 0)] + 0.4 * w[(i, 1)] + normal(&mut r))
        .collect();
    let bp = vec![vec![1.0]; 3];
    let fit = |max_newly_trimmed| {
        let params = FineMapParams {
            max_newly_trimmed,
            ..FineMapParams::default()
        };
        run(&y, &d, &w, &bp, &params).unwrap()
    };
    let fm = fit(0.05);
    assert!(fm.pip[0] > 0.9, "the causal peak: PIP {}", fm.pip[0]);
    for s in fm.history[0].break_points.iter().flatten() {
        assert_eq!(s.newly_trimmed, 0.0, "round 1 has no baseline");
    }
    let proxy = fm.last().break_points[1][0];
    assert!(proxy.newly_trimmed > 0.05, "{proxy:?}");
    assert!(proxy.kept >= 50.0, "kept {}", proxy.kept);
    assert!(proxy.theta.is_nan(), "set aside");
    // without the rule, the same break point is estimated
    let off = fit(1.0).last().break_points[1][0];
    assert!(off.theta.is_finite(), "{off:?}");
}
