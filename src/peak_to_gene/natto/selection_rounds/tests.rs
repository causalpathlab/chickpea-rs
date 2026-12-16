use super::*;
use crate::peak_to_gene::natto::break_point_merge::log_abf;
use crate::peak_to_gene::natto::overlap_rule::OverlapRule;
use crate::peak_to_gene::peak_exposures::SparseCounts;
use crate::peak_to_gene::propensity_logistic::sigmoid;
use crate::peak_to_gene::test_data::{normal, poisson, rng};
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
    // the reported round: each causal effect, adjusted for the others,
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
    let fm = fine_map(&sim, &FineMapParams::default());
    assert!(fm.backfit_sweeps_run >= 1 && fm.backfit_settled);
    let mut leads = fm.leads;
    leads.sort_unstable();
    assert_eq!(leads, [2, 15]);
}

/// natto is linear in the outcome (the expected outcome a ridge fit, the
/// variance under no effect its squared residuals'): expression scaled by
/// a constant (scaled counts against counts) scales theta and se alike,
/// and leaves z, the ABF weights and the PIPs as they are.
#[test]
fn a_rescaled_outcome_leaves_z_and_pips_unchanged() {
    let sim = simulate(2000, 8, 5, &[(2, 0.5), (6, -0.4)], false, 31);
    let params = FineMapParams::default();
    let base = fine_map(&sim, &params);
    let c = 1.0 / 3.7;
    let scaled: Vec<f64> = sim.y.iter().map(|v| v * c).collect();
    let bp = vec![vec![1.0]; sim.d.ncols()];
    let other = run(&scaled, &sim.d, &sim.w, &bp, &params).unwrap();
    assert_eq!(other.credible_sets, base.credible_sets);
    for (a, b) in other.pip.iter().zip(&base.pip) {
        assert!((a - b).abs() < 1e-9, "pip {a} vs {b}");
    }
    let (s, t) = (other.last(), base.last());
    for (a, b) in s.z_test.iter().zip(&t.z_test) {
        assert!((a - b).abs() < 1e-8 * b.abs().max(1.0), "z {a} vs {b}");
    }
    for (a, b) in s.theta.iter().zip(&t.theta).filter(|(a, _)| a.is_finite()) {
        assert!(
            (a - c * b).abs() < 1e-8 * b.abs().max(1.0),
            "theta {a} vs {b}"
        );
    }
}

/// A lone effect has nothing to backfit: its round without it is round 1,
/// which selected it. The fine-mapping is the forward rounds', unchanged.
#[test]
fn a_lone_effect_skips_backfitting() {
    let sim = simulate(3000, 20, 10, &[(4, 0.5)], false, 17);
    let fm = fine_map(&sim, &FineMapParams::default());
    assert_eq!(fm.credible_sets.len(), 1);
    assert_eq!((fm.backfit_sweeps_run, fm.backfit_settled), (0, true));
    // round 1, then the round adjusted for the one effect
    assert_eq!(fm.history.len(), 2);
    let once = FineMapParams {
        backfit_sweeps: 1,
        ..FineMapParams::default()
    };
    let again = fine_map(&sim, &once);
    assert_eq!(again.pip, fm.pip);
    assert_eq!(again.last().theta, fm.last().theta);
}

/// A rarely open causal peak with several break points, and a proxy that
/// shares its open cells 85% of the time: once the causal peak is selected,
/// the adjustment for it must reach the proxy, so the proxy is not selected
/// as a second effect.
#[test]
fn a_selected_peak_with_several_break_points_adjusts_its_proxy() {
    for seed in 0..3 {
        let n = 2000;
        let mut r = rng(100 + seed);
        let w = DMatrix::from_fn(n, 1, |_, _| normal(&mut r));
        let mut d = DMatrix::zeros(n, 5);
        let mut y = vec![0.0; n];
        for i in 0..n {
            let open = r.random::<f64>() < 0.08;
            if open {
                d[(i, 0)] = f64::from(r.random_range(1..=9u8));
            }
            let proxy = if r.random::<f64>() < 0.85 {
                open
            } else {
                r.random::<f64>() < 0.08
            };
            d[(i, 1)] = f64::from(u8::from(proxy));
            for j in 2..5 {
                d[(i, j)] = f64::from(u8::from(r.random::<f64>() < 0.1));
            }
            y[i] = 0.6 * f64::from(u8::from(open)) + 0.3 * w[(i, 0)] + normal(&mut r);
        }
        let mut bp = vec![vec![1.0]; 5];
        bp[0] = vec![1.0, 4.0, 7.0];
        let fm = run(&y, &d, &w, &bp, &FineMapParams::default()).unwrap();
        // one effect is led by the causal peak or its proxy, the first (a
        // chance effect's wide credible set can list them too)
        let theirs: Vec<usize> = (0..fm.credible_sets.len())
            .filter(|&l| fm.leads[l] < 2)
            .collect();
        assert_eq!(theirs, [0], "seed {seed}: {:?}", fm.credible_sets);
        assert!(
            fm.credible_sets[0].contains(&0),
            "seed {seed}: {:?}",
            fm.credible_sets
        );
    }
}

#[test]
fn an_excluded_peak_gets_no_probability() {
    let a = abf_alpha_with_null(&[10.0, 1.0, 0.5], &[false, true, true], 0.0);
    assert_eq!(a[0], 0.0);
    assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(credible_set(&[0.05, 0.6, 0.3, 0.05], 0.85), vec![1, 2]);
    let p = pip(&[&[0.7, 0.3], &[0.5, 0.5]], 2);
    assert!((p[0] - (1.0 - 0.3 * 0.5)).abs() < 1e-12);
}

/// With no evidence (every estimate 0), each peak's ABF is below one, so
/// the null keeps more than its prior share.
#[test]
fn no_evidence_leaves_the_null_more_than_its_prior() {
    let lbf = log_abf(0.0, 1.0, 4.0);
    let a = abf_alpha_with_null(&[lbf, lbf], &[true, true], 0.5);
    let null_share = 1.0 - a.iter().sum::<f64>();
    assert!(null_share > 0.5, "null share {null_share}");
}

/// A clear effect leaves the null almost nothing.
#[test]
fn a_clear_effect_takes_nearly_all() {
    let a = abf_alpha_with_null(
        &[log_abf(6.0, 1.0, 4.0), log_abf(0.0, 1.0, 4.0)],
        &[true, true],
        0.5,
    );
    assert!(a[0] > 0.99, "{a:?}");
}

/// Past the cutoff, a noisy peak counts for less than a precise one with
/// the same z (at small z, Wakefield's ABF can favour the noisy one).
#[test]
fn past_the_cutoff_a_precise_peak_outweighs_a_noisy_one() {
    let (z, se) = (4.0, [0.1_f64, 10.0]);
    let lbf = se.map(|s| log_abf(z, s * s, 4.0));
    let a = abf_alpha_with_null(&lbf, &[true, true], 0.0);
    assert!(a[0] > a[1], "{a:?}");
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
        overlap: OverlapRule { trim: 0.0 },
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &trim0)).contains("trim"));
    let arm0 = FineMapParams {
        min_arm_cells: 0,
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &arm0)).contains("min_arm_cells"));
    let no_backfit = FineMapParams {
        backfit_sweeps: 0,
        ..FineMapParams::default()
    };
    assert!(err(run(&y, &d, &w, &bp, &no_backfit)).contains("backfitting"));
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

/// A break point is estimated unless an arm has no cell in the overlap of
/// a training fold; a thin arm is reported, not set aside.
#[test]
fn only_a_break_point_with_an_empty_arm_in_the_overlap_is_set_aside() {
    let sim = simulate(2000, 6, 3, &[(0, 0.5)], false, 21);
    let fm = fine_map(&sim, &FineMapParams::default());
    let stats: Vec<&BreakPointStats> = fm.last().break_points.iter().flatten().collect();
    assert!(stats.iter().any(|s| s.theta.is_finite()));
    for s in &stats {
        assert_eq!(s.theta.is_finite(), !s.set_aside(), "{s:?}");
    }
}

/// `min_arm_cells`: a break point with fewer cells on a side is not tested
/// at all; asked more than any peak has, nothing is.
#[test]
fn a_break_point_with_too_few_cells_on_a_side_is_not_tested() {
    let sim = simulate(2000, 6, 3, &[(0, 0.5)], false, 21);
    let strict = FineMapParams {
        min_arm_cells: 100_000,
        ..FineMapParams::default()
    };
    let fm = fine_map(&sim, &strict);
    assert!(fm
        .last()
        .break_points
        .iter()
        .flatten()
        .all(|s| s.theta.is_nan()));
    assert!(fm.credible_sets.is_empty());
}

/// fqtl-rs NATTO's `max_trimmed`, reported only: peak 1 is open wherever
/// the causal peak 0 is, and elsewhere with `W0`. Once peak 0 is selected,
/// peak 1's propensity on it is near 1 where peak 0 is open, so those
/// cells, in round 1's overlap, leave it; the share is reported, and the
/// proxy is still estimated. Round 1 is its own overlap.
#[test]
fn a_proxy_whose_cells_leave_the_overlap_is_reported() {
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
    let fm = run(&y, &d, &w, &bp, &FineMapParams::default()).unwrap();
    assert!(fm.pip[0] > 0.9, "the causal peak: PIP {}", fm.pip[0]);
    for s in fm.history[0].break_points.iter().flatten() {
        assert_eq!(s.left_overlap, 0.0, "round 1 is its own overlap");
    }
    let proxy = fm.last().break_points[1][0];
    assert!(proxy.left_overlap > 0.05, "{proxy:?}");
    assert!(proxy.theta.is_finite() && !proxy.set_aside(), "{proxy:?}");
}

/// A null peak open only where a selected causal peak is open, with
/// Poisson expression whose variance follows the causal peak: adjusted for
/// the causal peak, the null's overlap is the causal peak's open cells,
/// where expression varies tenfold more than on average. Each round's own
/// variance is on its own covariates, so the null stays out (with the
/// variance on `W` alone, before 0.8.31, its mean z² was 3.7 and its PIP
/// passed 0.5 in a fifth of genes).
#[test]
fn a_null_nested_in_a_selected_peaks_cells_keeps_its_variance() {
    let (n, p, reps) = (2000, 4, 20);
    let mut z2 = 0.0;
    for seed in 0..reps {
        let mut r = rng(1000 + seed);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let mut d = DMatrix::zeros(n, p);
        for i in 0..n {
            let causal_open = r.random::<f64>() < 0.1;
            d[(i, 0)] = f64::from(causal_open);
            d[(i, 1)] = f64::from(causal_open && r.random::<f64>() < 0.5);
            for j in 2..p {
                d[(i, j)] = f64::from(r.random::<f64>() < sigmoid(0.5 * w[(i, 0)] - 1.0));
            }
        }
        let y: Vec<f64> = (0..n)
            .map(|i| poisson(&mut r, if d[(i, 0)] > 0.0 { 1.0 } else { 0.1 }))
            .collect();
        let fm = run(&y, &d, &w, &vec![vec![1.0]; p], &FineMapParams::default()).expect("fine-map");
        assert!(fm.pip[0] >= 0.5, "causal peak missed: {:?}", fm.pip);
        assert!(!fm.leads.contains(&1), "nested null leads an effect");
        z2 += fm.last().z_wald[1].powi(2) / reps as f64;
    }
    assert!(z2 < 1.5, "nested null mean z² {z2}");
}

/// A second causal peak open mostly inside a selected one's open cells:
/// each round's variance is about its own expected outcome, so the
/// selected effect's shift is not counted as noise there, and the second
/// peak is found (in 62 of 100 genes, against 16 with the variance on `W`
/// alone and 7 about round 1's expected outcome, at this effect size).
/// Found: it leads an effect, which the null weight does not change.
#[test]
fn a_second_causal_peak_inside_a_selected_ones_cells_is_found() {
    let (n, p, reps) = (2000, 4, 16);
    let mut found = 0;
    for seed in 0..reps {
        let mut r = rng(5000 + seed);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let mut d = DMatrix::zeros(n, p);
        for i in 0..n {
            let first_open = r.random::<f64>() < sigmoid(0.5 * w[(i, 0)] - 0.8);
            d[(i, 0)] = f64::from(first_open);
            let share = if first_open { 0.5 } else { 0.03 };
            d[(i, 2)] = f64::from(r.random::<f64>() < share);
            for j in [1, 3] {
                d[(i, j)] = f64::from(r.random::<f64>() < sigmoid(0.5 * w[(i, 0)] - 1.0));
            }
        }
        let y: Vec<f64> = (0..n)
            .map(|i| 2.0 * d[(i, 0)] + 0.2 * d[(i, 2)] + 0.5 * w[(i, 0)] + normal(&mut r))
            .collect();
        let fm = run(&y, &d, &w, &vec![vec![1.0]; p], &FineMapParams::default()).expect("fine-map");
        assert!(fm.pip[0] >= 0.5, "first causal peak missed: {:?}", fm.pip);
        found += u64::from(fm.leads.contains(&2));
    }
    assert!(
        found >= reps / 2,
        "second causal peak found in {found} of {reps}"
    );
}

/// Two close causal peaks of equal effect often share the first effect's
/// credible set: the second must still be found, as an effect of its own.
#[test]
fn a_second_causal_peak_in_the_first_credible_set_is_found() {
    let (n, p) = (2000, 6);
    let (mut shared, mut found) = (0, 0);
    for seed in 0..40 {
        let mut r = rng(9000 + seed);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let mut d = DMatrix::zeros(n, p);
        for i in 0..n {
            let rate = sigmoid(0.5 * w[(i, 0)] - 1.1);
            for j in 0..p {
                let copies = j == 1 && r.random::<f64>() < 0.6;
                d[(i, j)] = if copies {
                    d[(i, 0)]
                } else {
                    f64::from(r.random::<f64>() < rate)
                };
            }
        }
        let y: Vec<f64> = (0..n)
            .map(|i| 0.35 * (d[(i, 0)] + d[(i, 1)]) + 0.5 * w[(i, 0)] + normal(&mut r))
            .collect();
        let params = FineMapParams::default();
        let one = FineMapParams {
            max_effects: 1,
            ..params.clone()
        };
        let bp = vec![vec![1.0]; p];
        let first = run(&y, &d, &w, &bp, &one).unwrap();
        if !(first.credible_sets[0].contains(&0) && first.credible_sets[0].contains(&1)) {
            continue;
        }
        shared += 1;
        let fm = run(&y, &d, &w, &bp, &params).unwrap();
        found += usize::from(fm.leads.contains(&0) && fm.leads.contains(&1));
        // the reported effects are estimates, the selected peaks' too
        assert!(fm.last().se.iter().all(|s| s.is_finite()), "seed {seed}");
    }
    assert!(shared >= 5, "only {shared} genes test it");
    assert!(
        2 * found > shared,
        "both causal peaks found in {found} of {shared}"
    );
}

/// Credible sets can overlap: a peak's effect is the one it has the largest
/// `alpha` in, of those whose credible set holds it.
#[test]
fn a_peak_in_two_credible_sets_belongs_to_the_one_of_its_largest_alpha() {
    let sim = simulate(500, 4, 2, &[], false, 1);
    let fm = FineMap {
        alpha: vec![vec![0.7, 0.28, 0.0, 0.02], vec![0.0, 0.6, 0.3, 0.1]],
        credible_sets: vec![vec![0, 1], vec![1, 2]],
        ..fine_map(&sim, &FineMapParams::default())
    };
    let effects: Vec<Option<usize>> = (0..4).map(|j| fm.effect_of(j)).collect();
    assert_eq!(effects, [Some(0), Some(1), Some(1), None]);
}

/// The other peaks are adjusted for a peak the test found: a peak of larger
/// `alpha` that missed the cutoff does not lead, though it stays in the
/// credible set. A set where none passed adds no effect.
#[test]
fn an_effect_is_led_by_a_peak_past_the_cutoff() {
    let sim = simulate(500, 3, 3, &[], false, 1);
    let params = FineMapParams {
        cutoff: Some(3.0),
        ..FineMapParams::default()
    };
    let confounders = Confounders::random_folds(&sim.w, 5, 42, OutcomeParams::default()).unwrap();
    let peaks = peaks_of(&sim.d, &vec![vec![1.0]; 3], &confounders, &params).unwrap();
    let refs: Vec<&PeakExposures> = peaks.iter().collect();
    let input = GeneInput {
        y: &sim.y,
        peaks: &refs,
    };
    let ctx = Ctx::new(&input, &confounders, &params);
    let (first, _) = ctx.round(&[], &[]);
    let round = |z_test: [f64; 3]| RoundStats {
        z_test: z_test.to_vec(),
        log_bf: vec![6.0, 5.5, 5.0],
        ..first.clone()
    };
    let effect = ctx.select(&round([2.9, -3.1, 3.2])).expect("two passed");
    assert_eq!(effect.cs, [0, 1, 2]);
    assert_eq!(effect.lead, 1);
    assert!(ctx.select(&round([2.9, -2.9, 2.0])).is_none());
}

/// Rarely open peaks and mostly-zero genes with no effect: expression's few
/// large values skew the null z, so |z| against a normal passes a far
/// cutoff several times too often. The test of a round's effect passes it
/// as often as the cutoff says.
#[test]
fn sparse_null_pairs_pass_a_far_cutoff_at_its_level() {
    let (n, p, genes, cutoff) = (1000, 40, 500, 4.0);
    let mut r = rng(77);
    let w = DMatrix::from_fn(n, 1, |_, _| normal(&mut r));
    let d = DMatrix::from_fn(n, p, |i, _| {
        f64::from(r.random::<f64>() < sigmoid(0.3 * w[(i, 0)] - 2.5))
    });
    let params = FineMapParams::default();
    let confounders = Confounders::random_folds(&w, 5, 42, OutcomeParams::default()).unwrap();
    let peaks = peaks_of(&d, &vec![vec![1.0]; p], &confounders, &params).unwrap();
    let refs: Vec<&PeakExposures> = peaks.iter().collect();
    let (mut normal_past, mut past, mut past_3) = (0, 0, 0);
    for _ in 0..genes {
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let expressed = r.random::<f64>() < 0.05 * (0.3 * w[(i, 0)]).exp();
                f64::from(expressed) * normal(&mut r).exp()
            })
            .collect();
        let input = GeneInput {
            y: &y,
            peaks: &refs,
        };
        let (round, _) = Ctx::new(&input, &confounders, &params).round(&[], &[]);
        assert!(round.selectable.iter().all(|&s| s), "a peak is not tested");
        let count = |z: &[f64], cutoff| z.iter().filter(|z| z.abs() >= cutoff).count();
        normal_past += count(&round.z_wald, cutoff);
        past += count(&round.z_test, cutoff);
        past_3 += count(&round.z_test, 3.0);
    }
    let expected = (genes * p) as f64 * 2.0 * Normal::standard().sf(cutoff);
    assert!(expected < 2.0, "{expected}");
    assert!(normal_past > 10, "not skewed: {normal_past} pass");
    assert!(past <= 5, "{past} pass, {expected:.1} expected");
    // and not for passing nothing
    println!("past 3: {past_3}");
    assert!((20..75).contains(&past_3), "{past_3} pass 3, 54 expected");
}
