//! The acceptance grid of natto's contrasts, run by hand
//! (`cargo test --release acceptance_grid -- --ignored --nocapture`): a
//! single binary exposure on three confounders, with the propensity
//! logistic-linear (as natto fits it) or not (a square and the interaction
//! `W2 W3`), and the expected outcome linear or not (fqtl-rs NATTO's check:
//! a sine, a square and the interaction `W1 W3`, out of the additive spline
//! basis), over cell counts and seeds.
//! Each cell reports, under no effect, mean z² and the share of |z| > 1.96
//! of each contrast's own test, and, under an effect, the bias:
//!
//! - `overlap`: the rounds' contrast, overlap-weighted with one expected
//!   outcome for both arms and the variance under no effect;
//! - `shared`: the AIPW contrast with that one expected outcome, and its
//!   sandwich variance;
//! - `per-arm`: the overlap-weighted contrast with an expected outcome per
//!   arm, natto's check on the propensity;
//! - `ipw`: no expected outcome (0): the negative control, which must fail
//!   where the propensity is poor and the confounding nonlinear.
//!
//! Plus a positivity cell, a strong propensity whose tails are trimmed (a
//! draw with an arm with no cell in the overlap of a training fold is set
//! aside, as natto sets the break point aside), and a
//! cell where the propensity and the expected outcome both miss the same
//! interaction (`W2 W3`): no estimate built on them is right there, as the
//! product of their errors does not shrink; it is reported, not asserted.
//! The overlap contrast must keep the null calibrated in every other cell.

use super::effect_contrasts::{augmented_overlap_contrast, overlap_contrast, Contrast};
use super::overlap_rule::fewest_in_overlap;
use super::selection_rounds::outcome_and_variance;
use super::FineMapParams;
use crate::peak_to_gene::expected_outcome::OutcomeParams;
use crate::peak_to_gene::peak_exposures::Confounders;
use crate::peak_to_gene::propensity_logistic::{crossfit_propensity, sigmoid, LogitParams};
use crate::peak_to_gene::test_data::{normal, rng};
use nalgebra::DMatrix;
use rand::RngExt;

/// AIPW contrast of outcome `y` between the exposed (`a`) and unexposed
/// cells over the cells `in_overlap`, with propensities `e` and expected
/// outcomes `mu1`, `mu0` (the same slice for a shared one): the plain
/// average effect, the grid's comparison. Its sandwich influence function,
/// `e` and `mu` held fixed: `psi_i = (n / n_overlap)(phi_i - theta)` on a
/// cell in the overlap, 0 elsewhere.
fn aipw_contrast(
    y: &[f64],
    a: &[bool],
    e: &[f64],
    (mu1, mu0): (&[f64], &[f64]),
    in_overlap: &[bool],
) -> Contrast {
    let n = y.len();
    let phi: Vec<f64> = (0..n)
        .map(|i| {
            let aug = mu1[i] - mu0[i];
            match (in_overlap[i], a[i]) {
                (false, _) => 0.0,
                (true, true) => aug + (y[i] - mu1[i]) / e[i],
                (true, false) => aug - (y[i] - mu0[i]) / (1.0 - e[i]),
            }
        })
        .collect();
    let n_overlap = in_overlap.iter().filter(|&&k| k).count() as f64;
    let theta = phi.iter().sum::<f64>() / n_overlap;
    let psi = (0..n)
        .map(|i| {
            if in_overlap[i] {
                n as f64 / n_overlap * (phi[i] - theta)
            } else {
                0.0
            }
        })
        .collect();
    Contrast::wald(theta, psi)
}

#[derive(Clone, Copy)]
struct Cell {
    name: &'static str,
    /// Whether the shared contrast must pass it.
    asserted: bool,
    /// Logit of the propensity given `w`.
    logit: fn(&[f64]) -> f64,
    /// The expected outcome under no effect, given `w`.
    outcome: fn(&[f64]) -> f64,
}

fn linear_logit(w: &[f64]) -> f64 {
    0.8 * w[0] - 0.5 * w[1] + 0.3 * w[2]
}

fn poor_logit(w: &[f64]) -> f64 {
    0.8 * w[0] + 0.6 * (w[0] * w[0] - 1.0) + 0.8 * w[1] * w[2]
}

fn strong_logit(w: &[f64]) -> f64 {
    2.0 * w[0]
}

fn linear_outcome(w: &[f64]) -> f64 {
    w[0] + 0.5 * w[1] - 0.5 * w[2]
}

fn nonlinear_outcome(w: &[f64]) -> f64 {
    (2.0 * w[0]).sin() + 0.7 * (w[1] * w[1] - 1.0) + 0.6 * w[0] * w[2]
}

fn shared_interaction_outcome(w: &[f64]) -> f64 {
    nonlinear_outcome(w) + 0.8 * w[1] * w[2]
}

const CELLS: [Cell; 6] = [
    Cell {
        asserted: true,
        name: "linear e, linear y",
        logit: linear_logit,
        outcome: linear_outcome,
    },
    Cell {
        asserted: true,
        name: "linear e, nonlinear y",
        logit: linear_logit,
        outcome: nonlinear_outcome,
    },
    Cell {
        asserted: true,
        name: "poor e, linear y",
        logit: poor_logit,
        outcome: linear_outcome,
    },
    Cell {
        asserted: true,
        name: "poor e, nonlinear y",
        logit: poor_logit,
        outcome: nonlinear_outcome,
    },
    Cell {
        asserted: true,
        name: "strong e (positivity)",
        logit: strong_logit,
        outcome: nonlinear_outcome,
    },
    Cell {
        asserted: false,
        name: "both miss W2 W3",
        logit: poor_logit,
        outcome: shared_interaction_outcome,
    },
];

/// One draw's z (and effect) by each estimator: overlap, shared, per-arm,
/// ipw; `None` when an arm has no cell in the overlap of a training fold,
/// as natto sets the break point aside.
fn draw(cell: Cell, n: usize, effect: f64, seed: u64) -> Option<[(f64, f64); 4]> {
    let mut r = rng(seed);
    let w = DMatrix::from_fn(n, 3, |_, _| normal(&mut r));
    let row = |i: usize| [w[(i, 0)], w[(i, 1)], w[(i, 2)]];
    let a: Vec<bool> = (0..n)
        .map(|i| r.random::<f64>() < sigmoid((cell.logit)(&row(i))))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (cell.outcome)(&row(i)) + if a[i] { effect } else { 0.0 } + normal(&mut r))
        .collect();
    let label: Vec<usize> = (0..n).map(|i| i % 5).collect();
    let c = Confounders::new(&w, label, 5, OutcomeParams::default()).expect("confounders");
    let designs = &c.designs;
    let e = crossfit_propensity(&a, None, designs, &LogitParams::default()).e;
    let rule = FineMapParams::default().overlap;
    let (in_overlap, _) = rule.cells_in_overlap(&e);
    if fewest_in_overlap(&a, &in_overlap, &designs.folds().test) == 0 {
        return None;
    }
    let response = c.outcome.response(&y);
    let (m, v) = outcome_and_variance(&c.outcome, designs, &y, &response);
    let (mu1, mu0) = c.outcome.per_arm(&response, &a, designs);
    let zero = vec![0.0; n];
    let z = |c: Contrast| (c.z_test, c.theta);
    Some([
        z(overlap_contrast(&y, &a, &e, (&m, &v), &in_overlap)),
        z(aipw_contrast(&y, &a, &e, (&m, &m), &in_overlap)),
        z(augmented_overlap_contrast(
            &y,
            &a,
            &e,
            (&mu1, &mu0),
            &in_overlap,
        )),
        z(aipw_contrast(&y, &a, &e, (&zero, &zero), &in_overlap)),
    ])
}

#[test]
#[ignore = "the acceptance grid: minutes in release"]
fn acceptance_grid() {
    let seeds = 200;
    let names = ["overlap", "shared", "per-arm", "ipw"];
    let mut failures = Vec::new();
    println!("cell | n | estimator | null mean z² | null P(|z|>1.96) | bias at 0.15 | set aside");
    for cell in CELLS {
        for n in [1500, 3000, 6000] {
            let null: Vec<_> = (0..seeds).filter_map(|s| draw(cell, n, 0.0, s)).collect();
            let alt: Vec<_> = (0..seeds)
                .filter_map(|s| draw(cell, n, 0.15, 1000 + s))
                .collect();
            let (k0, k1) = (null.len() as f64, alt.len() as f64);
            let aside = 2 * seeds as usize - null.len() - alt.len();
            for (k, name) in names.iter().enumerate() {
                let z2 = null.iter().map(|d| d[k].0.powi(2)).sum::<f64>() / k0;
                let tail = null.iter().filter(|d| d[k].0.abs() > 1.96).count() as f64 / k0;
                let bias = alt.iter().map(|d| d[k].1 - 0.15).sum::<f64>() / k1;
                println!(
                    "{} | {n} | {name} | {z2:.2} | {tail:.3} | {bias:+.3} | {aside}",
                    cell.name
                );
                if k == 0 && cell.asserted && !(z2 < 1.25 && tail <= 0.08) {
                    failures.push(format!(
                        "{} n {n}: overlap z² {z2:.2}, tail {tail:.3}",
                        cell.name
                    ));
                }
                if k == 3 && cell.name == "poor e, nonlinear y" && n == 6000 && z2 < 1.5 {
                    failures.push(format!("ipw passed the poor-propensity cell: z² {z2:.2}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The gene-level check that started the move to an expected outcome in
/// the contrast: accessibility of every peak driven by the confounder `w0`
/// through three Bernoulli draws (so the propensity of `D >= 1` is not
/// logistic-linear in `w0`), one causal peak, and expression confounded by
/// `w0`. With inverse-propensity weights alone, a strong drive (`a` 1.2)
/// put an effect on a null peak in most seeds; now one leads an effect as
/// often as the stopping cutoff's per-gene level, 5%, says: in at most 35
/// of 400 seeds, the 99.9% point of that rate's binomial. Leads, not PIPs:
/// a sparser null prior would hide a contrast gone wrong.
#[test]
#[ignore = "the acceptance grid: minutes in release"]
fn null_peaks_stay_out_under_strong_confounding() {
    use crate::peak_to_gene::natto::{fine_map_gene, FineMapParams, GeneInput};
    use crate::peak_to_gene::peak_exposures::{Confounders, PeakExposures, SparseCounts};
    let (n, p, seeds, most) = (3000, 12, 400, 35);
    let params = FineMapParams::default();
    let mut failures = Vec::new();
    println!("drive | seeds with a null lead | mean max null PIP | causal PIP > 0.9");
    for a in [0.8, 1.2, 1.6, 2.0] {
        let (mut bad, mut max_sum, mut found) = (0, 0.0, 0);
        for seed in 0..seeds {
            let mut r = rng(500 + seed);
            let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
            let d = DMatrix::from_fn(n, p, |i, _| {
                let q = sigmoid(a * w[(i, 0)] - 0.3);
                (0..3).filter(|_| r.random::<f64>() < q).count() as f64
            });
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    0.6 * f64::from(d[(i, 0)] >= 1.0) + w[(i, 0)] + 0.3 * w[(i, 1)] + normal(&mut r)
                })
                .collect();
            let confounders = Confounders::random_folds(&w, 5, seed, params.outcome).unwrap();
            let peaks: Vec<PeakExposures> = d
                .column_iter()
                .map(|c| {
                    let c: Vec<f64> = c.iter().copied().collect();
                    confounders
                        .peak(SparseCounts::from_dense(&c).unwrap(), vec![1.0], &params)
                        .unwrap()
                })
                .collect();
            let refs: Vec<&PeakExposures> = peaks.iter().collect();
            let fm = fine_map_gene(
                &GeneInput {
                    y: &y,
                    peaks: &refs,
                },
                &confounders,
                &params,
            )
            .unwrap();
            let max_null = fm.pip[1..].iter().copied().fold(0.0, f64::max);
            bad += usize::from(fm.leads.iter().any(|&l| l != 0));
            max_sum += max_null;
            found += usize::from(fm.pip[0] > 0.9);
        }
        println!(
            "{a} | {bad}/{seeds} | {:.3} | {found}/{seeds}",
            max_sum / f64::from(seeds as u32)
        );
        if bad > most {
            failures.push(format!("drive {a}: {bad}/{seeds} seeds with a null lead"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
