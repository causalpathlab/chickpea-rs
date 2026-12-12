//! Causal fine-mapping of one gene's cis peaks, round by round.
//!
//! Each peak's accessibility `D_j` is cut into binary exposures at its break
//! points (`A_jc = 1[D_j >= tau_jc]`). Each exposure's effect on expression is
//! an overlap-weighted contrast (`overlap_contrast`) with its own
//! cross-fitted logistic propensity on the confounders `W` and the expected
//! outcome on the same covariates, over the cells in its overlap (the
//! overlap rule, [`super::overlap_rule`]: the cells in the overlap, and
//! when a break point is set aside). The rounds use one expected outcome for both arms, `m = E[Y | W, eta]`: under no effect it
//! is each arm's, so a poor propensity does not inflate the null z. The
//! contrast's variance is the one under no effect, from expression's
//! cross-fitted variance about each round's own `m`. A peak's exposures are
//! merged by ABF weights and tested jointly by a Wald z. The peaks in a
//! credible set with a PIP of at least `arm_min_pip` also get, as a check
//! on the propensity, the same overlap-weighted effect from an expected
//! outcome per arm (`augmented_overlap_contrast`), in the reported round;
//! the reported effect is the one the rounds select on. A single-effect softmax
//! selects one effect per round: each peak weighed by its Wakefield ABF
//! (prior `N(0, w0)`; the mean over its break points), with prior
//! `(1 - pi0) / p`, beside `pi0` for no effect on any peak (`null_weight`),
//! so `alpha` and the PIPs shrink by the evidence a round leaves for none;
//! its credible set is where the effect is given that there is one, and a
//! round whose set holds no peak past the cutoff adds no effect. The
//! selection enters the other peaks' propensity models and expected
//! outcome, as the
//! confounder `eta_j = sum_{k != j} alpha_k sum_c w_kc theta_kc A_kc`, the
//! effect's predicted effect on expression (a factor of at most
//! `max_eta_levels` levels). Expression is never residualized. Peaks
//! in a credible set are not selected again; rounds stop
//! when no selectable peak's |z| reaches the cutoff. Backfitting then
//! redoes each effect in turn from a round adjusted for the others only
//! (dropped when no peak passes the cutoff), sweep by sweep until no
//! credible set changes, and a last round's estimates, adjusted for every
//! effect, are the ones reported.
//!
//! Round 1 refits nothing: each peak's propensities on `[1, W]` are fitted
//! once per [`PeakExposures`] ([`Confounders::peak`]) and shared by every
//! gene given it (a run's block of genes in cis of the peak). Only a
//! gene with a selection refits, with `eta`. Accessibility stays sparse.
//!
//! This is fqtl-rs NATTO's algorithm (there for 0/1/2 dosages and two cuts),
//! for any break points.

use super::break_point_merge::{merge_break_points, normalize_log_weights, Merged};
use super::effect_contrasts::{augmented_overlap_contrast, overlap_contrast, z_score, Contrast};
use super::overlap_rule::{Overlap, OverlapRule};
use crate::peak_to_gene::expected_outcome::{ExpectedOutcome, OutcomeParams, Response};
use crate::peak_to_gene::peak_exposures::{Confounders, PeakExposures, Starts};
use crate::peak_to_gene::propensity_logistic::{
    crossfit_predict, crossfit_propensity, eta_unit, on_grid, FoldDesigns, LogitParams,
};
use anyhow::{ensure, Result};
use nalgebra::DVector;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::statistics::Statistics;

/// How one gene is fine-mapped.
#[derive(Debug, Clone)]
pub struct FineMapParams {
    /// Most effects selected, `L` (rounds run: at most `L + 1`).
    pub max_effects: usize,
    /// Credible-set level `rho`.
    pub coverage: f64,
    /// Which cells a contrast keeps.
    pub overlap: OverlapRule,
    /// How the expected outcome is fitted.
    pub outcome: OutcomeParams,
    /// Stopping cutoff on |z|; `None` = Bonferroni at level 0.05 over the
    /// gene's peaks. A genome-wide cutoff is
    /// `Some(bonferroni_cutoff(total_tests, level))`.
    pub cutoff: Option<f64>,
    /// ABF prior sd of an effect, as a fraction of `sd(Y)`.
    pub prior_sd_ratio: f64,
    /// Prior weight `pi0` that a round's effect is on none of the peaks:
    /// each round's `alpha` is shrunk by the evidence it leaves for none.
    pub null_weight: f64,
    /// A break point is tested only when at least this many cells are at or
    /// above it and as many below it (the run's `--min-arm-cells`, every
    /// method's one rule), and each arm keeps a cell in every training fold.
    pub min_arm_cells: usize,
    /// `eta` enters as a factor of at most this many levels (with more
    /// values, groups of about equal cells; see `FactorCoding::learn`).
    pub max_eta_levels: usize,
    /// A peak in a credible set gets its effect with an expected outcome per
    /// arm when its PIP is at least this: a fit per arm costs more than the
    /// rounds' shared one, and a wide credible set holds many peaks of
    /// little weight.
    pub arm_min_pip: f64,
    pub logit: LogitParams,
    /// At most this many backfitting sweeps after the forward rounds (at
    /// least 1; they stop early when no credible set changes), as fqtl-rs
    /// NATTO's.
    pub backfit_sweeps: usize,
}

impl Default for FineMapParams {
    fn default() -> Self {
        Self {
            max_effects: 10,
            coverage: 0.95,
            overlap: OverlapRule::default(),
            outcome: OutcomeParams::default(),
            cutoff: None,
            prior_sd_ratio: 0.2,
            null_weight: 0.9,
            min_arm_cells: crate::peak_to_gene::MIN_ARM_CELLS,
            max_eta_levels: 8,
            arm_min_pip: 0.1,
            logit: LogitParams::default(),
            backfit_sweeps: 5,
        }
    }
}

/// One gene's data on the cells.
pub struct GeneInput<'a> {
    /// Expression, one value per cell.
    pub y: &'a [f64],
    /// Its cis peaks, made by the [`Confounders`] it is fine-mapped with.
    pub peaks: &'a [&'a PeakExposures],
}

/// One break point's estimate in a round: NaN where it was dropped.
#[derive(Debug, Clone, Copy)]
pub struct BreakPointStats {
    pub theta: f64,
    pub se: f64,
    pub z: f64,
    /// Its ABF weight in the peak's merged effect.
    pub weight: f64,
    /// Effective cells of its thinner arm under the overlap weights,
    /// `(sum w)^2 / sum w^2` (NaN where no propensity was fitted).
    pub fewest_effective: f64,
    /// Share of cells outside the overlap, left out of the contrast.
    pub outside_overlap: f64,
    /// Share of all cells in round 1's overlap and outside this one (0 in
    /// round 1; NaN where no propensity was fitted).
    pub left_overlap: f64,
    /// The fewest cells in the overlap in an arm of a training fold.
    pub fewest_in_overlap: f64,
    /// Largest |standardized mean difference| of a confounder between the
    /// arms under the overlap weights: the balance they leave.
    pub smd: f64,
}

impl BreakPointStats {
    /// An arm had no cell in the overlap of a training fold: no contrast
    /// (false where no propensity was fitted, `fewest_in_overlap` NaN).
    #[must_use]
    pub fn set_aside(&self) -> bool {
        self.fewest_in_overlap == 0.0
    }
}

/// One round's estimates, per peak.
#[derive(Debug, Clone)]
pub struct RoundStats {
    /// ABF-merged effect of the break points and its se (under no effect,
    /// as `overlap_contrast` gives it).
    pub theta: Vec<f64>,
    pub se: Vec<f64>,
    /// `theta / se` (0 where the variance is degenerate); anti-conservative
    /// under the null with several break points.
    pub z: Vec<f64>,
    /// Joint Wald z of the break points, with the sign of `theta`: the
    /// test a round's effect must pass.
    pub z_wald: Vec<f64>,
    /// Each peak's log ABF ([`Merged::log_bf`]): what the selection weighs.
    pub log_bf: Vec<f64>,
    /// `[peak][break point]`.
    pub break_points: Vec<Vec<BreakPointStats>>,
    /// Tested (a break point with a usable variance, so a finite `log_bf`)
    /// and not in an earlier
    /// effect's credible set at the start of the round.
    pub selectable: Vec<bool>,
}

/// A gene's fine-mapping.
#[derive(Debug, Clone)]
pub struct FineMap {
    /// One entry per round run; the last is the one reported.
    pub history: Vec<RoundStats>,
    /// `alpha[l][j]`, one row per selected effect, the null's share taken
    /// out: a row sums to one less it, and its credible set covers
    /// `coverage` of the row over that sum.
    pub alpha: Vec<Vec<f64>>,
    /// Credible set of each effect (peak indices, by decreasing alpha).
    pub credible_sets: Vec<Vec<usize>>,
    pub pip: Vec<f64>,
    /// Per peak in a credible set with a PIP of at least `arm_min_pip`, its
    /// overlap-weighted effect in the reported round from an expected
    /// outcome per arm, and its sandwich (IJ) se, reported only: on a rarely
    /// open peak it ties to the estimate as the rounds' variance would not;
    /// NaN elsewhere.
    pub arm_theta: Vec<f64>,
    pub arm_se: Vec<f64>,
    pub cutoff: f64,
    /// Backfitting sweeps run (0 with fewer than two effects: nothing to
    /// redo).
    pub backfit_sweeps_run: usize,
    /// The last sweep changed no credible set (true with fewer than two
    /// effects); false when the sweeps ran out first.
    pub backfit_settled: bool,
}

impl FineMap {
    /// The reported round: every peak adjusted for every selected effect.
    #[must_use]
    pub fn last(&self) -> &RoundStats {
        self.history.last().expect("at least one round")
    }
}

/// The stopping cutoff on |z| of a Bonferroni correction at `level` over
/// `num_tests`: `qnorm(1 - level / (2 num_tests))`.
#[must_use]
pub fn bonferroni_cutoff(num_tests: usize, level: f64) -> f64 {
    Normal::standard().inverse_cdf(1.0 - level / (2.0 * num_tests.max(1) as f64))
}

/// Fine-map one gene's cis peaks, adjusted for the `confounders` its peaks
/// were made with.
pub fn fine_map_gene(
    input: &GeneInput,
    confounders: &Confounders,
    params: &FineMapParams,
) -> Result<FineMap> {
    validate(input, confounders, params)?;
    Ok(Ctx::new(input, confounders, params).run())
}

/// One selected effect, as it enters later propensity models: its
/// predicted effect on expression, in the units of the exposures' effect
/// sizes.
struct Prediction {
    /// Per peak: each usable break point `tau_kc` and its term
    /// `alpha_k w_kc theta_kc` (`w_kc` its ABF weight), so the peak's term
    /// in a cell of count `d` is the sum of those with `d >= tau_kc`.
    steps: Vec<Vec<(f64, f64)>>,
    /// The summed terms per cell.
    total: Vec<f64>,
    /// Per peak: leaving its own term out changes no value at the precision
    /// `eta` is coded at, so its designs are the full prediction's.
    vanishes: Vec<bool>,
    /// The precision `eta` is coded at: [`eta_unit`] of `total`, for every
    /// peak's `eta` too, so the rounding of `total - term` is no value.
    unit: f64,
}

impl Prediction {
    fn new(peaks: &[&PeakExposures], n: usize, alpha: &[f64], stats: &RoundStats) -> Self {
        let steps: Vec<Vec<(f64, f64)>> = peaks
            .iter()
            .zip(alpha)
            .zip(&stats.break_points)
            .map(|((peak, &a), bps)| {
                peak.break_points
                    .iter()
                    .zip(bps)
                    .map(|(&tau, b)| (tau, a * b.weight * b.theta))
                    .filter(|&(_, t)| t.is_finite() && t != 0.0)
                    .collect()
            })
            .collect();
        let mut total = vec![0.0; n];
        for (peak, st) in peaks.iter().zip(&steps) {
            if !st.is_empty() {
                for (i, d) in peak.counts.nonzeros() {
                    total[i] += term(st, d);
                }
            }
        }
        // only a peak's nonzero cells change when its term is left out; told
        // apart at the unit `eta` is coded at, the full prediction's
        let unit = eta_unit(total.iter().copied());
        let vanishes = peaks
            .iter()
            .zip(&steps)
            .map(|(peak, st)| {
                st.is_empty()
                    || peak.counts.nonzeros().all(|(i, d)| {
                        on_grid(total[i] - term(st, d), unit) == on_grid(total[i], unit)
                    })
            })
            .collect();
        Self {
            steps,
            total,
            vanishes,
            unit,
        }
    }

    /// `eta_j`: the prediction without peak `j`'s own term, which would reveal
    /// `D_j` and leave its exposures no overlap.
    fn without(&self, j: usize, peak: &PeakExposures) -> Vec<f64> {
        let mut eta = self.total.clone();
        for (i, d) in peak.counts.nonzeros() {
            eta[i] -= term(&self.steps[j], d);
        }
        eta
    }
}

/// A peak's predicted effect in a cell of count `d`: the terms of its break
/// points at or below `d`.
fn term(steps: &[(f64, f64)], d: f64) -> f64 {
    steps
        .iter()
        .filter(|&&(tau, _)| d >= tau)
        .map(|&(_, t)| t)
        .sum()
}

struct Effect {
    /// Per peak, with the null's share taken out.
    alpha: Vec<f64>,
    /// Per peak, given that there is an effect: `alpha` over its sum.
    alpha_given: Vec<f64>,
    /// Where the effect is given that there is one: `alpha_given` reaches
    /// the coverage on it.
    cs: Vec<usize>,
    pred: Prediction,
}

/// One break point's fit in a round: its contrast (`None` when dropped),
/// propensity coefficients (`None` when not fitted), and diagnostics.
struct BreakPointFit {
    contrast: Option<Contrast>,
    coef: Option<Vec<DVector<f64>>>,
    fewest_effective: f64,
    outside_overlap: f64,
    left_overlap: f64,
    fewest_in_overlap: f64,
    smd: f64,
}

/// Where a break point's propensity in a round comes from.
#[derive(Clone, Copy)]
enum Propensity<'d> {
    /// Round 1: the one the peak was made with.
    First,
    /// Fitted on these designs, started from these coefficients.
    Refit(&'d FoldDesigns, Option<&'d [DVector<f64>]>),
    /// Already fitted on these designs: these coefficients.
    Fitted(&'d FoldDesigns, &'d [DVector<f64>]),
}

/// One break point's exposure and cross-fitted propensity in a round, and
/// its overlap.
struct Exposure {
    a: Vec<bool>,
    e: Vec<f64>,
    coef: Vec<DVector<f64>>,
    overlap: Overlap,
}

/// One peak's fit in a round.
struct PeakFit {
    merged: Merged,
    break_points: Vec<BreakPointStats>,
}

/// Least variance [`outcome_and_variance`] gives a cell, as a share of the
/// mean squared residual: a fit's variance can dip to or below zero.
const MIN_VARIANCE_SHARE: f64 = 1e-2;

/// The shared expected outcome `m` of `y` (whose [`Response`] is
/// `response`) on `designs`, and `y`'s variance about it at each cell's
/// covariates: the expected outcome of the squared residual, kept at least
/// [`MIN_VARIANCE_SHARE`] of its mean. Both fits share the designs' pieces.
pub(super) fn outcome_and_variance(
    outcome: &ExpectedOutcome,
    designs: &FoldDesigns,
    y: &[f64],
    response: &Response,
) -> (Vec<f64>, Vec<f64>) {
    let fits = outcome.shared_fits(designs);
    let m = fits.predict(response);
    let r2: Vec<f64> = y.iter().zip(&m).map(|(y, m)| (y - m).powi(2)).collect();
    let floor = MIN_VARIANCE_SHARE * r2.iter().sum::<f64>() / r2.len().max(1) as f64;
    let v = fits
        .predict(&outcome.response(&r2))
        .into_iter()
        .map(|v| if v.is_finite() { v.max(floor) } else { floor })
        .collect();
    (m, v)
}

/// Each effect's precision of `eta` ([`Prediction::unit`]).
fn units_of(effects: &[&Effect]) -> Vec<f64> {
    effects.iter().map(|e| e.pred.unit).collect()
}

/// Everything a gene's rounds share.
struct Ctx<'a> {
    input: &'a GeneInput<'a>,
    params: &'a FineMapParams,
    /// The folds' `[1, W]` designs, whose dense blocks later designs share.
    base: &'a FoldDesigns,
    confounders: &'a Confounders,
    outcome: &'a ExpectedOutcome,
    /// Expression, with what every expected outcome of it shares.
    response: Response<'a>,
    /// The expected outcome on `[1, W]`: every peak's in round 1.
    m_base: Vec<f64>,
    /// Expression's variance about `m_base` at each cell's confounders,
    /// cross-fitted: the overlap contrast's variance under no effect in
    /// round 1. A later round fits its own, about its own `m` on its own
    /// covariates ([`Ctx::outcome_on`]).
    v_base: Vec<f64>,
    cutoff: f64,
    /// ABF prior variance.
    w0: f64,
}

impl<'a> Ctx<'a> {
    fn new(
        input: &'a GeneInput<'a>,
        confounders: &'a Confounders,
        params: &'a FineMapParams,
    ) -> Self {
        let p = input.peaks.len();
        let response = confounders.outcome.response(input.y);
        let (m_base, v_base) = outcome_and_variance(
            &confounders.outcome,
            &confounders.designs,
            input.y,
            &response,
        );
        Self {
            input,
            params,
            base: &confounders.designs,
            confounders,
            outcome: &confounders.outcome,
            response,
            m_base,
            v_base,
            cutoff: params.cutoff.unwrap_or_else(|| bonferroni_cutoff(p, 0.05)),
            w0: (params.prior_sd_ratio * input.y.population_std_dev()).powi(2),
        }
    }

    fn p(&self) -> usize {
        self.input.peaks.len()
    }

    /// Break point `c` of peak `j`: its exposure and its `propensity`.
    /// `None` when it has none (too few cells on a side).
    fn exposure(&self, j: usize, c: usize, propensity: Propensity) -> Option<Exposure> {
        let peak = self.input.peaks[j];
        let first = peak.first[c].as_ref()?;
        let a = peak.counts.exposure(peak.break_points[c]);
        let (e, coef) = match propensity {
            Propensity::First => (crossfit_predict(self.base, first), first.clone()),
            Propensity::Refit(designs, start) => {
                let fit = crossfit_propensity(&a, start, designs, &self.params.logit);
                (fit.e, fit.coef)
            }
            Propensity::Fitted(designs, coef) => (crossfit_predict(designs, coef), coef.to_vec()),
        };
        // round 1's propensity, the one the peak was made with: its overlap
        // is the one a later round's cells may leave
        // (only for a refit, the rounds' fits that report it)
        let round_one =
            matches!(propensity, Propensity::Refit(..)).then(|| crossfit_predict(self.base, first));
        let overlap =
            self.params
                .overlap
                .overlap(&a, &e, round_one.as_deref(), &self.base.folds().test);
        Some(Exposure {
            a,
            e,
            coef,
            overlap,
        })
    }

    /// The shared expected outcome of expression on `designs`, and
    /// expression's variance about it there: the round's own variance under
    /// no effect. Under strong nonlinear confounding (the acceptance grid's
    /// `null_peaks_stay_out_under_strong_confounding`) a null peak passed
    /// PIP 0.5 in 5 to 13 of 400 seeds with it (1.3-3.3%), against 4 to 11
    /// with the variance on `W` alone; an earlier 6%, measured before the
    /// ABF null weight, no longer holds. Three others were tried and must
    /// not be again:
    /// - on `W` alone, about round 1's `m`, in every round (before 0.8.31):
    ///   it misses where `eta` puts the overlap. A null peak open only where
    ///   a selected peak is open is tested on those cells, which can vary
    ///   tenfold more than the average; its mean z² was 3.7.
    /// - about round 1's `m`, on the round's covariates: it counts the
    ///   selected effects' shift as noise, and found a second causal peak
    ///   inside a selected one's open cells in 54 of 100 genes, not 94.
    /// - each cell's own squared residual (the plain IJ): with few exposed
    ///   cells expressing a mostly-zero gene, the estimate and its variance
    ///   move together and the null z skews negative; the BH FDP on the
    ///   simulated multiome rose to 0.45-0.67, from 0.10-0.15.
    fn outcome_on(&self, designs: &FoldDesigns) -> (Vec<f64>, Vec<f64>) {
        outcome_and_variance(self.outcome, designs, self.input.y, &self.response)
    }

    /// Peak `j`'s break points: their contrasts merged, and their propensity
    /// coefficients. On `designs`, with expected outcome `m` on them and
    /// expression's variance `v` about it, each fit started from `starts`;
    /// with no designs (round 1), the
    /// propensities the peak was made with.
    fn fit_peak(
        &self,
        j: usize,
        designs: Option<&FoldDesigns>,
        starts: Option<&Starts>,
        (m, v): (&[f64], &[f64]),
    ) -> (PeakFit, Starts) {
        let peak = self.input.peaks[j];
        let fitted: Vec<BreakPointFit> = (0..peak.break_points.len())
            .map(|c| {
                let propensity = match designs {
                    None => Propensity::First,
                    Some(d) => Propensity::Refit(d, starts.and_then(|s| s[c].as_deref())),
                };
                let Some(x) = self.exposure(j, c, propensity) else {
                    return BreakPointFit {
                        contrast: None,
                        coef: None,
                        fewest_effective: f64::NAN,
                        outside_overlap: f64::NAN,
                        left_overlap: f64::NAN,
                        fewest_in_overlap: f64::NAN,
                        smd: f64::NAN,
                    };
                };
                let o = &x.overlap;
                let contrast = (!o.set_aside())
                    .then(|| overlap_contrast(self.input.y, &x.a, &x.e, (m, v), &o.in_overlap));
                BreakPointFit {
                    contrast,
                    smd: self.confounders.imbalance(&x.a, &o.w),
                    fewest_effective: o.fewest_effective,
                    outside_overlap: o.outside_overlap,
                    left_overlap: o.left_overlap,
                    fewest_in_overlap: o.fewest_in_overlap as f64,
                    coef: Some(x.coef),
                }
            })
            .collect();
        let merged = merge_break_points(
            &fitted
                .iter()
                .map(|f| f.contrast.as_ref())
                .collect::<Vec<_>>(),
            self.w0,
        );
        let break_points = fitted
            .iter()
            .zip(&merged.weights)
            .map(|(f, &weight)| {
                let (theta, se, z) = match &f.contrast {
                    Some(c) => {
                        let v = c.ij_var();
                        (c.theta, v.sqrt(), z_score(c.theta, v))
                    }
                    None => (f64::NAN, f64::NAN, f64::NAN),
                };
                BreakPointStats {
                    theta,
                    se,
                    z,
                    weight,
                    fewest_effective: f.fewest_effective,
                    outside_overlap: f.outside_overlap,
                    left_overlap: f.left_overlap,
                    fewest_in_overlap: f.fewest_in_overlap,
                    smd: f.smd,
                }
            })
            .collect();
        let coefs = fitted.into_iter().map(|f| f.coef).collect();
        (
            PeakFit {
                merged,
                break_points,
            },
            coefs,
        )
    }

    /// Every peak with the given effects' predictions (own term left out) as
    /// extra propensity covariates, each fit started from `starts`; also the
    /// fits' coefficients. With no effects, nothing is refitted. The peaks
    /// whose own term vanishes at the coding's precision share the full
    /// predictions' designs, built once.
    fn round(&self, effects: &[&Effect], starts: &[Starts]) -> (RoundStats, Vec<Starts>) {
        let p = self.p();
        let vanishes = |j: usize| own_term_vanishes(effects, j);
        let full = (!effects.is_empty() && (0..p).any(vanishes)).then(|| {
            let designs = self.full_designs(effects);
            let outcome = self.outcome_on(&designs);
            (designs, outcome)
        });
        let (fits, coefs): (Vec<PeakFit>, Vec<Starts>) = (0..p)
            .into_par_iter()
            .map(|j| {
                if effects.is_empty() {
                    return self.fit_peak(j, None, None, (&self.m_base, &self.v_base));
                }
                let own;
                let (designs, (m, v)) = if vanishes(j) {
                    full.as_ref().expect("built when a term vanishes")
                } else {
                    let d = self.own_designs(j, effects);
                    let outcome = self.outcome_on(&d);
                    own = (d, outcome);
                    &own
                };
                self.fit_peak(j, Some(designs), Some(&starts[j]), (m, v))
            })
            .unzip();
        let mut selectable = vec![true; p];
        for e in effects {
            for &j in &e.cs {
                selectable[j] = false;
            }
        }
        (round_stats(fits, selectable), coefs)
    }

    /// The designs with every effect's full prediction as a factor.
    fn full_designs(&self, effects: &[&Effect]) -> FoldDesigns {
        let totals: Vec<&[f64]> = effects.iter().map(|e| e.pred.total.as_slice()).collect();
        self.base
            .with_etas(&totals, &units_of(effects), self.params.max_eta_levels)
    }

    /// The designs of peak `j`: every effect's prediction without its own
    /// term as a factor.
    fn own_designs(&self, j: usize, effects: &[&Effect]) -> FoldDesigns {
        let peak = self.input.peaks[j];
        let etas: Vec<Vec<f64>> = effects.iter().map(|e| e.pred.without(j, peak)).collect();
        let etas: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
        self.base
            .with_etas(&etas, &units_of(effects), self.params.max_eta_levels)
    }

    /// Peak `j`'s effect in the reported round (adjusted for `effects`, with
    /// the propensity coefficients `coefs` it fitted) with an expected
    /// outcome per arm: its break points' augmented overlap contrasts merged,
    /// `(theta, se)`.
    fn arm_effect(&self, j: usize, effects: &[&Effect], coefs: &Starts) -> (f64, f64) {
        let designs = (!effects.is_empty()).then(|| {
            if own_term_vanishes(effects, j) {
                self.full_designs(effects)
            } else {
                self.own_designs(j, effects)
            }
        });
        let contrasts: Vec<Option<Contrast>> = (0..self.input.peaks[j].break_points.len())
            .map(|c| {
                let propensity = match (&designs, coefs[c].as_deref()) {
                    (Some(d), Some(coef)) => Propensity::Fitted(d, coef),
                    _ => Propensity::First,
                };
                let x = self.exposure(j, c, propensity)?;
                if x.overlap.set_aside() {
                    return None;
                }
                let (mu1, mu0) = self.outcome.per_arm(
                    &self.response,
                    &x.a,
                    designs.as_ref().unwrap_or(self.base),
                );
                Some(augmented_overlap_contrast(
                    self.input.y,
                    &x.a,
                    &x.e,
                    (&mu1, &mu0),
                    &x.overlap.in_overlap,
                ))
            })
            .collect();
        let merged = merge_break_points(
            &contrasts.iter().map(Option::as_ref).collect::<Vec<_>>(),
            self.w0,
        );
        if merged.var.is_finite() {
            (merged.theta, merged.var.sqrt())
        } else {
            (f64::NAN, f64::NAN)
        }
    }

    /// The round's effect, the one place that decides whether a round adds
    /// one: `None` when its credible set holds no selectable peak whose |z|
    /// passed the cutoff (none passed, or the ABF puts the effect where the
    /// test found none).
    fn select(&self, stats: &RoundStats) -> Option<Effect> {
        let alpha = abf_alpha_with_null(&stats.log_bf, &stats.selectable, self.params.null_weight);
        // where the effect is, given that there is one
        let with_effect: f64 = alpha.iter().sum();
        let alpha_given: Vec<f64> = alpha.iter().map(|a| a / with_effect).collect();
        let cs = credible_set(&alpha_given, self.params.coverage);
        if !cs.iter().any(|&j| stats.z_wald[j].abs() >= self.cutoff) {
            return None;
        }
        let pred = Prediction::new(self.input.peaks, self.input.y.len(), &alpha, stats);
        Some(Effect {
            alpha,
            alpha_given,
            cs,
            pred,
        })
    }

    fn run(&self) -> FineMap {
        let p = self.p();
        // round 1, on [1, W]: the peaks' own propensities, whose
        // coefficients start every later fit of the same break point
        let (first, first_starts) = self.round(&[], &[]);
        let mut history = vec![first];
        let mut effects: Vec<Effect> = Vec::new();

        // forward rounds: each adds one factor to the previous round's
        // designs, so the previous round's coefficients are the start
        let mut starts = first_starts.clone();
        while effects.len() < self.params.max_effects {
            let Some(eff) = self.select(history.last().expect("a round")) else {
                break;
            };
            effects.push(eff);
            let refs: Vec<&Effect> = effects.iter().collect();
            let (stats, next) = self.round(&refs, &starts);
            history.push(stats);
            starts = next;
        }

        // backfitting: each effect redone with the others held fixed (a
        // lone effect's others are none: its round is round 1, which selected
        // it, so there is nothing to redo)
        let mut sweeps_run = 0;
        let mut settled = effects.len() < 2;
        if !settled {
            // the last backfitting round's designs are the reported round's
            // without its last effect (or all of them, that effect dropped):
            // its coefficients start the reported round, as the forward
            // rounds start each other
            let mut last_coefs = first_starts.clone();
            for sweep in 1..=self.params.backfit_sweeps {
                sweeps_run = sweep;
                let mut changed = false;
                let mut r = 0;
                while r < effects.len() {
                    let others: Vec<&Effect> = effects
                        .iter()
                        .enumerate()
                        .filter(|&(l, _)| l != r)
                        .map(|(_, e)| e)
                        .collect();
                    let (stats, coefs) = self.round(&others, &first_starts);
                    last_coefs = coefs;
                    let Some(eff) = self.select(&stats) else {
                        effects.remove(r);
                        history.push(stats);
                        changed = true;
                        continue;
                    };
                    changed |= sorted(&eff.cs) != sorted(&effects[r].cs);
                    effects[r] = eff;
                    history.push(stats);
                    r += 1;
                }
                if !changed {
                    settled = true;
                    break;
                }
            }
            // the reported round: every peak adjusted for every effect
            let refs: Vec<&Effect> = effects.iter().collect();
            let (stats, coefs) = self.round(&refs, &last_coefs);
            history.push(stats);
            starts = coefs;
        }

        // the selected peaks' effects with an expected outcome per arm, in
        // the reported round, on the propensities it fitted; chosen by the
        // PIP given the effects, as the credible sets are: the null's share
        // is no reason to skip the check
        let given: Vec<&[f64]> = effects.iter().map(|e| e.alpha_given.as_slice()).collect();
        let pip_given = pip(&given, p);
        let alpha: Vec<&[f64]> = effects.iter().map(|e| e.alpha.as_slice()).collect();
        let pip = pip(&alpha, p);
        let in_cs = |j: &usize| effects.iter().any(|e| e.cs.contains(j));
        let selected: Vec<usize> = (0..p)
            .filter(|j| pip_given[*j] >= self.params.arm_min_pip && in_cs(j))
            .collect();
        let refs: Vec<&Effect> = effects.iter().collect();
        let (mut arm_theta, mut arm_se) = (vec![f64::NAN; p], vec![f64::NAN; p]);
        let arm: Vec<(f64, f64)> = selected
            .par_iter()
            .map(|&j| self.arm_effect(j, &refs, &starts[j]))
            .collect();
        for (&j, (t, s)) in selected.iter().zip(arm) {
            arm_theta[j] = t;
            arm_se[j] = s;
        }

        let (alpha, credible_sets): (Vec<Vec<f64>>, Vec<Vec<usize>>) =
            effects.into_iter().map(|e| (e.alpha, e.cs)).unzip();
        FineMap {
            history,
            pip,
            arm_theta,
            arm_se,
            alpha,
            credible_sets,
            cutoff: self.cutoff,
            backfit_sweeps_run: sweeps_run,
            backfit_settled: settled,
        }
    }
}

/// Whether every effect's term of peak `j` vanishes at the coding's
/// precision: its designs are then the full predictions'.
fn own_term_vanishes(effects: &[&Effect], j: usize) -> bool {
    effects.iter().all(|e| e.pred.vanishes[j])
}

/// A round's `alpha`: each selectable peak's ABF (`log_bf`) with prior
/// `(1 - pi0) / p` over the `p` selectable peaks, beside `pi0` for no
/// effect on any (ABF 1); zero elsewhere. The peaks' `alpha` sum to one
/// less the null's share.
fn abf_alpha_with_null(log_bf: &[f64], selectable: &[bool], null_weight: f64) -> Vec<f64> {
    let p = selectable.iter().filter(|&&s| s).count();
    let prior = ((1.0 - null_weight) / p as f64).ln();
    let mut lw: Vec<f64> = log_bf
        .iter()
        .zip(selectable)
        .map(|(&l, &s)| if s { prior + l } else { f64::NEG_INFINITY })
        .collect();
    lw.push(null_weight.ln());
    let mut w = normalize_log_weights(&lw).unwrap_or_else(|| vec![0.0; lw.len()]);
    w.pop();
    w
}

/// The smallest set of peaks whose `alpha` sum to at least `coverage`, by
/// decreasing `alpha`.
fn credible_set(alpha: &[f64], coverage: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..alpha.len()).filter(|&j| alpha[j] > 0.0).collect();
    order.sort_by(|&a, &b| alpha[b].total_cmp(&alpha[a]));
    let mut cum = 0.0;
    let mut cs = Vec::new();
    for j in order {
        cs.push(j);
        cum += alpha[j];
        if cum >= coverage {
            break;
        }
    }
    cs
}

/// `PIP_j = 1 - prod_l (1 - alpha_lj)`.
fn pip(alpha: &[&[f64]], p: usize) -> Vec<f64> {
    (0..p)
        .map(|j| {
            let log_excl: f64 = alpha.iter().map(|a| (1.0 - a[j]).max(1e-15).ln()).sum();
            1.0 - log_excl.exp()
        })
        .collect()
}

fn sorted(v: &[usize]) -> Vec<usize> {
    let mut s = v.to_vec();
    s.sort_unstable();
    s
}

/// A round's estimates; a peak with no break point tested is not
/// selectable, so it takes no share of an effect.
fn round_stats(fits: Vec<PeakFit>, mut selectable: Vec<bool>) -> RoundStats {
    for (s, f) in selectable.iter_mut().zip(&fits) {
        *s &= f.merged.var.is_finite() && f.merged.log_bf.is_finite();
    }
    let theta = fits.iter().map(|f| f.merged.theta).collect();
    let se = fits.iter().map(|f| f.merged.var.sqrt()).collect();
    let z = fits
        .iter()
        .map(|f| z_score(f.merged.theta, f.merged.var))
        .collect();
    let z_wald = fits.iter().map(|f| f.merged.z_wald).collect();
    let log_bf = fits.iter().map(|f| f.merged.log_bf).collect();
    RoundStats {
        theta,
        se,
        z,
        z_wald,
        log_bf,
        break_points: fits.into_iter().map(|f| f.break_points).collect(),
        selectable,
    }
}

fn validate(input: &GeneInput, confounders: &Confounders, params: &FineMapParams) -> Result<()> {
    let n = confounders.len();
    ensure!(
        input.y.len() == n,
        "expression has {} cells, the confounders {n}",
        input.y.len()
    );
    ensure!(!input.peaks.is_empty(), "no peaks");
    ensure!(
        input.peaks.iter().all(|p| p.made_by == confounders.id),
        "a peak was made under other confounders"
    );
    ensure!(
        input.y.iter().all(|v| v.is_finite()),
        "expression has non-finite values"
    );
    ensure!(input.y.population_std_dev() > 0.0, "expression is constant");
    params.overlap.validate()?;
    ensure!(
        params.backfit_sweeps >= 1,
        "backfitting is part of the fine-mapping: at least 1 sweep"
    );
    ensure!(
        params.coverage > 0.0 && params.coverage < 1.0,
        "coverage must be in (0, 1)"
    );
    ensure!(
        params.cutoff.is_none_or(|c| c > 0.0),
        "cutoff must be positive"
    );
    ensure!(
        params.prior_sd_ratio > 0.0,
        "prior_sd_ratio must be positive"
    );
    ensure!(
        (0.0..1.0).contains(&params.null_weight),
        "null_weight must be in [0, 1)"
    );
    ensure!(
        params.max_eta_levels >= 2,
        "max_eta_levels must be at least 2"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
