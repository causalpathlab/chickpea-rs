//! Causal fine-mapping of one gene's cis peaks, round by round.
//!
//! Each peak's accessibility `D_j` is cut into binary exposures at its break
//! points (`A_jc = 1[D_j >= tau_jc]`). Each exposure's effect on expression is
//! an overlap-weighted contrast (`overlap_contrast`) with its own
//! cross-fitted logistic propensity on the confounders `W` and the expected
//! outcome on the same covariates, over the cells whose propensity is in
//! `[trim, 1 - trim]` (a break point with fewer than `min_kept` such cells
//! in an arm of some training fold is set aside; asked to, so is one that a
//! later round's propensity trims more than `max_newly_trimmed` of the
//! cells that round 1's kept, as fqtl-rs NATTO's `max_trimmed`, but by
//! default it is only reported, since the overlap weights already give
//! cells near the trim little weight). The rounds use one
//! expected outcome for both arms, `m = E[Y | W, eta]`: under no effect it
//! is each arm's, so a poor propensity does not inflate the null z. The
//! contrast's variance is the one under no effect, from expression's
//! cross-fitted variance about `m` on `[1, W]`. A peak's exposures are
//! merged by ABF weights and tested jointly by a Wald z. The peaks in a
//! credible set with a PIP of at least `arm_min_pip` also get, as a check
//! on the propensity, the same overlap-weighted effect from an expected
//! outcome per arm (`augmented_overlap_contrast`), in the reported round;
//! the reported effect is the one the rounds select on. A single-effect softmax
//! over the peaks' z selects one effect per round, and the selection enters
//! the other peaks' propensity models and expected outcome, as the
//! confounder `eta_j = sum_{k != j} alpha_k theta_k D_k` (a factor of at
//! most `max_eta_levels` levels). Expression is never residualized. Peaks
//! in a credible set are not selected again; rounds stop
//! when no selectable peak's |z| reaches the cutoff, and the last round's
//! estimates, adjusted for every selected effect, are the ones reported.
//!
//! Round 1 refits nothing: each peak's propensities on `[1, W]` are fitted
//! once per [`PeakExposures`] ([`Confounders::peak`]) and shared by every
//! gene given it (a run's block of genes in cis of the peak). Only a
//! gene with a selection refits, with `eta`. Accessibility stays sparse.
//!
//! This is fqtl-rs NATTO's algorithm (there for 0/1/2 dosages and two cuts),
//! for any break points.

use super::break_point_merge::{merge_break_points, normalize_log_weights, Merged};
use super::effect_contrasts::{
    augmented_overlap_contrast, overlap, overlap_contrast, overlap_weights, z_score, Contrast,
};
use crate::peak_to_gene::expected_outcome::{ExpectedOutcome, OutcomeParams, Response};
use crate::peak_to_gene::peak_exposures::{Confounders, PeakExposures, Starts};
use crate::peak_to_gene::propensity_logistic::{
    crossfit_predict, crossfit_propensity, round6, FoldDesigns, LogitParams,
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
    /// Cells with a propensity outside `[trim, 1 - trim]` are left out.
    pub trim: f64,
    /// A break point with fewer kept cells than this in an arm of some
    /// training fold is set aside: too little overlap to speak for.
    pub min_kept: usize,
    /// In a later round, a break point is set aside when its propensity
    /// trims more than this fraction of the cells that its round-1
    /// propensity (on `W` alone) kept: those come from `eta`, as for a
    /// proxy of a selected peak, whose overlap is then too small to stand
    /// for the cells. Trimming `W` alone causes never sets one aside. At 1
    /// (the default) none is: the share is only reported.
    pub max_newly_trimmed: f64,
    /// How the expected outcome is fitted.
    pub outcome: OutcomeParams,
    /// Stopping cutoff on |z|; `None` = Bonferroni at level 0.05 over the
    /// gene's peaks. A genome-wide cutoff is
    /// `Some(bonferroni_cutoff(total_tests, level))`.
    pub cutoff: Option<f64>,
    /// ABF prior sd of an effect, as a fraction of `sd(Y)`.
    pub prior_sd_ratio: f64,
    /// A break point is dropped if either arm has fewer cells in some
    /// training fold.
    pub min_arm: usize,
    /// A break point is dropped if either arm has fewer effective cells
    /// under the overlap weights: too little overlap.
    pub min_ess: f64,
    /// `eta` enters as a factor of at most this many levels (else quantile
    /// bins).
    pub max_eta_levels: usize,
    /// A peak in a credible set gets its effect with an expected outcome per
    /// arm when its PIP is at least this: a fit per arm costs more than the
    /// rounds' shared one, and a wide credible set holds many peaks of
    /// little weight.
    pub arm_min_pip: f64,
    pub logit: LogitParams,
    /// Backfitting sweeps after the forward rounds (0 = off).
    pub backfit_sweeps: usize,
}

impl Default for FineMapParams {
    fn default() -> Self {
        Self {
            max_effects: 10,
            coverage: 0.95,
            trim: 0.01,
            min_kept: 50,
            max_newly_trimmed: 1.0,
            outcome: OutcomeParams::default(),
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            min_ess: 20.0,
            max_eta_levels: 8,
            arm_min_pip: 0.1,
            logit: LogitParams::default(),
            backfit_sweeps: 0,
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
    pub ess: f64,
    /// Fraction of cells left out for a propensity outside the overlap.
    pub trimmed: f64,
    /// Fraction of cells left out that round 1 kept (0 in round 1; NaN
    /// where no propensity was fitted).
    pub newly_trimmed: f64,
    /// The fewest kept cells in an arm of a training fold.
    pub kept: f64,
    /// Largest |standardized mean difference| of a confounder between the
    /// arms under the overlap weights: the balance they leave.
    pub smd: f64,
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
    /// selection z.
    pub z_wald: Vec<f64>,
    /// `[peak][break point]`.
    pub break_points: Vec<Vec<BreakPointStats>>,
    /// Tested (a break point with a usable variance) and not in an earlier
    /// effect's credible set at the start of the round.
    pub selectable: Vec<bool>,
}

/// A gene's fine-mapping.
#[derive(Debug, Clone)]
pub struct FineMap {
    /// One entry per round run; the last is the one reported.
    pub history: Vec<RoundStats>,
    /// `alpha[l][j]`, one row per selected effect.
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
    pub backfit_sweeps_run: usize,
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

/// One selected effect, as it enters later propensity models.
struct Prediction {
    /// `alpha_k theta_k` per peak.
    coef: Vec<f64>,
    /// `sum_k coef_k D_k` per cell.
    total: Vec<f64>,
    /// Per peak: leaving its own term out changes no value at the precision
    /// `eta` is coded at, so its designs are the full prediction's.
    vanishes: Vec<bool>,
}

impl Prediction {
    fn new(peaks: &[&PeakExposures], n: usize, alpha: &[f64], theta: &[f64]) -> Self {
        let coef: Vec<f64> = alpha.iter().zip(theta).map(|(a, t)| a * t).collect();
        let mut total = vec![0.0; n];
        for (peak, &b) in peaks.iter().zip(&coef) {
            if b != 0.0 {
                for (i, d) in peak.counts.nonzeros() {
                    total[i] += b * d;
                }
            }
        }
        // only a peak's nonzero cells change when its term is left out
        let vanishes = peaks
            .iter()
            .zip(&coef)
            .map(|(peak, &b)| {
                b == 0.0
                    || peak
                        .counts
                        .nonzeros()
                        .all(|(i, d)| round6(total[i] - b * d) == round6(total[i]))
            })
            .collect();
        Self {
            coef,
            total,
            vanishes,
        }
    }

    /// `eta_j`: the prediction without peak `j`'s own term, which would reveal
    /// `D_j` and leave its exposures no overlap.
    fn without(&self, j: usize, peak: &PeakExposures) -> Vec<f64> {
        let mut eta = self.total.clone();
        for (i, d) in peak.counts.nonzeros() {
            eta[i] -= self.coef[j] * d;
        }
        eta
    }
}

struct Effect {
    alpha: Vec<f64>,
    cs: Vec<usize>,
    pred: Prediction,
}

/// One break point's fit in a round: its contrast (`None` when dropped),
/// propensity coefficients (`None` when not fitted), and diagnostics.
struct BreakPointFit {
    contrast: Option<Contrast>,
    coef: Option<Vec<DVector<f64>>>,
    /// In round 1, the cells its propensity trims: later rounds' baseline.
    trimmed_cells: Option<TrimmedCells>,
    ess: f64,
    trimmed: f64,
    newly_trimmed: f64,
    kept: f64,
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

/// One break point's exposure and cross-fitted propensity in a round, the
/// cells it keeps, and its diagnostics.
struct Exposure {
    a: Vec<bool>,
    e: Vec<f64>,
    keep: Vec<bool>,
    /// Each cell's overlap weight ([`overlap_weights`]).
    w: Vec<f64>,
    coef: Vec<DVector<f64>>,
    ess: f64,
    trimmed: f64,
    /// Fraction of cells trimmed that round 1 kept (0 with no baseline).
    newly_trimmed: f64,
    /// The fewest kept cells in an arm of a training fold.
    kept: usize,
}

/// The cells a break point's propensity trims, one bit per cell.
#[derive(Debug, Clone)]
struct TrimmedCells(Vec<u64>);

impl TrimmedCells {
    /// The cells `keep` leaves out.
    fn of(keep: &[bool]) -> Self {
        let mut bits = vec![0u64; keep.len().div_ceil(64)];
        for (i, _) in keep.iter().enumerate().filter(|(_, &k)| !k) {
            bits[i / 64] |= 1 << (i % 64);
        }
        Self(bits)
    }

    fn contains(&self, i: usize) -> bool {
        self.0.get(i / 64).is_some_and(|b| b >> (i % 64) & 1 == 1)
    }
}

/// Per peak, per break point: the cells round 1's propensity trims (`None`
/// where it fitted none), the baseline of
/// [`FineMapParams::max_newly_trimmed`].
type TrimmedBaseline = Vec<PeakTrimmed>;

/// One peak's round-1 trimmed cells, per break point (`None`: not fitted).
type PeakTrimmed = Vec<Option<TrimmedCells>>;

/// The fraction of cells `keep` leaves out that `baseline` does not
/// (`None`: no baseline, so none).
fn newly_trimmed_fraction(keep: &[bool], baseline: Option<&TrimmedCells>) -> f64 {
    let Some(base) = baseline else {
        return 0.0;
    };
    let newly = (0..keep.len())
        .filter(|&i| !keep[i] && !base.contains(i))
        .count();
    newly as f64 / keep.len().max(1) as f64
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
    /// cross-fitted: the overlap contrast's variance under no effect, in
    /// every round. A later round's residuals are no larger, so this errs
    /// conservative; the variance about each round's own `m` let a null
    /// peak confounded with a selected one through a nonlinear propensity
    /// pass the cutoff in 6% of genes, not 3.5% (the acceptance grid's
    /// `null_peaks_stay_out_under_strong_confounding`), and gained no
    /// recall on the simulated multiome.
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

    /// Break point `c` of peak `j`: its exposure and its `propensity`, its
    /// trimming set against round 1's `baseline` (`None`: none, as in
    /// round 1). `None` when it has none (too few cells on a side).
    fn exposure(
        &self,
        j: usize,
        c: usize,
        propensity: Propensity,
        baseline: Option<&TrimmedCells>,
    ) -> Option<Exposure> {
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
        let (keep, trimmed) = overlap(&e, self.params.trim);
        let newly_trimmed = newly_trimmed_fraction(&keep, baseline);
        let w = overlap_weights(&a, &e, &keep);
        let ess = arm_ess(&a, &w);
        let kept = fewest_kept(&a, &keep, &self.base.folds().test);
        Some(Exposure {
            a,
            e,
            keep,
            w,
            coef,
            ess,
            trimmed,
            newly_trimmed,
            kept,
        })
    }

    /// Whether an exposure's contrast is estimated: enough kept cells, and
    /// enough effective cells, on each side, and no more than
    /// `max_newly_trimmed` of the cells trimmed that round 1 kept.
    fn estimable(&self, x: &Exposure) -> bool {
        x.kept >= self.params.min_kept
            && x.ess >= self.params.min_ess
            && x.newly_trimmed <= self.params.max_newly_trimmed
    }

    /// The shared expected outcome of expression on `designs`.
    fn outcome_on(&self, designs: &FoldDesigns) -> Vec<f64> {
        self.outcome.shared_fits(designs).predict(&self.response)
    }

    /// Peak `j`'s break points: their contrasts merged, their propensity
    /// coefficients, and in round 1 the cells each trims. On `designs`,
    /// with expected outcome `m` on them, each fit started from `starts`
    /// and its trimming set against round 1's `baseline`; with no designs
    /// (round 1), the propensities the peak was made with.
    fn fit_peak(
        &self,
        j: usize,
        designs: Option<(&FoldDesigns, &Starts, &[Option<TrimmedCells>])>,
        m: &[f64],
    ) -> (PeakFit, Starts, PeakTrimmed) {
        let peak = self.input.peaks[j];
        let fitted: Vec<BreakPointFit> = (0..peak.break_points.len())
            .map(|c| {
                let (propensity, baseline) = match designs {
                    None => (Propensity::First, None),
                    Some((d, starts, baseline)) => (
                        Propensity::Refit(d, starts[c].as_deref()),
                        baseline[c].as_ref(),
                    ),
                };
                let Some(x) = self.exposure(j, c, propensity, baseline) else {
                    return BreakPointFit {
                        contrast: None,
                        coef: None,
                        trimmed_cells: None,
                        ess: f64::NAN,
                        trimmed: f64::NAN,
                        newly_trimmed: f64::NAN,
                        kept: f64::NAN,
                        smd: f64::NAN,
                    };
                };
                let contrast = self.estimable(&x).then(|| {
                    overlap_contrast(self.input.y, &x.a, &x.e, (m, &self.v_base), &x.keep)
                });
                BreakPointFit {
                    contrast,
                    smd: self.confounders.imbalance(&x.a, &x.w),
                    trimmed_cells: designs.is_none().then(|| TrimmedCells::of(&x.keep)),
                    coef: Some(x.coef),
                    ess: x.ess,
                    trimmed: x.trimmed,
                    newly_trimmed: x.newly_trimmed,
                    kept: x.kept as f64,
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
                    ess: f.ess,
                    trimmed: f.trimmed,
                    newly_trimmed: f.newly_trimmed,
                    kept: f.kept,
                    smd: f.smd,
                }
            })
            .collect();
        let (coefs, trimmed) = fitted
            .into_iter()
            .map(|f| (f.coef, f.trimmed_cells))
            .unzip();
        (
            PeakFit {
                merged,
                break_points,
            },
            coefs,
            trimmed,
        )
    }

    /// Every peak with the given effects' predictions (own term left out) as
    /// extra propensity covariates, each fit started from `starts` and its
    /// trimming set against round 1's `baseline`; also the fits'
    /// coefficients, and with no effects (round 1, refitting nothing) the
    /// cells each break point trims. The peaks whose own term vanishes at
    /// the coding's precision share the full predictions' designs, built
    /// once.
    fn round(
        &self,
        effects: &[&Effect],
        starts: &[Starts],
        baseline: &TrimmedBaseline,
    ) -> (RoundStats, Vec<Starts>, TrimmedBaseline) {
        let p = self.p();
        let vanishes = |j: usize| own_term_vanishes(effects, j);
        let full = (!effects.is_empty() && (0..p).any(vanishes)).then(|| {
            let designs = self.full_designs(effects);
            let m = self.outcome_on(&designs);
            (designs, m)
        });
        let (fits, rest): (Vec<PeakFit>, Vec<(Starts, PeakTrimmed)>) = (0..p)
            .into_par_iter()
            .map(|j| {
                if effects.is_empty() {
                    let (fit, coefs, trimmed) = self.fit_peak(j, None, &self.m_base);
                    return (fit, (coefs, trimmed));
                }
                let own;
                let (designs, m) = if vanishes(j) {
                    full.as_ref().expect("built when a term vanishes")
                } else {
                    let d = self.own_designs(j, effects);
                    let m = self.outcome_on(&d);
                    own = (d, m);
                    &own
                };
                let (fit, coefs, trimmed) =
                    self.fit_peak(j, Some((designs, &starts[j], &baseline[j])), m);
                (fit, (coefs, trimmed))
            })
            .unzip();
        let (coefs, trimmed): (Vec<Starts>, TrimmedBaseline) = rest.into_iter().unzip();
        let mut selectable = vec![true; p];
        for e in effects {
            for &j in &e.cs {
                selectable[j] = false;
            }
        }
        (round_stats(fits, selectable), coefs, trimmed)
    }

    /// The designs with every effect's full prediction as a factor.
    fn full_designs(&self, effects: &[&Effect]) -> FoldDesigns {
        let totals: Vec<&[f64]> = effects.iter().map(|e| e.pred.total.as_slice()).collect();
        self.base.with_etas(&totals, self.params.max_eta_levels)
    }

    /// The designs of peak `j`: every effect's prediction without its own
    /// term as a factor.
    fn own_designs(&self, j: usize, effects: &[&Effect]) -> FoldDesigns {
        let peak = self.input.peaks[j];
        let etas: Vec<Vec<f64>> = effects.iter().map(|e| e.pred.without(j, peak)).collect();
        let etas: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
        self.base.with_etas(&etas, self.params.max_eta_levels)
    }

    /// Peak `j`'s effect in the reported round (adjusted for `effects`, with
    /// the propensity coefficients `coefs` it fitted) with an expected
    /// outcome per arm: its break points' augmented overlap contrasts merged,
    /// `(theta, se)`.
    fn arm_effect(
        &self,
        j: usize,
        effects: &[&Effect],
        coefs: &Starts,
        baseline: &[Option<TrimmedCells>],
    ) -> (f64, f64) {
        let designs = (!effects.is_empty()).then(|| {
            if own_term_vanishes(effects, j) {
                self.full_designs(effects)
            } else {
                self.own_designs(j, effects)
            }
        });
        let contrasts: Vec<Option<Contrast>> = (0..self.input.peaks[j].break_points.len())
            .map(|c| {
                let (propensity, baseline) = match (&designs, coefs[c].as_deref()) {
                    (Some(d), Some(coef)) => (Propensity::Fitted(d, coef), baseline[c].as_ref()),
                    _ => (Propensity::First, None),
                };
                let x = self.exposure(j, c, propensity, baseline)?;
                if !self.estimable(&x) {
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
                    &x.keep,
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

    /// Single-effect selection from a round's Wald z.
    fn select(&self, stats: &RoundStats) -> Effect {
        let alpha = softmax_alpha(&stats.z_wald, &stats.selectable);
        let cs = credible_set(&alpha, self.params.coverage);
        let pred = Prediction::new(self.input.peaks, self.input.y.len(), &alpha, &stats.theta);
        Effect { alpha, cs, pred }
    }

    fn run(&self) -> FineMap {
        let p = self.p();
        // round 1, on [1, W]: the peaks' own propensities, whose
        // coefficients start every later fit of the same break point
        let (first, first_starts, baseline) = self.round(&[], &[], &Vec::new());
        let mut history = vec![first];
        let mut effects: Vec<Effect> = Vec::new();

        // forward rounds: each adds one factor to the previous round's
        // designs, so the previous round's coefficients are the start
        let mut starts = first_starts.clone();
        while effects.len() < self.params.max_effects
            && max_selectable_z(history.last().expect("a round")) >= self.cutoff
        {
            effects.push(self.select(history.last().expect("a round")));
            let refs: Vec<&Effect> = effects.iter().collect();
            let (stats, next, _) = self.round(&refs, &starts, &baseline);
            history.push(stats);
            starts = next;
        }

        // backfitting: each effect redone with the others held fixed
        let mut sweeps_run = 0;
        if self.params.backfit_sweeps > 0 && !effects.is_empty() {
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
                    let (stats, _, _) = self.round(&others, &first_starts, &baseline);
                    if max_selectable_z(&stats) < self.cutoff {
                        effects.remove(r);
                        history.push(stats);
                        changed = true;
                        continue;
                    }
                    let eff = self.select(&stats);
                    changed |= sorted(&eff.cs) != sorted(&effects[r].cs);
                    effects[r] = eff;
                    history.push(stats);
                    r += 1;
                }
                if !changed {
                    break;
                }
            }
            // the reported round: every peak adjusted for every effect
            let refs: Vec<&Effect> = effects.iter().collect();
            let (stats, coefs, _) = self.round(&refs, &first_starts, &baseline);
            history.push(stats);
            starts = coefs;
        }

        // the selected peaks' effects with an expected outcome per arm, in
        // the reported round, on the propensities it fitted
        let alpha: Vec<&[f64]> = effects.iter().map(|e| e.alpha.as_slice()).collect();
        let pip = pip(&alpha, p);
        let in_cs = |j: &usize| effects.iter().any(|e| e.cs.contains(j));
        let selected: Vec<usize> = (0..p)
            .filter(|j| pip[*j] >= self.params.arm_min_pip && in_cs(j))
            .collect();
        let refs: Vec<&Effect> = effects.iter().collect();
        let (mut arm_theta, mut arm_se) = (vec![f64::NAN; p], vec![f64::NAN; p]);
        let arm: Vec<(f64, f64)> = selected
            .par_iter()
            .map(|&j| self.arm_effect(j, &refs, &starts[j], &baseline[j]))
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
        }
    }
}

/// The effective cells of the thinner arm of exposure `a` under the cells'
/// weights `w` (0 leaves a cell out): `(sum w)^2 / sum w^2` per arm.
fn arm_ess(a: &[bool], w: &[f64]) -> f64 {
    let mut s = [[0.0; 2]; 2];
    for (&ai, &w) in a.iter().zip(w) {
        let arm = &mut s[usize::from(ai)];
        arm[0] += w;
        arm[1] += w * w;
    }
    s.iter()
        .map(|[sw, sw2]| if *sw2 > 0.0 { sw * sw / sw2 } else { 0.0 })
        .fold(f64::INFINITY, f64::min)
}

/// Whether every effect's term of peak `j` vanishes at the coding's
/// precision: its designs are then the full predictions'.
fn own_term_vanishes(effects: &[&Effect], j: usize) -> bool {
    effects.iter().all(|e| e.pred.vanishes[j])
}

/// The fewest kept cells (`keep`) in an arm of exposure `a` over the
/// training folds: all cells less each fold's `test` cells.
pub(super) fn fewest_kept(a: &[bool], keep: &[bool], test: &[Vec<usize>]) -> usize {
    let count = |cells: &mut dyn Iterator<Item = usize>| {
        let mut n = [0usize; 2];
        cells
            .filter(|&i| keep[i])
            .for_each(|i| n[usize::from(a[i])] += 1);
        n
    };
    let total = count(&mut (0..a.len()));
    test.iter()
        .map(|t| {
            let held = count(&mut t.iter().copied());
            (total[0] - held[0]).min(total[1] - held[1])
        })
        .min()
        .unwrap_or(0)
}

/// `alpha_j ∝ exp(z_j^2 / 2)` over the selectable peaks (the uniform prior
/// cancels), zero elsewhere.
fn softmax_alpha(z: &[f64], selectable: &[bool]) -> Vec<f64> {
    let lw: Vec<f64> = z
        .iter()
        .zip(selectable)
        .map(|(&z, &s)| if s { 0.5 * z * z } else { f64::NEG_INFINITY })
        .collect();
    normalize_log_weights(&lw).unwrap_or_else(|| vec![0.0; z.len()])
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

/// Largest |z| among the selectable peaks (0 if none).
fn max_selectable_z(stats: &RoundStats) -> f64 {
    stats
        .z_wald
        .iter()
        .zip(&stats.selectable)
        .filter(|(_, &s)| s)
        .map(|(z, _)| z.abs())
        .fold(0.0, f64::max)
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
        *s &= f.merged.var.is_finite();
    }
    let theta = fits.iter().map(|f| f.merged.theta).collect();
    let se = fits.iter().map(|f| f.merged.var.sqrt()).collect();
    let z = fits
        .iter()
        .map(|f| z_score(f.merged.theta, f.merged.var))
        .collect();
    let z_wald = fits.iter().map(|f| f.merged.z_wald).collect();
    RoundStats {
        theta,
        se,
        z,
        z_wald,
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
    ensure!(
        params.trim > 0.0 && params.trim < 0.5,
        "trim must be in (0, 0.5)"
    );
    ensure!(params.min_kept >= 1, "min_kept must be at least 1");
    ensure!(
        (0.0..=1.0).contains(&params.max_newly_trimmed),
        "max_newly_trimmed must be in [0, 1]"
    );
    ensure!(params.min_ess >= 0.0, "min_ess must not be negative");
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
        params.max_eta_levels >= 2,
        "max_eta_levels must be at least 2"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
