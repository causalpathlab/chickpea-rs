//! Causal fine-mapping of one gene's cis peaks, round by round.
//!
//! Each peak's accessibility `D_j` is cut into binary exposures at its break
//! points (`A_jc = 1[D_j >= tau_jc]`). Each exposure's effect on expression is
//! a Hájek contrast with its own cross-fitted logistic propensity on the
//! confounders `W`; a peak's exposures are merged by ABF weights and tested
//! jointly by a Wald z. A single-effect softmax over the peaks' z selects one
//! effect per round, and the selection enters only the *propensity* models of
//! the other peaks, as the confounder `eta_j = sum_{k != j} alpha_k theta_k D_k`
//! (a factor of at most `max_eta_levels` levels). Expression is never
//! residualized. Peaks in a credible set are not selected again; rounds stop
//! when no selectable peak's |z| reaches the cutoff, and the last round's
//! estimates, adjusted for every selected effect, are the ones reported.
//!
//! This is fqtl-rs NATTO's algorithm (there for 0/1/2 dosages and two cuts),
//! for any break points.

use super::break_point_merge::{merge_break_points, normalize_log_weights, Merged};
use super::hajek_contrast::{hajek_contrast, z_score, Contrast};
use super::propensity_logistic::{crossfit_propensity, round6, FoldDesigns, Folds, LogitParams};
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::statistics::Statistics;
use std::sync::Arc;

/// How one gene is fine-mapped.
#[derive(Debug, Clone)]
pub struct FineMapParams {
    /// Most effects selected, `L` (rounds run: at most `L + 1`).
    pub max_effects: usize,
    /// Credible-set level `rho`.
    pub coverage: f64,
    /// Propensities are clipped to `[clip, 1 - clip]`.
    pub clip: f64,
    /// Stopping cutoff on |z|; `None` = Bonferroni at level 0.05 over the
    /// gene's peaks. A genome-wide cutoff is
    /// `Some(bonferroni_cutoff(total_tests, level))`.
    pub cutoff: Option<f64>,
    /// ABF prior sd of an effect, as a fraction of `sd(Y)`.
    pub prior_sd_ratio: f64,
    /// A break point is dropped if either arm has fewer samples in some
    /// training fold.
    pub min_arm: usize,
    /// `eta` enters as a factor of at most this many levels (else quantile
    /// bins).
    pub max_eta_levels: usize,
    pub logit: LogitParams,
    /// Backfitting sweeps after the forward rounds (0 = off).
    pub backfit_sweeps: usize,
}

impl Default for FineMapParams {
    fn default() -> Self {
        Self {
            max_effects: 10,
            coverage: 0.95,
            clip: 0.01,
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            max_eta_levels: 8,
            logit: LogitParams::default(),
            backfit_sweeps: 0,
        }
    }
}

/// The confounders `W` (`n × q`, `q` may be 0) and the cross-fitting folds,
/// shared by every gene fine-mapped on the same samples: each fold's `[1, W]`
/// propensity design is built once here.
pub struct Confounders {
    designs: FoldDesigns,
    /// Fold of each sample.
    label: Vec<usize>,
    /// Samples per fold.
    fold_size: Vec<usize>,
}

impl Confounders {
    /// Folds given by a label per sample (`0..num_folds`), such as one fold
    /// per group of donors.
    pub fn new(w: &DMatrix<f64>, label: Vec<usize>, num_folds: usize) -> Result<Self> {
        ensure!(num_folds >= 2, "need at least 2 folds");
        ensure!(
            label.len() == w.nrows(),
            "{} fold labels for {} samples",
            label.len(),
            w.nrows()
        );
        ensure!(
            w.iter().all(|v| v.is_finite()),
            "confounders have non-finite values"
        );
        let mut fold_size = vec![0; num_folds];
        for &f in &label {
            ensure!(f < num_folds, "fold label {f} of {num_folds} folds");
            fold_size[f] += 1;
        }
        ensure!(fold_size.iter().all(|&s| s > 0), "a fold has no samples");
        let folds = Arc::new(Folds::new(&label, num_folds));
        Ok(Self {
            designs: FoldDesigns::new(w, folds),
            label,
            fold_size,
        })
    }

    /// Samples spread over `num_folds` folds at random (by `seed`), evenly.
    pub fn random_folds(w: &DMatrix<f64>, num_folds: usize, seed: u64) -> Result<Self> {
        let mut label: Vec<usize> = (0..w.nrows()).map(|i| i % num_folds.max(1)).collect();
        label.shuffle(&mut StdRng::seed_from_u64(seed));
        Self::new(w, label, num_folds)
    }

    fn nrows(&self) -> usize {
        self.label.len()
    }
}

/// One gene's data on `n` samples (cells or pseudobulks).
pub struct GeneInput<'a> {
    /// Expression, `n`.
    pub y: &'a [f64],
    /// Accessibility of the gene's cis peaks, `n × p`.
    pub d: &'a DMatrix<f64>,
    /// Each peak's break points, increasing: exposure `c` is `D >= tau_c`.
    pub break_points: &'a [Vec<f64>],
}

/// One break point's estimate in a round: NaN where it was dropped.
#[derive(Debug, Clone, Copy)]
pub struct BreakPointStats {
    pub theta: f64,
    pub se: f64,
    pub z: f64,
    /// Its ABF weight in the peak's merged effect.
    pub weight: f64,
}

/// One round's estimates, per peak.
#[derive(Debug, Clone)]
pub struct RoundStats {
    /// ABF-merged effect of the break points and its IJ se.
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
    /// Not in an earlier effect's credible set at the start of the round.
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

/// Fine-map one gene's cis peaks, adjusted for the `confounders`.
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
    /// `sum_k coef_k D_k` per sample.
    total: Vec<f64>,
    /// Per peak: leaving its own term out changes no value at the precision
    /// `eta` is coded at, so its designs are the full prediction's.
    vanishes: Vec<bool>,
}

impl Prediction {
    fn new(d: &DMatrix<f64>, alpha: &[f64], theta: &[f64]) -> Self {
        let coef: Vec<f64> = alpha.iter().zip(theta).map(|(a, t)| a * t).collect();
        let total: Vec<f64> = (d * DVector::from_column_slice(&coef)).data.into();
        let vanishes = (0..d.ncols())
            .map(|j| {
                coef[j] == 0.0
                    || total
                        .iter()
                        .zip(column(d, j))
                        .all(|(&t, d)| round6(t - coef[j] * d) == round6(t))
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
    fn without(&self, j: usize, d_j: &[f64]) -> Vec<f64> {
        self.total
            .iter()
            .zip(d_j)
            .map(|(t, d)| t - self.coef[j] * d)
            .collect()
    }
}

struct Effect {
    alpha: Vec<f64>,
    cs: Vec<usize>,
    pred: Prediction,
}

/// One peak's fit in a round.
struct PeakFit {
    merged: Merged,
    break_points: Vec<BreakPointStats>,
}

/// One peak's propensity coefficients: per break point, per fold.
type Starts = Vec<Option<Vec<DVector<f64>>>>;

/// Everything a gene's rounds share.
struct Ctx<'a> {
    input: &'a GeneInput<'a>,
    params: &'a FineMapParams,
    /// The folds' `[1, W]` designs, whose dense blocks later designs share.
    base: &'a FoldDesigns,
    /// Per peak, per break point: both arms have `min_arm` samples in every
    /// training fold.
    cut_ok: Vec<Vec<bool>>,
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
        let (n, p) = input.d.shape();
        let k = confounders.fold_size.len();
        let cut_ok = (0..p)
            .map(|j| {
                let d_j = column(input.d, j);
                input.break_points[j]
                    .iter()
                    .map(|&tau| {
                        // exposed samples per fold; a training fold is the rest
                        let mut exposed = vec![0; k];
                        for (&d, &f) in d_j.iter().zip(&confounders.label) {
                            exposed[f] += usize::from(d >= tau);
                        }
                        let total: usize = exposed.iter().sum();
                        exposed.iter().zip(&confounders.fold_size).all(|(&e, &s)| {
                            let (e, ntr) = (total - e, n - s);
                            e >= params.min_arm && ntr - e >= params.min_arm
                        })
                    })
                    .collect()
            })
            .collect();
        Self {
            input,
            params,
            base: &confounders.designs,
            cut_ok,
            cutoff: params.cutoff.unwrap_or_else(|| bonferroni_cutoff(p, 0.05)),
            w0: (params.prior_sd_ratio * input.y.population_std_dev()).powi(2),
        }
    }

    fn p(&self) -> usize {
        self.input.d.ncols()
    }

    /// Peak `j`'s break points on `designs`: their contrasts merged, and
    /// their propensity coefficients.
    fn fit_peak(
        &self,
        j: usize,
        designs: &FoldDesigns,
        starts: Option<&Starts>,
    ) -> (PeakFit, Starts) {
        let d_j = column(self.input.d, j);
        let clip = self.params.clip;
        let (contrasts, coefs): (Vec<Option<Contrast>>, Starts) = self.input.break_points[j]
            .iter()
            .zip(&self.cut_ok[j])
            .enumerate()
            .map(|(c, (&tau, &ok))| {
                if !ok {
                    return (None, None);
                }
                let a: Vec<bool> = d_j.iter().map(|&d| d >= tau).collect();
                let start = starts.and_then(|s| s[c].as_deref());
                let mut fit = crossfit_propensity(&a, start, designs, &self.params.logit);
                fit.e
                    .iter_mut()
                    .for_each(|v| *v = v.clamp(clip, 1.0 - clip));
                (
                    Some(hajek_contrast(self.input.y, &a, &fit.e)),
                    Some(fit.coef),
                )
            })
            .unzip();
        let merged = merge_break_points(
            &contrasts.iter().map(Option::as_ref).collect::<Vec<_>>(),
            self.w0,
        );
        let break_points = contrasts
            .iter()
            .zip(&merged.weights)
            .map(|(c, &weight)| {
                let (theta, se, z) = match c {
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
                }
            })
            .collect();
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
    /// fits' coefficients. The peaks whose own term vanishes at the coding's
    /// precision share the full predictions' designs, built once.
    fn round(&self, effects: &[&Effect], starts: Option<&[Starts]>) -> (RoundStats, Vec<Starts>) {
        let p = self.p();
        let vanishes = |j: usize| effects.iter().all(|e| e.pred.vanishes[j]);
        let full = (!effects.is_empty() && (0..p).any(vanishes)).then(|| {
            let totals: Vec<&[f64]> = effects.iter().map(|e| e.pred.total.as_slice()).collect();
            self.base.with_etas(&totals, self.params.max_eta_levels)
        });
        let (fits, coefs): (Vec<PeakFit>, Vec<Starts>) = (0..p)
            .into_par_iter()
            .map(|j| {
                let own;
                let designs = if vanishes(j) {
                    full.as_ref().unwrap_or(self.base)
                } else {
                    let d_j = column(self.input.d, j);
                    let etas: Vec<Vec<f64>> =
                        effects.iter().map(|e| e.pred.without(j, d_j)).collect();
                    let etas: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
                    own = self.base.with_etas(&etas, self.params.max_eta_levels);
                    &own
                };
                self.fit_peak(j, designs, starts.map(|s| &s[j]))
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

    /// Single-effect selection from a round's Wald z.
    fn select(&self, stats: &RoundStats) -> Effect {
        let alpha = softmax_alpha(&stats.z_wald, &stats.selectable);
        let cs = credible_set(&alpha, self.params.coverage);
        let pred = Prediction::new(self.input.d, &alpha, &stats.theta);
        Effect { alpha, cs, pred }
    }

    fn run(&self) -> FineMap {
        let p = self.p();
        // round 1, on [1, W]: its coefficients start every later fit of the
        // same break point
        let (first, first_starts) = self.round(&[], None);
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
            let (stats, next) = self.round(&refs, Some(&starts));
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
                    let (stats, _) = self.round(&others, Some(&first_starts));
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
            history.push(self.round(&refs, Some(&first_starts)).0);
        }

        let (alpha, credible_sets): (Vec<Vec<f64>>, Vec<Vec<usize>>) =
            effects.into_iter().map(|e| (e.alpha, e.cs)).unzip();
        FineMap {
            history,
            pip: pip(&alpha, p),
            alpha,
            credible_sets,
            cutoff: self.cutoff,
            backfit_sweeps_run: sweeps_run,
        }
    }
}

/// Column `j` of a column-major matrix, as one slice.
fn column(m: &DMatrix<f64>, j: usize) -> &[f64] {
    let n = m.nrows();
    &m.as_slice()[j * n..(j + 1) * n]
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
fn pip(alpha: &[Vec<f64>], p: usize) -> Vec<f64> {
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

fn round_stats(fits: Vec<PeakFit>, selectable: Vec<bool>) -> RoundStats {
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
    let (n, p) = input.d.shape();
    ensure!(
        input.y.len() == n,
        "expression has {} samples, accessibility {n}",
        input.y.len()
    );
    ensure!(
        confounders.nrows() == n,
        "confounders have {} samples, expected {n}",
        confounders.nrows()
    );
    ensure!(p > 0, "no peaks");
    ensure!(
        input.break_points.len() == p,
        "{} peaks' break points for {p} peaks",
        input.break_points.len()
    );
    ensure!(
        input
            .break_points
            .iter()
            .all(|b| b.windows(2).all(|w| w[0] < w[1])),
        "break points must increase"
    );
    ensure!(
        input.y.iter().all(|v| v.is_finite()),
        "expression has non-finite values"
    );
    ensure!(input.y.population_std_dev() > 0.0, "expression is constant");
    ensure!(
        input.d.iter().all(|v| v.is_finite()),
        "accessibility has non-finite values"
    );
    ensure!(
        params.clip > 0.0 && params.clip < 0.5,
        "clip must be in (0, 0.5)"
    );
    ensure!(params.min_arm >= 1, "min_arm must be at least 1");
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
