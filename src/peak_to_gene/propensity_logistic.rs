//! Logistic propensity models for the break-point exposures of a peak.
//!
//! `logit Pr(A = 1) = X beta`, fitted by Newton with a small ridge on every
//! coefficient but the intercept. Each break point `1[D >= tau]` gets its own
//! logit: a single ordinal model of `D` would tie the break points together,
//! and once a round's covariates reveal a correlated neighbour (through `eta`)
//! such a model is misspecified and leaves proxies confounded.
//!
//! A design is the dense columns `[1, W]` (shared by every exposure on the
//! same samples) and the selected effects' predictions `eta`, each a factor
//! stored as each row's column. Newton's Hessian fills the factor blocks from
//! per-level sums and its dense block in f32: the Hessian only steers the
//! steps, while the predictor, gradient and likelihood stay f64, so the fit's
//! fixed point is the f64 optimum.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::sync::Arc;

/// Logistic function, stable for large `|x|`.
#[inline]
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// How a propensity is fitted: the ridge on every coefficient but the
/// intercept, and Newton's iteration limit and stopping tolerance (a fit stops
/// once a step changes the penalized log-likelihood by at most `tol` times
/// `1 + |log-likelihood|`; later rounds' designs have near-flat directions
/// from sparse `eta` levels, where 1e-8 stopped up to 0.1 in z short).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitParams {
    pub ridge: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for LogitParams {
    fn default() -> Self {
        Self {
            ridge: 1e-4,
            max_iter: 100,
            tol: 1e-10,
        }
    }
}

/// A propensity design: dense columns (intercept, standardized covariates),
/// then one-hot factor columns (reference level dropped), stored as each
/// row's column.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    dense: Arc<DMatrix<f64>>,
    /// Per factor: each row's design column, 0 for the reference level.
    levels: Vec<Vec<u32>>,
    ncols: usize,
}

impl Design {
    /// The `dense` block, then a factor per `eta` column coded by its
    /// `codings`, on the samples `rows` (the dense block's rows, in order).
    #[must_use]
    pub fn new(
        dense: Arc<DMatrix<f64>>,
        codings: &[FactorCoding],
        etas: &[&[f64]],
        rows: &[usize],
    ) -> Self {
        let mut c = dense.ncols();
        let levels = codings
            .iter()
            .zip(etas)
            .map(|(f, e)| {
                let off = c - 1;
                c += f.ncols();
                rows.iter()
                    .map(|&i| match f.level(e[i]) {
                        0 => 0,
                        l => (off + l) as u32,
                    })
                    .collect()
            })
            .collect();
        Self {
            dense,
            levels,
            ncols: c,
        }
    }

    #[must_use]
    pub fn nrows(&self) -> usize {
        self.dense.nrows()
    }

    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// `X beta`.
    #[must_use]
    pub fn linear_predictor(&self, beta: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut eta = &*self.dense * beta.rows(0, pd);
        for lv in &self.levels {
            for (e, &c) in eta.iter_mut().zip(lv) {
                if c > 0 {
                    *e += beta[c as usize];
                }
            }
        }
        eta
    }

    /// `X' r`.
    fn tr_mul(&self, r: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut g = DVector::zeros(self.ncols);
        g.rows_mut(0, pd).copy_from(&self.dense.tr_mul(r));
        for lv in &self.levels {
            for (&ri, &c) in r.iter().zip(lv) {
                if c > 0 {
                    g[c as usize] += ri;
                }
            }
        }
        g
    }

    /// `X' diag(w) X`: the dense block from `(sqrt(w) X)'(sqrt(w) X)` in f32
    /// (`xw` a buffer of the dense block's shape), the factor blocks from
    /// per-level sums.
    fn weighted_gram(&self, w: &DVector<f64>, xw: &mut DMatrix<f32>) -> DMatrix<f64> {
        let pd = self.dense.ncols();
        let mut h = DMatrix::zeros(self.ncols, self.ncols);
        let sqrt_w: Vec<f64> = w.iter().map(|v| v.sqrt()).collect();
        for (mut out, x) in xw.column_iter_mut().zip(self.dense.column_iter()) {
            for ((o, &xi), &s) in out.iter_mut().zip(x.iter()).zip(&sqrt_w) {
                *o = (xi * s) as f32;
            }
        }
        // the dense block is symmetric: its upper triangle, mirrored
        for a in 0..pd {
            for b in a..pd {
                let v = f64::from(xw.column(a).dot(&xw.column(b)));
                h[(a, b)] = v;
                h[(b, a)] = v;
            }
        }
        // dense column × level: sum of w x over the level's rows, every
        // factor in one pass over the column
        for (j, x) in self.dense.column_iter().enumerate() {
            for (i, (&xi, &wi)) in x.iter().zip(w.iter()).enumerate() {
                let wx = wi * xi;
                for lv in &self.levels {
                    if lv[i] > 0 {
                        h[(j, lv[i] as usize)] += wx;
                    }
                }
            }
        }
        for (a, lv) in self.levels.iter().enumerate() {
            // level × level: the levels of one factor are disjoint
            for (&c, &wi) in lv.iter().zip(w.iter()) {
                if c > 0 {
                    h[(c as usize, c as usize)] += wi;
                }
            }
            // level × a later factor's level: sum of w over their joint rows
            for lv2 in &self.levels[a + 1..] {
                for ((&c, &c2), &wi) in lv.iter().zip(lv2).zip(w.iter()) {
                    if c > 0 && c2 > 0 {
                        h[(c as usize, c2 as usize)] += wi;
                    }
                }
            }
        }
        // the factor blocks were filled above the diagonal: mirror them
        for c in pd..self.ncols {
            for r in 0..c {
                h[(c, r)] = h[(r, c)];
            }
        }
        h
    }
}

/// Penalized Bernoulli log-likelihood and the linear predictor it used.
fn log_lik(x: &Design, y: &[f64], beta: &DVector<f64>, ridge: f64) -> (f64, DVector<f64>) {
    let eta = x.linear_predictor(beta);
    let ll: f64 = eta
        .iter()
        .zip(y)
        .map(|(&t, &yi)| {
            let log1pexp = if t > 0.0 {
                t + (-t).exp().ln_1p()
            } else {
                t.exp().ln_1p()
            };
            yi * t - log1pexp
        })
        .sum();
    let pen: f64 = beta.iter().skip(1).map(|b| b * b).sum();
    (ll - 0.5 * ridge * pen, eta)
}

/// Fit `y ~ Bernoulli(sigmoid(x beta))`, `y` in {0, 1}, by Newton with step
/// halving. Column 0 of `x` is the intercept (not penalized). Newton starts
/// from `start` (its leading coefficients, the rest 0; extra ones are
/// ignored), such as the fit on the first columns of `x`, or else from the
/// intercept-only fit.
#[must_use]
pub fn fit_logit(
    x: &Design,
    y: &[f64],
    params: &LogitParams,
    start: Option<&DVector<f64>>,
) -> DVector<f64> {
    let ridge = params.ridge;
    let (n, d) = (x.nrows(), x.ncols());
    debug_assert_eq!(n, y.len());
    let mut beta = DVector::zeros(d);
    match start {
        Some(b) => {
            let k = b.len().min(d);
            beta.rows_mut(0, k).copy_from(&b.rows(0, k));
        }
        None => {
            let ybar = (y.iter().sum::<f64>() / n as f64).clamp(1e-4, 1.0 - 1e-4);
            beta[0] = (ybar / (1.0 - ybar)).ln();
        }
    }
    let (mut ll, mut eta) = log_lik(x, y, &beta, ridge);
    let mut xw = DMatrix::zeros(n, x.dense.ncols());
    let (mut resid, mut wt) = (DVector::zeros(n), DVector::zeros(n));
    for _ in 0..params.max_iter {
        for i in 0..n {
            let p = sigmoid(eta[i]);
            resid[i] = y[i] - p;
            wt[i] = (p * (1.0 - p)).max(1e-10);
        }
        let mut hess = x.weighted_gram(&wt, &mut xw);
        let mut grad = x.tr_mul(&resid);
        for a in 0..d {
            let pen = if a == 0 { 0.0 } else { ridge };
            grad[a] -= pen * beta[a];
            hess[(a, a)] += pen + 1e-10;
        }
        let step = match hess.clone().cholesky() {
            Some(ch) => ch.solve(&grad),
            None => match hess.lu().solve(&grad) {
                Some(s) => s,
                None => break,
            },
        };
        // step halving keeps the penalized likelihood non-decreasing
        let mut t = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            let cand = &beta + &step * t;
            let (ll_new, eta_new) = log_lik(x, y, &cand, ridge);
            if ll_new.is_finite() && ll_new >= ll - 1e-12 {
                improved = (ll_new - ll).abs() > params.tol * (1.0 + ll_new.abs());
                beta = cand;
                ll = ll_new;
                eta = eta_new;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    beta
}

/// The unit `eta` values are told apart at: 1e-6 of the largest finite
/// |value| (1 when all are 0). Floating-point ties merge, and so do the
/// negligible terms of peaks of little weight; the levels do not depend on
/// the outcome's scale, as `eta` scales with it.
#[must_use]
pub fn eta_unit(values: impl Iterator<Item = f64>) -> f64 {
    let largest = values
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0.0, f64::max);
    // a positive unit, even when the largest is subnormal
    let unit = largest * 1e-6;
    if unit > 0.0 {
        unit
    } else {
        1.0
    }
}

/// `x` on the grid of `unit` (see [`eta_unit`]): the nearest whole number of
/// units, an integer held exactly, so values on the grid compare exactly
/// whatever their scale.
#[inline]
#[must_use]
pub fn on_grid(x: f64, unit: f64) -> f64 {
    (x / unit).round()
}

/// `runs` (distinct values, increasing, with their counts, `n` in all)
/// grouped as [`FactorCoding::learn`] groups them: at most `k` groups
/// `(lowest, highest, cells)`, in order.
fn equal_cell_groups(runs: &[(f64, usize)], n: usize, k: usize) -> Vec<(f64, f64, usize)> {
    let heavy = |c: usize| c * k > n;
    let num_heavy = runs.iter().filter(|r| heavy(r.1)).count();
    let light: usize = runs.iter().filter(|r| !heavy(r.1)).map(|r| r.1).sum();
    // each heavy value holds more than n / k cells, so fewer than k are
    let target = light as f64 / (k - num_heavy) as f64;
    let mut groups: Vec<(f64, f64, usize)> = Vec::new();
    let mut open: Option<(f64, f64, usize)> = None;
    for &(x, c) in runs {
        // a heavy value holds more than n / k >= target cells
        if c as f64 >= target {
            groups.extend(open.take());
            groups.push((x, x, c));
            continue;
        }
        let g = open.get_or_insert((x, x, 0));
        g.1 = x;
        g.2 += c;
        if g.2 as f64 >= target {
            groups.extend(open.take());
        }
    }
    groups.extend(open);
    while groups.len() > k {
        let i = (0..groups.len() - 1)
            .min_by_key(|&i| groups[i].2 + groups[i + 1].2)
            .expect("more than k >= 2 groups");
        let next = groups.remove(i + 1);
        groups[i].1 = next.1;
        groups[i].2 += next.2;
    }
    groups
}

/// How one `eta` column enters a design: a factor whose levels are the
/// intervals between `cuts` (sorted). A value falls in level
/// `#{cuts < value}`; level 0 is the reference and gets no column.
#[derive(Debug, Clone)]
pub struct FactorCoding {
    /// On the grid of `unit`: half-integers or integers, held exactly.
    cuts: Vec<f64>,
    /// The unit values are told apart at.
    unit: f64,
}

impl FactorCoding {
    /// Levels learned from the training values, told apart at `unit` (an
    /// effect's, [`eta_unit`] of its full prediction: a peak's `eta` without
    /// its own term is a difference, and its rounding must not count as a
    /// value). With at
    /// most `max_levels` distinct values, each value is its own level.
    /// Otherwise a value held by more than `1 / max_levels` of the cells (the
    /// cells where no selected peak is open, say) is a level of its own, and
    /// the other values are grouped into runs of about equal cells over the
    /// levels left, a value holding a run's worth standing alone; adjacent
    /// groups are then merged, the smallest pair first, down to
    /// `max_levels`. The cut points are the midpoints between the groups, so
    /// no level is empty and an unseen test value maps to the nearest seen
    /// one.
    pub fn learn(train: impl Iterator<Item = f64>, max_levels: usize, unit: f64) -> Self {
        let k = max_levels.max(2);
        let mut v: Vec<f64> = train.map(|x| on_grid(x, unit)).collect();
        v.sort_by(f64::total_cmp);
        // distinct values and their counts
        let runs: Vec<(f64, usize)> = v.chunk_by(|a, b| a == b).map(|c| (c[0], c.len())).collect();
        let groups: Vec<(f64, f64, usize)> = if runs.len() <= k {
            runs.iter().map(|&(x, c)| (x, x, c)).collect()
        } else {
            equal_cell_groups(&runs, v.len(), k)
        };
        let cuts = groups.windows(2).map(|g| 0.5 * (g[0].1 + g[1].0)).collect();
        Self { cuts, unit }
    }

    /// Number of indicator columns (levels minus the reference).
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cuts.len()
    }

    /// Level index of one value.
    #[must_use]
    pub fn level(&self, x: f64) -> usize {
        let x = on_grid(x, self.unit);
        self.cuts.partition_point(|&c| c < x)
    }
}

/// Training and held-out rows of each cross-fitting fold.
#[derive(Debug, Clone, PartialEq)]
pub struct Folds {
    pub train: Vec<Vec<usize>>,
    pub test: Vec<Vec<usize>>,
}

impl Folds {
    /// From a fold label per sample (`0..num_folds`).
    #[must_use]
    pub fn new(label: &[usize], num_folds: usize) -> Self {
        let mut train = vec![Vec::new(); num_folds];
        let mut test = vec![Vec::new(); num_folds];
        for (i, &f) in label.iter().enumerate() {
            for (k, tr) in train.iter_mut().enumerate() {
                if k != f {
                    tr.push(i);
                }
            }
            test[f].push(i);
        }
        Self { train, test }
    }
}

/// The dense block of a design: the intercept and the covariates `w`,
/// standardized on the training rows; a constant covariate (sd at most 1e-12
/// of its largest |value|, so a covariate's units do not decide) is left out.
struct DenseCoding {
    mean: Vec<f64>,
    sd: Vec<f64>,
}

impl DenseCoding {
    fn learn(w: &DMatrix<f64>, train: &[usize]) -> Self {
        let ntr = train.len().max(1) as f64;
        let (mean, sd) = w
            .column_iter()
            .map(|c| {
                let m = train.iter().map(|&i| c[i]).sum::<f64>() / ntr;
                let s = (train.iter().map(|&i| (c[i] - m).powi(2)).sum::<f64>() / ntr).sqrt();
                let scale = train.iter().map(|&i| c[i].abs()).fold(0.0, f64::max);
                (m, if s > 1e-12 * scale { s } else { 0.0 })
            })
            .unzip();
        Self { mean, sd }
    }

    /// The block's rows for samples `rows`, in order.
    fn build(&self, w: &DMatrix<f64>, rows: &[usize]) -> DMatrix<f64> {
        let pd = 1 + self.sd.iter().filter(|&&s| s > 0.0).count();
        let mut dense = DMatrix::zeros(rows.len(), pd);
        dense.column_mut(0).fill(1.0);
        let mut c = 1;
        for (k, (&m, &s)) in self.mean.iter().zip(&self.sd).enumerate() {
            if s > 0.0 {
                for (r, &i) in rows.iter().enumerate() {
                    dense[(r, c)] = (w[(i, k)] - m) / s;
                }
                c += 1;
            }
        }
        dense
    }
}

/// `w`'s columns standardized over every row, as a design codes them (the
/// constant ones left out).
#[must_use]
pub fn standardized(w: &DMatrix<f64>) -> DMatrix<f64> {
    let all: Vec<usize> = (0..w.nrows()).collect();
    DenseCoding::learn(w, &all).build(w, &all).remove_column(0)
}

/// The designs of every fold, on its training and its test rows, for one set
/// of covariates: built once, shared by every exposure fitted on them.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldDesigns {
    folds: Arc<Folds>,
    designs: Vec<(Design, Design)>,
}

impl FoldDesigns {
    /// Each fold's `[1, W]` design, standardized on its training rows.
    #[must_use]
    pub fn new(w: &DMatrix<f64>, folds: Arc<Folds>) -> Self {
        let designs = folds
            .train
            .par_iter()
            .zip(&folds.test)
            .map(|(train, test)| {
                let coding = DenseCoding::learn(w, train);
                let design =
                    |rows: &[usize]| Design::new(Arc::new(coding.build(w, rows)), &[], &[], rows);
                (design(train), design(test))
            })
            .collect();
        Self { folds, designs }
    }

    /// These designs with each `eta` column added as a factor, coded on each
    /// fold's training rows. The dense blocks are shared, not copied.
    #[must_use]
    pub fn with_etas(&self, etas: &[&[f64]], units: &[f64], max_levels: usize) -> Self {
        assert_eq!(etas.len(), units.len(), "one unit per eta");
        let designs = self
            .designs
            .iter()
            .zip(&self.folds.train)
            .zip(&self.folds.test)
            .map(|(((xtr, xte), train), test)| {
                let codings: Vec<FactorCoding> = etas
                    .iter()
                    .zip(units)
                    .map(|(e, &u)| FactorCoding::learn(train.iter().map(|&i| e[i]), max_levels, u))
                    .collect();
                (
                    Design::new(xtr.dense.clone(), &codings, etas, train),
                    Design::new(xte.dense.clone(), &codings, etas, test),
                )
            })
            .collect();
        Self {
            folds: self.folds.clone(),
            designs,
        }
    }

    /// The folds the designs are on.
    #[must_use]
    pub fn folds(&self) -> &Folds {
        &self.folds
    }

    /// Fold `f`'s factor columns (`eta`), as the expected outcome takes
    /// them: on its training rows and on its test rows, each factor's
    /// column per row as an index from 1 among the factor columns (0 the
    /// reference level), and how many factor columns there are.
    #[must_use]
    pub fn factor_levels(&self, f: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, usize) {
        let (xtr, xte) = &self.designs[f];
        let pd = xtr.dense.ncols();
        let shift = |d: &Design| -> Vec<Vec<u32>> {
            d.levels
                .iter()
                .map(|lv| {
                    lv.iter()
                        .map(|&c| if c > 0 { c + 1 - pd as u32 } else { 0 })
                        .collect()
                })
                .collect()
        };
        (shift(xtr), shift(xte), xtr.ncols - pd)
    }
}

/// One exposure's cross-fitted propensities, and each fold's coefficients.
pub struct CrossFit {
    pub e: Vec<f64>,
    pub coef: Vec<DVector<f64>>,
}

/// Cross-fitted propensities `Pr(A_i = 1 | covariates)` of the binary
/// exposure `a` on the fold `designs`. The folds run in parallel, each fit
/// started from its coefficients in `start` (see [`fit_logit`]).
#[must_use]
pub fn crossfit_propensity(
    a: &[bool],
    start: Option<&[DVector<f64>]>,
    designs: &FoldDesigns,
    params: &LogitParams,
) -> CrossFit {
    let folds = &designs.folds;
    let fits: Vec<(Vec<f64>, DVector<f64>)> = (0..folds.test.len())
        .into_par_iter()
        .map(|f| {
            let (xtr, xte) = &designs.designs[f];
            let ytr: Vec<f64> = folds.train[f].iter().map(|&i| f64::from(a[i])).collect();
            let beta = fit_logit(xtr, &ytr, params, start.map(|s| &s[f]));
            let pred = xte.linear_predictor(&beta).map(sigmoid).data.into();
            (pred, beta)
        })
        .collect();
    let mut e = vec![0.0; a.len()];
    let mut coef = Vec::with_capacity(fits.len());
    for (test, (pred, beta)) in folds.test.iter().zip(fits) {
        for (&i, v) in test.iter().zip(pred) {
            e[i] = v;
        }
        coef.push(beta);
    }
    CrossFit { e, coef }
}

/// Cross-fitted propensities from each fold's coefficients `coef` (as
/// [`crossfit_propensity`] returned them, on these `designs`): each sample
/// predicted by the fit that left its fold out.
#[must_use]
pub fn crossfit_predict(designs: &FoldDesigns, coef: &[DVector<f64>]) -> Vec<f64> {
    let folds = &designs.folds;
    let n: usize = folds.test.iter().map(Vec::len).sum();
    let mut e = vec![0.0; n];
    for ((_, xte), (test, beta)) in designs.designs.iter().zip(folds.test.iter().zip(coef)) {
        for (&i, t) in test.iter().zip(xte.linear_predictor(beta).iter()) {
            e[i] = sigmoid(*t);
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;

    /// `FactorCoding` learned from `train` at its own unit.
    fn learned(train: impl Iterator<Item = f64>, k: usize) -> FactorCoding {
        let v: Vec<f64> = train.collect();
        let unit = eta_unit(v.iter().copied());
        FactorCoding::learn(v.into_iter(), k, unit)
    }

    /// One design on `rows`, its codings learned from the same rows.
    fn design(w: &DMatrix<f64>, etas: &[Vec<f64>], rows: &[usize]) -> Design {
        let dense = Arc::new(DenseCoding::learn(w, rows).build(w, rows));
        let codings: Vec<FactorCoding> = etas
            .iter()
            .map(|e| learned(rows.iter().map(|&i| e[i]), 8))
            .collect();
        let etas: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
        Design::new(dense, &codings, &etas, rows)
    }

    /// The design as one dense matrix.
    fn to_dense(x: &Design) -> DMatrix<f64> {
        let mut d = DMatrix::zeros(x.nrows(), x.ncols);
        d.columns_mut(0, x.dense.ncols()).copy_from(&*x.dense);
        for lv in &x.levels {
            for (i, &c) in lv.iter().enumerate() {
                if c > 0 {
                    d[(i, c as usize)] = 1.0;
                }
            }
        }
        d
    }

    #[test]
    fn a_saturated_factor_matches_group_frequencies() {
        let groups = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let a = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let w = DMatrix::<f64>::zeros(12, 0);
        let all: Vec<usize> = (0..12).collect();
        let x = design(&w, &[groups.to_vec()], &all);
        assert_eq!(x.ncols(), 3);
        let params = LogitParams {
            ridge: 0.0,
            ..LogitParams::default()
        };
        let beta = fit_logit(&x, &a, &params, None);
        for (i, t) in x.linear_predictor(&beta).iter().enumerate() {
            let e = [0.25, 0.5, 0.75][groups[i] as usize];
            assert!((sigmoid(*t) - e).abs() < 1e-5, "row {i}");
        }
    }

    /// Two covariates, two factors (as two selected effects enter), with
    /// propensities from about 0.03 to 0.9.
    fn two_factor_data(n: usize, seed: u64) -> (DMatrix<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let mut r = rng(seed);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let etas = vec![
            (0..n).map(|i| (i % 4) as f64 * 0.25).collect::<Vec<f64>>(),
            (0..n).map(|i| ((i / 4) % 3) as f64 * -0.1).collect(),
        ];
        let y = (0..n)
            .map(|i| {
                let t =
                    [-3.5, -1.0, 0.5, 2.2][i % 4] + [0.0, 0.8, -0.6][(i / 4) % 3] + 0.4 * w[(i, 0)]
                        - 0.3 * w[(i, 1)];
                f64::from(r.random::<f64>() < sigmoid(t))
            })
            .collect();
        (w, etas, y)
    }

    #[test]
    fn factor_columns_fit_as_dense_one_hot_columns() {
        let n = 1500;
        let (w, etas, y) = two_factor_data(n, 3);
        let all: Vec<usize> = (0..n).collect();
        let x = design(&w, &etas, &all);
        assert_eq!(x.ncols(), 3 + 3 + 2);
        let dense = Design::new(Arc::new(to_dense(&x)), &[], &[], &all);
        let structured = fit_logit(&x, &y, &LogitParams::default(), None);
        let reference = fit_logit(&dense, &y, &LogitParams::default(), None);
        let e = |b: &DVector<f64>| dense.linear_predictor(b).map(sigmoid);
        let diff = (e(&structured) - e(&reference)).amax();
        assert!(diff < 1e-6, "max |e| difference {diff:e}");
    }

    #[test]
    fn a_warm_start_from_a_narrower_design_reaches_the_cold_optimum() {
        let n = 1200;
        let (w, etas, y) = two_factor_data(n, 5);
        let all: Vec<usize> = (0..n).collect();
        let narrow = design(&w, &[], &all);
        let wide = design(&w, &etas, &all);
        let start = fit_logit(&narrow, &y, &LogitParams::default(), None);
        let warm = fit_logit(&wide, &y, &LogitParams::default(), Some(&start));
        let cold = fit_logit(&wide, &y, &LogitParams::default(), None);
        let e = |b: &DVector<f64>| wide.linear_predictor(b).map(sigmoid);
        assert!((e(&warm) - e(&cold)).amax() < 1e-6);
    }

    #[test]
    fn a_covariate_on_a_tiny_scale_is_kept_and_a_constant_one_dropped() {
        let w = DMatrix::from_fn(10, 2, |i, k| if k == 0 { 1e-13 * i as f64 } else { 3.0 });
        let all: Vec<usize> = (0..10).collect();
        let dense = DenseCoding::learn(&w, &all).build(&w, &all);
        // intercept and the tiny covariate, not the constant one
        assert_eq!(dense.ncols(), 2);
    }

    /// `eta` scales with the outcome: its levels must not. Values 3e-7
    /// apart (a small effect on counts) are as distinct as the same values
    /// scaled up a millionfold, and floating-point ties still merge.
    #[test]
    fn eta_levels_do_not_depend_on_its_scale() {
        let small: Vec<f64> = (0..40).map(|i| f64::from(i % 5) * 3e-7).collect();
        for c in [1.0, 1e6, 1e-3] {
            let v: Vec<f64> = small.iter().map(|x| x * c).collect();
            let f = learned(v.iter().copied(), 8);
            assert_eq!(f.ncols(), 4, "five distinct values at scale {c}");
            let levels: Vec<usize> = v.iter().map(|&x| f.level(x)).collect();
            let expect: Vec<usize> = (0..40).map(|i| i % 5).collect();
            assert_eq!(levels, expect, "scale {c}");
        }
        let tied = [0.1 + 0.2, 0.3, 0.7];
        assert_eq!(learned(tied.into_iter(), 8).ncols(), 1);
    }

    #[test]
    fn many_eta_values_fall_into_groups_of_equal_cells() {
        let f = learned((0..100).map(f64::from), 4);
        assert_eq!(f.ncols(), 3);
        assert_eq!(f.level(0.0), 0);
        assert_eq!(f.level(99.0), 3);
        // few values: one level each, unseen values to the nearest
        let g = learned([0.0, 0.5, 0.5, 1.0].into_iter(), 8);
        assert_eq!(g.ncols(), 2);
        assert_eq!((g.level(0.1), g.level(0.6), g.level(2.0)), (0, 1, 2));
    }

    /// Cells per level of `f` over `train`.
    fn level_sizes(f: &FactorCoding, train: &[f64]) -> Vec<usize> {
        let mut n = vec![0; f.ncols() + 1];
        for &x in train {
            n[f.level(x)] += 1;
        }
        n
    }

    /// Most cells closed: the closed cells' `eta` (0) is a level of its own,
    /// and the open cells' values fill the other levels, whatever the sign
    /// of the effect, a tied value among them alone too, and no level empty.
    #[test]
    fn a_mass_point_is_a_level_of_its_own() {
        for sign in [1.0, -1.0] {
            // 900 closed, 30 at one value, 9 others
            let open = std::iter::repeat_n(0.1, 30).chain((2..=10).map(|v| f64::from(v) / 10.0));
            let train: Vec<f64> = std::iter::repeat_n(0.0, 900)
                .chain(open.map(|v| sign * v))
                .collect();
            let f = learned(train.iter().copied(), 8);
            let sizes = level_sizes(&f, &train);
            assert!(
                sizes.len() <= 8 && sizes.iter().all(|&c| c > 0),
                "{sizes:?}"
            );
            assert!(sizes.contains(&900) && sizes.contains(&30), "{sizes:?}");
            assert_ne!(f.level(sign * 0.2), f.level(sign * 1.0));
        }
        // a peak open in most cells: the closed cells still stand alone
        let train: Vec<f64> = std::iter::repeat_n(1.0, 600)
            .chain(std::iter::repeat_n(0.0, 300))
            .chain((0..100).map(|i| 0.205 + f64::from(i) / 100.0))
            .collect();
        let f = learned(train.iter().copied(), 8);
        let sizes = level_sizes(&f, &train);
        assert!(sizes.contains(&600) && sizes.contains(&300), "{sizes:?}");
        // never more levels than asked for
        let train: Vec<f64> = std::iter::repeat_n(0.0, 900)
            .chain((1..=20).map(f64::from))
            .chain((1..=20).map(|v| -f64::from(v)))
            .collect();
        for k in [2, 3, 8] {
            let sizes = level_sizes(&learned(train.iter().copied(), k), &train);
            assert!(
                sizes.len() <= k && sizes.iter().all(|&c| c > 0),
                "{k}: {sizes:?}"
            );
        }
    }

    #[test]
    fn crossfitting_predicts_each_sample_from_the_other_folds() {
        let n = 600;
        let (w, _, y) = two_factor_data(n, 9);
        let a: Vec<bool> = y.iter().map(|&v| v > 0.5).collect();
        let label: Vec<usize> = (0..n).map(|i| i % 3).collect();
        let designs = FoldDesigns::new(&w, Arc::new(Folds::new(&label, 3)));
        let fit = crossfit_propensity(&a, None, &designs, &LogitParams::default());
        assert_eq!(fit.coef.len(), 3);
        assert_eq!(crossfit_predict(&designs, &fit.coef), fit.e);
        assert!(fit.e.iter().all(|&v| v > 0.0 && v < 1.0));
        // a fold's prediction does not depend on its own samples' exposures
        let mut b = a.clone();
        for i in (0..n).filter(|i| i % 3 == 0) {
            b[i] = !b[i];
        }
        let flipped = crossfit_propensity(&b, None, &designs, &LogitParams::default());
        for i in (0..n).filter(|i| i % 3 == 0) {
            assert_eq!(fit.e[i], flipped.e[i]);
        }
    }
}
