//! The expected outcome, `E[Y | covariates]` (shared by both arms) or
//! `E[Y | A = a, covariates]` (one per arm), cross-fitted: each cell's value
//! comes from the fit that left its fold out, on the propensity's folds.
//!
//! The covariates are a round's: the confounders' natural spline basis
//! ([`super::confounder_splines`]), standardized over every cell, and the
//! round's `eta` factors as the propensity codes them in each fold. Each fit
//! is a ridge regression (a fixed penalty on every column but the
//! intercept).
//!
//! What every gene and peak shares is computed once: the basis, and per fold
//! the Cholesky factor of its training rows' penalized `X'X`. A shared fit
//! then costs one pass over the cells for `X'y` and the `eta` columns'
//! sums, and a solve: the `eta` columns enter through the Schur complement
//! of the cached factor. A per-arm fit builds its arm's `X'X` from the
//! smaller side (the other is the fold's less it) and factors it.

use super::confounder_splines::natural_spline_basis;
use super::propensity_logistic::{standardized, FoldDesigns, Folds};
use nalgebra::{Cholesky, DMatrix, DVector, Dyn, LU};
use rayon::prelude::*;

/// How the expected outcome is fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutcomeParams {
    /// Natural spline knots per continuous confounder (below 3: linear).
    pub knots: usize,
    /// Ridge penalty on the standardized columns (not the intercept).
    pub ridge: f64,
}

impl Default for OutcomeParams {
    fn default() -> Self {
        Self {
            knots: 5,
            ridge: 1.0,
        }
    }
}

/// An arm is fitted on its own only with at least this many training cells
/// per column; a thinner one takes the shared fit, as a fit there is noise.
const ARM_CELLS_PER_COLUMN: usize = 5;

/// The confounders' basis and what every fit on it shares.
#[derive(Debug, Clone)]
pub struct ExpectedOutcome {
    /// `[1, basis(W)]`, standardized over every cell (constant columns
    /// dropped).
    x: DMatrix<f64>,
    /// Per fold: `X'X` over its training rows, and the Cholesky factor of
    /// it penalized.
    folds: Vec<(DMatrix<f64>, Cholesky<f64, Dyn>)>,
    /// Each fold's test cells.
    test: Vec<Vec<usize>>,
    ridge: f64,
}

/// An outcome and its `X'y` over each fold's training cells.
pub struct Response<'a> {
    y: &'a [f64],
    xty: Vec<DVector<f64>>,
}

/// One fold's training cells, `eta` levels and the moments a fit needs.
struct Moments {
    /// `X'y` over the dense block.
    xty: DVector<f64>,
    /// `X'L` (dense × factor columns), `L'L` and `L'y`.
    xl: DMatrix<f64>,
    ll: DMatrix<f64>,
    ly: DVector<f64>,
}

impl ExpectedOutcome {
    /// The basis of `w` on `folds`.
    #[must_use]
    pub fn new(w: &DMatrix<f64>, folds_in: &Folds, params: OutcomeParams) -> Self {
        let OutcomeParams { knots, ridge } = params;
        let x = standardized(&natural_spline_basis(w, knots)).insert_column(0, 1.0);
        let total = x.tr_mul(&x);
        let folds = folds_in
            .test
            .par_iter()
            .map(|test| {
                let gram = &total - gram_of(&x, test);
                let chol = penalized(gram.clone(), ridge, 0)
                    .cholesky()
                    .expect("a ridge-penalized Gram matrix is positive definite");
                (gram, chol)
            })
            .collect();
        Self {
            x,
            folds,
            test: folds_in.test.clone(),
            ridge,
        }
    }

    /// An outcome `y` with what every fit of it shares: `X'y` over each
    /// fold's training cells, the whole `X'y` less the fold's.
    #[must_use]
    pub fn response<'a>(&self, y: &'a [f64]) -> Response<'a> {
        let dot = |cells: &mut dyn Iterator<Item = usize>| -> DVector<f64> {
            let cells: Vec<usize> = cells.collect();
            DVector::from_iterator(
                self.x.ncols(),
                self.x
                    .column_iter()
                    .map(|c| cells.iter().map(|&i| c[i] * y[i]).sum::<f64>()),
            )
        };
        let total = dot(&mut (0..y.len()));
        let xty = self
            .test
            .iter()
            .map(|t| &total - dot(&mut t.iter().copied()))
            .collect();
        Response { y, xty }
    }

    /// The shared expected outcome `m = E[Y | covariates]`, cross-fitted on
    /// `designs`' folds with their `eta` factors, of any outcome
    /// ([`SharedFits::predict`]): what every such fit shares, whatever its
    /// outcome, is computed here once per fold, the `eta` levels and the
    /// `eta` block's part of the solve.
    #[must_use]
    pub fn shared_fits<'a>(&'a self, designs: &'a FoldDesigns) -> SharedFits<'a> {
        let train = &designs.folds().train;
        let folds = (0..train.len())
            .into_par_iter()
            .map(|f| {
                let (lv_train, lv_test, nf) = designs.factor_levels(f);
                let eta = (nf > 0).then(|| {
                    let all: Vec<usize> = (0..train[f].len()).collect();
                    let (xl, ll) = self.eta_gram(&train[f], &all, &lv_train, nf);
                    let a_inv_xl = self.folds[f].1.solve(&xl);
                    let schur = penalized(ll - xl.tr_mul(&a_inv_xl), self.ridge, nf);
                    EtaBlock {
                        xl,
                        a_inv_xl,
                        schur: SpdFactor::new(schur),
                    }
                });
                SharedFold {
                    lv_train,
                    lv_test,
                    eta,
                }
            })
            .collect();
        SharedFits {
            eo: self,
            designs,
            folds,
        }
    }

    /// The expected outcome of each arm of exposure `a`, `(mu1, mu0)`,
    /// cross-fitted as [`ExpectedOutcome::shared`]. Where an arm has fewer
    /// than [`ARM_CELLS_PER_COLUMN`] training cells a column in a fold, it
    /// takes the shared fit there.
    #[must_use]
    pub fn per_arm(&self, r: &Response, a: &[bool], designs: &FoldDesigns) -> (Vec<f64>, Vec<f64>) {
        let shared = self.shared_fits(designs);
        let arm = |side: bool| {
            self.crossfit(designs, |f, train, levels, nf| {
                let rows: Vec<usize> = (0..train.len()).filter(|&t| a[train[t]] == side).collect();
                if rows.len() < ARM_CELLS_PER_COLUMN * (self.x.ncols() + nf) {
                    return shared.beta(f, r);
                }
                let m = self.moments(r.y, train, &rows, levels, nf);
                self.solve_arm(f, train, &rows, &m)
            })
        };
        (arm(true), arm(false))
    }

    /// Each cell's prediction by the coefficients `fit(fold, training cells,
    /// their eta levels, number of eta columns)` of its fold: the dense
    /// block's, then the eta columns'.
    fn crossfit<F>(&self, designs: &FoldDesigns, fit: F) -> Vec<f64>
    where
        F: Fn(usize, &[usize], &[Vec<u32>], usize) -> DVector<f64> + Sync,
    {
        let folds = designs.folds();
        let preds: Vec<Vec<f64>> = (0..folds.test.len())
            .into_par_iter()
            .map(|f| {
                let (lv_train, lv_test, nf) = designs.factor_levels(f);
                let beta = fit(f, &folds.train[f], &lv_train, nf);
                self.predict_fold(&folds.test[f], &lv_test, &beta)
            })
            .collect();
        self.scatter(designs, preds)
    }

    /// The predictions at fold cells `test`, whose `eta` levels are
    /// `lv_test`, of the coefficients `beta`: the dense block's, then the
    /// `eta` columns'.
    fn predict_fold(&self, test: &[usize], lv_test: &[Vec<u32>], beta: &DVector<f64>) -> Vec<f64> {
        let d = self.x.ncols();
        let mut pred = vec![0.0; test.len()];
        // down each column of the basis, as it is stored
        for (col, &b) in self.x.column_iter().zip(beta.iter()) {
            for (p, &i) in pred.iter_mut().zip(test) {
                *p += b * col[i];
            }
        }
        for lv in lv_test {
            for (p, &c) in pred.iter_mut().zip(lv) {
                if c > 0 {
                    *p += beta[d + c as usize - 1];
                }
            }
        }
        pred
    }

    /// Each fold's predictions, `preds`, put back at its test cells.
    fn scatter(&self, designs: &FoldDesigns, preds: Vec<Vec<f64>>) -> Vec<f64> {
        let mut out = vec![0.0; self.x.nrows()];
        for (test, p) in designs.folds().test.iter().zip(preds) {
            for (&i, v) in test.iter().zip(p) {
                out[i] = v;
            }
        }
        out
    }

    /// The moments over training cells `train[rows]`, whose `nf` eta columns
    /// are given per training row by `levels`.
    fn moments(
        &self,
        y: &[f64],
        train: &[usize],
        rows: &[usize],
        levels: &[Vec<u32>],
        nf: usize,
    ) -> Moments {
        let xty = DVector::from_iterator(
            self.x.ncols(),
            self.x
                .column_iter()
                .map(|c| rows.iter().map(|&r| c[train[r]] * y[train[r]]).sum::<f64>()),
        );
        let (xl, ll) = self.eta_gram(train, rows, levels, nf);
        let ly = eta_sums(y, train, rows, levels, nf);
        Moments { xty, xl, ll, ly }
    }

    /// `X'L` and `L'L` over training cells `train[rows]`, `L` the `nf` eta
    /// columns given per training row by `levels`: what does not depend on
    /// the outcome.
    fn eta_gram(
        &self,
        train: &[usize],
        rows: &[usize],
        levels: &[Vec<u32>],
        nf: usize,
    ) -> (DMatrix<f64>, DMatrix<f64>) {
        let mut xl = DMatrix::zeros(self.x.ncols(), nf);
        // down each column of the basis, as it is stored
        if nf > 0 {
            for (k, col) in self.x.column_iter().enumerate() {
                for &r in rows {
                    let v = col[train[r]];
                    for lv in levels {
                        if let Some(c) = (lv[r] as usize).checked_sub(1) {
                            xl[(k, c)] += v;
                        }
                    }
                }
            }
        }
        let mut ll = DMatrix::zeros(nf, nf);
        for &r in rows {
            for (a, lv) in levels.iter().enumerate() {
                let Some(c) = (lv[r] as usize).checked_sub(1) else {
                    continue;
                };
                ll[(c, c)] += 1.0;
                // a later factor's level on the same row
                for lv2 in &levels[a + 1..] {
                    if let Some(c2) = (lv2[r] as usize).checked_sub(1) {
                        ll[(c, c2)] += 1.0;
                        ll[(c2, c)] += 1.0;
                    }
                }
            }
        }
        (xl, ll)
    }

    /// The fit on the training cells `train[rows]` of fold `f`, their dense
    /// `X'X` from the smaller side.
    fn solve_arm(&self, f: usize, train: &[usize], rows: &[usize], m: &Moments) -> DVector<f64> {
        let (d, nf) = (self.x.ncols(), m.ly.len());
        let dense = if 2 * rows.len() <= train.len() {
            gram_of(&self.x, &rows.iter().map(|&r| train[r]).collect::<Vec<_>>())
        } else {
            let mut inside = vec![false; train.len()];
            for &r in rows {
                inside[r] = true;
            }
            let others: Vec<usize> = (0..train.len())
                .filter(|&r| !inside[r])
                .map(|r| train[r])
                .collect();
            &self.folds[f].0 - gram_of(&self.x, &others)
        };
        let mut g = DMatrix::zeros(d + nf, d + nf);
        g.view_mut((0, 0), (d, d)).copy_from(&dense);
        g.view_mut((0, d), (d, nf)).copy_from(&m.xl);
        g.view_mut((d, 0), (nf, d)).copy_from(&m.xl.transpose());
        g.view_mut((d, d), (nf, nf)).copy_from(&m.ll);
        let mut b = DVector::zeros(d + nf);
        b.rows_mut(0, d).copy_from(&m.xty);
        b.rows_mut(d, nf).copy_from(&m.ly);
        solve_spd(penalized(g, self.ridge, 0), &b)
    }
}

/// What every shared fit on one set of designs shares
/// ([`ExpectedOutcome::shared_fits`]): fitting another outcome on them costs
/// its `X'y` ([`ExpectedOutcome::response`]), its `eta` sums and the solves.
pub struct SharedFits<'a> {
    eo: &'a ExpectedOutcome,
    designs: &'a FoldDesigns,
    folds: Vec<SharedFold>,
}

/// One fold's `eta` levels (training and test cells) and `eta` block (none
/// without `eta`).
struct SharedFold {
    lv_train: Vec<Vec<u32>>,
    lv_test: Vec<Vec<u32>>,
    eta: Option<EtaBlock>,
}

/// A fold's `eta` columns `L`: `X'L`, the cached factor's `A^-1 X'L`, and
/// the factor of the penalized Schur complement `L'L - L'X A^-1 X'L`.
struct EtaBlock {
    xl: DMatrix<f64>,
    a_inv_xl: DMatrix<f64>,
    schur: SpdFactor,
}

impl SharedFits<'_> {
    /// The shared expected outcome of `r`, cross-fitted.
    #[must_use]
    pub fn predict(&self, r: &Response) -> Vec<f64> {
        let test = &self.designs.folds().test;
        let preds = (0..self.folds.len())
            .into_par_iter()
            .map(|f| {
                self.eo
                    .predict_fold(&test[f], &self.folds[f].lv_test, &self.beta(f, r))
            })
            .collect();
        self.eo.scatter(self.designs, preds)
    }

    /// Fold `f`'s fit of `r` on all its training cells: the cached factor of
    /// the dense block, the eta columns by their Schur complement.
    fn beta(&self, f: usize, r: &Response) -> DVector<f64> {
        let a_inv_b = self.eo.folds[f].1.solve(&r.xty[f]);
        let fold = &self.folds[f];
        let Some(eta) = &fold.eta else {
            return a_inv_b;
        };
        let train = &self.designs.folds().train[f];
        let nf = eta.xl.ncols();
        let all: Vec<usize> = (0..train.len()).collect();
        let ly = eta_sums(r.y, train, &all, &fold.lv_train, nf);
        let beta_f = eta.schur.solve(&(ly - eta.xl.tr_mul(&a_inv_b)));
        let beta_d = a_inv_b - &eta.a_inv_xl * &beta_f;
        let mut beta = DVector::zeros(beta_d.len() + nf);
        beta.rows_mut(0, beta_d.len()).copy_from(&beta_d);
        beta.rows_mut(beta_d.len(), nf).copy_from(&beta_f);
        beta
    }
}

/// `L'y` over training cells `train[rows]`, `L` the `nf` eta columns given
/// per training row by `levels`.
fn eta_sums(
    y: &[f64],
    train: &[usize],
    rows: &[usize],
    levels: &[Vec<u32>],
    nf: usize,
) -> DVector<f64> {
    let mut ly = DVector::zeros(nf);
    for &r in rows {
        for lv in levels {
            if let Some(c) = (lv[r] as usize).checked_sub(1) {
                ly[c] += y[train[r]];
            }
        }
    }
    ly
}

/// `g` with `ridge` added to its diagonal past the intercept (column 0), or
/// to all of it when `nf` (a block of eta columns only) is positive; the
/// intercept gets a tiny jitter.
fn penalized(mut g: DMatrix<f64>, ridge: f64, nf: usize) -> DMatrix<f64> {
    for a in 0..g.nrows() {
        g[(a, a)] += if a == 0 && nf == 0 { 1e-10 } else { ridge };
    }
    g
}

/// The factor of a symmetric positive (semi)definite matrix: Cholesky, else
/// LU.
enum SpdFactor {
    Cholesky(Cholesky<f64, Dyn>),
    Lu(LU<f64, Dyn, Dyn>),
}

impl SpdFactor {
    fn new(g: DMatrix<f64>) -> Self {
        match g.clone().cholesky() {
            Some(ch) => Self::Cholesky(ch),
            None => Self::Lu(g.lu()),
        }
    }

    /// `g^-1 b`, or zeros where `g` is singular.
    fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        match self {
            Self::Cholesky(ch) => ch.solve(b),
            Self::Lu(lu) => lu.solve(b).unwrap_or_else(|| DVector::zeros(b.len())),
        }
    }
}

/// `g^-1 b` for a symmetric positive (semi)definite `g`: Cholesky, else LU,
/// else zeros.
fn solve_spd(g: DMatrix<f64>, b: &DVector<f64>) -> DVector<f64> {
    SpdFactor::new(g).solve(b)
}

/// `X'X` over the rows `cells` of `x`.
fn gram_of(x: &DMatrix<f64>, cells: &[usize]) -> DMatrix<f64> {
    let sub = x.select_rows(cells);
    sub.tr_mul(&sub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::propensity_logistic::{eta_unit, FoldDesigns};
    use crate::peak_to_gene::test_data::{normal, rng};
    use std::sync::Arc;

    fn folds(n: usize, k: usize) -> Arc<Folds> {
        let label: Vec<usize> = (0..n).map(|i| i % k).collect();
        Arc::new(Folds::new(&label, k))
    }

    #[test]
    fn a_nonlinear_expected_outcome_is_learned_out_of_fold() {
        let n = 3000;
        let mut r = rng(3);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let truth: Vec<f64> = (0..n)
            .map(|i| (2.0 * w[(i, 0)]).sin() + 0.5 * w[(i, 1)].powi(2))
            .collect();
        let y: Vec<f64> = truth.iter().map(|t| t + 0.3 * normal(&mut r)).collect();
        let fo = folds(n, 5);
        let designs = FoldDesigns::new(&w, fo.clone());
        let spline = {
            let eo = ExpectedOutcome::new(
                &w,
                &fo,
                OutcomeParams {
                    knots: 5,
                    ridge: 1.0,
                },
            );
            eo.shared_fits(&designs).predict(&eo.response(&y))
        };
        let line = {
            let eo = ExpectedOutcome::new(
                &w,
                &fo,
                OutcomeParams {
                    knots: 0,
                    ridge: 1.0,
                },
            );
            eo.shared_fits(&designs).predict(&eo.response(&y))
        };
        let mse = |m: &[f64]| {
            m.iter()
                .zip(&truth)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / n as f64
        };
        assert!(mse(&spline) < 0.05, "spline {}", mse(&spline));
        assert!(mse(&line) > 0.3, "line {}", mse(&line));
    }

    #[test]
    fn each_arm_is_fitted_on_its_own_cells() {
        // y = 2 + w in arm 1, -1 - w in arm 0
        let n = 4000;
        let mut r = rng(5);
        let w = DMatrix::from_fn(n, 1, |_, _| normal(&mut r));
        let a: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if a[i] {
                    2.0 + w[(i, 0)]
                } else {
                    -1.0 - w[(i, 0)]
                }
            })
            .collect();
        let fo = folds(n, 4);
        let designs = FoldDesigns::new(&w, fo.clone());
        let (mu1, mu0) = {
            let eo = ExpectedOutcome::new(
                &w,
                &fo,
                OutcomeParams {
                    knots: 0,
                    ridge: 1e-6,
                },
            );
            eo.per_arm(&eo.response(&y), &a, &designs)
        };
        for i in 0..n {
            assert!((mu1[i] - (2.0 + w[(i, 0)])).abs() < 1e-3, "mu1 {i}");
            assert!((mu0[i] - (-1.0 - w[(i, 0)])).abs() < 1e-3, "mu0 {i}");
        }
    }

    #[test]
    fn eta_factors_enter_as_levels() {
        // y depends on w and on a 3-level eta
        let n = 3000;
        let mut r = rng(9);
        let w = DMatrix::from_fn(n, 1, |_, _| normal(&mut r));
        let eta: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| w[(i, 0)] + 2.0 * eta[i]).collect();
        let fo = folds(n, 5);
        let base = FoldDesigns::new(&w, fo.clone());
        let designs = base.with_etas(&[&eta], &[eta_unit(eta.iter().copied())], 8);
        let m = {
            let eo = ExpectedOutcome::new(
                &w,
                &fo,
                OutcomeParams {
                    knots: 0,
                    ridge: 1e-6,
                },
            );
            eo.shared_fits(&designs).predict(&eo.response(&y))
        };
        for i in 0..n {
            assert!((m[i] - y[i]).abs() < 1e-3, "cell {i}: {} vs {}", m[i], y[i]);
        }
    }

    #[test]
    fn the_schur_solve_is_the_full_solve() {
        let n = 1500;
        let mut r = rng(11);
        let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut r));
        let eta: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64).collect();
        let eta2: Vec<f64> = (0..n).map(|i| ((i * 3) % 4) as f64).collect();
        let y: Vec<f64> = (0..n).map(|_| normal(&mut r)).collect();
        let fo = folds(n, 3);
        let designs = FoldDesigns::new(&w, fo.clone()).with_etas(
            &[&eta, &eta2],
            &[
                eta_unit(eta.iter().copied()),
                eta_unit(eta2.iter().copied()),
            ],
            8,
        );
        let eo = ExpectedOutcome::new(
            &w,
            &fo,
            OutcomeParams {
                knots: 4,
                ridge: 0.5,
            },
        );
        let shared = eo.shared_fits(&designs);
        let response = eo.response(&y);
        for (f, train) in fo.train.iter().enumerate() {
            let (lv, _, nf) = designs.factor_levels(f);
            let all: Vec<usize> = (0..train.len()).collect();
            let m = eo.moments(&y, train, &all, &lv, nf);
            let (schur, full) = (shared.beta(f, &response), eo.solve_arm(f, train, &all, &m));
            assert!((schur - full).amax() < 1e-8, "fold {f}");
        }
    }
}
