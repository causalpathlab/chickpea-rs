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
use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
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

    /// The shared expected outcome `m = E[Y | covariates]` of `r`,
    /// cross-fitted on `designs`' folds with their `eta` factors.
    #[must_use]
    pub fn shared(&self, r: &Response, designs: &FoldDesigns) -> Vec<f64> {
        self.crossfit(designs, |f, train, levels, nf| {
            self.fit_shared(r, f, train, levels, nf)
        })
    }

    /// The fit of fold `f` on all its training cells.
    fn fit_shared(
        &self,
        r: &Response,
        f: usize,
        train: &[usize],
        levels: &[Vec<u32>],
        nf: usize,
    ) -> DVector<f64> {
        let all: Vec<usize> = (0..train.len()).collect();
        let m = self.moments(r.y, train, &all, levels, nf, Some(&r.xty[f]));
        self.solve_shared(f, &m)
    }

    /// The expected outcome of each arm of exposure `a`, `(mu1, mu0)`,
    /// cross-fitted as [`ExpectedOutcome::shared`]. Where an arm has fewer
    /// than [`ARM_CELLS_PER_COLUMN`] training cells a column in a fold, it
    /// takes the shared fit there.
    #[must_use]
    pub fn per_arm(&self, r: &Response, a: &[bool], designs: &FoldDesigns) -> (Vec<f64>, Vec<f64>) {
        let arm = |side: bool| {
            self.crossfit(designs, |f, train, levels, nf| {
                let rows: Vec<usize> = (0..train.len()).filter(|&t| a[train[t]] == side).collect();
                if rows.len() < ARM_CELLS_PER_COLUMN * (self.x.ncols() + nf) {
                    return self.fit_shared(r, f, train, levels, nf);
                }
                let m = self.moments(r.y, train, &rows, levels, nf, None);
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
        let d = self.x.ncols();
        let preds: Vec<Vec<f64>> = (0..folds.test.len())
            .into_par_iter()
            .map(|f| {
                let (lv_train, lv_test, nf) = designs.factor_levels(f);
                let beta = fit(f, &folds.train[f], &lv_train, nf);
                let test = &folds.test[f];
                let mut pred = vec![0.0; test.len()];
                // down each column of the basis, as it is stored
                for (col, &b) in self.x.column_iter().zip(beta.iter()) {
                    for (p, &i) in pred.iter_mut().zip(test) {
                        *p += b * col[i];
                    }
                }
                for lv in &lv_test {
                    for (p, &c) in pred.iter_mut().zip(lv) {
                        if c > 0 {
                            *p += beta[d + c as usize - 1];
                        }
                    }
                }
                pred
            })
            .collect();
        let mut out = vec![0.0; self.x.nrows()];
        for (test, p) in folds.test.iter().zip(preds) {
            for (&i, v) in test.iter().zip(p) {
                out[i] = v;
            }
        }
        out
    }

    /// The moments over training cells `train[rows]`, whose `nf` eta columns
    /// are given per training row by `levels`; `X'y` is `xty` when given.
    fn moments(
        &self,
        y: &[f64],
        train: &[usize],
        rows: &[usize],
        levels: &[Vec<u32>],
        nf: usize,
        xty: Option<&DVector<f64>>,
    ) -> Moments {
        let d = self.x.ncols();
        let mut xl = DMatrix::zeros(d, nf);
        let xty = xty.cloned().unwrap_or_else(|| {
            DVector::from_iterator(
                d,
                self.x
                    .column_iter()
                    .map(|c| rows.iter().map(|&r| c[train[r]] * y[train[r]]).sum::<f64>()),
            )
        });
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
        let (mut ll, mut ly) = (DMatrix::zeros(nf, nf), DVector::zeros(nf));
        for &r in rows {
            for (a, lv) in levels.iter().enumerate() {
                let Some(c) = (lv[r] as usize).checked_sub(1) else {
                    continue;
                };
                ly[c] += y[train[r]];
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
        Moments { xty, xl, ll, ly }
    }

    /// The fit on every training cell of fold `f`: the cached factor of the
    /// dense block, the eta columns by their Schur complement.
    fn solve_shared(&self, f: usize, m: &Moments) -> DVector<f64> {
        let chol = &self.folds[f].1;
        let a_inv_b = chol.solve(&m.xty);
        let nf = m.ly.len();
        if nf == 0 {
            return a_inv_b;
        }
        let a_inv_xl = chol.solve(&m.xl);
        let schur = penalized(&m.ll - m.xl.tr_mul(&a_inv_xl), self.ridge, nf);
        let rhs = &m.ly - m.xl.tr_mul(&a_inv_b);
        let beta_f = solve_spd(schur, &rhs);
        let beta_d = a_inv_b - a_inv_xl * &beta_f;
        let mut beta = DVector::zeros(beta_d.len() + nf);
        beta.rows_mut(0, beta_d.len()).copy_from(&beta_d);
        beta.rows_mut(beta_d.len(), nf).copy_from(&beta_f);
        beta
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

/// `g` with `ridge` added to its diagonal past the intercept (column 0), or
/// to all of it when `nf` (a block of eta columns only) is positive; the
/// intercept gets a tiny jitter.
fn penalized(mut g: DMatrix<f64>, ridge: f64, nf: usize) -> DMatrix<f64> {
    for a in 0..g.nrows() {
        g[(a, a)] += if a == 0 && nf == 0 { 1e-10 } else { ridge };
    }
    g
}

/// `g^-1 b` for a symmetric positive (semi)definite `g`: Cholesky, else LU,
/// else zeros.
fn solve_spd(g: DMatrix<f64>, b: &DVector<f64>) -> DVector<f64> {
    match g.clone().cholesky() {
        Some(ch) => ch.solve(b),
        None => g.lu().solve(b).unwrap_or_else(|| DVector::zeros(b.len())),
    }
}

/// `X'X` over the rows `cells` of `x`.
fn gram_of(x: &DMatrix<f64>, cells: &[usize]) -> DMatrix<f64> {
    let sub = x.select_rows(cells);
    sub.tr_mul(&sub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::propensity_logistic::FoldDesigns;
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
            eo.shared(&eo.response(&y), &designs)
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
            eo.shared(&eo.response(&y), &designs)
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
        let designs = base.with_etas(&[&eta], 8);
        let m = {
            let eo = ExpectedOutcome::new(
                &w,
                &fo,
                OutcomeParams {
                    knots: 0,
                    ridge: 1e-6,
                },
            );
            eo.shared(&eo.response(&y), &designs)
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
        let designs = FoldDesigns::new(&w, fo.clone()).with_etas(&[&eta, &eta2], 8);
        let eo = ExpectedOutcome::new(
            &w,
            &fo,
            OutcomeParams {
                knots: 4,
                ridge: 0.5,
            },
        );
        for (f, train) in fo.train.iter().enumerate() {
            let (lv, _, nf) = designs.factor_levels(f);
            let all: Vec<usize> = (0..train.len()).collect();
            let m = eo.moments(&y, train, &all, &lv, nf, None);
            let (schur, full) = (eo.solve_shared(f, &m), eo.solve_arm(f, train, &all, &m));
            assert!((schur - full).amax() < 1e-8, "fold {f}");
        }
    }
}
