//! SnapATAC2's peak-gene scores (Zhang et al., Nat Methods 2024;
//! `snapatac2.tl.add_regr_scores` with its default `method="elastic_net"`):
//! the gene's expression regressed on all its cis peaks' counts together
//! over the cells by scikit-learn's `ElasticNet(alpha=1, l1_ratio=0.5)`,
//! with an intercept and neither side scaled. Each pair's score is its
//! peak's coefficient, and the gene's fit is the model's R² on the same
//! cells (`regr.score`); there is no test, so no z.
//!
//! The objective, as scikit-learn writes it:
//!
//! `(1/2n) |y - b - X w|^2 + alpha l1_ratio |w|_1
//!   + alpha (1 - l1_ratio) / 2 |w|^2`.
//!
//! The intercept is not penalized, so it is `mean(y) - mean(X) w`, and the
//! rest is the same objective on centered `y` and `X`. That objective reads
//! the data only through the centered Gram matrix `X_c^T X_c / n` and
//! `X_c^T y_c / n`, a gene's cis peaks squared, so after one pass over the
//! peaks' nonzeros an iteration costs no pass over the cells. It is fitted
//! by FISTA (`accelerated_proximal_gradient`): the ridge term is smooth,
//! and the proximal step soft-thresholds the coefficients. scikit-learn
//! fits it by coordinate descent to a duality gap of `tol = 1e-4`; the
//! minimum is the same, here reached to a tighter tolerance. Where the fit
//! stops short, scikit-learn warns and keeps it, and so does this.

use super::super::peak_exposures::SparseCounts;
use super::accelerated_proximal_gradient::{minimize_by_fista, CompositeObjective, FistaParams};
use super::sparse_columns::SparseColumns;

/// SnapATAC2's `add_regr_scores` defaults: `alpha` and `l1_ratio`.
const SNAPATAC2_ALPHA: f64 = 1.0;
const SNAPATAC2_L1_RATIO: f64 = 0.5;

/// An elastic net's fit.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticNetFit {
    pub intercept: f64,
    pub coef: Vec<f64>,
    /// R² on the cells it was fitted on.
    pub r_squared: f64,
}

/// Each cis peak's coefficient in SnapATAC2's elastic net of the gene's
/// `expression` (one value per cell) on its `peaks`' counts, and the
/// gene's R². Where expression is the same in every cell, scikit-learn
/// fits every coefficient 0, and its R² of a perfect fit to a constant is
/// 1: so here too.
#[must_use]
pub fn snapatac2_gene_scores(expression: &[f64], peaks: &[&SparseCounts]) -> (Vec<f64>, f64) {
    if expression.iter().all(|&v| v == expression[0]) {
        return (vec![0.0; peaks.len()], 1.0);
    }
    let x = SparseColumns::from_counts(peaks, expression.len());
    let fit = fit_elastic_net(&x, expression, SNAPATAC2_ALPHA, SNAPATAC2_L1_RATIO);
    (fit.coef, fit.r_squared)
}

/// scikit-learn's `ElasticNet(alpha, l1_ratio)` of `y` on `x`, with an
/// intercept.
#[must_use]
pub fn fit_elastic_net(x: &SparseColumns, y: &[f64], alpha: f64, l1_ratio: f64) -> ElasticNetFit {
    let n = y.len() as f64;
    let y_mean = y.iter().sum::<f64>() / n;
    let y_centered: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    let x_means: Vec<f64> = x
        .cols
        .iter()
        .map(|(_, values)| values.iter().sum::<f64>() / n)
        .collect();
    let problem = CenteredElasticNet {
        gram: centered_gram(x, &x_means),
        // `X_c^T y_c = X^T y_c`, `y_c` summing to 0
        x_t_y: x
            .transpose_times(&y_centered)
            .iter()
            .map(|v| v / n)
            .collect(),
        y_t_y: y_centered.iter().map(|v| v * v).sum::<f64>() / n,
        l1: alpha * l1_ratio,
        l2: alpha * (1.0 - l1_ratio),
    };
    let params = FistaParams {
        max_iter: 10_000,
        tol: 1e-8,
    };
    let solution = minimize_by_fista(&problem, vec![0.0; x.ncols()], &params);
    if !solution.converged {
        log::warn!(
            "an elastic net stopped short of converging after {} iterations",
            solution.iterations
        );
    }
    let coef = solution.x;
    let intercept = y_mean - x_means.iter().zip(&coef).map(|(m, w)| m * w).sum::<f64>();
    let r_squared = problem.r_squared(&coef);
    ElasticNetFit {
        intercept,
        coef,
        r_squared,
    }
}

/// `X_c^T X_c / n`, row-major, `X_c` being `x` less its column `means`:
/// `(X^T X - n m m^T) / n`, `X^T X` from one scatter of each column.
fn centered_gram(x: &SparseColumns, means: &[f64]) -> Vec<f64> {
    let (n, p) = (x.n as f64, x.ncols());
    let mut gram = vec![0.0; p * p];
    let mut dense = vec![0.0; x.n];
    for (j, (cells_j, values_j)) in x.cols.iter().enumerate() {
        for (&c, &v) in cells_j.iter().zip(values_j) {
            dense[c as usize] = v;
        }
        for (k, (cells_k, values_k)) in x.cols.iter().enumerate().skip(j) {
            let dot: f64 = cells_k
                .iter()
                .zip(values_k)
                .map(|(&c, &v)| dense[c as usize] * v)
                .sum();
            let g = dot / n - means[j] * means[k];
            gram[j * p + k] = g;
            gram[k * p + j] = g;
        }
        for &c in cells_j {
            dense[c as usize] = 0.0;
        }
    }
    gram
}

/// The elastic net on centered `y` and `X`, over the coefficients alone,
/// through `G = X_c^T X_c / n`, `X_c^T y_c / n` and `y_c^T y_c / n`.
struct CenteredElasticNet {
    gram: Vec<f64>,
    x_t_y: Vec<f64>,
    y_t_y: f64,
    l1: f64,
    l2: f64,
}

impl CenteredElasticNet {
    /// R² at `w`: the residual is `y_c - X_c w`, the intercept taking up
    /// the means, so `|r|^2 / n = y_c^T y_c / n - 2 w^T X_c^T y_c / n + w^T G w`.
    fn r_squared(&self, w: &[f64]) -> f64 {
        let gw = self.linear_image(w);
        let (mut wy, mut wgw) = (0.0, 0.0);
        for ((&w, &xy), &g) in w.iter().zip(&self.x_t_y).zip(&gw) {
            wy += w * xy;
            wgw += w * g;
        }
        (2.0 * wy - wgw) / self.y_t_y
    }
}

/// The linear image is `G w`.
impl CompositeObjective for CenteredElasticNet {
    type LinearImage = Vec<f64>;

    fn linear_image(&self, w: &[f64]) -> Vec<f64> {
        self.gram
            .chunks_exact(w.len().max(1))
            .map(|row| row.iter().zip(w).map(|(g, w)| g * w).sum())
            .collect()
    }

    /// `|y_c - X_c w|^2 / 2n = (y_c^T y_c / n - 2 w^T X_c^T y_c / n + w^T G w) / 2`.
    fn smooth_value(&self, w: &[f64], gw: &Vec<f64>) -> f64 {
        let (mut wy, mut wgw, mut ww) = (0.0, 0.0, 0.0);
        for ((&w, &xy), &g) in w.iter().zip(&self.x_t_y).zip(gw) {
            wy += w * xy;
            wgw += w * g;
            ww += w * w;
        }
        0.5 * (self.y_t_y - 2.0 * wy + wgw) + 0.5 * self.l2 * ww
    }

    fn smooth_value_and_gradient(&self, w: &[f64], gw: &Vec<f64>) -> (f64, Vec<f64>) {
        let grad = gw
            .iter()
            .zip(&self.x_t_y)
            .zip(w)
            .map(|((g, xy), w)| g - xy + self.l2 * w)
            .collect();
        (self.smooth_value(w, gw), grad)
    }

    fn nonsmooth_value(&self, w: &[f64]) -> f64 {
        self.l1 * w.iter().map(|w| w.abs()).sum::<f64>()
    }

    fn proximal_map(&self, w: &mut [f64], step: f64) {
        let t = step * self.l1;
        for v in w {
            *v = v.signum() * (v.abs() - t).max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40 cells, 3 peaks: `X[i][j] = (7i + 3j) mod 5` where `(i + j) mod 3`
    /// is not 0, else 0; `y[i] = log1p((13 i) mod 9) + 0.3 X[i][0]`.
    fn data() -> (SparseColumns, Vec<f64>) {
        let n = 40;
        let value = |i: usize, j: usize| {
            if (i + j).is_multiple_of(3) {
                0.0
            } else {
                ((i * 7 + j * 3) % 5) as f64
            }
        };
        let cols = (0..3)
            .map(|j| {
                (0..n)
                    .filter(|&i| value(i, j) != 0.0)
                    .map(|i| (i as u32, value(i, j)))
                    .unzip()
            })
            .collect();
        let y = (0..n)
            .map(|i| (((i * 13) % 9) as f64).ln_1p() + 0.3 * value(i, 0))
            .collect();
        (SparseColumns { n, cols }, y)
    }

    /// scikit-learn 1.10: `ElasticNet(alpha, l1_ratio=0.5, tol=1e-12)` on
    /// the data above; its `intercept_`, `coef_` and `score`.
    #[test]
    fn the_fit_is_scikit_learns() {
        let (x, y) = data();
        for (alpha, b, w, r2) in [
            (
                1.0,
                1.597_523_944_438_140_6,
                [0.161_098_314_697_971_73, 0.0, 0.0],
                0.293_179_673_119_476_46,
            ),
            (
                0.05,
                1.366_317_110_497_671,
                [0.380_465_073_376_704_5, -0.050_931_992_373_191_806, 0.0],
                0.472_027_358_504_892_86,
            ),
        ] {
            let fit = fit_elastic_net(&x, &y, alpha, 0.5);
            assert!(
                (fit.intercept - b).abs() < 1e-6,
                "alpha {alpha}: b {}",
                fit.intercept
            );
            for (got, want) in fit.coef.iter().zip(w) {
                assert!((got - want).abs() < 1e-6, "alpha {alpha}: {:?}", fit.coef);
            }
            assert!(
                (fit.r_squared - r2).abs() < 1e-6,
                "alpha {alpha}: r2 {}",
                fit.r_squared
            );
        }
    }

    /// scikit-learn: `ElasticNet().fit(X, [1, 1, 1])` has `coef_` 0, and
    /// `r2_score` of a perfect fit to a constant is 1.
    #[test]
    fn a_gene_alike_in_every_cell_is_fitted_as_scikit_learn_fits_it() {
        let peak = SparseCounts::from_dense(&[0.0, 1.0, 2.0]).unwrap();
        assert_eq!(snapatac2_gene_scores(&[1.0; 3], &[&peak]), (vec![0.0], 1.0));
    }
}
