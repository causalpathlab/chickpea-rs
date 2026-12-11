//! Poisson regression, fitted by FISTA (`accelerated_proximal_gradient`).
//! Its coefficients are held at or above 0 under a ridge penalty, as
//! SCARlink's are.
//!
//! The objective, as Keras' `poisson` loss with an `l2(alpha)` kernel
//! regularizer has it (SCARlink's model):
//!
//! `f(b, w) = (1/n) sum_i (exp(eta_i) - y_i eta_i) + alpha ||w||^2`,
//! `eta = b + X w`, subject to `w >= 0`; the intercept `b` is free and not
//! penalized. The ridge term is smooth, so it is in the gradient; the
//! proximal step is the projection `max(0, .)`. The exp link has no global
//! Lipschitz constant, so the step is found by backtracking. `X` is sparse
//! by columns: the cells with no nonzero all have `eta = b`, so they enter
//! as one term, and an evaluation costs one pass over the nonzeros and the
//! other cells.

use super::accelerated_proximal_gradient::{minimize_by_fista, CompositeObjective, FistaParams};
use super::sparse_columns::SparseColumns;

/// A fitted model.
#[derive(Debug, Clone, PartialEq)]
pub struct PoissonFit {
    pub intercept: f64,
    /// Non-negative, one per column.
    pub coef: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

impl PoissonFit {
    /// The fit with every coefficient 0: the intercept is the log of the
    /// mean of `y` (`None` when it has no positive value).
    #[must_use]
    pub fn null(y: &[f64], ncols: usize) -> Option<Self> {
        let mean = y.iter().sum::<f64>() / y.len().max(1) as f64;
        (mean > 0.0).then(|| Self {
            intercept: mean.ln(),
            coef: vec![0.0; ncols],
            iterations: 0,
            converged: false,
        })
    }
}

/// The problem: the cells with some nonzero, those with none summed into
/// one term, and the penalty.
struct NonNegativePoissonRidge {
    /// The cells with some nonzero, and their `y`.
    x: SparseColumns,
    y: Vec<f64>,
    /// Every cell; the cells with no nonzero and the sum of their `y`.
    n: f64,
    n_zero: f64,
    y_zero: f64,
    alpha: f64,
}

impl NonNegativePoissonRidge {
    fn new(x: &SparseColumns, y: &[f64], alpha: f64) -> Self {
        let mut some = vec![false; x.n];
        for (cells, _) in &x.cols {
            cells.iter().for_each(|&c| some[c as usize] = true);
        }
        let rows: Vec<usize> = (0..x.n).filter(|&i| some[i]).collect();
        let y_zero = (0..x.n).filter(|&i| !some[i]).map(|i| y[i]).sum();
        Self {
            y: rows.iter().map(|&i| y[i]).collect(),
            x: x.select_rows(&rows),
            n: x.n as f64,
            n_zero: (x.n - rows.len()) as f64,
            y_zero,
            alpha,
        }
    }

    /// The cells with no nonzero: their loss and its derivative in `b`.
    fn zero_cells(&self, b: f64) -> (f64, f64) {
        let mu = self.n_zero * b.exp();
        (mu - self.y_zero * b, mu - self.y_zero)
    }

    fn penalty(&self, w: &[f64]) -> f64 {
        self.alpha * w.iter().map(|w| w * w).sum::<f64>()
    }
}

/// The coordinates are the intercept, then the coefficients; the linear
/// image is the linear predictor on the cells with some nonzero.
impl CompositeObjective for NonNegativePoissonRidge {
    type LinearImage = Vec<f64>;

    fn linear_image(&self, x: &[f64]) -> Vec<f64> {
        self.x.linear(x[0], &x[1..])
    }

    fn smooth_value(&self, x: &[f64], eta: &Vec<f64>) -> f64 {
        let (b, w) = (x[0], &x[1..]);
        let loss: f64 = eta
            .iter()
            .zip(&self.y)
            .map(|(&e, &y)| e.exp() - y * e)
            .sum();
        (loss + self.zero_cells(b).0) / self.n + self.penalty(w)
    }

    /// One pass of `exp`.
    fn smooth_value_and_gradient(&self, x: &[f64], eta: &Vec<f64>) -> (f64, Vec<f64>) {
        let (b, w) = (x[0], &x[1..]);
        let (mut loss, mut gb) = self.zero_cells(b);
        let resid: Vec<f64> = eta
            .iter()
            .zip(&self.y)
            .map(|(&e, &y)| {
                let mu = e.exp();
                loss += mu - y * e;
                mu - y
            })
            .collect();
        gb += resid.iter().sum::<f64>();
        let mut grad = Vec::with_capacity(x.len());
        grad.push(gb / self.n);
        grad.extend(
            self.x
                .transpose_times(&resid)
                .iter()
                .zip(w)
                .map(|(dot, &w)| dot / self.n + 2.0 * self.alpha * w),
        );
        (loss / self.n + self.penalty(w), grad)
    }

    /// The constraint `w >= 0`: 0 on its set.
    fn nonsmooth_value(&self, _x: &[f64]) -> f64 {
        0.0
    }

    fn proximal_map(&self, v: &mut [f64], _step: f64) {
        for w in &mut v[1..] {
            *w = w.max(0.0);
        }
    }
}

/// Fit `y` (non-negative, one per cell of `x`) with penalty `alpha`, from
/// `start` (a warm start, such as the fit at a nearby `alpha`, or
/// [`PoissonFit::null`]).
#[must_use]
pub fn fit_poisson_regression(
    x: &SparseColumns,
    y: &[f64],
    alpha: f64,
    start: &PoissonFit,
    params: &FistaParams,
) -> PoissonFit {
    assert_eq!(x.n, y.len(), "a value per cell");
    assert_eq!(x.ncols(), start.coef.len(), "a start per column");
    let prob = NonNegativePoissonRidge::new(x, y, alpha);
    let mut x0 = Vec::with_capacity(start.coef.len() + 1);
    x0.push(start.intercept);
    x0.extend(start.coef.iter().map(|&w| w.max(0.0)));
    let mut solution = minimize_by_fista(&prob, x0, params);
    let coef = solution.x.split_off(1);
    PoissonFit {
        intercept: solution.x[0],
        coef,
        iterations: solution.iterations,
        converged: solution.converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::test_data::{rng, sparse_column};
    use rand::RngExt;

    /// Poisson draw by inversion (small rates).
    fn poisson(r: &mut rand::rngs::StdRng, mu: f64) -> f64 {
        let (mut k, mut p) = (0.0, (-mu).exp());
        let mut cdf = p;
        let u: f64 = r.random();
        while u > cdf && k < 1000.0 {
            k += 1.0;
            p *= mu / k;
            cdf += p;
        }
        k
    }

    /// `n` cells, `p` sparse columns in [0, 1], and counts from `b`, `w`.
    fn simulate(n: usize, p: usize, b: f64, w: &[f64], seed: u64) -> (SparseColumns, Vec<f64>) {
        let mut r = rng(seed);
        let cols: Vec<(Vec<u32>, Vec<f64>)> =
            (0..p).map(|_| sparse_column(&mut r, n, 0.3)).collect();
        let x = SparseColumns { n, cols };
        let mu = x.linear(b, w);
        let y = mu.iter().map(|&e| poisson(&mut r, e.exp())).collect();
        (x, y)
    }

    #[test]
    fn recovers_a_non_negative_model() {
        let w = [1.0, 0.0, 0.5, 0.0, 1.5];
        let (x, y) = simulate(20_000, 5, 0.2, &w, 1);
        let start = PoissonFit::null(&y, 5).unwrap();
        let fit = fit_poisson_regression(&x, &y, 0.0, &start, &FistaParams::default());
        assert!(fit.converged, "{} iterations", fit.iterations);
        assert!((fit.intercept - 0.2).abs() < 0.05, "{}", fit.intercept);
        for (j, (&got, &want)) in fit.coef.iter().zip(&w).enumerate() {
            assert!((got - want).abs() < 0.08, "w{j}: {got} vs {want}");
        }
    }

    #[test]
    fn a_negative_effect_is_held_at_zero_and_kkt_holds() {
        let w = [0.8, -1.0, 0.3];
        let (x, y) = simulate(10_000, 3, 0.5, &w, 2);
        let alpha = 0.01;
        let start = PoissonFit::null(&y, 3).unwrap();
        let fit = fit_poisson_regression(&x, &y, alpha, &start, &FistaParams::default());
        assert_eq!(fit.coef[1], 0.0);
        // KKT: zero gradient where w > 0, non-negative where w = 0, and in b
        let prob = NonNegativePoissonRidge::new(&x, &y, alpha);
        let point: Vec<f64> = std::iter::once(fit.intercept)
            .chain(fit.coef.iter().copied())
            .collect();
        let (_, grad) = prob.smooth_value_and_gradient(&point, &prob.linear_image(&point));
        let (gb, gw) = (grad[0], &grad[1..]);
        assert!(gb.abs() < 1e-4, "{gb}");
        for (j, (&w, &g)) in fit.coef.iter().zip(gw).enumerate() {
            if w > 0.0 {
                assert!(g.abs() < 1e-4, "w{j} = {w}: gradient {g}");
            } else {
                assert!(g > -1e-4, "w{j} = 0: gradient {g}");
            }
        }
    }

    #[test]
    fn a_larger_penalty_shrinks_and_a_warm_start_agrees() {
        let w = [1.0, 0.5];
        let (x, y) = simulate(5_000, 2, 0.0, &w, 3);
        let null = PoissonFit::null(&y, 2).unwrap();
        let params = FistaParams::default();
        let small = fit_poisson_regression(&x, &y, 1e-4, &null, &params);
        let big = fit_poisson_regression(&x, &y, 1.0, &null, &params);
        let norm = |f: &PoissonFit| f.coef.iter().map(|w| w * w).sum::<f64>();
        assert!(norm(&big) < norm(&small));
        let warm = fit_poisson_regression(&x, &y, 1e-4, &big, &params);
        for (a, b) in warm.coef.iter().zip(&small.coef) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn selecting_rows_renumbers_cells() {
        let x = SparseColumns {
            n: 4,
            cols: vec![(vec![0, 2, 3], vec![1.0, 2.0, 3.0])],
        };
        let sub = x.select_rows(&[1, 3]);
        assert_eq!(sub.n, 2);
        assert_eq!(sub.cols[0], (vec![1], vec![3.0]));
    }
}
