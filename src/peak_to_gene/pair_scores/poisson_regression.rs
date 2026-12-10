//! Poisson regression, fitted by FISTA: accelerated proximal gradient with
//! backtracking and adaptive (function-value) restart. Its coefficients
//! are held at or above 0 under a ridge penalty, as SCARlink's are.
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
//! as one term, and an iteration costs one pass over the nonzeros and the
//! other cells.

/// Cells × columns, sparse by columns: each column's nonzero cells and
/// values.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseColumns {
    pub n: usize,
    pub cols: Vec<(Vec<u32>, Vec<f64>)>,
}

impl SparseColumns {
    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }

    /// The cells `rows` (increasing), renumbered `0..rows.len()`.
    #[must_use]
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        let mut new_of = vec![u32::MAX; self.n];
        for (k, &r) in rows.iter().enumerate() {
            new_of[r] = k as u32;
        }
        let cols = self
            .cols
            .iter()
            .map(|(cells, values)| {
                cells
                    .iter()
                    .zip(values)
                    .filter(|(&c, _)| new_of[c as usize] != u32::MAX)
                    .map(|(&c, &v)| (new_of[c as usize], v))
                    .unzip()
            })
            .collect();
        Self {
            n: rows.len(),
            cols,
        }
    }

    /// `b + X w`, per cell.
    #[must_use]
    pub fn linear(&self, b: f64, w: &[f64]) -> Vec<f64> {
        let mut eta = vec![b; self.n];
        for ((cells, values), &wj) in self.cols.iter().zip(w) {
            if wj != 0.0 {
                for (&c, &v) in cells.iter().zip(values) {
                    eta[c as usize] += wj * v;
                }
            }
        }
        eta
    }
}

/// Halvings of the step one iteration tries.
const MAX_BACKTRACKS: usize = 60;

/// When the iterations stop.
#[derive(Debug, Clone, Copy)]
pub struct FistaParams {
    pub max_iter: usize,
    /// Stop when an iteration moves no coefficient by more than this,
    /// relative to the largest.
    pub tol: f64,
}

impl Default for FistaParams {
    fn default() -> Self {
        Self {
            max_iter: 500,
            tol: 1e-6,
        }
    }
}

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
struct Problem {
    /// The cells with some nonzero, and their `y`.
    x: SparseColumns,
    y: Vec<f64>,
    /// Every cell; the cells with no nonzero and the sum of their `y`.
    n: f64,
    n_zero: f64,
    y_zero: f64,
    alpha: f64,
}

/// A point: intercept, coefficients, and its linear predictor on the cells
/// with some nonzero.
#[derive(Clone)]
struct Point {
    b: f64,
    w: Vec<f64>,
    eta: Vec<f64>,
}

impl Problem {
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

    fn point(&self, b: f64, w: Vec<f64>) -> Point {
        let eta = self.x.linear(b, &w);
        Point { b, w, eta }
    }

    /// The cells with no nonzero: their loss and its derivative in `b`.
    fn zero_cells(&self, b: f64) -> (f64, f64) {
        let mu = self.n_zero * b.exp();
        (mu - self.y_zero * b, mu - self.y_zero)
    }

    fn penalty(&self, w: &[f64]) -> f64 {
        self.alpha * w.iter().map(|w| w * w).sum::<f64>()
    }

    fn objective(&self, p: &Point) -> f64 {
        let loss: f64 = p
            .eta
            .iter()
            .zip(&self.y)
            .map(|(&e, &y)| e.exp() - y * e)
            .sum();
        (loss + self.zero_cells(p.b).0) / self.n + self.penalty(&p.w)
    }

    /// The objective and its gradient in `b` and in `w`, from one pass of
    /// `exp`.
    fn objective_and_gradient(&self, p: &Point) -> (f64, f64, Vec<f64>) {
        let (mut loss, mut gb) = self.zero_cells(p.b);
        let resid: Vec<f64> = p
            .eta
            .iter()
            .zip(&self.y)
            .map(|(&e, &y)| {
                let mu = e.exp();
                loss += mu - y * e;
                mu - y
            })
            .collect();
        gb += resid.iter().sum::<f64>();
        let gw = self
            .x
            .cols
            .iter()
            .zip(&p.w)
            .map(|((cells, values), &w)| {
                let dot: f64 = cells
                    .iter()
                    .zip(values)
                    .map(|(&c, &v)| v * resid[c as usize])
                    .sum();
                dot / self.n + 2.0 * self.alpha * w
            })
            .collect();
        (loss / self.n + self.penalty(&p.w), gb / self.n, gw)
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
    let prob = Problem::new(x, y, alpha);
    let w0: Vec<f64> = start.coef.iter().map(|&w| w.max(0.0)).collect();
    let mut cur = prob.point(start.intercept, w0);
    let mut f_cur = prob.objective(&cur);
    let mut prev = cur.clone();
    let mut t = 1.0_f64;
    let mut lip = 1.0_f64;
    let mut converged = false;
    let mut iterations = 0;
    for _ in 0..params.max_iter {
        iterations += 1;
        // the extrapolated point; its linear predictor is the same
        // combination of theirs
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let m = (t - 1.0) / t_next;
        let ext = Point {
            b: cur.b + m * (cur.b - prev.b),
            w: combine(&cur.w, &prev.w, m),
            eta: combine(&cur.eta, &prev.eta, m),
        };
        let (f_ext, gb, gw) = prob.objective_and_gradient(&ext);
        let finite = f_ext.is_finite() && gb.is_finite() && gw.iter().all(|g| g.is_finite());
        lip *= 0.8;
        // the proximal step at `lip`, if it satisfies the descent rule
        let step_at = |lip: f64| {
            let b = ext.b - gb / lip;
            let w: Vec<f64> = ext
                .w
                .iter()
                .zip(&gw)
                .map(|(&w, &g)| (w - g / lip).max(0.0))
                .collect();
            let cand = prob.point(b, w);
            let f_cand = prob.objective(&cand);
            let (db, dw) = (cand.b - ext.b, diff(&cand.w, &ext.w));
            let lin = gb * db + gw.iter().zip(&dw).map(|(g, d)| g * d).sum::<f64>();
            let sq = db * db + dw.iter().map(|d| d * d).sum::<f64>();
            let bound = f_ext + lin + 0.5 * lip * sq + 1e-12 * f_ext.abs();
            (f_cand.is_finite() && f_cand <= bound).then_some((cand, f_cand))
        };
        let mut next = None;
        if finite {
            for _ in 0..MAX_BACKTRACKS {
                next = step_at(lip);
                if next.is_some() {
                    break;
                }
                lip *= 2.0;
            }
        }
        // a step that fails, or does not descend: with momentum, drop it
        // and step again from the better point; without, nothing is left
        let found = next.is_some();
        let Some((next, f_next)) = next.filter(|(_, f)| *f <= f_cur) else {
            if m > 0.0 {
                prev = cur.clone();
                t = 1.0;
                continue;
            }
            // a plain step that holds by the rule but not in the objective
            // is rounding at the minimum; one that fails holds nothing
            converged = found;
            break;
        };
        let step = (next.b - cur.b).abs().max(
            diff(&next.w, &cur.w)
                .iter()
                .fold(0.0, |a, d| a.max(d.abs())),
        );
        let scale = 1.0 + next.b.abs().max(next.w.iter().fold(0.0, |a, &w| a.max(w)));
        prev = std::mem::replace(&mut cur, next);
        f_cur = f_next;
        t = t_next;
        if step <= params.tol * scale {
            converged = true;
            break;
        }
    }
    PoissonFit {
        intercept: cur.b,
        coef: cur.w,
        iterations,
        converged,
    }
}

/// `a + m (a - b)`.
fn combine(a: &[f64], b: &[f64], m: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| a + m * (a - b)).collect()
}

fn diff(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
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
        let prob = Problem::new(&x, &y, alpha);
        let (_, gb, gw) = prob.objective_and_gradient(&prob.point(fit.intercept, fit.coef.clone()));
        assert!(gb.abs() < 1e-4, "{gb}");
        for (j, (&w, &g)) in fit.coef.iter().zip(&gw).enumerate() {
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
