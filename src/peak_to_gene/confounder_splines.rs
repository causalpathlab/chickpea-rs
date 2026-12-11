//! Natural cubic spline bases of the confounders, so the propensity and the
//! expected outcome can bend with them.
//!
//! Each continuous column `x` of `W` becomes `x` plus `K - 2` truncated-power
//! terms of a natural cubic spline, with `K` knots at fixed quantiles of `x`
//! (cubic between the knots, linear beyond them; Hastie, Tibshirani and
//! Friedman, *Elements of Statistical Learning*, eq. 5.4–5.5). The knots
//! come from `W` alone, over every cell, never from an exposure, an outcome
//! or `eta`, so cross-fitting holds conditionally on the `W`s.
//!
//! A column with few distinct values (a batch indicator, say) stays as it
//! is, as does every column when `K < 3`.

use nalgebra::DMatrix;

/// Quantiles the knots sit at, by number of knots (ESL's choice for 3–5;
/// evenly spread beyond).
fn knot_quantiles(k: usize) -> Vec<f64> {
    match k {
        3 => vec![0.1, 0.5, 0.9],
        4 => vec![0.05, 0.35, 0.65, 0.95],
        5 => vec![0.05, 0.275, 0.5, 0.725, 0.95],
        _ => (0..k)
            .map(|i| 0.025 + 0.95 * i as f64 / (k - 1) as f64)
            .collect(),
    }
}

/// A column with at most this many distinct values is kept linear.
const MIN_DISTINCT: usize = 6;

/// The knots of column `x`: `k` quantiles, ties merged; none (linear) when
/// fewer than three distinct knots remain or the column has few values.
fn knots_of(x: &[f64], k: usize) -> Vec<f64> {
    if k < 3 {
        return Vec::new();
    }
    let mut v: Vec<f64> = x.to_vec();
    v.sort_by(f64::total_cmp);
    let distinct = v.windows(2).filter(|w| w[0] < w[1]).count() + usize::from(!v.is_empty());
    if distinct < MIN_DISTINCT {
        return Vec::new();
    }
    let last = v.len() - 1;
    let mut knots: Vec<f64> = knot_quantiles(k)
        .into_iter()
        .map(|q| v[((q * last as f64).round() as usize).min(last)])
        .collect();
    knots.dedup();
    if knots.len() < 3 {
        knots.clear();
    }
    knots
}

/// `(x - t)_+^3`.
fn cube_plus(x: f64, t: f64) -> f64 {
    let d = x - t;
    if d > 0.0 {
        d * d * d
    } else {
        0.0
    }
}

/// The natural spline basis of `w` with `k` knots a column: each column, then
/// the spline terms of each column that has knots. Columns `n × (q + terms)`.
#[must_use]
pub fn natural_spline_basis(w: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    let n = w.nrows();
    let knots: Vec<Vec<f64>> = w.column_iter().map(|c| knots_of(c.as_slice(), k)).collect();
    let extra: usize = knots.iter().map(|t| t.len().saturating_sub(2)).sum();
    let mut out = DMatrix::zeros(n, w.ncols() + extra);
    out.columns_mut(0, w.ncols()).copy_from(w);
    let mut c = w.ncols();
    for (j, t) in knots.iter().enumerate() {
        if t.is_empty() {
            continue;
        }
        let kk = t.len();
        let last = t[kk - 1];
        // scaled by the knots' spread squared, so the terms are of the order
        // of the column itself
        let scale = (last - t[0]).powi(2).max(f64::MIN_POSITIVE);
        // d_m(x) = ((x - t_m)_+^3 - (x - t_K)_+^3) / (t_K - t_m)
        let d = |x: f64, m: usize| (cube_plus(x, t[m]) - cube_plus(x, last)) / (last - t[m]);
        for m in 0..kk - 2 {
            for i in 0..n {
                let x = w[(i, j)];
                out[(i, c)] = (d(x, m) - d(x, kk - 2)) / scale;
            }
            c += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_continuous_column_gets_k_minus_2_terms_and_a_binary_one_none() {
        let n = 200;
        let w = DMatrix::from_fn(n, 2, |i, j| {
            if j == 0 {
                i as f64 / n as f64
            } else {
                (i % 2) as f64
            }
        });
        let b = natural_spline_basis(&w, 5);
        assert_eq!(b.ncols(), 2 + 3);
        assert_eq!(b.column(0), w.column(0));
        assert_eq!(b.column(1), w.column(1));
        assert_eq!(natural_spline_basis(&w, 0).ncols(), 2);
    }

    #[test]
    fn the_basis_is_linear_beyond_the_boundary_knots() {
        let n = 400;
        let w = DMatrix::from_fn(n, 1, |i, _| i as f64 / n as f64);
        let b = natural_spline_basis(&w, 5);
        // second differences vanish past the last knot (0.95)
        for c in 1..b.ncols() {
            let col = b.column(c);
            for i in (n - 15)..(n - 2) {
                let dd = col[i + 2] - 2.0 * col[i + 1] + col[i];
                assert!(dd.abs() < 1e-9, "column {c} row {i}: {dd}");
            }
            // and below the first (0.05): the terms are 0 there
            assert!(col.rows(0, 15).iter().all(|&v| v.abs() < 1e-12));
        }
    }

    /// R² of the least-squares fit of `y` on `[1, b]`.
    fn r2(b: &DMatrix<f64>, y: &DMatrix<f64>) -> f64 {
        let n = b.nrows();
        let mut design = DMatrix::from_element(n, b.ncols() + 1, 1.0);
        design.columns_mut(1, b.ncols()).copy_from(b);
        let beta = (design.transpose() * &design)
            .cholesky()
            .unwrap()
            .solve(&(design.transpose() * y));
        let resid = y - &design * beta;
        1.0 - resid.norm_squared() / y.map(|v| v - y.mean()).norm_squared()
    }

    #[test]
    fn a_smooth_curve_is_fitted_by_the_basis_and_not_by_the_line() {
        let n = 500;
        let x = DMatrix::from_fn(n, 1, |i, _| -2.0 + 4.0 * i as f64 / n as f64);
        let y = x.map(|v| v * v + (1.5 * v).sin());
        let (line, spline) = (r2(&x, &y), r2(&natural_spline_basis(&x, 5), &y));
        assert!(spline > 0.98, "spline R² {spline}");
        assert!(line < 0.6, "line R² {line}");
    }
}
