//! SnapATAC's peak-gene pairs (Fang et al., Nat Commun 2021;
//! `predictGenePeakPair` in SnapATAC 1.0.0): each cis peak, binarized by
//! `makeBinary` (counts above the 99.9th percentile of the nonzero counts of
//! every peak set to 0, the rest to 1), regressed on the gene's expression by a
//! logistic `glm(peak ~ expression)` over the cells; the pair's score is
//! the coefficient of expression, its `z` the Wald z. SnapATAC's p-value is
//! `Pr(>|z|)` for `z > 0` and 1 otherwise: only a positive pair is a link.
//!
//! With one covariate and a 0/1 outcome, the peak enters the fit only
//! through the number of its open cells and their summed expression, and
//! every sum over cells is over the gene's expressed cells and a count of
//! the rest: a fit costs the peak's open cells and the gene's expressed
//! ones, not every cell.

use super::super::cell_counts::CellCounts;
use super::super::peak_exposures::SparseCounts;
use std::collections::BTreeMap;

/// `makeBinary`'s `outlier.filter`: the top share of nonzero counts set to 0.
const OUTLIER_FILTER: f64 = 1e-3;

/// R's `glm.control()`: the relative change in deviance that stops the fit,
/// and the most iterations.
const GLM_EPSILON: f64 = 1e-8;
const GLM_MAX_ITERATIONS: usize = 25;

/// Peaks read at a time for the cutoff.
const HISTOGRAM_BLOCK: usize = 1000;

/// `makeBinary`'s cutoff over the nonzero counts of the ATAC rows `rows`:
/// `max(1, quantile(counts, 1 - 1e-3))`, R's type-7 quantile.
pub fn make_binary_outlier_cutoff(counts: &CellCounts, rows: &[usize]) -> anyhow::Result<f64> {
    Ok(outlier_cutoff_of_histogram(&nonzero_count_histogram(
        counts, rows,
    )?))
}

/// Each cis peak's coefficient on the gene's `expression` (one value per
/// cell) and its Wald z, the peak binarized at `cutoff`; NaN for both where
/// expression is the same in every cell (R has no slope, and SnapATAC no
/// row).
#[must_use]
pub fn snapatac_gene_scores(
    expression: &[f64],
    peaks: &[&SparseCounts],
    cutoff: f64,
) -> (Vec<f64>, Vec<f64>) {
    let over_cells = ExpressionOverCells::new(expression);
    if over_cells.is_constant() {
        return (vec![f64::NAN; peaks.len()], vec![f64::NAN; peaks.len()]);
    }
    peaks
        .iter()
        .map(|p| {
            let (open, open_sum) = open_cell_sums(p, cutoff, expression);
            let (beta, se) = logistic_coefficient_and_standard_error(&over_cells, open, open_sum);
            (beta, beta / se)
        })
        .unzip()
}

/// The value histogram of the nonzero counts of `rows`, ascending, read a
/// block at a time.
fn nonzero_count_histogram(counts: &CellCounts, rows: &[usize]) -> anyhow::Result<Vec<(f64, u64)>> {
    let mut n: BTreeMap<u64, u64> = BTreeMap::new();
    for block in rows.chunks(HISTOGRAM_BLOCK) {
        for peak in counts.rows(block)? {
            for (_, v) in peak.nonzeros() {
                // non-negative, so the bits order as the values do
                *n.entry(v.to_bits()).or_default() += 1;
            }
        }
    }
    Ok(n.into_iter().map(|(b, k)| (f64::from_bits(b), k)).collect())
}

/// `max(1, quantile(1 - 1e-3))` of the values `hist` counts.
fn outlier_cutoff_of_histogram(hist: &[(f64, u64)]) -> f64 {
    r_quantile_type7(hist, 1.0 - OUTLIER_FILTER).max(1.0)
}

/// R's `quantile(x, p)` (type 7) of the values `hist` counts, ascending;
/// NaN when it counts none.
fn r_quantile_type7(hist: &[(f64, u64)], p: f64) -> f64 {
    let total: u64 = hist.iter().map(|&(_, n)| n).sum();
    if total == 0 {
        return f64::NAN;
    }
    let h = (total - 1) as f64 * p;
    let lo = h.floor() as u64;
    // the values at 0-based positions `lo` and `lo + 1`, in one walk
    let (mut below, mut above) = (f64::NAN, f64::NAN);
    let mut seen = 0;
    for &(v, n) in hist {
        seen += n;
        if below.is_nan() && lo < seen {
            below = v;
        }
        if lo + 1 < seen {
            above = v;
            break;
        }
    }
    if above.is_nan() {
        above = below;
    }
    below + (h - lo as f64) * (above - below)
}

/// A peak binarized by `makeBinary` (open where 0 < count <= `cutoff`): its
/// number of open cells and their summed `expression`.
fn open_cell_sums(peak: &SparseCounts, cutoff: f64, expression: &[f64]) -> (usize, f64) {
    peak.nonzeros()
        .filter(|&(_, v)| v > 0.0 && v <= cutoff)
        .fold((0, 0.0), |(k, s), (i, _)| (k + 1, s + expression[i]))
}

/// A gene's expression over the cells as the logistic fit sums it: the
/// cells where it is 0, counted, and the values of the rest.
struct ExpressionOverCells {
    zero_cells: f64,
    nonzero_values: Vec<f64>,
}

/// The sums over cells at one `(intercept, slope)`: of the fitted
/// probability `p`, of `p` times expression, of the weight `p (1 - p)`
/// times 1, expression and its square, and of `log(1 + e^eta)`.
#[derive(Clone, Copy)]
struct SumsOverCells {
    p: f64,
    p_x: f64,
    w: f64,
    w_x: f64,
    w_x2: f64,
    log1p_exp: f64,
}

impl ExpressionOverCells {
    fn new(expression: &[f64]) -> Self {
        let nonzero_values: Vec<f64> = expression.iter().copied().filter(|&v| v != 0.0).collect();
        Self {
            zero_cells: (expression.len() - nonzero_values.len()) as f64,
            nonzero_values,
        }
    }

    fn cells(&self) -> f64 {
        self.zero_cells + self.nonzero_values.len() as f64
    }

    /// The sums over cells of expression and of its square.
    fn sum_and_sum_of_squares(&self) -> (f64, f64) {
        self.nonzero_values
            .iter()
            .fold((0.0, 0.0), |(s, s2), &x| (s + x, s2 + x * x))
    }

    fn is_constant(&self) -> bool {
        match self.nonzero_values.split_first() {
            None => true,
            Some((&first, rest)) => self.zero_cells == 0.0 && rest.iter().all(|&v| v == first),
        }
    }

    fn sums_at(&self, intercept: f64, slope: f64) -> SumsOverCells {
        // (p, w, log(1 + e^eta)) at eta, stable for either sign
        let at = |eta: f64| {
            let e = (-eta.abs()).exp();
            let p = if eta >= 0.0 {
                1.0 / (1.0 + e)
            } else {
                e / (1.0 + e)
            };
            (p, e / ((1.0 + e) * (1.0 + e)), eta.max(0.0) + e.ln_1p())
        };
        let (p0, w0, l0) = at(intercept);
        let mut s = SumsOverCells {
            p: self.zero_cells * p0,
            p_x: 0.0,
            w: self.zero_cells * w0,
            w_x: 0.0,
            w_x2: 0.0,
            log1p_exp: self.zero_cells * l0,
        };
        for &x in &self.nonzero_values {
            let (p, w, l) = at(intercept + slope * x);
            s.p += p;
            s.p_x += p * x;
            s.w += w;
            s.w_x += w * x;
            s.w_x2 += w * x * x;
            s.log1p_exp += l;
        }
        s
    }
}

/// `glm(open ~ expression, binomial)`'s coefficient of expression and its
/// standard error, the peak open in `open` cells whose expression sums to
/// `open_sum`: R's `glm.fit`, step for step. It starts from
/// `mu = (y + 1/2) / 2`, whose weights are all `3/16`, so its first step is
/// least squares; each next step is Newton's (IRLS, for this model); it
/// stops as `glm.control()` stops it; and `summary.glm`'s standard error
/// is from the weights of the last step. Where the peak is open in no cell
/// or in every cell, R's slope tends to 0 and its standard error grows
/// without bound: 0 and infinity here, so z is 0 and p is 1; where the
/// information is singular, the standard error is infinite too.
fn logistic_coefficient_and_standard_error(
    over_cells: &ExpressionOverCells,
    open: usize,
    open_sum: f64,
) -> (f64, f64) {
    let (n, k) = (over_cells.cells(), open as f64);
    if k <= 0.0 || k >= n {
        return (0.0, f64::INFINITY);
    }
    let deviance =
        |b: [f64; 2], s: &SumsOverCells| -2.0 * (b[0] * k + b[1] * open_sum - s.log1p_exp);
    // the start: working response +-(log 3 + 4/3) on weights 3/16
    let start_weight = 3.0 / 16.0;
    let working = 3f64.ln() + 4.0 / 3.0;
    let (sum_x, sum_x2) = over_cells.sum_and_sum_of_squares();
    let mut weights = [
        start_weight * n,
        start_weight * sum_x,
        start_weight * sum_x2,
    ];
    let mut b = solve_2x2(
        weights,
        [
            start_weight * working * (2.0 * k - n),
            start_weight * working * (2.0 * open_sum - sum_x),
        ],
    );
    let mut sums = over_cells.sums_at(b[0], b[1]);
    let mut dev = deviance(b, &sums);
    let mut dev_old = -2.0 * n * 0.75f64.ln();
    let mut iterations = 1;
    while (dev - dev_old).abs() / (dev.abs() + 0.1) >= GLM_EPSILON
        && iterations < GLM_MAX_ITERATIONS
    {
        weights = [sums.w, sums.w_x, sums.w_x2];
        let step = solve_2x2(weights, [k - sums.p, open_sum - sums.p_x]);
        if !step.iter().all(|v| v.is_finite()) {
            break;
        }
        b = [b[0] + step[0], b[1] + step[1]];
        sums = over_cells.sums_at(b[0], b[1]);
        (dev_old, dev) = (dev, deviance(b, &sums));
        iterations += 1;
    }
    let det = weights[0] * weights[2] - weights[1] * weights[1];
    if !(det > 0.0 && det.is_finite()) {
        return (b[1], f64::INFINITY);
    }
    (b[1], (weights[0] / det).sqrt())
}

/// The solution of `[[a, b], [b, c]] v = rhs`, `[a, b, c]` being `m`; NaN
/// where it is singular.
fn solve_2x2(m: [f64; 3], rhs: [f64; 2]) -> [f64; 2] {
    let det = m[0] * m[2] - m[1] * m[1];
    if !(det > 0.0 && det.is_finite()) {
        return [f64::NAN; 2];
    }
    [
        (m[2] * rhs[0] - m[1] * rhs[1]) / det,
        (m[0] * rhs[1] - m[1] * rhs[0]) / det,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::propensity_logistic::{fit_logit, Design, LogitParams};
    use nalgebra::DMatrix;
    use std::sync::Arc;

    fn hist(v: &[f64]) -> Vec<(f64, u64)> {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let mut h: Vec<(f64, u64)> = Vec::new();
        for x in v {
            match h.last_mut() {
                Some((y, n)) if *y == x => *n += 1,
                _ => h.push((x, 1)),
            }
        }
        h
    }

    /// The fit of 0/1 `open` on `x`.
    fn fit(x: &[f64], open: &[f64]) -> (f64, f64) {
        let k = open.iter().filter(|&&o| o == 1.0).count();
        let s = x.iter().zip(open).map(|(x, o)| x * o).sum();
        logistic_coefficient_and_standard_error(&ExpressionOverCells::new(x), k, s)
    }

    /// R: `quantile(c(1,1,2,2,3,5,9), 0.9)` is 6.6, and of the counts
    /// below at 0.999, 6.943.
    #[test]
    fn the_quantile_is_rs_type_7() {
        assert!((r_quantile_type7(&hist(&[1., 1., 2., 2., 3., 5., 9.]), 0.9) - 6.6).abs() < 1e-12);
        let v = [
            1., 1., 1., 2., 1., 3., 1., 1., 7., 2., 1., 1., 4., 1., 1., 1., 1., 2., 1., 1.,
        ];
        assert!((r_quantile_type7(&hist(&v), 0.999) - 6.943).abs() < 1e-12);
        assert!((outlier_cutoff_of_histogram(&hist(&v)) - 6.943).abs() < 1e-12);
        assert_eq!(r_quantile_type7(&hist(&[4.0]), 0.5), 4.0);
        // never below 1
        assert_eq!(outlier_cutoff_of_histogram(&hist(&[1.0; 5])), 1.0);
        assert_eq!(outlier_cutoff_of_histogram(&hist(&[0.5, 0.5])), 1.0);
    }

    #[test]
    fn binarizing_drops_the_outliers_and_opens_the_rest() {
        let peak = SparseCounts::from_dense(&[0.0, 1.0, 3.0, 9.0, 2.0]).unwrap();
        let x = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert_eq!(open_cell_sums(&peak, 3.0, &x), (3, 20.0 + 30.0 + 50.0));
    }

    /// R: `summary(glm(y ~ x, family = binomial))$coefficients["x", ]`.
    #[test]
    fn the_effect_is_rs_glm() {
        let x = [0.0, 0.5, 1.2, 0.0, 2.0, 0.3, 1.5, 0.0, 0.8, 2.5, 0.0, 1.0];
        let y = [0., 0., 1., 0., 1., 0., 1., 0., 0., 1., 1., 0.];
        let (beta, se) = fit(&x, &y);
        assert!((beta - 2.351_809_802_542).abs() < 1e-6, "beta {beta}");
        assert!((se - 1.310_159_981_454).abs() < 1e-6, "se {se}");
        assert!((beta / se - 1.795_055_440_429).abs() < 1e-6);
    }

    /// The sums over expressed cells and a count of the rest give the dense
    /// logistic fit's coefficient.
    #[test]
    fn the_sparse_fit_is_the_dense_one() {
        let n = 400;
        let x: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    ((i * 37) % 11) as f64 / 4.0
                }
            })
            .collect();
        let open: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from((i * 7919) % 13 < 2 + (x[i] * 2.0) as usize)))
            .collect();
        let dense = DMatrix::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[i] });
        let params = LogitParams {
            ridge: 0.0,
            ..LogitParams::default()
        };
        let want = fit_logit(
            &Design::new(Arc::new(dense), &[], &[], &[]),
            &open,
            &params,
            None,
        );
        let (beta, _) = fit(&x, &open);
        assert!((beta - want[1]).abs() < 1e-6, "{beta} {}", want[1]);
    }

    /// Where expression separates the open cells from the closed, R's `glm`
    /// gives a large slope with a far larger standard error: z and p near 0
    /// and 1. Where expression is the same in every cell, R has no slope and
    /// SnapATAC no row: no score here.
    #[test]
    fn separation_has_z_0_and_constant_expression_no_score() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        // R: 47.2336652733 (115264.41), z 0.000409785329; its weights are
        // near 1e-20, where R's QR and the closed form round apart
        let (beta, se) = fit(&x, &[0., 0., 0., 1., 1., 1.]);
        assert!((beta - 47.233_665_273_3).abs() < 1e-3, "{beta} {se}");
        assert!((beta / se - 0.000_409_785_329).abs() < 1e-7, "{beta} {se}");
        let peak = SparseCounts::from_dense(&[0.0, 1.0, 0.0, 1.0]).unwrap();
        for x in [[2.0; 4], [0.0; 4]] {
            let (beta, z) = snapatac_gene_scores(&x, &[&peak], 5.0);
            assert!(beta[0].is_nan() && z[0].is_nan());
        }
    }

    /// A gene expressed in three cells, each open: the likelihood rises
    /// without end, and the fit stops where R's does. R:
    /// `summary(glm(y ~ x, binomial))` with `x` 0.7, 1.1 and 0.9 in cells 5,
    /// 900 and 1500 of 2000, `y` 1 there and in every 40th cell from 1.
    #[test]
    fn quasi_separation_stops_where_rs_glm_does() {
        let mut x = vec![0.0; 2000];
        let mut y = vec![0.0; 2000];
        for (i, v) in [(4, 0.7), (899, 1.1), (1499, 0.9)] {
            (x[i], y[i]) = (v, 1.0);
        }
        for i in (0..2000).step_by(40) {
            y[i] = 1.0;
        }
        let (beta, se) = fit(&x, &y);
        assert!((beta - 25.097_805_956_3).abs() < 1e-3, "beta {beta}");
        assert!(
            (beta / se - 0.027_835_620_2).abs() < 1e-4,
            "z {}",
            beta / se
        );
    }

    /// R's `glm` gives a peak open in no cell or in every cell, once
    /// binarized, a slope of 0 and p of 1.
    #[test]
    fn a_peak_open_in_every_cell_or_none_has_no_effect() {
        let x = [0.0, 1.0, 2.0, 3.0];
        for open in [[0.0; 4], [1.0; 4]] {
            let (beta, se) = fit(&x, &open);
            assert_eq!((beta, beta / se), (0.0, 0.0));
        }
    }
}
