//! The R functions ArchR's peak-to-gene links rest on, as R computes them:
//! `quantile` (type 7), `trunc(rank(v)) / n` (`.getQuantiles`), per-cell
//! z-scores across dimensions (`.rowZscores`), `matrixStats::rowVars`,
//! the two-sided t test of a correlation and `p.adjust(method = "fdr")`.

use super::pearson_dense;
use super::scarlink::ranks;
use nalgebra::DMatrix;
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

/// R's `quantile(v, p)` (type 7): linear between the order statistics.
#[must_use]
pub fn r_quantile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * p;
    let (lo, frac) = (h.floor() as usize, h - h.floor());
    if lo + 1 < n {
        s[lo] + frac * (s[lo + 1] - s[lo])
    } else {
        s[n - 1]
    }
}

/// ArchR's `.getQuantiles`: `trunc(rank(v)) / length(v)`, ties ranked by
/// their average (R's `rank`).
#[must_use]
pub fn rank_quantiles(v: &[f64]) -> Vec<f64> {
    let n = v.len() as f64;
    ranks(v).into_iter().map(|r| r.trunc() / n).collect()
}

/// ArchR's `.scaleDims`: each row (cell) z-scored across its columns
/// (dimensions), with R's sample sd; no cap.
#[must_use]
pub fn row_z_scores(x: &DMatrix<f64>) -> DMatrix<f64> {
    let mut z = x.clone();
    for mut row in z.row_iter_mut() {
        let k = row.len() as f64;
        let mean = row.sum() / k;
        let sd = (row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (k - 1.0)).sqrt();
        row.iter_mut().for_each(|v| *v = (*v - mean) / sd);
    }
    z
}

/// `|cor(column, depth)|` of each column of `x` (ArchR's `corToDepth`).
#[must_use]
pub fn abs_cor_to_depth(x: &DMatrix<f64>, depth: &[f64]) -> Vec<f64> {
    x.column_iter()
        .map(|c| pearson_dense(c.as_slice(), depth).abs())
        .collect()
}

/// R's sample variance (`matrixStats::rowVars` of one row).
#[must_use]
pub fn sample_variance(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

/// ArchR's test of a correlation `r` over `n` groups: `t = r /
/// sqrt(max(1 - r², 1e-17) / (n - 2))`, two-sided on `n - 2` degrees of
/// freedom. Its p, and the signed normal `z` of that p.
#[must_use]
pub fn correlation_test(r: f64, n: usize) -> (f64, f64) {
    if !r.is_finite() || n < 3 {
        return (f64::NAN, f64::NAN);
    }
    let df = (n - 2) as f64;
    let t = r / ((1.0 - r * r).max(1e-17) / df).sqrt();
    let student = StudentsT::new(0.0, 1.0, df).expect("positive degrees of freedom");
    let p = 2.0 * student.cdf(-t.abs());
    let normal = Normal::standard();
    // the normal quantile of the same tail, signed as r
    let z = -normal.inverse_cdf((p / 2.0).max(f64::MIN_POSITIVE));
    (p, z.copysign(r))
}

/// R's `p.adjust(p, method = "fdr")` (Benjamini–Hochberg); NaN stays NaN
/// and is not counted.
#[must_use]
pub fn benjamini_hochberg(p: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..p.len()).filter(|&i| p[i].is_finite()).collect();
    let m = order.len() as f64;
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let mut q = vec![f64::NAN; p.len()];
    let mut running = 1.0f64;
    for (k, &i) in order.iter().enumerate() {
        let rank = m - k as f64;
        running = running.min(p[i] * m / rank);
        q[i] = running.min(1.0);
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_and_ranks_are_rs() {
        // quantile(c(1, 2, 4, 8), c(.02, .98)) = 1.06, 7.76
        let v = [4.0, 1.0, 8.0, 2.0];
        assert!((r_quantile(&v, 0.02) - 1.06).abs() < 1e-12);
        assert!((r_quantile(&v, 0.98) - 7.76).abs() < 1e-12);
        // trunc(rank(c(3, 1, 3, 2))) / 4: ranks 3.5, 1, 3.5, 2
        assert_eq!(
            rank_quantiles(&[3.0, 1.0, 3.0, 2.0]),
            [0.75, 0.25, 0.75, 0.5]
        );
    }

    #[test]
    fn the_correlation_test_and_fdr_are_rs() {
        // 2 * pt(-|t|, 8) with r = 0.5, n = 10: t = 1.632993, p = 0.1411133
        let (p, z) = correlation_test(0.5, 10);
        assert!((p - 0.141_113_3).abs() < 1e-6, "{p}");
        assert!((z - 1.471_658).abs() < 1e-6, "{z}");
        assert!(correlation_test(-0.5, 10).1 < 0.0);
        // p.adjust(c(0.01, 0.04, 0.03, 0.2), "fdr") = 0.04 0.0533 0.0533 0.2
        let q = benjamini_hochberg(&[0.01, 0.04, 0.03, f64::NAN, 0.2]);
        let want = [0.04, 0.16 / 3.0, 0.16 / 3.0, f64::NAN, 0.2];
        for (a, b) in q.iter().zip(want) {
            assert!(a.is_nan() && b.is_nan() || (a - b).abs() < 1e-12, "{q:?}");
        }
    }

    #[test]
    fn cells_are_z_scored_across_their_dimensions() {
        let x = DMatrix::from_row_slice(1, 3, &[1.0, 2.0, 3.0]);
        let z = row_z_scores(&x);
        assert!((z[(0, 0)] + 1.0).abs() < 1e-12 && z[(0, 1)].abs() < 1e-12);
    }
}
