//! One peak's break-point effects merged into one effect and one test:
//! approximate Bayes factor (Wakefield) weights for the effect, each ABF at
//! the z of the break point's own test (`Contrast::z_test`), and the
//! smallest of those tests' p-values, corrected for how many there are. The
//! joint Wald z of the break points is reported beside them.
//!
//! The Wald z (`z_wald`) is not the merged effect over its se: the weights
//! favour the break point with the larger |z|, which inflates that ratio
//! under the null. With one break point the two agree.

use super::effect_contrasts::{ij_cov, Contrast};
use super::permutation_tail::{bonferroni_z, normal_upper_quantile_ln};
use nalgebra::{DMatrix, DVector};
use statrs::function::gamma::{gamma_ur, ln_gamma};

/// `log ABF` of effect vs no effect for an estimate with variance `v` and
/// test `z`, under a `N(0, w0)` prior on the effect.
#[must_use]
pub fn log_abf(z: f64, v: f64, w0: f64) -> f64 {
    0.5 * (v / (v + w0)).ln() + 0.5 * z * z * w0 / (v + w0)
}

/// Weights `w_i ∝ exp(lw_i)`, summing to one; `None` when no weight is
/// finite.
#[must_use]
pub fn normalize_log_weights(lw: &[f64]) -> Option<Vec<f64>> {
    let mx = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return None;
    }
    let mut w: Vec<f64> = lw.iter().map(|&l| (l - mx).exp()).collect();
    let total: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= total);
    Some(w)
}

/// One peak's break points merged.
#[derive(Debug, Clone)]
pub struct Merged {
    pub theta: f64,
    pub var: f64,
    pub z_wald: f64,
    /// The peak's test of no effect, as the normal z of its p-value.
    pub z_test: f64,
    /// The peak's log ABF: the mean of its tested break points' ABFs (a
    /// uniform prior over them), `-inf` with none.
    pub log_bf: f64,
    /// ABF weight per input break point (0 for a dropped one).
    pub weights: Vec<f64>,
}

/// Merge the available break points (`None` = dropped): weights
/// `w_c ∝ ABF_c`, held fixed; `theta = sum w_c theta_c`; merged influence
/// function `psi = sum w_c psi_c`, so the IJ variance carries the break
/// points' covariance. `z_wald` is the joint Wald z of the break points with
/// a positive, finite variance, and `z_test` the largest of their tests',
/// corrected for how many the Wald test counts ([`bonferroni_z`]), both
/// with the sign of `theta`. With none, the peak gets `theta = 0`, infinite variance and
/// both 0.
#[must_use]
pub fn merge_break_points(cuts: &[Option<&Contrast>], w0: f64) -> Merged {
    let usable: Vec<Option<(&Contrast, f64)>> = cuts
        .iter()
        .map(|c| {
            c.map(|c| (c, c.ij_var()))
                .filter(|&(_, v)| v > 0.0 && v.is_finite())
        })
        .collect();
    let labf: Vec<f64> = usable
        .iter()
        .map(|u| u.map_or(f64::NEG_INFINITY, |(c, v)| log_abf(c.z_test, v, w0)))
        .collect();
    let Some(weights) = normalize_log_weights(&labf) else {
        return Merged {
            theta: 0.0,
            var: f64::INFINITY,
            z_wald: 0.0,
            z_test: 0.0,
            log_bf: f64::NEG_INFINITY,
            weights: vec![0.0; cuts.len()],
        };
    };
    let tested: Vec<(&Contrast, f64)> = usable.iter().flatten().copied().collect();
    let log_bf = log_mean_exp(labf.iter().copied().filter(|l| l.is_finite()));
    let (z_wald, distinct) = wald_z(&tested);
    let best = tested
        .iter()
        .map(|(c, _)| c.z_test.abs())
        .fold(0.0, f64::max);
    let mut psi = vec![0.0; tested[0].0.psi.len()];
    let mut theta = 0.0;
    for (u, &w) in usable.iter().zip(&weights) {
        if let Some((c, _)) = u {
            theta += w * c.theta;
            psi.iter_mut().zip(&c.psi).for_each(|(p, q)| *p += w * q);
        }
    }
    Merged {
        theta,
        var: ij_cov(&psi, &psi),
        z_wald: z_wald.copysign(theta),
        z_test: bonferroni_z(best, distinct).copysign(theta),
        log_bf,
        weights,
    }
}

/// `ln(mean(exp(l)))` of the values, `-inf` with none.
fn log_mean_exp(l: impl Iterator<Item = f64>) -> f64 {
    let l: Vec<f64> = l.collect();
    let mx = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return f64::NEG_INFINITY;
    }
    mx + (l.iter().map(|x| (x - mx).exp()).sum::<f64>() / l.len() as f64).ln()
}

/// `|z|` of the joint Wald test that every break point's effect is zero,
/// given each with its (positive, finite) IJ variance; their covariance comes
/// from the influence functions. Break points are taken by increasing
/// variance, and one nearly determined by those already taken (its variance
/// left over below `1e-8` of its own) is left out, so collinear break points
/// count once; also how many count.
fn wald_z(cuts: &[(&Contrast, f64)]) -> (f64, usize) {
    let mut order: Vec<usize> = (0..cuts.len()).collect();
    order.sort_by(|&a, &b| cuts[a].1.total_cmp(&cuts[b].1));
    // the covariance, rows and columns in `order`
    let m = cuts.len();
    let mut cov = DMatrix::zeros(m, m);
    for r in 0..m {
        cov[(r, r)] = cuts[order[r]].1;
        for c in 0..r {
            let v = ij_cov(&cuts[order[r]].0.psi, &cuts[order[c]].0.psi);
            cov[(r, c)] = v;
            cov[(c, r)] = v;
        }
    }
    let mut kept: Vec<usize> = Vec::new();
    for k in 0..m {
        let left = if kept.is_empty() {
            cov[(k, k)]
        } else {
            let a = cov.select_rows(&kept).select_columns(&kept);
            let b = cov.select_rows(&kept).column(k).into_owned();
            match a.cholesky() {
                Some(ch) => cov[(k, k)] - b.dot(&ch.solve(&b)),
                None => 0.0,
            }
        };
        if left > 1e-8 * cov[(k, k)] {
            kept.push(k);
        }
    }
    let sub = cov.select_rows(&kept).select_columns(&kept);
    let theta = DVector::from_iterator(kept.len(), kept.iter().map(|&k| cuts[order[k]].0.theta));
    let t = match sub.cholesky() {
        Some(ch) => theta.dot(&ch.solve(&theta)),
        None => 0.0,
    };
    (chi2_to_z(t, kept.len()), kept.len())
}

/// The largest |z| reported, so that an overflowing statistic stays finite.
pub const Z_MAX: f64 = 1e150;

/// `|z|` of the two-sided normal test with the same p-value as a chi-square
/// statistic `t` on `df` degrees of freedom; 0 for `t <= 0`, at most
/// [`Z_MAX`]. Valid in the far tail, beyond the range of `f64` p-values.
#[must_use]
pub fn chi2_to_z(t: f64, df: usize) -> f64 {
    if t <= 0.0 || t.is_nan() || df == 0 {
        return 0.0;
    }
    if df == 1 || t.is_infinite() {
        return t.sqrt().min(Z_MAX);
    }
    // two-sided: ln P(Z > z) = ln p - ln 2
    normal_upper_quantile_ln(ln_chi2_upper(t, df) - std::f64::consts::LN_2)
}

/// `ln P(X > t)` for `X ~ chi-square(df)`: the regularized upper incomplete
/// gamma `Q(df/2, t/2)`, by its asymptotic series where it underflows.
fn ln_chi2_upper(t: f64, df: usize) -> f64 {
    let (a, x) = (0.5 * df as f64, 0.5 * t);
    let q = gamma_ur(a, x);
    if q > 1e-280 {
        return q.ln();
    }
    // Gamma(a, x) ~ x^(a-1) e^-x (1 + (a-1)/x + (a-1)(a-2)/x^2 + ...)
    let mut term = 1.0;
    let mut series = 1.0;
    for k in 1..8 {
        term *= (a - k as f64) / x;
        series += term;
    }
    (a - 1.0) * x.ln() - x + series.ln() - ln_gamma(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::natto::effect_contrasts::{overlap_contrast, z_score};
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;

    fn contrast(theta: f64, psi: Vec<f64>) -> Contrast {
        Contrast::wald(theta, psi)
    }

    /// The break-point overlap contrasts, as the rounds make them, at 1, 2
    /// and 3 of a randomized count `D ~ Binomial(3, q)` (true propensities,
    /// no confounding) with `Y = effect(D) + N(0, 1)`: one expected outcome,
    /// `Y`'s mean, and its variance about it.
    fn count_contrasts(n: usize, q: f64, effect: fn(u8) -> f64, seed: u64) -> Vec<Contrast> {
        let mut r = rng(seed);
        let d: Vec<u8> = (0..n)
            .map(|_| (0..3).map(|_| u8::from(r.random::<f64>() < q)).sum())
            .collect();
        let y: Vec<f64> = d.iter().map(|&k| effect(k) + normal(&mut r)).collect();
        let mean = y.iter().sum::<f64>() / n as f64;
        let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let (m, v) = (vec![mean; n], vec![var; n]);
        (1..=3u8)
            .map(|tau| {
                // Pr(D >= tau)
                let e: f64 = (tau..=3)
                    .map(|k| {
                        let choose = [1.0, 3.0, 3.0, 1.0][k as usize];
                        choose * q.powi(i32::from(k)) * (1.0 - q).powi(3 - i32::from(k))
                    })
                    .sum();
                let a: Vec<bool> = d.iter().map(|&k| k >= tau).collect();
                overlap_contrast(&y, &a, &vec![e; n], (&m, &v), &vec![true; n])
            })
            .collect()
    }

    #[test]
    fn one_break_point_passes_through() {
        let c = contrast(0.5, vec![1.0, -1.0, 2.0, -2.0]);
        let m = merge_break_points(&[Some(&c), None], 0.04);
        assert_eq!(m.weights, vec![1.0, 0.0]);
        assert!((m.theta - 0.5).abs() < 1e-12);
        assert!((m.var - c.ij_var()).abs() < 1e-12);
        assert!((m.z_wald - z_score(c.theta, c.ij_var())).abs() < 1e-9);
        assert!((m.log_bf - log_abf(c.z_test, c.ij_var(), 0.04)).abs() < 1e-12);
        assert_eq!(m.z_test, c.z_test);
    }

    /// A peak's ABF is the mean of its break points' ABFs; with none, -inf.
    #[test]
    fn a_peaks_abf_is_the_mean_of_its_break_points() {
        let a = contrast(0.5, vec![1.0, -1.0, 2.0, -2.0]);
        let b = contrast(0.1, vec![2.0, -2.0, 1.0, -1.0]);
        let m = merge_break_points(&[Some(&a), Some(&b)], 0.04);
        let mean = 0.5
            * (log_abf(a.z_test, a.ij_var(), 0.04).exp()
                + log_abf(b.z_test, b.ij_var(), 0.04).exp());
        assert!((m.log_bf - mean.ln()).abs() < 1e-9);
        assert_eq!(
            merge_break_points(&[None, None], 0.04).log_bf,
            f64::NEG_INFINITY
        );
    }

    /// The evidence is the test's, not `theta` over its standard error; the
    /// test of several is the best one's, its p-value times their number.
    #[test]
    fn the_evidence_and_the_cutoff_read_each_break_points_test() {
        let tested = |z_test: f64| Contrast {
            z_test,
            ..contrast(0.5, vec![1.0, -1.0, 2.0, -2.0])
        };
        let (a, mut b) = (tested(-2.0), tested(3.0));
        b.psi = vec![1.0, 2.0, -1.0, -2.0];
        let one = merge_break_points(&[Some(&a)], 0.04);
        assert_eq!(one.log_bf, log_abf(2.0, a.ij_var(), 0.04));
        assert_eq!(one.z_test, 2.0);
        let two = merge_break_points(&[Some(&a), Some(&b), None], 0.04);
        assert_eq!(two.z_test, bonferroni_z(3.0, 2));
        assert!(two.weights[1] > two.weights[0]);
    }

    #[test]
    fn identical_break_points_count_once() {
        let c = contrast(0.2, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let m = merge_break_points(&[Some(&c), Some(&c), Some(&c)], 0.04);
        let zc = z_score(c.theta, c.ij_var());
        assert!((m.z_wald - zc).abs() < 1e-6, "{} vs {zc}", m.z_wald);
        assert_eq!(m.z_test, c.z_test);
    }

    #[test]
    fn a_degenerate_break_point_is_left_out() {
        let good = contrast(0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let flat = contrast(0.7, vec![0.0; 6]);
        let m = merge_break_points(&[Some(&good), Some(&flat)], 0.04);
        assert!((m.z_wald - z_score(good.theta, good.ij_var())).abs() < 1e-9);
        assert_eq!(merge_break_points(&[Some(&flat), None], 0.04).z_wald, 0.0);
        assert_eq!(merge_break_points(&[None, None], 0.04).z_wald, 0.0);
    }

    #[test]
    fn the_stronger_break_point_dominates() {
        let psi: Vec<f64> = (0..400)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let (strong, weak) = (contrast(0.5, psi.clone()), contrast(0.01, psi));
        let m = merge_break_points(&[Some(&strong), Some(&weak)], 0.04);
        assert!(m.weights[0] > 0.99, "{:?}", m.weights);
    }

    #[test]
    fn the_wald_z_and_the_test_are_calibrated_under_the_null() {
        let (z, test): (Vec<f64>, Vec<f64>) = (0..400)
            .map(|r| {
                let cs = count_contrasts(1_000, 0.35, |_| 0.0, 1_000 + r);
                let refs: Vec<Option<&Contrast>> = cs.iter().map(Some).collect();
                let m = merge_break_points(&refs, 0.04);
                (m.z_wald, m.z_test)
            })
            .unzip();
        let n = z.len() as f64;
        let mean_z2 = z.iter().map(|v| v * v).sum::<f64>() / n;
        let past = |z: &[f64]| z.iter().filter(|v| v.abs() > 1.96).count() as f64 / n;
        let (tail, test) = (past(&z), past(&test));
        assert!((0.85..1.15).contains(&mean_z2), "mean z^2 {mean_z2}");
        assert!((0.025..0.08).contains(&tail), "P(|z| > 1.96) {tail}");
        // the correction for three correlated tests is cautious
        assert!((0.01..0.06).contains(&test), "the test's {test}");
    }

    #[test]
    fn the_wald_z_and_the_test_keep_power_at_any_break_point() {
        for (what, effect) in [
            (
                "first",
                (|k| if k >= 1 { 0.3 } else { 0.0 }) as fn(u8) -> f64,
            ),
            ("last", |k| if k >= 3 { 0.6 } else { 0.0 }),
        ] {
            let cs = count_contrasts(4_000, 0.4, effect, 21);
            let best = cs
                .iter()
                .map(|c| z_score(c.theta, c.ij_var()).abs())
                .fold(0.0, f64::max);
            let refs: Vec<Option<&Contrast>> = cs.iter().map(Some).collect();
            let m = merge_break_points(&refs, 0.04);
            assert!(
                m.z_wald.abs() > 0.75 * best,
                "{what}: wald {} best {best}",
                m.z_wald
            );
            assert!(
                m.z_test > 0.75 * best,
                "{what}: test {} best {best}",
                m.z_test
            );
            assert!(m.theta > 0.0 && m.z_wald > 0.0, "{what}: sign");
        }
    }

    #[test]
    fn chi2_to_z_matches_normal_quantiles_and_the_far_tail() {
        assert_eq!(chi2_to_z(0.0, 2), 0.0);
        // an overflowing statistic is capped, not a panic
        assert_eq!(chi2_to_z(f64::INFINITY, 2), Z_MAX);
        assert_eq!(chi2_to_z(f64::INFINITY, 1), Z_MAX);
        // 1 df: |z| = sqrt(t)
        assert!((chi2_to_z(1.959964f64.powi(2), 1) - 1.959964).abs() < 1e-6);
        // 2 df: p = exp(-t/2); p = 0.05 is |z| = 1.959964
        assert!((chi2_to_z(-2.0 * 0.05f64.ln(), 2) - 1.959964).abs() < 1e-5);
        // 3 df at p = 0.05: t = 7.814728
        assert!((chi2_to_z(7.814728, 3) - 1.959964).abs() < 1e-4);
        // far tail: finite, increasing, close to sqrt(t), continuous at the switch
        for df in [2, 3, 4] {
            let z: Vec<f64> = (0..2_000)
                .map(|k| chi2_to_z(1_000.0 + k as f64, df))
                .collect();
            assert!(z.iter().all(|v| v.is_finite()), "df {df}");
            for w in z.windows(2) {
                assert!(
                    w[1] > w[0] && w[1] - w[0] < 0.05,
                    "df {df}: {} -> {}",
                    w[0],
                    w[1]
                );
            }
            assert!(
                (z[1_999] - 2_999f64.sqrt()).abs() < 0.3,
                "df {df}: {}",
                z[1_999]
            );
        }
    }
}
