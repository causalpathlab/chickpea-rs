//! The permutation test of no effect, without drawing.
//!
//! With no effect, a cell's exposure is independent of its expression given
//! the covariates. So redraw every cell's exposure from its propensity,
//! `A_i ~ Bern(e_i)`, keeping its residual `r_i = y_i - m_i`, and ask how
//! often `S = sum (A_i - e_i) r_i` gets as far out as it is. A few cells
//! with a large `r_i` make `S` skewed, and a normal z then has the wrong
//! tail. The redraws' own tail has a closed form close to exact, the
//! saddlepoint approximation (Barndorff-Nielsen's `r*`), from the cumulant
//! function of `S`: `K(t) = sum ln(1 - e_i + e_i exp(t r_i)) - t e_i r_i`.

use statrs::distribution::{Continuous, ContinuousCDF, Normal};

/// Up to this many of the redraws' standard deviations from 0, where `r*`
/// divides by nearly 0, [`permutation_z`] is the normal approximation. No
/// further out: on the short side of a skewed `S`, 1.3 can be the far tail.
const NEAR_ZERO: f64 = 0.1;

/// The permutation test's p-value as a normal z: the `z` whose normal tail
/// is the redraws' probability of a sum as far out as `s` on its side, with
/// the sign of `s`. `e` and `r` are the propensities and residuals of the
/// cells in `s`; 0 when no redraw varies.
#[must_use]
pub fn permutation_z(s: f64, e: &[f64], r: &[f64]) -> f64 {
    let var: f64 = e.iter().zip(r).map(|(e, r)| e * (1.0 - e) * r * r).sum();
    if !(var > 0.0 && var.is_finite()) {
        return 0.0;
    }
    // in units of the redraws' sd, and as an upper tail
    let unit = var.sqrt().copysign(s);
    let s = s / unit;
    if s <= NEAR_ZERO {
        return s.copysign(unit);
    }
    // a cell's closed and open weights at x = t r, the larger exponential
    // taken out
    let weights = |x: f64, e: f64| {
        let small = (-x.abs()).exp();
        if x > 0.0 {
            ((1.0 - e) * small, e)
        } else {
            (1.0 - e, e * small)
        }
    };
    // K' and K'' at t >= 0
    let slopes = |t: f64| {
        let t = t / unit;
        let (k1, k2) = e.iter().zip(r).fold((0.0, 0.0), |(k1, k2), (&e, &r)| {
            let (closed, open) = weights(t * r, e);
            let q = open / (closed + open);
            (k1 + (q - e) * r, k2 + q * (1.0 - q) * r * r)
        });
        (k1 / unit, k2 / var)
    };
    // K'(t) = s, by Newton's steps kept inside a bracket
    let (mut lo, mut hi) = (0.0, f64::INFINITY);
    let mut t = s;
    let (mut k1, mut k2) = slopes(t);
    for _ in 0..100 {
        let over = k1 - s;
        if over.abs() < 1e-6 * s {
            break;
        }
        if over < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let newton = t - over / k2;
        t = if newton > lo && newton < hi.min(4.0 * t) {
            newton
        } else if hi.is_finite() {
            0.5 * (lo + hi)
        } else {
            4.0 * t
        };
        (k1, k2) = slopes(t);
    }
    // ln P(S >= s) is at most K(t) - t s at any t >= 0 (Chernoff), and that
    // at the largest S the redraws can give, where r* fails
    let k0: f64 = e
        .iter()
        .zip(r)
        .map(|(&e, r)| {
            let x = t * r / unit;
            let (closed, open) = weights(x, e);
            (closed + open).ln() + x.max(0.0) - x * e
        })
        .sum();
    let bound = k0 - t * s;
    let at_least = normal_upper_quantile_ln(bound);
    let w = (-2.0 * bound).max(0.0).sqrt();
    let r_star = w + (t * k2.sqrt() / w).ln() / w;
    r_star.max(at_least).copysign(unit)
}

/// `|z|` of the smallest of `tests` p-values, given its `|z|`, corrected for
/// how many there were (Bonferroni).
#[must_use]
pub fn bonferroni_z(z: f64, tests: usize) -> f64 {
    if tests <= 1 {
        return z;
    }
    normal_upper_quantile_ln(ln_normal_upper(z) + (tests as f64).ln())
}

/// The two-sided p-value of a normal `z`.
#[must_use]
pub fn two_sided_p(z: f64) -> f64 {
    2.0 * Normal::standard().sf(z.abs())
}

/// `ln P(Z > z)`, `Z ~ N(0, 1)`, for `z >= 0`; valid far beyond the range
/// of `f64` probabilities.
fn ln_normal_upper(z: f64) -> f64 {
    let normal = Normal::standard();
    if z < 30.0 {
        return normal.sf(z).ln();
    }
    let z2 = z * z;
    normal.ln_pdf(z) - z.ln() + (1.0 - 1.0 / z2 + 3.0 / (z2 * z2)).ln()
}

/// `z >= 0` with `ln P(Z > z) = ln_tail`, `Z ~ N(0, 1)`, 0 from a half up;
/// valid far beyond the range of `f64` probabilities.
#[must_use]
pub fn normal_upper_quantile_ln(ln_tail: f64) -> f64 {
    if ln_tail > -700.0 {
        return -Normal::standard().inverse_cdf(ln_tail.exp().min(0.5));
    }
    let mut z = (-2.0 * ln_tail).sqrt();
    for _ in 0..50 {
        let step = (ln_normal_upper(z) - ln_tail) / (z + 1.0 / z);
        z += step;
        if step.abs() < 1e-12 * z {
            break;
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;

    /// Few cells, a few of them with most of the expression: unequal
    /// propensities and skewed residuals.
    fn skewed_cells() -> (Vec<f64>, Vec<f64>) {
        let mut g = rng(3);
        (0..18)
            .map(|i| {
                let large = if i % 4 == 0 { 2.5 } else { 0.0 };
                (
                    0.08 + 0.25 * g.random::<f64>(),
                    large + 0.6 * normal(&mut g),
                )
            })
            .unzip()
    }

    /// `S` of the exposures in the bits of `open`, and their probability.
    fn redraw(open: u32, e: &[f64], r: &[f64]) -> (f64, f64) {
        e.iter()
            .zip(r)
            .enumerate()
            .fold((0.0, 1.0), |(s, p), (i, (e, r))| {
                if open >> i & 1 == 1 {
                    (s + (1.0 - e) * r, p * e)
                } else {
                    (s - e * r, p * (1.0 - e))
                }
            })
    }

    /// Against every exposure the cells can have, with its probability: on
    /// both sides, down to 1e-6, where the normal tail is far off.
    #[test]
    fn the_tail_is_that_of_every_redraw_enumerated() {
        let (e, r) = skewed_cells();
        let mut all: Vec<(f64, f64)> = (0..1u32 << e.len()).map(|b| redraw(b, &e, &r)).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let sd = all.iter().map(|(s, p)| p * s * s).sum::<f64>().sqrt();
        let (mut worst, mut normal_worst, mut checked) = (0.0f64, 0.0f64, 0);
        for side in [1.0, -1.0] {
            if side < 0.0 {
                all.reverse();
            }
            // from the outermost S inwards: the probability of one further out
            let mut further = 0.0;
            for (k, &(s, p)) in all.iter().rev().enumerate() {
                let tail: f64 = further + 0.5 * p;
                further += p;
                if side * s / sd < 0.2 || !(1e-6..0.4).contains(&tail) || k % 50 != 0 {
                    continue;
                }
                let z = permutation_z(s, &e, &r);
                assert_eq!(z.signum(), side);
                let off = |z: f64| ((0.5 * two_sided_p(z)).log10() - tail.log10()).abs();
                worst = worst.max(off(z));
                normal_worst = normal_worst.max(off(s / sd));
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked} tails");
        assert!(worst < 0.15, "off by 10^{worst:.2}");
        assert!(
            normal_worst > 1.0,
            "the normal tail is off by 10^{normal_worst:.2}"
        );
    }

    /// A rarely open peak in a mostly-zero gene: few cells open where it is
    /// expressed is as far down as `S` gets, so one redraw in a hundred is
    /// within 1.5 sd of 0 there, where a normal tail says one in ten.
    #[test]
    fn the_short_side_of_a_sparse_gene_matches_drawn_exposures() {
        let mut g = rng(8);
        let n = 600;
        let y: Vec<f64> = (0..n)
            .map(|i| if i < 60 { normal(&mut g).exp() } else { 0.0 })
            .collect();
        let mean = y.iter().sum::<f64>() / n as f64;
        let r: Vec<f64> = y.iter().map(|y| y - mean).collect();
        let e = vec![0.06; n];
        let mut drawn: Vec<f64> = (0..20_000)
            .map(|_| {
                let open = r.iter().filter(|_| g.random::<f64>() < 0.06);
                open.sum::<f64>() - 0.06 * r.iter().sum::<f64>()
            })
            .collect();
        drawn.sort_by(f64::total_cmp);
        let sd = (drawn.iter().map(|s| s * s).sum::<f64>() / drawn.len() as f64).sqrt();
        let s = drawn[drawn.len() / 100];
        assert!(s / sd > -1.5, "{}", s / sd);
        let tail = 0.5 * two_sided_p(permutation_z(s, &e, &r));
        assert!((0.007..0.014).contains(&tail), "{tail}");
    }

    /// A sum further out is never less surprising, from where the normal
    /// approximation ends to the far tail.
    #[test]
    fn the_tail_shrinks_all_the_way_out() {
        let (e, r) = skewed_cells();
        let var: f64 = e.iter().zip(&r).map(|(e, r)| e * (1.0 - e) * r * r).sum();
        for side in [1.0, -1.0] {
            let z: Vec<f64> = (0..50)
                .map(|k| (NEAR_ZERO + 0.01 + 0.04 * f64::from(k)) * var.sqrt())
                .map(|s| side * permutation_z(side * s, &e, &r))
                .collect();
            assert!(z.windows(2).all(|w| w[1] >= w[0]), "side {side}: {z:?}");
        }
    }

    /// The largest sum the redraws can give has the probability of the one
    /// exposure that gives it.
    #[test]
    fn the_outermost_sum_has_its_exposures_probability() {
        let (e, r) = skewed_cells();
        let open = (0..r.len()).filter(|&i| r[i] > 0.0).map(|i| 1 << i).sum();
        let (s, p) = redraw(open, &e, &r);
        let tail = 0.5 * two_sided_p(permutation_z(s, &e, &r));
        assert!((tail / p - 1.0).abs() < 1e-2, "{tail:e} against {p:e}");
    }

    #[test]
    fn neither_the_scale_nor_the_side_matters() {
        let (e, r) = skewed_cells();
        let (s, _) = redraw(0b1_0001_0001, &e, &r);
        let z = permutation_z(s, &e, &r);
        assert!(z > 1.6, "{z}");
        for c in [1e-6, -1.0, -1e6] {
            let scaled: Vec<f64> = r.iter().map(|r| c * r).collect();
            let other = permutation_z(c * s, &e, &scaled);
            assert!((other - z.copysign(c)).abs() < 1e-6, "{other} against {z}");
        }
        // nothing varies
        assert_eq!(permutation_z(0.0, &e, &vec![0.0; r.len()]), 0.0);
        assert_eq!(permutation_z(0.0, &[], &[]), 0.0);
    }

    #[test]
    fn several_tests_multiply_the_p_value() {
        for z in [2.5, 5.0, 29.9, 60.0] {
            assert_eq!(bonferroni_z(z, 1), z);
            let m = bonferroni_z(z, 3);
            assert!((ln_normal_upper(m) - ln_normal_upper(z) - 3f64.ln()).abs() < 1e-5);
        }
        // at most 1
        assert_eq!(bonferroni_z(0.5, 4), 0.0);
        // the two forms of the tail meet
        assert!((ln_normal_upper(30.0 - 1e-9) - ln_normal_upper(30.0)).abs() < 1e-5);
        assert!((two_sided_p(-1.959_964) - 0.05).abs() < 1e-6);
    }
}
