//! The effect of one binary exposure on the outcome, with its influence
//! function and infinitesimal-jackknife (IJ) variance, over the cells whose
//! propensity overlaps; the propensity `e = Pr(A = 1 | covariates)` and the
//! expected outcomes are cross-fitted.
//!
//! - [`overlap_contrast`], which the rounds select on and report: the
//!   partialling-out estimate with one expected outcome `m = E[Y |
//!   covariates]` for both arms, weighting each cell by `e (1 - e)`. Under
//!   no effect of the exposure `m` is each arm's expected outcome, so the
//!   test of no effect is right when either `e` or `m` is.
//! - [`augmented_overlap_contrast`], the check on the propensity of the
//!   peaks selected: the same overlap-weighted effect, from expected
//!   outcomes per arm `mu_a = E[Y | A = a, covariates]`. With `e` right it
//!   is right also when the effect differs from cell to cell; for an effect
//!   the same in every cell, when either `e` or the `mu_a` is.
//!
//! [`overlap_weights`] are the cells' weights in either, for the
//! diagnostics (effective cells, balance) to describe the same estimate.

use super::permutation_tail::permutation_z;

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, one per cell (0 where a cell was left out), whose `sum
    /// psi^2 / n^2` is the estimate's variance: the influence function (the
    /// IJ or sandwich variance), or for [`overlap_contrast`] its scale under
    /// no effect.
    pub psi: Vec<f64>,
    /// The test of no effect, as the normal z of its p-value: for
    /// [`overlap_contrast`] the permutation test's ([`permutation_z`]),
    /// right also where `theta` over its standard error is skewed; that
    /// ratio for the others.
    pub z_test: f64,
}

impl Contrast {
    /// An estimate tested by `theta` over its standard error.
    #[must_use]
    pub fn wald(theta: f64, psi: Vec<f64>) -> Self {
        let z_test = z_score(theta, ij_cov(&psi, &psi));
        Self { theta, psi, z_test }
    }

    /// The estimate's variance `n^-2 sum psi_i^2` (infinitesimal jackknife when
    /// `psi` is an influence function).
    #[must_use]
    pub fn ij_var(&self) -> f64 {
        ij_cov(&self.psi, &self.psi)
    }
}

/// Infinitesimal-jackknife covariance of two estimates with influence
/// functions `a` and `b` on the same samples: `n^-2 sum a_i b_i`.
#[must_use]
pub fn ij_cov(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (n * n)
}

/// `theta / sqrt(var)`, or 0 when the variance is not positive and finite.
#[must_use]
pub fn z_score(theta: f64, var: f64) -> f64 {
    if var > 0.0 && var.is_finite() {
        theta / var.sqrt()
    } else {
        0.0
    }
}

/// Panics unless every slice has `y`'s `n` cells.
fn assert_cells(n: usize, lens: &[usize]) {
    assert!(
        lens.iter().all(|&l| l == n),
        "a contrast's inputs differ in length: {lens:?}, y {n}"
    );
}

/// `psi` over all `n` cells: `scale * f(i)` on a cell in the overlap, 0
/// elsewhere, so contrasts over different overlaps share [`ij_cov`].
fn overlap_psi(in_overlap: &[bool], scale: f64, f: impl Fn(usize) -> f64) -> Vec<f64> {
    (0..in_overlap.len())
        .map(|i| if in_overlap[i] { scale * f(i) } else { 0.0 })
        .collect()
}

/// Each cell's weight in the overlap contrast's arm means: on a cell in the overlap
/// `1 - e` if exposed, `e` if not (each arm reweighted to the cells where
/// both arms are likely), 0 elsewhere.
#[must_use]
pub fn overlap_weights(a: &[bool], e: &[f64], in_overlap: &[bool]) -> Vec<f64> {
    (0..a.len())
        .map(|i| match (in_overlap[i], a[i]) {
            (false, _) => 0.0,
            (true, true) => 1.0 - e[i],
            (true, false) => e[i],
        })
        .collect()
}

/// Overlap-weighted contrast of outcome `y` between the exposed (`a`) and
/// unexposed cells over the cells `in_overlap`, with propensities `e`, one
/// expected outcome `m` for both arms, and the outcome's variance `v` about
/// `m` at each cell's covariates: the partialling-out estimate
/// `theta = sum (A - e)(y - m) / sum (A - e)^2`, which weights each cell's
/// contrast by `e (1 - e)` and never divides by a propensity.
///
/// Its variance is the one under no effect, where `y` varies about `m` as
/// `v` says in either arm: `psi_i = (A - e) sqrt(v) / J`, `J = sum_overlap
/// (A - e)^2 / n`. A variance from each cell's own residual (the sandwich)
/// ties the error to the estimate when the exposed cells are few and the
/// outcome mostly zero, and the null z skews negative. With this one the z
/// skews positive there, so `z_test` is the permutation test's. Its redraws
/// vary as the propensities say, `e (1 - e)`; where the exposure varies more
/// about them, as about a poor propensity, the sum is scaled down by the two
/// variances' ratio, so the test keeps its level when `m` is right and `e`
/// is not. It is never scaled up: that would only add the ratio's noise.
///
/// `theta` and `psi` are NaN when no cell in the overlap varies in `A - e`.
#[must_use]
pub fn overlap_contrast(
    y: &[f64],
    a: &[bool],
    e: &[f64],
    (m, v): (&[f64], &[f64]),
    in_overlap: &[bool],
) -> Contrast {
    let n = y.len();
    assert_cells(n, &[a.len(), e.len(), m.len(), v.len(), in_overlap.len()]);
    let ra = |i: usize| f64::from(a[i]) - e[i];
    let (mut num, mut den) = (0.0, 0.0);
    let (mut observed, mut redrawn) = (0.0, 0.0);
    let (mut kept_e, mut kept_r) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in (0..n).filter(|&i| in_overlap[i]) {
        let r = y[i] - m[i];
        num += ra(i) * r;
        den += ra(i) * ra(i);
        observed += ra(i) * ra(i) * v[i];
        redrawn += e[i] * (1.0 - e[i]) * v[i];
        kept_e.push(e[i]);
        kept_r.push(r);
    }
    let psi = overlap_psi(in_overlap, n as f64 / den, |i| ra(i) * v[i].sqrt());
    let as_redrawn = num * (redrawn / observed).sqrt().min(1.0);
    Contrast {
        theta: num / den,
        psi,
        z_test: permutation_z(as_redrawn, &kept_e, &kept_r),
    }
}

/// Overlap-weighted contrast of outcome `y` between the exposed (`a`) and
/// unexposed cells over the cells `in_overlap`, with propensities `e` and an
/// expected outcome per arm, `mu1` and `mu0`: the augmented estimate of the
/// effect averaged with weights `h = e (1 - e)`, the estimand of
/// [`overlap_contrast`] also when the effect differs from cell to cell
/// (Li, Morgan & Zaslavsky 2018).
///
/// Per cell in the overlap, `phi = h (mu1 - mu0) + A (1 - e)(y - mu1) - (1 - A) e (y -
/// mu0)`, the AIPW score weighted by `h`, and `theta = sum phi / sum h`:
/// right when either `e` or the `mu_a` is (the weights, so the estimand
/// when the effect varies, coming from `e`). Influence function (`e` and
/// `mu` held fixed, as under cross-fitting), the sandwich: `psi_i = (n /
/// sum h)(phi_i - h_i theta)` on a cell in the overlap, 0 elsewhere.
///
/// `theta` and `psi` are NaN when no cell in the overlap has a weight.
#[must_use]
pub fn augmented_overlap_contrast(
    y: &[f64],
    a: &[bool],
    e: &[f64],
    (mu1, mu0): (&[f64], &[f64]),
    in_overlap: &[bool],
) -> Contrast {
    let n = y.len();
    assert_cells(
        n,
        &[a.len(), e.len(), mu1.len(), mu0.len(), in_overlap.len()],
    );
    let h: Vec<f64> = (0..n)
        .map(|i| {
            if in_overlap[i] {
                e[i] * (1.0 - e[i])
            } else {
                0.0
            }
        })
        .collect();
    // the weights are 0 outside the overlap, and so then is every term
    let w = overlap_weights(a, e, in_overlap);
    let phi: Vec<f64> = (0..n)
        .map(|i| {
            let (mu, sign) = if a[i] { (mu1[i], 1.0) } else { (mu0[i], -1.0) };
            h[i] * (mu1[i] - mu0[i]) + sign * w[i] * (y[i] - mu)
        })
        .collect();
    let total: f64 = h.iter().sum();
    let theta = phi.iter().sum::<f64>() / total;
    let scale = n as f64 / total;
    let psi = (0..n).map(|i| scale * (phi[i] - h[i] * theta)).collect();
    Contrast::wald(theta, psi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::natto::overlap_rule::OverlapRule;
    use crate::peak_to_gene::propensity_logistic::sigmoid;
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;
    use statrs::statistics::Statistics;

    /// W -> A (through `e`) and W -> Y; true effect `effect`. Also the true
    /// expected outcomes.
    struct Confounded {
        y: Vec<f64>,
        a: Vec<bool>,
        e: Vec<f64>,
        mu1: Vec<f64>,
        mu0: Vec<f64>,
    }

    fn confounded(n: usize, w_to_y: f64, effect: f64, seed: u64) -> Confounded {
        confounded_by(n, w_to_y, |_| effect, seed)
    }

    /// As [`confounded`], with the effect `effect(w)` varying with the
    /// confounder.
    fn confounded_by(n: usize, w_to_y: f64, effect: impl Fn(f64) -> f64, seed: u64) -> Confounded {
        let mut r = rng(seed);
        let mut c = Confounded {
            y: vec![0.0; n],
            a: vec![false; n],
            e: vec![0.0; n],
            mu1: vec![0.0; n],
            mu0: vec![0.0; n],
        };
        for i in 0..n {
            let w = normal(&mut r);
            c.e[i] = sigmoid(1.2 * w);
            c.a[i] = r.random::<f64>() < c.e[i];
            c.mu0[i] = w_to_y * (w + w * w);
            c.mu1[i] = c.mu0[i] + effect(w);
            c.y[i] = if c.a[i] { c.mu1[i] } else { c.mu0[i] } + normal(&mut r);
        }
        c
    }

    fn all(n: usize) -> Vec<bool> {
        vec![true; n]
    }

    #[test]
    fn cells_outside_the_overlap_are_left_out_and_the_variance_is_theirs() {
        let e = [0.005, 0.3, 0.5, 0.999, 0.7, 0.4];
        let (in_overlap, out) = OverlapRule::default().cells_in_overlap(&e);
        assert_eq!(in_overlap, [false, true, true, false, true, true]);
        assert!((out - 2.0 / 6.0).abs() < 1e-12);
        let y = [100.0, 1.0, 2.0, -100.0, 3.0, 4.0];
        let a = [true, false, true, false, true, false];
        let (m, v) = ([0.0; 6], [1.0; 6]);
        let k = overlap_contrast(&y, &a, &e, (&m, &v), &in_overlap);
        let overlap: Vec<usize> = vec![1, 2, 4, 5];
        let ys: Vec<f64> = overlap.iter().map(|&i| y[i]).collect();
        let as_: Vec<bool> = overlap.iter().map(|&i| a[i]).collect();
        let es: Vec<f64> = overlap.iter().map(|&i| e[i]).collect();
        let sub = overlap_contrast(&ys, &as_, &es, (&[0.0; 4], &[1.0; 4]), &[true; 4]);
        assert!((k.theta - sub.theta).abs() < 1e-12);
        assert!((k.ij_var() - sub.ij_var()).abs() < 1e-12);
        assert_eq!(k.psi[0], 0.0);
    }

    /// `c`'s expected outcome over both arms, `E[Y | W] = mu0 + effect e`.
    fn marginal(c: &Confounded) -> Vec<f64> {
        (0..c.y.len())
            .map(|i| c.mu0[i] + (c.mu1[i] - c.mu0[i]) * c.e[i])
            .collect()
    }

    #[test]
    fn the_overlap_contrast_recovers_a_constant_effect() {
        let c = confounded(20_000, 2.0, 1.0, 11);
        let n = c.y.len();
        // about m, y varies by the effect's share e (1 - e) and the noise
        let v: Vec<f64> = c.e.iter().map(|e| 1.0 + e * (1.0 - e)).collect();
        let k = overlap_contrast(&c.y, &c.a, &c.e, (&marginal(&c), &v), &all(n));
        let se = k.ij_var().sqrt();
        assert!(
            (k.theta - 1.0).abs() < 4.0 * se,
            "theta {} se {se}",
            k.theta
        );
    }

    #[test]
    fn under_no_effect_either_nuisance_keeps_the_overlap_contrast_right() {
        let c = confounded(20_000, 2.0, 0.0, 12);
        let n = c.y.len();
        let m = marginal(&c);
        let (flat_e, flat_m) = (vec![0.5; n], vec![0.0; n]);
        // y's variance about m: the noise's, and about 0 also mu0's square
        let z = |e: &[f64], m: &[f64]| {
            let v: Vec<f64> = (0..n).map(|i| 1.0 + (c.mu0[i] - m[i]).powi(2)).collect();
            let k = overlap_contrast(&c.y, &c.a, e, (m, &v), &all(n));
            z_score(k.theta, k.ij_var())
        };
        assert!(z(&c.e, &flat_m).abs() < 4.0, "right e {}", z(&c.e, &flat_m));
        assert!(z(&flat_e, &m).abs() < 4.0, "right m {}", z(&flat_e, &m));
        assert!(
            z(&flat_e, &flat_m) > 10.0,
            "both wrong {}",
            z(&flat_e, &flat_m)
        );
    }

    #[test]
    fn a_randomized_null_has_unit_z_scale_in_the_overlap_contrast() {
        let reps = 300;
        let mut z2 = 0.0;
        for r in 0..reps {
            let mut g = rng(400 + r);
            let n = 500;
            let a: Vec<bool> = (0..n).map(|_| g.random::<f64>() < 0.1).collect();
            let y: Vec<f64> = (0..n).map(|_| normal(&mut g)).collect();
            let m = vec![y.iter().sum::<f64>() / n as f64; n];
            let c = overlap_contrast(&y, &a, &vec![0.1; n], (&m, &vec![1.0; n]), &all(n));
            z2 += c.theta * c.theta / c.ij_var();
        }
        let mean_z2 = z2 / reps as f64;
        assert!((0.8..1.2).contains(&mean_z2), "mean z^2 {mean_z2}");
    }

    /// Openness and expression both rise with `w^2`, which the propensity
    /// misses and the expected outcome has: the exposure varies more than
    /// the propensity says, and the test must not take that for an effect.
    #[test]
    fn a_poor_propensity_keeps_the_tests_level_when_the_outcome_is_right() {
        let (n, reps) = (1500, 1500);
        let mut g = rng(50);
        let w: Vec<f64> = (0..n).map(|_| normal(&mut g)).collect();
        let open: Vec<f64> = w
            .iter()
            .map(|w| sigmoid(-1.8 + 0.6 * (w * w - 1.0)))
            .collect();
        let m: Vec<f64> = w.iter().map(|w| 0.3 + 0.3 * w * w).collect();
        let e = vec![open.iter().mean(); n];
        let v: Vec<f64> = m.iter().map(|m| m * m).collect();
        let (mut z2, mut past) = (0.0, 0);
        for _ in 0..reps {
            let a: Vec<bool> = open.iter().map(|p| g.random::<f64>() < *p).collect();
            let y: Vec<f64> = (0..n).map(|i| m[i] * (1.0 + normal(&mut g))).collect();
            let z = overlap_contrast(&y, &a, &e, (&m, &v), &all(n)).z_test;
            z2 += z * z / f64::from(reps);
            past += u32::from(z.abs() > 3.0);
        }
        assert!((0.8..1.2).contains(&z2), "mean z^2 {z2}");
        assert!(past <= 12, "{past} of {reps} past 3, 4 expected");
    }

    #[test]
    fn a_rare_exposure_on_a_mostly_zero_outcome_keeps_the_null_z_centred() {
        // 4% of cells exposed, 5% with any expression: the exposed cells'
        // own residuals say little about their variance
        let reps = 2000;
        let (n, p_a, p_y) = (1000, 0.04, 0.05);
        let (mut sum, mut sum2) = (0.0, 0.0);
        for r in 0..reps {
            let mut g = rng(1000 + r);
            let a: Vec<bool> = (0..n).map(|_| g.random::<f64>() < p_a).collect();
            let y: Vec<f64> = (0..n)
                .map(|_| {
                    if g.random::<f64>() < p_y {
                        1.0 + 3.0 * g.random::<f64>()
                    } else {
                        0.0
                    }
                })
                .collect();
            let (mean, var) = (y.iter().mean(), y.iter().population_variance());
            let c = overlap_contrast(
                &y,
                &a,
                &vec![p_a; n],
                (&vec![mean; n], &vec![var; n]),
                &all(n),
            );
            let z = z_score(c.theta, c.ij_var());
            sum += z;
            sum2 += z * z;
        }
        let (mean_z, mean_z2) = (sum / reps as f64, sum2 / reps as f64);
        assert!(mean_z.abs() < 0.06, "mean z {mean_z}");
        assert!((0.9..1.1).contains(&mean_z2), "mean z^2 {mean_z2}");
    }

    /// The effect `1 + w^2` averaged with the true weights `e (1 - e)`.
    fn overlap_average(c: &Confounded) -> f64 {
        let h = |i: usize| c.e[i] * (1.0 - c.e[i]);
        let n = c.y.len();
        (0..n).map(|i| h(i) * (c.mu1[i] - c.mu0[i])).sum::<f64>() / (0..n).map(h).sum::<f64>()
    }

    #[test]
    fn the_augmented_overlap_contrast_estimates_the_overlap_contrasts_effect() {
        let c = confounded_by(40_000, 2.0, |w| 1.0 + w * w, 21);
        let n = c.y.len();
        let target = overlap_average(&c);
        let plain = (0..n).map(|i| c.mu1[i] - c.mu0[i]).sum::<f64>() / n as f64;
        assert!(
            plain - target > 0.3,
            "the two averages differ: {plain} vs {target}"
        );
        let k = augmented_overlap_contrast(&c.y, &c.a, &c.e, (&c.mu1, &c.mu0), &all(n));
        let se = k.ij_var().sqrt();
        assert!(
            (k.theta - target).abs() < 4.0 * se,
            "augmented {} vs {target}, se {se}",
            k.theta
        );
        let v: Vec<f64> = vec![1.0 + 2.0; n];
        let o = overlap_contrast(&c.y, &c.a, &c.e, (&marginal(&c), &v), &all(n));
        assert!(
            (o.theta - target).abs() < 4.0 * se,
            "overlap {} vs {target}",
            o.theta
        );
    }

    #[test]
    fn either_nuisance_keeps_the_augmented_overlap_contrast_right() {
        let c = confounded(20_000, 2.0, 1.0, 22);
        let n = c.y.len();
        let (flat_e, flat_mu) = (vec![0.5; n], vec![0.0; n]);
        for (what, e, (mu1, mu0)) in [
            ("right e", &c.e, (&flat_mu, &flat_mu)),
            ("right mu", &flat_e, (&c.mu1, &c.mu0)),
        ] {
            let k = augmented_overlap_contrast(&c.y, &c.a, e, (mu1, mu0), &all(n));
            let se = k.ij_var().sqrt();
            assert!(
                (k.theta - 1.0).abs() < 4.0 * se,
                "{what}: theta {} se {se}",
                k.theta
            );
        }
    }
}
