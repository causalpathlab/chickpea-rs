//! The effect of one binary exposure on the outcome: the augmented
//! inverse-propensity-weighted (AIPW) contrast, with its influence function
//! and infinitesimal-jackknife (IJ) variance, over the cells whose
//! propensity overlaps.
//!
//! Per cell, with propensity `e = Pr(A = 1 | covariates)` and expected
//! outcomes `mu_a = E[Y | A = a, covariates]`, all cross-fitted:
//! `phi = mu1 - mu0 + A (y - mu1) / e - (1 - A)(y - mu0) / (1 - e)`, and
//! `theta = mean(phi)`. It is right when either `e` or the `mu_a` is, and
//! its bias is of the order of the product of their errors.
//!
//! With one expected outcome for both arms, `mu1 = mu0 = m = E[Y |
//! covariates]`, `phi = (A - e)(y - m) / (e (1 - e))`: under no effect of
//! the exposure `m` is each arm's expected outcome, so the test of no
//! effect keeps that product-of-errors bias even when `e` is poor. The
//! rounds select on it; the reported effects of selected peaks use per-arm
//! `mu_a`.

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, one per cell (0 where a cell was left out), mean zero; the
    /// IJ variance is `sum psi^2 / n^2`.
    pub psi: Vec<f64>,
}

impl Contrast {
    /// Infinitesimal-jackknife variance `n^-2 sum psi_i^2`.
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

/// The cells whose propensity is in `[trim, 1 - trim]`, and the fraction
/// left out. Leaving them out, rather than clipping their propensity,
/// changes the estimand to the cells where both arms are possible, and
/// keeps it honest.
#[must_use]
pub fn overlap(e: &[f64], trim: f64) -> (Vec<bool>, f64) {
    let keep: Vec<bool> = e.iter().map(|&v| v >= trim && v <= 1.0 - trim).collect();
    let out = keep.iter().filter(|&&k| !k).count();
    (keep, out as f64 / e.len().max(1) as f64)
}

/// AIPW contrast of outcome `y` between the exposed (`a`) and unexposed
/// cells over the cells `keep`, with propensities `e` and expected outcomes
/// `mu1`, `mu0` (the same slice for a shared one).
///
/// Influence function (`e` and `mu` held fixed, as under cross-fitting),
/// scaled to all `n` cells so contrasts over different kept cells share
/// [`ij_cov`]: `psi_i = (n / n_kept)(phi_i - theta)` on a kept cell, 0
/// elsewhere.
///
/// `theta` and `psi` are NaN when no cell is kept.
#[must_use]
pub fn aipw_contrast(
    y: &[f64],
    a: &[bool],
    e: &[f64],
    (mu1, mu0): (&[f64], &[f64]),
    keep: &[bool],
) -> Contrast {
    let n = y.len();
    assert!(
        [a.len(), e.len(), mu1.len(), mu0.len(), keep.len()]
            .iter()
            .all(|&l| l == n),
        "y, a, e, mu and keep differ in length"
    );
    let phi: Vec<f64> = (0..n)
        .map(|i| {
            if !keep[i] {
                return 0.0;
            }
            let aug = mu1[i] - mu0[i];
            if a[i] {
                aug + (y[i] - mu1[i]) / e[i]
            } else {
                aug - (y[i] - mu0[i]) / (1.0 - e[i])
            }
        })
        .collect();
    let kept = keep.iter().filter(|&&k| k).count() as f64;
    let theta = phi.iter().sum::<f64>() / kept;
    let scale = n as f64 / kept;
    let psi = phi
        .iter()
        .zip(keep)
        .map(|(&p, &k)| if k { scale * (p - theta) } else { 0.0 })
        .collect();
    Contrast { theta, psi }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::propensity_logistic::sigmoid;
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;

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
            c.mu1[i] = c.mu0[i] + effect;
            c.y[i] = if c.a[i] { c.mu1[i] } else { c.mu0[i] } + normal(&mut r);
        }
        c
    }

    fn all(n: usize) -> Vec<bool> {
        vec![true; n]
    }

    #[test]
    fn either_the_propensity_or_the_expected_outcome_removes_confounding() {
        let c = confounded(20_000, 2.0, 1.0, 7);
        let n = c.y.len();
        let zero = vec![0.0; n];
        let flat = vec![0.5; n];
        let check = |e: &[f64], mu: (&[f64], &[f64])| {
            let k = aipw_contrast(&c.y, &c.a, e, mu, &all(n));
            assert!(k.psi.iter().sum::<f64>().abs() < 1e-6);
            (k.theta, k.ij_var().sqrt())
        };
        // the right propensity, no expected outcome
        let (t, se) = check(&c.e, (&zero, &zero));
        assert!((t - 1.0).abs() < 4.0 * se, "theta {t} se {se}");
        // the right expected outcome, a wrong propensity
        let (t, se) = check(&flat, (&c.mu1, &c.mu0));
        assert!((t - 1.0).abs() < 4.0 * se, "theta {t} se {se}");
        // both wrong: confounded
        let (t, _) = check(&flat, (&zero, &zero));
        assert!(t > 2.0, "naive {t}");
    }

    #[test]
    fn dropping_either_term_loses_the_double_robustness() {
        let c = confounded(20_000, 2.0, 1.0, 8);
        let n = c.y.len();
        let flat = vec![0.5; n];
        // a wrong propensity with mu1 - mu0 alone (no residual term) is right
        // only because mu is; with the residuals alone (mu = 0) it is wrong
        let k = aipw_contrast(&c.y, &c.a, &flat, (&c.mu1, &c.mu0), &all(n));
        let zero = vec![0.0; n];
        let ipw = aipw_contrast(&c.y, &c.a, &flat, (&zero, &zero), &all(n));
        assert!((k.theta - 1.0).abs() < 0.1, "aipw {}", k.theta);
        assert!(
            (ipw.theta - 1.0).abs() > 1.0,
            "residuals alone {}",
            ipw.theta
        );
    }

    #[test]
    fn a_shared_expected_outcome_is_the_double_residual_score() {
        let c = confounded(500, 1.0, 0.0, 9);
        let n = c.y.len();
        let m: Vec<f64> = c.mu0.iter().map(|v| v + 0.1).collect();
        let k = aipw_contrast(&c.y, &c.a, &c.e, (&m, &m), &all(n));
        let phi: f64 = (0..n)
            .map(|i| {
                (f64::from(u8::from(c.a[i])) - c.e[i]) * (c.y[i] - m[i]) / (c.e[i] * (1.0 - c.e[i]))
            })
            .sum::<f64>()
            / n as f64;
        assert!((k.theta - phi).abs() < 1e-12);
    }

    #[test]
    fn the_expected_outcome_shrinks_the_standard_error() {
        let c = confounded(5000, 2.0, 1.0, 10);
        let n = c.y.len();
        let zero = vec![0.0; n];
        let with = aipw_contrast(&c.y, &c.a, &c.e, (&c.mu1, &c.mu0), &all(n));
        let without = aipw_contrast(&c.y, &c.a, &c.e, (&zero, &zero), &all(n));
        assert!(with.ij_var() < 0.5 * without.ij_var());
    }

    #[test]
    fn trimmed_cells_are_left_out_and_the_variance_is_theirs() {
        let e = [0.005, 0.3, 0.5, 0.999, 0.7, 0.4];
        let (keep, out) = overlap(&e, 0.01);
        assert_eq!(keep, [false, true, true, false, true, true]);
        assert!((out - 2.0 / 6.0).abs() < 1e-12);
        let y = [100.0, 1.0, 2.0, -100.0, 3.0, 4.0];
        let a = [true, false, true, false, true, false];
        let zero = [0.0; 6];
        let k = aipw_contrast(&y, &a, &e, (&zero, &zero), &keep);
        let kept: Vec<usize> = vec![1, 2, 4, 5];
        let ys: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
        let as_: Vec<bool> = kept.iter().map(|&i| a[i]).collect();
        let es: Vec<f64> = kept.iter().map(|&i| e[i]).collect();
        let sub = aipw_contrast(&ys, &as_, &es, (&[0.0; 4], &[0.0; 4]), &[true; 4]);
        assert!((k.theta - sub.theta).abs() < 1e-12);
        assert!((k.ij_var() - sub.ij_var()).abs() < 1e-12);
        assert_eq!(k.psi[0], 0.0);
    }

    #[test]
    fn a_randomized_null_has_unit_z_scale() {
        let reps = 300;
        let mut z2 = 0.0;
        for r in 0..reps {
            let mut g = rng(100 + r);
            let n = 500;
            let a: Vec<bool> = (0..n).map(|_| g.random::<f64>() < 0.3).collect();
            let y: Vec<f64> = (0..n).map(|_| normal(&mut g)).collect();
            let m = vec![y.iter().sum::<f64>() / n as f64; n];
            let c = aipw_contrast(&y, &a, &vec![0.3; n], (&m, &m), &all(n));
            z2 += c.theta * c.theta / c.ij_var();
        }
        let mean_z2 = z2 / reps as f64;
        assert!((0.8..1.2).contains(&mean_z2), "mean z^2 {mean_z2}");
    }
}
