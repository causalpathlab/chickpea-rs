//! The effect of one binary exposure on the outcome: the Hájek contrast of
//! the two arms' inverse-propensity-weighted means, with its influence
//! function and infinitesimal-jackknife (IJ) variance.
//!
//! It is the normalized AIPW estimator with constant arm regressions: each
//! arm's weights `A/e` and `(1 - A)/(1 - e)` are normalized to mean one, so
//! no outcome model is fitted. With the right propensity it is consistent
//! whatever the outcome's law (an outcome model only buys variance, and a
//! wrong one, as a cross-fitted linear ridge was on nonlinear confounding in
//! fqtl-rs NATTO's benchmark, inflates the null z).

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, mean zero; the IJ variance is `sum psi^2 / n^2`.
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

/// Hájek contrast `theta = m1 - m0` of outcome `y` between the exposed
/// (`a`) and unexposed samples, each weighted by its inverse propensity
/// (`e = Pr(A = 1 | covariates)`, cross-fitted):
/// `m1 = sum A y / e / sum A / e`, `m0` alike with `1 - A` and `1 - e`.
///
/// Influence function (propensities held fixed, as under cross-fitting),
/// with `s1 = mean(A/e)` and `s0 = mean((1 - A)/(1 - e))`:
/// `psi_i = (A_i/e_i)(y_i - m1)/s1 - ((1 - A_i)/(1 - e_i))(y_i - m0)/s0`.
///
/// Both arms must be non-empty, or `theta` and `psi` are NaN.
#[must_use]
pub fn hajek_contrast(y: &[f64], a: &[bool], e: &[f64]) -> Contrast {
    let n = y.len();
    assert!(a.len() == n && e.len() == n, "y, a and e differ in length");
    let (mut sw1, mut swy1, mut sw0, mut swy0) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        if a[i] {
            let w = 1.0 / e[i];
            sw1 += w;
            swy1 += w * y[i];
        } else {
            let w = 1.0 / (1.0 - e[i]);
            sw0 += w;
            swy0 += w * y[i];
        }
    }
    let (m1, m0) = (swy1 / sw1, swy0 / sw0);
    let (s1, s0) = (sw1 / n as f64, sw0 / n as f64);
    let psi = (0..n)
        .map(|i| {
            if a[i] {
                (y[i] - m1) / (e[i] * s1)
            } else {
                -(y[i] - m0) / ((1.0 - e[i]) * s0)
            }
        })
        .collect();
    Contrast {
        theta: m1 - m0,
        psi,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::propensity_logistic::sigmoid;
    use crate::peak_to_gene::test_data::{normal, rng};
    use rand::RngExt;

    /// W -> A (through `e`) and W -> Y; true effect `effect`.
    fn confounded(
        n: usize,
        w_to_y: f64,
        effect: f64,
        seed: u64,
    ) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
        let mut r = rng(seed);
        let (mut y, mut a, mut e) = (vec![0.0; n], vec![false; n], vec![0.0; n]);
        for i in 0..n {
            let w = normal(&mut r);
            e[i] = sigmoid(1.2 * w);
            a[i] = r.random::<f64>() < e[i];
            y[i] = w_to_y * w + if a[i] { effect } else { 0.0 } + normal(&mut r);
        }
        (y, a, e)
    }

    #[test]
    fn the_true_propensity_removes_confounding() {
        let (y, a, e) = confounded(20_000, 2.0, 1.0, 7);
        let c = hajek_contrast(&y, &a, &e);
        let se = c.ij_var().sqrt();
        assert!(
            (c.theta - 1.0).abs() < 4.0 * se,
            "theta {} se {se}",
            c.theta
        );
        assert!(c.psi.iter().sum::<f64>().abs() < 1e-6);
        let naive = hajek_contrast(&y, &a, &vec![0.5; y.len()]);
        assert!(naive.theta > 2.0, "naive {}", naive.theta);
    }

    #[test]
    fn a_constant_propensity_is_the_difference_in_means() {
        let y = [1.0, 2.0, 3.0, 10.0, 20.0];
        let a = [false, false, false, true, true];
        let c = hajek_contrast(&y, &a, &[0.4; 5]);
        assert!((c.theta - (15.0 - 2.0)).abs() < 1e-12);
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
            let c = hajek_contrast(&y, &a, &vec![0.3; n]);
            z2 += c.theta * c.theta / c.ij_var();
        }
        let mean_z2 = z2 / reps as f64;
        assert!((0.8..1.2).contains(&mean_z2), "mean z^2 {mean_z2}");
    }
}
