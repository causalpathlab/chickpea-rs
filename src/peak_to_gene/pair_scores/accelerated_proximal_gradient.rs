//! FISTA: accelerated proximal gradient with backtracking and adaptive
//! (function-value) restart, for a composite objective `f(x) + g(x)` whose
//! `f` is smooth and whose `g` has a cheap proximal map. SCARlink's Poisson
//! model (`poisson_regression`) is fitted by it.
//!
//! Each iteration steps from the extrapolated point `y = x + m (x - x_prev)`
//! to `prox_{g / L}(y - grad f(y) / L)`, raising `L` until
//! `f(x+) <= f(y) + <grad f(y), x+ - y> + L/2 |x+ - y|^2`, so no Lipschitz
//! constant is needed; `f` may be infinite outside its domain, and such a
//! step only raises `L`. A step that does not lower `f + g` drops the
//! momentum and steps again from the better point.
//!
//! An objective may carry a linear image of its point (a linear predictor
//! `X w`): the extrapolated point's image is the same combination of the
//! two images, so it costs no product with `X`.

/// Halvings of the step one iteration tries.
const MAX_BACKTRACKS: usize = 60;

/// A composite objective `f(x) + g(x)`.
pub trait CompositeObjective {
    /// A quantity linear in `x` that `f` reads (`()` for none).
    type LinearImage: Extrapolate;
    /// The linear image of `x`.
    fn linear_image(&self, x: &[f64]) -> Self::LinearImage;
    /// `f(x)`, `image` being `x`'s: infinite outside its domain.
    fn smooth_value(&self, x: &[f64], image: &Self::LinearImage) -> f64;
    /// `f(x)` and its gradient.
    fn smooth_value_and_gradient(&self, x: &[f64], image: &Self::LinearImage) -> (f64, Vec<f64>);
    /// `g(x)`.
    fn nonsmooth_value(&self, x: &[f64]) -> f64;
    /// `prox_{step g}(v)`, in place.
    fn proximal_map(&self, v: &mut [f64], step: f64);
}

/// A point, or a linear image of one, extrapolated along the momentum.
pub trait Extrapolate: Clone {
    /// `self + m (self - prev)`.
    #[must_use]
    fn extrapolated(&self, prev: &Self, m: f64) -> Self;
}

impl Extrapolate for Vec<f64> {
    fn extrapolated(&self, prev: &Self, m: f64) -> Self {
        self.iter()
            .zip(prev)
            .map(|(&a, &b)| a + m * (a - b))
            .collect()
    }
}

impl Extrapolate for () {
    fn extrapolated(&self, _prev: &Self, _m: f64) -> Self {}
}

/// When the iterations stop.
#[derive(Debug, Clone, Copy)]
pub struct FistaParams {
    pub max_iter: usize,
    /// Stop when an iteration moves no coordinate by more than this,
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

/// A minimizer found.
#[derive(Debug)]
pub struct FistaSolution {
    pub x: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

/// Minimize `problem` from `start` (in the domain of `g`).
#[must_use]
pub fn minimize_by_fista<P: CompositeObjective>(
    problem: &P,
    start: Vec<f64>,
    params: &FistaParams,
) -> FistaSolution {
    let mut cur_image = problem.linear_image(&start);
    let mut f_cur = problem.smooth_value(&start, &cur_image) + problem.nonsmooth_value(&start);
    let mut cur = start;
    let mut prev = cur.clone();
    let mut prev_image = cur_image.clone();
    let mut t = 1.0_f64;
    let mut lip = 1.0_f64;
    let mut converged = false;
    let mut iterations = 0;
    for _ in 0..params.max_iter {
        iterations += 1;
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let m = (t - 1.0) / t_next;
        let ext = cur.extrapolated(&prev, m);
        let ext_image = cur_image.extrapolated(&prev_image, m);
        let (f_ext, grad) = problem.smooth_value_and_gradient(&ext, &ext_image);
        let finite = f_ext.is_finite() && grad.iter().all(|g| g.is_finite());
        lip *= 0.8;
        // the proximal step at `lip`, if it satisfies the descent rule
        let step_at = |lip: f64| {
            let mut cand: Vec<f64> = ext.iter().zip(&grad).map(|(&y, &g)| y - g / lip).collect();
            problem.proximal_map(&mut cand, 1.0 / lip);
            let image = problem.linear_image(&cand);
            let f_cand = problem.smooth_value(&cand, &image);
            let (mut lin, mut sq) = (0.0, 0.0);
            for ((&c, &y), &g) in cand.iter().zip(&ext).zip(&grad) {
                lin += g * (c - y);
                sq += (c - y) * (c - y);
            }
            let bound = f_ext + lin + 0.5 * lip * sq + 1e-12 * f_ext.abs();
            (f_cand.is_finite() && f_cand <= bound).then(|| {
                let f = f_cand + problem.nonsmooth_value(&cand);
                (cand, image, f)
            })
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
        let Some((next, next_image, f_next)) = next.filter(|(_, _, f)| *f <= f_cur) else {
            if m > 0.0 {
                prev.clone_from(&cur);
                prev_image.clone_from(&cur_image);
                t = 1.0;
                continue;
            }
            // a plain step that holds by the rule but not in the objective
            // is rounding at the minimum; one that fails holds nothing
            converged = found;
            break;
        };
        let step = next
            .iter()
            .zip(&cur)
            .fold(0.0_f64, |a, (n, c)| a.max((n - c).abs()));
        let scale = 1.0 + next.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        prev = std::mem::replace(&mut cur, next);
        prev_image = std::mem::replace(&mut cur_image, next_image);
        f_cur = f_next;
        t = t_next;
        if step <= params.tol * scale {
            converged = true;
            break;
        }
    }
    FistaSolution {
        x: cur,
        iterations,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `1/2 x'Ax - b'x + lambda |x|_1`, `A` symmetric positive definite.
    struct QuadraticLasso {
        a: Vec<Vec<f64>>,
        b: Vec<f64>,
        lambda: f64,
    }

    impl CompositeObjective for QuadraticLasso {
        type LinearImage = ();
        fn linear_image(&self, _x: &[f64]) {}
        fn smooth_value(&self, x: &[f64], image: &()) -> f64 {
            self.smooth_value_and_gradient(x, image).0
        }
        fn smooth_value_and_gradient(&self, x: &[f64], _image: &()) -> (f64, Vec<f64>) {
            let ax: Vec<f64> = self
                .a
                .iter()
                .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
                .collect();
            let value = x
                .iter()
                .zip(&ax)
                .zip(&self.b)
                .map(|((x, ax), b)| x * (0.5 * ax - b))
                .sum();
            let g = ax.iter().zip(&self.b).map(|(ax, b)| ax - b).collect();
            (value, g)
        }
        fn nonsmooth_value(&self, x: &[f64]) -> f64 {
            self.lambda * x.iter().map(|v| v.abs()).sum::<f64>()
        }
        fn proximal_map(&self, v: &mut [f64], step: f64) {
            for x in v {
                *x = x.signum() * (x.abs() - step * self.lambda).max(0.0);
            }
        }
    }

    fn solves_to(problem: &QuadraticLasso, want: &[f64]) {
        let s = minimize_by_fista(problem, vec![0.0; want.len()], &FistaParams::default());
        assert!(s.converged);
        for (got, want) in s.x.iter().zip(want) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    /// At `A = I` the optimum is the soft-threshold of `b`.
    #[test]
    fn it_finds_the_soft_threshold() {
        let a = (0..4)
            .map(|i| (0..4).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        let problem = QuadraticLasso {
            a,
            b: vec![3.0, -0.5, -2.0, 0.2],
            lambda: 1.0,
        };
        solves_to(&problem, &[2.0, 0.0, -1.0, 0.0]);
    }

    /// Coupled coordinates of either sign: at `A = [[2, 1], [1, 2]]`,
    /// `b = (3, -3)`, `lambda = 1/2` the optimum is `(2.5, -2.5)`
    /// (`A x - b + lambda sign(x) = 0`).
    #[test]
    fn it_solves_a_coupled_lasso_of_either_sign() {
        let problem = QuadraticLasso {
            a: vec![vec![2.0, 1.0], vec![1.0, 2.0]],
            b: vec![3.0, -3.0],
            lambda: 0.5,
        };
        solves_to(&problem, &[2.5, -2.5]);
    }
}
