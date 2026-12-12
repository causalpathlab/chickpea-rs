//! `peak-to-gene scarlink`: SCARlink's gene model (Mitra et al., Nat Genet
//! 2024) over a gene's cis peaks in place of its 500 bp tiles, on the same
//! cells as the causal fine-mapping.
//!
//! As SCARlink does it (`run_model_cross_validation` in its `model.py`):
//!
//! - a quarter of the cells is held out for testing, and a gene zero in
//!   more than 90% of the training cells is skipped;
//! - on the training cells, a Poisson regression of the gene's counts per
//!   10^4 on its peaks' accessibility (each cell's counts over its ATAC
//!   depth, then each peak scaled by its largest value in the training
//!   cells), with non-negative coefficients under an L2 penalty `alpha`;
//! - for each `alpha` of SCARlink's grid, a model on each of 5 folds;
//!   `alpha` is the smallest with the best mean Spearman correlation on
//!   the folds left out (an `alpha` with a fold of no correlation is
//!   passed over, and a gene with no `alpha` above -1 is skipped);
//! - the gene's model is its 5 folds' models at that `alpha`, averaged
//!   (coefficients and intercept), not refit.
//!
//! The gene's fit is that model's Spearman correlation on the test cells
//! (SCARlink keeps genes above 0.1). A peak's score is its mean absolute
//! Shapley value over the training cells, on the log rate:
//! `|w_j (x_ij - mean_j)|`, exact for a model linear in the log rate; its
//! `z` is standardized over the gene's peaks. SCARlink's Shapley values
//! are signed means within each cell type, with a Wilcoxon test of each
//! tile; without cell types a signed mean over all cells is 0 by
//! construction, so this is the marginal score of absolute values. SCARlink
//! fits by Adam for 20 epochs; here FISTA runs to convergence. No
//! confounder enters.

use super::accelerated_proximal_gradient::FistaParams;
use super::poisson_regression::{fit_poisson_regression, PoissonFit};
use super::sparse_columns::SparseColumns;
use crate::peak_to_gene::propensity_logistic::Folds;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use statrs::statistics::Statistics;

/// SCARlink's grid of penalties, largest first (for warm starts; SCARlink
/// scans it smallest first).
pub const ALPHAS: [f64; 11] = [20.0, 10.0, 5.0, 1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 0.0];
/// The share of cells held out for testing.
pub const TEST_FRACTION: f64 = 0.25;
/// Folds of the training cells `alpha` is chosen on.
pub const NUM_FOLDS: usize = 5;
/// SCARlink's `max_zero_fraction`: a gene zero in more of its training
/// cells is skipped.
pub const MAX_ZERO_FRACTION: f64 = 0.9;

/// The cells' test split and the training cells' folds, shared by every
/// gene of a run.
pub struct CellSplit {
    /// The training cells, increasing.
    train: Vec<usize>,
    /// The test cells, increasing.
    test: Vec<usize>,
    /// Folds of the training cells (indices into `train`): each fold's
    /// `test` cells are validated on, its `train` cells fitted on.
    folds: Folds,
}

impl CellSplit {
    /// `n` cells split at random by `seed`.
    #[must_use]
    pub fn new(n: usize, seed: u64) -> Self {
        let mut order: Vec<usize> = (0..n).collect();
        let mut r = StdRng::seed_from_u64(seed);
        order.shuffle(&mut r);
        let n_test = (n as f64 * TEST_FRACTION).round() as usize;
        let (mut test, mut train) = (order[..n_test].to_vec(), order[n_test..].to_vec());
        test.sort_unstable();
        train.sort_unstable();
        let mut label: Vec<usize> = (0..train.len()).map(|i| i % NUM_FOLDS).collect();
        label.shuffle(&mut r);
        let folds = Folds::new(&label, NUM_FOLDS);
        Self { train, test, folds }
    }
}

/// One gene's model.
#[derive(Debug, Clone)]
pub struct ScarlinkFit {
    /// Per peak: its mean absolute Shapley value, and that standardized
    /// over the gene's peaks.
    pub score: Vec<f64>,
    pub z: Vec<f64>,
    /// Spearman correlation of predicted and observed on the test cells.
    pub test_spearman: f64,
}

/// Fit `y` (counts per 10^4, per cell) on `x` (the peaks' accessibility,
/// per cell over its ATAC depth); `None` where SCARlink skips the gene: zero
/// in more than [`MAX_ZERO_FRACTION`] of the training cells, or with no
/// `alpha` whose folds all correlate.
#[must_use]
pub fn scarlink_gene(y: &[f64], x: &SparseColumns, split: &CellSplit) -> Option<ScarlinkFit> {
    let x = max_abs_scaled(x, &split.train);
    let (x_train, x_test) = (x.select_rows(&split.train), x.select_rows(&split.test));
    let (y_train, y_test) = (gather(y, &split.train), gather(y, &split.test));
    let zeros = y_train.iter().filter(|&&v| v == 0.0).count();
    if y_train.is_empty() || zeros as f64 / y_train.len() as f64 > MAX_ZERO_FRACTION {
        return None;
    }

    let grid = fold_models_along_grid(&x_train, &y_train, &split.folds)?;
    let best = scarlink_alpha_choice(&grid.spearmans)?;
    // the folds' models at it, averaged
    let folds = grid.spearmans[best].len() as f64;
    let (summed_intercept, summed_coef) = &grid.summed[best];
    let intercept = summed_intercept / folds;
    let coef: Vec<f64> = summed_coef.iter().map(|s| s / folds).collect();
    let test_spearman = spearman(&x_test.linear(intercept, &coef), &y_test);
    let score = mean_abs_shapley(&x_train, &coef);
    let z = standardized(&score);
    Some(ScarlinkFit {
        score,
        z,
        test_spearman,
    })
}

/// Per penalty of [`ALPHAS`]: each fold's validation Spearman correlation,
/// and the folds' models summed (intercept, coefficients).
struct GridFolds {
    spearmans: Vec<Vec<f64>>,
    summed: Vec<(f64, Vec<f64>)>,
}

/// A model on each of `folds` of the training cells at every penalty,
/// each fold warm-started along the grid; `None` when a fold has no
/// expression (no correlation at any penalty).
fn fold_models_along_grid(
    x_train: &SparseColumns,
    y_train: &[f64],
    folds: &Folds,
) -> Option<GridFolds> {
    let params = FistaParams::default();
    let p = x_train.ncols();
    let mut grid = GridFolds {
        spearmans: vec![Vec::new(); ALPHAS.len()],
        summed: vec![(0.0, vec![0.0; p]); ALPHAS.len()],
    };
    for (fit_on, val) in folds.train.iter().zip(&folds.test) {
        let (x_fit, x_val) = (x_train.select_rows(fit_on), x_train.select_rows(val));
        let y_fit = gather(y_train, fit_on);
        let val_ranks = ranks(&gather(y_train, val));
        let mut fit = PoissonFit::null(&y_fit, p)?;
        for (a, &alpha) in ALPHAS.iter().enumerate() {
            fit = fit_poisson_regression(&x_fit, &y_fit, alpha, &fit, &params);
            // the rate is monotone in the linear predictor: same ranks
            let pred = x_val.linear(fit.intercept, &fit.coef);
            grid.spearmans[a].push(pearson_dense(&ranks(&pred), &val_ranks));
            let (intercept, coef) = &mut grid.summed[a];
            *intercept += fit.intercept;
            coef.iter_mut().zip(&fit.coef).for_each(|(s, w)| *s += w);
        }
    }
    Some(grid)
}

/// SCARlink's penalty (`run_model_cross_validation`): scanning [`ALPHAS`]
/// smallest first, the first with a strictly better mean of its folds'
/// `spearmans` than any before, starting from -1; a penalty with a fold of
/// no correlation (NaN) is passed over. `None` when none beats -1.
fn scarlink_alpha_choice(spearmans: &[Vec<f64>]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for a in (0..spearmans.len()).rev() {
        let mean = spearmans[a].iter().sum::<f64>() / spearmans[a].len() as f64;
        if mean.is_finite() && mean > best.map_or(-1.0, |(_, m)| m) {
            best = Some((a, mean));
        }
    }
    best.map(|(a, _)| a)
}

/// `v` at `rows`.
fn gather(v: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| v[i]).collect()
}

/// Each column of `x` over its largest absolute value in the cells `rows`
/// (left as it is where that is 0).
fn max_abs_scaled(x: &SparseColumns, rows: &[usize]) -> SparseColumns {
    let mut in_rows = vec![false; x.n];
    rows.iter().for_each(|&r| in_rows[r] = true);
    let cols = x
        .cols
        .iter()
        .map(|(cells, values)| {
            let max = cells
                .iter()
                .zip(values)
                .filter(|(&c, _)| in_rows[c as usize])
                .fold(0.0_f64, |m, (_, &v)| m.max(v.abs()));
            let s = if max > 0.0 { 1.0 / max } else { 1.0 };
            (cells.clone(), values.iter().map(|v| v * s).collect())
        })
        .collect();
    SparseColumns { n: x.n, cols }
}

/// Per column, the mean over the cells of `|w_j (x_ij - mean_j)|`.
fn mean_abs_shapley(x: &SparseColumns, w: &[f64]) -> Vec<f64> {
    let n = x.n as f64;
    x.cols
        .iter()
        .zip(w)
        .map(|((_, values), &wj)| {
            let mean = values.iter().sum::<f64>() / n;
            let zeros = n - values.len() as f64;
            let dev: f64 = values.iter().map(|v| (v - mean).abs()).sum::<f64>() + zeros * mean;
            wj * dev / n
        })
        .collect()
}

/// `v` standardized (NaN with fewer than two values or no spread).
fn standardized(v: &[f64]) -> Vec<f64> {
    let (mean, sd) = (v.mean(), v.std_dev());
    v.iter()
        .map(|x| if sd > 0.0 { (x - mean) / sd } else { f64::NAN })
        .collect()
}

/// Spearman correlation (average ranks for ties); NaN when either has no
/// spread.
#[must_use]
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson_dense(&ranks(a), &ranks(b))
}

/// Ranks from 1, ties given their average.
pub(super) fn ranks(v: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && v[order[j + 1]] == v[order[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        order[i..=j].iter().for_each(|&k| r[k] = avg);
        i = j + 1;
    }
    r
}

/// Pearson correlation of two dense vectors; NaN with no spread.
#[must_use]
pub fn pearson_dense(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - ma, y - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    if saa > 0.0 && sbb > 0.0 {
        sab / (saa * sbb).sqrt()
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::test_data::{rng, sparse_column};
    use rand::RngExt;

    #[test]
    fn ranks_average_ties() {
        assert_eq!(ranks(&[3.0, 1.0, 3.0, 2.0]), [3.5, 1.0, 3.5, 2.0]);
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 15.0]) - 0.5).abs() < 1e-12);
        assert!(spearman(&[1.0, 1.0], &[1.0, 2.0]).is_nan());
    }

    #[test]
    fn the_split_holds_out_a_quarter_and_folds_cover_the_rest() {
        let s = CellSplit::new(1000, 7);
        assert_eq!(s.test.len(), 250);
        assert_eq!(s.train.len(), 750);
        let mut seen: Vec<usize> = s.folds.test.iter().flatten().copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..750).collect::<Vec<_>>());
        for (val, rest) in s.folds.test.iter().zip(&s.folds.train) {
            assert_eq!(val.len() + rest.len(), 750);
        }
    }

    #[test]
    fn the_driving_peak_scores_highest() {
        // peak 0 drives the gene; peaks 1-3 are noise
        let n = 4000;
        let mut r = rng(5);
        let cols: Vec<(Vec<u32>, Vec<f64>)> =
            (0..4).map(|_| sparse_column(&mut r, n, 0.4)).collect();
        let x = SparseColumns { n, cols };
        let eta = x.linear(0.0, &[2.0, 0.0, 0.0, 0.0]);
        let y: Vec<f64> = eta
            .iter()
            .map(|&e| (e.exp() * (0.5 + r.random::<f64>())).round())
            .collect();
        let fit = scarlink_gene(&y, &x, &CellSplit::new(n, 1)).unwrap();
        assert!(fit.test_spearman > 0.3, "{}", fit.test_spearman);
        let top = (0..4).max_by(|&a, &b| fit.score[a].total_cmp(&fit.score[b]));
        assert_eq!(top, Some(0), "{:?}", fit.score);
        assert!(fit.z[0] > 1.0, "{:?}", fit.z);
    }

    /// SCARlink's choice: smallest penalty first, strictly better only, a
    /// fold of no correlation passes a penalty over, nothing above -1 is
    /// no choice. Penalties are indexed largest first.
    #[test]
    fn the_penalty_is_scarlink_s_choice() {
        let nan = f64::NAN;
        // ties go to the smaller penalty (the larger index)
        assert_eq!(
            scarlink_alpha_choice(&[vec![0.5, 0.5], vec![0.5, 0.5]]),
            Some(1)
        );
        assert_eq!(
            scarlink_alpha_choice(&[vec![0.6, 0.6], vec![0.5, 0.5]]),
            Some(0)
        );
        assert_eq!(
            scarlink_alpha_choice(&[vec![0.6, 0.6], vec![0.9, nan]]),
            Some(0)
        );
        assert_eq!(
            scarlink_alpha_choice(&[vec![-1.0, -1.0], vec![nan, 0.2]]),
            None
        );
    }

    /// The gene's model is its folds' models at the chosen penalty,
    /// averaged, as SCARlink keeps it: the test correlation and scores are
    /// that model's.
    #[test]
    fn the_model_is_the_folds_averaged() {
        let n = 600;
        let mut r = rng(8);
        let cols: Vec<(Vec<u32>, Vec<f64>)> =
            (0..3).map(|_| sparse_column(&mut r, n, 0.5)).collect();
        let x = SparseColumns { n, cols };
        let eta = x.linear(0.5, &[1.0, 0.3, 0.0]);
        let y: Vec<f64> = eta
            .iter()
            .map(|&e| (e.exp() * (0.5 + r.random::<f64>())).round())
            .collect();
        let split = CellSplit::new(n, 2);
        let fit = scarlink_gene(&y, &x, &split).unwrap();
        let xs = max_abs_scaled(&x, &split.train);
        let x_train = xs.select_rows(&split.train);
        let grid =
            fold_models_along_grid(&x_train, &gather(&y, &split.train), &split.folds).unwrap();
        let best = scarlink_alpha_choice(&grid.spearmans).unwrap();
        let k = NUM_FOLDS as f64;
        let intercept = grid.summed[best].0 / k;
        let coef: Vec<f64> = grid.summed[best].1.iter().map(|w| w / k).collect();
        let test = spearman(
            &xs.select_rows(&split.test).linear(intercept, &coef),
            &gather(&y, &split.test),
        );
        assert!((fit.test_spearman - test).abs() < 1e-12);
        assert_eq!(fit.score, mean_abs_shapley(&x_train, &coef));
    }

    /// SCARlink skips a gene zero in more than 90% of its training cells.
    #[test]
    fn a_gene_zero_in_most_training_cells_is_skipped() {
        let n = 400;
        let mut r = rng(3);
        let x = SparseColumns {
            n,
            cols: vec![sparse_column(&mut r, n, 0.5)],
        };
        let split = CellSplit::new(n, 1);
        let open: Vec<usize> = x.cols[0].0.iter().map(|&i| i as usize).collect();
        // expressed where the peak is open, in 8% of the training cells,
        // then in more than 10%
        let train: rustc_hash::FxHashSet<usize> = split.train.iter().copied().collect();
        let expressed = |share: f64| -> Vec<f64> {
            let on = (split.train.len() as f64 * share) as usize;
            let mut y = vec![0.0; n];
            open.iter()
                .filter(|i| train.contains(i))
                .take(on)
                .for_each(|&i| y[i] = 3.0);
            y
        };
        assert!(scarlink_gene(&expressed(0.08), &x, &split).is_none());
        assert!(scarlink_gene(&expressed(0.3), &x, &split).is_some());
    }

    #[test]
    fn no_expression_is_no_model() {
        let x = SparseColumns {
            n: 100,
            cols: vec![(vec![1, 2], vec![1.0, 1.0])],
        };
        assert!(scarlink_gene(&vec![0.0; 100], &x, &CellSplit::new(100, 1)).is_none());
    }
}
