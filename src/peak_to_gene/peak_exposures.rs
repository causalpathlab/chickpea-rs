//! What every gene in a block shares: the cells' confounders with their
//! cross-fitting folds ([`Confounders`], built once per chromosome), and
//! each cis peak as every gene in cis of it reads it ([`PeakExposures`]):
//! its counts (sparse), its break points, which of them have both arms in
//! every fold, and their round-1 propensity coefficients, fitted once.

use super::expected_outcome::{ExpectedOutcome, OutcomeParams};
use super::natto::FineMapParams;
use super::propensity_logistic::{crossfit_propensity, standardized, FoldDesigns, Folds};
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The next [`Confounders`]' id.
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// Propensity coefficients of one peak: per break point, per fold.
pub(super) type Starts = Vec<Option<Vec<DVector<f64>>>>;

/// The confounders `W` (`n × q`, `q` may be 0) and the cross-fitting folds,
/// shared by every gene fine-mapped on the same cells: each fold's `[1, W]`
/// propensity design, and the expected outcome's spline basis of `W` with
/// each fold's factored `X'X`, are built once here.
pub struct Confounders {
    pub(super) designs: FoldDesigns,
    pub(super) outcome: ExpectedOutcome,
    /// `W` standardized over every cell, for the balance.
    w_std: DMatrix<f64>,
    /// Tells these confounders from any other, so a peak made under one is
    /// never fine-mapped under another.
    pub(super) id: u64,
    /// Fold of each cell.
    label: Vec<usize>,
    /// Cells per fold.
    fold_size: Vec<usize>,
}

impl Confounders {
    /// Folds given by a label per cell (`0..num_folds`), such as one fold
    /// per group of donors; the expected outcome fitted by `outcome`.
    pub fn new(
        w: &DMatrix<f64>,
        label: Vec<usize>,
        num_folds: usize,
        outcome: OutcomeParams,
    ) -> Result<Self> {
        ensure!(num_folds >= 2, "need at least 2 folds");
        ensure!(
            label.len() == w.nrows(),
            "{} fold labels for {} cells",
            label.len(),
            w.nrows()
        );
        ensure!(
            w.iter().all(|v| v.is_finite()),
            "confounders have non-finite values"
        );
        let mut fold_size = vec![0; num_folds];
        for &f in &label {
            ensure!(f < num_folds, "fold label {f} of {num_folds} folds");
            fold_size[f] += 1;
        }
        ensure!(fold_size.iter().all(|&s| s > 0), "a fold has no cells");
        ensure!(
            outcome.ridge > 0.0,
            "the expected outcome's ridge must be positive"
        );
        let folds = Arc::new(Folds::new(&label, num_folds));
        let w_std = standardized(w);
        Ok(Self {
            outcome: ExpectedOutcome::new(w, &folds, outcome),
            designs: FoldDesigns::new(w, folds),
            w_std,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            label,
            fold_size,
        })
    }

    /// Cells spread over `num_folds` folds at random (by `seed`), evenly.
    pub fn random_folds(
        w: &DMatrix<f64>,
        num_folds: usize,
        seed: u64,
        outcome: OutcomeParams,
    ) -> Result<Self> {
        let mut label: Vec<usize> = (0..w.nrows()).map(|i| i % num_folds.max(1)).collect();
        label.shuffle(&mut StdRng::seed_from_u64(seed));
        Self::new(w, label, num_folds, outcome)
    }

    /// The largest absolute standardized mean difference of a confounder
    /// between the arms of `a`, each cell weighted by `w` (0 leaves it out):
    /// the balance the weights leave. The confounders are standardized over
    /// every cell, so the difference is in their sd.
    #[must_use]
    pub fn imbalance(&self, a: &[bool], w: &[f64]) -> f64 {
        let mut total = [0.0; 2];
        for (&wi, &ai) in w.iter().zip(a) {
            total[usize::from(ai)] += wi;
        }
        if total.contains(&0.0) {
            return f64::NAN;
        }
        // signed so that each column's dot product is the difference
        let w: Vec<f64> = w
            .iter()
            .zip(a)
            .map(|(&wi, &ai)| if ai { wi / total[1] } else { -wi / total[0] })
            .collect();
        self.w_std
            .column_iter()
            .map(|c| c.iter().zip(&w).map(|(x, w)| x * w).sum::<f64>().abs())
            .fold(0.0, f64::max)
    }

    /// Number of cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.label.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.label.is_empty()
    }

    /// A peak with counts `counts` cut at `break_points` (positive,
    /// increasing): which break points have `min_arm_cells` cells on each
    /// side, and one in every training fold, and their propensities on `[1, W]`, fitted once
    /// for every gene in cis of it.
    pub fn peak(
        &self,
        counts: SparseCounts,
        break_points: Vec<f64>,
        params: &FineMapParams,
    ) -> Result<PeakExposures> {
        ensure!(
            counts.n == self.len(),
            "a peak of {} cells for {} cells",
            counts.n,
            self.len()
        );
        ensure!(
            params.min_arm_cells >= 1,
            "min_arm_cells must be at least 1"
        );
        ensure!(
            break_points.first().is_none_or(|&t| t > 0.0)
                && break_points.windows(2).all(|w| w[0] < w[1]),
            "break points must be positive and increase"
        );
        let n = self.len();
        let usable: Vec<bool> = break_points
            .iter()
            .map(|&tau| {
                // exposed cells per fold; a training fold is the rest
                let mut exposed = vec![0; self.fold_size.len()];
                for (i, d) in counts.nonzeros() {
                    exposed[self.label[i]] += usize::from(d >= tau);
                }
                let total: usize = exposed.iter().sum();
                has_two_arms(total, n, params.min_arm_cells)
                    && exposed.iter().zip(&self.fold_size).all(|(&e, &s)| {
                        let (e, ntr) = (total - e, n - s);
                        e >= 1 && ntr - e >= 1
                    })
            })
            .collect();
        let first = break_points
            .iter()
            .zip(&usable)
            .map(|(&tau, &ok)| {
                ok.then(|| {
                    crossfit_propensity(&counts.exposure(tau), None, &self.designs, &params.logit)
                        .coef
                })
            })
            .collect();
        Ok(PeakExposures {
            made_by: self.id,
            counts,
            break_points,
            usable,
            first,
        })
    }
}

/// The run's one pair rule, `--min-arm-cells`: of `n` cells,
/// `at_or_above` at or above a break point (for every method but natto's
/// higher break points: open) and the rest below it, both at least `min`.
#[must_use]
pub fn has_two_arms(at_or_above: usize, n: usize, min: usize) -> bool {
    at_or_above >= min && n - at_or_above >= min
}

/// One row's counts (a peak's or a gene's) over the cells, sparse: its
/// nonzero cells and counts.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCounts {
    cells: Vec<u32>,
    counts: Vec<f32>,
    n: usize,
}

impl SparseCounts {
    /// Of `n` cells, `counts` at `cells` (each once), 0 elsewhere.
    pub fn new(n: usize, cells: Vec<u32>, counts: Vec<f32>) -> Result<Self> {
        ensure!(
            cells.len() == counts.len(),
            "cells and counts differ in length"
        );
        ensure!(
            cells.iter().all(|&c| (c as usize) < n),
            "a cell beyond the {n} cells"
        );
        ensure!(
            counts.iter().all(|v| v.is_finite()),
            "counts have non-finite values"
        );
        Ok(Self { cells, counts, n })
    }

    /// From a dense column.
    pub fn from_dense(d: &[f64]) -> Result<Self> {
        let (cells, counts) = d
            .iter()
            .enumerate()
            .filter(|(_, &v)| v != 0.0)
            .map(|(i, &v)| (i as u32, v as f32))
            .unzip();
        Self::new(d.len(), cells, counts)
    }

    /// Its nonzero cells and counts.
    pub fn nonzeros(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.cells
            .iter()
            .zip(&self.counts)
            .map(|(&c, &v)| (c as usize, f64::from(v)))
    }

    /// Its counts in every cell.
    #[must_use]
    pub fn dense(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.n];
        for (i, v) in self.nonzeros() {
            d[i] = v;
        }
        d
    }

    /// Its largest count (0 for a peak never open).
    #[must_use]
    pub fn max(&self) -> f64 {
        self.counts.iter().copied().fold(0.0, f32::max).into()
    }

    /// The break points `1, 2, …, max` of a peak's counts, as far as they
    /// reach (none for a peak never open).
    #[must_use]
    pub fn count_break_points(&self, max: usize) -> Vec<f64> {
        let hi = self.max();
        (1..=max)
            .map(|c| c as f64)
            .take_while(|&t| t <= hi)
            .collect()
    }

    /// `1[D >= tau]` per cell, for a positive `tau`.
    #[must_use]
    pub fn exposure(&self, tau: f64) -> Vec<bool> {
        let mut a = vec![false; self.n];
        for (i, d) in self.nonzeros() {
            a[i] = d >= tau;
        }
        a
    }
}

/// A peak as every gene in cis of it reads it.
pub struct PeakExposures {
    /// The id of the [`Confounders`] it was made under.
    pub(super) made_by: u64,
    pub(super) counts: SparseCounts,
    pub(super) break_points: Vec<f64>,
    /// Per break point: both arms have `min_arm_cells` cells, and one in
    /// every training fold.
    pub(super) usable: Vec<bool>,
    /// Per usable break point, its round-1 propensity coefficients.
    pub(super) first: Starts,
}

impl PeakExposures {
    /// Its break points.
    #[must_use]
    pub fn break_points(&self) -> &[f64] {
        &self.break_points
    }

    /// Its exposures as one factor: per cell, how many of its tested break
    /// points the count reaches.
    #[must_use]
    pub(super) fn levels(&self) -> Vec<u32> {
        let tested: Vec<f64> = self
            .break_points
            .iter()
            .zip(&self.usable)
            .filter_map(|(&tau, &ok)| ok.then_some(tau))
            .collect();
        let mut levels = vec![0; self.counts.n];
        for (i, d) in self.counts.nonzeros() {
            levels[i] = tested.iter().filter(|&&tau| d >= tau).count() as u32;
        }
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confounders_check_their_folds() {
        let w = DMatrix::zeros(10, 1);
        let err = |r: Result<Confounders>| r.err().map(|e| e.to_string()).unwrap();
        assert!(err(Confounders::new(
            &w,
            vec![0; 10],
            1,
            OutcomeParams::default()
        ))
        .contains("2 folds"));
        assert!(err(Confounders::new(
            &w,
            vec![0; 9],
            2,
            OutcomeParams::default()
        ))
        .contains("labels"));
        assert!(err(Confounders::new(
            &w,
            vec![0; 10],
            2,
            OutcomeParams::default()
        ))
        .contains("no cells"));
        let mut label = vec![0; 10];
        label[3] = 5;
        assert!(
            err(Confounders::new(&w, label, 2, OutcomeParams::default())).contains("fold label")
        );
        assert!(Confounders::random_folds(&w, 5, 1, OutcomeParams::default()).is_ok());
    }

    #[test]
    fn sparse_counts_cut_into_exposures() {
        let p = SparseCounts::from_dense(&[0.0, 2.0, 0.0, 1.0]).unwrap();
        assert_eq!(p.exposure(1.0), [false, true, false, true]);
        assert_eq!(p.exposure(2.0), [false, true, false, false]);
        assert_eq!(p.max(), 2.0);
        assert_eq!(p.count_break_points(3), [1.0, 2.0]);
        assert!(SparseCounts::from_dense(&[0.0; 3])
            .unwrap()
            .count_break_points(3)
            .is_empty());
        assert!(SparseCounts::new(3, vec![5], vec![1.0]).is_err());
    }

    #[test]
    fn a_rare_break_point_is_not_usable() {
        let n = 200;
        let mut d = vec![0.0; n];
        d.iter_mut().take(80).for_each(|v| *v = 1.0);
        d[0] = 2.0; // one cell at 2: no arm for D >= 2
        let c = Confounders::random_folds(&DMatrix::zeros(n, 0), 5, 1, OutcomeParams::default())
            .unwrap();
        let peak = c
            .peak(
                SparseCounts::from_dense(&d).unwrap(),
                vec![1.0, 2.0],
                &FineMapParams::default(),
            )
            .unwrap();
        assert_eq!(peak.usable, [true, false]);
        assert!(peak.first[0].is_some() && peak.first[1].is_none());
        let bad = c.peak(
            SparseCounts::from_dense(&d).unwrap(),
            vec![0.0],
            &FineMapParams::default(),
        );
        assert!(bad.is_err());
    }

    #[test]
    fn overlap_weights_balance_the_confounders() {
        use crate::peak_to_gene::propensity_logistic::sigmoid;
        use crate::peak_to_gene::test_data::{normal, rng};
        use rand::RngExt;
        let n = 20_000;
        let mut r = rng(13);
        let w = DMatrix::from_fn(n, 1, |_, _| normal(&mut r));
        let e: Vec<f64> = (0..n).map(|i| sigmoid(w[(i, 0)])).collect();
        let a: Vec<bool> = e.iter().map(|&p| r.random::<f64>() < p).collect();
        let c = Confounders::random_folds(&w, 2, 1, OutcomeParams::default()).unwrap();
        // the overlap weights, 1 - e exposed and e not, and flat ones
        let w: Vec<f64> = (0..n)
            .map(|i| if a[i] { 1.0 - e[i] } else { e[i] })
            .collect();
        assert!(c.imbalance(&a, &w) < 0.05);
        assert!(c.imbalance(&a, &vec![0.5; n]) > 0.5);
    }

    /// A cell's level is how many tested break points its count reaches: one
    /// too rare to test adds none.
    #[test]
    fn levels_count_the_tested_break_points_a_cell_reaches() {
        let confounders =
            Confounders::random_folds(&DMatrix::zeros(40, 0), 2, 1, OutcomeParams::default())
                .unwrap();
        // ten cells at each of 0..=3, then one of them at 5
        let mut d: Vec<f64> = (0..40).map(|i| f64::from(i % 4)).collect();
        d[3] = 5.0;
        let params = FineMapParams {
            min_arm_cells: 5,
            ..FineMapParams::default()
        };
        let peak = confounders
            .peak(
                SparseCounts::from_dense(&d).unwrap(),
                vec![1.0, 3.0, 5.0],
                &params,
            )
            .unwrap();
        assert_eq!(peak.usable, [true, true, false]);
        let levels = peak.levels();
        for (i, &l) in levels.iter().enumerate() {
            assert_eq!(l, [0, 1, 1, 2][i % 4], "cell {i}");
        }
    }
}
