//! The overlap rule, in one place: which cells a break point's contrast
//! uses, and when a break point is set aside (listed with no effect).
//!
//! - **The overlap.** The cells whose propensity is in `[trim, 1 - trim]`,
//!   where both arms are possible. Cells outside it are left out, not
//!   clipped; those in it are weighted by `e (1 - e)` ([`overlap_weights`]).
//! - **Set aside** ([`SetAside`]), for the first of these that applies:
//!   1. [`SetAside::FewInOverlap`]: an arm has fewer than `min_in_overlap`
//!      cells in the overlap in some training fold;
//!   2. [`SetAside::FewEffective`]: an arm has fewer than `min_effective`
//!      effective cells under the overlap weights;
//!   3. [`SetAside::LeftOverlap`], only when asked (`max_left_overlap`
//!      below 1): in a later round, the cells that were in round 1's
//!      overlap and are outside this round's are more than
//!      `max_left_overlap` of all cells (fqtl-rs NATTO's `max_trimmed`).
//!      They leave once the selected effects (`eta`) enter the propensity,
//!      as for a proxy of a selected peak, whose overlap may then be too
//!      small to stand for the cells. Cells outside round 1's overlap never
//!      count. By default the share is only reported: the overlap weights
//!      already give cells near the trim little weight.
//!
//! Round 1's overlap comes from the propensity the peak was made with, so
//! nothing is carried from round to round. (A break point with fewer than
//! `min_arm` cells on a side of some training fold has no propensity at
//! all: [`crate::peak_to_gene::peak_exposures::Confounders::peak`].)

use super::effect_contrasts::overlap_weights;
use anyhow::{ensure, Result};

/// The overlap rule's settings.
#[derive(Debug, Clone, Copy)]
pub struct OverlapRule {
    /// The overlap is the cells with a propensity in `[trim, 1 - trim]`.
    pub trim: f64,
    /// Least cells in the overlap in each arm of every training fold.
    pub min_in_overlap: usize,
    /// Least effective cells in each arm under the overlap weights.
    pub min_effective: f64,
    /// Most cells, as a share of all, that may leave round 1's overlap in a
    /// later round; at 1 (the default) none is set aside for it.
    pub max_left_overlap: f64,
}

impl Default for OverlapRule {
    fn default() -> Self {
        Self {
            trim: 0.01,
            min_in_overlap: 50,
            min_effective: 20.0,
            max_left_overlap: 1.0,
        }
    }
}

/// Why a break point is set aside, the first that applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetAside {
    /// Fewer than `min_in_overlap` cells in the overlap in an arm of a
    /// training fold.
    FewInOverlap,
    /// Fewer than `min_effective` effective cells in an arm.
    FewEffective,
    /// More than `max_left_overlap` of all cells left round 1's overlap.
    LeftOverlap,
}

/// One break point's overlap under a propensity, its weights, and its
/// diagnostics.
pub struct Overlap {
    /// Whether each cell is in the overlap.
    pub in_overlap: Vec<bool>,
    /// Each cell's overlap weight ([`overlap_weights`]).
    pub w: Vec<f64>,
    /// Effective cells of the thinner arm, `(sum w)^2 / sum w^2`.
    pub fewest_effective: f64,
    /// Share of cells outside the overlap.
    pub outside_overlap: f64,
    /// Share of all cells in round 1's overlap and outside this one (0 in
    /// round 1).
    pub left_overlap: f64,
    /// The fewest cells in the overlap in an arm of a training fold.
    pub fewest_in_overlap: usize,
    /// `None` when its contrast is estimated.
    pub set_aside: Option<SetAside>,
}

impl OverlapRule {
    /// Checks the settings.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.trim > 0.0 && self.trim < 0.5,
            "trim must be in (0, 0.5)"
        );
        ensure!(
            self.min_in_overlap >= 1,
            "min_in_overlap must be at least 1"
        );
        ensure!(
            self.min_effective >= 0.0,
            "min_effective must not be negative"
        );
        ensure!(
            (0.0..=1.0).contains(&self.max_left_overlap),
            "max_left_overlap must be in [0, 1]"
        );
        Ok(())
    }

    /// Whether each cell's propensity `e` is in the overlap
    /// `[trim, 1 - trim]`, and the share of cells outside it.
    #[must_use]
    pub fn cells_in_overlap(&self, e: &[f64]) -> (Vec<bool>, f64) {
        let in_overlap: Vec<bool> = e
            .iter()
            .map(|&v| v >= self.trim && v <= 1.0 - self.trim)
            .collect();
        let outside = in_overlap.iter().filter(|&&k| !k).count();
        (in_overlap, outside as f64 / e.len().max(1) as f64)
    }

    /// The overlap of exposure `a` under propensity `e`: the share of cells
    /// that left round 1's overlap, under round 1's propensity `round_one`
    /// (`None`: this is round 1's), and the cells in it counted over the
    /// training folds (all cells less each of `test`).
    #[must_use]
    pub fn overlap(
        &self,
        a: &[bool],
        e: &[f64],
        round_one: Option<&[f64]>,
        test: &[Vec<usize>],
    ) -> Overlap {
        let (in_overlap, outside_overlap) = self.cells_in_overlap(e);
        let left_overlap = round_one.map_or(0.0, |e1| {
            let (in_round_one, _) = self.cells_in_overlap(e1);
            let left = in_overlap
                .iter()
                .zip(&in_round_one)
                .filter(|&(&now, &then)| then && !now)
                .count();
            left as f64 / in_overlap.len().max(1) as f64
        });
        let w = overlap_weights(a, e, &in_overlap);
        let fewest_effective = fewest_effective(a, &w);
        let fewest_in_overlap = fewest_in_overlap(a, &in_overlap, test);
        let set_aside = if fewest_in_overlap < self.min_in_overlap {
            Some(SetAside::FewInOverlap)
        } else if fewest_effective < self.min_effective {
            Some(SetAside::FewEffective)
        } else if left_overlap > self.max_left_overlap {
            Some(SetAside::LeftOverlap)
        } else {
            None
        };
        Overlap {
            in_overlap,
            w,
            fewest_effective,
            outside_overlap,
            left_overlap,
            fewest_in_overlap,
            set_aside,
        }
    }
}

/// The effective cells of the thinner arm of exposure `a` under the cells'
/// weights `w` (0 leaves a cell out): `(sum w)^2 / sum w^2` per arm.
fn fewest_effective(a: &[bool], w: &[f64]) -> f64 {
    let mut s = [[0.0; 2]; 2];
    for (&ai, &w) in a.iter().zip(w) {
        let arm = &mut s[usize::from(ai)];
        arm[0] += w;
        arm[1] += w * w;
    }
    s.iter()
        .map(|[sw, sw2]| if *sw2 > 0.0 { sw * sw / sw2 } else { 0.0 })
        .fold(f64::INFINITY, f64::min)
}

/// The fewest cells in the overlap (`in_overlap`) in an arm of exposure
/// `a` over the training folds: all cells less each fold's `test` cells.
pub(super) fn fewest_in_overlap(a: &[bool], in_overlap: &[bool], test: &[Vec<usize>]) -> usize {
    let count = |cells: &mut dyn Iterator<Item = usize>| {
        let mut n = [0usize; 2];
        cells
            .filter(|&i| in_overlap[i])
            .for_each(|i| n[usize::from(a[i])] += 1);
        n
    };
    let total = count(&mut (0..a.len()));
    test.iter()
        .map(|t| {
            let held = count(&mut t.iter().copied());
            (total[0] - held[0]).min(total[1] - held[1])
        })
        .min()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_outside_the_trim_are_outside_the_overlap() {
        let rule = OverlapRule::default();
        let (in_overlap, out) = rule.cells_in_overlap(&[0.005, 0.01, 0.5, 0.99, 0.995]);
        assert_eq!(in_overlap, [false, true, true, true, false]);
        assert!((out - 0.4).abs() < 1e-12);
    }

    /// Left the overlap: cells in round 1's overlap and outside this one; a
    /// cell outside round 1's overlap does not count.
    #[test]
    fn left_overlap_counts_the_cells_in_round_one_overlap() {
        let rule = OverlapRule::default();
        let a = [true, false, true, false];
        let test = [vec![0, 1], vec![2, 3]];
        let round_one = [0.5, 0.001, 0.5, 0.5];
        let now = [0.999, 0.001, 0.5, 0.5];
        let o = rule.overlap(&a, &now, Some(&round_one), &test);
        assert!((o.outside_overlap - 0.5).abs() < 1e-12);
        assert!((o.left_overlap - 0.25).abs() < 1e-12);
        assert_eq!(rule.overlap(&a, &round_one, None, &test).left_overlap, 0.0);
    }

    /// The first reason that applies is the one given.
    #[test]
    fn a_break_point_is_set_aside_for_the_first_reason() {
        let a: Vec<bool> = (0..40).map(|i| i % 2 == 0).collect();
        let test: Vec<Vec<usize>> = vec![(0..20).collect(), (20..40).collect()];
        let e = vec![0.5; 40];
        let rule = |min_in_overlap, min_effective, max_left_overlap| OverlapRule {
            min_in_overlap,
            min_effective,
            max_left_overlap,
            ..OverlapRule::default()
        };
        // 10 cells in the overlap per arm of a training fold, 20 effective per arm
        let round_one = vec![0.5; 40];
        let now_trims_one: Vec<f64> = (0..40).map(|i| if i == 1 { 0.0 } else { 0.5 }).collect();
        assert_eq!(
            rule(10, 20.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            None
        );
        assert_eq!(
            rule(11, 0.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            Some(SetAside::FewInOverlap)
        );
        assert_eq!(
            rule(1, 21.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            Some(SetAside::FewEffective)
        );
        let left = rule(1, 0.0, 0.01).overlap(&a, &now_trims_one, Some(&round_one), &test);
        assert_eq!(left.set_aside, Some(SetAside::LeftOverlap));
        assert!((left.left_overlap - 1.0 / 40.0).abs() < 1e-12);
    }

    #[test]
    fn fewest_effective_is_the_thinner_arms() {
        // exposed: weights 0.5, 0.5 (ess 2); unexposed: 0.5, 0.9; a weight of 0
        // leaves its cell out
        let ess = fewest_effective(
            &[true, true, false, false, false],
            &[0.5, 0.5, 0.5, 0.9, 0.0],
        );
        assert!((ess - 1.96 / 1.06).abs() < 1e-12, "{ess}");
        assert_eq!(fewest_effective(&[true, true], &[0.5, 0.5]), 0.0);
    }
}
