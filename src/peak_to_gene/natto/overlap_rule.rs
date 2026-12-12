//! The overlap rule, in one place: which cells a break point's contrast
//! keeps, and when a break point is set aside (listed with no effect).
//!
//! - **Kept cells.** Those whose propensity is in `[trim, 1 - trim]`. The
//!   rest are left out, not clipped, so the estimand is the cells where
//!   both arms are possible; the kept cells are then weighted by
//!   `e (1 - e)` ([`overlap_weights`]).
//! - **Set aside** ([`SetAside`]), in this order: an arm with fewer than
//!   `min_kept` kept cells in some training fold; an arm with fewer than
//!   `min_ess` effective cells under the overlap weights; and, only when
//!   asked (`max_newly_trimmed` below 1), a later round's propensity whose
//!   trimmed cells that round 1's kept are more than `max_newly_trimmed` of
//!   all cells, as fqtl-rs NATTO's `max_trimmed`. Those cells are trimmed
//!   once the selected effects (`eta`) enter the propensity, as for a proxy
//!   of a selected peak; cells round 1 already trimmed never count. By
//!   default the share is only reported, since the overlap weights already
//!   give cells near the trim little weight.
//!
//! Round 1's kept cells come from the propensity the peak was made with,
//! so nothing is carried from round to round. (A break point with fewer
//! than `min_arm` cells on a side of some training fold has no propensity
//! at all: [`crate::peak_to_gene::peak_exposures::Confounders::peak`].)

use super::effect_contrasts::overlap_weights;
use anyhow::{ensure, Result};

/// The overlap rule's settings.
#[derive(Debug, Clone, Copy)]
pub struct OverlapRule {
    /// Cells with a propensity outside `[trim, 1 - trim]` are left out.
    pub trim: f64,
    /// Least kept cells in each arm of every training fold.
    pub min_kept: usize,
    /// Least effective cells in each arm under the overlap weights.
    pub min_ess: f64,
    /// Most cells, as a share of all, that a later round may trim of those
    /// round 1 kept; at 1 (the default) none is set aside for it.
    pub max_newly_trimmed: f64,
}

impl Default for OverlapRule {
    fn default() -> Self {
        Self {
            trim: 0.01,
            min_kept: 50,
            min_ess: 20.0,
            max_newly_trimmed: 1.0,
        }
    }
}

/// Why a break point is set aside, the first that applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetAside {
    /// Fewer than `min_kept` kept cells in an arm of a training fold.
    FewKept,
    /// Fewer than `min_ess` effective cells in an arm.
    FewEffective,
    /// Cells round 1 kept now trimmed, more than `max_newly_trimmed` of all.
    NewlyTrimmed,
}

/// One break point's overlap under a propensity: the cells it keeps, their
/// weights, and its diagnostics.
pub struct Overlap {
    pub keep: Vec<bool>,
    /// Each cell's overlap weight ([`overlap_weights`]).
    pub w: Vec<f64>,
    /// Effective cells of the thinner arm, `(sum w)^2 / sum w^2`.
    pub ess: f64,
    /// Fraction of cells left out.
    pub trimmed: f64,
    /// Cells left out that round 1 kept, as a fraction of all cells (0 in
    /// round 1).
    pub newly_trimmed: f64,
    /// The fewest kept cells in an arm of a training fold.
    pub kept: usize,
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
        ensure!(self.min_kept >= 1, "min_kept must be at least 1");
        ensure!(self.min_ess >= 0.0, "min_ess must not be negative");
        ensure!(
            (0.0..=1.0).contains(&self.max_newly_trimmed),
            "max_newly_trimmed must be in [0, 1]"
        );
        Ok(())
    }

    /// The cells whose propensity `e` is in `[trim, 1 - trim]`, and the
    /// fraction left out.
    #[must_use]
    pub fn kept_cells(&self, e: &[f64]) -> (Vec<bool>, f64) {
        let keep: Vec<bool> = e
            .iter()
            .map(|&v| v >= self.trim && v <= 1.0 - self.trim)
            .collect();
        let out = keep.iter().filter(|&&k| !k).count();
        (keep, out as f64 / e.len().max(1) as f64)
    }

    /// The overlap of exposure `a` under propensity `e`, its newly trimmed
    /// cells against round 1's propensity `round_one` (`None`: this is
    /// round 1's), its kept cells counted over the training folds (all
    /// cells less each of `test`).
    #[must_use]
    pub fn overlap(
        &self,
        a: &[bool],
        e: &[f64],
        round_one: Option<&[f64]>,
        test: &[Vec<usize>],
    ) -> Overlap {
        let (keep, trimmed) = self.kept_cells(e);
        let newly_trimmed = round_one.map_or(0.0, |e1| {
            let (keep1, _) = self.kept_cells(e1);
            let newly = keep
                .iter()
                .zip(&keep1)
                .filter(|&(&k, &k1)| !k && k1)
                .count();
            newly as f64 / keep.len().max(1) as f64
        });
        let w = overlap_weights(a, e, &keep);
        let ess = arm_ess(a, &w);
        let kept = fewest_kept(a, &keep, test);
        let set_aside = if kept < self.min_kept {
            Some(SetAside::FewKept)
        } else if ess < self.min_ess {
            Some(SetAside::FewEffective)
        } else if newly_trimmed > self.max_newly_trimmed {
            Some(SetAside::NewlyTrimmed)
        } else {
            None
        };
        Overlap {
            keep,
            w,
            ess,
            trimmed,
            newly_trimmed,
            kept,
            set_aside,
        }
    }
}

/// The effective cells of the thinner arm of exposure `a` under the cells'
/// weights `w` (0 leaves a cell out): `(sum w)^2 / sum w^2` per arm.
fn arm_ess(a: &[bool], w: &[f64]) -> f64 {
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

/// The fewest kept cells (`keep`) in an arm of exposure `a` over the
/// training folds: all cells less each fold's `test` cells.
pub(super) fn fewest_kept(a: &[bool], keep: &[bool], test: &[Vec<usize>]) -> usize {
    let count = |cells: &mut dyn Iterator<Item = usize>| {
        let mut n = [0usize; 2];
        cells
            .filter(|&i| keep[i])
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
    fn cells_outside_the_trim_are_left_out() {
        let rule = OverlapRule::default();
        let (keep, out) = rule.kept_cells(&[0.005, 0.01, 0.5, 0.99, 0.995]);
        assert_eq!(keep, [false, true, true, true, false]);
        assert!((out - 0.4).abs() < 1e-12);
    }

    /// Newly trimmed: cells this propensity leaves out that round 1's kept;
    /// a cell round 1 already left out is not new.
    #[test]
    fn newly_trimmed_counts_the_cells_round_one_kept() {
        let rule = OverlapRule::default();
        let a = [true, false, true, false];
        let test = [vec![0, 1], vec![2, 3]];
        let round_one = [0.5, 0.001, 0.5, 0.5];
        let now = [0.999, 0.001, 0.5, 0.5];
        let o = rule.overlap(&a, &now, Some(&round_one), &test);
        assert!((o.trimmed - 0.5).abs() < 1e-12);
        assert!((o.newly_trimmed - 0.25).abs() < 1e-12);
        assert_eq!(rule.overlap(&a, &round_one, None, &test).newly_trimmed, 0.0);
    }

    /// The first reason that applies is the one given.
    #[test]
    fn a_break_point_is_set_aside_for_the_first_reason() {
        let a: Vec<bool> = (0..40).map(|i| i % 2 == 0).collect();
        let test: Vec<Vec<usize>> = vec![(0..20).collect(), (20..40).collect()];
        let e = vec![0.5; 40];
        let rule = |min_kept, min_ess, max_newly_trimmed| OverlapRule {
            min_kept,
            min_ess,
            max_newly_trimmed,
            ..OverlapRule::default()
        };
        // 10 kept cells per arm of a training fold, 20 effective per arm
        let round_one = vec![0.5; 40];
        let now_trims_one: Vec<f64> = (0..40).map(|i| if i == 1 { 0.0 } else { 0.5 }).collect();
        assert_eq!(
            rule(10, 20.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            None
        );
        assert_eq!(
            rule(11, 0.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            Some(SetAside::FewKept)
        );
        assert_eq!(
            rule(1, 21.0, 1.0).overlap(&a, &e, None, &test).set_aside,
            Some(SetAside::FewEffective)
        );
        let newly = rule(1, 0.0, 0.01).overlap(&a, &now_trims_one, Some(&round_one), &test);
        assert_eq!(newly.set_aside, Some(SetAside::NewlyTrimmed));
        assert!((newly.newly_trimmed - 1.0 / 40.0).abs() < 1e-12);
    }

    #[test]
    fn ess_is_the_thinner_arms() {
        // exposed: weights 0.5, 0.5 (ess 2); unexposed: 0.5, 0.9; a weight of 0
        // leaves its cell out
        let ess = arm_ess(
            &[true, true, false, false, false],
            &[0.5, 0.5, 0.5, 0.9, 0.0],
        );
        assert!((ess - 1.96 / 1.06).abs() < 1e-12, "{ess}");
        assert_eq!(arm_ess(&[true, true], &[0.5, 0.5]), 0.0);
    }
}
