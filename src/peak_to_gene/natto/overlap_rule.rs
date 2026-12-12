//! The overlap, in one place: which cells a break point's contrast uses.
//!
//! The overlap is the cells whose propensity is in `[trim, 1 - trim]`,
//! where both arms are possible. Cells outside it are left out, not
//! clipped; those in it are weighted by `e (1 - e)` ([`overlap_weights`]).
//! A break point whose arm has no cell in the overlap of some training
//! fold has no contrast: it is set aside. Which peaks and break points are
//! tested at all is the run's one rule, `--min-arm-cells`, shared by every
//! method.
//!
//! The rest is reported, not acted on: the share of cells outside the
//! overlap, the share of all cells that were in round 1's overlap and are
//! outside a later round's (fqtl-rs NATTO's `max_trimmed`: they leave once
//! the selected effects, `eta`, enter the propensity), the fewest cells in
//! the overlap in an arm of a training fold, and the effective cells of the
//! thinner arm. Round 1's overlap comes from the propensity the peak was
//! made with, so nothing is carried from round to round.

use super::effect_contrasts::overlap_weights;
use anyhow::{ensure, Result};

/// The overlap's setting, natto's `--trim`.
#[derive(clap::Args, Debug, Clone, Copy, serde::Serialize)]
pub struct OverlapRule {
    /// The overlap is the cells with a propensity in `[trim, 1 - trim]`.
    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 0.01,
        help = "The overlap: the cells with a propensity in [trim, 1 - trim]; a contrast leaves the rest out",
        long_help = "The overlap: the cells with a propensity in [trim, 1 - trim], where both arms are possible.\n\
                     A contrast leaves the rest out, not clipped, and weights the cells in it by e(1 - e)."
    )]
    pub trim: f64,
}

impl Default for OverlapRule {
    fn default() -> Self {
        Self { trim: 0.01 }
    }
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
}

impl Overlap {
    /// An arm has no cell in the overlap of some training fold: no
    /// contrast.
    #[must_use]
    pub fn set_aside(&self) -> bool {
        self.fewest_in_overlap == 0
    }
}

impl OverlapRule {
    /// Checks the settings.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.trim > 0.0 && self.trim < 0.5,
            "trim must be in (0, 0.5)"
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
        Overlap {
            in_overlap,
            w,
            fewest_effective,
            outside_overlap,
            left_overlap,
            fewest_in_overlap,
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

    /// Only an arm with no cell in the overlap of a training fold sets a
    /// break point aside; a thin arm is reported, not set aside.
    #[test]
    fn only_an_empty_arm_in_the_overlap_sets_a_break_point_aside() {
        let rule = OverlapRule::default();
        let a: Vec<bool> = (0..40).map(|i| i < 4).collect();
        // exposed cells 0..4; fold 1 holds out cells 0..20, so its training
        // fold has no exposed cell
        let test: Vec<Vec<usize>> = vec![(0..20).collect(), (20..40).collect()];
        let e = vec![0.5; 40];
        let o = rule.overlap(&a, &e, None, &test);
        assert!(o.set_aside() && o.fewest_in_overlap == 0);
        // one exposed cell in each fold: thin, still estimated
        let a: Vec<bool> = (0..40).map(|i| i == 0 || i == 20).collect();
        let o = rule.overlap(&a, &e, None, &test);
        assert!(!o.set_aside() && o.fewest_in_overlap == 1);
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
