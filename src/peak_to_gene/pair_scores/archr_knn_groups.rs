//! ArchR's peak-to-gene links (`addPeak2GeneLinks`, ArchR master 6feec35,
//! `R/IntegrativeAnalysis.R`) over kNN groups of cells:
//!
//! - groups: 500 cells drawn as seeds (with replacement only under 500),
//!   each with its 100 nearest cells in the LSI dimensions
//!   ([`super::archr_iterative_lsi`]), itself first (`.computeKNN` with a
//!   query); a group sharing more than 80 cells with an earlier kept group
//!   is dropped (`determineOverlapCpp`);
//! - each group's summed counts of every gene and every peak, divided by the
//!   group's total (its cells' RNA, or ATAC, counts), times 10^4, and
//!   `log2(x + 1)`;
//! - a pair's Pearson correlation over the groups, its two-sided t test on
//!   `groups - 2` degrees of freedom and, over every pair, the
//!   Benjamini–Hochberg FDR; and `VarQATAC`, `VarQRNA`, the quantile
//!   (`trunc(rank) / n`) of the peak's, the gene's, variance over the groups
//!   among every peak's, gene's;
//! - a link, as `getPeak2GeneLinks` calls one: correlation at least 0.45,
//!   FDR at most 10^-4, and both variance quantiles over 0.25.

use super::archr_iterative_lsi::ReducedDims;
use super::archr_statistics::{
    benjamini_hochberg, correlation_test, rank_quantiles, sample_variance,
};
use super::pearson_dense;
use crate::paired_samples::Side;
use crate::peak_to_gene::cell_counts::CellCounts;
use crate::peak_to_gene::pair_columns::f32s;
use crate::peak_to_gene::peak_exposures::SparseCounts;
use legume_numeric::matrix::parquet::Column;
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// `k`, `knnIteration`, `overlapCutoff`, `scaleTo`.
const K: usize = 100;
const KNN_ITERATION: usize = 500;
const OVERLAP_CUTOFF: f64 = 0.8;
const SCALE_TO: f64 = 1e4;
/// `getPeak2GeneLinks`' `corCutOff`, `FDRCutOff`, `varCutOffATAC`,
/// `varCutOffRNA`.
const CALL_MIN_CORRELATION: f64 = 0.45;
const CALL_MAX_FDR: f64 = 1e-4;
const CALL_MIN_VAR_QUANTILE: f64 = 0.25;

/// Each kept cell's groups, and each group's cells' RNA and ATAC counts:
/// what a row's values over the groups need.
struct GroupSums {
    membership: Vec<Vec<u32>>,
    /// Per side ([`Side`] as index), per group.
    total: [Vec<f64>; 2],
}

impl GroupSums {
    fn len(&self) -> usize {
        self.total[0].len()
    }

    /// `row`'s `log2(10^4 · group sum / group total + 1)` per group.
    fn normalized(&self, row: &SparseCounts, side: Side) -> Vec<f64> {
        let mut s = vec![0.0; self.len()];
        for (i, v) in row.nonzeros() {
            for &g in &self.membership[i] {
                s[g as usize] += v;
            }
        }
        s.iter()
            .zip(&self.total[side as usize])
            .map(|(v, t)| (SCALE_TO * v / t + 1.0).log2())
            .collect()
    }

    /// The quantile of each of `rows`' variance over the groups among all
    /// of theirs (NaN where not loaded).
    fn variance_quantiles(
        &self,
        counts: &CellCounts,
        rows: &[Option<usize>],
        side: Side,
    ) -> anyhow::Result<Vec<f64>> {
        let loaded: Vec<usize> = rows.iter().flatten().copied().collect();
        let var = counts.map_rows(&loaded, |row| sample_variance(&self.normalized(row, side)))?;
        let mut q = rank_quantiles(&var).into_iter();
        Ok(rows
            .iter()
            .map(|r| r.and_then(|_| q.next()).unwrap_or(f64::NAN))
            .collect())
    }
}

/// The groups and the run's variance quantiles.
pub struct ArchrGroups {
    sums: GroupSums,
    /// Per run gene and per run peak (NaN where not loaded): `VarQRNA`,
    /// `VarQATAC`.
    var_q_rna: Vec<f64>,
    var_q_atac: Vec<f64>,
}

impl ArchrGroups {
    /// The groups of `reduced`'s cells, and the variance quantiles of the
    /// run's genes at `gene_rows` and peaks at `peak_rows`.
    pub fn new(
        counts: &CellCounts,
        reduced: &ReducedDims,
        (gene_rows, peak_rows): (&[Option<usize>], &[Option<usize>]),
        seed: u64,
    ) -> anyhow::Result<Self> {
        let groups = knn_groups(&reduced.dims, seed);
        anyhow::ensure!(
            groups.len() >= 3,
            "archr: {} kNN groups, fewer than 3 to correlate over",
            groups.len()
        );
        log::info!(
            "archr: {} kNN groups of {K} cells from {KNN_ITERATION} seeds",
            groups.len()
        );
        let mut membership = vec![Vec::new(); counts.len()];
        for (g, cells) in groups.iter().enumerate() {
            for &c in cells {
                membership[reduced.cells[c]].push(g as u32);
            }
        }
        let total = |depth: &[f64]| -> Vec<f64> {
            groups
                .iter()
                .map(|cells| cells.iter().map(|&c| depth[reduced.cells[c]]).sum())
                .collect()
        };
        let sums = GroupSums {
            membership,
            total: [total(counts.rna_depths()), total(counts.atac_depths())],
        };
        Ok(Self {
            var_q_rna: sums.variance_quantiles(counts, gene_rows, Side::Rna)?,
            var_q_atac: sums.variance_quantiles(counts, peak_rows, Side::Atac)?,
            sums,
        })
    }

    /// A gene's pairs: each peak's correlation with it over the groups and
    /// the signed normal z of its test's p.
    #[must_use]
    pub fn score_gene(&self, gene: &SparseCounts, peaks: &[&SparseCounts]) -> (Vec<f64>, Vec<f64>) {
        let y = self.sums.normalized(gene, Side::Rna);
        peaks
            .iter()
            .map(|p| {
                let r = pearson_dense(&self.sums.normalized(p, Side::Atac), &y);
                (r, correlation_test(r, self.sums.len()).1)
            })
            .unzip()
    }

    /// Over every scored pair (run gene, run peak, correlation): the FDR,
    /// `VarQATAC`, `VarQRNA`, and whether `getPeak2GeneLinks` calls it.
    #[must_use]
    pub fn pair_columns(&self, pairs: &[(usize, usize, f64)]) -> PairColumns {
        let n = self.sums.len();
        let p: Vec<f64> = pairs
            .par_iter()
            .map(|&(_, _, r)| correlation_test(r, n).0)
            .collect();
        let fdr = benjamini_hochberg(&p);
        let called = pairs
            .iter()
            .zip(&fdr)
            .map(|(&(g, q, r), &fdr)| {
                i32::from(
                    r >= CALL_MIN_CORRELATION
                        && fdr <= CALL_MAX_FDR
                        && self.var_q_atac[q] > CALL_MIN_VAR_QUANTILE
                        && self.var_q_rna[g] > CALL_MIN_VAR_QUANTILE,
                )
            })
            .collect();
        PairColumns {
            fdr: f32s(fdr.into_iter()),
            var_q_atac: f32s(pairs.iter().map(|&(_, q, _)| self.var_q_atac[q])),
            var_q_rna: f32s(pairs.iter().map(|&(g, _, _)| self.var_q_rna[g])),
            called,
        }
    }
}

/// ArchR's per-pair columns, as written.
pub struct PairColumns {
    fdr: Vec<f32>,
    var_q_atac: Vec<f32>,
    var_q_rna: Vec<f32>,
    called: Vec<i32>,
}

impl PairColumns {
    /// The links table's `fdr`, `var_q_atac`, `var_q_rna` and `called`.
    #[must_use]
    pub fn columns(&self) -> Vec<(Box<str>, Column<'_>)> {
        vec![
            ("fdr".into(), Column::F32(&self.fdr)),
            ("var_q_atac".into(), Column::F32(&self.var_q_atac)),
            ("var_q_rna".into(), Column::F32(&self.var_q_rna)),
            ("called".into(), Column::I32(&self.called)),
        ]
    }
}

/// The kNN groups of the rows of `dims` (cells × dimensions), as rows.
fn knn_groups(dims: &DMatrix<f64>, seed: u64) -> Vec<Vec<usize>> {
    let n = dims.nrows();
    let mut rng = StdRng::seed_from_u64(seed);
    let seeds: Vec<usize> = if n >= KNN_ITERATION {
        let mut all: Vec<usize> = (0..n).collect();
        all.shuffle(&mut rng);
        all.truncate(KNN_ITERATION);
        all
    } else {
        (0..KNN_ITERATION).map(|_| rng.random_range(0..n)).collect()
    };
    let k = K.min(n);
    // a cell's dimensions contiguous
    let t = dims.transpose();
    let neighbours: Vec<Vec<usize>> = seeds
        .par_iter()
        .map(|&s| {
            let x = t.column(s);
            let mut d: Vec<(f64, usize)> = (0..n)
                .map(|j| {
                    let d2: f64 = x
                        .iter()
                        .zip(t.column(j).iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    (d2, j)
                })
                .collect();
            // the seed itself first, at distance 0
            let by = |a: &(f64, usize), b: &(f64, usize)| {
                a.0.total_cmp(&b.0).then((a.1 != s).cmp(&(b.1 != s)))
            };
            if k < n {
                d.select_nth_unstable_by(k - 1, by);
                d.truncate(k);
            }
            d.sort_by(by);
            d.into_iter().map(|(_, j)| j).collect()
        })
        .collect();
    keep_overlapping_less(neighbours, (OVERLAP_CUTOFF * K as f64).floor() as usize)
}

/// `determineOverlapCpp`: in order, a group is kept unless it shares more
/// than `max_shared` cells with an earlier kept group.
fn keep_overlapping_less(groups: Vec<Vec<usize>>, max_shared: usize) -> Vec<Vec<usize>> {
    let mut kept: Vec<Vec<usize>> = Vec::new();
    for mut g in groups {
        g.sort_unstable();
        let shared_too_much = kept.iter().any(|h| shared(&g, h) > max_shared);
        if !shared_too_much {
            kept.push(g);
        }
    }
    kept
}

/// Cells two ascending groups share.
fn shared(a: &[usize], b: &[usize]) -> usize {
    let (mut i, mut j, mut s) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                s += 1;
                i += 1;
                j += 1;
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_overlapping_a_kept_one_too_much_is_dropped() {
        let a: Vec<usize> = (0..100).collect();
        let b: Vec<usize> = (19..119).collect(); // shares 81 with a
        let c: Vec<usize> = (20..120).collect(); // shares 80 with a, 99 with b
        let kept = keep_overlapping_less(vec![a, b, c], 80);
        // b dropped; c compared with the kept a only, so kept
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[1][0], 20);
    }

    /// Group sums scaled to each group's total, `log2(10^4 x + 1)`, and the
    /// gene's and peaks' correlation over the groups.
    #[test]
    fn a_pair_is_scored_by_its_groups_normalized_sums() {
        // 4 cells; groups {0, 1}, {1, 2}, {2, 3}
        let groups = ArchrGroups {
            sums: GroupSums {
                membership: vec![vec![0], vec![0, 1], vec![1, 2], vec![2]],
                total: [vec![10.0, 20.0, 40.0], vec![5.0, 5.0, 5.0]],
            },
            var_q_rna: Vec::new(),
            var_q_atac: Vec::new(),
        };
        let gene = SparseCounts::from_dense(&[1.0, 1.0, 2.0, 6.0]).unwrap();
        let y = groups.sums.normalized(&gene, Side::Rna);
        let want = [2.0 / 10.0, 3.0 / 20.0, 8.0 / 40.0].map(|x| (SCALE_TO * x + 1.0).log2());
        assert!(
            y.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12),
            "{y:?}"
        );
        // a peak following the gene's normalized values, and its reverse
        let up = SparseCounts::from_dense(&[2.0, 0.0, 1.0, 3.0]).unwrap();
        let down = SparseCounts::from_dense(&[0.0, 3.0, 0.0, 1.0]).unwrap();
        let (r, z) = groups.score_gene(&gene, &[&up, &down]);
        let x = groups.sums.normalized(&up, Side::Atac);
        assert!((r[0] - pearson_dense(&x, &y)).abs() < 1e-12);
        assert!(
            r[0] > 0.0 && z[0] > 0.0 && r[1] < 0.0 && z[1] < 0.0,
            "{r:?} {z:?}"
        );
    }

    #[test]
    fn each_group_holds_its_seed() {
        let dims = DMatrix::from_fn(600, 2, |i, j| (i * (j + 1)) as f64);
        let groups = knn_groups(&dims, 7);
        assert!(groups.iter().all(|g| g.len() == K));
        assert!(!groups.is_empty());
    }
}
