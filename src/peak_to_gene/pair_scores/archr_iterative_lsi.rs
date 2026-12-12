//! ArchR's IterativeLSI (`addIterativeLSI`, ArchR master 6feec35,
//! `R/IterativeLSI.R`) on the run's peaks, with its defaults, and its
//! dimensions as `addPeak2GeneLinks` takes them (`getReducedDims`):
//!
//! 1. the 25,000 peaks with the most counts, after the 2,500 with the most
//!    (as ArchR: `floor((1 - 0.995) · 500,000)`, and only when more than
//!    2.25 · 25,000 peaks have a count);
//! 2. LSI of those (`.computeLSI`, `LSIMethod = 2`): binarized; a cell's
//!    term frequency over its open peaks, the inverse document frequency
//!    `cells / cells open`, `log(10^4 · tf · idf + 1)`; the leading 30
//!    singular vectors (legume-numeric's randomized SVD, where ArchR runs
//!    `irlba`), each cell at `V · D`. Cells at or past the 2% and 98%
//!    quantiles of open peaks are left out of the fit and projected onto
//!    it (scaled by their open peaks among those the fit kept), and a cell
//!    with none has no coordinates;
//! 3. clusters ([`super::archr_lsi_clusters`]) on the dimensions, each cell
//!    z-scored across them (`.scaleDims`), whose |correlation| with
//!    `log10(depth + 1)` is at most 0.75;
//! 4. the 25,000 peaks whose `log2(10^4 · x / colSums(x) + 1)` varies most
//!    across the clusters' summed counts, from the 500,000 with the most
//!    counts (or step 1's peaks with one cluster);
//! 5. LSI of those, on every cell, z-scored per cell, and its dimensions
//!    among the first 30 correlated with depth at most 0.75.
//!
//! Over 10,000 cells, steps 2 and 3 take 10,000 drawn across the samples
//! in proportion, each from cells within its sample's 1% and 99% depth
//! quantiles. Under 500 cells, nothing is drawn, no cell is left out of a
//! fit as an outlier, and bias is not tested, as ArchR. Depth is the cell's
//! ATAC counts in peaks (ArchR's `nFrags` counts fragments).

use super::archr_lsi_clusters::archr_lsi_clusters;
use super::archr_statistics::{abs_cor_to_depth, r_quantile, row_z_scores, sample_variance};
use crate::peak_to_gene::cell_counts::CellCounts;
use legume_numeric::matrix::traits::{RandomizedAlgs, RsvdArgs};
use log::info;
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

/// `dimsToUse = 1:30`: the LSI's dimensions.
const LSI_DIMENSIONS: usize = 30;
/// `varFeatures`, `totalFeatures`, `filterQuantile`, `scaleTo`.
const VAR_FEATURES: usize = 25_000;
const TOTAL_FEATURES: usize = 500_000;
const FILTER_QUANTILE: f64 = 0.995;
const SCALE_TO: f64 = 1e4;
/// `outlierQuantiles`.
const OUTLIER_QUANTILES: [f64; 2] = [0.02, 0.98];
/// `sampleCellsPre`.
const SAMPLE_CELLS_PRE: usize = 10_000;
/// `corCutOff`: dimensions correlated with depth past it are not used.
const DEPTH_COR_CUTOFF: f64 = 0.75;
/// Under this many cells ArchR turns off drawing cells, outliers and bias.
const FEW_CELLS: usize = 500;

/// The cells' LSI dimensions as ArchR's peak-to-gene links use them.
pub struct ReducedDims {
    /// The kept cells that have coordinates, ascending.
    pub cells: Vec<usize>,
    /// Those cells × the dimensions used, each cell z-scored across all 30.
    pub dims: DMatrix<f64>,
}

/// One LSI's dimensions: its cells with coordinates, those z-scored per
/// cell, the cells' `log10(depth + 1)`, the dimensions within the depth
/// cut-off, and the largest |correlation| with depth.
struct LsiDims {
    cells: Vec<usize>,
    scaled: DMatrix<f64>,
    at_depth: Vec<f64>,
    dims: Vec<usize>,
    max_depth_cor: f64,
}

/// ArchR's IterativeLSI of the kept cells of `counts` on the peaks at
/// `peak_rows`; `cell_sample` is each kept cell's sample.
pub fn archr_iterative_lsi(
    counts: &CellCounts,
    peak_rows: &[usize],
    cell_sample: &[u32],
    seed: u64,
) -> anyhow::Result<ReducedDims> {
    let n = counts.len();
    let few = n < FEW_CELLS;
    let depth: Vec<f64> = counts
        .atac_depths()
        .iter()
        .map(|d| (d + 1.0).log10())
        .collect();
    let row_sums = counts.map_rows(peak_rows, |r| r.nonzeros().map(|(_, v)| v).sum::<f64>())?;

    // iteration 1: the most open peaks, on cells drawn when there are many
    let first = top_features(&row_sums);
    let mut rng = StdRng::seed_from_u64(seed);
    let drawn: Vec<usize> = if few || n <= SAMPLE_CELLS_PRE {
        (0..n).collect()
    } else {
        sample_by_sample(cell_sample, &depth, &mut rng)
    };
    info!(
        "archr: LSI 1 of 2 on {} peaks and {} cells",
        first.len(),
        drawn.len()
    );
    let one = lsi_dims(counts, &rows_at(peak_rows, &first), &drawn, !few, &depth)?;
    anyhow::ensure!(
        one.dims.len() >= 2,
        "archr: fewer than 2 LSI dimensions correlate with depth at most {DEPTH_COR_CUTOFF}"
    );
    let clusters = archr_lsi_clusters(
        &one.scaled.select_columns(&one.dims),
        &one.at_depth,
        !few,
        seed,
    );
    let n_clusters = clusters.iter().max().map_or(0, |m| m + 1);
    info!(
        "archr: {n_clusters} clusters on {} dimensions",
        one.dims.len()
    );

    // iteration 2: the peaks most variable across the clusters, every cell
    let second = if n_clusters <= 1 {
        first
    } else {
        let mut cluster_of = vec![None; n];
        for (&i, &c) in one.cells.iter().zip(&clusters) {
            cluster_of[i] = Some(c);
        }
        variable_features(counts, peak_rows, &row_sums, &cluster_of, n_clusters)?
    };
    let all: Vec<usize> = (0..n).collect();
    info!("archr: LSI 2 of 2 on {} peaks and {n} cells", second.len());
    let two = lsi_dims(counts, &rows_at(peak_rows, &second), &all, !few, &depth)?;
    anyhow::ensure!(
        !two.dims.is_empty(),
        "archr: every LSI dimension correlates with depth past {DEPTH_COR_CUTOFF}"
    );
    info!(
        "archr: {} of {} LSI dimensions within the depth cut-off (largest |cor| {:.2}), {} cells",
        two.dims.len(),
        two.scaled.ncols().min(LSI_DIMENSIONS),
        two.max_depth_cor,
        two.cells.len()
    );
    Ok(ReducedDims {
        dims: two.scaled.select_columns(&two.dims),
        cells: two.cells,
    })
}

/// The LSI of the peaks at `rows` over `cells` ([`lsi_of`]), z-scored per
/// cell, and its dimensions among the first 30 whose |correlation| with
/// `depth` is at most the cut-off.
fn lsi_dims(
    counts: &CellCounts,
    rows: &[usize],
    cells: &[usize],
    outliers: bool,
    depth: &[f64],
) -> anyhow::Result<LsiDims> {
    let (cells, coords) = lsi_of(counts, rows, cells, outliers)?;
    let scaled = row_z_scores(&coords);
    let at_depth: Vec<f64> = cells.iter().map(|&i| depth[i]).collect();
    let cor = abs_cor_to_depth(&scaled, &at_depth);
    let dims = (0..cor.len().min(LSI_DIMENSIONS))
        .filter(|&d| cor[d] <= DEPTH_COR_CUTOFF)
        .collect();
    Ok(LsiDims {
        cells,
        scaled,
        at_depth,
        dims,
        max_depth_cor: cor.iter().copied().fold(0.0, f64::max),
    })
}

/// The rows at positions `at` of `rows`.
fn rows_at(rows: &[usize], at: &[usize]) -> Vec<usize> {
    at.iter().map(|&k| rows[k]).collect()
}

/// Positions of the `skip + 1`-th to `skip + k`-th largest `v`, ranked as
/// R's `order(v, decreasing = TRUE)` ranks them (ties in their order),
/// ascending.
fn top_ascending(v: &[f64], skip: usize, k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    order.truncate(skip + k);
    let mut top = order.split_off(skip.min(order.len()));
    top.sort_unstable();
    top
}

/// Iteration 1's peaks (positions), ascending: the `varFeatures` with the
/// most counts after the `rmTop` with the most, of those with a count.
fn top_features(row_sums: &[f64]) -> Vec<usize> {
    let remove = ((1.0 - FILTER_QUANTILE) * TOTAL_FEATURES as f64).floor() as usize;
    let nonzero = row_sums.iter().filter(|&&s| s > 0.0).count();
    let skip = if nonzero as f64 > 2.25 * VAR_FEATURES as f64 {
        remove
    } else {
        0
    };
    let mut top = top_ascending(row_sums, skip, VAR_FEATURES);
    top.retain(|&k| row_sums[k] > 0.0);
    top
}

/// `.sampleBySample`: from each sample `ceil(10,000 / n · its cells)`
/// cells, drawn from those within its depth quantiles
/// `[0.02 / 2, 1 - 0.02 / 2]` when there are enough; ascending.
fn sample_by_sample(cell_sample: &[u32], depth: &[f64], rng: &mut StdRng) -> Vec<usize> {
    let n = cell_sample.len();
    let samples = cell_sample.iter().max().map_or(0, |&m| m as usize + 1);
    let (lo, hi) = (
        OUTLIER_QUANTILES[0] / 2.0,
        1.0 - (1.0 - OUTLIER_QUANTILES[1]) / 2.0,
    );
    let mut drawn = Vec::new();
    for s in 0..samples as u32 {
        let cells: Vec<usize> = (0..n).filter(|&i| cell_sample[i] == s).collect();
        let want = ((SAMPLE_CELLS_PRE as f64 / n as f64) * cells.len() as f64).ceil() as usize;
        let d: Vec<f64> = cells.iter().map(|&i| depth[i]).collect();
        let (qlo, qhi) = (r_quantile(&d, lo), r_quantile(&d, hi));
        let within: Vec<usize> = cells
            .iter()
            .copied()
            .filter(|&i| depth[i] >= qlo && depth[i] <= qhi)
            .collect();
        let mut pool = if within.len() >= want { within } else { cells };
        pool.shuffle(rng);
        pool.truncate(want);
        drawn.extend(pool);
    }
    drawn.sort_unstable();
    drawn
}

/// `.computeLSI` (`LSIMethod = 2`, binarized) of the peaks at `rows` over
/// the kept cells `cells`; with `outliers`, the cells at or past the 2%
/// and 98% quantiles of open peaks are projected, not fitted. The cells
/// with coordinates (a cell with no open peak the fit kept has none) and
/// theirs, `V · D`.
fn lsi_of(
    counts: &CellCounts,
    rows: &[usize],
    cells: &[usize],
    outliers: bool,
) -> anyhow::Result<(Vec<usize>, DMatrix<f64>)> {
    let mut position = vec![u32::MAX; counts.len()];
    for (k, &i) in cells.iter().enumerate() {
        position[i] = k as u32;
    }
    // each peak's open cells (positions in `cells`), then each cell's peaks
    let by_row = counts.map_rows(rows, |row| {
        row.nonzeros()
            .filter(|&(i, v)| v > 0.0 && position[i] != u32::MAX)
            .map(|(i, _)| position[i])
            .collect::<Vec<u32>>()
    })?;
    let mut open: Vec<Vec<u32>> = vec![Vec::new(); cells.len()];
    for (f, ks) in by_row.into_iter().enumerate() {
        for k in ks {
            open[k as usize].push(f as u32);
        }
    }
    let col_sum: Vec<f64> = open.iter().map(|o| o.len() as f64).collect();
    let with_any: Vec<usize> = (0..cells.len()).filter(|&k| col_sum[k] > 0.0).collect();
    let fitted: Vec<usize> = if outliers {
        let sums: Vec<f64> = with_any.iter().map(|&k| col_sum[k]).collect();
        let (qlo, qhi) = (
            r_quantile(&sums, OUTLIER_QUANTILES[0]),
            r_quantile(&sums, OUTLIER_QUANTILES[1]),
        );
        with_any
            .into_iter()
            .filter(|&k| col_sum[k] > qlo && col_sum[k] < qhi)
            .collect()
    } else {
        with_any
    };
    anyhow::ensure!(!fitted.is_empty(), "archr: no cell has an open LSI peak");
    // peaks open in some fitted cell, and their inverse document frequency
    let mut row_sum = vec![0.0; rows.len()];
    for &k in &fitted {
        for &f in &open[k] {
            row_sum[f as usize] += 1.0;
        }
    }
    let mut kept_of = vec![None; rows.len()];
    let mut idf = Vec::new();
    for (f, &s) in row_sum.iter().enumerate() {
        if s > 0.0 {
            kept_of[f] = Some(idf.len());
            idf.push(fitted.len() as f64 / s);
        }
    }
    // a cell's open peaks among those kept: all of a fitted cell's, and
    // what `.projectLSI` scales a projected cell by
    let kept_sum: Vec<f64> = open
        .iter()
        .map(|o| o.iter().filter(|&&f| kept_of[f as usize].is_some()).count() as f64)
        .collect();
    // cell `k`'s kept peaks and their `log(10^4 · tf · idf + 1)`
    let (idf, kept_of, kept_sum) = (&idf, &kept_of, &kept_sum);
    let entries = |k: usize| {
        open[k].iter().filter_map(move |&f| {
            kept_of[f as usize].map(|r| (r, (SCALE_TO * idf[r] / kept_sum[k]).ln_1p()))
        })
    };
    // peaks × fitted cells
    let mut offsets = vec![0];
    let (mut row_idx, mut values) = (Vec::new(), Vec::new());
    for &k in &fitted {
        for (r, v) in entries(k) {
            row_idx.push(r);
            values.push(v);
        }
        offsets.push(row_idx.len());
    }
    let x = CscMatrix::try_from_csc_data(idf.len(), fitted.len(), offsets, row_idx, values)
        .map_err(|e| anyhow::anyhow!("archr: LSI matrix: {e}"))?;
    let (u, _, _) = x.rsvd_with(LSI_DIMENSIONS, &RsvdArgs::default())?;
    drop(x);
    // every cell with an open kept peak at t(tf-idf) · U: V · D for a
    // fitted one, `.projectLSI` for an outlier
    let ut = u.transpose();
    let dims = ut.nrows();
    let with_kept: Vec<usize> = (0..cells.len()).filter(|&k| kept_sum[k] > 0.0).collect();
    let coords: Vec<Vec<f64>> = with_kept
        .par_iter()
        .map(|&k| {
            let mut c = vec![0.0; dims];
            for (r, v) in entries(k) {
                c.iter_mut()
                    .zip(ut.column(r).iter())
                    .for_each(|(a, b)| *a += v * b);
            }
            c
        })
        .collect();
    Ok((
        with_kept.iter().map(|&k| cells[k]).collect(),
        DMatrix::from_row_iterator(with_kept.len(), dims, coords.into_iter().flatten()),
    ))
}

/// `.identifyVarFeatures` (`selectionMethod = "var"`): of the
/// `totalFeatures` peaks with the most counts, the `varFeatures` whose
/// `log2(10^4 · x / colSums(x) + 1)` of the clusters' summed counts has the
/// largest variance (each kept cell in cluster `cluster_of`, of
/// `n_clusters`); positions, ascending.
fn variable_features(
    counts: &CellCounts,
    peak_rows: &[usize],
    row_sums: &[f64],
    cluster_of: &[Option<usize>],
    n_clusters: usize,
) -> anyhow::Result<Vec<usize>> {
    let candidates = top_ascending(row_sums, 0, TOTAL_FEATURES);
    let sums = counts.map_rows(&rows_at(peak_rows, &candidates), |row| {
        let mut s = vec![0.0; n_clusters];
        for (i, v) in row.nonzeros() {
            if let Some(c) = cluster_of[i] {
                s[c] += v;
            }
        }
        s
    })?;
    let col_sums: Vec<f64> = (0..n_clusters)
        .map(|c| sums.iter().map(|s| s[c]).sum())
        .collect();
    let var: Vec<f64> = sums
        .iter()
        .map(|s| {
            let x: Vec<f64> = s
                .iter()
                .zip(&col_sums)
                .map(|(v, t)| (SCALE_TO * v / t + 1.0).log2())
                .collect();
            sample_variance(&x)
        })
        .collect();
    Ok(top_ascending(&var, 0, VAR_FEATURES)
        .into_iter()
        .map(|j| candidates[j])
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_open_peaks_after_the_top_are_taken_only_when_there_are_many() {
        // few peaks: the most open 25,000, here all with a count
        let sums = [3.0, 0.0, 5.0, 1.0];
        assert_eq!(top_features(&sums), [0, 2, 3]);
        // many: the 2,500 most open dropped
        let many: Vec<f64> = (0..60_000).map(f64::from).collect();
        let top = top_features(&many);
        assert_eq!(top.len(), VAR_FEATURES);
        assert_eq!(*top.last().unwrap(), 60_000 - 2_500 - 1);
        assert_eq!(top[0], 60_000 - 2_500 - VAR_FEATURES);
    }

    #[test]
    fn ties_keep_their_order_as_rs_order() {
        // order: 1, 2, 0, 3; the 2nd to 3rd
        assert_eq!(top_ascending(&[1.0, 2.0, 2.0, 0.5], 1, 2), [0, 2]);
    }
}
