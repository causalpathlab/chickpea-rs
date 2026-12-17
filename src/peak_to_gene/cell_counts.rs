//! The counts of the cells fine-mapped on (those that pass QC), read
//! sparse: each cell's RNA and ATAC depth from one pass over the cells,
//! then any rows (genes or peaks) as their nonzero cells. A gene's
//! expression is `log1p` of its counts per 10^4 of the cell's RNA counts; a
//! peak's TF-IDF is `log1p(10^4 · tf · idf)`, `tf` its counts over the
//! cell's ATAC counts and `idf` the cells over those it is open in.
//! Nothing here holds a dense cells × rows matrix.

use super::loco_confounders::SparseFeatures;
use super::peak_exposures::SparseCounts;
use crate::prelude::*;
use nalgebra::DMatrix;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHasher};
use std::hash::{BuildHasher, Hash, Hasher};

/// Columns read at a time.
const BLOCK: usize = 1024;
/// Expression is counts per this many of a cell's RNA counts (and TF-IDF
/// scaled alike).
const SCALE: f64 = 1e4;

/// The counts of `data`'s kept cells.
pub struct CellCounts<'a> {
    data: &'a SparseIoVec,
    /// Per loaded cell, its index among the kept cells.
    kept_of: Vec<Option<u32>>,
    /// Per kept cell, its RNA counts.
    rna_depth: Vec<f64>,
    /// Per kept cell, its ATAC counts.
    atac_depth: Vec<f64>,
    /// Per row of `data`, the variance of its expression over the kept
    /// cells (0 for an ATAC row).
    row_var: Vec<f64>,
    /// Per row of `data`, the kept cells it is nonzero in.
    row_open: Vec<f64>,
    /// Of every cell's counts, in order.
    hash: u64,
}

/// Column blocks are summed in this many groups, each in order, and the
/// groups added in order: the sums do not depend on the threads.
const GROUPS: usize = 64;

/// A group's running sums: each kept cell's depths, per RNA row the sum
/// and sum of squares of expression, and per row its nonzero cells.
struct Sums {
    depths: Vec<(u32, f64, f64)>,
    sum: Vec<f64>,
    sumsq: Vec<f64>,
    open: Vec<u32>,
    /// Each cell's hash of its counts, kept or not.
    hashes: Vec<u64>,
}

impl Sums {
    fn zero(rna_rows: usize, rows: usize) -> Self {
        Self {
            depths: Vec::new(),
            sum: vec![0.0; rna_rows],
            sumsq: vec![0.0; rna_rows],
            open: vec![0; rows],
            hashes: Vec::new(),
        }
    }

    fn add(mut self, other: Self) -> Self {
        self.depths.extend(other.depths);
        self.hashes.extend(other.hashes);
        for (a, b) in [(&mut self.sum, &other.sum), (&mut self.sumsq, &other.sumsq)] {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        }
        self.open
            .iter_mut()
            .zip(&other.open)
            .for_each(|(x, y)| *x += y);
        self
    }
}

/// The `k` of `rows` with the largest positive `stat`, largest first.
fn top_k(rows: &[usize], k: usize, stat: &[f64]) -> Vec<usize> {
    let mut by: Vec<usize> = rows.iter().copied().filter(|&r| stat[r] > 0.0).collect();
    by.sort_by(|&a, &b| stat[b].total_cmp(&stat[a]));
    by.truncate(k);
    by
}

impl<'a> CellCounts<'a> {
    /// One pass over the cells of `data` that `keep` (`is_rna` tells each
    /// row's side).
    pub fn new(data: &'a SparseIoVec, keep: &[bool], is_rna: &[bool]) -> anyhow::Result<Self> {
        let (nrows, ncols) = (data.num_rows(), data.num_columns());
        anyhow::ensure!(
            is_rna.len() == nrows,
            "{} sides for {nrows} rows",
            is_rna.len()
        );
        anyhow::ensure!(
            keep.len() == ncols,
            "{} flags for {ncols} cells",
            keep.len()
        );
        let mut n = 0u32;
        let kept_of: Vec<Option<u32>> = keep
            .iter()
            .map(|&k| {
                k.then(|| {
                    n += 1;
                    n - 1
                })
            })
            .collect();
        let n = n as usize;
        // each RNA row's index among the RNA rows
        let mut n_rna = 0;
        let rna_of: Vec<Option<usize>> = is_rna
            .iter()
            .map(|&r| {
                r.then(|| {
                    n_rna += 1;
                    n_rna - 1
                })
            })
            .collect();
        let n_blocks = ncols.div_ceil(BLOCK);
        let per_group = n_blocks.div_ceil(GROUPS).max(1);
        let groups = (0..n_blocks.div_ceil(per_group))
            .into_par_iter()
            .map(|g| -> anyhow::Result<Sums> {
                let mut s = Sums::zero(n_rna, nrows);
                for b in g * per_group..((g + 1) * per_group).min(n_blocks) {
                    let lb = b * BLOCK;
                    let block = data.read_columns_csc(lb..(lb + BLOCK).min(ncols))?;
                    for (j, col) in block.col_iter().enumerate() {
                        let entries = || col.row_indices().iter().zip(col.values());
                        let mut hash = FxHasher::default();
                        for (&r, &v) in entries() {
                            (r, v.to_bits()).hash(&mut hash);
                        }
                        s.hashes.push(hash.finish());
                        let Some(c) = kept_of[lb + j] else {
                            continue;
                        };
                        let (mut rna, mut atac) = (0.0, 0.0);
                        for (&r, &v) in entries() {
                            s.open[r] += 1;
                            if is_rna[r] {
                                rna += f64::from(v);
                            } else {
                                atac += f64::from(v);
                            }
                        }
                        s.depths.push((c, rna, atac));
                        if rna > 0.0 {
                            for (&r, &v) in entries() {
                                if let Some(i) = rna_of[r] {
                                    let x = (SCALE * f64::from(v) / rna).ln_1p();
                                    s.sum[i] += x;
                                    s.sumsq[i] += x * x;
                                }
                            }
                        }
                    }
                }
                Ok(s)
            })
            .collect::<anyhow::Result<Vec<Sums>>>()?;
        let sums = groups.into_iter().fold(Sums::zero(n_rna, nrows), Sums::add);
        let (mut rna_depth, mut atac_depth) = (vec![0.0; n], vec![0.0; n]);
        for (c, rna, atac) in sums.depths {
            rna_depth[c as usize] = rna;
            atac_depth[c as usize] = atac;
        }
        let m = n.max(1) as f64;
        let row_var = rna_of
            .iter()
            .map(|i| {
                i.map_or(0.0, |i| {
                    let (s, q) = (sums.sum[i] / m, sums.sumsq[i] / m);
                    (q - s * s).max(0.0)
                })
            })
            .collect();
        Ok(Self {
            data,
            kept_of,
            rna_depth,
            atac_depth,
            row_var,
            row_open: sums.open.iter().map(|&o| f64::from(o)).collect(),
            hash: FxBuildHasher.hash_one(&sums.hashes),
        })
    }

    /// A hash of every count read, those of the cells not kept among them.
    #[must_use]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Number of kept cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rna_depth.len()
    }

    /// The `k` of `rows` whose expression varies most, in order of
    /// decreasing variance.
    #[must_use]
    pub fn most_variable(&self, rows: &[usize], k: usize) -> Vec<usize> {
        top_k(rows, k, &self.row_var)
    }

    /// The `k` of `rows` open in the most cells, in order of decreasing
    /// cells.
    #[must_use]
    pub fn most_open(&self, rows: &[usize], k: usize) -> Vec<usize> {
        top_k(rows, k, &self.row_open)
    }

    /// Each of `rows`: its counts in the kept cells, sparse.
    pub fn rows(&self, rows: &[usize]) -> anyhow::Result<Vec<SparseCounts>> {
        let (_, triplets) = self.data.rows_triplets(rows.iter().copied())?;
        let mut nz: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); rows.len()];
        for (r, c, v) in triplets {
            if let Some(i) = self.kept_of[c as usize] {
                let (cells, values) = &mut nz[r as usize];
                cells.push(i);
                values.push(v);
            }
        }
        nz.into_iter()
            .map(|(cells, values)| SparseCounts::new(self.len(), cells, values))
            .collect()
    }

    /// A gene's expression in every kept cell, from its counts.
    #[must_use]
    pub fn expression(&self, gene: &SparseCounts) -> Vec<f64> {
        let mut y = vec![0.0; self.len()];
        for (i, v) in gene.nonzeros() {
            y[i] = self.normalized(i, v);
        }
        y
    }

    /// Each kept cell's ATAC counts.
    #[must_use]
    pub fn atac_depths(&self) -> &[f64] {
        &self.atac_depth
    }

    /// The kept cells row `row` is nonzero in.
    #[must_use]
    pub fn open_cells(&self, row: usize) -> f64 {
        self.row_open[row]
    }

    /// Kept cells × `rows` (RNA rows): their expression, sparse.
    pub fn sparse_expression(&self, rows: &[usize]) -> anyhow::Result<SparseFeatures> {
        self.sparse(rows, |i, v, _| self.normalized(i, v))
    }

    /// Kept cells × `rows` (ATAC rows): their TF-IDF, sparse.
    pub fn sparse_tf_idf(&self, rows: &[usize]) -> anyhow::Result<SparseFeatures> {
        let n = self.len() as f64;
        self.sparse(rows, |i, v, r| {
            let depth = self.atac_depth[i];
            if depth > 0.0 {
                (SCALE * v / depth * n / self.row_open[r]).ln_1p()
            } else {
                0.0
            }
        })
    }

    /// Kept cells × `rows`, each nonzero count `v` of cell `i` in row `r`
    /// as `value(i, v, r)`.
    fn sparse(
        &self,
        rows: &[usize],
        value: impl Fn(usize, f64, usize) -> f64,
    ) -> anyhow::Result<SparseFeatures> {
        let features: Vec<Vec<(usize, f64)>> = self
            .rows(rows)?
            .iter()
            .zip(rows)
            .map(|(f, &r)| f.nonzeros().map(|(i, v)| (i, value(i, v, r))).collect())
            .collect();
        Ok(SparseFeatures::from_features(self.len(), &features))
    }

    fn normalized(&self, cell: usize, count: f64) -> f64 {
        let depth = self.rna_depth[cell];
        if depth > 0.0 {
            (SCALE * count / depth).ln_1p()
        } else {
            0.0
        }
    }

    /// The kept cells' rows of `per_cell` (one row per loaded cell).
    #[must_use]
    pub fn kept_rows(&self, per_cell: &DMatrix<f32>) -> DMatrix<f64> {
        let rows: Vec<usize> = (0..self.kept_of.len())
            .filter(|&c| self.kept_of[c].is_some())
            .collect();
        per_cell.select_rows(&rows).map(f64::from)
    }

    /// Kept cells × `n_batches`: each kept cell's batch (of `batch`, per
    /// loaded cell), one-hot.
    #[must_use]
    pub fn batch_indicators(&self, batch: &[u32], n_batches: usize) -> DMatrix<f64> {
        let mut onehot = DMatrix::<f64>::zeros(self.len(), n_batches);
        for (c, &b) in batch.iter().enumerate() {
            if let Some(i) = self.kept_of[c] {
                onehot[(i as usize, b as usize)] = 1.0;
            }
        }
        onehot
    }

    /// Each kept cell's RNA and ATAC counts, as `log1p`.
    #[must_use]
    pub fn log_depths(&self) -> [Vec<f64>; 2] {
        [&self.rna_depth, &self.atac_depth].map(|d| d.iter().map(|&d| d.ln_1p()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hash of `counts` (row, cell, count), the last of 3 cells not kept.
    fn hash(counts: &[(u64, u64, f32)]) -> u64 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.zarr").to_string_lossy().into_owned();
        let mut file = create_sparse_from_triplets(
            counts,
            (2, 3, counts.len()),
            Some(&path),
            Some(&SparseIoBackend::Zarr),
        )
        .unwrap();
        file.register_row_names_vec(&["G1".into(), "G2".into()]);
        file.register_column_names_vec(&["C1".into(), "C2".into(), "C3".into()]);
        let mut data = SparseIoVec::new();
        data.push(std::sync::Arc::from(file), None).unwrap();
        CellCounts::new(&data, &[true, true, false], &[true, true])
            .unwrap()
            .hash()
    }

    #[test]
    fn the_hash_is_of_every_count() {
        let counts = [(0, 0, 1.0), (1, 1, 1.0), (0, 2, 1.0)];
        assert_eq!(hash(&counts), hash(&counts));
        // the same total in each cell, and the same open cells of each row
        let shuffled = [(1, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)];
        assert_ne!(hash(&counts), hash(&shuffled));
        // another count in the cell not kept
        let dropped = [(0, 0, 1.0), (1, 1, 1.0), (0, 2, 2.0)];
        assert_ne!(hash(&counts), hash(&dropped));
    }
}
