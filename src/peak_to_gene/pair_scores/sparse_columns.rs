//! Cells × columns, sparse by columns: the peaks the gene-level models
//! (`poisson_regression`, `snapatac2_elastic_net`) regress on.

use super::super::peak_exposures::SparseCounts;

/// Cells × columns, sparse by columns: each column's nonzero cells and
/// values.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseColumns {
    pub n: usize,
    pub cols: Vec<(Vec<u32>, Vec<f64>)>,
}

impl SparseColumns {
    /// The `peaks`' counts over `n` cells, one column each.
    #[must_use]
    pub fn from_counts(peaks: &[&SparseCounts], n: usize) -> Self {
        Self {
            n,
            cols: peaks
                .iter()
                .map(|p| p.nonzeros().map(|(i, v)| (i as u32, v)).unzip())
                .collect(),
        }
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }

    /// The cells `rows` (increasing), renumbered `0..rows.len()`.
    #[must_use]
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        let mut new_of = vec![u32::MAX; self.n];
        for (k, &r) in rows.iter().enumerate() {
            new_of[r] = k as u32;
        }
        let cols = self
            .cols
            .iter()
            .map(|(cells, values)| {
                cells
                    .iter()
                    .zip(values)
                    .filter(|(&c, _)| new_of[c as usize] != u32::MAX)
                    .map(|(&c, &v)| (new_of[c as usize], v))
                    .unzip()
            })
            .collect();
        Self {
            n: rows.len(),
            cols,
        }
    }

    /// `b + X w`, per cell.
    #[must_use]
    pub fn linear(&self, b: f64, w: &[f64]) -> Vec<f64> {
        let mut eta = vec![b; self.n];
        for ((cells, values), &wj) in self.cols.iter().zip(w) {
            if wj != 0.0 {
                for (&c, &v) in cells.iter().zip(values) {
                    eta[c as usize] += wj * v;
                }
            }
        }
        eta
    }

    /// `X^T r`: each column's dot product with `r`.
    #[must_use]
    pub fn transpose_times(&self, r: &[f64]) -> Vec<f64> {
        self.cols
            .iter()
            .map(|(cells, values)| {
                cells
                    .iter()
                    .zip(values)
                    .map(|(&c, &v)| v * r[c as usize])
                    .sum()
            })
            .collect()
    }
}
