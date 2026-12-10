//! The confounders `W` of every gene on one chromosome, per cell: log RNA
//! and ATAC depth, batch, the cells' covariate scores, and the leading
//! components of two sparse panels over the *other* chromosomes (leave one
//! chromosome out, so no component carries the tested genes' or peaks' own
//! cis signal): PCs of expression, and LSI of accessibility. Never the
//! embedding or its clusters.
//!
//! Each panel's components come from a randomized SVD of its standardized
//! features, centred and scaled implicitly, so the panel stays sparse; a
//! chromosome's own features are left out by giving them scale 0.

use genomic_data::coordinates::chr_stripped;
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// Extra columns of the random sketch.
const OVERSAMPLE: usize = 10;
/// Power iterations of the sketch.
const POWER_ITERS: usize = 5;
/// Chunks of cells a product over the cells is summed in.
const CHUNKS: usize = 64;

/// Cells × features (genes or peaks), sparse, by cell.
pub struct SparseFeatures {
    /// Cell `i`'s entries are `indptr[i]..indptr[i + 1]`.
    indptr: Vec<usize>,
    features: Vec<u32>,
    values: Vec<f32>,
    nfeatures: usize,
}

impl SparseFeatures {
    /// Of `n` cells, from each feature's nonzero `(cell, value)`s.
    #[must_use]
    pub fn from_features(n: usize, features: &[Vec<(usize, f64)>]) -> Self {
        let mut indptr = vec![0; n + 1];
        for f in features {
            for &(i, _) in f {
                indptr[i + 1] += 1;
            }
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let nnz = indptr[n];
        let (mut at, mut fidx, mut values) = (indptr.clone(), vec![0; nnz], vec![0.0; nnz]);
        for (j, f) in features.iter().enumerate() {
            for &(i, v) in f {
                fidx[at[i]] = j as u32;
                values[at[i]] = v as f32;
                at[i] += 1;
            }
        }
        Self {
            indptr,
            features: fidx,
            values,
            nfeatures: features.len(),
        }
    }

    fn ncells(&self) -> usize {
        self.indptr.len() - 1
    }

    fn cell(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let r = self.indptr[i]..self.indptr[i + 1];
        self.features[r.clone()]
            .iter()
            .zip(&self.values[r])
            .map(|(&j, &v)| (j as usize, f64::from(v)))
    }

    /// Each feature's mean and sd over the cells.
    fn moments(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.ncells().max(1) as f64;
        let (mut s, mut q) = (vec![0.0; self.nfeatures], vec![0.0; self.nfeatures]);
        for (&j, &v) in self.features.iter().zip(&self.values) {
            let v = f64::from(v);
            s[j as usize] += v;
            q[j as usize] += v * v;
        }
        let mean: Vec<f64> = s.iter().map(|s| s / n).collect();
        let sd = q
            .iter()
            .zip(&mean)
            .map(|(q, m)| (q / n - m * m).max(0.0).sqrt())
            .collect();
        (mean, sd)
    }
}

/// The standardized features `Z = (X - 1 mean') diag(scale)`, never
/// formed.
struct Standardized<'a> {
    x: &'a SparseFeatures,
    mean: &'a [f64],
    scale: Vec<f64>,
}

impl Standardized<'_> {
    /// `Z M` (cells × `M`'s columns).
    fn mul(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        let r = m.ncols();
        let mut sm = m.clone();
        for (j, mut row) in sm.row_iter_mut().enumerate() {
            row *= self.scale[j];
        }
        let shift: Vec<f64> = (0..r)
            .map(|c| (0..sm.nrows()).map(|j| self.mean[j] * sm[(j, c)]).sum())
            .collect();
        let rows: Vec<f64> = (0..self.x.ncells())
            .into_par_iter()
            .flat_map_iter(|i| {
                let mut row: Vec<f64> = shift.iter().map(|s| -s).collect();
                for (j, v) in self.x.cell(i) {
                    row.iter_mut()
                        .enumerate()
                        .for_each(|(c, x)| *x += v * sm[(j, c)]);
                }
                row
            })
            .collect();
        DMatrix::from_row_slice(self.x.ncells(), r, &rows)
    }

    /// `Z' Q` (features × `Q`'s columns).
    fn tmul(&self, q: &DMatrix<f64>) -> DMatrix<f64> {
        let (g, r, n) = (self.x.nfeatures, q.ncols(), self.x.ncells());
        // fixed chunks of cells, added in order: the same sums on any threads
        let per_chunk = n.div_ceil(CHUNKS).max(1);
        let xq = (0..n.div_ceil(per_chunk))
            .into_par_iter()
            .map(|k| {
                let mut acc = DMatrix::<f64>::zeros(g, r);
                for i in k * per_chunk..((k + 1) * per_chunk).min(n) {
                    for (j, v) in self.x.cell(i) {
                        for c in 0..r {
                            acc[(j, c)] += v * q[(i, c)];
                        }
                    }
                }
                acc
            })
            .collect::<Vec<_>>()
            .into_iter()
            .fold(DMatrix::zeros(g, r), |a, b| a + b);
        let colsum: Vec<f64> = q.column_iter().map(|c| c.sum()).collect();
        DMatrix::from_fn(g, r, |j, c| {
            self.scale[j] * (xq[(j, c)] - self.mean[j] * colsum[c])
        })
    }

    /// The leading `k` left singular vectors times their singular values.
    fn leading_pcs(&self, k: usize, seed: u64) -> DMatrix<f64> {
        let active = self.scale.iter().filter(|&&s| s > 0.0).count();
        let r = (k + OVERSAMPLE).min(active).min(self.x.ncells());
        let mut rng = StdRng::seed_from_u64(seed);
        let omega = DMatrix::from_fn(self.x.nfeatures, r, |_, _| rng.random::<f64>() - 0.5);
        let mut q = self.mul(&omega).qr().q();
        for _ in 0..POWER_ITERS {
            q = self.mul(&self.tmul(&q)).qr().q();
        }
        let svd = self.tmul(&q).transpose().svd(true, false);
        let u = q * svd.u.expect("asked for u");
        let k = k.min(u.ncols());
        DMatrix::from_fn(u.nrows(), k, |i, c| u[(i, c)] * svd.singular_values[c])
    }
}

/// Features whose leading components are confounders: each chromosome's
/// genes get those of the other chromosomes' features.
pub struct LocoPanel {
    /// The components' names are this, then 1, 2, ...
    name: &'static str,
    x: SparseFeatures,
    mean: Vec<f64>,
    sd: Vec<f64>,
    /// Each feature's chromosome, `chr` dropped (`None` unplaced: in every
    /// chromosome's components).
    chr: Vec<Option<Box<str>>>,
    /// Components wanted.
    k: usize,
}

impl LocoPanel {
    /// `k` components named `name` of `x`, whose features lie on `chr`.
    pub fn new(
        name: &'static str,
        x: SparseFeatures,
        chr: &[Option<&str>],
        k: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            x.nfeatures == chr.len(),
            "{name}: features without chromosomes"
        );
        let (mean, sd) = x.moments();
        Ok(Self {
            name,
            x,
            mean,
            sd,
            chr: chr
                .iter()
                .map(|c| c.map(|c| chr_stripped(c).into()))
                .collect(),
            k,
        })
    }

    /// Cells × components over the features off `chr` (`chr` dropped);
    /// `None` when none is left.
    fn components(&self, chr: &str, seed: u64) -> Option<DMatrix<f64>> {
        let scale: Vec<f64> = self
            .sd
            .iter()
            .zip(&self.chr)
            .map(|(&sd, c)| {
                if sd > 0.0 && c.as_deref() != Some(chr) {
                    1.0 / sd
                } else {
                    0.0
                }
            })
            .collect();
        let active = scale.iter().filter(|&&s| s > 0.0).count();
        let k = self.k.min(active).min(self.x.ncells().saturating_sub(1));
        (k > 0).then(|| {
            Standardized {
                x: &self.x,
                mean: &self.mean,
                scale,
            }
            .leading_pcs(k, seed)
        })
    }
}

/// What every chromosome's confounders share.
pub struct ConfounderBase {
    /// Cells × the confounders every chromosome shares.
    fixed: DMatrix<f64>,
    /// Their names.
    fixed_names: Vec<Box<str>>,
    /// The panels whose components leave each chromosome out.
    panels: Vec<LocoPanel>,
    seed: u64,
}

impl ConfounderBase {
    /// From the shared columns `fixed` (named `fixed_names`), the panels,
    /// and the sketch's seed.
    pub fn new(
        fixed: DMatrix<f64>,
        fixed_names: Vec<Box<str>>,
        panels: Vec<LocoPanel>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(fixed.ncols() == fixed_names.len(), "unnamed confounders");
        for p in &panels {
            anyhow::ensure!(
                p.x.ncells() == fixed.nrows(),
                "{}: rows differ from the cells",
                p.name
            );
        }
        Ok(Self {
            fixed,
            fixed_names,
            panels,
            seed,
        })
    }

    /// Cells × confounders for the genes on `chr`, and their names: the
    /// shared columns, then each panel's components over the other
    /// chromosomes' features.
    #[must_use]
    pub fn for_chromosome(&self, chr: &str) -> (DMatrix<f64>, Vec<Box<str>>) {
        let chr = chr_stripped(chr);
        let mut w = self.fixed.clone();
        let mut names = self.fixed_names.clone();
        for p in &self.panels {
            if let Some(c) = p.components(chr, self.seed) {
                names.extend((1..=c.ncols()).map(|j| format!("{}{j}", p.name).into()));
                w = with_columns(w, &c);
            }
        }
        (w, names)
    }
}

/// `w` with `more`'s columns after its own.
#[must_use]
pub fn with_columns(w: DMatrix<f64>, more: &DMatrix<f64>) -> DMatrix<f64> {
    let q = w.ncols();
    let mut w = w.resize_horizontally(q + more.ncols(), 0.0);
    w.columns_mut(q, more.ncols()).copy_from(more);
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corr(x: &[f64], y: &[f64]) -> f64 {
        let m = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (mx, my) = (m(x), m(y));
        let cov: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
        let sx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum::<f64>().sqrt();
        let sy: f64 = y.iter().map(|b| (b - my).powi(2)).sum::<f64>().sqrt();
        (cov / sx / sy).abs()
    }

    #[test]
    fn the_chromosomes_own_genes_are_left_out_of_its_pcs() {
        // two programs: genes 0-1 on chr1 follow a, genes 2-3 on chr2 follow b
        let n = 40;
        let a: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
        let b: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64).collect();
        let genes: Vec<Vec<(usize, f64)>> = (0..4)
            .map(|g| {
                (0..n)
                    .map(|i| (i, if g < 2 { a[i] + g as f64 * 0.01 } else { b[i] }))
                    .filter(|&(_, v)| v != 0.0)
                    .collect()
            })
            .collect();
        let expr = SparseFeatures::from_features(n, &genes);
        let chr = [Some("chr1"), Some("chr1"), Some("chr2"), Some("chr2")];
        let pcs = LocoPanel::new("pc", expr, &chr, 1).unwrap();
        let base = ConfounderBase::new(DMatrix::zeros(n, 0), vec![], vec![pcs], 7).unwrap();
        // named with or without chr
        let (w, names) = base.for_chromosome("1");
        assert_eq!(names, ["pc1".into()] as [Box<str>; 1]);
        // chr1's PC is b's program, not a's
        let pc: Vec<f64> = w.column(0).iter().copied().collect();
        assert!(corr(&pc, &b) > 0.99 && corr(&pc, &a) < 0.9);
    }

    #[test]
    fn sparse_pcs_match_the_dense_svd() {
        let n = 60;
        let mut r = StdRng::seed_from_u64(3);
        let dense = DMatrix::from_fn(n, 8, |_, _| {
            let u: f64 = r.random();
            if u < 0.5 {
                0.0
            } else {
                // as the panel stores it
                f64::from((u * 4.0) as f32)
            }
        });
        let genes: Vec<Vec<(usize, f64)>> = dense
            .column_iter()
            .map(|c| {
                c.iter()
                    .enumerate()
                    .filter(|(_, &v)| v != 0.0)
                    .map(|(i, &v)| (i, v))
                    .collect()
            })
            .collect();
        let expr = SparseFeatures::from_features(n, &genes);
        let pcs = LocoPanel::new("pc", expr, &[None; 8], 2).unwrap();
        let base = ConfounderBase::new(DMatrix::zeros(n, 0), vec![], vec![pcs], 1).unwrap();
        let (w, _) = base.for_chromosome("chr1");
        // the dense standardized SVD
        let mut z = dense.clone();
        for mut c in z.column_iter_mut() {
            let m = c.mean();
            let sd = c.map(|v| (v - m).powi(2)).mean().sqrt();
            c.iter_mut().for_each(|v| *v = (*v - m) / sd);
        }
        let svd = z.svd(true, false);
        let u = svd.u.unwrap();
        for k in 0..2 {
            let want: Vec<f64> = u.column(k).iter().copied().collect();
            let got: Vec<f64> = w.column(k).iter().copied().collect();
            assert!(corr(&want, &got) > 0.999, "PC {k}: {}", corr(&want, &got));
            let norm = w.column(k).norm();
            assert!((norm - svd.singular_values[k]).abs() < 1e-6 * norm);
        }
    }
}
