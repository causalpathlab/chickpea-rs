//! The columns every link table leads with, one row per gene-peak pair:
//! `gene`, `peak`, and their indices in the run.

use legume_numeric::matrix::parquet::Column;

/// Columns of one table, filled row by row.
#[derive(Default)]
pub(super) struct Rows {
    gene: Vec<Box<str>>,
    peak: Vec<Box<str>>,
    gene_idx: Vec<i32>,
    peak_idx: Vec<i32>,
}

impl Rows {
    pub(super) fn push(&mut self, genes: &[Box<str>], peaks: &[Box<str>], g: usize, p: usize) {
        self.gene.push(genes[g].clone());
        self.peak.push(peaks[p].clone());
        self.gene_idx.push(g as i32);
        self.peak_idx.push(p as i32);
    }

    pub(super) fn columns<'a>(
        &'a self,
        more: Vec<(Box<str>, Column<'a>)>,
    ) -> Vec<(Box<str>, Column<'a>)> {
        let mut cols = vec![
            ("gene".into(), Column::Str(&self.gene)),
            ("peak".into(), Column::Str(&self.peak)),
            ("gene_idx".into(), Column::I32(&self.gene_idx)),
            ("peak_idx".into(), Column::I32(&self.peak_idx)),
        ];
        cols.extend(more);
        cols
    }
}

/// `v` as single precision, as the tables hold it.
pub(super) fn f32s(v: impl Iterator<Item = f64>) -> Vec<f32> {
    v.map(|x| x as f32).collect()
}
