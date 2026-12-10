//! The shared cell QC (data-beans' `--qc` flags), driven by each sample's
//! RNA counts: the cells that pass, named as a run names them.

use crate::paired_samples::{peak_rows, Sample};
use crate::prelude::*;
use data_beans::qc_lib::{compute_qc, write_qc_report, QcArgs, QcReport};
use data_beans::sparse_io::open_sparse_matrix_by_path;
use rustc_hash::FxHashSet;

/// The cells of `samples` that pass `qc`, each sample checked by itself on
/// its genes alone; `None` when QC is off. Writes the per-cell report when
/// `qc` asks for one.
pub fn qc_passing_cells(
    samples: &[Sample],
    qc: &QcArgs,
) -> anyhow::Result<Option<FxHashSet<Box<str>>>> {
    let Some(cfg) = qc.to_config() else {
        return Ok(None);
    };
    let mut keep = FxHashSet::default();
    let mut all: Option<(Vec<Box<str>>, QcReport)> = None;
    for s in samples {
        let rna = open_sparse_matrix_by_path(&s.rna)?;
        let barcodes: Vec<Box<str>> = rna
            .column_names()?
            .iter()
            .map(|b| s.cell(b).into())
            .collect();
        // A mixed file's genes alone: its peaks are not genes.
        let genes = s.mixed().then(|| rna.row_names()).transpose()?;
        let mut v = SparseIoVec::new();
        v.push(Arc::from(rna), None)?;
        if let Some(names) = genes {
            let keep: Vec<bool> = peak_rows(&names).iter().map(|p| !p).collect();
            v.mask_rows(&keep)?;
        }
        let report = compute_qc(&v, &cfg, None)?;
        keep.extend(
            report
                .emit_idx_unmasked()
                .into_iter()
                .map(|c| barcodes[c].clone()),
        );
        all = Some(match all {
            None => (barcodes, report),
            Some((mut cells, mut both)) => {
                cells.extend(barcodes);
                append(&mut both, report);
                (cells, both)
            }
        });
    }
    if let (Some(path), Some((cells, report))) = (&qc.qc_report, &all) {
        write_qc_report(path, cells, report)?;
        info!("Wrote the per-cell QC report: {path}");
    }
    Ok(Some(keep))
}

/// `more`'s cells after `report`'s: the samples' reports as one, of the
/// same genes.
fn append(report: &mut QcReport, more: QcReport) {
    report.train_keep.extend(more.train_keep);
    report.near_empty.extend(more.near_empty);
    report.n_genes.extend(more.n_genes);
    report.total_counts.extend(more.total_counts);
    for (to, from) in [
        (&mut report.mito_frac, more.mito_frac),
        (&mut report.ribo_frac, more.ribo_frac),
    ] {
        if let (Some(to), Some(from)) = (to.as_mut(), from) {
            to.extend(from);
        }
    }
    report.n_cells_dropped += more.n_cells_dropped;
}
