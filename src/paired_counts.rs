//! Every sample's RNA and ATAC counts on one row axis: each gene as
//! `{gene}/rna`, each peak as `{peak}/atac`, and each cell once, as
//! `{barcode}@{sample}` when there are several samples. Read by every
//! linking command.

use crate::paired_samples::{modality_of, Sample, Side, ATAC_TAG, RNA_TAG};
use data_beans::bipartite_graph_embedding_input::{
    load_bipartite_embedding_cells, BipartiteEmbeddingCells, LoadBipartiteEmbeddingCellsArgs,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// The samples' counts: `genes` (the RNA side's rows) and `peaks` (the ATAC
/// side's), with the batches of `batch_file` or else one per sample. The
/// loaded axis is the backend's rows.
pub fn load_paired_counts(
    samples: &[Sample],
    genes: &[Box<str>],
    peaks: &[Box<str>],
    batch_file: Option<&str>,
) -> anyhow::Result<BipartiteEmbeddingCells> {
    let mut unified = load_bipartite_embedding_cells(LoadBipartiteEmbeddingCellsArgs {
        data_files: samples
            .iter()
            .flat_map(|s| [s.rna.clone(), s.atac.clone()])
            .collect(),
        batch_files: batch_file.map(|b| vec![b.into()]),
        // Exact: RNA symbols and peak loci are disjoint names. Mixed would
        // rewrite `GENE_1` → `1` via the gene-symbol rule and break lookup.
        feature_kind: Some(data_beans::aux::feature_names::FeatureNameKind::Exact),
        column_alignment: data_beans::sparse_io_vector::ColumnAlignment::Union,
        per_file_feature_suffix: Some(
            samples
                .iter()
                .flat_map(|_| [RNA_TAG.into(), ATAC_TAG.into()])
                .collect(),
        ),
        // Several samples' cells as {barcode}@{sample}: one barcode in two
        // samples is two cells. The tags are the batches unless given.
        per_file_barcode_suffix: (samples.len() > 1).then(|| {
            samples
                .iter()
                .flat_map(|s| [s.name.clone(), s.name.clone()])
                .collect()
        }),
        ..Default::default()
    })?;

    // A mixed file is read as both sides of its sample: its genes go on
    // the RNA side only, and its peaks on the ATAC side.
    if samples.iter().any(Sample::mixed) {
        let genes: FxHashSet<&str> = genes.iter().map(AsRef::as_ref).collect();
        let peaks: FxHashSet<&str> = peaks.iter().map(AsRef::as_ref).collect();
        let keep: Vec<usize> = (0..unified.feature_names.len())
            .filter(|&r| match modality_of(&unified.feature_names[r]) {
                Some((base, Side::Rna)) => genes.contains(base),
                Some((base, Side::Atac)) => peaks.contains(base),
                None => true,
            })
            .collect();
        // Off the backend too, not the fit's axis alone: the projection and
        // the pseudobulks read the backend's rows.
        anyhow::ensure!(
            unified
                .feature_to_backend_row
                .iter()
                .copied()
                .eq(0..unified.feature_names.len()),
            "the unified axis is not the backend's rows"
        );
        let mut on = vec![false; unified.feature_names.len()];
        keep.iter().for_each(|&r| on[r] = true);
        unified.subset_features(&keep);
        unified.count_backend_mut().mask_rows(&on)?;
        unified.feature_to_backend_row = (0..keep.len()).collect();
    }
    Ok(unified)
}

/// Each side's rows on the loaded axis, by gene or peak name.
#[derive(Debug, Default)]
pub struct FeatureRows {
    pub rna: FxHashMap<Box<str>, u32>,
    pub atac: FxHashMap<Box<str>, u32>,
}

impl FeatureRows {
    /// From the loaded axis's names, each tagged with its side.
    pub fn new(feature_names: &[Box<str>]) -> anyhow::Result<Self> {
        let mut rows = Self::default();
        for (r, name) in feature_names.iter().enumerate() {
            let Some((base, side)) = modality_of(name) else {
                anyhow::bail!(
                    "feature `{name}` carries no modality tag (/{RNA_TAG} or /{ATAC_TAG})"
                );
            };
            match side {
                Side::Rna => rows.rna.insert(base.into(), r as u32),
                Side::Atac => rows.atac.insert(base.into(), r as u32),
            };
        }
        Ok(rows)
    }

    /// The rows of `names` on `side`, in order; `None` for a name not loaded.
    #[must_use]
    pub fn of(&self, side: Side, names: &[Box<str>]) -> Vec<Option<usize>> {
        let map = match side {
            Side::Rna => &self.rna,
            Side::Atac => &self.atac,
        };
        names
            .iter()
            .map(|n| map.get(n.as_ref()).map(|&r| r as usize))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_found_by_side_and_name() {
        let names: Vec<Box<str>> = ["G1/rna", "chr1:1-2/atac", "G2/rna"].map(Into::into).into();
        let rows = FeatureRows::new(&names).unwrap();
        let genes: Vec<Box<str>> = ["G2", "G9"].map(Into::into).into();
        assert_eq!(rows.of(Side::Rna, &genes), [Some(2), None]);
        assert_eq!(rows.atac["chr1:1-2"], 1);
        assert!(FeatureRows::new(&["odd".into()]).is_err());
    }
}
