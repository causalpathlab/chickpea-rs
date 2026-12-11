//! The real multiome a simulation is fitted to: its genes with a TSS and
//! its peaks (on the chromosomes asked for), each feature's counts in each
//! cell group fitted by data-beans' copula ([`fit_global_copula`]). Its
//! latent factor is not used: the simulation's latent design sets how
//! features co-vary within a group.
//!
//! data-beans couples every feature to one depth, the cell's total count,
//! which ATAC dominates. Here each feature is coupled to its own modality's
//! depth instead, and the two depths are correlated as the reference's are
//! within each group ([`modality_depths`]): one shared depth would tie a
//! gene to every peak, a confounder no method could see through a depth
//! normalisation.

use super::joint_sampler::JointModel;
use crate::gene_positions::load_gene_coords_tsv;
use crate::peak_to_gene::pair_scores::pearson_dense;
use data_beans::column_subset::stream_column_selection;
use data_beans::sim::copula::groups::CellGroups;
use data_beans::sim::copula::latent::{gene_histograms, ReferenceLatent};
use data_beans::sim::copula::reference::{
    library_coordinate, open_reference, per_gene_stats, select_hvg, SparseRef,
};
use data_beans::sim::copula::{fit_global_copula, GlobalCopulaArgs, GroupSpec};
use data_beans::sparse_io::{remove_backend_path, SparseIoBackend};
use genomic_data::coordinates::{chr_stripped, parse_peak_coordinates, GeneTss, PeakCoord};
use log::info;

/// The rank, features and regularization of data-beans' latent factor,
/// which is not used: kept small, so its fit costs little.
const UNUSED_COPULA_RANK: usize = 1;
const UNUSED_COPULA_FEATURES: usize = 50;
const UNUSED_COPULA_REGULARIZATION: f32 = 1e-3;

/// How the reference is fitted.
#[derive(Debug, Clone, PartialEq)]
pub struct FitParams {
    /// Cell groups (k-means on the leading features' principal components).
    pub groups: usize,
    /// The most variable features, which the groups are clustered on.
    pub n_hvg: usize,
    /// Least share of cells a most variable feature is detected in.
    pub hvg_min_detection: f32,
}

impl Default for FitParams {
    fn default() -> Self {
        Self {
            groups: 8,
            n_hvg: 2000,
            hvg_min_detection: 0.005,
        }
    }
}

/// The fitted reference: its genes (with their TSS) and peaks (with their
/// coordinates), and the joint model over them, genes first.
pub struct Reference {
    pub genes: Vec<Box<str>>,
    pub tss: Vec<GeneTss>,
    pub peaks: Vec<Box<str>>,
    pub coords: Vec<PeakCoord>,
    pub model: JointModel,
    pub n_cells: usize,
}

impl Reference {
    /// The model's features that are genes, and those that are peaks.
    #[must_use]
    pub fn features(&self) -> (Vec<usize>, Vec<usize>) {
        let ng = self.genes.len();
        ((0..ng).collect(), (ng..ng + self.peaks.len()).collect())
    }
}

/// Fit the multiome `path` (genes and peaks as rows of one matrix, as 10x
/// writes it): genes placed by `gene_coords`, both restricted to
/// `chromosomes` when given. The rows kept are streamed to `scratch` (a
/// backend path, removed after the fit).
pub fn fit_reference(
    path: &str,
    gene_coords: &str,
    chromosomes: Option<&[String]>,
    params: &FitParams,
    scratch: &str,
) -> anyhow::Result<Reference> {
    let data = open_reference(path)?;
    let names = data.row_names()?;
    let n_cells = data
        .num_columns()
        .ok_or_else(|| anyhow::anyhow!("{path}: no column count"))?;
    let wanted = |chr: &str| {
        chromosomes.is_none_or(|cs| cs.iter().any(|c| chr_stripped(c) == chr_stripped(chr)))
    };
    let parsed = parse_peak_coordinates(&names);
    let (mut peak_rows, mut coords) = (Vec::new(), Vec::new());
    let mut gene_rows = Vec::new();
    for (r, p) in parsed.into_iter().enumerate() {
        match p {
            Some(p) if wanted(&p.chr) => {
                peak_rows.push(r);
                coords.push(p);
            }
            Some(_) => {}
            None => gene_rows.push(r),
        }
    }
    let gene_names: Vec<Box<str>> = gene_rows.iter().map(|&r| names[r].clone()).collect();
    let placed = load_gene_coords_tsv(gene_coords, &gene_names)?;
    let (mut keep, mut genes, mut tss) = (Vec::new(), Vec::new(), Vec::new());
    for (&r, t) in gene_rows.iter().zip(placed) {
        if let Some(t) = t.filter(|t| wanted(&t.chr)) {
            keep.push(r);
            genes.push(names[r].clone());
            tss.push(t);
        }
    }
    anyhow::ensure!(
        !genes.is_empty(),
        "{path}: no gene placed on the chromosomes asked for"
    );
    anyhow::ensure!(
        !peak_rows.is_empty(),
        "{path}: no peak on the chromosomes asked for"
    );
    let peaks: Vec<Box<str>> = peak_rows.iter().map(|&r| names[r].clone()).collect();
    keep.extend(&peak_rows);
    info!(
        "reference {path}: {} genes and {} peaks of {} rows, {n_cells} cells",
        genes.len(),
        peaks.len(),
        names.len()
    );

    let kept_names: Vec<Box<str>> = keep.iter().map(|&r| names[r].clone()).collect();
    let cells: Vec<usize> = (0..n_cells).collect();
    let cell_names = data.column_names()?;
    let _scratch = Scratch(scratch);
    stream_column_selection(
        data.as_ref(),
        &cells,
        Some(&keep),
        &kept_names,
        &cell_names,
        scratch,
        &SparseIoBackend::Zarr,
    )?;
    drop(data);
    let subset = open_reference(scratch)?;
    let model = fit_joint(&subset, &cells, genes.len(), params, scratch)?;
    Ok(Reference {
        genes,
        tss,
        peaks,
        coords,
        model,
        n_cells,
    })
}

/// The joint model of `sc` (genes, its first `n_genes` rows, then peaks):
/// data-beans' fit over groups clustered as it would cluster them, kept so
/// each group's depths can be fitted per modality. The groups' labels are
/// written next to `scratch`, and removed.
fn fit_joint(
    sc: &SparseRef,
    cells: &[usize],
    n_genes: usize,
    params: &FitParams,
    scratch: &str,
) -> anyhow::Result<JointModel> {
    let n_rows = sc
        .num_rows()
        .ok_or_else(|| anyhow::anyhow!("{scratch}: no row count"))?;
    let (stats, libs, mat) = per_gene_stats(sc, cells, n_rows)?;
    let hvg = select_hvg(&stats, cells.len(), params.n_hvg, params.hvg_min_detection);
    let groups = CellGroups::cluster(&mat, &libs, &hvg, params.groups);
    drop(mat);
    let labels = format!("{scratch}.groups.txt");
    let _labels = Scratch(&labels);
    let lines: Vec<&str> = groups
        .membership
        .iter()
        .map(|&k| groups.names[k].as_str())
        .collect();
    std::fs::write(&labels, lines.join("\n") + "\n")
        .map_err(|e| anyhow::anyhow!("writing {labels}: {e}"))?;
    let fit = fit_global_copula(&GlobalCopulaArgs {
        sc,
        n_hvg: UNUSED_COPULA_FEATURES,
        copula_rank: UNUSED_COPULA_RANK,
        regularization: UNUSED_COPULA_REGULARIZATION,
        hvg_min_detection: params.hvg_min_detection,
        groups: GroupSpec::Labels(labels.as_str().into()),
    })?;
    let fit_names: Vec<String> = fit.groups.iter().map(|g| g.name.clone()).collect();
    let mut model = JointModel::from_fit(fit);
    for (k, members) in groups.cells().iter().enumerate() {
        let name = &groups.names[k];
        let at = fit_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| anyhow::anyhow!("the fit has no group {name}"))?;
        let (rho, corr) = modality_depths(sc, members, n_genes, n_rows)?;
        model.groups[at].depth_rho = rho;
        model.groups[at].depth_corr = corr;
    }
    Ok(model)
}

/// Over the cells `members` of `sc`: each feature's latent correlation with
/// its modality's depth coordinate (rows below `n_genes` RNA, the rest
/// ATAC), as data-beans estimates it against the total, and the correlation
/// of the two depth coordinates.
fn modality_depths(
    sc: &SparseRef,
    members: &[usize],
    n_genes: usize,
    n_rows: usize,
) -> anyhow::Result<(Vec<f32>, f64)> {
    let (_, _, mat) = per_gene_stats(sc, members, n_rows)?;
    let mut depth = [vec![0.0; members.len()], vec![0.0; members.len()]];
    for (c, col) in mat.col_iter().enumerate() {
        for (&r, &v) in col.row_indices().iter().zip(col.values()) {
            depth[usize::from(r >= n_genes)][c] += f64::from(v);
        }
    }
    let rows: Vec<usize> = (0..n_rows).collect();
    let hist = gene_histograms(&mat, members.len(), &rows);
    let [rna, atac] = depth
        .each_ref()
        .map(|d| ReferenceLatent::fit(&mat, d, &hist, &[]).depth_rho);
    let rho = (0..n_rows)
        .map(|f| if f < n_genes { rna[f] } else { atac[f] })
        .collect();
    let [zr, za] = depth.each_ref().map(|d| library_coordinate(d));
    // no spread in either depth: no correlation to carry over
    let corr = pearson_dense(&zr, &za);
    Ok((rho, if corr.is_finite() { corr } else { 0.0 }))
}

/// A scratch file or backend, removed when dropped, on error paths too.
struct Scratch<'a>(&'a str);

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        if let Err(e) = remove_backend_path(self.0) {
            log::warn!("could not remove {}: {e}", self.0);
        }
    }
}
