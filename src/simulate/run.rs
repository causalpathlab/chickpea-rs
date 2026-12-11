//! `chickpea simulate`'s flags, and the run: fit the reference, plant the
//! links, draw the cells, write them.

use super::joint_sampler::{sample_cells, CellState, Triplets, TrueConfounders};
use super::planted_links::{plant_links, LinkParams, PlantedLink};
use super::reference_fit::{fit_reference, FitParams, Reference};
use crate::cis_candidates::{build_cis_pairs, AbcKernel};
use crate::prelude::*;
use crate::run_record::write_json;
use legume_numeric::matrix::parquet::{write_table, Column};
use legume_numeric::matrix::rand_util::mix_seed;
use serde_json::json;

#[derive(Args, Debug, serde::Serialize)]
pub struct SimulateArgs {
    #[arg(
        long,
        help = "Real multiome to fit (genes and peaks as rows of one backend: .zarr, .zarr.zip, .h5)"
    )]
    pub reference: String,

    #[arg(
        long,
        help = "Gene positions of the reference's genes (gene, chr, tss)"
    )]
    pub gene_coords: String,

    #[arg(
        long,
        value_delimiter = ',',
        help = "Only these chromosomes' genes and peaks (e.g. chr19,chr21); all when not given"
    )]
    pub chromosomes: Option<Vec<String>>,

    #[arg(short, long, help = "Output prefix")]
    pub out: String,

    #[arg(long, help = "Cells to simulate [default: the reference's]")]
    pub cells: Option<usize>,

    #[arg(long, default_value_t = 0, help = "Seed of the links and the cells")]
    pub seed: u64,

    #[command(flatten, next_help_heading = "Reference fit")]
    pub fit: FitArgs,

    #[command(flatten, next_help_heading = "Planted links")]
    pub links: LinkArgs,

    #[command(flatten, next_help_heading = "Cell state")]
    pub state: StateArgs,
}

/// A continuous cell state within the cell groups, confounding every peak
/// and gene.
#[derive(Args, Debug, serde::Serialize)]
pub struct StateArgs {
    #[arg(
        long,
        default_value_t = 0.0,
        help = "Share of every feature's depth-free latent variance a cell state carries, confounding peaks and genes within cell types: a stress test (PBMC 3k shows little such confounding; 0.1-0.2 makes adjusting for cell type alone fail)"
    )]
    pub state_share: f64,

    #[arg(long, default_value_t = 3, help = "Factors of the cell state")]
    pub state_factors: usize,
}

#[derive(Args, Debug, serde::Serialize)]
pub struct FitArgs {
    #[arg(long, default_value_t = FitParams::default().groups, help = "Cell groups (k-means)")]
    pub groups: usize,

    #[arg(
        long,
        default_value_t = FitParams::default().n_hvg,
        help = "Most variable features in the shared latent factor"
    )]
    pub n_hvg: usize,

    #[arg(
        long,
        default_value_t = FitParams::default().copula_rank,
        help = "Rank of the shared latent factor (the confounders)"
    )]
    pub copula_rank: usize,
}

#[derive(Args, Debug, serde::Serialize)]
pub struct LinkArgs {
    #[arg(
        long,
        default_value_t = LinkParams::default().linked_fraction,
        help = "Share of the genes with cis peaks that are linked"
    )]
    pub linked_fraction: f64,

    #[arg(
        long,
        default_value_t = LinkParams::default().causal_per_gene,
        help = "Causal peaks per linked gene"
    )]
    pub causal_per_gene: usize,

    #[arg(
        long,
        default_value_t = LinkParams::default().effect,
        help = "|beta|: change in the gene's log rate per SD of the peak's latent accessibility"
    )]
    pub effect: f64,

    #[arg(
        long,
        default_value_t = LinkParams::default().positive_share,
        help = "Share of links that raise expression"
    )]
    pub positive_share: f64,

    #[arg(
        long,
        default_value_t = AbcKernel::default().window,
        help = "Max |peak - TSS| (bp) of a causal peak"
    )]
    pub window: i64,
}

/// The planted links' table.
pub const PLANTED_LINKS: &str = "planted_links.parquet";
/// Each simulated cell's group.
pub const TRUE_CONFOUNDERS: &str = "true_confounders.parquet";

/// Salt of the cell state's loadings, apart from the links' and cells' seeds.
const STATE_SALT: u64 = 0x0057_4741_5445;
/// The simulation's record.
pub const SIMULATION_JSON: &str = "simulation.json";

pub fn run_simulate(args: &SimulateArgs) -> anyhow::Result<()> {
    let link = &args.links;
    anyhow::ensure!(
        (0.0..=1.0).contains(&link.linked_fraction) && (0.0..=1.0).contains(&link.positive_share),
        "--linked-fraction and --positive-share are shares, in [0, 1]"
    );
    anyhow::ensure!(link.window > 0, "--window must be positive");
    anyhow::ensure!(
        link.effect.is_finite() && link.effect >= 0.0,
        "--effect is a size, finite and at least 0 (--positive-share sets the signs)"
    );
    anyhow::ensure!(args.cells != Some(0), "--cells must be positive");
    anyhow::ensure!(
        (0.0..1.0).contains(&args.state.state_share),
        "--state-share is a share, in [0, 1)"
    );
    mkdir_parent(&args.out)?;
    let params = FitParams {
        groups: args.fit.groups,
        n_hvg: args.fit.n_hvg,
        copula_rank: args.fit.copula_rank,
        ..FitParams::default()
    };
    let scratch = format!("{}.reference_rows.zarr", args.out);
    let mut reference = fit_reference(
        &args.reference,
        &args.gene_coords,
        args.chromosomes.as_deref(),
        &params,
        &scratch,
    )?;

    let tss: Vec<_> = reference.tss.iter().cloned().map(Some).collect();
    let coords: Vec<_> = reference.coords.iter().cloned().map(Some).collect();
    let cis = build_cis_pairs(
        &tss,
        &coords,
        &AbcKernel {
            window: link.window,
            max_per_gene: usize::MAX,
            ..AbcKernel::default()
        },
    );
    let links = plant_links(
        &cis,
        &LinkParams {
            linked_fraction: link.linked_fraction,
            causal_per_gene: link.causal_per_gene,
            effect: link.effect,
            positive_share: link.positive_share,
            seed: args.seed,
        },
    );
    info!(
        "planted {} links on {} genes",
        links.len(),
        links
            .iter()
            .map(|l| l.gene)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    );

    let n_cells = args.cells.unwrap_or(reference.n_cells);
    let (genes, peaks) = reference.features();
    let state = &args.state;
    if state.state_share > 0.0 {
        reference.model.state = CellState::random(
            genes.len() + peaks.len(),
            state.state_factors,
            state.state_share,
            mix_seed(args.seed, STATE_SALT),
        );
    }
    let sample = sample_cells(&reference.model, &genes, &peaks, &links, n_cells, args.seed);
    let cells: Vec<Box<str>> = (0..n_cells).map(|j| format!("cell_{j}").into()).collect();
    let rna = format!("{}.rna.zarr", args.out);
    let atac = format!("{}.atac.zarr", args.out);
    write_counts(sample.rna, &reference.genes, &cells, &rna)?;
    write_counts(sample.atac, &reference.peaks, &cells, &atac)?;
    let gene_coords = format!("{}.gene_coords.tsv", args.out);
    write_gene_coords(&reference, &gene_coords)?;
    let planted = format!("{}.{PLANTED_LINKS}", args.out);
    write_planted_links(&planted, &reference, &links)?;
    let confounders = format!("{}.{TRUE_CONFOUNDERS}", args.out);
    write_true_confounders(&confounders, &cells, &sample.confounders)?;
    write_json(
        &format!("{}.{SIMULATION_JSON}", args.out),
        &json!({
            "flags": args,
            "cells": n_cells,
            "genes": reference.genes.len(),
            "peaks": reference.peaks.len(),
            "links": links.len(),
            "fit": {
                "regularization": params.regularization,
                "hvg_min_detection": params.hvg_min_detection,
            },
            "outputs": {
                "rna": rna,
                "atac": atac,
                "gene_coords": gene_coords,
                "planted_links": planted,
                "true_confounders": confounders,
            },
        }),
    )?;
    info!("wrote {rna}, {atac}, {gene_coords} and the planted links");
    Ok(())
}

/// Write `counts` (rows `rows`, columns `cells`) as a Zarr backend at `path`.
fn write_counts(
    counts: Triplets,
    rows: &[Box<str>],
    cells: &[Box<str>],
    path: &str,
) -> anyhow::Result<()> {
    let nnz = counts.len();
    let mut data = create_sparse_from_triplets_owned(
        counts,
        (rows.len(), cells.len(), nnz),
        Some(path),
        Some(&SparseIoBackend::Zarr),
    )?;
    data.register_row_names_vec(rows);
    data.register_column_names_vec(cells);
    Ok(())
}

/// The genes' positions, as `gene chr tss` with a header.
fn write_gene_coords(reference: &Reference, path: &str) -> anyhow::Result<()> {
    let mut s = String::from("gene\tchr\ttss\n");
    for (g, t) in reference.genes.iter().zip(&reference.tss) {
        s.push_str(&format!("{g}\t{}\t{}\n", t.chr, t.tss));
    }
    std::fs::write(path, s).map_err(|e| anyhow::anyhow!("writing {path}: {e}"))
}

/// Each cell's true confounders: group, RNA and ATAC depth coordinates
/// (standard normal), the copula's shared factors `eta_1`, ..., `eta_r`,
/// and the cell state `state_1`, ..., `state_q`.
fn write_true_confounders(
    path: &str,
    cells: &[Box<str>],
    confounders: &[TrueConfounders],
) -> anyhow::Result<()> {
    let group: Vec<i32> = confounders.iter().map(|c| c.group as i32).collect();
    let column = |f: &dyn Fn(&TrueConfounders) -> f64| -> Vec<f32> {
        confounders.iter().map(|c| f(c) as f32).collect()
    };
    let depth = [0, 1].map(|m| column(&|c| c.depth[m]));
    let first = confounders.first();
    let rank = first.map_or(0, |c| c.eta.len());
    let eta: Vec<Vec<f32>> = (0..rank).map(|r| column(&|c| c.eta[r])).collect();
    let factors = first.map_or(0, |c| c.state.len());
    let state: Vec<Vec<f32>> = (0..factors).map(|r| column(&|c| c.state[r])).collect();
    let mut columns = vec![
        ("cell".into(), Column::Str(cells)),
        ("group".into(), Column::I32(&group)),
        ("depth_rna".into(), Column::F32(&depth[0])),
        ("depth_atac".into(), Column::F32(&depth[1])),
    ];
    for (name, values) in [("eta", &eta), ("state", &state)] {
        for (r, v) in values.iter().enumerate() {
            columns.push((format!("{name}_{}", r + 1).into_boxed_str(), Column::F32(v)));
        }
    }
    write_table(path, &columns)
}

/// The planted links: gene, peak (names and indices), distance and beta.
fn write_planted_links(
    path: &str,
    reference: &Reference,
    links: &[PlantedLink],
) -> anyhow::Result<()> {
    let gene: Vec<Box<str>> = links
        .iter()
        .map(|l| reference.genes[l.gene].clone())
        .collect();
    let peak: Vec<Box<str>> = links
        .iter()
        .map(|l| reference.peaks[l.peak].clone())
        .collect();
    let gene_idx: Vec<i32> = links.iter().map(|l| l.gene as i32).collect();
    let peak_idx: Vec<i32> = links.iter().map(|l| l.peak as i32).collect();
    let distance: Vec<i64> = links.iter().map(|l| l.distance).collect();
    let beta: Vec<f32> = links.iter().map(|l| l.beta as f32).collect();
    write_table(
        path,
        &[
            ("gene".into(), Column::Str(&gene)),
            ("peak".into(), Column::Str(&peak)),
            ("gene_idx".into(), Column::I32(&gene_idx)),
            ("peak_idx".into(), Column::I32(&peak_idx)),
            ("distance".into(), Column::I64(&distance)),
            ("beta".into(), Column::F32(&beta)),
        ],
    )
}
