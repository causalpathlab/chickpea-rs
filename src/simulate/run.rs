//! `chickpea simulate`'s flags, and the run: fit the reference, plant the
//! links, draw the cells, write them.

use super::covariate_confounders::{covariate_factors, covariate_loadings, CovariateFactor};
use super::joint_sampler::{
    sample_cells, Factors, LatentDesign, LatentPlan, LinkEffect, Triplets, TrueConfounders,
};
use super::planted_links::{plant_links, LinkParams};
use super::reference_fit::{fit_reference, FitParams, Reference};
use crate::cis_candidates::{build_cis_pairs, AbcKernel};
use crate::prelude::*;
use crate::run_record::write_json;
use data_beans::sparse_io::remove_backend_path;
use data_beans::zarr_io::{
    finalize_zarr_output, in_stage, leave_stage, make_stage, staging_zarr_dir,
};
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

    #[command(flatten, next_help_heading = "Latent variance within cell groups")]
    pub latent: LatentArgs,

    #[command(flatten, next_help_heading = "Covariate confounders")]
    pub covariates: CovariateConfounderArgs,
}

/// Confounders shaped like the per-cell covariates natto scores.
#[derive(Args, Debug, serde::Serialize)]
pub struct CovariateConfounderArgs {
    #[arg(
        long,
        default_value_t = 0.0,
        help = "Share of the latent variance of each gene in a covariate gene set, and of each peak near one, carried by that set's per-cell factor (0: none)",
        long_help = "Share of the latent variance of each gene in a covariate gene set, and of each peak near one,\n\
                     carried by that set's per-cell factor: one factor per set of --covariate-confounders\n\
                     (cell cycle S and G2/M, the mito and ribo shares, stress, ...), the sets natto's --covariate scores.\n\
                     A covariate run recovers it; one without leaves those genes' cis pairs confounded.\n\
                     0 (the default) plants none, and every other draw is as without it."
    )]
    pub covariate_pve: f64,

    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = ["cycle".to_string(), "mito".to_string(), "ribo".to_string(), "stress".to_string()],
        help = "Built-in covariates whose gene sets get a factor (with --covariate-pve)"
    )]
    pub covariate_confounders: Vec<String>,

    #[arg(
        long,
        default_value_t = 100_000,
        help = "Peaks within this distance (bp) of a covariate gene's TSS move with its set's factor"
    )]
    pub covariate_peak_window: i64,
}

/// How each feature's depth-free latent variance is shared within the cell
/// groups; what the shares leave is the feature's own noise.
#[derive(Args, Debug, serde::Serialize)]
pub struct LatentArgs {
    #[arg(
        long,
        default_value_t = 0.1,
        help = "Share of each feature's latent variance carried by confounders, which move peaks and genes alike: adjusting for cell type alone leaves them"
    )]
    pub confounder_pve: f64,

    #[arg(
        long,
        default_value_t = 0.1,
        help = "Share of each peak's latent variance carried by factors that move peaks only: they bias no null gene, but tie a linked gene to the peaks near its causal ones"
    )]
    pub atac_only_pve: f64,

    #[arg(
        long,
        default_value_t = 0.1,
        help = "Share of each gene's latent variance carried by factors that move genes only: adjusting for them gains power"
    )]
    pub rna_only_pve: f64,

    #[arg(
        long,
        default_value_t = 0.1,
        help = "Share of each linked gene's latent variance carried by its causal peaks (less where its other shares leave no room); 0 plants no links"
    )]
    pub link_pve: f64,

    #[arg(long, default_value_t = 3, help = "Confounder factors")]
    pub confounder_factors: usize,

    #[arg(long, default_value_t = 3, help = "Factors that move peaks only")]
    pub atac_only_factors: usize,

    #[arg(long, default_value_t = 3, help = "Factors that move genes only")]
    pub rna_only_factors: usize,
}

#[derive(Args, Debug, serde::Serialize)]
pub struct FitArgs {
    #[arg(long, default_value_t = FitParams::default().groups, help = "Cell groups (k-means)")]
    pub groups: usize,

    #[arg(
        long,
        default_value_t = FitParams::default().n_hvg,
        help = "Most variable features, which the cell groups are clustered on"
    )]
    pub n_hvg: usize,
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
/// Each simulated cell's group, depths and latent factors.
pub const TRUE_CONFOUNDERS: &str = "true_confounders.parquet";

/// Rounding allowed in a sum of shares that is meant to be at most 1.
const SHARE_SLACK: f64 = 1e-9;
/// The simulation's record.
pub const SIMULATION_JSON: &str = "simulation.json";

pub fn run_simulate(args: &SimulateArgs) -> anyhow::Result<()> {
    let link = &args.links;
    anyhow::ensure!(
        (0.0..=1.0).contains(&link.linked_fraction) && (0.0..=1.0).contains(&link.positive_share),
        "--linked-fraction and --positive-share are shares, in [0, 1]"
    );
    anyhow::ensure!(link.window > 0, "--window must be positive");
    anyhow::ensure!(args.cells != Some(0), "--cells must be positive");
    let lat = &args.latent;
    anyhow::ensure!(
        [
            lat.confounder_pve,
            lat.atac_only_pve,
            lat.rna_only_pve,
            lat.link_pve,
            args.covariates.covariate_pve,
        ]
        .iter()
        .all(|h| (0.0..=1.0).contains(h)),
        "the --*-pve flags are shares, in [0, 1]"
    );
    let cov = &args.covariates;
    anyhow::ensure!(
        cov.covariate_peak_window >= 0,
        "--covariate-peak-window must not be negative"
    );
    anyhow::ensure!(
        lat.confounder_pve + cov.covariate_pve + lat.atac_only_pve <= 1.0 + SHARE_SLACK
            && lat.confounder_pve + cov.covariate_pve + lat.rna_only_pve + lat.link_pve
                <= 1.0 + SHARE_SLACK,
        "a feature's shares sum past 1: --confounder-pve + --covariate-pve + --atac-only-pve, \
         and --confounder-pve + --covariate-pve + --rna-only-pve + --link-pve, must each be at most 1"
    );
    mkdir_parent(&args.out)?;
    let params = FitParams {
        groups: args.fit.groups,
        n_hvg: args.fit.n_hvg,
        ..FitParams::default()
    };
    // scratch in data-beans' stage beside the outputs, which a sync client
    // such as Dropbox is told to leave alone
    let stem = std::path::Path::new(&*args.out)
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or("sim");
    let scratch = in_stage(&args.out, &format!("{stem}.reference_rows.zarr"));
    make_stage(&scratch)?;
    let reference = fit_reference(
        &args.reference,
        &args.gene_coords,
        args.chromosomes.as_deref(),
        &params,
        &scratch,
    );
    leave_stage(&scratch);
    let reference = reference?;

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
            positive_share: link.positive_share,
            seed: args.seed,
        },
    );
    let n_cells = args.cells.unwrap_or(reference.n_cells);
    let (genes, peaks) = reference.features();
    let factors = if cov.covariate_pve > 0.0 {
        covariate_factors(
            &reference,
            &cov.covariate_confounders,
            cov.covariate_peak_window,
        )?
    } else {
        Vec::new()
    };
    for f in &factors {
        info!(
            "covariate factor {}: {} genes, {} peaks near them",
            f.label,
            f.genes.len(),
            f.peaks.len()
        );
    }
    let design = LatentDesign {
        covariates: covariate_loadings(&factors, genes.len(), peaks.len(), cov.covariate_pve),
        ..latent_design(lat, genes.len(), peaks.len(), args.seed)?
    };
    let plan = LatentPlan::new(&reference.model, &design, &genes, &peaks, &links);
    let links = plan.links();
    info!(
        "planted {} links on {} genes",
        links.len(),
        links
            .iter()
            .map(|l| l.link.gene)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    );
    let shares = plan.mean_shares();
    let sample = sample_cells(&plan, n_cells, args.seed);
    let cells: Vec<Box<str>> = (0..n_cells).map(|j| format!("cell_{j}").into()).collect();
    let rna = format!("{}.rna.zarr.zip", args.out);
    let atac = format!("{}.atac.zarr.zip", args.out);
    write_counts(sample.rna, &reference.genes, &cells, &rna)?;
    write_counts(sample.atac, &reference.peaks, &cells, &atac)?;
    let gene_coords = format!("{}.gene_coords.tsv", args.out);
    write_gene_coords(&reference, &gene_coords)?;
    let planted = format!("{}.{PLANTED_LINKS}", args.out);
    write_planted_links(&planted, &reference, links)?;
    let confounders = format!("{}.{TRUE_CONFOUNDERS}", args.out);
    write_true_confounders(&confounders, &cells, &sample.confounders, &factors)?;
    write_json(
        &format!("{}.{SIMULATION_JSON}", args.out),
        &json!({
            "flags": args,
            "cells": n_cells,
            "genes": reference.genes.len(),
            "peaks": reference.peaks.len(),
            "links": links.len(),
            "variance_shares": shares,
            "covariate_factors": factors
                .iter()
                .map(|f| json!({"label": f.label, "genes": f.genes.len(), "peaks": f.peaks.len()}))
                .collect::<Vec<_>>(),
            "fit": {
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

/// Salts of the confounder, ATAC-only and RNA-only loadings, apart from the
/// links' and cells' seeds.
const LOADING_SALTS: [u64; 3] = [0x00C0_4F0D, 0x00A7_AC00, 0x0040_A000];

/// The latent design `lat` asks for over `n_genes` genes then `n_peaks`
/// peaks, loadings drawn from `seed`: confounders on every feature, the
/// one-modality factors on their modality's.
fn latent_design(
    lat: &LatentArgs,
    n_genes: usize,
    n_peaks: usize,
    seed: u64,
) -> anyhow::Result<LatentDesign> {
    let features = n_genes + n_peaks;
    // each set's flag, share, factor count, and the features it loads on
    let sets = [
        (
            "confounder",
            lat.confounder_pve,
            lat.confounder_factors,
            0..features,
        ),
        (
            "atac-only",
            lat.atac_only_pve,
            lat.atac_only_factors,
            n_genes..features,
        ),
        (
            "rna-only",
            lat.rna_only_pve,
            lat.rna_only_factors,
            0..n_genes,
        ),
    ];
    let mut built = Vec::with_capacity(3);
    for ((flag, pve, factors, on), salt) in sets.into_iter().zip(LOADING_SALTS) {
        anyhow::ensure!(
            pve == 0.0 || factors > 0,
            "--{flag}-pve {pve} needs at least one factor (--{flag}-factors)"
        );
        built.push(Factors::random(
            features,
            factors,
            pve,
            mix_seed(seed, salt),
            |f| on.contains(&f),
        ));
    }
    let [confounders, atac_only, rna_only] =
        <[Factors; 3]>::try_from(built).map_err(|_| anyhow::anyhow!("three factor sets"))?;
    Ok(LatentDesign {
        confounders,
        atac_only,
        rna_only,
        link_pve: lat.link_pve,
        ..LatentDesign::default()
    })
}

/// Write `counts` (rows `rows`, columns `cells`) as a zipped Zarr backend
/// at `path` (`.zarr.zip`): built in data-beans' stage beside it, so no
/// directory of chunks comes and goes in the output folder, then zipped
/// into place.
fn write_counts(
    counts: Triplets,
    rows: &[Box<str>],
    cells: &[Box<str>],
    path: &str,
) -> anyhow::Result<()> {
    let working = staging_zarr_dir(path);
    make_stage(&working)?;
    remove_backend_path(&working)?; // a failed run's leftover
    let nnz = counts.len();
    let mut data = create_sparse_from_triplets_owned(
        counts,
        (rows.len(), cells.len(), nnz),
        Some(&working),
        Some(&SparseIoBackend::Zarr),
    )?;
    data.register_row_names_vec(rows);
    data.register_column_names_vec(cells);
    drop(data);
    finalize_zarr_output(&working, path)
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
/// (standard normal), the confounder factors `conf_1`, ..., the factors
/// that move one modality only, `atac_only_1`, ... and `rna_only_1`, ...,
/// and each covariate factor, `covariate_<label>` (`/` as `_`).
fn write_true_confounders(
    path: &str,
    cells: &[Box<str>],
    confounders: &[TrueConfounders],
    factors: &[CovariateFactor],
) -> anyhow::Result<()> {
    let group: Vec<i32> = confounders.iter().map(|c| c.group as i32).collect();
    let column = |f: &dyn Fn(&TrueConfounders) -> f64| -> Vec<f32> {
        confounders.iter().map(|c| f(c) as f32).collect()
    };
    let depth = [0, 1].map(|m| column(&|c| c.depth[m]));
    let first = confounders.first();
    let block = |of: fn(&TrueConfounders) -> &[f64]| -> Vec<Vec<f32>> {
        (0..first.map_or(0, |c| of(c).len()))
            .map(|r| column(&|c| of(c)[r]))
            .collect()
    };
    let conf = block(|c| &c.confounders);
    let atac_only = block(|c| &c.atac_only);
    let rna_only = block(|c| &c.rna_only);
    let covariates = block(|c| &c.covariates);
    let mut columns = vec![
        ("cell".into(), Column::Str(cells)),
        ("group".into(), Column::I32(&group)),
        ("depth_rna".into(), Column::F32(&depth[0])),
        ("depth_atac".into(), Column::F32(&depth[1])),
    ];
    for (name, values) in [
        ("conf", &conf),
        ("atac_only", &atac_only),
        ("rna_only", &rna_only),
    ] {
        for (r, v) in values.iter().enumerate() {
            columns.push((format!("{name}_{}", r + 1).into_boxed_str(), Column::F32(v)));
        }
    }
    for (f, v) in factors.iter().zip(&covariates) {
        let name = format!("covariate_{}", f.label.replace('/', "_"));
        columns.push((name.into_boxed_str(), Column::F32(v)));
    }
    write_table(path, &columns)
}

/// The planted links: gene, peak (names and indices), distance and beta.
fn write_planted_links(
    path: &str,
    reference: &Reference,
    links: &[LinkEffect],
) -> anyhow::Result<()> {
    let gene: Vec<Box<str>> = links
        .iter()
        .map(|l| reference.genes[l.link.gene].clone())
        .collect();
    let peak: Vec<Box<str>> = links
        .iter()
        .map(|l| reference.peaks[l.link.peak].clone())
        .collect();
    let gene_idx: Vec<i32> = links.iter().map(|l| l.link.gene as i32).collect();
    let peak_idx: Vec<i32> = links.iter().map(|l| l.link.peak as i32).collect();
    let distance: Vec<i64> = links.iter().map(|l| l.link.distance).collect();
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
