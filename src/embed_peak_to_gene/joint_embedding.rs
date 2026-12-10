//! Gene + peak multiome embedding (bge multiome recipe).
//!
//! Loads RNA genes and ATAC peaks onto one feature axis with modality suffixes.
//! A modality with at least `module_only_min_rows` rows is `module_only` (a
//! row is its module's row `μ_m`): wide ATAC, as a rule, and RNA too when it
//! has that many genes; a narrower ATAC keeps a row per peak. Phase 2 is a
//! single encoder over that axis. The cis pairs go into phase 1 as gates
//! pooling each gene's cis peaks, which its profile is aligned to; their
//! trained shares are the links.

use crate::cell_covariates;
use crate::cis_candidates::{build_cis_pairs, peak_blocks, AbcKernel, CisPairs};
use crate::paired_counts::{load_paired_counts, FeatureRows};
use crate::paired_samples;
use crate::prelude::*;
use genomic_data::coordinates::{parse_peak_coordinates, GeneTss};
use graph_embedding_util as ge;
use legume_numeric::candle::candle_core;
use legume_numeric::matrix::traits::ConvertMatOps;

/// ATAC modules are never set aside by size: the background of flat and
/// near-empty peaks alone (chosen by activity) is flagged, never a link
/// candidate, and a single peak with strong activity keeps its module.
const ATAC_MIN_MODULE_SIZE: Option<usize> = Some(0);
/// RNA modules under this many genes (singletons) hold outlier genes: they
/// join the flat background and go module-only.
const RNA_MIN_MODULE_SIZE: Option<usize> = Some(2);
/// ATAC modules never cross a genomic window of this many bp on one
/// chromosome, so no module sits in every gene's cis window.
const ATAC_MODULE_WINDOW: i64 = 10_000_000;

/// Knobs of the multiome fit. Defaults follow `senna bge --multiome`.
#[derive(Debug, Clone)]
pub struct JointEmbeddingConfig {
    pub embedding_dim: usize,
    pub epochs: usize,
    pub num_levels: usize,
    pub sort_dim: usize,
    pub proj_dim: usize,
    /// RNA gene modules.
    pub feature_modules: usize,
    /// Modules of a module-only modality (each peak's row is its module's
    /// when ATAC has at least `module_only_min_rows` peaks; unused when it
    /// has fewer).
    pub peak_modules: usize,
    pub phase1_cells_per_pb: usize,
    /// A modality is module-only when it has at least this many rows: ATAC
    /// at this many peaks, and RNA too at this many genes. `0` disables. Bge
    /// default is 100_000; tests use a small threshold.
    pub module_only_min_rows: usize,
    /// Weight of the gene-to-cis-peak alignment per unit (`0` off).
    pub align_weight: f32,
    /// Share of each cis gene's score taken from its cis peaks (`0` off).
    pub mix: f32,
    /// L2 weight decay on the gene and peak embedding rows (`0` off); the
    /// pseudobulk rows never decay.
    pub weight_decay: f64,
    pub seed: u64,
    pub device: ComputeDevice,
    pub device_no: usize,
    /// Per-cell covariates binned as a second axis of batch
    /// ([`crate::cell_covariates`]); none here, `all` from the CLI.
    pub covariate: genomic_data::covariate::CovariateArgs,
}

impl Default for JointEmbeddingConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 128,
            epochs: 1000,
            num_levels: 3,
            sort_dim: 10,
            proj_dim: 50,
            feature_modules: 1024,
            peak_modules: 10_000,
            phase1_cells_per_pb: 16,
            module_only_min_rows: 100_000,
            align_weight: 0.1,
            mix: 0.5,
            weight_decay: 1e-4,
            seed: 42,
            device: ComputeDevice::Cpu,
            device_no: 0,
            covariate: genomic_data::covariate::CovariateArgs::default(),
        }
    }
}

/// Inputs; `gene_positions` is aligned to `genes`.
pub struct JointEmbeddingInput<'a> {
    /// Each sample's RNA and ATAC; every RNA file has the same genes, and
    /// every ATAC file the same peaks.
    pub samples: &'a [paired_samples::Sample],
    /// The RNA side's rows ([`paired_samples::same_rows`] of [`paired_samples::Side::Rna`]).
    pub genes: &'a [Box<str>],
    /// The ATAC side's rows ([`paired_samples::same_rows`] of [`paired_samples::Side::Atac`]).
    pub peaks: &'a [Box<str>],
    pub batch_file: Option<&'a str>,
    pub gene_positions: &'a [Option<GeneTss>],
    pub kernel: &'a AbcKernel,
    /// The cis pairs and their prior, in place of the kernel's ABC contact
    /// (such as peak-to-gene's causal links); the kernel still gives the
    /// gates' contact covariate.
    pub cis_pairs: Option<&'a CisPairs>,
    pub work_prefix: &'a str,
}

/// Fitted tables.
pub struct JointEmbedding {
    /// Genes in RNA-file order.
    pub genes: Vec<Box<str>>,
    /// `[genes × H]`, RNA-track composed rows.
    pub rna_rows: nalgebra::DMatrix<f32>,
    /// `[peaks × H]`, each peak's row: its module embedding `μ_{m(p)}` when
    /// ATAC is module-only.
    pub peak_rows: nalgebra::DMatrix<f32>,
    /// Module id of each peak (ATAC-file order).
    pub module_of_peak: Vec<u32>,
    /// `[cells × H]`.
    pub cell_rows: nalgebra::DMatrix<f32>,
    pub barcodes: Vec<Box<str>>,
    pub pairs: CisPairs,
    pub peak_names: Vec<Box<str>>,
    /// Phase-1 cis gate shares `w̃` (each gene's sum to 1) in [`CisPairs`]
    /// order.
    pub gate_w: Vec<f32>,
    /// Per pair, the data's evidence for the link: the correlation across
    /// pseudobulks of the peak module's score and the gene's, in
    /// [`CisPairs`] order.
    pub gate_corr: Vec<f32>,
    pub gate_theta0: f32,
    pub gate_theta1: f32,
    /// The gene-to-cis-peak gap after training (`NaN` without gates).
    pub align_gap: f32,
}

pub fn embed_joint(
    input: &JointEmbeddingInput,
    cfg: &JointEmbeddingConfig,
) -> anyhow::Result<JointEmbedding> {
    let (gene_names, peak_names) = (input.genes, input.peaks);
    anyhow::ensure!(
        input.gene_positions.len() == gene_names.len(),
        "{} gene positions for {} RNA rows",
        input.gene_positions.len(),
        gene_names.len()
    );
    let peaks = parse_peak_coordinates(peak_names);
    let pairs = match input.cis_pairs {
        Some(given) => {
            anyhow::ensure!(
                given.n_genes() == gene_names.len(),
                "cis pairs for {} genes, not {}",
                given.n_genes(),
                gene_names.len()
            );
            CisPairs {
                n_unparsed_peaks: peaks.iter().filter(|p| p.is_none()).count(),
                ..given.clone()
            }
        }
        None => build_cis_pairs(input.gene_positions, &peaks, input.kernel),
    };
    info!(
        "Cis pairs: {} genes placed of {}, {} pairs; {} of {} peaks reach no gene \
         ({} unparsed)",
        pairs.n_genes_placed,
        gene_names.len(),
        pairs.n_pairs(),
        pairs.n_unreached_peaks,
        peaks.len(),
        pairs.n_unparsed_peaks
    );

    let mut unified = load_paired_counts(input.samples, gene_names, peak_names, input.batch_file)?;

    // Covariate bins join the batches before the pseudobulks read them.
    let covariates =
        cell_covariates::relabel_batches(&mut unified, &cfg.covariate, cfg.proj_dim, cfg.seed)?;

    let feature_names = &unified.feature_names;
    let FeatureRows {
        rna: rna_feat,
        atac: atac_feat,
    } = FeatureRows::new(feature_names)?;
    warn_module_only(cfg, rna_feat.len(), atac_feat.len());

    // ATAC modules stay inside one genomic block; RNA rows have none.
    let feature_block = {
        let blocks = peak_blocks(&peaks, ATAC_MODULE_WINDOW);
        let mut per_row = vec![u32::MAX; feature_names.len()];
        for (p, name) in peak_names.iter().enumerate() {
            if let Some(&r) = atac_feat.get(name.as_ref()) {
                per_row[r as usize] = blocks[p];
            }
        }
        Some(per_row)
    };

    // Cis gates on the unified axis (peak→module resolved inside the fit).
    let (mut gene_feat, mut peak_feat, mut abc, mut z_log, mut pair_idx) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, gene) in gene_names.iter().enumerate() {
        let Some(&gf) = rna_feat.get(gene.as_ref()) else {
            continue;
        };
        for k in pairs.gene(g) {
            let p = pairs.peak[k] as usize;
            let Some(&pf) = atac_feat.get(peak_names[p].as_ref()) else {
                continue;
            };
            gene_feat.push(gf);
            peak_feat.push(pf);
            abc.push(pairs.weight[k]);
            z_log.push(input.kernel.contact(pairs.dist[k]).ln());
            pair_idx.push(k as u32);
        }
    }
    let mut z_log = nalgebra::DMatrix::from_vec(z_log.len(), 1, z_log);
    z_log.scale_columns_inplace();
    let cis_gates = (!gene_feat.is_empty()).then_some(ge::CisCoupling {
        pairs: ge::CisGates {
            gene_feat,
            peak_feat,
            abc,
            z_log_contact: z_log.as_slice().to_vec(),
        },
        align_weight: cfg.align_weight,
        mix: cfg.mix,
    });

    let h = cfg.embedding_dim;
    let device = cfg.device.to_device(cfg.device_no)?;
    info!("Embedding device: {} (#{})", cfg.device, cfg.device_no);
    let pb_args = data_beans::bipartite_graph_embedding_input::BipartiteEmbeddingPseudobulkArgs {
        proj_dim: cfg.proj_dim,
        block_size: None,
        hvg_weights: None,
        projection_rows: None,
        seed: cfg.seed,
        num_levels: cfg.num_levels,
        sort_dim: cfg.sort_dim,
        knn_pb_samples: 10,
        num_opt_iter: 30,
        refine: data_beans::alg::refine_multilevel::RefineParams::default(),
        anchor_batches: None,
        bulk_batches: None,
        strata: None,
        partition: None,
    };
    let config = ge::FitConfig {
        embedding_dim: h,
        epochs: cfg.epochs,
        batches_per_epoch: None,
        batch_size: 1024,
        learning_rate: 0.01,
        seed: cfg.seed,
        device,
        weight_decay: cfg.weight_decay,
        // The feature rows only: the pseudobulk and unit rows never decay.
        unit_weight_decay: Some(0.0),
        phase1_cells_per_pb: cfg.phase1_cells_per_pb,
        hier_units_per_step: 256,
        hier_modules_per_unit: 8,
        module_only_min_rows: cfg.module_only_min_rows,
        feature_modules: ge::FeatureModuleArgs {
            feature_modules: Some(cfg.feature_modules),
        }
        .resolve(None)?,
        tracks: None,
        offset_l2: 0.0,
        offset_rank: 1,
        preset_features: None,
        preset_offsets: Vec::new(),
        cis_gates,
        flat_module_only: true,
        multiome: Some(ge::MultiomeOptions {
            modality_intercepts: true,
            module_only_min_size: ATAC_MIN_MODULE_SIZE,
            residual_min_size: RNA_MIN_MODULE_SIZE,
            feature_block,
            module_only_modules: Some(cfg.peak_modules),
        }),
    };
    let pseudobulks =
        data_beans::bipartite_graph_embedding_input::build_bipartite_embedding_pseudobulks(
            &mut unified,
            &pb_args,
        )?;
    let out = ge::fit(
        ge::FitInput {
            cells: &super::training_data::Cells(&unified),
            batch_membership: &unified.batch_membership,
            batch_names: &unified.batch_names,
            feature_modality: unified.feature_modality.clone(),
            pseudobulks: &super::training_data::Pseudobulks(&pseudobulks),
        },
        config,
    )?;
    drop(pseudobulks);

    let feat = nalgebra::DMatrix::<f32>::from_tensor(&out.model.e_feat)?;
    anyhow::ensure!(
        feat.nrows() == unified.feature_names.len(),
        "{} feature rows for {} names",
        feat.nrows(),
        unified.feature_names.len()
    );
    anyhow::ensure!(
        out.module_labels.len() == feat.nrows(),
        "{} module labels for {} features",
        out.module_labels.len(),
        feat.nrows()
    );

    let mut rna_row_idx = Vec::with_capacity(gene_names.len());
    for g in gene_names {
        let r = *rna_feat
            .get(g.as_ref())
            .ok_or_else(|| anyhow::anyhow!("RNA gene `{g}` missing from the loaded axis"))?
            as usize;
        rna_row_idx.push(r);
    }
    let mut peak_row_idx = Vec::with_capacity(peak_names.len());
    let mut module_of_peak = Vec::with_capacity(peak_names.len());
    for p in peak_names {
        let r = *atac_feat
            .get(p.as_ref())
            .ok_or_else(|| anyhow::anyhow!("peak `{p}` missing from the loaded axis"))?
            as usize;
        peak_row_idx.push(r);
        module_of_peak.push(out.module_labels[r]);
    }

    cell_covariates::write(
        input.work_prefix,
        covariates.as_ref(),
        &unified.barcodes,
        out.batch_gene_fold.as_ref(),
        gene_names,
        &rna_row_idx,
    )?;

    let rna_rows = feat.select_rows(rna_row_idx.iter());
    let peak_rows = feat.select_rows(peak_row_idx.iter());
    let cell_rows = nalgebra::DMatrix::<f32>::from_tensor(&out.model.e_cell)?;

    // The gate scalars by name; the pairs and their per-pair columns below.
    let (gate_theta0, gate_theta1, align_gap) = out
        .cis_gates
        .as_ref()
        .map_or((0.0, 0.0, f32::NAN), |c| (c.theta0, c.theta1, c.align_gap));
    let (pairs, gate_w, gate_corr) = match out.cis_gates {
        Some(cis) => {
            anyhow::ensure!(
                cis.w.len() == cis.source_idx.len() && cis.corr.len() == cis.w.len(),
                "cis readout has {} weights and {} correlations for {} source indices",
                cis.w.len(),
                cis.corr.len(),
                cis.source_idx.len()
            );
            // `source_idx` indexes the wired `pair_idx` → original CisPairs.
            let mut keep = Vec::with_capacity(cis.source_idx.len());
            for &src in &cis.source_idx {
                let k = *pair_idx.get(src as usize).ok_or_else(|| {
                    anyhow::anyhow!(
                        "cis source_idx {src} out of range ({} wired pairs)",
                        pair_idx.len()
                    )
                })?;
                keep.push(k);
            }
            debug_assert!(keep.windows(2).all(|w| w[0] <= w[1]));
            let pairs = pairs.keep_indices(&keep);
            anyhow::ensure!(
                pairs.n_pairs() == cis.w.len(),
                "pruned pairs {} != gate weights {}",
                pairs.n_pairs(),
                cis.w.len()
            );
            (pairs, cis.w, cis.corr)
        }
        None => {
            let w = pairs.weight.clone();
            let corr = vec![0.0; w.len()];
            (pairs, w, corr)
        }
    };
    Ok(JointEmbedding {
        genes: gene_names.to_vec(),
        rna_rows,
        peak_rows,
        module_of_peak,
        cell_rows,
        barcodes: std::mem::take(&mut unified.barcodes),
        pairs,
        peak_names: peak_names.to_vec(),
        gate_w,
        gate_corr,
        gate_theta0,
        gate_theta1,
        align_gap,
    })
}

/// Warn when the module-only rule of `cfg` does not fall as the flags
/// read: ATAC under the threshold keeps a row per peak (`--peak-modules`
/// unused), and RNA at the threshold goes module-only too.
fn warn_module_only(cfg: &JointEmbeddingConfig, n_genes: usize, n_peaks: usize) {
    let min = cfg.module_only_min_rows;
    if min == 0 {
        return;
    }
    if n_peaks < min {
        log::warn!(
            "{n_peaks} peaks < --module-only-min-rows {min}: ATAC is not module-only, so \
             --peak-modules is unused and each peak keeps its own row"
        );
    }
    if n_genes >= min {
        log::warn!(
            "{n_genes} genes >= --module-only-min-rows {min}: RNA is module-only too, each \
             gene's row its module's"
        );
    }
}

/// Compute device for candle-based models.
#[derive(ValueEnum, Clone, Debug, PartialEq)]
#[clap(rename_all = "lowercase")]
pub enum ComputeDevice {
    Cpu,
    Cuda,
    Metal,
}

impl std::fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ComputeDevice::Cpu => "cpu",
            ComputeDevice::Cuda => "cuda",
            ComputeDevice::Metal => "metal",
        })
    }
}

impl ComputeDevice {
    pub fn to_device(&self, device_no: usize) -> anyhow::Result<candle_core::Device> {
        Ok(match self {
            ComputeDevice::Cpu => candle_core::Device::Cpu,
            ComputeDevice::Cuda => candle_core::Device::new_cuda(device_no)?,
            ComputeDevice::Metal => candle_core::Device::new_metal(device_no)?,
        })
    }
}
