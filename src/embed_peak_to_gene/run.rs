//! `embed-peak-to-gene` CLI arguments and the run.

use super::joint_embedding::{ComputeDevice, JointEmbeddingConfig, JointEmbeddingInput};
use super::link_tables::{run_links, table, tables, LinkConfig, LINKS};
use crate::cell_covariates;
use crate::cell_qc::qc_passing_cells;
use crate::cis_candidates::{pairs_from_pips, AbcKernel, CisPairs};
use crate::paired_inputs::{CisWindowArgs, PairedInputArgs};
use crate::paired_samples::{same_rows, Side};
use crate::prelude::*;
use crate::run_record::{run_record, write_run_record};

#[derive(Args, Debug, serde::Serialize)]
pub struct EmbedPeakToGeneArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub inputs: PairedInputArgs,

    /* Cis candidates and the ABC contact prior */
    #[command(flatten)]
    #[serde(flatten)]
    pub cis: CisWindowArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub embedding: EmbeddingArgs,

    #[arg(
        long,
        value_hint = clap::ValueHint::AnyPath,
        help = "Causal links of a peak-to-gene run (its out prefix) as the gate prior, in place of ABC",
        long_help = "Causal links of a peak-to-gene run (its out prefix, or its\n\
                     causal_links table) as the gate prior, in place of the ABC\n\
                     contact: each gene's cis pairs are those with PIP at least\n\
                     --min-pip, the prior each pair's share of the gene's PIP. A\n\
                     gene with none pools no peaks. The tables' abc column holds\n\
                     this prior."
    )]
    pub links: Option<Box<str>>,

    #[arg(
        long,
        default_value_t = 0.1,
        requires = "links",
        help = "With --links: least PIP of a cis pair kept"
    )]
    pub min_pip: f32,

    #[arg(long, default_value_t = 42, help = "Random seed")]
    pub seed: u64,

    #[arg(long, short, help = "Output prefix for {out}.*.parquet")]
    #[serde(skip)]
    pub out: Box<str>,
}

/// embed-peak-to-gene's own flags: its prior's contact, the embedding, and
/// the cell groups (also `chickpea link`'s).
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct EmbeddingArgs {
    #[arg(long, default_value_t = 1.0, help = "Contact exponent γ in (d + c)^-γ")]
    pub contact_gamma: f32,

    #[arg(long, default_value_t = 5000.0, help = "Contact pseudocount c (bp)")]
    pub contact_pseudocount: f32,

    #[arg(
        long,
        default_value_t = 0.1,
        help = "Weight of the gene-to-cis-peak alignment, per unit",
        long_help = "Weight of the gene-to-cis-peak alignment, per unit.\n\
                     Pulls each gene's profile across pseudobulks toward the\n\
                     predicted accessibility of its cis peaks, so genes and\n\
                     peaks share one feature space. 0 turns it off."
    )]
    pub align_weight: f32,

    #[arg(
        long,
        default_value_t = 0.5,
        help = "Share of each gene's score taken from its cis peaks, in [0, 1)",
        long_help = "Share of each gene's score taken from its cis peaks, in [0, 1).\n\
                     A gene with cis pairs scores (1 − mix) of its own row plus\n\
                     mix of its cis peaks' predicted accessibility, and the\n\
                     written gene rows carry the same mixture. 0 keeps the gene\n\
                     likelihood exact."
    )]
    pub mix: f32,

    /* Multiome embedding (bge multiome recipe) */
    #[arg(long, default_value_t = 128, help = "Embedding dimension")]
    pub embedding_dim: usize,

    #[arg(long, default_value_t = 1000, help = "Embedding epochs")]
    pub epochs: usize,

    #[arg(long, default_value_t = 3, help = "Pseudobulk levels")]
    pub num_levels: usize,

    #[arg(
        long,
        default_value_t = 10,
        help = "Binary sort dimension; about 2^sort_dim finest pseudobulks"
    )]
    pub sort_dim: usize,

    #[arg(long, default_value_t = 50, help = "Random projection dimension")]
    pub proj_dim: usize,

    #[arg(
        long,
        default_value_t = 1e-4,
        help = "L2 weight decay on the gene and peak embeddings",
        long_help = "L2 weight decay on the gene and peak embeddings.\n\
                     Every feature row a phase-1 step touches (each modality's\n\
                     module and gene rows) shrinks by 1 − lr·wd before its\n\
                     update, so directions the data never pins down decay.\n\
                     The pseudobulk rows and biases never decay. 0 turns it off."
    )]
    pub weight_decay: f64,

    #[arg(long, default_value_t = 1024, help = "RNA gene modules")]
    pub feature_modules: usize,

    #[arg(
        long,
        default_value_t = 10_000,
        help = "ATAC peak modules, when ATAC is module-only",
        long_help = "ATAC peak modules, when ATAC is module-only (at least\n\
                     --module-only-min-rows peaks). Then each peak's row is its\n\
                     module's row, so this sets how finely peaks resolve; on the\n\
                     order of the genes with their own rows keeps the two sides\n\
                     comparable. With fewer peaks each keeps its own row and this\n\
                     is unused."
    )]
    pub peak_modules: usize,

    #[arg(
        long,
        default_value_t = 16,
        help = "Cells per finest pseudobulk drawn into training"
    )]
    phase1_cells_per_pb: usize,

    #[arg(
        long,
        default_value_t = 100_000,
        help = "A modality is module-only when it has at least this many rows (0 = off)",
        long_help = "A modality is module-only when it has at least this many rows:\n\
                     each of its rows is its module's row. ATAC is, at this many\n\
                     peaks; RNA too, at this many genes. 0 turns it off."
    )]
    pub module_only_min_rows: usize,

    #[arg(long, default_value_t = ComputeDevice::Cpu, value_enum, help = "Compute device")]
    #[serde(skip)]
    pub device: ComputeDevice,

    #[arg(long, default_value_t = 0, help = "Device index (CUDA/Metal)")]
    #[serde(skip)]
    pub device_no: usize,

    /* Clusters, seed, output */
    #[arg(
        long,
        help = "Target number of cell clusters (default: Leiden decides)"
    )]
    pub n_clusters: Option<usize>,

    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "n_clusters",
        help = "Cell groups in place of the Leiden clusters: a lupin round, or a cell, group table",
        long_help = "Cell groups in place of the Leiden clusters, for the per-group\n\
                     tables: a lupin round's manifest (.json, read for its\n\
                     annotate.argmax), its argmax table, or any table of cell and\n\
                     cell_type (or group) columns. Unassigned cells and cells it\n\
                     does not name are in no group; a cell is matched by name or\n\
                     by its barcode before '@'. `chickpea regroup` redoes the\n\
                     groups of a finished run without training it again."
    )]
    #[serde(skip)]
    pub groups: Option<Box<str>>,
}

impl EmbedPeakToGeneArgs {
    /// The flags the run's record keeps: those that shape what it trains,
    /// its gene positions and batches as given (not its files, device or
    /// out).
    fn flags(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("plain fields");
        PairedInputArgs::without_reports(&mut v);
        v
    }

    /// Every file a run with output prefix `out` writes, whatever its
    /// flags: its tables, its record and the covariate files it may write
    /// (or remove), so no prefix that holds them is taken for a new run.
    #[must_use]
    pub fn outputs_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(out);
        made.extend(cell_covariates::outputs_of(out));
        made
    }

    /// The files every run at `out` writes: its tables and its record (the
    /// covariate files only when cells are binned).
    fn always_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made = tables(out);
        made.push(run_record(out).into());
        made
    }

    /// Every file the run is sure to write: its tables, its record, and the
    /// QC report when QC runs and one is asked for.
    pub fn outputs(&self) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(&self.out);
        made.extend(self.inputs.qc_report());
        made
    }
}

/// The cis pairs of peak-to-gene's causal links at `links` (a run's
/// prefix, or its links table) whose PIP is at least `min_pip`, on the
/// run's `genes` and `peaks`.
fn causal_pairs(
    links: &str,
    genes: &[Box<str>],
    peaks: &[Box<str>],
    min_pip: f32,
) -> anyhow::Result<CisPairs> {
    let read = crate::peak_to_gene::natto::causal_links::read_links(links)?;
    let rows = read.gene.len();
    let (pairs, unmatched) = pairs_from_pips(
        genes,
        peaks,
        (0..rows).map(|i| {
            let (g, p) = (&*read.gene[i], &*read.peak[i]);
            (g, p, read.distance[i] as i64, read.pip[i] as f32)
        }),
        min_pip,
    );
    info!(
        "--links {links}: {} of {} cis pairs with PIP >= {min_pip}, for {} genes{}",
        pairs.n_pairs(),
        rows,
        pairs.n_genes_placed,
        if unmatched > 0 {
            format!("; {unmatched} name a gene or peak not in the data")
        } else {
            String::new()
        }
    );
    anyhow::ensure!(rows > 0, "--links {links}: the table has no pairs");
    anyhow::ensure!(
        rows > unmatched,
        "--links {links}: no pair names this data's genes and peaks"
    );
    anyhow::ensure!(
        pairs.n_pairs() > 0,
        "--links {links}: no pair of this data has PIP >= {min_pip} (--min-pip)"
    );
    Ok(pairs)
}

pub fn run_embed_peak_to_gene(args: &EmbedPeakToGeneArgs) -> anyhow::Result<()> {
    mkdir_parent(&args.out)?;
    // Read before the hours of training, so a wrong file fails at once.
    let groups = args
        .embedding
        .groups
        .as_deref()
        .map(crate::cell_groups::Groups::read)
        .transpose()?;

    let samples = args.inputs.samples()?;
    let gene_names = same_rows(&samples, Side::Rna)?;
    let peak_names = same_rows(&samples, Side::Atac)?;
    let positions = args.inputs.positions(&gene_names)?;
    let keep = qc_passing_cells(&samples, &args.inputs.qc)?;

    let kernel = AbcKernel {
        window: args.cis.cis_window,
        max_per_gene: args.cis.max_cis,
        gamma: args.embedding.contact_gamma,
        pseudocount: args.embedding.contact_pseudocount,
    };
    let causal = args
        .links
        .as_deref()
        .map(|links| causal_pairs(links, &gene_names, &peak_names, args.min_pip))
        .transpose()?;
    let input = JointEmbeddingInput {
        samples: &samples,
        genes: &gene_names,
        peaks: &peak_names,
        batch_file: args.inputs.batch.as_deref(),
        gene_positions: &positions,
        kernel: &kernel,
        cis_pairs: causal.as_ref(),
        work_prefix: &args.out,
    };
    let cfg = LinkConfig {
        embed: JointEmbeddingConfig {
            embedding_dim: args.embedding.embedding_dim,
            epochs: args.embedding.epochs,
            num_levels: args.embedding.num_levels,
            sort_dim: args.embedding.sort_dim,
            proj_dim: args.embedding.proj_dim,
            feature_modules: args.embedding.feature_modules,
            peak_modules: args.embedding.peak_modules,
            phase1_cells_per_pb: args.embedding.phase1_cells_per_pb,
            module_only_min_rows: args.embedding.module_only_min_rows,
            align_weight: args.embedding.align_weight,
            mix: args.embedding.mix,
            weight_decay: args.embedding.weight_decay,
            seed: args.seed,
            device: args.embedding.device.clone(),
            device_no: args.embedding.device_no,
            covariate: args.inputs.covariate.clone(),
        },
        n_clusters: args.embedding.n_clusters,
        groups,
        ..LinkConfig::default()
    };
    let summary = run_links(&input, &cfg, keep.as_ref())?;
    info!(
        "Done: {} genes, {} peaks, {} cis pairs, {} groups → {}",
        summary.n_genes,
        summary.n_peaks,
        summary.n_pairs,
        summary.n_clusters,
        table(&args.out, LINKS)
    );
    write_run_record(
        &args.out,
        &samples,
        args.embedding.groups.as_deref(),
        args.flags(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::FromArgMatches;

    #[test]
    fn the_record_keeps_every_flag_but_the_files_device_and_reports() {
        let cmd = crate::steps::built::<EmbedPeakToGeneArgs>("embed-p2g");
        let m = cmd
            .clone()
            .try_get_matches_from([
                "embed-p2g",
                "--rna",
                "r",
                "--atac",
                "a",
                "--gene-coords",
                "g",
                "-o",
                "o",
            ])
            .unwrap();
        let flags = EmbedPeakToGeneArgs::from_arg_matches(&m).unwrap().flags();
        let not = [
            "data",
            "rna",
            "atac",
            "groups",
            "out",
            "device",
            "device-no",
            "qc-report",
            "qc-histogram",
            "help",
        ];
        // Each kept as its own value, the default clap gave it.
        let same = |raw: Option<&str>, v: &serde_json::Value| match (raw, v) {
            (None, serde_json::Value::Null) => true,
            (Some(r), serde_json::Value::String(s)) => r == s,
            // A list flag (`--covariate all`) kept as its words.
            (Some(r), serde_json::Value::Array(a)) => a.first().is_some_and(|w| w == r),
            (Some(r), serde_json::Value::Bool(b)) => r.parse() == Ok(*b),
            (Some(r), serde_json::Value::Number(n)) => r
                .parse::<f64>()
                .is_ok_and(|x| (x - n.as_f64().unwrap()).abs() <= 1e-6 * x.abs().max(1.0)),
            _ => false,
        };
        for arg in cmd.get_arguments() {
            let Some(long) = arg.get_long() else { continue };
            // The field's name, as serde keeps it (`--covariate` is `covariates`).
            let key = arg.get_id().as_str();
            // At the top, or in a flattened group's object (`qc`, `covariate`).
            let kept = flags.get(key).or_else(|| {
                flags
                    .as_object()
                    .unwrap()
                    .values()
                    .find_map(|group| group.as_object()?.get(key))
            });
            assert_eq!(kept.is_some(), !not.contains(&long), "--{long}");
            if let Some(v) = kept {
                let raw = m
                    .get_raw(arg.get_id().as_str())
                    .and_then(|mut r| r.next())
                    .and_then(|r| r.to_str());
                assert!(same(raw, v), "--{long}: {raw:?} kept as {v}");
            }
        }
    }
}
