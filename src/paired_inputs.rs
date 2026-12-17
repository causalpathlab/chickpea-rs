//! The flags every linking command shares: its count files, batches,
//! covariates, cell QC and gene positions ([`PairedInputArgs`]), and its
//! cis window ([`CisWindowArgs`]).

use crate::gene_positions::load_positions;
use crate::paired_samples::{pair, samples_of, Sample};
use crate::prelude::*;
use genomic_data::coordinates::GeneTss;

/// The data a linking command reads.
#[derive(Args, Debug, Clone, serde::Serialize)]
#[command(group = clap::ArgGroup::new("positions")
    .required(true)
    .args(["gene_coords", "gff_file"]))]
#[command(group = clap::ArgGroup::new("counts")
    .required(true)
    .multiple(true)
    .args(["data", "rna"]))]
pub struct PairedInputArgs {
    /* Input */
    #[arg(
        long,
        num_args = 1..,
        conflicts_with_all = ["rna", "atac"],
        value_hint = clap::ValueHint::FilePath,
        help = "Count files in any order: RNA, ATAC, or both in one file, paired by name",
        long_help = "Count files (zarr/h5) in any order, in place of --rna and --atac.\n\
                     Each is told RNA, ATAC, or both (genes and peaks as rows of one file, a 10x multiome matrix say) by its rows,\n\
                     a peak being named chr:start-end.\n\
                     A file of both is a sample by itself;\n\
                     RNA and ATAC files are paired by the words of their names (s1_gex.h5 with s1_atac.h5),\n\
                     else in the order given."
    )]
    #[serde(skip)]
    pub data: Vec<Box<str>>,

    #[arg(
        long,
        num_args = 1..,
        requires = "atac",
        value_hint = clap::ValueHint::FilePath,
        help = "RNA gene counts (zarr/h5), one file per sample",
        long_help = "RNA gene counts (zarr/h5), one file per sample.\n\
                     With several samples, each sample's cells are {barcode}@{sample},\n\
                     the sample named after its files, and each sample is a batch.\n\
                     A file of genes and peaks together can be given as both --rna and --atac."
    )]
    #[serde(skip)]
    pub rna: Vec<Box<str>>,

    #[arg(
        long,
        num_args = 1..,
        requires = "rna",
        value_hint = clap::ValueHint::FilePath,
        help = "ATAC peak counts (zarr/h5) for the same barcodes, one file per sample in --rna's order"
    )]
    #[serde(skip)]
    pub atac: Vec<Box<str>>,

    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "Batch labels, one per cell (default: each sample a batch)"
    )]
    pub batch: Option<Box<str>>,

    /// Per-cell covariates scored on the RNA rows (shared with senna and
    /// pinto).
    #[command(flatten)]
    pub covariate: genomic_data::covariate::CovariateArgs,

    /// Shared cell QC, driven by the RNA counts (on by default; `--no-qc` to
    /// disable).
    #[command(flatten)]
    pub qc: data_beans::qc_lib::QcArgs,

    /* Gene positions (one required) */
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "Gene TSS table: gene, chr, tss, with a header"
    )]
    pub gene_coords: Option<Box<str>>,

    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "GFF/GTF annotation for gene TSS"
    )]
    pub gff_file: Option<Box<str>>,
}

impl PairedInputArgs {
    /// The samples: `--data` told apart and paired by reading the files'
    /// rows, or `--rna` and `--atac` paired by position.
    pub fn samples(&self) -> anyhow::Result<Vec<Sample>> {
        samples_of(&self.data, &self.rna, &self.atac)
    }

    /// Refuse `--rna` and `--atac` that do not pair, reading no file (the
    /// check before a run; `--data` is sorted out when it starts).
    pub fn check_pairs(&self) -> anyhow::Result<()> {
        if self.data.is_empty() {
            pair(&self.rna, &self.atac)?;
        }
        Ok(())
    }

    /// Each of `genes`' TSS, from `--gene-coords` or `--gff-file`.
    pub fn positions(&self, genes: &[Box<str>]) -> anyhow::Result<Vec<Option<GeneTss>>> {
        load_positions(self.gene_coords.as_deref(), self.gff_file.as_deref(), genes)
    }

    /// The QC report, when QC runs and one is asked for.
    #[must_use]
    pub fn qc_report(&self) -> Option<std::path::PathBuf> {
        self.qc.to_config()?;
        self.qc.qc_report.as_deref().map(Into::into)
    }

    /// `flags` (a run's flags as JSON) without where QC's reports go, which
    /// is not which cells are kept.
    pub fn without_reports(flags: &mut serde_json::Value) {
        if let Some(qc) = flags["qc"].as_object_mut() {
            qc.remove("qc_report");
            qc.remove("qc_histogram");
        }
    }

    /// The flags that name an input file beside the counts. A split run's
    /// jobs can each have their own copy, so `peak-to-gene join` compares
    /// what is in it, not where it is: the hash of a run's inputs
    /// (`peak_to_gene::run`'s `hash_of_inputs`) must cover every one here.
    const FILES: [&str; 4] = ["gene_coords", "gff_file", "batch", "covariate_genes"];

    /// `flags` (a run's flags as JSON) without those that name an input
    /// file, at any depth.
    #[must_use]
    pub fn without_files(flags: &serde_json::Value) -> serde_json::Value {
        match flags {
            serde_json::Value::Object(of) => of
                .iter()
                .filter(|(k, _)| !Self::FILES.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), Self::without_files(v)))
                .collect(),
            _ => flags.clone(),
        }
    }
}

/// `--cis-window`'s default, in bp.
pub const CIS_WINDOW: i64 = 500_000;

/// `--max-cis`' default.
pub const MAX_CIS: usize = 200;

/// Which peaks are each gene's cis candidates in the embedding.
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct CisWindowArgs {
    #[arg(
        long,
        default_value_t = CIS_WINDOW,
        help = "Max peak-midpoint distance (bp) to a gene's TSS"
    )]
    pub cis_window: i64,

    #[arg(
        long,
        default_value_t = MAX_CIS,
        help = "Max candidate peaks per gene, nearest first"
    )]
    pub max_cis: usize,
}
