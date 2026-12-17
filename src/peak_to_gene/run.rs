//! `peak-to-gene <method>`: what every method shares, and the dispatch.
//!
//! Every method reads the same inputs ([`Prepared`]): the cells that pass
//! QC and each placed gene's cis pairs (in `--region`), taken chromosome by
//! chromosome in blocks of consecutive genes, so memory is bounded by a
//! block and a run can be one LD block, one chromosome, or the genome. The
//! methods that adjust for confounders (natto, and ols with `--adjust`)
//! build them per chromosome: their expression PCs, accessibility LSI and covariate
//! module scores leave the chromosome out.

use super::cell_counts::CellCounts;
use super::job_array::{begin, run_join, Job, JoinArgs};
use super::loco_confounders::{with_columns, ConfounderBase, LocoPanel};
use super::natto::{run_natto, NattoArgs};
use super::pair_scores::{run_scored, CorrBgArgs, OlsArgs};
use super::peak_exposures::{has_two_arms, SparseCounts};
use crate::cell_covariates::{rna_rows, score_rna_rows};
use crate::cell_qc::qc_passing_cells;
use crate::cis_candidates::{build_cis_pairs, AbcKernel, CisPairs};
use crate::paired_counts::{load_paired_counts, FeatureRows};
use crate::paired_inputs::{PairedInputArgs, CIS_WINDOW};
use crate::paired_samples::{same_rows, Side};
use crate::prelude::*;
use crate::run_record::{run_record, write_run_record};
use data_beans::bipartite_graph_embedding_input::BipartiteEmbeddingCells;
use data_beans::qc_lib::QcArgs;
use genomic_data::coordinates::{
    chr_stripped, parse_peak_coordinates, parse_region, GeneTss, PeakCoord,
};
use genomic_data::covariate::{CovariateArgs, Scored};
use legume_numeric::matrix::covariate::ScoreKind;
use nalgebra::DMatrix;
use rustc_hash::FxHasher;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

/// The methods, each a subcommand of `peak-to-gene`.
#[derive(clap::Subcommand, Debug)]
pub enum PeakToGeneMethod {
    /// Causal links: fine-map each gene's cis peaks on cells (NATTO)
    #[command(
        long_about = "Causal cis links: fine-map each gene's cis peaks on cells.\n\
                      \n\
                      Each cis peak's accessibility is a treatment of its gene's expression.\n\
                      Its effect is an overlap-weighted contrast at each of its break points (cells weighted by e(1 - e), e the propensity),\n\
                      from cross-fitted propensities and expected outcomes on the confounders (a natural spline basis of each in the latter):\n\
                      each cell's RNA and ATAC depth, batch, covariate shares (mito, ribo) and module scores, expression PCs and accessibility LSI;\n\
                      module scores, PCs and LSI over the other chromosomes' genes and peaks only (never the embedding).\n\
                      Peaks are selected one effect at a time,\n\
                      each round weighing them by Wakefield's ABF beside a weight for no effect (--null-weight),\n\
                      each effect's lead peak entering the other peaks' propensities and expected outcomes,\n\
                      until no peak passes the cutoff by its permutation test; each effect gets a credible set and each peak a PIP.\n\
                      \n\
                      Each cell that passes QC is a unit: within a cell state,\n\
                      a peak's accessibility varies from cell to cell,\n\
                      and that is what tells a causal peak from its neighbours.\n\
                      A peak's break points are its counts 1, 2, ... (--break-points; default 1: open or not).\n\
                      Genes are taken in blocks of --block-genes consecutive genes;\n\
                      each peak's first propensities are fitted once per block and shared by the block's genes in cis of it.\n\
                      \n\
                      {out}.causal_links.parquet has gene, peak, distance, theta, se (under no effect), z,\n\
                      z_test and pvalue (the permutation test's: judge a pair by these, not by z), pip,\n\
                      effect (the credible set holding the peak, its largest alpha's when several do, -1 for none)\n\
                      and, for a peak in a credible set with PIP >= 0.1, a check on the propensity:\n\
                      the same overlap-weighted effect from an expected outcome per arm (arm_theta, arm_se);\n\
                      causal_effects, causal_break_points and causal_genes hold the credible sets, break points and genes,\n\
                      and {out}.causal.run.json the samples and flags.\n\
                      \n\
                      Example:\n\
                      \x20 chickpea p2g natto --rna s.rna.zarr --atac s.atac.zarr \\\n\
                      \x20     --gene-coords s.gene_coords.tsv.gz -o out/p2g"
    )]
    Natto(Box<NattoArgs>),
    /// SCARlink's gene model over the cis peaks: non-negative Poisson regression
    #[command(
        long_about = "SCARlink's gene model (Mitra et al., Nat Genet 2024) over each gene's cis peaks:\n\
        a Poisson regression of its counts per 10^4 on the peaks' accessibility,\n\
        non-negative under an L2 penalty chosen by 5-fold Spearman correlation,\n\
        a quarter of the cells held out. Each pair's score is its mean absolute Shapley value;\n\
        the gene's fit, its held-out Spearman. Writes {out}.scarlink_links.parquet."
    )]
    Scarlink(Box<PeakToGeneArgs>),
    /// SnapATAC's logistic regression of each binarized peak on expression
    #[command(
        long_about = "SnapATAC's peak-gene model (Fang et al., Nat Commun 2021; predictGenePeakPair):\n\
        each cis peak binarized as makeBinary does (counts above the 99.9th percentile of every peak's nonzero counts set to 0, the rest to 1),\n\
        then a logistic regression of it on the gene's expression over the cells (--expression; log1p per 10^4 by default, as SnapATAC's).\n\
        Each pair's score is the coefficient of expression and z its Wald z;\n\
        SnapATAC counts only a positive z as a link.\n\
        Writes {out}.snapatac_links.parquet."
    )]
    Snapatac(Box<PeakToGeneArgs>),
    /// Least squares of expression on each peak (--adjust: and the confounders)
    #[command(
        long_about = "Least squares of each gene's expression on each cis peak open or not, with an intercept;\n\
        its Wald z. With --adjust, also on the same confounders as natto.\n\
        Writes {out}.ols_links.parquet."
    )]
    Ols(Box<OlsArgs>),
    /// Pearson correlation of expression and accessibility over cells
    #[command(
        long_about = "Pearson correlation over the cells of each gene's expression (--expression; log1p per 10^4 by default) with each cis peak's counts;\n\
        Fisher's z. Writes {out}.corr_links.parquet."
    )]
    Corr(Box<PeakToGeneArgs>),
    /// Correlation against matched background peaks, as Signac's LinkPeaks
    #[command(
        long_about = "Each pair's correlation set against background peaks on other chromosomes, as Signac's LinkPeaks:\n\
        z = (r - mean) / sd over --background-peaks (200) peaks drawn for the pair, weighted as Signac matches them on total count and width\n\
        (Signac also matches GC content; there is no sequence here).\n\
        Only peaks and genes nonzero in more than --min-cells cells are tested,\n\
        and a gene only with at least two such peaks.\n\
        Writes {out}.corr_bg_links.parquet."
    )]
    CorrBg(Box<CorrBgArgs>),
    /// The ABC contact share of each pair: distance alone, no data
    #[command(
        long_about = "Each pair's ABC contact share among its gene's cis candidates:\n\
        the ABC model's power law (max(d, 5 kb) + 1)^-1.024, flat below 5 kb.\n\
        Distance alone, no counts beyond telling which peaks are open (a peak open in no cell is not scored, so a gene's shares may sum below 1).\n\
        Writes {out}.abc_links.parquet."
    )]
    Abc(Box<PeakToGeneArgs>),
    /// Join the jobs of a split run (--job K/N) into the whole run's tables
    #[command(
        long_about = "Join the jobs of a run split by --job K/N, every method's at the prefix, into the tables\n\
        and the record one whole run would have written.\n\
        Refused while a job has not finished (which ones is said, as Slurm's --array takes them),\n\
        or when the jobs were split or set differently."
    )]
    Join(JoinArgs),
}

/// Run the method `method` names.
pub fn run_peak_to_gene(method: &PeakToGeneMethod) -> anyhow::Result<()> {
    use super::pair_scores::ScoredMethod as M;
    match method {
        PeakToGeneMethod::Natto(a) => run_natto(a),
        PeakToGeneMethod::Scarlink(a) => run_scored(M::Scarlink, &**a),
        PeakToGeneMethod::Snapatac(a) => run_scored(M::SnapAtac, &**a),
        PeakToGeneMethod::Ols(a) => run_scored(M::Ols, &**a),
        PeakToGeneMethod::Corr(a) => run_scored(M::Corr, &**a),
        PeakToGeneMethod::CorrBg(a) => run_scored(M::CorrBg, &**a),
        PeakToGeneMethod::Abc(a) => run_scored(M::Abc, &**a),
        PeakToGeneMethod::Join(a) => run_join(a),
    }
}

/// `--block-genes`' default.
pub const BLOCK_GENES: usize = 50;

/// `--min-arm-cells`' default.
pub const MIN_ARM_CELLS: usize = 50;

/// The scale a gene's expression is taken on, the same for every method
/// (scarlink, whose Poisson model reads counts per 10^4, aside).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Expression {
    /// `log1p` of counts per 10^4 of the cell's RNA counts.
    LogCp10k,
    /// Raw counts divided by their standard deviation over the cells.
    ScaledCounts,
    /// Raw counts.
    Counts,
}

impl Expression {
    /// Gene `gene`'s expression in every kept cell, on this scale.
    #[must_use]
    pub fn of(self, counts: &CellCounts, gene: &SparseCounts) -> Vec<f64> {
        match self {
            Self::LogCp10k => counts.expression(gene),
            Self::ScaledCounts => scaled_by_sd(gene.dense()),
            Self::Counts => gene.dense(),
        }
    }
}

/// `y` divided by its (population) standard deviation; as is when that is
/// 0.
fn scaled_by_sd(mut y: Vec<f64>) -> Vec<f64> {
    let n = y.len().max(1) as f64;
    let mean = y.iter().sum::<f64>() / n;
    let sd = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    if sd > 0.0 {
        y.iter_mut().for_each(|v| *v /= sd);
    }
    y
}

/// What every method shares (also `chickpea link`'s): the cis pairs it
/// scores, those in the window that pass the one rule, and the scale of
/// expression.
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct SharedArgs {
    #[arg(
        long,
        default_value_t = CIS_WINDOW,
        help = "Max peak-midpoint distance (bp) to a gene's TSS: every peak within it is a cis candidate"
    )]
    pub cis_window: i64,

    #[arg(
        long,
        default_value_t = MIN_ARM_CELLS,
        help = "Score a pair only when its peak is open in at least this many cells and closed in as many",
        long_help = "Score a pair only when its peak is open in at least this many cells and closed in as many,\n\
                     counted over the cells that pass QC.\n\
                     natto asks the same of each of its break points: as many cells at or above it as below it.\n\
                     Every method obeys it, so all score the same pairs.\n\
                     A gene zero in every cell has no pairs."
    )]
    pub min_arm_cells: usize,

    #[arg(
        long,
        value_enum,
        default_value_t = Expression::LogCp10k,
        help = "Scale of a gene's expression, for every method but scarlink and abc: log-cp10k, scaled-counts or counts",
        long_help = "Scale of a gene's expression, the same for every method:\n\
                     log-cp10k, log1p of its counts per 10^4 of the cell's RNA counts (default);\n\
                     scaled-counts, its raw counts divided by their standard deviation over the cells;\n\
                     counts, its raw counts.\n\
                     With counts, the cell's RNA depth is left to the confounders (natto; ols with --adjust).\n\
                     A method that does not adjust (corr, corr-bg, snapatac, ols without --adjust) is then confounded by depth.\n\
                     scarlink reads counts per 10^4 (its Poisson model needs them) and abc reads no expression:\n\
                     neither takes this flag."
    )]
    pub expression: Expression,
}

/// The flags every method takes.
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct PeakToGeneArgs {
    /// The data. Covariate shares (mito, ribo) are of each cell's whole
    /// expression; module scores (cycle, stress, ...) of each chromosome's
    /// genes leave its own genes out. Cells that fail QC are left out.
    #[command(flatten)]
    #[serde(flatten)]
    pub inputs: PairedInputArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub shared: SharedArgs,

    #[arg(
        long,
        help = "Only the genes whose TSS lie here: chr or chr:start-end",
        long_help = "Only the genes whose TSS lie in this region:\n\
                     a chromosome (chr1) or an interval (chr1:1000000-5000000), such as one LD block.\n\
                     Their cis peaks may lie outside it."
    )]
    pub region: Option<Box<str>>,

    #[arg(
        long,
        value_name = "K/N",
        help = "Only job K of the N the run is split into, for a job array; join them with peak-to-gene join",
        long_help = "Only job K (from 1) of the N the run is split into:\n\
                     consecutive genes, about as many cis pairs in each job.\n\
                     Give every job the same flags and -o; each writes its own tables, {out}.job{K}of{N}.*,\n\
                     and needs no other, so they run at once on any machines.\n\
                     When all are done, chickpea peak-to-gene join -o {out} writes the whole run's tables.\n\
                     In a Slurm array of 50 (#SBATCH --array=1-50): --job $SLURM_ARRAY_TASK_ID/50.\n\
                     Write N out: $SLURM_ARRAY_TASK_COUNT is smaller when only some tasks are submitted again."
    )]
    #[serde(skip)]
    pub job: Option<Job>,

    #[arg(
        long,
        default_value_t = BLOCK_GENES,
        help = "Consecutive genes read together, sharing their cis peaks"
    )]
    pub block_genes: usize,

    #[arg(long, default_value_t = 42, help = "Random seed")]
    pub seed: u64,

    #[arg(long, short, help = "Output prefix")]
    #[serde(skip)]
    pub out: Box<str>,
}

impl PeakToGeneArgs {
    /// The prefix its tables are written at: `out`, or its job's at it.
    #[must_use]
    pub fn prefix(&self) -> Box<str> {
        match self.job {
            Some(job) => job.prefix(&self.out).into(),
            None => self.out.clone(),
        }
    }

    /// Its cell QC; of the jobs of one run, the first alone writes the
    /// report, the same from each.
    fn qc(&self) -> QcArgs {
        let mut qc = self.inputs.qc.clone();
        if !self.job.is_none_or(Job::is_first) {
            qc.qc_report = None;
        }
        qc
    }

    /// The QC report it writes, if any.
    #[must_use]
    pub fn qc_report(&self) -> Option<std::path::PathBuf> {
        self.inputs
            .qc_report()
            .filter(|_| self.job.is_none_or(Job::is_first))
    }
}

/// The flags a run's record keeps of `args` (a method's whole arguments):
/// not its files, its out or its job.
pub(super) fn record_flags(args: &(impl serde::Serialize + ?Sized)) -> serde_json::Value {
    let mut v = serde_json::to_value(args).expect("plain fields");
    PairedInputArgs::without_reports(&mut v);
    v
}

/// The confounders `W` of the methods that adjust for them (natto, and
/// ols with `--adjust`).
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct ConfounderArgs {
    #[arg(
        long,
        default_value_t = 10,
        help = "Expression PCs among the confounders, over the other chromosomes' genes"
    )]
    pub num_pcs: usize,

    #[arg(
        long,
        default_value_t = 100,
        help = "Most variable genes per chromosome the expression PCs are taken over"
    )]
    pub pc_genes_per_chr: usize,

    #[arg(
        long,
        default_value_t = 10,
        help = "Accessibility LSI components among the confounders, over the other chromosomes' peaks"
    )]
    pub num_lsi: usize,

    #[arg(
        long,
        default_value_t = 200,
        help = "Peaks per chromosome open in the most cells the LSI is taken over"
    )]
    pub lsi_peaks_per_chr: usize,
}

/// The genes a run takes: those whose TSS lie in a chromosome or an
/// interval of one.
struct Region {
    chr: Box<str>,
    span: Option<(i64, i64)>,
}

impl Region {
    fn parse(s: &str) -> anyhow::Result<Self> {
        if s.contains(':') {
            let r = parse_region(s)
                .ok_or_else(|| anyhow::anyhow!("--region {s}: not chr or chr:start-end"))?;
            Ok(Self {
                chr: r.chr,
                span: Some((r.start, r.end)),
            })
        } else {
            Ok(Self {
                chr: chr_stripped(s).into(),
                span: None,
            })
        }
    }

    fn contains(&self, pos: &GeneTss) -> bool {
        chr_stripped(&pos.chr) == &*self.chr
            && self.span.is_none_or(|(lo, hi)| (lo..hi).contains(&pos.tss))
    }
}

/// What every method reads, made once per run.
pub(super) struct Prepared<'a> {
    pub genes: &'a [Box<str>],
    pub peaks: &'a [Box<str>],
    pub positions: &'a [Option<GeneTss>],
    pub coords: &'a [Option<PeakCoord>],
    pub counts: &'a CellCounts<'a>,
    pub gene_rows: &'a [Option<usize>],
    pub peak_rows: &'a [Option<usize>],
    pub pairs: &'a CisPairs,
    /// The genes to take, by chromosome (`chr` dropped), in TSS order.
    pub by_chr: BTreeMap<&'a str, Vec<usize>>,
    data: &'a SparseIoVec,
    /// The confounders, when the method adjusts for them.
    confounders: Option<(ConfounderBase, Option<CovariateArgs>)>,
}

impl Prepared<'_> {
    /// The confounders of the genes on `chr`, and their names: the base,
    /// then the covariate module scores without `chr`'s own genes. None
    /// when the run was prepared without them.
    pub fn confounders_of(&self, chr: &str) -> Option<(DMatrix<f64>, Vec<Box<str>>)> {
        let (base, modules) = self.confounders.as_ref()?;
        let (mut w, mut names) = base.for_chromosome(chr);
        if let Some(modules) = modules {
            let own_rows: Vec<usize> = self
                .gene_rows
                .iter()
                .zip(self.positions)
                .filter(|(_, p)| p.as_ref().is_some_and(|p| chr_stripped(&p.chr) == chr))
                .filter_map(|(r, _)| *r)
                .collect();
            for (scores, labels) in loco_modules(self.data, self.counts, modules, &own_rows, chr) {
                w = with_columns(w, &scores);
                names.extend(labels);
            }
        }
        Some((w, names))
    }

    /// Gene `g`'s cis pairs: each its peak (an index into the run's peaks)
    /// and its pair (an index into [`Self::pairs`]).
    pub fn cis_of(&self, g: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pairs.gene(g).map(|k| (self.pairs.peak[k] as usize, k))
    }

    /// The cis peaks of the consecutive genes `block` that `keep` keeps,
    /// ascending, each read once, sparse.
    pub fn block_peaks(
        &self,
        block: &[usize],
        keep: impl Fn(usize) -> bool,
    ) -> anyhow::Result<(Vec<usize>, Vec<SparseCounts>)> {
        let mut peaks: Vec<usize> = block
            .iter()
            .flat_map(|&g| self.cis_of(g))
            .map(|(p, _)| p)
            .filter(|&p| self.peak_rows[p].is_some() && keep(p))
            .collect();
        peaks.sort_unstable();
        peaks.dedup();
        let rows: Vec<usize> = peaks
            .iter()
            .map(|&p| self.peak_rows[p].expect("kept"))
            .collect();
        let counts = self.counts.rows(&rows)?;
        Ok((peaks, counts))
    }

    /// The expression counts of the genes `block`, sparse (each gene's
    /// dense `log1p` per 10^4 is [`CellCounts::expression`] of it).
    pub fn block_gene_counts(&self, block: &[usize]) -> anyhow::Result<Vec<SparseCounts>> {
        let rows: Vec<usize> = block
            .iter()
            .map(|&g| self.gene_rows[g].expect("a loaded gene"))
            .collect();
        self.counts.rows(&rows)
    }

    /// Each gene's chromosome, as its position has it ("" unplaced).
    pub fn gene_chr(&self) -> Vec<Box<str>> {
        self.positions
            .iter()
            .map(|p| p.as_ref().map_or("".into(), |p| p.chr.clone()))
            .collect()
    }
}

/// The pairs every method scores, of `all`: the gene is loaded and not the
/// same in every cell (in practice: not zero in all), and the peak is
/// loaded, open in at least `min_arm_cells` cells and closed in as many.
/// The ABC shares are renormalised over the pairs kept. An error when no
/// pair is kept.
fn testable_pairs(
    all: &CisPairs,
    counts: &CellCounts,
    (gene_rows, peak_rows): (&[Option<usize>], &[Option<usize>]),
    min_arm_cells: usize,
) -> anyhow::Result<CisPairs> {
    let n = counts.len();
    let expressed = |g: usize| gene_rows[g].is_some_and(|r| counts.open_cells(r) > 0.0);
    let two_armed = |p: usize| {
        peak_rows[p].is_some_and(|r| has_two_arms(counts.open_cells(r) as usize, n, min_arm_cells))
    };
    let keep: Vec<u32> = (0..all.n_genes())
        .filter(|&g| expressed(g))
        .flat_map(|g| all.gene(g))
        .filter(|&k| two_armed(all.peak[k] as usize))
        .map(|k| k as u32)
        .collect();
    let kept = all.keep_indices(&keep);
    anyhow::ensure!(
        kept.n_pairs() > 0,
        "no cis pair has a peak open in at least {min_arm_cells} of the {} cells and closed in as many \
         (--min-arm-cells)",
        counts.len()
    );
    info!(
        "Cis pairs: {} of {} have a peak open in at least {min_arm_cells} cells and closed in as many, \
         and a gene not zero in every cell",
        kept.n_pairs(),
        all.n_pairs()
    );
    Ok(kept)
}

/// Read what every method reads, as `args` say, then run `method` on it:
/// on at least `min_cells` cells that pass QC, with the confounders when
/// `confounders` are given. The run's record, of its `flags` at the prefix
/// `record`, is written last.
pub(super) fn with_prepared<T>(
    args: &PeakToGeneArgs,
    confounders: Option<&ConfounderArgs>,
    min_cells: usize,
    (record, flags): (&str, serde_json::Value),
    method: impl FnOnce(&Prepared) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    anyhow::ensure!(args.block_genes >= 1, "--block-genes must be at least 1");
    anyhow::ensure!(
        args.shared.min_arm_cells >= 1,
        "--min-arm-cells must be at least 1"
    );
    mkdir_parent(&args.out)?;
    let region = args.region.as_deref().map(Region::parse).transpose()?;
    begin(args.job, &run_record(record))?;
    let samples = args.inputs.samples()?;
    let genes = same_rows(&samples, Side::Rna)?;
    let peaks = same_rows(&samples, Side::Atac)?;
    let positions = args.inputs.positions(&genes)?;
    let passing = qc_passing_cells(&samples, &args.qc())?;

    let cells = load_paired_counts(&samples, &genes, &peaks, args.inputs.batch.as_deref())?;
    let rows = FeatureRows::new(&cells.feature_names)?;
    let data = cells.count_backend();
    let keep: Vec<bool> = cells
        .barcodes
        .iter()
        .map(|b| passing.as_ref().is_none_or(|k| k.contains(b)))
        .collect();
    let n_kept = keep.iter().filter(|&&k| k).count();
    info!("Cells: {n_kept} of {} pass QC", keep.len());
    anyhow::ensure!(
        n_kept >= min_cells,
        "{n_kept} cells: too few (at least {min_cells})"
    );

    let mut is_rna = vec![false; data.num_rows()];
    rna_rows(&cells.feature_names)
        .into_iter()
        .for_each(|r| is_rna[r] = true);
    let counts = CellCounts::new(data, &keep, &is_rna)?;
    let inputs = hash_of_inputs(
        args.inputs.covariate.covariate_genes.as_deref(),
        [&genes, &peaks],
        &positions,
        (&cells, &keep),
        &counts,
    )?;
    let gene_rows = rows.of(Side::Rna, &genes);
    let peak_rows = rows.of(Side::Atac, &peaks);
    let coords = parse_peak_coordinates(&peaks);
    let pairs = testable_pairs(
        &build_cis_pairs(
            &positions,
            &coords,
            &AbcKernel::abc_model(args.shared.cis_window, usize::MAX),
        ),
        &counts,
        (&gene_rows, &peak_rows),
        args.shared.min_arm_cells,
    )?;
    let confounders = match confounders {
        Some(conf) => {
            let scored = score_rna_rows(data, &args.inputs.covariate, &[])?;
            let modules = scored
                .as_ref()
                .and_then(|s| module_args(&args.inputs.covariate, s));
            let base = confounder_base(
                (conf, args.seed),
                &cells,
                &counts,
                (&gene_rows, &peak_rows),
                (&positions, &coords),
                scored.as_ref(),
            )?;
            Some((base, modules))
        }
        None => None,
    };

    let mut by_chr: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (g, pos) in positions.iter().enumerate() {
        if let (Some(pos), Some(_)) = (pos, gene_rows[g]) {
            if !pairs.gene(g).is_empty() && region.as_ref().is_none_or(|r| r.contains(pos)) {
                by_chr.entry(chr_stripped(&pos.chr)).or_default().push(g);
            }
        }
    }
    for v in by_chr.values_mut() {
        v.sort_by_key(|&g| positions[g].as_ref().map(|p| p.tss));
    }
    if let Some(job) = args.job {
        take_share(&mut by_chr, job, |g| pairs.gene(g).len());
    }
    info!(
        "Genes with cis peaks: {} on {} chromosomes, in blocks of {}",
        by_chr.values().map(Vec::len).sum::<usize>(),
        by_chr.len(),
        args.block_genes
    );
    let done = method(&Prepared {
        genes: &genes,
        peaks: &peaks,
        positions: &positions,
        coords: &coords,
        counts: &counts,
        gene_rows: &gene_rows,
        peak_rows: &peak_rows,
        pairs: &pairs,
        by_chr,
        data,
        confounders,
    })?;
    write_run_record(record, &samples, None, Some(&inputs), flags)?;
    Ok(done)
}

/// A hash of the data a run read, wherever its files were: the genes, their
/// positions and the peaks, every cell with its batch, whether it is kept
/// and its `counts`, and the text of `--covariate-genes`.
fn hash_of_inputs(
    covariate_genes: Option<&str>,
    names: [&[Box<str>]; 2],
    positions: &[Option<GeneTss>],
    (cells, keep): (&BipartiteEmbeddingCells, &[bool]),
    counts: &CellCounts,
) -> anyhow::Result<String> {
    let mut h = FxHasher::default();
    names.hash(&mut h);
    for pos in positions {
        pos.as_ref().map(|p| (&p.chr, p.tss)).hash(&mut h);
    }
    (&cells.barcodes, &cells.batch_membership, keep).hash(&mut h);
    counts.hash().hash(&mut h);
    if let Some(file) = covariate_genes {
        let text = std::fs::read(file).map_err(|e| anyhow::anyhow!("reading {file}: {e}"))?;
        text.hash(&mut h);
    }
    Ok(format!("{:016x}", h.finish()))
}

/// Keep `job`'s share of the genes in `by_chr`, by the `cost` of each.
fn take_share(by_chr: &mut BTreeMap<&str, Vec<usize>>, job: Job, cost: impl Fn(usize) -> usize) {
    let costs: Vec<usize> = by_chr.values().flatten().map(|&g| cost(g)).collect();
    let share = job.share(&costs);
    info!("Job {job}: {} of {} genes", share.len(), costs.len());
    let mut i = 0..;
    by_chr.retain(|_, genes| {
        genes.retain(|_| i.next().is_some_and(|i| share.contains(&i)));
        !genes.is_empty()
    });
}

/// The covariates each chromosome scores again without its own genes, for
/// their module scores (shares, of the whole expression, are scored once):
/// `all` as it is, else `covariate` narrowed to `scored`'s covariates with
/// module scores; `None` when there are none.
fn module_args(covariate: &CovariateArgs, scored: &Scored) -> Option<CovariateArgs> {
    let has_modules = scored
        .functionals
        .iter()
        .any(|f| f.kind == ScoreKind::Module);
    // `all` as it is: one module that cannot be scored is passed over
    if covariate.covariates.iter().map(|w| w.trim()).eq(["all"]) {
        return has_modules.then(|| covariate.clone());
    }
    let mut names: Vec<Box<str>> = Vec::new();
    for (f, c) in scored.functionals.iter().zip(&scored.covariate_of) {
        if f.kind == ScoreKind::Module && !names.contains(c) {
            names.push(c.clone());
        }
    }
    (!names.is_empty()).then(|| CovariateArgs {
        covariates: names,
        ..covariate.clone()
    })
}

/// The kept cells' module scores of `modules` (from [`module_args`]) for
/// the genes on `chr`, its own genes (`own_rows`) left out, with their
/// names: scored together, or, when that fails, each covariate alone, so
/// one that cannot be scored without them is left out (said in the log)
/// and the others stay.
fn loco_modules(
    data: &SparseIoVec,
    counts: &CellCounts,
    modules: &CovariateArgs,
    own_rows: &[usize],
    chr: &str,
) -> Vec<(DMatrix<f64>, Vec<Box<str>>)> {
    let score = |args: &CovariateArgs| {
        score_rna_rows(data, args, own_rows)
            .map(|s| s.map(|s| covariate_columns(&s, counts, ScoreKind::Module)))
    };
    if let Ok(together) = score(modules) {
        return together.into_iter().collect();
    }
    modules
        .covariates
        .iter()
        .filter_map(|name| {
            let one = CovariateArgs {
                covariates: vec![name.clone()],
                ..modules.clone()
            };
            score(&one).unwrap_or_else(|e| {
                log::warn!("{chr}: covariate {name} not scored without its own genes ({e:#})");
                None
            })
        })
        .collect()
}

/// The kept cells' scores of `scored`'s covariates of `kind`, and their
/// names.
fn covariate_columns(
    scored: &Scored,
    counts: &CellCounts,
    kind: ScoreKind,
) -> (DMatrix<f64>, Vec<Box<str>>) {
    let (cols, names): (Vec<usize>, Vec<Box<str>>) = scored
        .functionals
        .iter()
        .enumerate()
        .filter(|(_, f)| f.kind == kind)
        .map(|(j, f)| (j, format!("covariate:{}", f.label).into()))
        .unzip();
    (
        counts.kept_rows(&scored.scores.select_columns(&cols)),
        names,
    )
}

/// The loaded `rows` (per feature, its row if loaded), with each one's
/// chromosome (`None` unplaced).
fn placed_rows<'a>(
    rows: &[Option<usize>],
    chr: impl Fn(usize) -> Option<&'a str>,
) -> Vec<(usize, Option<&'a str>)> {
    rows.iter()
        .enumerate()
        .filter_map(|(i, r)| Some(((*r)?, chr(i))))
        .collect()
}

/// The `per_chr` best of `rows` on each chromosome (unplaced rows as one),
/// by `best` (the `k` best of some rows, best first), and their
/// chromosomes.
fn best_per_chr<'a>(
    rows: &[(usize, Option<&'a str>)],
    per_chr: usize,
    best: impl Fn(&[usize], usize) -> Vec<usize>,
) -> (Vec<usize>, Vec<Option<&'a str>>) {
    let mut by_chr: BTreeMap<Option<&str>, Vec<usize>> = BTreeMap::new();
    for &(r, c) in rows {
        by_chr.entry(c.map(chr_stripped)).or_default().push(r);
    }
    by_chr
        .into_iter()
        .flat_map(|(c, rs)| best(&rs, per_chr).into_iter().map(move |r| (r, c)))
        .unzip()
}

/// The confounders every chromosome shares (log depths, batch, the
/// covariate shares), and the panels whose components leave each
/// chromosome out: expression PCs over the most variable genes of each
/// chromosome, and accessibility LSI over each one's peaks open in the
/// most cells. The covariate module scores, like the panels, leave each
/// chromosome's own genes out, so they are made per chromosome.
fn confounder_base(
    (conf, seed): (&ConfounderArgs, u64),
    cells: &BipartiteEmbeddingCells,
    counts: &CellCounts,
    (gene_rows, peak_rows): (&[Option<usize>], &[Option<usize>]),
    (positions, coords): (&[Option<GeneTss>], &[Option<PeakCoord>]),
    scored: Option<&Scored>,
) -> anyhow::Result<ConfounderBase> {
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut names: Vec<Box<str>> = Vec::new();
    let [rna_depth, atac_depth] = counts.log_depths();
    columns.extend([rna_depth, atac_depth]);
    names.extend(["log_rna_depth".into(), "log_atac_depth".into()]);
    // batch, the first batch the reference
    let n_batches = cells.batch_names.len();
    if n_batches > 1 {
        let onehot = counts.batch_indicators(&cells.batch_membership, n_batches);
        for (b, name) in cells.batch_names.iter().enumerate().skip(1) {
            columns.push(onehot.column(b).iter().copied().collect());
            names.push(format!("batch:{name}").into());
        }
    }
    if let Some(scored) = scored {
        let (shares, labels) = covariate_columns(scored, counts, ScoreKind::Share);
        columns.extend(shares.column_iter().map(|c| c.iter().copied().collect()));
        names.extend(labels);
    }
    let fixed = DMatrix::from_fn(counts.len(), columns.len(), |i, j| columns[j][i]);

    let gene_rows = placed_rows(gene_rows, |g| positions[g].as_ref().map(|p| &*p.chr));
    let (pc_rows, pc_chr) = best_per_chr(&gene_rows, conf.pc_genes_per_chr, |r, k| {
        counts.most_variable(r, k)
    });
    let pcs = LocoPanel::new(
        "pc",
        counts.sparse_expression(&pc_rows)?,
        &pc_chr,
        conf.num_pcs,
    )?;

    let peak_rows = placed_rows(peak_rows, |p| coords[p].as_ref().map(|c| &*c.chr));
    let (lsi_rows, lsi_chr) = best_per_chr(&peak_rows, conf.lsi_peaks_per_chr, |r, k| {
        counts.most_open(r, k)
    });
    let lsi = LocoPanel::new(
        "lsi",
        counts.sparse_tf_idf(&lsi_rows)?,
        &lsi_chr,
        conf.num_lsi,
    )?;
    info!(
        "Confounder panels: {} genes, {} peaks",
        pc_rows.len(),
        lsi_rows.len()
    );
    ConfounderBase::new(fixed, names, vec![pcs, lsi], seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_counts_have_unit_standard_deviation() {
        let y = scaled_by_sd(vec![0.0, 0.0, 2.0, 6.0]);
        let mean = y.iter().sum::<f64>() / 4.0;
        let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        assert!((var - 1.0).abs() < 1e-12, "{var}");
        assert_eq!(y[0], 0.0, "zeros stay zero");
        assert_eq!(scaled_by_sd(vec![3.0; 4]), [3.0; 4], "constant: as is");
    }

    #[test]
    fn each_chromosome_gives_its_own_best() {
        // rows 0-3 on chr1 (or 1), 4-5 on chr2, 6 unplaced; better is larger
        let rows = [
            (0, Some("chr1")),
            (1, Some("1")),
            (2, Some("chr1")),
            (3, Some("chr1")),
            (4, Some("chr2")),
            (5, Some("chr2")),
            (6, None),
        ];
        let best = |r: &[usize], k: usize| {
            let mut r = r.to_vec();
            r.sort_unstable_by(|a, b| b.cmp(a));
            r.truncate(k);
            r
        };
        let (picked, chr) = best_per_chr(&rows, 2, best);
        assert_eq!(picked, [6, 3, 2, 5, 4]);
        assert_eq!(chr, [None, Some("1"), Some("1"), Some("2"), Some("2")]);
    }
}
