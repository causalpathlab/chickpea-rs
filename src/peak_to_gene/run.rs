//! `peak-to-gene`: its arguments, and the run.
//!
//! Per chromosome, the confounders are built once (their expression PCs,
//! accessibility LSI and covariate module scores leave the chromosome
//! out). Its genes are taken in blocks of consecutive genes: a
//! block's genes and cis peaks are read sparse, each peak's round-1
//! propensities fitted once, and every gene fine-mapped
//! ([`super::fine_map_gene`]). Memory is bounded by a block, so a run can
//! be one LD block (`--region`), one chromosome, or the genome.

use super::causal_links::{self, write_tables, GeneFit, OUTPUT_STEMS, ROUNDS};
use super::cell_counts::CellCounts;
use super::loco_confounders::{with_columns, ConfounderBase, LocoPanel};
use super::peak_exposures::{Confounders, PeakExposures};
use super::selection_rounds::{fine_map_gene, FineMapParams, GeneInput};
use crate::cell_covariates::{rna_rows, score_rna_rows};
use crate::cell_qc::qc_passing_cells;
use crate::cis_candidates::{build_cis_pairs, AbcKernel, CisPairs};
use crate::common::*;
use crate::gene_positions::load_positions;
use crate::paired_counts::{load_paired_counts, FeatureRows};
use crate::paired_samples::{pair, same_rows, samples_of, Sample, Side};
use crate::run_record::{run_record, write_run_record};
use genomic_data::coordinates::{
    chr_stripped, parse_peak_coordinates, parse_region, GeneTss, PeakCoord,
};
use genomic_data::covariate::{CovariateArgs, Scored};
use legume_numeric::matrix::covariate::ScoreKind;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Args, Debug, serde::Serialize)]
#[command(group = clap::ArgGroup::new("positions")
    .required(true)
    .args(["gene_coords", "gff_file"]))]
#[command(group = clap::ArgGroup::new("counts")
    .required(true)
    .multiple(true)
    .args(["data", "rna"]))]
pub struct PeakToGeneArgs {
    /* Input */
    #[arg(
        long,
        num_args = 1..,
        conflicts_with_all = ["rna", "atac"],
        value_hint = clap::ValueHint::FilePath,
        help = "Count files in any order: RNA, ATAC, or both in one file, paired by name",
        long_help = "Count files (zarr/h5) in any order, in place of --rna and --atac.\n\
                     Each is told RNA, ATAC, or both (genes and peaks as rows of one\n\
                     file) by its rows, a peak being named chr:start-end. RNA and\n\
                     ATAC files are paired by the words of their names, else in the\n\
                     order given."
    )]
    #[serde(skip)]
    data: Vec<Box<str>>,

    #[arg(
        long,
        num_args = 1..,
        requires = "atac",
        value_hint = clap::ValueHint::FilePath,
        help = "RNA gene counts (zarr/h5), one file per sample"
    )]
    #[serde(skip)]
    rna: Vec<Box<str>>,

    #[arg(
        long,
        num_args = 1..,
        requires = "rna",
        value_hint = clap::ValueHint::FilePath,
        help = "ATAC peak counts (zarr/h5) for the same barcodes, one file per sample in --rna's order"
    )]
    #[serde(skip)]
    atac: Vec<Box<str>>,

    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "Batch labels, one per cell (default: each sample a batch)"
    )]
    batch: Option<Box<str>>,

    /// Per-cell covariate scores (shared with senna and pinto), among the
    /// confounders: shares (mito, ribo) of each cell's whole expression;
    /// module scores (cycle, stress, ...) of each chromosome's genes
    /// without its own genes.
    #[command(flatten)]
    covariate: CovariateArgs,

    /// Shared cell QC, driven by the RNA counts (on by default; `--no-qc`
    /// to disable). Failed cells are left out.
    #[command(flatten)]
    qc: data_beans::qc_lib::QcArgs,

    /* Gene positions (one required) */
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "Gene TSS table: gene, chr, tss, with a header"
    )]
    gene_coords: Option<Box<str>>,

    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        help = "GFF/GTF annotation for gene TSS"
    )]
    gff_file: Option<Box<str>>,

    /* Cis candidates */
    #[arg(
        long,
        default_value_t = 500_000,
        help = "Max peak-midpoint distance (bp) to a gene's TSS"
    )]
    cis_window: i64,

    #[arg(
        long,
        default_value_t = 200,
        help = "Max candidate peaks per gene, nearest first"
    )]
    max_cis: usize,

    /* Confounders */
    #[arg(
        long,
        default_value_t = 10,
        help = "Expression PCs among the confounders, over the other chromosomes' genes"
    )]
    num_pcs: usize,

    #[arg(
        long,
        default_value_t = 100,
        help = "Most variable genes per chromosome the expression PCs are taken over"
    )]
    pc_genes_per_chr: usize,

    #[arg(
        long,
        default_value_t = 10,
        help = "Accessibility LSI components among the confounders, over the other chromosomes' peaks"
    )]
    num_lsi: usize,

    #[arg(
        long,
        default_value_t = 200,
        help = "Peaks per chromosome open in the most cells the LSI is taken over"
    )]
    lsi_peaks_per_chr: usize,

    /* Fine-mapping */
    #[arg(
        long,
        default_value_t = 1,
        help = "Break points per peak: counts 1, 2, ..., this many",
        long_help = "Break points per peak: each cuts a cell's count D into a binary\n\
                     exposure D >= tau, at counts 1, 2, ..., this many (default 1:\n\
                     open or not). A break point with fewer than --min-arm cells on a\n\
                     side in some training fold is dropped."
    )]
    break_points: usize,

    #[arg(long, default_value_t = 10, help = "Most effects selected per gene")]
    max_effects: usize,

    #[arg(long, default_value_t = 5, help = "Cross-fitting folds")]
    num_folds: usize,

    #[arg(long, default_value_t = 0.95, help = "Credible-set level")]
    coverage: f64,

    #[arg(
        long,
        help = "Stopping cutoff on |z| [default: Bonferroni at 0.05 over the gene's peaks]"
    )]
    cutoff: Option<f64>,

    #[arg(
        long,
        default_value_t = 10,
        help = "Least cells on each side of a break point in every training fold"
    )]
    min_arm: usize,

    #[arg(
        long,
        default_value_t = 20.0,
        help = "Least effective cells (under the propensity weights) on each side of a break point"
    )]
    min_ess: f64,

    #[arg(
        long,
        default_value_t = 0.01,
        help = "Propensities clipped to [clip, 1 - clip]"
    )]
    clip: f64,

    #[arg(
        long,
        default_value_t = 0,
        help = "Backfitting sweeps after the forward rounds"
    )]
    backfit_sweeps: usize,

    #[arg(
        long,
        help = "Also write {out}.causal_rounds.parquet: every round's estimates"
    )]
    write_rounds: bool,

    /* Jobs */
    #[arg(
        long,
        help = "Fine-map only the genes whose TSS lie here: chr or chr:start-end",
        long_help = "Fine-map only the genes whose TSS lie in this region: a\n\
                     chromosome (chr1) or an interval (chr1:1000000-5000000), such\n\
                     as one LD block. Their cis peaks may lie outside it. Split a\n\
                     genome into jobs this way; each writes its own tables."
    )]
    region: Option<Box<str>>,

    #[arg(
        long,
        default_value_t = 50,
        help = "Consecutive genes fine-mapped together, sharing their cis peaks' propensities"
    )]
    block_genes: usize,

    #[arg(long, default_value_t = 42, help = "Random seed")]
    seed: u64,

    #[arg(long, short, help = "Output prefix for {out}.causal_*.parquet")]
    #[serde(skip)]
    out: Box<str>,
}

impl PeakToGeneArgs {
    /// The samples: `--data` told apart and paired by reading the files'
    /// rows, or `--rna` and `--atac` paired by position.
    pub fn samples(&self) -> anyhow::Result<Vec<Sample>> {
        samples_of(&self.data, &self.rna, &self.atac)
    }

    /// Refuse `--rna` and `--atac` that do not pair, reading no file.
    pub fn check_pairs(&self) -> anyhow::Result<()> {
        if self.data.is_empty() {
            pair(&self.rna, &self.atac)?;
        }
        Ok(())
    }

    /// Every file the run is sure to write: its tables, its record, the
    /// rounds when asked, and the QC report when QC runs and one is asked
    /// for.
    pub fn outputs(&self) -> Vec<std::path::PathBuf> {
        let mut made: Vec<std::path::PathBuf> = OUTPUT_STEMS
            .iter()
            .map(|s| causal_links::table(&self.out, s).into())
            .collect();
        if self.write_rounds {
            made.push(causal_links::table(&self.out, ROUNDS).into());
        }
        made.push(run_record(&causal_links::record_prefix(&self.out)).into());
        if self.qc.to_config().is_some() {
            made.extend(self.qc.qc_report.as_deref().map(Into::into));
        }
        made
    }

    /// The flags the run's record keeps (not its files or out).
    fn flags(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("plain fields");
        if let Some(qc) = v["qc"].as_object_mut() {
            qc.remove("qc_report");
            qc.remove("qc_histogram");
        }
        v
    }

    fn fine_map_params(&self) -> FineMapParams {
        FineMapParams {
            max_effects: self.max_effects,
            coverage: self.coverage,
            clip: self.clip,
            cutoff: self.cutoff,
            min_arm: self.min_arm,
            min_ess: self.min_ess,
            backfit_sweeps: self.backfit_sweeps,
            ..FineMapParams::default()
        }
    }
}

/// The genes a run fine-maps: those whose TSS lie in a chromosome or an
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

/// The run: fine-map the cis peaks of every placed gene (in `--region`) on
/// the cells that pass QC.
pub fn run_peak_to_gene(args: &PeakToGeneArgs) -> anyhow::Result<()> {
    anyhow::ensure!(args.block_genes >= 1, "--block-genes must be at least 1");
    anyhow::ensure!(args.break_points >= 1, "--break-points must be at least 1");
    mkdir_parent(&args.out)?;
    let region = args.region.as_deref().map(Region::parse).transpose()?;
    let samples = args.samples()?;
    let genes = same_rows(&samples, Side::Rna)?;
    let peaks = same_rows(&samples, Side::Atac)?;
    let positions = load_positions(
        args.gene_coords.as_deref(),
        args.gff_file.as_deref(),
        &genes,
    )?;
    let passing = qc_passing_cells(&samples, &args.qc)?;

    let cells = load_paired_counts(&samples, &genes, &peaks, args.batch.as_deref())?;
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
        n_kept >= 2 * args.num_folds,
        "{n_kept} cells for {} folds: too few",
        args.num_folds
    );

    let mut is_rna = vec![false; data.num_rows()];
    rna_rows(&cells.feature_names)
        .into_iter()
        .for_each(|r| is_rna[r] = true);
    let counts = CellCounts::new(data, &keep, &is_rna)?;
    let scored = score_rna_rows(data, &args.covariate, &[])?;
    let modules = scored
        .as_ref()
        .and_then(|s| module_args(&args.covariate, s));
    let gene_rows = rows.of(Side::Rna, &genes);
    let peak_rows = rows.of(Side::Atac, &peaks);
    let coords = parse_peak_coordinates(&peaks);
    let base = confounder_base(
        args,
        &cells,
        &counts,
        (&gene_rows, &peak_rows),
        (&positions, &coords),
        scored.as_ref(),
    )?;

    let pairs = build_cis_pairs(
        &positions,
        &coords,
        &AbcKernel {
            window: args.cis_window,
            max_per_gene: args.max_cis,
            ..AbcKernel::default()
        },
    );
    // The genes to fine-map, by chromosome (`chr` dropped), in TSS order.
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
    info!(
        "Genes with cis peaks: {} on {} chromosomes, in blocks of {}",
        by_chr.values().map(Vec::len).sum::<usize>(),
        by_chr.len(),
        args.block_genes
    );

    let ctx = BlockCtx {
        counts: &counts,
        pairs: &pairs,
        gene_rows: &gene_rows,
        peak_rows: &peak_rows,
        max_break_points: args.break_points,
        params: args.fine_map_params(),
        keep_rounds: args.write_rounds,
    };
    let mut fits = Vec::new();
    for (chr, chr_genes) in &by_chr {
        let (mut w, mut names) = base.for_chromosome(chr);
        if let Some(modules) = &modules {
            let own_rows: Vec<usize> = gene_rows
                .iter()
                .zip(&positions)
                .filter(|(_, p)| p.as_ref().is_some_and(|p| chr_stripped(&p.chr) == *chr))
                .filter_map(|(r, _)| *r)
                .collect();
            for (scores, labels) in loco_modules(data, &counts, modules, &own_rows, chr) {
                w = with_columns(w, &scores);
                names.extend(labels);
            }
        }
        info!(
            "{chr}: {} genes; confounders {}",
            chr_genes.len(),
            names.join(", ")
        );
        let confounders = Confounders::random_folds(&w, args.num_folds, args.seed)?;
        drop(w); // the folds' designs hold it
        let blocks = chr_genes.chunks(args.block_genes);
        let n_blocks = blocks.len();
        for (b, block) in blocks.enumerate() {
            fits.extend(ctx.fine_map_block(block, &confounders)?);
            log::debug!("{chr}: block {} of {n_blocks} done", b + 1);
        }
        let done = fits.iter().filter(|f| f.outcome.is_ok()).count();
        info!("{chr}: done ({done} genes fine-mapped so far)");
    }

    let chr: Vec<Box<str>> = positions
        .iter()
        .map(|p| p.as_ref().map_or("".into(), |p| p.chr.clone()))
        .collect();
    write_tables(&args.out, &genes, &chr, &peaks, &fits, args.write_rounds)?;
    let (mut n_ok, mut effects) = (0, 0);
    for fm in fits.iter().filter_map(|f| f.outcome.as_ref().ok()) {
        n_ok += 1;
        effects += fm.credible_sets.len();
    }
    info!(
        "Done: {n_ok} genes fine-mapped ({} skipped), {effects} effects → {}",
        fits.len() - n_ok,
        causal_links::table(&args.out, causal_links::LINKS)
    );
    write_run_record(
        &causal_links::record_prefix(&args.out),
        &samples,
        None,
        args.flags(),
    )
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
    args: &PeakToGeneArgs,
    cells: &data_beans::bipartite_graph_embedding_input::BipartiteEmbeddingCells,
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
    let (pc_rows, pc_chr) = best_per_chr(&gene_rows, args.pc_genes_per_chr, |r, k| {
        counts.most_variable(r, k)
    });
    let pcs = LocoPanel::new(
        "pc",
        counts.sparse_expression(&pc_rows)?,
        &pc_chr,
        args.num_pcs,
    )?;

    let peak_rows = placed_rows(peak_rows, |p| coords[p].as_ref().map(|c| &*c.chr));
    let (lsi_rows, lsi_chr) = best_per_chr(&peak_rows, args.lsi_peaks_per_chr, |r, k| {
        counts.most_open(r, k)
    });
    let lsi = LocoPanel::new(
        "lsi",
        counts.sparse_tf_idf(&lsi_rows)?,
        &lsi_chr,
        args.num_lsi,
    )?;
    info!(
        "Confounder panels: {} genes, {} peaks",
        pc_rows.len(),
        lsi_rows.len()
    );
    ConfounderBase::new(fixed, names, vec![pcs, lsi], args.seed)
}

/// What every block of genes reads.
struct BlockCtx<'a> {
    counts: &'a CellCounts<'a>,
    pairs: &'a CisPairs,
    gene_rows: &'a [Option<usize>],
    peak_rows: &'a [Option<usize>],
    max_break_points: usize,
    params: FineMapParams,
    keep_rounds: bool,
}

impl BlockCtx<'_> {
    /// Fine-map the consecutive genes `block` (indices into the run's
    /// genes). Their cis peaks are read once, sparse, and each peak's
    /// round-1 propensities are fitted once for every gene in the block.
    fn fine_map_block(
        &self,
        block: &[usize],
        confounders: &Confounders,
    ) -> anyhow::Result<Vec<GeneFit>> {
        let mut peaks: Vec<usize> = block
            .iter()
            .flat_map(|&g| self.pairs.gene(g))
            .map(|k| self.pairs.peak[k] as usize)
            .filter(|&p| self.peak_rows[p].is_some())
            .collect();
        peaks.sort_unstable();
        peaks.dedup();
        let p_rows: Vec<usize> = peaks
            .iter()
            .map(|&p| self.peak_rows[p].expect("kept"))
            .collect();
        // each peak with a usable break point, by its index in the run
        let made: rustc_hash::FxHashMap<usize, PeakExposures> = self
            .counts
            .rows(&p_rows)?
            .into_par_iter()
            .zip(&peaks)
            .map(|(c, &p)| {
                let taus = c.count_break_points(self.max_break_points);
                if taus.is_empty() {
                    return Ok(None);
                }
                let made = confounders.peak(c, taus, &self.params)?;
                Ok(made.usable.iter().any(|&u| u).then_some((p, made)))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        let g_rows: Vec<usize> = block
            .iter()
            .map(|&g| self.gene_rows[g].expect("a loaded gene"))
            .collect();
        let expr = self.counts.rows(&g_rows)?;
        Ok(block
            .par_iter()
            .zip(expr)
            .map(|(&g, c)| self.fine_map_one(g, &self.counts.expression(&c), &made, confounders))
            .collect())
    }

    /// Gene `g` with expression `y`, over its cis peaks among `made`.
    fn fine_map_one(
        &self,
        g: usize,
        y: &[f64],
        made: &rustc_hash::FxHashMap<usize, PeakExposures>,
        confounders: &Confounders,
    ) -> GeneFit {
        let (mut peaks, mut distance, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        for k in self.pairs.gene(g) {
            let p = self.pairs.peak[k] as usize;
            if let Some(m) = made.get(&p) {
                peaks.push(p);
                distance.push(self.pairs.dist[k]);
                inputs.push(m);
            }
        }
        let mut fit = GeneFit {
            gene: g,
            peaks,
            distance,
            break_points: inputs.iter().map(|m| m.break_points().to_vec()).collect(),
            n_rounds: 0,
            outcome: Err("no cis peak is open in enough cells".into()),
        };
        if inputs.is_empty() {
            return fit;
        }
        let input = GeneInput { y, peaks: &inputs };
        fit.outcome = match fine_map_gene(&input, confounders, &self.params) {
            Ok(mut fm) => {
                fit.n_rounds = fm.history.len();
                if !self.keep_rounds {
                    fm.history.drain(..fm.history.len() - 1);
                }
                Ok(fm)
            }
            Err(e) => Err(format!("{e:#}")),
        };
        fit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
