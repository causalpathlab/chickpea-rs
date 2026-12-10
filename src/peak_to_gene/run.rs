//! `peak-to-gene`: its arguments, and the run.
//!
//! Per chromosome, the confounders are built once (their expression PCs,
//! accessibility LSI and covariate module scores leave the chromosome
//! out). Its genes are taken in blocks of consecutive genes: a
//! block's genes and cis peaks are read sparse, each peak's round-1
//! propensities fitted once, and every gene fine-mapped
//! ([`super::fine_map_gene`]). Memory is bounded by a block, so a run can
//! be one LD block (`--region`), one chromosome, or the genome.

use super::baselines::{Baseline, BaselineSetup, GeneData, PeakFeatures, Scorers};
use super::causal_links::{self, write_tables, GeneFit, BASELINES, OUTPUT_STEMS, ROUNDS};
use super::cell_counts::CellCounts;
use super::loco_confounders::{with_columns, ConfounderBase, LocoPanel};
use super::peak_exposures::{Confounders, PeakExposures, SparseCounts};
use super::selection_rounds::{fine_map_gene, FineMapParams, GeneInput};
use crate::cell_covariates::{rna_rows, score_rna_rows};
use crate::cell_qc::qc_passing_cells;
use crate::cis_candidates::{build_cis_pairs, AbcKernel, CisPairs};
use crate::common::*;
use crate::paired_counts::{load_paired_counts, FeatureRows};
use crate::paired_inputs::{CisWindowArgs, PairedInputArgs};
use crate::paired_samples::{same_rows, Side};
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
pub struct PeakToGeneArgs {
    /// The data. Covariate shares (mito, ribo) are of each cell's whole
    /// expression; module scores (cycle, stress, ...) of each chromosome's
    /// genes leave its own genes out. Cells that fail QC are left out.
    #[command(flatten)]
    #[serde(flatten)]
    pub inputs: PairedInputArgs,

    /* Cis candidates */
    #[command(flatten)]
    #[serde(flatten)]
    pub cis: CisWindowArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub fine_map: FineMapArgs,

    #[arg(
        long,
        help = "Fine-map only the genes whose TSS lie here: chr or chr:start-end",
        long_help = "Fine-map only the genes whose TSS lie in this region: a\n\
                     chromosome (chr1) or an interval (chr1:1000000-5000000), such\n\
                     as one LD block. Their cis peaks may lie outside it. Split a\n\
                     genome into jobs this way; each writes its own tables."
    )]
    pub region: Option<Box<str>>,

    #[arg(long, default_value_t = 42, help = "Random seed")]
    pub seed: u64,

    #[arg(long, short, help = "Output prefix for {out}.causal_*.parquet")]
    #[serde(skip)]
    pub out: Box<str>,
}

/// peak-to-gene's own flags: its confounders, the fine-mapping and its jobs
/// (also `chickpea link`'s).
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct FineMapArgs {
    /* Confounders */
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
    pub break_points: usize,

    #[arg(long, default_value_t = 10, help = "Most effects selected per gene")]
    pub max_effects: usize,

    #[arg(long, default_value_t = 5, help = "Cross-fitting folds")]
    pub num_folds: usize,

    #[arg(long, default_value_t = 0.95, help = "Credible-set level")]
    pub coverage: f64,

    #[arg(
        long,
        help = "Stopping cutoff on |z| [default: Bonferroni at 0.05 over the gene's peaks]"
    )]
    pub cutoff: Option<f64>,

    #[arg(
        long,
        default_value_t = 10,
        help = "Least cells on each side of a break point in every training fold"
    )]
    pub min_arm: usize,

    #[arg(
        long,
        default_value_t = 20.0,
        help = "Least effective cells (under the propensity weights) on each side of a break point"
    )]
    pub min_ess: f64,

    #[arg(
        long,
        default_value_t = 0.01,
        help = "Propensities clipped to [clip, 1 - clip]"
    )]
    pub clip: f64,

    #[arg(
        long,
        default_value_t = 0,
        help = "Backfitting sweeps after the forward rounds"
    )]
    pub backfit_sweeps: usize,

    #[arg(
        long,
        help = "Also write {out}.causal_rounds.parquet: every round's estimates"
    )]
    pub write_rounds: bool,

    /* Baselines */
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        help = "Also score these on the same pairs: abc, corr, corr-bg, ols, scarlink",
        long_help = "Also score other methods on the same pairs and cells, into\n\
                     {out}.causal_baselines.parquet (comma-separated):\n\
                     abc       the ABC contact share (distance alone)\n\
                     corr      Pearson correlation of expression and accessibility\n\
                     corr-bg   that against matched background peaks (as Signac)\n\
                     ols       least squares on the open peak and the same confounders\n\
                     scarlink  SCARlink's non-negative Poisson model of the gene"
    )]
    pub baselines: Vec<Baseline>,

    #[arg(
        long,
        default_value_t = 200,
        help = "Background peaks each peak's corr-bg correlation is set against"
    )]
    pub background_peaks: usize,

    /* Jobs */
    #[arg(
        long,
        default_value_t = 50,
        help = "Consecutive genes fine-mapped together, sharing their cis peaks' propensities"
    )]
    pub block_genes: usize,
}

impl PeakToGeneArgs {
    /// Every file a run with output prefix `out` may write, whatever its
    /// flags: its tables (the rounds too) and its record, so no prefix that
    /// holds them is taken for a new run.
    #[must_use]
    pub fn outputs_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(out);
        made.push(causal_links::table(out, ROUNDS).into());
        made.push(causal_links::table(out, BASELINES).into());
        made
    }

    /// The files every run at `out` writes: its tables and its record.
    fn always_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made: Vec<std::path::PathBuf> = OUTPUT_STEMS
            .iter()
            .map(|s| causal_links::table(out, s).into())
            .collect();
        made.push(run_record(&causal_links::record_prefix(out)).into());
        made
    }

    /// Every file the run is sure to write: its tables, its record, the
    /// rounds and the baselines when asked, and the QC report when QC runs
    /// and one is asked for.
    pub fn outputs(&self) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(&self.out);
        if self.fine_map.write_rounds {
            made.push(causal_links::table(&self.out, ROUNDS).into());
        }
        if !self.fine_map.baselines.is_empty() {
            made.push(causal_links::table(&self.out, BASELINES).into());
        }
        made.extend(self.inputs.qc_report());
        made
    }

    /// The flags the run's record keeps (not its files or out).
    fn flags(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("plain fields");
        PairedInputArgs::without_reports(&mut v);
        v
    }
}

impl FineMapArgs {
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
    anyhow::ensure!(
        args.fine_map.block_genes >= 1,
        "--block-genes must be at least 1"
    );
    anyhow::ensure!(
        args.fine_map.break_points >= 1,
        "--break-points must be at least 1"
    );
    mkdir_parent(&args.out)?;
    let region = args.region.as_deref().map(Region::parse).transpose()?;
    let samples = args.inputs.samples()?;
    let genes = same_rows(&samples, Side::Rna)?;
    let peaks = same_rows(&samples, Side::Atac)?;
    let positions = args.inputs.positions(&genes)?;
    let passing = qc_passing_cells(&samples, &args.inputs.qc)?;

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
        n_kept >= 2 * args.fine_map.num_folds,
        "{n_kept} cells for {} folds: too few",
        args.fine_map.num_folds
    );

    let mut is_rna = vec![false; data.num_rows()];
    rna_rows(&cells.feature_names)
        .into_iter()
        .for_each(|r| is_rna[r] = true);
    let counts = CellCounts::new(data, &keep, &is_rna)?;
    let scored = score_rna_rows(data, &args.inputs.covariate, &[])?;
    let modules = scored
        .as_ref()
        .and_then(|s| module_args(&args.inputs.covariate, s));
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
            window: args.cis.cis_window,
            max_per_gene: args.cis.max_cis,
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
        args.fine_map.block_genes
    );

    let baselines = BaselineSetup::new(
        &args.fine_map.baselines,
        &counts,
        (&peak_rows, &coords),
        by_chr.keys().copied(),
        (args.fine_map.background_peaks, args.seed),
    )?;
    let ctx = BlockCtx {
        counts: &counts,
        pairs: &pairs,
        gene_rows: &gene_rows,
        peak_rows: &peak_rows,
        baselines: &baselines,
        max_break_points: args.fine_map.break_points,
        params: args.fine_map.fine_map_params(),
        keep_rounds: args.fine_map.write_rounds,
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
        let confounders = Confounders::random_folds(&w, args.fine_map.num_folds, args.seed)?;
        let scorers = baselines.for_chromosome(chr, &w, &counts)?;
        drop(w); // the folds' designs hold it
        let blocks = chr_genes.chunks(args.fine_map.block_genes);
        let n_blocks = blocks.len();
        for (b, block) in blocks.enumerate() {
            fits.extend(ctx.fine_map_block(block, &confounders, &scorers)?);
            log::debug!("{chr}: block {} of {n_blocks} done", b + 1);
        }
        let done = fits.iter().filter(|f| f.outcome.is_ok()).count();
        info!("{chr}: done ({done} genes fine-mapped so far)");
    }

    let chr: Vec<Box<str>> = positions
        .iter()
        .map(|p| p.as_ref().map_or("".into(), |p| p.chr.clone()))
        .collect();
    write_tables(
        &args.out,
        &genes,
        &chr,
        &peaks,
        &fits,
        args.fine_map.write_rounds,
        !baselines.is_empty(),
    )?;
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
    let (pc_rows, pc_chr) = best_per_chr(&gene_rows, args.fine_map.pc_genes_per_chr, |r, k| {
        counts.most_variable(r, k)
    });
    let pcs = LocoPanel::new(
        "pc",
        counts.sparse_expression(&pc_rows)?,
        &pc_chr,
        args.fine_map.num_pcs,
    )?;

    let peak_rows = placed_rows(peak_rows, |p| coords[p].as_ref().map(|c| &*c.chr));
    let (lsi_rows, lsi_chr) = best_per_chr(&peak_rows, args.fine_map.lsi_peaks_per_chr, |r, k| {
        counts.most_open(r, k)
    });
    let lsi = LocoPanel::new(
        "lsi",
        counts.sparse_tf_idf(&lsi_rows)?,
        &lsi_chr,
        args.fine_map.num_lsi,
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
    baselines: &'a BaselineSetup,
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
        scorers: &Scorers,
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
            .map(|(&g, c)| {
                let y = self.counts.expression(&c);
                let mut fit = self.fine_map_one(g, &y, &made, confounders);
                if fit.outcome.is_ok() && !scorers.is_empty() {
                    self.score_baselines(&mut fit, &y, &made, scorers);
                }
                fit
            })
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
        let (mut peaks, mut distance, mut abc, mut inputs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for k in self.pairs.gene(g) {
            let p = self.pairs.peak[k] as usize;
            if let Some(m) = made.get(&p) {
                peaks.push(p);
                distance.push(self.pairs.dist[k]);
                abc.push(f64::from(self.pairs.weight[k]));
                inputs.push(m);
            }
        }
        let mut fit = GeneFit {
            gene: g,
            peaks,
            distance,
            abc,
            break_points: inputs.iter().map(|m| m.break_points().to_vec()).collect(),
            n_rounds: 0,
            outcome: Err("no cis peak is open in enough cells".into()),
            baselines: Vec::new(),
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

    /// Score `fit`'s peaks by every baseline, the gene's expression `y`.
    fn score_baselines(
        &self,
        fit: &mut GeneFit,
        y: &[f64],
        made: &rustc_hash::FxHashMap<usize, PeakExposures>,
        scorers: &Scorers,
    ) {
        let peaks: Vec<&PeakExposures> = fit.peaks.iter().map(|p| &made[p]).collect();
        let counts: Vec<&SparseCounts> = peaks.iter().map(|m| &m.counts).collect();
        let features: Vec<PeakFeatures> = fit
            .peaks
            .iter()
            .map(|&p| self.baselines.features(p))
            .collect();
        let first_break: Vec<f64> = peaks.iter().map(|m| m.break_points()[0]).collect();
        let data = GeneData {
            y_log: y,
            peaks: &counts,
            abc: &fit.abc,
            features: &features,
            first_break: &first_break,
        };
        fit.baselines = scorers.score_gene(&data);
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
