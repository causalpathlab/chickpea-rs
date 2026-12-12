//! `peak-to-gene natto`: causal links, NATTO's fine-mapping of each
//! gene's cis peaks on cells.
//!
//! Per chromosome, the confounders are built once and the cells split
//! into cross-fitting folds. Its genes are taken in blocks: a block's
//! genes and cis peaks are read sparse, each peak's round-1 propensities
//! fitted once, and every gene fine-mapped
//! ([`super::selection_rounds::fine_map_gene`]).

use super::causal_links::{self, write_tables, GeneFit, OUTPUT_STEMS, ROUNDS};
use super::overlap_rule::{OverlapRule, SetAside};
use super::selection_rounds::{fine_map_gene, FineMapParams, GeneInput};
use crate::peak_to_gene::expected_outcome::OutcomeParams;
use crate::peak_to_gene::peak_exposures::{Confounders, PeakExposures};
use crate::peak_to_gene::run::{
    record_flags, with_prepared, ConfounderArgs, PeakToGeneArgs, Prepared,
};
use crate::prelude::*;
use crate::run_record::{run_record, write_run_record};
use rayon::prelude::*;

#[derive(Args, Debug, serde::Serialize)]
pub struct NattoArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub common: PeakToGeneArgs,

    #[command(flatten, next_help_heading = "Confounders")]
    #[serde(flatten)]
    pub confounders: ConfounderArgs,

    #[command(flatten, next_help_heading = "Fine-mapping")]
    #[serde(flatten)]
    pub fine_map: FineMapArgs,
}

/// NATTO's own flags: the fine-mapping (also `chickpea link`'s).
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct FineMapArgs {
    #[arg(
        long,
        default_value_t = 1,
        help = "Break points per peak: counts 1, 2, ..., this many",
        long_help = "Break points per peak: each cuts a cell's count D into a binary exposure D >= tau,\n\
                     at counts 1, 2, ..., this many (default 1: open or not).\n\
                     A break point with fewer than --min-arm cells on a side in some training fold is dropped."
    )]
    pub break_points: usize,

    #[arg(
        long,
        value_enum,
        default_value_t = Expression::LogCp10k,
        help = "Scale of a gene's expression, the outcome: log-cp10k or counts",
        long_help = "Scale of a gene's expression, the outcome of each contrast:\n\
                     log-cp10k, log1p of its counts per 10^4 of the cell's RNA counts (default);\n\
                     counts, its raw counts, with the cell's RNA depth left to the confounders (log RNA depth is always one)."
    )]
    pub expression: Expression,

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

    #[command(flatten)]
    #[serde(flatten)]
    pub overlap: OverlapArgs,

    #[arg(
        long,
        default_value_t = 5,
        help = "Spline knots per confounder in the expected outcome (below 3: linear)"
    )]
    pub outcome_knots: usize,

    #[arg(
        long,
        default_value_t = 1.0,
        help = "Ridge penalty of the expected outcome, on standardized columns"
    )]
    pub outcome_ridge: f64,

    #[arg(
        long,
        default_value_t = 5,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..),
        help = "At most this many backfitting sweeps after the forward rounds (at least 1); they stop early when no credible set changes"
    )]
    pub backfit_sweeps: usize,

    #[arg(
        long,
        help = "Also write {out}.causal_rounds.parquet: every round's estimates"
    )]
    pub write_rounds: bool,
}

/// The overlap flags: which break points get a propensity (`min_arm`),
/// and the overlap rule ([`OverlapRule`]): the cells a contrast uses, and
/// when a break point is set aside.
#[derive(Args, Debug, Clone, serde::Serialize)]
pub struct OverlapArgs {
    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 10,
        help = "Least cells on each side of a break point in every training fold, else it gets no propensity"
    )]
    pub min_arm: usize,

    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 0.01,
        help = "The overlap: the cells with a propensity in [trim, 1 - trim]; a contrast leaves the rest out",
        long_help = "The overlap: the cells with a propensity in [trim, 1 - trim], where both arms are possible.\n\
                     A contrast leaves the rest out, not clipped, and weights the cells in it by e(1 - e)."
    )]
    pub trim: f64,

    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 50,
        help = "Set a break point aside when an arm has fewer cells in the overlap in some training fold",
        long_help = "Set a break point aside when an arm has fewer cells in the overlap in some training fold\n\
                     (fewest_in_overlap in causal_break_points).\n\
                     Zeros hurt most: in a mostly-zero gene, an arm of few cells in the overlap leans the null z positive;\n\
                     a larger --min-in-overlap tests fewer such break points, giving up some power for a more symmetric null z,\n\
                     which matters before a z-based FDR step (ashr, locfdr)."
    )]
    pub min_in_overlap: usize,

    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 20.0,
        help = "Set a break point aside when an arm has fewer effective cells under the overlap weights",
        long_help = "Set a break point aside when an arm has fewer effective cells under the overlap weights w, (sum w)^2 / sum w^2\n\
                     (fewest_effective in causal_break_points)."
    )]
    pub min_effective: f64,

    #[arg(
        long,
        help_heading = "Overlap",
        default_value_t = 1.0,
        help = "In a later round, set a break point aside when more than this share of all cells left round 1's overlap (1: never)",
        long_help = "In a later round, set a break point aside when more than this share of all cells left round 1's overlap:\n\
                     they were in the overlap of round 1's propensity and are outside this round's\n\
                     (left_overlap in causal_break_points; fqtl-rs NATTO's max_trimmed, 0.05 there).\n\
                     They leave once the selected effects (eta) enter the propensity, as for a proxy of a selected peak,\n\
                     whose overlap may then be too small to stand for the cells; cells outside round 1's overlap never count.\n\
                     By default (1) none is set aside, and the share is only reported:\n\
                     the overlap weights e(1 - e) already give cells near the trim little weight."
    )]
    pub max_left_overlap: f64,
}

impl OverlapArgs {
    fn rule(&self) -> OverlapRule {
        OverlapRule {
            trim: self.trim,
            min_in_overlap: self.min_in_overlap,
            min_effective: self.min_effective,
            max_left_overlap: self.max_left_overlap,
        }
    }
}

/// The scale a gene's expression, the outcome, is taken on.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Expression {
    /// `log1p` of counts per 10^4 of the cell's RNA counts.
    LogCp10k,
    /// Raw counts.
    Counts,
}

impl NattoArgs {
    /// Every file a run with output prefix `out` may write, whatever its
    /// flags: its tables (the rounds too) and its record, so no prefix that
    /// holds them is taken for a new run.
    #[must_use]
    pub fn outputs_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(out);
        made.push(causal_links::table(out, ROUNDS).into());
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
    /// rounds when asked, and the QC report when QC runs and one is asked
    /// for.
    pub fn outputs(&self) -> Vec<std::path::PathBuf> {
        let mut made = Self::always_of(&self.common.out);
        if self.fine_map.write_rounds {
            made.push(causal_links::table(&self.common.out, ROUNDS).into());
        }
        made.extend(self.common.inputs.qc_report());
        made
    }
}

impl FineMapArgs {
    fn fine_map_params(&self) -> FineMapParams {
        FineMapParams {
            max_effects: self.max_effects,
            coverage: self.coverage,
            overlap: self.overlap.rule(),
            outcome: OutcomeParams {
                knots: self.outcome_knots,
                ridge: self.outcome_ridge,
            },
            cutoff: self.cutoff,
            min_arm: self.overlap.min_arm,
            backfit_sweeps: self.backfit_sweeps,
            ..FineMapParams::default()
        }
    }
}

/// A weighted standardized mean difference past this leaves a confounder
/// imbalanced between a break point's arms (the usual rule of thumb).
const SMD_FLAG: f64 = 0.1;

/// The run: fine-map the cis peaks of every placed gene (in `--region`) on
/// the cells that pass QC.
pub fn run_natto(args: &NattoArgs) -> anyhow::Result<()> {
    let fm = &args.fine_map;
    anyhow::ensure!(fm.break_points >= 1, "--break-points must be at least 1");
    fm.overlap.rule().validate()?;
    let out = &args.common.out;
    with_prepared(
        &args.common,
        Some(&args.confounders),
        2 * fm.num_folds,
        |p| {
            let ctx = BlockCtx {
                p,
                max_break_points: fm.break_points,
                expression: fm.expression,
                params: fm.fine_map_params(),
                keep_rounds: fm.write_rounds,
            };
            let mut fits = Vec::new();
            for (chr, chr_genes) in &p.by_chr {
                let (w, names) = p.confounders_of(chr).expect("prepared with confounders");
                info!(
                    "{chr}: {} genes; confounders {}",
                    chr_genes.len(),
                    names.join(", ")
                );
                let confounders = Confounders::random_folds(
                    &w,
                    fm.num_folds,
                    args.common.seed,
                    ctx.params.outcome,
                )?;
                drop(w); // the folds' designs hold it
                let blocks = chr_genes.chunks(args.common.block_genes);
                let n_blocks = blocks.len();
                for (b, block) in blocks.enumerate() {
                    fits.extend(ctx.fine_map_block(block, &confounders)?);
                    log::debug!("{chr}: block {} of {n_blocks} done", b + 1);
                }
                let done = fits.iter().filter(|f| f.outcome.is_ok()).count();
                info!("{chr}: done ({done} genes fine-mapped so far)");
            }

            write_tables(out, p.genes, &p.gene_chr(), p.peaks, &fits, fm.write_rounds)?;
            let (mut n_ok, mut effects, mut imbalanced) = (0, 0, 0);
            // set aside, by the overlap rule's reason
            let (mut few_in_overlap, mut few_effective, mut left_overlap) = (0, 0, 0);
            for f in fits.iter().filter_map(|f| f.outcome.as_ref().ok()) {
                n_ok += 1;
                effects += f.credible_sets.len();
                for s in f.last().break_points.iter().flatten() {
                    match s.set_aside {
                        Some(SetAside::FewInOverlap) => few_in_overlap += 1,
                        Some(SetAside::FewEffective) => few_effective += 1,
                        Some(SetAside::LeftOverlap) => left_overlap += 1,
                        None => {}
                    }
                    imbalanced += usize::from(s.theta.is_finite() && s.smd > SMD_FLAG);
                }
            }
            let rule = &ctx.params.overlap;
            let left_overlap = if rule.max_left_overlap < 1.0 {
                format!(
                    ", {left_overlap} with over {} of all cells leaving round 1's overlap",
                    rule.max_left_overlap
                )
            } else {
                String::new()
            };
            info!(
                "Break points set aside: {few_in_overlap} with fewer than {} cells in the \
                 overlap in an arm of a training fold, {few_effective} with fewer than {} \
                 effective cells in an arm{left_overlap}; {imbalanced} estimated with a confounder's weighted SMD over \
                 {SMD_FLAG}",
                rule.min_in_overlap, rule.min_effective,
            );
            info!(
                "Done: {n_ok} genes fine-mapped ({} skipped), {effects} effects → {}",
                fits.len() - n_ok,
                causal_links::table(out, causal_links::LINKS)
            );
            write_run_record(
                &causal_links::record_prefix(out),
                p.samples,
                None,
                record_flags(args),
            )
        },
    )
}

/// What every block of genes reads.
struct BlockCtx<'a> {
    p: &'a Prepared<'a>,
    max_break_points: usize,
    expression: Expression,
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
        let (peaks, counts) = self.p.block_peaks(block, |_| true)?;
        // each peak with a usable break point, by its index in the run
        let made: rustc_hash::FxHashMap<usize, PeakExposures> = counts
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

        let expr = self.p.block_gene_counts(block)?;
        Ok(block
            .par_iter()
            .zip(expr)
            .map(|(&g, c)| {
                let y = match self.expression {
                    Expression::LogCp10k => self.p.counts.expression(&c),
                    Expression::Counts => c.dense(),
                };
                self.fine_map_one(g, &y, &made, confounders)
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
        let (mut peaks, mut distance, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        for (p, k) in self.p.cis_of(g) {
            if let Some(m) = made.get(&p) {
                peaks.push(p);
                distance.push(self.p.pairs.dist[k]);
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
