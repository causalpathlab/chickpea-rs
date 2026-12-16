//! `peak-to-gene {scarlink, snapatac, ols, corr, corr-bg, abc}`: each scores every
//! cis pair whose peak is open in some cell ([`super`]), in
//! blocks of consecutive genes, into `{out}.{stem}_links.parquet` (`gene`,
//! `peak`, their indices, `distance`, `score`, `z`, and for `scarlink` the
//! gene's `fit`) and the run's record `{out}.{stem}.run.json`, `stem` the
//! method's name with `_` for `-`.

use super::{
    GeneData, MethodSetup, PairScores, PeakFeatures, ScoredMethod, Scorer, SignacParams,
    SIGNAC_BACKGROUND_PEAKS, SIGNAC_MIN_CELLS,
};
use crate::peak_to_gene::job_array::ensure_joined;
use crate::peak_to_gene::pair_columns::{f32s, Rows};
use crate::peak_to_gene::peak_exposures::SparseCounts;
use crate::peak_to_gene::run::{
    record_flags, with_prepared, ConfounderArgs, Expression, PeakToGeneArgs, Prepared,
};
use crate::prelude::*;
use crate::run_record::{run_record, RUN_JSON};
use legume_numeric::matrix::parquet::{
    peek_parquet_field_names, read_table_columns, write_table, Column,
};
use rayon::prelude::*;

/// ols's flags: with the confounders it adjusts for when asked, which
/// are refused without `--adjust`.
#[derive(Args, Debug, serde::Serialize)]
#[command(mut_group("ConfounderArgs", |g| g.requires("adjust")))]
pub struct OlsArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub common: PeakToGeneArgs,

    #[arg(
        long,
        help_heading = "Confounders (with --adjust)",
        help = "Adjust for the confounders, as natto does: depth, batch, covariates, \
                expression PCs and accessibility LSI [default: an intercept only]"
    )]
    pub adjust: bool,

    #[command(flatten, next_help_heading = "Confounders (with --adjust)")]
    #[serde(flatten)]
    pub confounders: ConfounderArgs,
}

/// corr-bg's flags: with its background.
#[derive(Args, Debug, serde::Serialize)]
pub struct CorrBgArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub common: PeakToGeneArgs,

    #[arg(
        long,
        default_value_t = SIGNAC_BACKGROUND_PEAKS,
        help = "Background peaks each pair's correlation is set against (Signac's n_sample)"
    )]
    pub background_peaks: usize,

    #[arg(
        long,
        default_value_t = SIGNAC_MIN_CELLS,
        help = "Test, and draw background from, only peaks and genes nonzero in more cells than this \
                (Signac's min.cells)"
    )]
    pub min_cells: usize,
}

/// A scored method's arguments: [`PeakToGeneArgs`] alone (scarlink,
/// snapatac, corr, abc), [`OlsArgs`] or [`CorrBgArgs`].
pub trait ScoredMethodArgs: serde::Serialize {
    fn common(&self) -> &PeakToGeneArgs;

    /// The confounders, for the methods that adjust for them.
    fn confounders(&self) -> Option<&ConfounderArgs> {
        None
    }

    /// corr-bg's settings.
    fn signac(&self) -> Option<SignacParams> {
        None
    }

    /// The flags its run's record keeps.
    fn record(&self) -> serde_json::Value {
        record_flags(self)
    }

    /// Every file the run is sure to write as `method`: its table, its
    /// record, and the QC report when QC runs and one is asked for.
    fn outputs(&self, method: ScoredMethod) -> Vec<std::path::PathBuf> {
        let mut made = outputs_of(method, &self.common().prefix());
        made.extend(self.common().qc_report());
        made
    }
}

impl ScoredMethodArgs for PeakToGeneArgs {
    fn common(&self) -> &PeakToGeneArgs {
        self
    }
}

impl ScoredMethodArgs for OlsArgs {
    fn common(&self) -> &PeakToGeneArgs {
        &self.common
    }

    fn confounders(&self) -> Option<&ConfounderArgs> {
        self.adjust.then_some(&self.confounders)
    }

    /// All its flags, but the confounders' only when it adjusts for them.
    fn record(&self) -> serde_json::Value {
        let mut flags = record_flags(self);
        if !self.adjust {
            let unused = serde_json::to_value(&self.confounders).expect("flags serialize");
            if let (Some(flags), Some(unused)) = (flags.as_object_mut(), unused.as_object()) {
                flags.retain(|k, _| !unused.contains_key(k));
            }
        }
        flags
    }
}

impl ScoredMethodArgs for CorrBgArgs {
    fn common(&self) -> &PeakToGeneArgs {
        &self.common
    }

    fn signac(&self) -> Option<SignacParams> {
        Some(SignacParams {
            background_peaks: self.background_peaks,
            min_cells: self.min_cells,
        })
    }
}

/// `method`'s links table at output prefix `out`.
#[must_use]
pub fn links_table(method: ScoredMethod, out: &str) -> String {
    format!("{out}.{}_links.parquet", method.stem())
}

/// The prefix of the record of `method`'s run at output prefix `out`, apart
/// from the other methods', so one prefix can hold every method's run.
#[must_use]
pub fn record_prefix(method: ScoredMethod, out: &str) -> String {
    format!("{out}.{}", method.stem())
}

/// Every file a run of `method` at output prefix `out` writes: its table
/// and its record.
#[must_use]
pub fn outputs_of(method: ScoredMethod, out: &str) -> Vec<std::path::PathBuf> {
    vec![
        links_table(method, out).into(),
        run_record(&record_prefix(method, out)).into(),
    ]
}

/// The method and output prefix of a scored run, given its links table
/// or its record.
#[must_use]
pub fn method_of(given: &str) -> Option<(ScoredMethod, &str)> {
    ScoredMethod::ALL.into_iter().find_map(|m| {
        let stem = m.stem();
        given
            .strip_suffix(&format!(".{stem}_links.parquet"))
            .or_else(|| given.strip_suffix(&format!(".{stem}.{RUN_JSON}")))
            .map(|out| (m, out))
    })
}

/// One gene's scored pairs.
struct GeneScores {
    gene: usize,
    peaks: Vec<usize>,
    distance: Vec<i64>,
    scores: PairScores,
}

/// Run `method` as `args` say.
pub fn run_scored(method: ScoredMethod, args: &impl ScoredMethodArgs) -> anyhow::Result<()> {
    let common = args.common();
    anyhow::ensure!(
        !matches!(method, ScoredMethod::Scarlink | ScoredMethod::Abc)
            || common.shared.expression == Expression::LogCp10k,
        "{}: --expression does not apply (scarlink reads counts per 10^4, abc no expression)",
        method.stem()
    );
    // the run's scale; scarlink's Poisson model reads counts per 10^4
    let scale = if method == ScoredMethod::Scarlink {
        Expression::LogCp10k
    } else {
        common.shared.expression
    };
    let out = &common.prefix();
    let record = (&*record_prefix(method, out), args.record());
    with_prepared(common, args.confounders(), 2, record, |p| {
        let setup = MethodSetup::new(
            method,
            p.counts,
            (p.peak_rows, p.coords),
            p.by_chr.keys().copied(),
            args.signac(),
            common.seed,
        )?;
        let mut scored = Vec::new();
        for (chr, chr_genes) in &p.by_chr {
            let w = p.confounders_of(chr);
            if let Some((_, names)) = &w {
                info!("{chr}: confounders {}", names.join(", "));
            }
            let scorer = setup.for_chromosome(chr, w.as_ref().map(|(w, _)| w), p.counts)?;
            for block in chr_genes.chunks(common.block_genes) {
                scored.extend(score_block(p, &setup, (&scorer, scale), block)?);
            }
            info!(
                "{chr}: {} genes done ({} so far)",
                chr_genes.len(),
                scored.len()
            );
        }
        write_links(method, out, p, &scored)?;
        let pairs: usize = scored.iter().map(|s| s.peaks.len()).sum();
        info!(
            "Done: {pairs} pairs of {} genes → {}",
            scored.len(),
            links_table(method, out)
        );
        Ok(())
    })
}

/// Score the genes `block` (consecutive, indices into the run's genes):
/// their open cis peaks and expression read once, sparse; abc reads none.
fn score_block(
    p: &Prepared,
    setup: &MethodSetup,
    (scorer, scale): (&Scorer, Expression),
    block: &[usize],
) -> anyhow::Result<Vec<GeneScores>> {
    // Gene `g` with expression counts `expr` (None for abc).
    let score_one = |g: usize,
                     counts: &rustc_hash::FxHashMap<usize, SparseCounts>,
                     expr: Option<SparseCounts>| {
        let (mut peaks, mut distance, mut abc) = (Vec::new(), Vec::new(), Vec::new());
        for (q, k) in p.cis_of(g) {
            if setup.is_open(q) {
                peaks.push(q);
                distance.push(p.pairs.dist[k]);
                abc.push(f64::from(p.pairs.weight[k]));
            }
        }
        if peaks.is_empty() {
            return None;
        }
        let peak_counts: Vec<&SparseCounts> = peaks.iter().filter_map(|q| counts.get(q)).collect();
        let features: Vec<Option<PeakFeatures>> =
            peaks.iter().map(|&q| setup.features(q)).collect();
        let y = expr.map_or_else(Vec::new, |c| scale.of(p.counts, &c));
        let scores = scorer.score_gene(&GeneData {
            gene: g,
            y: &y,
            peaks: &peak_counts,
            abc: &abc,
            features: &features,
        });
        Some(GeneScores {
            gene: g,
            peaks,
            distance,
            scores,
        })
    };
    if matches!(scorer, Scorer::Abc) {
        let none = rustc_hash::FxHashMap::default();
        return Ok(block
            .iter()
            .filter_map(|&g| score_one(g, &none, None))
            .collect());
    }
    let (peaks, counts) = p.block_peaks(block, |q| setup.is_open(q))?;
    let counts = peaks.into_iter().zip(counts).collect();
    let expr = p.block_gene_counts(block)?;
    Ok(block
        .par_iter()
        .zip(expr)
        .filter_map(|(&g, c)| score_one(g, &counts, Some(c)))
        .collect())
}

fn write_links(
    method: ScoredMethod,
    out: &str,
    p: &Prepared,
    scored: &[GeneScores],
) -> anyhow::Result<()> {
    let mut rows = Rows::default();
    let mut distance = Vec::new();
    for s in scored {
        for (&q, &d) in s.peaks.iter().zip(&s.distance) {
            rows.push(p.genes, p.peaks, s.gene, q);
            distance.push(d);
        }
    }
    let score = f32s(scored.iter().flat_map(|s| s.scores.score.iter().copied()));
    let z = f32s(scored.iter().flat_map(|s| s.scores.z.iter().copied()));
    let fit = f32s(
        scored
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.scores.fit, s.peaks.len())),
    );
    let mut more = vec![
        ("distance".into(), Column::I64(&distance)),
        ("score".into(), Column::F32(&score)),
        ("z".into(), Column::F32(&z)),
    ];
    if method.has_gene_fit() {
        more.push(("fit".into(), Column::F32(&fit)));
    }
    write_table(&links_table(method, out), &rows.columns(more))
}

/// A scored run's links table as it has them, a row per pair.
#[derive(Clone, Debug, Default)]
pub struct ScoredLinkColumns {
    pub gene: Vec<Box<str>>,
    pub peak: Vec<Box<str>>,
    pub distance: Vec<f64>,
    pub score: Vec<f64>,
    pub z: Vec<f64>,
    /// scarlink's per-gene fit, on each of its rows.
    pub fit: Option<Vec<f64>>,
}

/// Read a scored run's links table `file`.
///
/// # Errors
/// A missing or malformed table.
pub fn read_links(file: &str) -> anyhow::Result<ScoredLinkColumns> {
    ensure_joined(file)?;
    let read = || -> anyhow::Result<ScoredLinkColumns> {
        let has_fit = peek_parquet_field_names(file)?
            .iter()
            .any(|f| f.as_ref() == "fit");
        let mut nums = vec!["distance", "score", "z"];
        if has_fit {
            nums.push("fit");
        }
        let (s, mut n) = read_table_columns(file, &["gene", "peak"], &nums)?;
        let fit = if has_fit { n.pop() } else { None };
        let (Ok([gene, peak]), Ok([distance, score, z])) =
            (<[_; 2]>::try_from(s), <[_; 3]>::try_from(n))
        else {
            unreachable!("the columns asked for")
        };
        Ok(ScoredLinkColumns {
            gene,
            peak,
            distance,
            score,
            z,
            fit,
        })
    };
    read().map_err(|e| anyhow::anyhow!("{file}: {e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runs_method_and_prefix_are_found_from_its_files() {
        assert_eq!(
            method_of("out/r.corr_bg_links.parquet"),
            Some((ScoredMethod::CorrBg, "out/r"))
        );
        assert_eq!(
            method_of("out/r.scarlink.run.json"),
            Some((ScoredMethod::Scarlink, "out/r"))
        );
        assert_eq!(method_of("out/r.causal_links.parquet"), None);
    }
}
