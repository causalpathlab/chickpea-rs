//! peak-to-gene's tables, all `{out}.causal_*.parquet` (apart from
//! embed-peak-to-gene's, so one prefix can hold both):
//!
//! - `causal_links`: per gene and cis peak, the effect adjusted for every
//!   selected effect (`theta`, `se`), its joint Wald `z`, `pip`, and the
//!   `effect` whose credible set holds it (-1 for none);
//! - `causal_effects`: each selected effect's credible set, with `alpha`;
//! - `causal_break_points`: each peak's break points, with their effects,
//!   ABF weights and the effective cells of the thinner arm;
//! - `causal_genes`: per gene, its peaks, effects, rounds, cutoff, and why
//!   it was skipped;
//! - `causal_rounds` (with `--write-rounds`): every round's estimates.

use super::selection_rounds::{FineMap, RoundStats};
use legume_numeric::matrix::parquet::{write_table, Column};

pub const LINKS: &str = "causal_links";
pub const EFFECTS: &str = "causal_effects";
pub const BREAK_POINTS: &str = "causal_break_points";
pub const GENES: &str = "causal_genes";
pub const ROUNDS: &str = "causal_rounds";

/// The tables every run writes.
pub const OUTPUT_STEMS: [&str; 4] = [LINKS, EFFECTS, BREAK_POINTS, GENES];

/// The prefix of a run's record, `{out}.causal.run.json`: apart from
/// embed-peak-to-gene's `{out}.run.json`, so one prefix can hold both runs.
#[must_use]
pub fn record_prefix(out: &str) -> String {
    format!("{out}.causal")
}

/// Where a run with output prefix `out` writes table `stem`.
#[must_use]
pub fn table(out: &str, stem: &str) -> String {
    format!("{out}.{stem}.parquet")
}

/// One gene's fine-mapping, as its tables need it.
pub struct GeneFit {
    pub gene: usize,
    /// Its cis peaks (indices into the run's peaks) and their distances.
    pub peaks: Vec<usize>,
    pub distance: Vec<i64>,
    /// Each peak's break points.
    pub break_points: Vec<Vec<f64>>,
    /// Rounds run.
    pub n_rounds: usize,
    /// The fine-mapping (its history only the reported round, unless rounds
    /// are kept), or why the gene was skipped.
    pub outcome: Result<FineMap, String>,
}

/// Columns of one table, filled row by row.
#[derive(Default)]
struct Rows {
    gene: Vec<Box<str>>,
    peak: Vec<Box<str>>,
    gene_idx: Vec<i32>,
    peak_idx: Vec<i32>,
}

impl Rows {
    fn push(&mut self, genes: &[Box<str>], peaks: &[Box<str>], g: usize, p: usize) {
        self.gene.push(genes[g].clone());
        self.peak.push(peaks[p].clone());
        self.gene_idx.push(g as i32);
        self.peak_idx.push(p as i32);
    }

    fn columns<'a>(&'a self, more: Vec<(Box<str>, Column<'a>)>) -> Vec<(Box<str>, Column<'a>)> {
        let mut cols = vec![
            ("gene".into(), Column::Str(&self.gene)),
            ("peak".into(), Column::Str(&self.peak)),
            ("gene_idx".into(), Column::I32(&self.gene_idx)),
            ("peak_idx".into(), Column::I32(&self.peak_idx)),
        ];
        cols.extend(more);
        cols
    }
}

fn f32s(v: impl Iterator<Item = f64>) -> Vec<f32> {
    v.map(|x| x as f32).collect()
}

/// Write the tables of `fits` at `out`; `chr` is each gene's chromosome.
pub fn write_tables(
    out: &str,
    genes: &[Box<str>],
    chr: &[Box<str>],
    peaks: &[Box<str>],
    fits: &[GeneFit],
    rounds: bool,
) -> anyhow::Result<()> {
    let ok = || {
        fits.iter()
            .filter_map(|f| f.outcome.as_ref().ok().map(|fm| (f, fm)))
    };
    write_links(out, genes, peaks, ok())?;
    write_effects(out, genes, peaks, ok())?;
    write_break_points(out, genes, peaks, ok())?;
    write_genes(out, genes, chr, fits)?;
    if rounds {
        write_rounds(out, genes, peaks, ok())?;
    }
    Ok(())
}

fn write_links<'a>(
    out: &str,
    genes: &[Box<str>],
    peaks: &[Box<str>],
    fits: impl Iterator<Item = (&'a GeneFit, &'a FineMap)>,
) -> anyhow::Result<()> {
    let mut rows = Rows::default();
    let (mut distance, mut theta, mut se, mut z, mut pip, mut effect) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (f, fm) in fits {
        let last = fm.last();
        for (j, &p) in f.peaks.iter().enumerate() {
            rows.push(genes, peaks, f.gene, p);
            distance.push(f.distance[j]);
            theta.push(last.theta[j]);
            se.push(last.se[j]);
            z.push(last.z_wald[j]);
            pip.push(fm.pip[j]);
            effect.push(
                fm.credible_sets
                    .iter()
                    .position(|cs| cs.contains(&j))
                    .map_or(-1, |l| l as i32),
            );
        }
    }
    let (theta, se, z, pip) = (
        f32s(theta.into_iter()),
        f32s(se.into_iter()),
        f32s(z.into_iter()),
        f32s(pip.into_iter()),
    );
    write_table(
        &table(out, LINKS),
        &rows.columns(vec![
            ("distance".into(), Column::I64(&distance)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("pip".into(), Column::F32(&pip)),
            ("effect".into(), Column::I32(&effect)),
        ]),
    )
}

fn write_effects<'a>(
    out: &str,
    genes: &[Box<str>],
    peaks: &[Box<str>],
    fits: impl Iterator<Item = (&'a GeneFit, &'a FineMap)>,
) -> anyhow::Result<()> {
    let mut rows = Rows::default();
    let (mut effect, mut alpha) = (vec![], vec![]);
    for (f, fm) in fits {
        for (l, cs) in fm.credible_sets.iter().enumerate() {
            for &j in cs {
                rows.push(genes, peaks, f.gene, f.peaks[j]);
                effect.push(l as i32);
                alpha.push(fm.alpha[l][j] as f32);
            }
        }
    }
    write_table(
        &table(out, EFFECTS),
        &rows.columns(vec![
            ("effect".into(), Column::I32(&effect)),
            ("alpha".into(), Column::F32(&alpha)),
        ]),
    )
}

fn write_break_points<'a>(
    out: &str,
    genes: &[Box<str>],
    peaks: &[Box<str>],
    fits: impl Iterator<Item = (&'a GeneFit, &'a FineMap)>,
) -> anyhow::Result<()> {
    let mut rows = Rows::default();
    let (mut tau, mut theta, mut se, mut z) = (vec![], vec![], vec![], vec![]);
    let (mut weight, mut ess) = (vec![], vec![]);
    for (f, fm) in fits {
        for (j, cuts) in fm.last().break_points.iter().enumerate() {
            for (c, s) in cuts.iter().enumerate() {
                rows.push(genes, peaks, f.gene, f.peaks[j]);
                tau.push(f.break_points[j][c] as f32);
                theta.push(s.theta as f32);
                se.push(s.se as f32);
                z.push(s.z as f32);
                weight.push(s.weight as f32);
                ess.push(s.ess as f32);
            }
        }
    }
    write_table(
        &table(out, BREAK_POINTS),
        &rows.columns(vec![
            ("tau".into(), Column::F32(&tau)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("weight".into(), Column::F32(&weight)),
            ("ess".into(), Column::F32(&ess)),
        ]),
    )
}

fn write_genes(
    out: &str,
    genes: &[Box<str>],
    chr: &[Box<str>],
    fits: &[GeneFit],
) -> anyhow::Result<()> {
    let name: Vec<Box<str>> = fits.iter().map(|f| genes[f.gene].clone()).collect();
    let chrom: Vec<Box<str>> = fits.iter().map(|f| chr[f.gene].clone()).collect();
    let gene_idx: Vec<i32> = fits.iter().map(|f| f.gene as i32).collect();
    let n_peaks: Vec<i32> = fits.iter().map(|f| f.peaks.len() as i32).collect();
    let n_rounds: Vec<i32> = fits.iter().map(|f| f.n_rounds as i32).collect();
    let n_effects: Vec<i32> = fits
        .iter()
        .map(|f| {
            f.outcome
                .as_ref()
                .map_or(0, |fm| fm.credible_sets.len() as i32)
        })
        .collect();
    let cutoff: Vec<f32> = fits
        .iter()
        .map(|f| f.outcome.as_ref().map_or(f32::NAN, |fm| fm.cutoff as f32))
        .collect();
    let skipped: Vec<Box<str>> = fits
        .iter()
        .map(|f| f.outcome.as_ref().err().map_or("", |e| e.as_str()).into())
        .collect();
    write_table(
        &table(out, GENES),
        &[
            ("gene".into(), Column::Str(&name)),
            ("gene_idx".into(), Column::I32(&gene_idx)),
            ("chr".into(), Column::Str(&chrom)),
            ("n_peaks".into(), Column::I32(&n_peaks)),
            ("n_effects".into(), Column::I32(&n_effects)),
            ("n_rounds".into(), Column::I32(&n_rounds)),
            ("cutoff".into(), Column::F32(&cutoff)),
            ("skipped".into(), Column::Str(&skipped)),
        ],
    )
}

fn write_rounds<'a>(
    out: &str,
    genes: &[Box<str>],
    peaks: &[Box<str>],
    fits: impl Iterator<Item = (&'a GeneFit, &'a FineMap)>,
) -> anyhow::Result<()> {
    let mut rows = Rows::default();
    let (mut round, mut theta, mut se, mut z, mut selectable) =
        (vec![], vec![], vec![], vec![], vec![]);
    for (f, fm) in fits {
        for (r, stats) in fm.history.iter().enumerate() {
            let RoundStats {
                theta: t,
                se: s,
                z_wald,
                selectable: sel,
                ..
            } = stats;
            for (j, &p) in f.peaks.iter().enumerate() {
                rows.push(genes, peaks, f.gene, p);
                round.push(r as i32);
                theta.push(t[j] as f32);
                se.push(s[j] as f32);
                z.push(z_wald[j] as f32);
                selectable.push(i32::from(sel[j]));
            }
        }
    }
    write_table(
        &table(out, ROUNDS),
        &rows.columns(vec![
            ("round".into(), Column::I32(&round)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("selectable".into(), Column::I32(&selectable)),
        ]),
    )
}
