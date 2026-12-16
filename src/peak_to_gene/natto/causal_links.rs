//! peak-to-gene's tables, all `{out}.causal_*.parquet` (apart from
//! embed-peak-to-gene's, so one prefix can hold both):
//!
//! - `causal_links`: per gene and cis peak, the effect adjusted for the lead
//!   peak of every selected effect but one it leads itself (`theta`, `se`:
//!   the overlap-weighted contrast the rounds select on), its joint Wald `z` (all three NaN for a peak with
//!   no break point tested or none with a usable variance), `pip`, the
//!   `effect` whose credible set holds it (the one of its largest `alpha`
//!   when several do, -1 for none), and, for a peak in
//!   a credible set with a PIP of at least 0.1, a check on the propensity:
//!   the same overlap-weighted effect from an expected outcome per arm
//!   (`arm_theta`, `arm_se`; NaN elsewhere), which a poor propensity pulls
//!   away from `theta`;
//! - `causal_effects`: each selected effect's credible set, with `alpha` (a
//!   peak can be in several), and its `lead` (1 for the one peak the others
//!   are adjusted for, else 0);
//! - `causal_break_points`: each peak's break points, with their effects,
//!   ABF weights, the effective cells of the thinner arm
//!   (`fewest_effective`), the share of cells outside the overlap (`outside_overlap`), the share of
//!   all cells that left round 1's overlap (`left_overlap`), the fewest
//!   cells in the overlap in an arm of a training fold
//!   (`fewest_in_overlap`), and the largest weighted
//!   standardized mean difference of a confounder between the arms
//!   (`smd`);
//! - `causal_genes`: per gene, its peaks, effects, rounds, cutoff, and why
//!   it was skipped;
//! - `causal_rounds` (with `--write-rounds`): every round's estimates.

use super::selection_rounds::{FineMap, RoundStats};
use crate::peak_to_gene::pair_columns::{f32s, Rows};
use crate::run_record::RUN_JSON;
use legume_numeric::matrix::parquet::{read_table_columns, write_table, Column};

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

/// A run's out prefix, given it, one of its tables or its record.
#[must_use]
pub fn prefix_of(given: &str) -> &str {
    OUTPUT_STEMS
        .iter()
        .chain([&ROUNDS])
        .find_map(|stem| given.strip_suffix(&format!(".{stem}.parquet")))
        .or_else(|| given.strip_suffix(&format!(".causal.{RUN_JSON}")))
        .unwrap_or(given)
}

/// A run's `causal_links` as the table has them, a row per cis pair.
#[derive(Clone, Debug, Default)]
pub struct CausalLinkColumns {
    pub gene: Vec<Box<str>>,
    pub peak: Vec<Box<str>>,
    /// |peak midpoint − TSS| in bp.
    pub distance: Vec<f64>,
    pub theta: Vec<f64>,
    pub se: Vec<f64>,
    pub z: Vec<f64>,
    pub pip: Vec<f64>,
    /// The credible set holding the peak (the one of its largest `alpha` when
    /// several do), -1 for none.
    pub effect: Vec<f64>,
}

/// The causal links of the run at `out` (its prefix, one of its tables or
/// its record): the genes fine-mapped, a row per cis pair.
///
/// # Errors
/// A missing or malformed table.
pub fn read_links(out: &str) -> anyhow::Result<CausalLinkColumns> {
    let path = table(prefix_of(out), LINKS);
    let (s, n) = read_table_columns(
        &path,
        &["gene", "peak"],
        &["distance", "theta", "se", "z", "pip", "effect"],
    )
    .map_err(|e| anyhow::anyhow!("{path}: {e:#}"))?;
    let (Ok([gene, peak]), Ok([distance, theta, se, z, pip, effect])) =
        (<[_; 2]>::try_from(s), <[_; 6]>::try_from(n))
    else {
        unreachable!("the columns asked for")
    };
    Ok(CausalLinkColumns {
        gene,
        peak,
        distance,
        theta,
        se,
        z,
        pip,
        effect,
    })
}

/// Whether a peak-to-gene run is at `prefix` (or the run `prefix` names
/// by one of its files).
#[must_use]
pub fn is_run(prefix: &str) -> bool {
    std::path::Path::new(&table(prefix_of(prefix), LINKS)).exists()
}

/// One gene's fine-mapping, as its tables need it.
pub struct GeneFit {
    pub gene: usize,
    /// Its cis peaks (indices into the run's peaks) and their distances.
    pub peaks: Vec<usize>,
    pub distance: Vec<i64>,
    /// Each peak's break points.
    pub break_points: Vec<Vec<f64>>,
    /// Rounds run, backfitting's included.
    pub n_rounds: usize,
    /// The fine-mapping (its history only the reported round, unless rounds
    /// are kept), or why the gene was skipped.
    pub outcome: Result<FineMap, String>,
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

/// Peak `j`'s `(theta, se, z)` in a round, NaN for a peak with no break
/// point tested or none with a usable variance: the rounds carry it as no
/// effect (`theta` 0, `z` 0, infinite `se`), which a table would show as a
/// tested null.
fn reported(stats: &RoundStats, j: usize) -> (f64, f64, f64) {
    if stats.se[j].is_finite() {
        (stats.theta[j], stats.se[j], stats.z_wald[j])
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    }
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
    let (mut arm_theta, mut arm_se) = (vec![], vec![]);
    for (f, fm) in fits {
        let last = fm.last();
        for (j, &p) in f.peaks.iter().enumerate() {
            rows.push(genes, peaks, f.gene, p);
            distance.push(f.distance[j]);
            let (t, s, zw) = reported(last, j);
            theta.push(t);
            se.push(s);
            z.push(zw);
            pip.push(fm.pip[j]);
            arm_theta.push(fm.arm_theta[j]);
            arm_se.push(fm.arm_se[j]);
            effect.push(fm.effect_of(j).map_or(-1, |l| l as i32));
        }
    }
    let (theta, se, z, pip) = (
        f32s(theta.into_iter()),
        f32s(se.into_iter()),
        f32s(z.into_iter()),
        f32s(pip.into_iter()),
    );
    let (arm_theta, arm_se) = (f32s(arm_theta.into_iter()), f32s(arm_se.into_iter()));
    write_table(
        &table(out, LINKS),
        &rows.columns(vec![
            ("distance".into(), Column::I64(&distance)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("pip".into(), Column::F32(&pip)),
            ("effect".into(), Column::I32(&effect)),
            ("arm_theta".into(), Column::F32(&arm_theta)),
            ("arm_se".into(), Column::F32(&arm_se)),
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
    let (mut effect, mut alpha, mut lead) = (vec![], vec![], vec![]);
    for (f, fm) in fits {
        for (l, cs) in fm.credible_sets.iter().enumerate() {
            for &j in cs {
                rows.push(genes, peaks, f.gene, f.peaks[j]);
                effect.push(l as i32);
                alpha.push(fm.alpha[l][j] as f32);
                lead.push(i32::from(fm.leads[l] == j));
            }
        }
    }
    write_table(
        &table(out, EFFECTS),
        &rows.columns(vec![
            ("effect".into(), Column::I32(&effect)),
            ("alpha".into(), Column::F32(&alpha)),
            ("lead".into(), Column::I32(&lead)),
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
    let (mut weight, mut fewest_effective, mut smd) = (vec![], vec![], vec![]);
    let (mut outside_overlap, mut left_overlap, mut fewest_in_overlap) = (vec![], vec![], vec![]);
    for (f, fm) in fits {
        for (j, cuts) in fm.last().break_points.iter().enumerate() {
            for (c, s) in cuts.iter().enumerate() {
                rows.push(genes, peaks, f.gene, f.peaks[j]);
                tau.push(f.break_points[j][c] as f32);
                theta.push(s.theta as f32);
                se.push(s.se as f32);
                z.push(s.z as f32);
                weight.push(s.weight as f32);
                fewest_effective.push(s.fewest_effective as f32);
                outside_overlap.push(s.outside_overlap as f32);
                left_overlap.push(s.left_overlap as f32);
                fewest_in_overlap.push(s.fewest_in_overlap as f32);
                smd.push(s.smd as f32);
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
            ("fewest_effective".into(), Column::F32(&fewest_effective)),
            ("outside_overlap".into(), Column::F32(&outside_overlap)),
            ("left_overlap".into(), Column::F32(&left_overlap)),
            ("fewest_in_overlap".into(), Column::F32(&fewest_in_overlap)),
            ("smd".into(), Column::F32(&smd)),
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
    let backfit_sweeps: Vec<i32> = fits
        .iter()
        .map(|f| {
            f.outcome
                .as_ref()
                .map_or(0, |fm| fm.backfit_sweeps_run as i32)
        })
        .collect();
    let backfit_settled: Vec<i32> = fits
        .iter()
        .map(|f| {
            f.outcome
                .as_ref()
                .map_or(0, |fm| i32::from(fm.backfit_settled))
        })
        .collect();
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
            ("backfit_sweeps".into(), Column::I32(&backfit_sweeps)),
            ("backfit_settled".into(), Column::I32(&backfit_settled)),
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
            for (j, &p) in f.peaks.iter().enumerate() {
                rows.push(genes, peaks, f.gene, p);
                round.push(r as i32);
                let (t, s, zw) = reported(stats, j);
                theta.push(t as f32);
                se.push(s as f32);
                z.push(zw as f32);
                selectable.push(i32::from(stats.selectable[j]));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runs_prefix_is_found_from_any_of_its_files() {
        for given in [
            "out/r",
            "out/r.causal_links.parquet",
            "out/r.causal_genes.parquet",
            "out/r.causal_rounds.parquet",
            "out/r.causal.run.json",
        ] {
            assert_eq!(prefix_of(given), "out/r", "{given}");
        }
    }

    /// Each effect has one lead, wherever it is in the credible set; a peak
    /// in two sets leads only its own.
    #[test]
    fn the_effects_table_marks_each_effects_lead() {
        let fm = FineMap {
            history: vec![],
            alpha: vec![vec![0.5, 0.4, 0.0], vec![0.0, 0.3, 0.6]],
            credible_sets: vec![vec![0, 1], vec![2, 1]],
            leads: vec![1, 2],
            pip: vec![],
            arm_theta: vec![],
            arm_se: vec![],
            cutoff: 3.0,
            backfit_sweeps_run: 1,
            backfit_settled: true,
        };
        let fit = GeneFit {
            gene: 0,
            peaks: vec![0, 1, 2],
            distance: vec![],
            break_points: vec![],
            n_rounds: 0,
            outcome: Ok(fm),
        };
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("r").to_string_lossy().into_owned();
        let peaks = ["P0", "P1", "P2"].map(Box::from);
        let fits = std::iter::once((&fit, fit.outcome.as_ref().unwrap()));
        write_effects(&out, &["GENE1".into()], &peaks, fits).unwrap();
        let columns = ["effect", "peak_idx", "lead"];
        let (_, n) = read_table_columns(&table(&out, EFFECTS), &[], &columns).unwrap();
        assert_eq!(n[0], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(n[1], [0.0, 1.0, 2.0, 1.0]);
        assert_eq!(n[2], [0.0, 1.0, 1.0, 0.0]);
    }
}
