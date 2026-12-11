//! A finished run, as the viewer reads it: an embed-peak-to-gene run, any
//! peak-to-gene runs beside it ([`methods`]), or both. Their links by gene,
//! each gene's place on the genome, and summaries for the genome-wide view.
//!
//! The embedding's links are per group (a link's value in a group is its
//! share there); a peak-to-gene method's are marginal, one value over all the
//! cells. A locus keeps them apart: a row for each method first, then the
//! embedding's row for all the cells and one for each group.
//!
//! What the TUI, the MCP tools and the figures draw all comes from here, so
//! they show the same numbers.

use crate::embed_peak_to_gene::link_tables::{
    read_links, table, trained_run, LinkColumns, CELL_CLUSTERS, GENES, GROUPS, LINKS, PEAKS,
    PEAK_RATES,
};
use anyhow::Context;
use genomic_data::coordinates::chr_stripped;
use legume_numeric::matrix::parquet::read_table_columns;
use rustc_hash::FxHashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// What a link is measured by: one of the embedding's numbers, or a
/// peak-to-gene method's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measure {
    /// `gate × corr`.
    Score,
    /// The gene's share of the pair under the trained distance prior.
    Gate,
    /// Correlation across pseudobulks of the peak module's score and the gene's.
    Corr,
    /// The fixed contact prior's share.
    Abc,
    /// Method `i` of [`Run::methods`]: its value for the link, over all
    /// the cells.
    Method(u8),
}

impl Measure {
    /// The embedding's measures.
    pub const ALL: [Measure; 4] = [Measure::Score, Measure::Gate, Measure::Corr, Measure::Abc];

    /// The embedding's measure a locus's group rows are drawn by: this one,
    /// or for a method, the score.
    #[must_use]
    pub fn of_embedding(self) -> Self {
        match self {
            Measure::Method(_) => Measure::Score,
            m => m,
        }
    }

    /// What a locus figure's links show by it (each caller says whether it
    /// is a row's own: corr is not a share of anything).
    #[must_use]
    pub fn shown(self) -> &'static str {
        match self {
            Measure::Corr => "corr, where the peak is open",
            Measure::Abc => "ABC prior × accessibility",
            Measure::Gate => "gate × accessibility",
            Measure::Score => "gate × accessibility × corr",
            Measure::Method(_) => "the method's value, over all the cells",
        }
    }

    /// `v`'s size, as links rank by it: a method's z by its size either
    /// way; NaN (not scored) below everything.
    #[must_use]
    pub fn size(self, v: f32) -> f32 {
        let v = match self {
            Measure::Method(_) => v.abs(),
            _ => v,
        };
        if v.is_nan() {
            f32::NEG_INFINITY
        } else {
            v
        }
    }

    /// An embedding measure's name ([`Run::measure_name`] names a method's).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Measure::Score => "score",
            Measure::Gate => "gate",
            Measure::Corr => "corr",
            Measure::Abc => "abc",
            Measure::Method(_) => "method",
        }
    }
}

/// How a gene's links are summarised in one number, for the genome-wide
/// view. A sum over a gene's links is left out on purpose: it grows with
/// the number of candidates, so it would map gene density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Summary {
    /// The gene's best link.
    Best,
    /// Its links at or above a cutoff.
    Count(f32),
    /// The effect size of its lead link (a method's highest PIP or |z|),
    /// a call where that value reaches the cutoff and the gene's floor.
    Effect(f32),
}

impl Summary {
    /// Whether it is [`Summary::Effect`].
    #[must_use]
    pub fn is_effect(self) -> bool {
        matches!(self, Summary::Effect(_))
    }

    /// In a few words, led by the word MCP's `summary` takes: `best`,
    /// `count ≥ 0.1`.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Summary::Best => "best".into(),
            Summary::Count(c) => format!("count ≥ {c}"),
            Summary::Effect(c) => format!("effect, calls ≥ {c}"),
        }
    }
}

/// A peak's place: chromosome, start and end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    pub chr: Box<str>,
    pub start: i64,
    pub end: i64,
}

impl Place {
    #[must_use]
    pub fn mid(&self) -> i64 {
        (self.start + self.end) / 2
    }
}

/// A gene's place: chromosome and TSS. `inferred` when the run kept no
/// genes table and it was worked out from the gene's peaks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tss {
    pub chr: Box<str>,
    pub tss: i64,
    pub inferred: bool,
}

/// One link of a gene's locus.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub peak: Box<str>,
    pub place: Option<Place>,
    pub distance: i64,
    pub score: f32,
    pub gate: f32,
    pub corr: f32,
    pub abc: f32,
    /// Its value by each of [`Run::methods`]: NaN where that run did not
    /// score the pair.
    pub methods: Vec<f32>,
}

impl Link {
    #[must_use]
    pub fn get(&self, m: Measure) -> f32 {
        match m {
            Measure::Score => self.score,
            Measure::Gate => self.gate,
            Measure::Corr => self.corr,
            Measure::Abc => self.abc,
            Measure::Method(i) => self
                .methods
                .get(usize::from(i))
                .copied()
                .unwrap_or(f32::NAN),
        }
    }
}

/// The genome laid end to end, and each linked gene on it, as the
/// genome-wide figure draws them.
#[derive(Clone, Debug, PartialEq)]
pub struct Genome {
    /// Each chromosome: its name, where it starts end to end, its length
    /// (to its last gene or peak).
    pub chroms: Vec<(Box<str>, u64, u64)>,
    /// Each placed gene: its index in [`Run::genes`], its place end to end
    /// and its value.
    pub points: Vec<(usize, u64, f32)>,
    pub measure: Measure,
    /// The measure's name, as [`Run::measure_name`] gives it.
    pub measure_name: String,
    pub summary: Summary,
    /// What a method's links hold (a PIP, a z), as a call is made on it;
    /// none for the embedding's measures.
    pub value: Option<methods::Value>,
    /// With [`Summary::Effect`]: each called gene's standard error, by its
    /// index in [`Run::genes`]; the genes not in it are not calls.
    pub calls: FxHashMap<usize, f32>,
    /// How many standard errors each side a call's bars reach.
    pub bar_se: f32,
}

impl Genome {
    /// Its length, end to end.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.chroms.last().map_or(0, |(_, o, l)| o + l)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The chromosome (its index in [`Genome::chroms`]) at `pos` end to end.
    #[must_use]
    pub fn chrom_at(&self, pos: u64) -> usize {
        self.chroms
            .partition_point(|(_, o, _)| *o <= pos)
            .saturating_sub(1)
    }

    /// Each point in sight of `view`.
    pub fn in_view<'a>(
        &'a self,
        view: &super::figure::GenomeView,
    ) -> impl Iterator<Item = &'a (usize, u64, f32)> {
        let len = self.len().max(1) as f32;
        let view = view.clone();
        self.points
            .iter()
            .filter(move |p| view.sees(p.1 as f32 / len))
    }

    /// Whether gene `g`, at `v`, is worth naming: by [`Summary::Effect`] a
    /// call, else a value above 0.
    #[must_use]
    pub fn named(&self, g: usize, v: f32) -> bool {
        if self.summary.is_effect() {
            self.calls.contains_key(&g)
        } else {
            v > 0.0
        }
    }

    /// Gene `g`'s bars at `v`, if it is a call: their low and high ends.
    #[must_use]
    pub fn bar(&self, g: usize, v: f32) -> Option<(f32, f32)> {
        let half = self.bar_se * self.calls.get(&g)?;
        Some((v - half, v + half))
    }

    /// Of `in_sight` (as [`Genome::in_view`] gives them), those worth
    /// naming ([`Genome::named`]), the best first: the largest effect
    /// either way, else the highest.
    #[must_use]
    pub fn best_first<'a>(&self, in_sight: &[&'a (usize, u64, f32)]) -> Vec<&'a (usize, u64, f32)> {
        let mut best: Vec<_> = in_sight
            .iter()
            .copied()
            .filter(|p| self.named(p.0, p.2))
            .collect();
        let key = |v: f32| if self.summary.is_effect() { v.abs() } else { v };
        best.sort_by(|a, b| key(b.2).total_cmp(&key(a.2)));
        best
    }

    /// The span of values in sight to draw: every value, each call's bars,
    /// and 0.
    #[must_use]
    pub fn value_range(&self, in_sight: &[&(usize, u64, f32)]) -> (f32, f32) {
        in_sight.iter().fold((0f32, 0f32), |(lo, hi), &&(g, _, v)| {
            let (a, b) = self.bar(g, v).unwrap_or((v, v));
            (lo.min(a), hi.max(b))
        })
    }

    /// The place `t` (a fraction of the genome) is: its chromosome's name
    /// and the bp along it. As the `end` of a window, the last base in
    /// sight, not the first past it.
    #[must_use]
    pub fn place_at(&self, t: f32, end: bool) -> (&str, u64) {
        let pos = (t.clamp(0.0, 1.0) * self.len() as f32) as u64;
        let pos = pos.saturating_sub(u64::from(end));
        let (name, off, _) = &self.chroms[self.chrom_at(pos)];
        (name, pos.saturating_sub(*off))
    }

    /// The chromosome a window (`from`, `span`, as fractions of the genome)
    /// is the whole of, if one.
    #[must_use]
    pub fn whole_chrom(&self, from: f32, span: f32) -> Option<&str> {
        self.chroms.iter().map(|(n, _, _)| &**n).find(|n| {
            self.span_of(n)
                .is_some_and(|(f, s)| (f - from).abs() < 1e-6 && (s - span).abs() < 1e-6)
        })
    }

    /// Chromosome `chr`'s span end to end, as fractions of the genome.
    #[must_use]
    pub fn span_of(&self, chr: &str) -> Option<(f32, f32)> {
        let len = self.len().max(1) as f32;
        let bare = chr_stripped(chr);
        self.chroms
            .iter()
            .find(|(n, _, _)| &**n == bare)
            .map(|(_, o, l)| (*o as f32 / len, *l as f32 / len))
    }
}

/// A chromosome's place in the genome's order: 1, 2, …, then X, Y, the
/// mitochondrion, then the rest by name.
#[must_use]
pub fn chrom_order(chr: &str) -> (u32, String) {
    let c = chr_stripped(chr);
    match c {
        "X" => (1_000, String::new()),
        "Y" => (1_001, String::new()),
        "M" | "MT" => (1_002, String::new()),
        _ => match c.parse::<u32>() {
            Ok(n) => (n, String::new()),
            Err(_) => (2_000, c.to_string()),
        },
    }
}

/// The least value a link counts at, for [`Summary::Count`], by default.
pub const COUNT_CUTOFF: f32 = 0.1;

/// The call cutoffs the screen steps through.
pub const CALL_STEPS: [f32; 4] = [0.1, 0.5, 0.8, 0.95];

/// How many standard errors each side a call's bars reach, by default.
pub const BAR_SE: f32 = 1.0;

/// The bars' other width the screen and `--bar-se` offer: a 95% interval.
pub const BAR_SE_95: f32 = 1.96;

/// The least PIP a lead link is a call at, for [`Summary::Effect`], by
/// default (a z needs its gene's Bonferroni cutoff as well).
pub const CALL_CUTOFF: f32 = 0.5;

/// A finished run.
pub struct Run {
    /// The runs opened, as given: the first, then those `--with` added.
    pub sources: Vec<String>,
    /// Its out prefix: the embedding's, or the first method's.
    pub prefix: String,
    /// Where its trained tables are: [`Run::prefix`], or for a regrouped
    /// run, the run it regrouped.
    pub trained: String,
    pub genes: Vec<Box<str>>,
    /// Each gene's links: rows of the columns below.
    by_gene: Vec<Range<usize>>,
    gene_of: FxHashMap<Box<str>, usize>,
    pub tss: Vec<Option<Tss>>,
    /// Each link's peak, in [`Run::peaks`].
    link_peak: Vec<u32>,
    distance: Vec<i64>,
    score: Vec<f32>,
    gate: Vec<f32>,
    corr: Vec<f32>,
    abc: Vec<f32>,
    /// The peak-to-gene methods beside the embedding (or alone), each with
    /// its value for every link.
    pub methods: Vec<methods::Method>,
    /// Whether an embed-peak-to-gene run is open: without one, a link's
    /// embedding columns are empty (gate and abc 0, corr and score NaN)
    /// and a locus has only the methods' rows.
    pub has_embedding: bool,
    /// Every peak the run names (linked, or in its `peaks`), and where it
    /// is, when it has a place.
    peaks: Vec<Box<str>>,
    peak_of: FxHashMap<Box<str>, u32>,
    place: Vec<Option<Place>>,
    /// Cells in each group (a Leiden cluster, or a group given to the
    /// run), when the run kept them.
    pub cluster_sizes: Vec<usize>,
    /// Each group's name: `C0`, `C1`, … for Leiden clusters.
    pub cluster_names: Vec<String>,
    /// Cells that passed QC, in a group or not.
    pub n_cells: usize,
    /// Every gene the run placed, linked or not, by chromosome and TSS:
    /// the gene track of a locus.
    placed: Vec<(Box<str>, Tss)>,
    /// By chromosome (without `chr`): its placed peaks and genes, in order.
    by_chr: FxHashMap<Box<str>, Chrom>,
    /// The chromosomes end to end, as [`Genome::chroms`] has them, and
    /// where each starts (by its name in the run).
    chroms: Vec<(Box<str>, u64, u64)>,
    offset: FxHashMap<Box<str>, u64>,
    /// Each peak's accessibility, when the run kept it.
    rates: Option<Rates>,
    /// Each gene's summary, for the measure and summary last asked.
    summaries: Mutex<Option<Held>>,
    /// The genes' names as legume matches them across files, built at the
    /// first name not found as it is.
    gene_index: std::sync::OnceLock<genomic_data::name_matching::GeneIndex>,
}

/// Every gene's summary, and the measure and summary it is by.
type Held = (Measure, Summary, Arc<Summaries>);

/// Every gene's summary, and by [`Summary::Effect`] each call's standard
/// error (none for the genes that are not calls).
struct Summaries {
    value: Vec<f32>,
    call_se: Vec<Option<f32>>,
}

/// One chromosome's placed peaks (by start) and genes (by TSS).
#[derive(Default)]
struct Chrom {
    peaks: Vec<u32>,
    /// The longest peak's length, to find those reaching into a window.
    widest: i64,
    genes: Vec<usize>,
}

/// Each peak's accessibility in all the cells and in each cluster, by its
/// index in [`Run::peaks`].
struct Rates {
    all: Vec<f32>,
    clusters: Vec<Vec<f32>>,
}

impl Rates {
    /// Peak `p`'s rate in row `r`: 0 all the cells, `k + 1` cluster `k`.
    fn get(&self, p: u32, r: usize) -> f32 {
        let v = match r {
            0 => &self.all,
            r => &self.clusters[r - 1],
        };
        v.get(p as usize).copied().unwrap_or(0.0)
    }
}

/// A row of the locus figure: a peak-to-gene method's, all the cells or one
/// cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: String,
    /// Its cells, when known.
    pub cells: Option<usize>,
    /// A method's row: what its values are, and the least that counts.
    /// Its links are marginal, over all the cells.
    pub method: Option<RowMethod>,
    /// Its own scale (a method's row: 1 for a PIP, else its strongest);
    /// none: the embedding rows' shared one.
    pub scale: Option<f32>,
    /// Each link's value in this row, in [`Locus::links`] order: natto's
    /// PIP with its θ's sign.
    pub value: Vec<f32>,
    /// Each peak in the window's accessibility in this row, in
    /// [`Locus::peaks`] order.
    pub rate: Vec<f32>,
    /// The gene's ATAC side in this row: all its candidates' accessibility
    /// pooled through their gates (their ABC prior, by abc).
    pub activity: f32,
}

/// What a method's row of a locus holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowMethod {
    pub value: methods::Value,
    /// The least |value| drawn (see [`methods::Method`]).
    pub floor: f32,
}

impl Row {
    /// Under its label: its cells, or for a method's row, what its links
    /// are and the least drawn.
    #[must_use]
    pub fn sub_label(&self) -> String {
        match (&self.method, self.cells) {
            (Some(m), _) => m.value.floor_text(m.floor),
            (None, Some(n)) => format!("{n} cells"),
            (None, None) => String::new(),
        }
    }

    /// The scale its links are drawn on: its own, or `shared`, the
    /// embedding rows'.
    #[must_use]
    pub fn scale_or(&self, shared: f32) -> f32 {
        self.scale.unwrap_or(shared)
    }

    /// Whether its link `k` is drawn: past the row's floor, and at least
    /// `cutoff` of its strongest.
    #[must_use]
    pub fn draws(&self, k: usize, top: f32, cutoff: f32) -> bool {
        let v = self.value[k];
        let floor = self.method.map_or(0.0, |m| m.floor);
        super::figure::drawn(v, top, cutoff) && v.abs() >= floor
    }
}

/// What a locus with no embedding rows draws.
pub const MARGINAL: &str = "each method's links, over all the cells";

/// A gene's locus, as the figure draws it.
#[derive(Clone, Debug, PartialEq)]
pub struct Locus {
    pub gene: Box<str>,
    pub tss: Tss,
    /// The window shown, in bp on the gene's chromosome.
    pub lo: i64,
    pub hi: i64,
    /// What the embedding's rows are drawn by (never a method).
    pub measure: Measure,
    /// The gene's links with a place in the window.
    pub links: Vec<Link>,
    /// Every placed peak in the window.
    pub peaks: Vec<(Box<str>, Place)>,
    /// All the cells, then each cluster.
    pub rows: Vec<Row>,
    /// Placed genes with their TSS in the window, the gene itself included.
    pub genes: Vec<(Box<str>, i64)>,
    /// The linked genes before and after it along the chromosome, as
    /// [`Run::neighbour`] steps to them.
    pub steps: [Option<Box<str>>; 2],
}

impl Locus {
    /// Whether it has the embedding's rows, not only the methods'.
    #[must_use]
    pub fn has_embedding(&self) -> bool {
        self.rows.iter().any(|r| r.method.is_none())
    }
}

#[cfg(test)]
impl Locus {
    /// GENE1 at 50 kb on chr1, in a window from 0 to 100 kb, for tests:
    /// `links` as `(peak, start, score)` (a 500 bp peak, its gate and ABC
    /// prior the score, its corr 1), and `rows` as `(label, each link's
    /// value)`, each of 10 cells and activity 1.
    pub fn for_tests(links: &[(&str, i64, f32)], rows: &[(&str, &[f32])]) -> Self {
        let tss = 50_000;
        Locus {
            gene: "GENE1".into(),
            tss: Tss {
                chr: "chr1".into(),
                tss,
                inferred: false,
            },
            lo: 0,
            hi: 100_000,
            measure: Measure::Score,
            links: links
                .iter()
                .map(|&(peak, start, score)| Link {
                    peak: peak.into(),
                    place: Some(Place {
                        chr: "chr1".into(),
                        start,
                        end: start + 500,
                    }),
                    distance: (start + 250 - tss).abs(),
                    score,
                    gate: score,
                    corr: 1.0,
                    abc: score,
                    methods: Vec::new(),
                })
                .collect(),
            peaks: Vec::new(),
            rows: rows
                .iter()
                .map(|&(label, value)| Row {
                    label: label.into(),
                    cells: Some(10),
                    method: None,
                    scale: None,
                    value: value.to_vec(),
                    rate: Vec::new(),
                    activity: 1.0,
                })
                .collect(),
            genes: vec![("GENE1".into(), tss)],
            steps: [None, None],
        }
    }
}

pub use crate::embed_peak_to_gene::link_tables::prefix_of;

mod load;
pub mod methods;
mod query;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_names_its_run() {
        assert_eq!(prefix_of("out/embed_p2g.links.parquet"), "out/embed_p2g");
        assert_eq!(prefix_of("out/embed_p2g.peaks"), "out/embed_p2g");
        assert_eq!(prefix_of("out/embed_p2g"), "out/embed_p2g");
    }

    #[test]
    fn chromosomes_go_in_their_natural_order() {
        let mut c = vec!["chrX", "chr10", "chr2", "chrM", "chr1", "chrUn_gl1", "chrY"];
        c.sort_by_key(|c| chrom_order(c));
        assert_eq!(
            c,
            ["chr1", "chr2", "chr10", "chrX", "chrY", "chrM", "chrUn_gl1"]
        );
    }
    /// Three genes on one chromosome, gene 1 a call by effect.
    fn effects(bar_se: f32) -> Genome {
        Genome {
            chroms: vec![("1".into(), 0, 1_000)],
            points: vec![(0, 100, 0.9), (1, 500, -0.4), (2, 900, 0.05)],
            measure: Measure::Score,
            measure_name: "natto".into(),
            summary: Summary::Effect(CALL_CUTOFF),
            value: Some(methods::Value::Pip),
            calls: std::iter::once((1, 0.1)).collect(),
            bar_se,
        }
    }

    #[test]
    fn only_calls_are_named_and_their_bars_set_the_range() {
        let g = effects(1.0);
        let all: Vec<&(usize, u64, f32)> = g.points.iter().collect();
        // Gene 0 has the largest effect, but it is not a call.
        let named: Vec<usize> = g.best_first(&all).iter().map(|p| p.0).collect();
        assert_eq!(named, [1]);
        let (lo, hi) = g.value_range(&all);
        assert!(
            (lo + 0.5).abs() < 1e-6 && (hi - 0.9).abs() < 1e-6,
            "{lo} {hi}"
        );
        let (lo, _) = effects(BAR_SE_95).value_range(&all);
        assert!((lo + 0.4 + 0.196).abs() < 1e-6, "1.96 se below: {lo}");
    }
}
