//! The methods of `peak-to-gene` other than natto, each scoring every cis
//! pair of a gene from the same cells:
//!
//! - `abc`: the pair's ABC contact share among the gene's cis candidates
//!   (distance alone), no data;
//! - `corr`: Pearson correlation over the cells of the gene's expression
//!   (`log1p` per 10^4) with the peak's counts; `z` is Fisher's
//!   `atanh(r) sqrt(n - 3)`;
//! - `corr-bg`: that correlation against a background, as Signac's
//!   `LinkPeaks`: `z = (r - mean) / sd` of the gene's correlations with
//!   peaks on other chromosomes matched on the cells they are open in and
//!   their width (Signac matches GC content too; there is no sequence here);
//! - `ols`: least squares of expression on the peak open or not, with an
//!   intercept (and with `--adjust` the confounders `W`, as natto adjusts
//!   for them), and its Wald `z`;
//! - `scarlink`: SCARlink's gene model (`scarlink`);
//! - `snapatac`: SnapATAC's logistic regression of each peak, binarized, on
//!   expression (`snapatac_logistic_regression`), and its Wald `z`;
//! - `snapatac2`: SnapATAC2's elastic net of expression on every cis peak
//!   at once (`snapatac2_elastic_net`), and the gene's R²; no `z`.
//!
//! `scarlink` and `snapatac2` fit each gene by FISTA
//! (`accelerated_proximal_gradient`).
//!
//! A run's [`MethodSetup`] makes each chromosome's [`Scorer`]: the method
//! with what it reads for that chromosome's genes.

mod accelerated_proximal_gradient;
mod poisson_regression;
mod run;
mod scarlink;
mod snapatac2_elastic_net;
mod snapatac_logistic_regression;
mod sparse_columns;

pub(crate) use scarlink::pearson_dense;

use super::cell_counts::CellCounts;
use super::peak_exposures::SparseCounts;
use genomic_data::coordinates::{chr_stripped, PeakCoord};
use nalgebra::{DMatrix, DVector};
pub use run::{
    links_table, method_of, outputs_of, read_links, run_scored, CorrBgArgs, OlsArgs,
    ScoredMethodArgs,
};
use rustc_hash::FxHashMap;
use scarlink::{scarlink_gene, CellSplit};
use snapatac2_elastic_net::snapatac2_gene_scores;
use snapatac_logistic_regression::{make_binary_outlier_cutoff, snapatac_gene_scores};
use sparse_columns::SparseColumns;
use statrs::statistics::Statistics;

/// A method that scores pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoredMethod {
    Abc,
    Corr,
    CorrBg,
    Ols,
    Scarlink,
    SnapAtac,
    SnapAtac2,
}

impl ScoredMethod {
    /// Every one, in the order `peak-to-gene` lists them.
    pub const ALL: [Self; 7] = [
        Self::Scarlink,
        Self::SnapAtac,
        Self::SnapAtac2,
        Self::Ols,
        Self::Corr,
        Self::CorrBg,
        Self::Abc,
    ];

    /// The one whose subcommand is `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }

    /// Its subcommand.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Abc => "abc",
            Self::Corr => "corr",
            Self::CorrBg => "corr-bg",
            Self::Ols => "ols",
            Self::Scarlink => "scarlink",
            Self::SnapAtac => "snapatac",
            Self::SnapAtac2 => "snapatac2",
        }
    }

    /// Its files' stem: `{out}.{stem}_links.parquet`, `{out}.{stem}.run.json`
    /// (its name, `_` for `-`).
    #[must_use]
    pub fn stem(self) -> &'static str {
        match self {
            Self::CorrBg => "corr_bg",
            m => m.name(),
        }
    }

    /// What its links are called by: `abc`'s, `scarlink`'s and
    /// `snapatac2`'s by score (`abc` and `snapatac2` have no `z`, and
    /// `scarlink`'s is its score standardized per gene), the two-sided
    /// tests' by `z`, and `snapatac`'s one-sided test
    /// by its positive `z` (SnapATAC sets p to 1 where z < 0).
    #[must_use]
    pub fn links_called_by(self) -> LinkCalledBy {
        match self {
            Self::Abc | Self::Scarlink | Self::SnapAtac2 => LinkCalledBy::Score,
            Self::Corr | Self::CorrBg | Self::Ols => LinkCalledBy::TwoSidedZ,
            Self::SnapAtac => LinkCalledBy::PositiveZ,
        }
    }

    /// Whether its `score` is a coefficient with a Wald `z`, `score / z`
    /// then its standard error (`snapatac2`'s coefficient has no `z`).
    #[must_use]
    pub fn score_has_standard_error(self) -> bool {
        match self {
            Self::Ols | Self::SnapAtac => true,
            Self::Abc | Self::Corr | Self::CorrBg | Self::Scarlink | Self::SnapAtac2 => false,
        }
    }

    /// Whether it fits each gene's model, and so has the gene's `fit`
    /// (`scarlink`'s held-out Spearman, `snapatac2`'s R²).
    #[must_use]
    pub fn has_gene_fit(self) -> bool {
        match self {
            Self::Scarlink | Self::SnapAtac2 => true,
            Self::Abc | Self::Corr | Self::CorrBg | Self::Ols | Self::SnapAtac => false,
        }
    }
}

/// What a scored method's links are called by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkCalledBy {
    /// The pair's score, ranked within its gene.
    Score,
    /// The pair's `z`, either sign.
    TwoSidedZ,
    /// The pair's `z` where positive, else 0: a one-sided test.
    PositiveZ,
}

impl LinkCalledBy {
    /// The value a pair with `score` and `z` is called by.
    #[must_use]
    pub fn link_value(self, score: f64, z: f64) -> f64 {
        match self {
            Self::Score => score,
            Self::TwoSidedZ => z,
            Self::PositiveZ if z < 0.0 => 0.0,
            Self::PositiveZ => z,
        }
    }
}

/// A method's scores of a gene's pairs.
#[derive(Debug, Clone)]
pub struct PairScores {
    /// Per pair: the method's score (`abc` share, `r`, OLS effect, mean
    /// absolute Shapley value, logistic coefficient, elastic-net
    /// coefficient) and its `z` (NaN for `abc` and `snapatac2`).
    pub score: Vec<f64>,
    pub z: Vec<f64>,
    /// The gene's fit: `scarlink`'s test Spearman correlation,
    /// `snapatac2`'s R² on its cells, else NaN.
    pub fit: f64,
}

/// A peak's features background peaks are matched on: `ln(1 + cells open)`
/// and `ln(width)`.
pub type PeakFeatures = [f64; 2];

/// A peak `corr-bg` may draw on: its row, its chromosome (`chr` dropped)
/// and its features.
struct Site {
    row: usize,
    chr: Box<str>,
    features: PeakFeatures,
}

/// What a run's method shares over its chromosomes.
pub struct MethodSetup {
    method: ScoredMethod,
    /// Per run peak: its site, when it is loaded, placed and open in some
    /// cell.
    sites: Vec<Option<Site>>,
    /// For `scarlink`.
    split: Option<CellSplit>,
    /// For `snapatac`: `makeBinary`'s cutoff over every peak's counts.
    make_binary_cutoff: Option<f64>,
    /// Background peaks per peak, for `corr-bg`.
    k: usize,
    /// `corr-bg`'s pool for the genome, read once: each chromosome's pool
    /// is it less its own peaks.
    pool: Vec<PoolPeak>,
}

impl MethodSetup {
    /// For `method` on the kept cells of `counts`, the run's peaks at
    /// `peak_rows` and `coords`; for `corr-bg`, an error unless each of
    /// `chrs` has `k` (at least 2) open peaks on the other chromosomes.
    pub fn new<'c>(
        method: ScoredMethod,
        counts: &CellCounts,
        (peak_rows, coords): (&[Option<usize>], &[Option<PeakCoord>]),
        chrs: impl Iterator<Item = &'c str>,
        (k, seed): (usize, u64),
    ) -> anyhow::Result<Self> {
        let sites: Vec<Option<Site>> = peak_rows
            .iter()
            .zip(coords)
            .map(|(r, c)| {
                let (row, c) = ((*r)?, c.as_ref()?);
                let open = counts.open_cells(row);
                (open > 0.0).then(|| Site {
                    row,
                    chr: chr_stripped(&c.chr).into(),
                    features: [open.ln_1p(), ((c.end - c.start).max(1) as f64).ln()],
                })
            })
            .collect();
        let mut pool = Vec::new();
        if method == ScoredMethod::CorrBg {
            anyhow::ensure!(k >= 2, "--background-peaks must be at least 2");
            let total = sites.iter().flatten().count();
            let own = per_chromosome(sites.iter().flatten());
            // per chromosome, the pool it needs: POOL_PER_MATCH · k peaks on
            // the others, or all of them
            let mut wants = Vec::new();
            for chr in chrs {
                let others = total - own.get(chr).copied().unwrap_or(0);
                anyhow::ensure!(
                    others >= k,
                    "corr-bg on {chr}: {others} open peaks on other chromosomes for {k} \
                     background peaks (--background-peaks)"
                );
                wants.push((chr, (POOL_PER_MATCH * k).min(others)));
            }
            let picked = genome_pool(&sites, &wants);
            let rows: Vec<usize> = picked.iter().map(|s| s.row).collect();
            pool = picked
                .iter()
                .zip(counts.rows(&rows)?)
                .map(|(s, c)| PoolPeak::new(c, s))
                .collect();
        }
        let split = (method == ScoredMethod::Scarlink).then(|| CellSplit::new(counts.len(), seed));
        // `makeBinary` takes it over the whole peak matrix
        let make_binary_cutoff = (method == ScoredMethod::SnapAtac)
            .then(|| {
                let rows: Vec<usize> = peak_rows.iter().flatten().copied().collect();
                make_binary_outlier_cutoff(counts, &rows)
            })
            .transpose()?;
        Ok(Self {
            method,
            sites,
            split,
            make_binary_cutoff,
            k,
            pool,
        })
    }

    /// Whether run peak `p` is open in some cell (and placed): a pair it
    /// is in is scored.
    #[must_use]
    pub fn is_open(&self, p: usize) -> bool {
        self.sites[p].is_some()
    }

    /// Run peak `p`'s features (for `corr-bg`; zeros where it has none).
    #[must_use]
    pub fn features(&self, p: usize) -> PeakFeatures {
        self.sites[p].as_ref().map_or([0.0; 2], |s| s.features)
    }

    /// The scorer of the genes on `chr`, whose confounders are `w` (for
    /// `ols` with `--adjust`).
    pub fn for_chromosome<'a>(
        &'a self,
        chr: &str,
        w: Option<&DMatrix<f64>>,
        counts: &'a CellCounts,
    ) -> anyhow::Result<Scorer<'a>> {
        Ok(match self.method {
            ScoredMethod::Abc => Scorer::Abc,
            ScoredMethod::Corr => Scorer::Corr,
            ScoredMethod::CorrBg => Scorer::CorrBg(self.background_pool(chr)),
            // an intercept alone, unless asked to adjust
            ScoredMethod::Ols => Scorer::Ols(match w {
                Some(w) => OlsBasis::new(w),
                None => OlsBasis::new(&DMatrix::zeros(counts.len(), 0)),
            }),
            ScoredMethod::Scarlink => Scorer::Scarlink {
                split: self.split.as_ref().expect("made for scarlink"),
                atac_depth: counts.atac_depths(),
            },
            ScoredMethod::SnapAtac => {
                Scorer::SnapAtac(self.make_binary_cutoff.expect("made for snapatac"))
            }
            ScoredMethod::SnapAtac2 => Scorer::SnapAtac2,
        })
    }

    /// `corr-bg`'s pool for the genes on `chr`: the genome's less the
    /// peaks on `chr`.
    fn background_pool(&self, chr: &str) -> BackgroundPool<'_> {
        let peaks = self.pool.iter().filter(|p| &*p.chr != chr).collect();
        BackgroundPool::new(peaks, self.k)
    }
}

/// `corr-bg`'s pool for the genome: the open peaks among `sites` spread
/// evenly over how many cells they are open in, enough to leave each
/// chromosome of `wants` its want of peaks on the others. It starts at the
/// largest want and at most doubles until then (all peaks, at most).
fn genome_pool<'s>(sites: &'s [Option<Site>], wants: &[(&str, usize)]) -> Vec<&'s Site> {
    let mut ranked: Vec<&Site> = sites.iter().flatten().collect();
    ranked.sort_by(|a, b| a.features[0].total_cmp(&b.features[0]));
    let m = ranked.len();
    let most = wants.iter().map(|&(_, w)| w).max().unwrap_or(0);
    let mut size = most.min(m);
    loop {
        let picked: Vec<&Site> = (0..size)
            .map(|i| ranked[(2 * i + 1) * m / (2 * size)])
            .collect();
        let own = per_chromosome(picked.iter().copied());
        // how far short the chromosome shortest of its want is
        let short = wants
            .iter()
            .map(|&(chr, want)| {
                let have = size - own.get(chr).copied().unwrap_or(0);
                want as f64 / have.max(1) as f64
            })
            .fold(1.0, f64::max);
        if short <= 1.0 || size == m {
            return picked;
        }
        size = ((size as f64 * short.min(2.0)).ceil() as usize).min(m);
    }
}

/// How many of `sites` lie on each chromosome.
fn per_chromosome<'s>(sites: impl Iterator<Item = &'s Site>) -> FxHashMap<&'s str, usize> {
    let mut n = FxHashMap::default();
    for s in sites {
        *n.entry(&*s.chr).or_default() += 1;
    }
    n
}

/// Background peaks per peak times this many: the least pool a chromosome
/// gets (all the other chromosomes' open peaks, if fewer).
const POOL_PER_MATCH: usize = 5;

/// A method, with what it reads for the genes of one chromosome.
pub enum Scorer<'a> {
    Abc,
    Corr,
    CorrBg(BackgroundPool<'a>),
    Ols(OlsBasis),
    Scarlink {
        split: &'a CellSplit,
        /// Each cell's ATAC counts.
        atac_depth: &'a [f64],
    },
    /// `makeBinary`'s cutoff: counts above it are set to 0.
    SnapAtac(f64),
    SnapAtac2,
}

/// One gene's data: for abc its ABC shares alone (`y_log` and `peaks`
/// empty).
pub struct GeneData<'a> {
    /// `log1p` expression per 10^4, per cell.
    pub y_log: &'a [f64],
    /// Its peaks' counts, and per peak its ABC share and features.
    pub peaks: &'a [&'a SparseCounts],
    pub abc: &'a [f64],
    pub features: &'a [PeakFeatures],
}

impl Scorer<'_> {
    /// The scores of one gene's pairs.
    #[must_use]
    pub fn score_gene(&self, data: &GeneData) -> PairScores {
        let n = data.y_log.len();
        // one per pair: abc reads no counts, so its `peaks` are empty
        let nan = || vec![f64::NAN; data.abc.len()];
        let corr = |centered: &Centered| -> Vec<f64> {
            data.peaks
                .iter()
                .map(|p| centered.pearson(p, sums(p)))
                .collect()
        };
        let (score, z, fit) = match self {
            Scorer::Abc => (data.abc.to_vec(), nan(), f64::NAN),
            Scorer::Corr => {
                let r = corr(&Centered::new(data.y_log));
                let z = r.iter().map(|&r| fisher_z(r, n)).collect();
                (r, z, f64::NAN)
            }
            Scorer::CorrBg(pool) => {
                let centered = Centered::new(data.y_log);
                let r_pool: Vec<f64> = pool
                    .peaks
                    .iter()
                    .map(|p| centered.pearson(&p.counts, p.sums))
                    .collect();
                let r = corr(&centered);
                let z = r
                    .iter()
                    .zip(data.features)
                    .map(|(&r, &f)| background_z(r, &pool.matched(f), &r_pool))
                    .collect();
                (r, z, f64::NAN)
            }
            Scorer::Ols(basis) => {
                let r_y = basis.residual(data.y_log);
                let rss: f64 = r_y.iter().map(|v| v * v).sum();
                let (theta, z) = data
                    .peaks
                    .iter()
                    .map(|p| {
                        // open: at least one count, natto's first break point
                        let open: Vec<usize> = p
                            .nonzeros()
                            .filter(|&(_, v)| v >= 1.0)
                            .map(|(i, _)| i)
                            .collect();
                        let (t, se) = basis.effect(&open, &r_y, rss);
                        (t, if se > 0.0 { t / se } else { f64::NAN })
                    })
                    .unzip();
                (theta, z, f64::NAN)
            }
            Scorer::Scarlink { split, atac_depth } => {
                // counts per 10^4, back from log1p
                let y: Vec<f64> = data.y_log.iter().map(|v| v.exp_m1()).collect();
                let x = depth_scaled(data.peaks, atac_depth);
                match scarlink_gene(&y, &x, split) {
                    Some(f) => (f.score, f.z, f.test_spearman),
                    None => (nan(), nan(), f64::NAN),
                }
            }
            Scorer::SnapAtac(cutoff) => {
                let (beta, z) = snapatac_gene_scores(data.y_log, data.peaks, *cutoff);
                (beta, z, f64::NAN)
            }
            Scorer::SnapAtac2 => {
                let (coef, r_squared) = snapatac2_gene_scores(data.y_log, data.peaks);
                (coef, nan(), r_squared)
            }
        };
        PairScores { score, z, fit }
    }
}

/// The least-squares basis of `[1, W]`: an orthonormal basis `Q` of its
/// columns, held as `Q^T` (rank × cells) so a cell's row is contiguous.
pub struct OlsBasis {
    qt: DMatrix<f64>,
}

impl OlsBasis {
    /// From the confounders `w` (cells × q); directions with an eigenvalue
    /// of the Gram matrix of `[1, W]` below `1e-10` of the largest are
    /// dropped. `[1, W]` itself is never built.
    #[must_use]
    pub fn new(w: &DMatrix<f64>) -> Self {
        let (n, q) = w.shape();
        let mut gram = DMatrix::<f64>::zeros(q + 1, q + 1);
        gram[(0, 0)] = n as f64;
        for j in 0..q {
            let s = w.column(j).sum();
            gram[(0, j + 1)] = s;
            gram[(j + 1, 0)] = s;
        }
        gram.view_mut((1, 1), (q, q)).copy_from(&w.tr_mul(w));
        let eig = gram.symmetric_eigen();
        let top = eig.eigenvalues.iter().fold(0.0_f64, |a, &v| a.max(v));
        let keep: Vec<usize> = (0..=q)
            .filter(|&k| eig.eigenvalues[k] > 1e-10 * top)
            .collect();
        // Q = [1, W] V L^{-1/2}, row by row
        let v = DMatrix::from_fn(q + 1, keep.len(), |j, k| {
            eig.eigenvectors[(j, keep[k])] / eig.eigenvalues[keep[k]].sqrt()
        });
        let qt = DMatrix::from_fn(keep.len(), n, |k, i| {
            v[(0, k)] + (0..q).map(|j| w[(i, j)] * v[(j + 1, k)]).sum::<f64>()
        });
        Self { qt }
    }

    fn rank(&self) -> usize {
        self.qt.nrows()
    }

    /// `y` less its projection on `[1, W]`.
    fn residual(&self, y: &[f64]) -> Vec<f64> {
        let c = &self.qt * DVector::from_column_slice(y);
        let fitted = self.qt.tr_mul(&c);
        y.iter().zip(fitted.iter()).map(|(a, b)| a - b).collect()
    }

    /// The effect of the binary exposure open at `cells` on `y`, whose
    /// residual is `r_y` (with `rss` its sum of squares), adjusted for
    /// `[1, W]`: `(theta, se)`, NaN when the exposure lies in their span,
    /// and `se` NaN with no residual degrees of freedom.
    fn effect(&self, cells: &[usize], r_y: &[f64], rss: f64) -> (f64, f64) {
        let n = r_y.len();
        let mut qx = vec![0.0; self.rank()];
        for &i in cells {
            qx.iter_mut()
                .zip(self.qt.column(i).iter())
                .for_each(|(a, b)| *a += b);
        }
        let xx = cells.len() as f64 - qx.iter().map(|v| v * v).sum::<f64>();
        if xx <= 1e-9 * cells.len().max(1) as f64 {
            return (f64::NAN, f64::NAN);
        }
        // r_y is orthogonal to [1, W], so <r_x, r_y> = <x, r_y>
        let xy: f64 = cells.iter().map(|&i| r_y[i]).sum();
        let theta = xy / xx;
        let df = n as f64 - self.rank() as f64 - 1.0;
        if df <= 0.0 {
            return (theta, f64::NAN);
        }
        let sigma2 = ((rss - theta * xy) / df).max(0.0);
        (theta, (sigma2 / xx).sqrt())
    }
}

/// A peak of `corr-bg`'s pool: its counts, their sum and sum of squares,
/// and its chromosome and features.
pub struct PoolPeak {
    counts: SparseCounts,
    sums: (f64, f64),
    chr: Box<str>,
    features: PeakFeatures,
}

impl PoolPeak {
    /// The peak at `site`, whose counts are `counts`.
    fn new(counts: SparseCounts, site: &Site) -> Self {
        let sums = sums(&counts);
        Self {
            counts,
            sums,
            chr: site.chr.clone(),
            features: site.features,
        }
    }
}

/// The background one chromosome's pairs are set against: pool peaks on
/// the other chromosomes, each pair matched to the `k` nearest it.
pub struct BackgroundPool<'a> {
    peaks: Vec<&'a PoolPeak>,
    /// Spread of each feature over the pool, to standardize distances.
    spread: [f64; 2],
    /// Background peaks per peak.
    k: usize,
}

impl<'a> BackgroundPool<'a> {
    /// From the pool's peaks; `k` background peaks per peak.
    #[must_use]
    pub fn new(peaks: Vec<&'a PoolPeak>, k: usize) -> Self {
        let spread = [0, 1].map(|f| {
            let sd = peaks.iter().map(|p| p.features[f]).population_std_dev();
            if sd > 0.0 {
                sd
            } else {
                1.0
            }
        });
        Self { peaks, spread, k }
    }

    /// The `k` (at most) pool peaks nearest `f`.
    fn matched(&self, f: PeakFeatures) -> Vec<usize> {
        let dist = |j: usize| -> f64 {
            (0..2)
                .map(|d| ((self.peaks[j].features[d] - f[d]) / self.spread[d]).powi(2))
                .sum()
        };
        let mut idx: Vec<usize> = (0..self.peaks.len()).collect();
        let k = self.k.min(idx.len());
        if k < idx.len() {
            idx.select_nth_unstable_by(k, |&a, &b| dist(a).total_cmp(&dist(b)));
            idx.truncate(k);
        }
        idx
    }
}

/// A gene's expression, centered, with its sum of squares: what every
/// correlation with it reads.
struct Centered<'a> {
    y: &'a [f64],
    mean: f64,
    ss: f64,
}

impl<'a> Centered<'a> {
    fn new(y: &'a [f64]) -> Self {
        let mean = y.mean();
        let ss = y.iter().map(|v| (v - mean).powi(2)).sum();
        Self { y, mean, ss }
    }

    /// Pearson correlation with a sparse row whose counts sum to `s` with
    /// squares `q`; NaN with no spread.
    fn pearson(&self, x: &SparseCounts, (s, q): (f64, f64)) -> f64 {
        let n = self.y.len() as f64;
        let sxy: f64 = x.nonzeros().map(|(i, v)| v * self.y[i]).sum();
        let cov = sxy - s * self.mean;
        let sxx = q - s * s / n;
        if sxx > 0.0 && self.ss > 0.0 {
            cov / (sxx * self.ss).sqrt()
        } else {
            f64::NAN
        }
    }
}

/// A row's sum and sum of squares.
fn sums(x: &SparseCounts) -> (f64, f64) {
    x.nonzeros()
        .fold((0.0, 0.0), |(s, q), (_, v)| (s + v, q + v * v))
}

/// Fisher's `atanh(r) sqrt(n - 3)`; NaN with 3 cells or fewer, or where
/// `|r|` is 1 (no spread left to test against).
fn fisher_z(r: f64, n: usize) -> f64 {
    if n > 3 && r.abs() < 1.0 {
        r.atanh() * (n as f64 - 3.0).sqrt()
    } else {
        f64::NAN
    }
}

/// `(r - mean) / sd` of the background correlations `r_pool[matched]`
/// (their finite values); NaN with fewer than two.
fn background_z(r: f64, matched: &[usize], r_pool: &[f64]) -> f64 {
    let bg: Vec<f64> = matched
        .iter()
        .map(|&j| r_pool[j])
        .filter(|v| v.is_finite())
        .collect();
    let sd = bg.iter().std_dev();
    if sd > 0.0 {
        (r - bg.iter().mean()) / sd
    } else {
        f64::NAN
    }
}

/// The peaks' counts, each cell's over its ATAC depth (0 where it has
/// none), as sparse columns.
fn depth_scaled(peaks: &[&SparseCounts], depth: &[f64]) -> SparseColumns {
    let cols = peaks
        .iter()
        .map(|p| {
            p.nonzeros()
                .filter(|&(i, _)| depth[i] > 0.0)
                .map(|(i, v)| (i as u32, v / depth[i]))
                .unzip()
        })
        .collect();
    SparseColumns {
        n: depth.len(),
        cols,
    }
}

#[cfg(test)]
mod tests;
