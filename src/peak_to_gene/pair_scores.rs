//! The methods of `peak-to-gene` other than natto, each scoring every cis
//! pair of a gene from the same cells:
//!
//! - `archr`: ArchR's `addPeak2GeneLinks`: Pearson correlation of the
//!   gene's and the peak's normalized counts over kNN groups of cells in
//!   ArchR's IterativeLSI (`archr_iterative_lsi`, `archr_lsi_clusters`,
//!   `archr_knn_groups`), its t test and, over every pair, its FDR;
//! - `abc`: the pair's ABC contact share among the gene's cis candidates
//!   (distance alone, ABC's `(max(d, 5 kb) + 1)^-1.024`), no data;
//! - `corr`: Pearson correlation over the cells of the gene's expression
//!   (`log1p` per 10^4) with the peak's counts; `z` is Fisher's
//!   `atanh(r) sqrt(n - 3)`;
//! - `corr-bg`: that correlation against a background, as Signac's
//!   `LinkPeaks`: `z = (r - mean) / sd` of the gene's correlations with
//!   200 peaks on other chromosomes drawn as Signac draws them, matched on
//!   total count and width (`signac_background`; Signac matches GC content
//!   too, and there is no sequence here). As Signac, only peaks and genes
//!   nonzero in more than `min.cells` cells are tested, and a gene with
//!   fewer than two such peaks is not;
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
mod archr_iterative_lsi;
mod archr_knn_groups;
mod archr_lsi_clusters;
mod archr_statistics;
mod poisson_regression;
mod run;
mod scarlink;
mod signac_background;
mod snapatac2_elastic_net;
mod snapatac_logistic_regression;
mod sparse_columns;

pub(crate) use scarlink::pearson_dense;

use super::cell_counts::CellCounts;
use super::peak_exposures::SparseCounts;
use super::run::Prepared;
use archr_iterative_lsi::archr_iterative_lsi;
use archr_knn_groups::{ArchrGroups, PairColumns};
use genomic_data::coordinates::chr_stripped;
use legume_numeric::matrix::rand_util::mix_seed;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::SeedableRng;
pub use run::{
    links_table, method_of, outputs_of, read_links, run_scored, CorrBgArgs, OlsArgs,
    ScoredMethodArgs,
};
use rustc_hash::FxHashMap;
use scarlink::{scarlink_gene, CellSplit};
use signac_background::{SignacBackground, SignacPeak};
pub use signac_background::{SIGNAC_BACKGROUND_PEAKS, SIGNAC_MIN_CELLS};
use snapatac2_elastic_net::snapatac2_gene_scores;
use snapatac_logistic_regression::{make_binary_outlier_cutoff, snapatac_gene_scores};
use sparse_columns::SparseColumns;
use statrs::statistics::Statistics;

/// A method that scores pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoredMethod {
    Abc,
    Archr,
    Corr,
    CorrBg,
    Ols,
    Scarlink,
    SnapAtac,
    SnapAtac2,
}

impl ScoredMethod {
    /// Every one, in the order `peak-to-gene` lists them.
    pub const ALL: [Self; 8] = [
        Self::Scarlink,
        Self::SnapAtac,
        Self::SnapAtac2,
        Self::Archr,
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
            Self::Archr => "archr",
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
    /// `scarlink`'s `z` is its score standardized per gene), `archr`'s by
    /// its positive correlation (ArchR calls a link only past a positive
    /// cut-off), the two-sided
    /// tests' by `z`, and `snapatac`'s one-sided test
    /// by its positive `z` (SnapATAC sets p to 1 where z < 0).
    #[must_use]
    pub fn links_called_by(self) -> LinkCalledBy {
        match self {
            Self::Abc | Self::Scarlink | Self::SnapAtac2 => LinkCalledBy::Score,
            Self::Archr => LinkCalledBy::PositiveScore,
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
            Self::Abc
            | Self::Archr
            | Self::Corr
            | Self::CorrBg
            | Self::Scarlink
            | Self::SnapAtac2 => false,
        }
    }

    /// Whether it fits each gene's model, and so has the gene's `fit`
    /// (`scarlink`'s held-out Spearman, `snapatac2`'s R²).
    #[must_use]
    pub fn has_gene_fit(self) -> bool {
        match self {
            Self::Scarlink | Self::SnapAtac2 => true,
            Self::Abc | Self::Archr | Self::Corr | Self::CorrBg | Self::Ols | Self::SnapAtac => {
                false
            }
        }
    }
}

/// What a scored method's links are called by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkCalledBy {
    /// The pair's score, ranked within its gene.
    Score,
    /// The pair's score where positive, else 0: `archr`'s correlation.
    PositiveScore,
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
            Self::PositiveScore if score < 0.0 => 0.0,
            Self::PositiveScore => score,
            Self::TwoSidedZ => z,
            Self::PositiveZ if z < 0.0 => 0.0,
            Self::PositiveZ => z,
        }
    }
}

/// A method's scores of a gene's pairs.
#[derive(Debug, Clone)]
pub struct PairScores {
    /// Per pair: the method's score (`abc` share, `r` over cells or, for
    /// `archr`, over kNN groups, OLS effect, mean
    /// absolute Shapley value, logistic coefficient, elastic-net
    /// coefficient) and its `z` (NaN for `abc` and `snapatac2`).
    pub score: Vec<f64>,
    pub z: Vec<f64>,
    /// The gene's fit: `scarlink`'s test Spearman correlation,
    /// `snapatac2`'s R² on its cells, else NaN.
    pub fit: f64,
}

/// A peak's features Signac matches background peaks on: its total count
/// and its width.
pub type PeakFeatures = [f64; 2];

/// A run peak that is loaded, placed and open in some cell: its row, its
/// chromosome (`chr` dropped), its width and the cells it is open in.
struct Site {
    row: usize,
    chr: Box<str>,
    width: f64,
    open: f64,
}

/// `corr-bg`'s settings: Signac's `n_sample` and `min.cells`.
#[derive(Debug, Clone, Copy)]
pub struct SignacParams {
    pub background_peaks: usize,
    pub min_cells: usize,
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
    /// For `corr-bg`.
    signac: Option<SignacParams>,
    /// For `archr`: its kNN groups.
    archr: Option<ArchrGroups>,
    seed: u64,
    /// `corr-bg`'s tested peaks over the genome, read once: each
    /// chromosome's background is drawn from those on the others.
    pool: Vec<SignacPeak>,
    /// Per run peak, its index in `pool` when it is tested.
    pool_of: Vec<Option<u32>>,
}

impl MethodSetup {
    /// For `method` on the run `p` prepared; for `corr-bg`, an error unless
    /// each of its chromosomes has 2 tested peaks on the others; for
    /// `archr`, its groups.
    pub(in crate::peak_to_gene) fn new(
        method: ScoredMethod,
        p: &Prepared,
        signac: Option<SignacParams>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let (counts, peak_rows) = (p.counts, p.peak_rows);
        let chrs = p.by_chr.keys().copied();
        let sites: Vec<Option<Site>> = peak_rows
            .iter()
            .zip(p.coords)
            .map(|(r, c)| {
                let (row, c) = ((*r)?, c.as_ref()?);
                let open = counts.open_cells(row);
                (open > 0.0).then(|| Site {
                    row,
                    chr: chr_stripped(&c.chr).into(),
                    width: (c.end - c.start) as f64,
                    open,
                })
            })
            .collect();
        let (mut pool, mut pool_of) = (Vec::new(), vec![None; sites.len()]);
        if method == ScoredMethod::CorrBg {
            let signac = signac.expect("corr-bg's arguments give its settings");
            anyhow::ensure!(
                signac.background_peaks >= 2,
                "--background-peaks must be at least 2"
            );
            // Signac's min.cells: tested, and drawn on, past it
            let tested: Vec<(usize, &Site)> = sites
                .iter()
                .enumerate()
                .filter_map(|(p, s)| s.as_ref().map(|s| (p, s)))
                .filter(|(_, s)| s.open > signac.min_cells as f64)
                .collect();
            for chr in chrs {
                let others = tested.iter().filter(|(_, s)| &*s.chr != chr).count();
                anyhow::ensure!(
                    others >= 2,
                    "corr-bg on {chr}: {others} peaks on other chromosomes are open \
                     in more than {} cells (--min-cells); at least 2 are needed",
                    signac.min_cells
                );
                // as Signac's MatchRegionStats, with a warning
                if others < signac.background_peaks {
                    log::warn!(
                        "corr-bg on {chr}: {others} candidate background peaks, \
                         fewer than --background-peaks {}: each pair draws them all",
                        signac.background_peaks
                    );
                }
            }
            let rows: Vec<usize> = tested.iter().map(|(_, s)| s.row).collect();
            for ((p, s), c) in tested.iter().zip(counts.rows(&rows)?) {
                pool_of[*p] = Some(pool.len() as u32);
                let sums = sums(&c);
                pool.push(SignacPeak {
                    features: [sums.0, s.width],
                    counts: c,
                    sums,
                    chr: s.chr.clone(),
                });
            }
        }
        let split = (method == ScoredMethod::Scarlink).then(|| CellSplit::new(counts.len(), seed));
        // `makeBinary` takes it over the whole peak matrix
        let make_binary_cutoff = (method == ScoredMethod::SnapAtac)
            .then(|| {
                let rows: Vec<usize> = peak_rows.iter().flatten().copied().collect();
                make_binary_outlier_cutoff(counts, &rows)
            })
            .transpose()?;
        let archr = if method == ScoredMethod::Archr {
            let rows: Vec<usize> = peak_rows.iter().flatten().copied().collect();
            let reduced = archr_iterative_lsi(counts, &rows, &p.cell_samples, seed)?;
            Some(ArchrGroups::new(
                counts,
                &reduced,
                (p.gene_rows, peak_rows),
                seed,
            )?)
        } else {
            None
        };
        Ok(Self {
            method,
            sites,
            split,
            make_binary_cutoff,
            signac,
            archr,
            seed,
            pool,
            pool_of,
        })
    }

    /// Whether run peak `p` is open in some cell (and placed): a pair it
    /// is in is scored.
    #[must_use]
    pub fn is_open(&self, p: usize) -> bool {
        self.sites[p].is_some()
    }

    /// For `archr`, over every scored pair (run gene, run peak,
    /// correlation): the FDR, the variance quantiles and ArchR's call.
    #[must_use]
    pub fn archr_columns(
        &self,
        pairs: impl Iterator<Item = (usize, usize, f64)>,
    ) -> Option<PairColumns> {
        self.archr
            .as_ref()
            .map(|a| a.pair_columns(&pairs.collect::<Vec<_>>()))
    }

    /// Run peak `p`'s features when `corr-bg` tests it.
    #[must_use]
    pub fn features(&self, p: usize) -> Option<PeakFeatures> {
        self.pool_of[p].map(|i| self.pool[i as usize].features)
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
            ScoredMethod::Archr => Scorer::Archr(self.archr.as_ref().expect("made for archr")),
            ScoredMethod::Corr => Scorer::Corr,
            ScoredMethod::CorrBg => {
                let signac = self.signac.expect("made for corr-bg");
                Scorer::CorrBg {
                    background: Box::new(SignacBackground::new(
                        self.pool.iter().filter(|p| &*p.chr != chr).collect(),
                        signac.background_peaks,
                    )),
                    min_cells: signac.min_cells,
                    seed: self.seed,
                }
            }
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
}

/// A method, with what it reads for the genes of one chromosome.
pub enum Scorer<'a> {
    Abc,
    Archr(&'a ArchrGroups),
    Corr,
    CorrBg {
        background: Box<SignacBackground<'a>>,
        /// Signac's `min.cells`, for the gene.
        min_cells: usize,
        /// The run's: each gene's draws are seeded by it and the gene.
        seed: u64,
    },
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
    /// Its index among the run's genes.
    pub gene: usize,
    /// `log1p` expression per 10^4, per cell.
    pub y_log: &'a [f64],
    /// Its counts (`None` for abc).
    pub expression: Option<&'a SparseCounts>,
    /// Its peaks' counts, and per peak its ABC share and, when `corr-bg`
    /// tests it, its features.
    pub peaks: &'a [&'a SparseCounts],
    pub abc: &'a [f64],
    pub features: &'a [Option<PeakFeatures>],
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
            Scorer::Archr(groups) => {
                let gene = data.expression.expect("archr reads the gene's counts");
                let (r, z) = groups.score_gene(gene, data.peaks);
                (r, z, f64::NAN)
            }
            Scorer::Corr => {
                let r = corr(&Centered::new(data.y_log));
                let z = r.iter().map(|&r| fisher_z(r, n)).collect();
                (r, z, f64::NAN)
            }
            Scorer::CorrBg {
                background,
                min_cells,
                seed,
            } => {
                let centered = Centered::new(data.y_log);
                let r = corr(&centered);
                // Signac tests a gene nonzero in more than min.cells cells
                // with at least 2 tested peaks
                let nonzero = data.y_log.iter().filter(|&&v| v != 0.0).count();
                let tested = data.features.iter().flatten().count();
                let z = if nonzero > *min_cells && tested >= 2 {
                    let mut rng = StdRng::seed_from_u64(mix_seed(*seed, data.gene as u64));
                    let mut r_of: FxHashMap<usize, f64> = FxHashMap::default();
                    r.iter()
                        .zip(data.features)
                        .map(|(&r, f)| {
                            let Some(f) = f else { return f64::NAN };
                            let bg: Vec<f64> = background
                                .draw(*f, &mut rng)
                                .into_iter()
                                .map(|i| {
                                    *r_of.entry(i).or_insert_with(|| {
                                        let p = background.peaks()[i];
                                        centered.pearson(&p.counts, p.sums)
                                    })
                                })
                                .collect();
                            background_z(r, &bg)
                        })
                        .collect()
                } else {
                    nan()
                };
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

/// `(r - mean) / sd` of the background correlations `bg` (their finite
/// values, `sd` the sample's); NaN with fewer than two.
fn background_z(r: f64, bg: &[f64]) -> f64 {
    let bg: Vec<f64> = bg.iter().copied().filter(|v| v.is_finite()).collect();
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
