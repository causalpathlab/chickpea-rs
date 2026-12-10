//! The baselines `peak-to-gene --baselines` scores beside the causal
//! fine-mapping, on its own pairs and cells, so any difference is the
//! estimator's:
//!
//! - `abc`: the pair's ABC contact share (distance alone), no data;
//! - `corr`: Pearson correlation over the cells of the gene's expression
//!   (`log1p` per 10^4) with the peak's counts; `z` is Fisher's
//!   `atanh(r) sqrt(n - 3)`;
//! - `corr-bg`: that correlation against a background, as Signac's
//!   `LinkPeaks`: `z = (r - mean) / sd` of the gene's correlations with
//!   peaks on other chromosomes matched on the cells they are open in and
//!   their width (Signac matches GC content too; there is no sequence here);
//! - `ols`: least squares of expression on the peak open or not (at its
//!   first break point) and the causal run's confounders `W`, with its Wald
//!   `z`: the same confounders and exposure, a parametric outcome model in
//!   place of the propensity-weighted contrast;
//! - `scarlink`: SCARlink's gene model ([`super::scarlink`]).
//!
//! A run's [`BaselineSetup`] makes each chromosome's [`Scorers`]: every
//! method with what it reads for that chromosome's genes.

use super::cell_counts::CellCounts;
use super::peak_exposures::SparseCounts;
use super::poisson_regression::SparseColumns;
use super::scarlink::{scarlink_gene, CellSplit};
use genomic_data::coordinates::{chr_stripped, PeakCoord};
use nalgebra::{DMatrix, DVector};
use statrs::statistics::Statistics;
use std::cell::OnceCell;

/// A baseline method.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Baseline {
    Abc,
    Corr,
    CorrBg,
    Ols,
    Scarlink,
}

impl Baseline {
    /// Its name, as the flag and the table have it.
    #[must_use]
    pub fn name(self) -> Box<str> {
        clap::ValueEnum::to_possible_value(&self)
            .expect("no variant is skipped")
            .get_name()
            .into()
    }
}

/// One method's scores of a gene's peaks.
#[derive(Debug, Clone)]
pub struct MethodScores {
    pub method: Baseline,
    /// Per peak: the method's score (`abc` share, `r`, OLS effect, mean
    /// absolute Shapley value) and its `z` (NaN for `abc`).
    pub score: Vec<f64>,
    pub z: Vec<f64>,
    /// The gene's fit: `scarlink`'s test Spearman correlation, else NaN.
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

/// What a run's baselines share over its chromosomes.
pub struct BaselineSetup {
    /// The methods asked for, each once, in order.
    methods: Vec<Baseline>,
    /// Per run peak: its site, when it is loaded, placed and open in some
    /// cell.
    sites: Vec<Option<Site>>,
    /// For `scarlink`.
    split: Option<CellSplit>,
    /// Background peaks per peak, for `corr-bg`.
    k: usize,
}

impl BaselineSetup {
    /// For `methods` (any order, repeats allowed) on the kept cells of
    /// `counts`, the run's peaks at `peak_rows` and `coords`; for
    /// `corr-bg`, an error unless each of `chrs` has `k` (at least 2) open
    /// peaks on the other chromosomes.
    pub fn new<'c>(
        methods: &[Baseline],
        counts: &CellCounts,
        (peak_rows, coords): (&[Option<usize>], &[Option<PeakCoord>]),
        chrs: impl Iterator<Item = &'c str>,
        (k, seed): (usize, u64),
    ) -> anyhow::Result<Self> {
        let mut methods = methods.to_vec();
        methods.sort_unstable();
        methods.dedup();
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
        if methods.contains(&Baseline::CorrBg) {
            anyhow::ensure!(k >= 2, "--background-peaks must be at least 2");
            let total = sites.iter().flatten().count();
            for chr in chrs {
                let own = sites.iter().flatten().filter(|s| &*s.chr == chr).count();
                anyhow::ensure!(
                    total - own >= k,
                    "corr-bg on {chr}: {} open peaks on other chromosomes for {k} background \
                     peaks (--background-peaks)",
                    total - own
                );
            }
        }
        let split = methods
            .contains(&Baseline::Scarlink)
            .then(|| CellSplit::new(counts.len(), seed));
        Ok(Self {
            methods,
            sites,
            split,
            k,
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.methods.is_empty()
    }

    /// Run peak `p`'s features (for `corr-bg`; zeros where it has none).
    #[must_use]
    pub fn features(&self, p: usize) -> PeakFeatures {
        self.sites[p].as_ref().map_or([0.0; 2], |s| s.features)
    }

    /// The scorers of the genes on `chr`, whose confounders are `w`.
    pub fn for_chromosome<'a>(
        &'a self,
        chr: &str,
        w: &DMatrix<f64>,
        counts: &'a CellCounts,
    ) -> anyhow::Result<Scorers<'a>> {
        let scorers = self
            .methods
            .iter()
            .map(|&m| {
                Ok(match m {
                    Baseline::Abc => Scorer::Abc,
                    Baseline::Corr => Scorer::Corr,
                    Baseline::CorrBg => Scorer::CorrBg(self.background_pool(chr, counts)?),
                    Baseline::Ols => Scorer::Ols(OlsBasis::new(w)),
                    Baseline::Scarlink => {
                        Scorer::Scarlink(self.split.as_ref().expect("made with scarlink"))
                    }
                })
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Scorers {
            scorers,
            atac_depth: counts.atac_depths(),
        })
    }

    /// `corr-bg`'s pool for the genes on `chr`: `POOL_PER_MATCH · k` of the
    /// sites on the other chromosomes, spread evenly over how many cells
    /// they are open in.
    fn background_pool(&self, chr: &str, counts: &CellCounts) -> anyhow::Result<BackgroundPool> {
        let mut others: Vec<&Site> = self
            .sites
            .iter()
            .flatten()
            .filter(|s| &*s.chr != chr)
            .collect();
        others.sort_by(|a, b| a.features[0].total_cmp(&b.features[0]));
        let m = others.len();
        let size = (POOL_PER_MATCH * self.k).min(m);
        let picked: Vec<&Site> = (0..size)
            .map(|i| others[(2 * i + 1) * m / (2 * size)])
            .collect();
        let rows: Vec<usize> = picked.iter().map(|s| s.row).collect();
        let features = picked.iter().map(|s| s.features).collect();
        Ok(BackgroundPool::new(counts.rows(&rows)?, features, self.k))
    }
}

/// Background peaks per peak times this many make a chromosome's pool.
const POOL_PER_MATCH: usize = 5;

/// A method, with what it reads for the genes of one chromosome.
enum Scorer<'a> {
    Abc,
    Corr,
    CorrBg(BackgroundPool),
    Ols(OlsBasis),
    Scarlink(&'a CellSplit),
}

impl Scorer<'_> {
    fn method(&self) -> Baseline {
        match self {
            Self::Abc => Baseline::Abc,
            Self::Corr => Baseline::Corr,
            Self::CorrBg(_) => Baseline::CorrBg,
            Self::Ols(_) => Baseline::Ols,
            Self::Scarlink(_) => Baseline::Scarlink,
        }
    }
}

/// Every method of a run, for the genes of one chromosome.
pub struct Scorers<'a> {
    scorers: Vec<Scorer<'a>>,
    /// Each cell's ATAC counts, for `scarlink`.
    atac_depth: &'a [f64],
}

/// One gene's data.
pub struct GeneData<'a> {
    /// `log1p` expression per 10^4, per cell.
    pub y_log: &'a [f64],
    /// Its peaks' counts, and per peak its ABC share, features and first
    /// break point.
    pub peaks: &'a [&'a SparseCounts],
    pub abc: &'a [f64],
    pub features: &'a [PeakFeatures],
    pub first_break: &'a [f64],
}

impl Scorers<'_> {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scorers.is_empty()
    }

    /// Every method on one gene (in the order of the methods).
    #[must_use]
    pub fn score_gene(&self, data: &GeneData) -> Vec<MethodScores> {
        let n = data.y_log.len();
        let nan = || vec![f64::NAN; data.peaks.len()];
        let centered = Centered::new(data.y_log);
        let corr = OnceCell::new();
        let corr = || -> Vec<f64> {
            corr.get_or_init(|| {
                data.peaks
                    .iter()
                    .map(|p| centered.pearson(p, sums(p)))
                    .collect::<Vec<f64>>()
            })
            .clone()
        };
        self.scorers
            .iter()
            .map(|scorer| {
                let (score, z, fit) = match scorer {
                    Scorer::Abc => (data.abc.to_vec(), nan(), f64::NAN),
                    Scorer::Corr => {
                        let r = corr();
                        let z = r.iter().map(|&r| fisher_z(r, n)).collect();
                        (r, z, f64::NAN)
                    }
                    Scorer::CorrBg(pool) => {
                        let r_pool: Vec<f64> = pool
                            .peaks
                            .iter()
                            .zip(&pool.sums)
                            .map(|(p, &s)| centered.pearson(p, s))
                            .collect();
                        let r = corr();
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
                            .zip(data.first_break)
                            .map(|(p, &tau)| {
                                let open: Vec<usize> = p
                                    .nonzeros()
                                    .filter(|&(_, v)| v >= tau)
                                    .map(|(i, _)| i)
                                    .collect();
                                let (t, se) = basis.effect(&open, &r_y, rss);
                                (t, if se > 0.0 { t / se } else { f64::NAN })
                            })
                            .unzip();
                        (theta, z, f64::NAN)
                    }
                    Scorer::Scarlink(split) => {
                        // counts per 10^4, back from log1p
                        let y: Vec<f64> = data.y_log.iter().map(|v| v.exp_m1()).collect();
                        let x = depth_scaled(data.peaks, self.atac_depth);
                        match scarlink_gene(&y, &x, split) {
                            Some(f) => (f.score, f.z, f.test_spearman),
                            None => (nan(), nan(), f64::NAN),
                        }
                    }
                };
                MethodScores {
                    method: scorer.method(),
                    score,
                    z,
                    fit,
                }
            })
            .collect()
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

/// The peaks `corr-bg` matches a peak's background from.
pub struct BackgroundPool {
    peaks: Vec<SparseCounts>,
    /// Per pool peak: sum and sum of squares of its counts.
    sums: Vec<(f64, f64)>,
    features: Vec<PeakFeatures>,
    /// Spread of each feature over the pool, to standardize distances.
    spread: [f64; 2],
    /// Background peaks per peak.
    k: usize,
}

impl BackgroundPool {
    /// From the pool's counts and features; `k` background peaks per peak.
    #[must_use]
    pub fn new(peaks: Vec<SparseCounts>, features: Vec<PeakFeatures>, k: usize) -> Self {
        let sums = peaks.iter().map(sums).collect();
        let spread = [0, 1].map(|f| {
            let sd = features.iter().map(|x| x[f]).population_std_dev();
            if sd > 0.0 {
                sd
            } else {
                1.0
            }
        });
        Self {
            peaks,
            sums,
            features,
            spread,
            k,
        }
    }

    /// The `k` (at most) pool peaks nearest `f`.
    fn matched(&self, f: PeakFeatures) -> Vec<usize> {
        let dist = |j: usize| -> f64 {
            (0..2)
                .map(|d| ((self.features[j][d] - f[d]) / self.spread[d]).powi(2))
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
