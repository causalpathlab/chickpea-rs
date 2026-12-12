//! Cells drawn from each cell group's real count distributions, with their
//! latent variance designed: depth, confounders, modality-only factors and
//! planted links, whose shares of every feature's latent variance sum to 1.
//!
//! Per cell `j`, of a group `k` drawn in the fit's proportions:
//!
//! ```text
//! (s_rna, s_atac) ~ N(0, [1 r_k; r_k 1])   the cell's depth coordinates
//! c, a, r, v ~ N(0, I)                     confounder, ATAC-only, RNA-only and covariate factors
//! peak p:  w_p = sqrt(h_c) l_p.c + sqrt(h_a) m_p.a + sqrt(h_v) k_p.v + sqrt(h_own) eps_p
//! gene g:  w_g = sqrt(h_c) l_g.c + sqrt(h_r) n_g.r + sqrt(h_v) k_g.v + sum_p b_gp w_p + sqrt(h_own) eps_g
//! z*_f = rho_fk s_f + sqrt(1 - rho_fk^2) w_f        s_f: f's modality's depth
//! count_f = G_fk^-1(Phi(z*_f))
//! ```
//!
//! `G_fk` is feature `f`'s count distribution in group `k` (a Poisson
//! mixture fitted to the reference), kept exactly: `z*` is standard normal
//! within every group. `l`, `m`, `n` are unit loadings. The confounders `c`
//! move peaks and genes. `a` moves peaks only: it moves no gene directly,
//! but through a linked gene's causal peaks it ties the gene to the other
//! peaks `a` moves, as linkage disequilibrium ties variants. `r` moves genes
//! only (adjusting for it removes noise). The covariate factors `v` are
//! confounders shaped like natto's covariates: each moves one covariate
//! gene set (cell cycle, mito, ...) and the peaks near its genes
//! (`super::covariate_confounders`). A linked gene's `b_gp`
//! ([`LatentPlan::new`]) give its peaks' depth-free latents `link_pve` of
//! its variance, within each group; its own noise `h_own` takes what is
//! left, so `w_g` has unit variance.

use super::planted_links::PlantedLink;
use data_beans::sim::copula::marginals::phi;
use data_beans::sim::copula::mixture::PoissonMixture;
use data_beans::sim::copula::mixture::Prepared;
use data_beans::sim::copula::GlobalCopulaFit;
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// A feature's count distribution and depth coupling in one cell group.
#[derive(Debug, Clone)]
pub struct GroupModel {
    /// Share of cells in the group.
    pub share: f64,
    /// Per feature: its count distribution in the group.
    pub marginals: Vec<PoissonMixture>,
    /// Per feature: its latent correlation with its modality's depth
    /// coordinate.
    pub depth_rho: Vec<f32>,
    /// Correlation of the RNA and ATAC depth coordinates.
    pub depth_corr: f64,
}

/// The cell groups of a fit: each feature's counts and depth coupling in
/// each group.
#[derive(Debug, Clone)]
pub struct JointModel {
    pub groups: Vec<GroupModel>,
}

impl JointModel {
    /// The groups of data-beans' copula fit (its latent factor is not used:
    /// the latent design sets how features co-vary within a group).
    #[must_use]
    pub fn from_fit(fit: GlobalCopulaFit) -> Self {
        let groups = fit
            .groups
            .into_iter()
            .map(|g| GroupModel {
                share: g.share,
                marginals: g.marginals,
                depth_rho: g.depth_rho,
                depth_corr: 1.0,
            })
            .collect();
        Self { groups }
    }

    fn total_share(&self) -> f64 {
        self.groups.iter().map(|g| g.share).sum()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Latent factors `u ~ N(0, I_q)` per cell that some features load on, each
/// by a unit vector `l_f`, carrying `pve` of its depth-free latent variance.
#[derive(Debug, Clone, Default)]
pub struct Factors {
    pve: f64,
    count: usize,
    /// Per feature, `sqrt(pve) l_f`; empty for a feature not on them.
    rows: Vec<Vec<f64>>,
}

impl Factors {
    /// Factors carrying `pve` of each feature's variance that `loadings`
    /// gives a unit loading (`None`: not on them).
    #[must_use]
    pub fn new(pve: f64, loadings: Vec<Option<Vec<f64>>>) -> Self {
        let count = loadings.iter().flatten().next().map_or(0, Vec::len);
        let rows = loadings
            .into_iter()
            .map(|l| l.map_or_else(Vec::new, |l| l.iter().map(|x| pve.sqrt() * x).collect()))
            .collect();
        Self { pve, count, rows }
    }

    /// `factors` factors carrying `pve` of each of `features` features'
    /// variance for which `on` holds, loadings drawn from `seed`.
    #[must_use]
    pub fn random(
        features: usize,
        factors: usize,
        pve: f64,
        seed: u64,
        on: impl Fn(usize) -> bool,
    ) -> Self {
        let loadings = (0..features)
            .map(|f| {
                (on(f) && factors > 0).then(|| {
                    let mut rng = StdRng::seed_from_u64(mix_seed(seed, f as u64));
                    unit_vector((0..factors).map(|_| standard_normal(&mut rng)).collect())
                })
            })
            .collect();
        Self::new(pve, loadings)
    }

    fn row(&self, f: usize) -> &[f64] {
        self.rows.get(f).map_or(&[], Vec::as_slice)
    }

    /// The share of feature `f`'s depth-free variance the factors carry.
    fn pve_of(&self, f: usize) -> f64 {
        if self.row(f).is_empty() {
            0.0
        } else {
            self.pve
        }
    }

    /// Feature `f`'s term at the factors `u`.
    fn term(&self, f: usize, u: &[f64]) -> f64 {
        dot(self.row(f), u)
    }

    /// The covariance the factors give features `f` and `g`.
    #[must_use]
    pub fn cov(&self, f: usize, g: usize) -> f64 {
        dot(self.row(f), self.row(g))
    }
}

/// `l` scaled to unit length (a zero vector stays zero).
#[must_use]
pub fn unit_vector(l: Vec<f64>) -> Vec<f64> {
    let norm = dot(&l, &l).sqrt().max(f64::MIN_POSITIVE);
    l.into_iter().map(|x| x / norm).collect()
}

/// The latent design within the groups: confounders on every feature they
/// load on, factors on peaks only and on genes only, and the share of a
/// linked gene's variance its causal peaks carry.
#[derive(Debug, Clone, Default)]
pub struct LatentDesign {
    pub confounders: Factors,
    pub atac_only: Factors,
    pub rna_only: Factors,
    /// Confounders shaped like the per-cell covariates: each on a covariate
    /// gene set's genes and the peaks near them.
    pub covariates: Factors,
    pub link_pve: f64,
}

impl LatentDesign {
    /// The covariance of peaks `p` and `q`'s depth-free latents (model
    /// features).
    fn peak_cov(&self, p: usize, q: usize) -> f64 {
        if p == q {
            1.0
        } else {
            self.confounders.cov(p, q) + self.atac_only.cov(p, q) + self.covariates.cov(p, q)
        }
    }

    /// The covariance of the confounder terms, covariates included, of
    /// features `f` and `g`.
    fn confounding_cov(&self, f: usize, g: usize) -> f64 {
        self.confounders.cov(f, g) + self.covariates.cov(f, g)
    }
}

/// A standard normal draw (Box–Muller).
fn standard_normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// A planted link with its effect: `beta`, its coefficient on the peak's
/// depth-free latent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkEffect {
    pub link: PlantedLink,
    pub beta: f64,
}

/// The parts of a feature's latent variance, summing to 1 (`overlap`: twice
/// the covariance of a linked gene's confounder term and its links').
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct VarianceShares {
    pub depth: f64,
    pub confounders: f64,
    pub covariates: f64,
    pub modality_only: f64,
    pub link: f64,
    pub overlap: f64,
    pub own: f64,
}

impl VarianceShares {
    fn parts(self) -> [f64; 7] {
        [
            self.depth,
            self.confounders,
            self.covariates,
            self.modality_only,
            self.link,
            self.overlap,
            self.own,
        ]
    }

    fn from_parts(
        [depth, confounders, covariates, modality_only, link, overlap, own]: [f64; 7],
    ) -> Self {
        Self {
            depth,
            confounders,
            covariates,
            modality_only,
            link,
            overlap,
            own,
        }
    }

    /// The sum of the shares: 1, up to rounding.
    #[must_use]
    pub fn total(self) -> f64 {
        self.parts().iter().sum()
    }

    fn scaled(self, w: f64) -> Self {
        Self::from_parts(self.parts().map(|x| w * x))
    }

    fn plus(self, o: Self) -> Self {
        let (a, b) = (self.parts(), o.parts());
        Self::from_parts(std::array::from_fn(|i| a[i] + b[i]))
    }

    /// The shares of a feature whose depth correlation is `rho`, from its
    /// depth-free shares.
    fn with_depth(self, rho: f64) -> Self {
        Self {
            depth: rho * rho,
            ..self.scaled(1.0 - rho * rho)
        }
    }
}

/// Mean variance shares over peaks, unlinked genes and linked genes, the
/// groups weighted by their shares.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct MeanShares {
    pub peaks: VarianceShares,
    pub unlinked_genes: VarianceShares,
    pub linked_genes: VarianceShares,
}

/// A linked gene's links at coefficients `t * sign`: their variance is
/// `t^2 var` and their overlap with its confounder term `2 t overlap`.
fn link_moments(design: &LatentDesign, gene: usize, peaks: &[(usize, f64)]) -> (f64, f64) {
    let var = peaks
        .iter()
        .flat_map(|&(p, s)| {
            peaks
                .iter()
                .map(move |&(q, r)| s * r * design.peak_cov(p, q))
        })
        .sum();
    let overlap = peaks
        .iter()
        .map(|&(p, s)| s * design.confounding_cov(gene, p))
        .sum();
    (var, overlap)
}

/// The model and design over a sample's genes and peaks (model features),
/// with the links' coefficients set: what every cell is drawn from.
pub struct LatentPlan<'a> {
    model: &'a JointModel,
    design: &'a LatentDesign,
    genes: &'a [usize],
    peaks: &'a [usize],
    links: Vec<LinkEffect>,
    /// Per gene: its links as (position in `peaks`, coefficient).
    gene_links: Vec<Vec<(usize, f64)>>,
    /// Per feature of the sample (genes, then peaks): its depth-free shares,
    /// and the SD of its own noise.
    shares: Vec<VarianceShares>,
    own_sd: Vec<f64>,
}

impl<'a> LatentPlan<'a> {
    /// The plan of `model` and `design` over `genes` and `peaks`, with
    /// `links` (indices into them, by sign) at their coefficients: a gene's
    /// links carry `link_pve` of its variance, or less where its shares
    /// would pass 1 (their overlap with its confounder term counted). A
    /// link left with no effect (`link_pve` 0, or its gene's peaks' latents
    /// cancelling) is not planted.
    #[must_use]
    pub fn new(
        model: &'a JointModel,
        design: &'a LatentDesign,
        genes: &'a [usize],
        peaks: &'a [usize],
        links: &[PlantedLink],
    ) -> Self {
        let mut by_gene: Vec<Vec<&PlantedLink>> = vec![Vec::new(); genes.len()];
        for l in links {
            by_gene[l.gene].push(l);
        }
        let mut effects = Vec::new();
        let mut gene_links = Vec::with_capacity(genes.len());
        let mut shares = Vec::with_capacity(genes.len() + peaks.len());
        for (&g, own) in genes.iter().zip(&by_gene) {
            let signed: Vec<(usize, f64)> = own.iter().map(|l| (peaks[l.peak], l.sign())).collect();
            let (var, overlap) = link_moments(design, g, &signed);
            let conf = design.confounders.pve_of(g);
            let covariates = design.covariates.pve_of(g);
            let rna = design.rna_only.pve_of(g);
            let room = (1.0 - conf - covariates - rna).max(0.0);
            let t = if var > 1e-12 && design.link_pve > 0.0 {
                let most = (-overlap + (overlap * overlap + var * room).sqrt()) / var;
                (design.link_pve / var).sqrt().min(most)
            } else {
                0.0
            };
            let mut mine = Vec::new();
            if t > 0.0 {
                for l in own {
                    let beta = l.sign() * t;
                    effects.push(LinkEffect { link: **l, beta });
                    mine.push((l.peak, beta));
                }
            }
            let (link, overlap) = if t > 0.0 {
                (t * t * var, 2.0 * t * overlap)
            } else {
                (0.0, 0.0)
            };
            shares.push(VarianceShares {
                confounders: conf,
                covariates,
                modality_only: rna,
                link,
                overlap,
                // at least 0, as t is capped (up to rounding)
                own: (room - link - overlap).max(0.0),
                ..VarianceShares::default()
            });
            gene_links.push(mine);
        }
        for &p in peaks {
            let conf = design.confounders.pve_of(p);
            let covariates = design.covariates.pve_of(p);
            let atac = design.atac_only.pve_of(p);
            shares.push(VarianceShares {
                confounders: conf,
                covariates,
                modality_only: atac,
                own: (1.0 - conf - covariates - atac).max(0.0),
                ..VarianceShares::default()
            });
        }
        let own_sd = shares.iter().map(|s| s.own.sqrt()).collect();
        Self {
            model,
            design,
            genes,
            peaks,
            links: effects,
            gene_links,
            shares,
            own_sd,
        }
    }

    /// The planted links with an effect, and their coefficients.
    #[must_use]
    pub fn links(&self) -> &[LinkEffect] {
        &self.links
    }

    /// Mean shares of the features' latent variance, depth included.
    #[must_use]
    pub fn mean_shares(&self) -> MeanShares {
        let ng = self.genes.len();
        let total = self.model.total_share();
        let mut sums = [VarianceShares::default(); 3];
        let mut counts = [0_usize; 3];
        for (i, &f) in self.genes.iter().chain(self.peaks).enumerate() {
            let kind = match (i < ng, i < ng && !self.gene_links[i].is_empty()) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            };
            let mean = self
                .model
                .groups
                .iter()
                .fold(VarianceShares::default(), |acc, grp| {
                    let rho = f64::from(grp.depth_rho[f]);
                    acc.plus(self.shares[i].with_depth(rho).scaled(grp.share / total))
                });
            sums[kind] = sums[kind].plus(mean);
            counts[kind] += 1;
        }
        let [peaks, unlinked_genes, linked_genes] =
            std::array::from_fn(|k| sums[k].scaled(1.0 / counts[k].max(1) as f64));
        MeanShares {
            peaks,
            unlinked_genes,
            linked_genes,
        }
    }
}

/// What a cell's peaks and genes share: its group, its RNA and ATAC depth
/// coordinates, the confounder factors, and the factors that move one
/// modality only. Given the group, depths and confounders, a null gene is
/// independent of every peak; given the ATAC-only factors too, a linked
/// gene is independent of every peak but its causal ones.
#[derive(Debug, Clone)]
pub struct TrueConfounders {
    pub group: usize,
    pub depth: [f64; 2],
    pub confounders: Vec<f64>,
    pub atac_only: Vec<f64>,
    pub rna_only: Vec<f64>,
    /// The covariate factors, one per covariate gene set.
    pub covariates: Vec<f64>,
}

/// Salt of the covariate factors' draws: a stream of their own, so a run
/// with none draws every other value as before.
const COVARIATE_SALT: u64 = 0x00C0_7A41;

/// One cell's draws: its confounders, and the depth-free latent of each
/// gene then each peak.
struct CellDraw {
    confounders: TrueConfounders,
    latent: Vec<f64>,
}

/// Cell `j`'s draws, from the seed mixed with `j`: the same every time it is
/// drawn.
fn draw_cell(plan: &LatentPlan, seed: u64, j: usize) -> CellDraw {
    let (model, d) = (plan.model, plan.design);
    let mut rng = StdRng::seed_from_u64(mix_seed(seed, j as u64));
    let pick: f64 = rng.random::<f64>() * model.total_share();
    let mut group = model.groups.len() - 1;
    let mut acc = 0.0;
    for (k, g) in model.groups.iter().enumerate() {
        acc += g.share;
        if pick < acc {
            group = k;
            break;
        }
    }
    let r = model.groups[group].depth_corr.clamp(-1.0, 1.0);
    let rna = standard_normal(&mut rng);
    let depth = [
        rna,
        r * rna + (1.0 - r * r).sqrt() * standard_normal(&mut rng),
    ];
    let mut factors =
        |f: &Factors| -> Vec<f64> { (0..f.count).map(|_| standard_normal(&mut rng)).collect() };
    let (c, a, r) = (
        factors(&d.confounders),
        factors(&d.atac_only),
        factors(&d.rna_only),
    );
    let mut covariate_rng =
        StdRng::seed_from_u64(mix_seed(mix_seed(seed, j as u64), COVARIATE_SALT));
    let v: Vec<f64> = (0..d.covariates.count)
        .map(|_| standard_normal(&mut covariate_rng))
        .collect();
    let ng = plan.genes.len();
    let mut latent = vec![0.0; ng + plan.peaks.len()];
    for (i, &p) in plan.peaks.iter().enumerate() {
        latent[ng + i] = d.confounders.term(p, &c)
            + d.covariates.term(p, &v)
            + d.atac_only.term(p, &a)
            + plan.own_sd[ng + i] * standard_normal(&mut rng);
    }
    for (i, &g) in plan.genes.iter().enumerate() {
        let linked: f64 = plan.gene_links[i]
            .iter()
            .map(|&(p, b)| b * latent[ng + p])
            .sum();
        latent[i] = d.confounders.term(g, &c)
            + d.covariates.term(g, &v)
            + d.rna_only.term(g, &r)
            + linked
            + plan.own_sd[i] * standard_normal(&mut rng);
    }
    CellDraw {
        confounders: TrueConfounders {
            group,
            depth,
            confounders: c,
            atac_only: a,
            rna_only: r,
            covariates: v,
        },
        latent,
    }
}

/// A mixture's largest rate a count table is built for; past it, counts
/// are drawn by walking the CDF (a table would be long).
const TABLE_MAX_RATE: f64 = 1000.0;

/// How a feature's counts in a group are drawn from a quantile: its CDF
/// table, or a walk up its CDF.
enum CountDraw {
    Table(Vec<f64>),
    Walk(Prepared),
}

impl CountDraw {
    fn of(m: &PoissonMixture) -> Self {
        let prepared = m.prepare();
        if m.rates.iter().all(|&r| r <= TABLE_MAX_RATE) {
            Self::Table(prepared.cdf_table(1.0))
        } else {
            Self::Walk(prepared)
        }
    }

    /// `min { x : F(x) >= u }`.
    fn count(&self, u: f64) -> u32 {
        match self {
            Self::Table(t) => t.partition_point(|&f| f < u) as u32,
            Self::Walk(p) => p.inverse_cdf(u, 1.0),
        }
    }
}

/// Nonzero counts as `(row, cell, count)`.
pub type Triplets = Vec<(u64, u64, f32)>;

/// Simulated cells: RNA counts (rows: `genes`), ATAC counts (rows:
/// `peaks`), and each cell's true confounders.
pub struct Sample {
    pub rna: Triplets,
    pub atac: Triplets,
    pub confounders: Vec<TrueConfounders>,
}

/// `n_cells` cells of `plan`. Cell `j` draws from the seed mixed with `j`.
#[must_use]
pub fn sample_cells(plan: &LatentPlan, n_cells: usize, seed: u64) -> Sample {
    let model = plan.model;
    let ng = plan.genes.len();
    let features: Vec<usize> = plan.genes.iter().chain(plan.peaks).copied().collect();
    // per group, per feature: how its counts are drawn, its depth
    // correlation and the latent's weight beside it
    let per_group: Vec<Vec<(CountDraw, f64, f64)>> = model
        .groups
        .par_iter()
        .map(|grp| {
            features
                .iter()
                .map(|&f| {
                    let rho = f64::from(grp.depth_rho[f]);
                    let free = (1.0 - rho * rho).max(0.0).sqrt();
                    (CountDraw::of(&grp.marginals[f]), rho, free)
                })
                .collect()
        })
        .collect();
    let cells: Vec<(TrueConfounders, Triplets, Triplets)> = (0..n_cells)
        .into_par_iter()
        .map(|j| {
            let cell = draw_cell(plan, seed, j);
            let draws = &per_group[cell.confounders.group];
            let (mut rna, mut atac) = (Vec::new(), Vec::new());
            for (i, (draw, rho, free)) in draws.iter().enumerate() {
                let depth = cell.confounders.depth[usize::from(i >= ng)];
                let count = draw.count(phi(rho * depth + free * cell.latent[i]));
                if count > 0 {
                    let v = count as f32;
                    if i < ng {
                        rna.push((i as u64, j as u64, v));
                    } else {
                        atac.push(((i - ng) as u64, j as u64, v));
                    }
                }
            }
            (cell.confounders, rna, atac)
        })
        .collect();
    let mut sample = Sample {
        rna: Vec::with_capacity(cells.iter().map(|c| c.1.len()).sum()),
        atac: Vec::with_capacity(cells.iter().map(|c| c.2.len()).sum()),
        confounders: Vec::with_capacity(n_cells),
    };
    for (confounders, rna, atac) in cells {
        sample.confounders.push(confounders);
        sample.rna.extend(rna);
        sample.atac.extend(atac);
    }
    sample
}

#[cfg(test)]
mod tests;
