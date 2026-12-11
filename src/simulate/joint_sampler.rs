//! Cells drawn from a joint copula over genes and peaks, with planted links.
//!
//! Per cell `j`, of a group `k` drawn in the fit's proportions:
//!
//! ```text
//! (s_rna, s_atac) ~ N(0, [1 r_k; r_k 1])   the cell's depth coordinates
//! e   = F eta + ridge eps           the latent, shared factors over the
//!                                   copula's features, iid N(0, 1) elsewhere
//! z*_f = rho_fk s_f + sqrt(1 - rho_fk^2) e_f    s_f: f's modality's depth
//! peak p:  D_pj = G_pk^-1(Phi(z*_p))
//! gene g:  Y_gj = G_gk^-1(Phi(z*_g); rates x exp(sum_p beta_gp x_pj - c_g))
//! ```
//!
//! `G_fk` is feature `f`'s count distribution in group `k`, a Poisson
//! mixture; `x_pj` is peak `p`'s latent accessibility in cell `j`
//! ([`latent_accessibility`]): its depth-free openness, put on one standard
//! normal scale over every cell, so a peak more open in one cell type is
//! more open there in `x` too. `c_g` centres the gene's multiplier over
//! every simulated cell, so a link keeps the gene's mean: the cells are
//! drawn twice with the same seeds, first for `c`, then for the counts.

use super::planted_links::PlantedLink;
use data_beans::sim::copula::gaussian::CopulaCovariance;
use data_beans::sim::copula::marginals::{inv_phi, phi};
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

/// A continuous cell state within the cell groups: `u ~ N(0, I_q)` per
/// cell, on which every feature loads by a fixed unit vector `l_f`, so
/// feature `f`'s depth-free latent is `sqrt(1 - share) e_f + sqrt(share)
/// l_f . u`, still standard normal. It confounds every peak and gene within
/// a group, as cell-type labels cannot adjust for.
#[derive(Debug, Clone, Default)]
pub struct CellState {
    /// Share of each feature's latent variance the state carries.
    pub share: f64,
    /// Per feature, its unit loading over the `q` state factors.
    pub loadings: Vec<Vec<f64>>,
}

impl CellState {
    /// `factors` state factors carrying `share` of every one of `features`
    /// features' latent variance, loadings drawn from `seed`.
    #[must_use]
    pub fn random(features: usize, factors: usize, share: f64, seed: u64) -> Self {
        let loadings = (0..features)
            .map(|f| {
                let mut rng = StdRng::seed_from_u64(mix_seed(seed, f as u64));
                let l: Vec<f64> = (0..factors).map(|_| standard_normal(&mut rng)).collect();
                let norm = l
                    .iter()
                    .map(|x| x * x)
                    .sum::<f64>()
                    .sqrt()
                    .max(f64::MIN_POSITIVE);
                l.into_iter().map(|x| x / norm).collect()
            })
            .collect();
        Self { share, loadings }
    }

    fn factors(&self) -> usize {
        self.loadings.first().map_or(0, Vec::len)
    }
}

/// What the sampler needs of a fit: the groups, the latent factor over
/// the copula's features (`hvg_pos[f]`: feature `f`'s row in it), and the
/// cell state.
#[derive(Debug, Clone)]
pub struct JointModel {
    pub groups: Vec<GroupModel>,
    pub copula: CopulaCovariance,
    pub hvg_pos: Vec<Option<u32>>,
    pub state: CellState,
}

impl JointModel {
    /// The model of data-beans' copula fit, whose features share one depth
    /// coordinate.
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
        Self {
            groups,
            copula: fit.copula,
            hvg_pos: fit.hvg_pos,
            state: CellState::default(),
        }
    }
}

/// Peak `f`'s latent accessibility in a cell of group `k` whose depth-free
/// latent is at quantile `u`: the rate `u` falls on in the group's
/// distribution, ranked among every cell's (the groups pooled in their
/// shares; within a rate shared by many cells, by where `u` falls in it),
/// as a standard normal score.
#[must_use]
pub fn latent_accessibility(model: &JointModel, f: usize, k: usize, u: f64) -> f64 {
    let own = &model.groups[k].marginals[f];
    let mut atoms: Vec<(f64, f64)> = own
        .rates
        .iter()
        .copied()
        .zip(own.weights.iter().copied())
        .collect();
    atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
    // the rate `u` falls on, and where in its mass
    let mut below = 0.0;
    let (mut rate, mut within) = (0.0, 0.5);
    for (i, &(r, w)) in atoms.iter().enumerate() {
        if u < below + w || i + 1 == atoms.len() {
            rate = r;
            within = if w > 0.0 {
                ((u - below) / w).clamp(0.0, 1.0)
            } else {
                0.5
            };
            break;
        }
        below += w;
    }
    // that rate's rank among every cell's
    let (mut score, mut total) = (0.0, 0.0);
    for group in &model.groups {
        let m = &group.marginals[f];
        let (mut less, mut equal) = (0.0, 0.0);
        for (&r, &w) in m.rates.iter().zip(&m.weights) {
            if r < rate {
                less += w;
            } else if r == rate {
                equal += w;
            }
        }
        score += group.share * (less + within * equal);
        total += group.share;
    }
    inv_phi((score / total).clamp(SCORE_EDGE, 1.0 - SCORE_EDGE))
}

/// Population ranks are kept this far from 0 and 1, so a score is finite.
const SCORE_EDGE: f64 = 1e-9;

/// A standard normal draw (Box–Muller).
fn standard_normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// What a cell's peaks and genes share, the confounders of every peak and
/// gene: its group, its RNA and ATAC depth coordinates, the copula's shared
/// factors `eta`, and its cell state. Given them, a peak and a gene are
/// independent but for a planted link.
#[derive(Debug, Clone)]
pub struct TrueConfounders {
    pub group: usize,
    pub depth: [f64; 2],
    pub eta: Vec<f64>,
    pub state: Vec<f64>,
}

/// One cell's draws: its confounders, and the depth-free latent of each
/// feature asked for.
struct CellDraw {
    confounders: TrueConfounders,
    latent: Vec<f64>,
}

/// Cell `j`'s draws for `features`, from the seed mixed with `j`: the same
/// every time it is drawn.
fn draw_cell(model: &JointModel, features: &[usize], seed: u64, j: usize) -> CellDraw {
    let mut rng = StdRng::seed_from_u64(mix_seed(seed, j as u64));
    let pick: f64 = rng.random::<f64>() * model.groups.iter().map(|g| g.share).sum::<f64>();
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
    // e = F eta + ridge eps over the copula's features, as data-beans
    // samples it, with eta kept
    let copula = &model.copula;
    let eta: Vec<f64> = (0..copula.factor.ncols())
        .map(|_| standard_normal(&mut rng))
        .collect();
    let state: Vec<f64> = (0..model.state.factors())
        .map(|_| standard_normal(&mut rng))
        .collect();
    let (own, by_state) = ((1.0 - model.state.share).sqrt(), model.state.share.sqrt());
    let latent = features
        .iter()
        .map(|&f| {
            let e = match model.hvg_pos[f] {
                Some(h) => {
                    let h = h as usize;
                    let shared: f64 = (0..eta.len())
                        .map(|r| f64::from(copula.factor[(h, r)]) * eta[r])
                        .sum();
                    shared + f64::from(copula.ridge_sd[h]) * standard_normal(&mut rng)
                }
                None => standard_normal(&mut rng),
            };
            match model.state.loadings.get(f) {
                Some(l) => {
                    own * e + by_state * l.iter().zip(&state).map(|(a, b)| a * b).sum::<f64>()
                }
                None => e,
            }
        })
        .collect();
    CellDraw {
        confounders: TrueConfounders {
            group,
            depth,
            eta,
            state,
        },
        latent,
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

/// `n_cells` cells of `model`, its features `genes` as RNA and `peaks` as
/// ATAC, with `links` (indices into `genes` and `peaks`) planted. Cell `j`
/// draws from the seed mixed with `j`.
#[must_use]
pub fn sample_cells(
    model: &JointModel,
    genes: &[usize],
    peaks: &[usize],
    links: &[PlantedLink],
    n_cells: usize,
    seed: u64,
) -> Sample {
    // genes first, then peaks: the order every cell draws its latents in
    let features: Vec<usize> = genes.iter().chain(peaks).copied().collect();
    let ng = genes.len();
    let mut by_gene: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ng];
    for l in links {
        by_gene[l.gene].push((l.peak, l.beta));
    }
    let linked: Vec<usize> = (0..ng).filter(|&g| !by_gene[g].is_empty()).collect();
    // pass 1: each linked gene's log multiplier per cell, and its centre
    let log_scale: Vec<Vec<f64>> = (0..n_cells)
        .into_par_iter()
        .map(|j| {
            let cell = draw_cell(model, &features, seed, j);
            linked
                .iter()
                .map(|&g| {
                    by_gene[g]
                        .iter()
                        .map(|&(p, beta)| {
                            let u = phi(cell.latent[ng + p]);
                            beta * latent_accessibility(model, peaks[p], cell.confounders.group, u)
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let centre: Vec<f64> = (0..linked.len())
        .map(|i| {
            let top = log_scale
                .iter()
                .map(|c| c[i])
                .fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = log_scale.iter().map(|c| (c[i] - top).exp()).sum();
            top + (sum / n_cells.max(1) as f64).ln()
        })
        .collect();
    let mut scale_at = vec![None; ng];
    for (i, &g) in linked.iter().enumerate() {
        scale_at[g] = Some(i);
    }
    // pass 2: the counts
    let prepared: Vec<Vec<Prepared>> = model
        .groups
        .iter()
        .map(|grp| {
            features
                .iter()
                .map(|&f| grp.marginals[f].prepare())
                .collect()
        })
        .collect();
    let cells: Vec<(TrueConfounders, Triplets, Triplets)> = (0..n_cells)
        .into_par_iter()
        .map(|j| {
            let cell = draw_cell(model, &features, seed, j);
            let grp = &model.groups[cell.confounders.group];
            let (mut rna, mut atac) = (Vec::new(), Vec::new());
            for (i, &f) in features.iter().enumerate() {
                let rho = f64::from(grp.depth_rho[f]);
                let depth = cell.confounders.depth[usize::from(i >= ng)];
                let z = rho * depth + (1.0 - rho * rho).max(0.0).sqrt() * cell.latent[i];
                let scale = match scale_at.get(i).copied().flatten() {
                    Some(s) => (log_scale[j][s] - centre[s]).exp(),
                    None => 1.0,
                };
                let count = prepared[cell.confounders.group][i].inverse_cdf(phi(z), scale);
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
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    fn mixture(rates: &[f64], weights: &[f64]) -> PoissonMixture {
        PoissonMixture {
            rates: rates.to_vec(),
            weights: weights.to_vec(),
        }
    }

    /// One group over `marginals`, every feature in a one-factor copula with
    /// loading `load`, no depth coupling.
    fn one_group(marginals: Vec<PoissonMixture>, load: f32) -> JointModel {
        let n = marginals.len();
        JointModel {
            groups: vec![GroupModel {
                share: 1.0,
                marginals,
                depth_rho: vec![0.0; n],
                depth_corr: 1.0,
            }],
            copula: CopulaCovariance {
                factor: DMatrix::from_element(n, 1, load),
                ridge_sd: DVector::from_element(n, (1.0 - load * load).sqrt()),
            },
            hvg_pos: (0..n as u32).map(Some).collect(),
            state: CellState::default(),
        }
    }

    fn spread() -> PoissonMixture {
        mixture(&[0.2, 1.0, 4.0, 12.0], &[0.4, 0.3, 0.2, 0.1])
    }

    /// Per row of `rows`, its counts over `n` cells.
    fn dense(t: &Triplets, rows: usize, n: usize) -> Vec<Vec<f64>> {
        let mut m = vec![vec![0.0; n]; rows];
        for &(r, c, v) in t {
            m[r as usize][c as usize] = f64::from(v);
        }
        m
    }

    use crate::peak_to_gene::pair_scores::pearson_dense as corr;

    fn mean(a: &[f64]) -> f64 {
        a.iter().sum::<f64>() / a.len() as f64
    }

    fn link(gene: usize, peak: usize, beta: f64) -> PlantedLink {
        PlantedLink {
            gene,
            peak,
            distance: 0,
            beta,
        }
    }

    #[test]
    fn a_shared_factor_confounds_a_peak_and_a_gene() {
        // features: 0 a peak, 1 a gene; no link between them
        let n = 4000;
        let count_corr = |load: f32| {
            let model = one_group(vec![spread(), spread()], load);
            let s = sample_cells(&model, &[1], &[0], &[], n, 1);
            let (rna, atac) = (dense(&s.rna, 1, n), dense(&s.atac, 1, n));
            corr(&rna[0], &atac[0])
        };
        assert!(count_corr(0.8) > 0.2, "confounded {}", count_corr(0.8));
        assert!(
            count_corr(0.0).abs() < 0.05,
            "independent {}",
            count_corr(0.0)
        );
    }

    #[test]
    fn a_cell_state_confounds_a_peak_and_a_gene_within_a_group() {
        // features: 0 a peak, 1 a gene; one group, no link, no copula factor
        let n = 4000;
        let count_corr = |share: f64| {
            let mut model = one_group(vec![spread(), spread()], 0.0);
            model.state = CellState {
                share,
                loadings: vec![vec![1.0], vec![1.0]],
            };
            let s = sample_cells(&model, &[1], &[0], &[], n, 4);
            let (rna, atac) = (dense(&s.rna, 1, n), dense(&s.atac, 1, n));
            assert!(s.confounders.iter().all(|c| c.state.len() == 1));
            corr(&rna[0], &atac[0])
        };
        assert!(count_corr(0.5) > 0.2, "confounded {}", count_corr(0.5));
        assert!(count_corr(0.0).abs() < 0.05, "none {}", count_corr(0.0));
    }

    #[test]
    fn random_state_loadings_are_unit_vectors() {
        let state = CellState::random(50, 3, 0.2, 7);
        assert_eq!(state.loadings.len(), 50);
        for l in &state.loadings {
            let norm: f64 = l.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-12 && l.len() == 3);
        }
    }

    #[test]
    fn a_planted_link_moves_its_gene_alone() {
        // features: 0 a peak; 1 its gene; 2 a gene with no link
        let n = 4000;
        let model = one_group(vec![spread(), spread(), spread()], 0.0);
        let s = sample_cells(&model, &[1, 2], &[0], &[link(0, 0, 0.8)], n, 2);
        let (rna, atac) = (dense(&s.rna, 2, n), dense(&s.atac, 1, n));
        assert!(
            corr(&rna[0], &atac[0]) > 0.1,
            "linked {}",
            corr(&rna[0], &atac[0])
        );
        assert!(
            corr(&rna[1], &atac[0]).abs() < 0.05,
            "unlinked {}",
            corr(&rna[1], &atac[0])
        );
    }

    #[test]
    fn a_link_keeps_its_genes_mean() {
        let n = 8000;
        let model = one_group(vec![spread(), spread()], 0.0);
        let s = sample_cells(&model, &[1], &[0], &[link(0, 0, 1.0)], n, 3);
        let got = mean(&dense(&s.rna, 1, n)[0]);
        let want = spread().mean();
        assert!((got / want - 1.0).abs() < 0.06, "mean {got} vs {want}");
    }

    #[test]
    fn the_latent_accessibility_is_one_scale_over_the_groups() {
        // a peak mostly closed in group 0 and open in group 1
        let closed = mixture(&[0.0, 0.5], &[0.8, 0.2]);
        let open = mixture(&[0.5, 3.0], &[0.3, 0.7]);
        let model = JointModel {
            groups: vec![
                GroupModel {
                    share: 0.5,
                    marginals: vec![closed],
                    depth_rho: vec![0.0],
                    depth_corr: 1.0,
                },
                GroupModel {
                    share: 0.5,
                    marginals: vec![open],
                    depth_rho: vec![0.0],
                    depth_corr: 1.0,
                },
            ],
            copula: CopulaCovariance {
                factor: DMatrix::zeros(0, 0),
                ridge_sd: DVector::zeros(0),
            },
            hvg_pos: vec![None],
            state: CellState::default(),
        };
        let us: Vec<f64> = (0..2000).map(|i| (f64::from(i) + 0.5) / 2000.0).collect();
        let x0: Vec<f64> = us
            .iter()
            .map(|&u| latent_accessibility(&model, 0, 0, u))
            .collect();
        let x1: Vec<f64> = us
            .iter()
            .map(|&u| latent_accessibility(&model, 0, 1, u))
            .collect();
        assert!(
            mean(&x1) > mean(&x0) + 1.0,
            "{} vs {}",
            mean(&x1),
            mean(&x0)
        );
        // pooled, a standard normal score
        let all: Vec<f64> = x0.iter().chain(&x1).copied().collect();
        let m = mean(&all);
        let v = all.iter().map(|x| (x - m).powi(2)).sum::<f64>() / all.len() as f64;
        assert!(m.abs() < 0.02 && (v - 1.0).abs() < 0.05, "mean {m} var {v}");
        // monotone in the latent within a group
        assert!(x0.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn each_modality_has_its_own_depth() {
        // features: 0 and 1 peaks, 2 a gene; all strongly coupled to depth
        let n = 4000;
        let count_corr = |depth_corr: f64| {
            let mut model = one_group(vec![spread(), spread(), spread()], 0.0);
            model.groups[0].depth_rho = vec![0.7; 3];
            model.groups[0].depth_corr = depth_corr;
            let s = sample_cells(&model, &[2], &[0, 1], &[], n, 4);
            let (rna, atac) = (dense(&s.rna, 1, n), dense(&s.atac, 2, n));
            (corr(&atac[0], &atac[1]), corr(&rna[0], &atac[0]))
        };
        let (peaks, across) = count_corr(0.0);
        assert!(peaks > 0.2, "peaks share the ATAC depth: {peaks}");
        assert!(across.abs() < 0.05, "independent depths: {across}");
        let (_, across) = count_corr(1.0);
        assert!(across > 0.2, "one depth: {across}");
    }

    #[test]
    fn cells_are_fixed_by_the_seed() {
        let model = one_group(vec![spread(), spread()], 0.5);
        let draw = |seed| sample_cells(&model, &[1], &[0], &[link(0, 0, 0.5)], 300, seed).rna;
        assert_eq!(draw(5), draw(5));
        assert_ne!(draw(5), draw(6));
    }
}
