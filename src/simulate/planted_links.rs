//! The causal links a simulation plants: which genes are linked, to which
//! of their cis peaks, and how strongly. A link's effect `beta` is one
//! number per pair, the same in every cell and cell type.
//!
//! Causal peaks sit where enhancer–gene links sit in the ENCODE-rE2G
//! predictions (Gschwind et al. 2023): each causal peak's distance to the
//! TSS is drawn from their distances ([`E2G_DISTANCE_PERCENTILES`]), cut at
//! the gene's farthest cis peak, and the gene's cis peak nearest that
//! distance is taken. Distance then helps a
//! method, as it does on real data, but does not decide.

use crate::cis_candidates::CisPairs;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Percentiles 0, 1, ..., 100 of |enhancer − TSS| (bp) over the
/// ENCODE-rE2G links of the E2G portal's predictions (all cell types; a 5%
/// sample of 117M links, 2026-12-10). The median is 20 kb.
pub const E2G_DISTANCE_PERCENTILES: [f64; 101] = [
    0.0, 0.0, 8.0, 16.0, 26.0, 38.0, 52.0, 72.0, 93.0, 116.0, 138.0, 160.0, 186.0, 212.0, 241.0,
    285.0, 344.0, 438.0, 548.0, 627.0, 712.0, 808.0, 924.0, 1065.0, 1241.0, 1456.0, 1731.0, 2065.0,
    2456.0, 2913.0, 3436.0, 3996.0, 4580.0, 5166.0, 5736.0, 6312.0, 6936.0, 7604.0, 8300.0, 9033.0,
    9833.0, 10664.0, 11551.0, 12476.0, 13423.0, 14437.0, 15476.0, 16576.0, 17744.0, 18946.0,
    20178.0, 21506.0, 22883.0, 24318.0, 25738.0, 27260.0, 28862.0, 30512.0, 32240.0, 34051.0,
    35928.0, 37905.0, 40011.0, 42190.0, 44453.0, 46778.0, 49303.0, 51852.0, 54498.0, 57260.0,
    60123.0, 63128.0, 66400.0, 69878.0, 73514.0, 77380.0, 81560.0, 85782.0, 90311.0, 95238.0,
    100261.0, 105867.0, 111742.0, 117941.0, 124827.0, 132274.0, 140333.0, 149512.0, 159794.0,
    170958.0, 183549.0, 197606.0, 213842.0, 233426.0, 257285.0, 286314.0, 323232.0, 373216.0,
    448309.0, 593327.0, 4975772.0,
];

/// How links are planted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkParams {
    /// Share of the genes with cis peaks that get links.
    pub linked_fraction: f64,
    /// Causal peaks per linked gene (fewer when it has fewer cis peaks).
    pub causal_per_gene: usize,
    /// `|beta|`: the change in the gene's log rate per standard deviation of
    /// the peak's latent accessibility.
    pub effect: f64,
    /// Share of links that raise expression; the rest lower it.
    pub positive_share: f64,
    pub seed: u64,
}

impl Default for LinkParams {
    fn default() -> Self {
        Self {
            linked_fraction: 0.3,
            causal_per_gene: 2,
            effect: 0.5,
            positive_share: 1.0,
            seed: 0,
        }
    }
}

/// One planted link: gene and peak (indices into the simulation's genes and
/// peaks), |peak − TSS| in bp, and its effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantedLink {
    pub gene: usize,
    pub peak: usize,
    pub distance: i64,
    pub beta: f64,
}

/// The distance (bp) at quantile `u` of ENCODE-rE2G links, linear between
/// percentiles.
#[must_use]
pub fn e2g_distance(u: f64) -> f64 {
    let at = u.clamp(0.0, 1.0) * 100.0;
    let k = (at.floor() as usize).min(99);
    let t = at - k as f64;
    let (lo, hi) = (E2G_DISTANCE_PERCENTILES[k], E2G_DISTANCE_PERCENTILES[k + 1]);
    lo + t * (hi - lo)
}

/// The quantile of `distance` (bp) among ENCODE-rE2G links: the inverse of
/// [`e2g_distance`], the largest where the table ties.
#[must_use]
pub fn e2g_quantile(distance: f64) -> f64 {
    let p = &E2G_DISTANCE_PERCENTILES;
    match p.iter().rposition(|&v| v <= distance) {
        None => 0.0,
        Some(100) => 1.0,
        Some(k) => (k as f64 + (distance - p[k]) / (p[k + 1] - p[k])) / 100.0,
    }
}

/// Links over the cis pairs `cis`, as `params` asks, gene by gene: a gene
/// is linked with probability `linked_fraction`; each of its causal peaks is
/// the not yet chosen cis peak nearest a distance drawn from ENCODE-rE2G's,
/// below the gene's farthest cis peak (so a short window truncates the
/// distances rather than piling links at its edge).
#[must_use]
pub fn plant_links(cis: &CisPairs, params: &LinkParams) -> Vec<PlantedLink> {
    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut links = Vec::new();
    for g in 0..cis.n_genes() {
        let pairs = cis.gene(g);
        if pairs.is_empty() || rng.random::<f64>() >= params.linked_fraction {
            continue;
        }
        let mut free: Vec<usize> = pairs.collect();
        let reach = free.iter().map(|&k| cis.dist[k]).max().unwrap_or(0);
        let top = e2g_quantile(reach as f64);
        for _ in 0..params.causal_per_gene.min(free.len()) {
            let target = e2g_distance(top * rng.random::<f64>());
            let (at, &k) = free
                .iter()
                .enumerate()
                .min_by(|(_, &a), (_, &b)| {
                    let gap = |k: usize| (cis.dist[k] as f64 - target).abs();
                    gap(a).total_cmp(&gap(b))
                })
                .expect("a free cis peak");
            free.swap_remove(at);
            let sign = if rng.random::<f64>() < params.positive_share {
                1.0
            } else {
                -1.0
            };
            links.push(PlantedLink {
                gene: g,
                peak: cis.peak[k] as usize,
                distance: cis.dist[k],
                beta: sign * params.effect,
            });
        }
    }
    links
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `genes` genes, each with a cis peak every `step` bp out to `reach`.
    fn ladder(genes: usize, step: i64, reach: i64) -> CisPairs {
        let per = (reach / step) as usize + 1;
        let mut gene_ptr = vec![0];
        let (mut peak, mut dist) = (Vec::new(), Vec::new());
        for g in 0..genes {
            for k in 0..per {
                peak.push((g * per + k) as u32);
                dist.push(k as i64 * step);
            }
            gene_ptr.push(peak.len());
        }
        let n = peak.len();
        CisPairs {
            gene_ptr,
            peak,
            dist,
            weight: vec![1.0; n],
            n_genes_placed: genes,
            n_unparsed_peaks: 0,
            n_unreached_peaks: 0,
            pip: None,
        }
    }

    fn quantile(v: &mut [f64], q: f64) -> f64 {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    }

    #[test]
    fn the_distance_table_is_read_between_percentiles() {
        assert_eq!(e2g_distance(0.0), 0.0);
        assert_eq!(e2g_distance(0.5), E2G_DISTANCE_PERCENTILES[50]);
        let mid = e2g_distance(0.505);
        assert!(mid > E2G_DISTANCE_PERCENTILES[50] && mid < E2G_DISTANCE_PERCENTILES[51]);
        assert_eq!(e2g_distance(1.0), E2G_DISTANCE_PERCENTILES[100]);
        let us: Vec<f64> = (0..=1000).map(|k| f64::from(k) / 1000.0).collect();
        assert!(us
            .windows(2)
            .all(|w| e2g_distance(w[0]) <= e2g_distance(w[1])));
    }

    #[test]
    fn causal_peaks_are_distinct_cis_peaks_of_their_gene() {
        let cis = ladder(200, 5_000, 100_000);
        let params = LinkParams {
            linked_fraction: 1.0,
            causal_per_gene: 3,
            ..LinkParams::default()
        };
        let links = plant_links(&cis, &params);
        assert_eq!(links.len(), 200 * 3);
        for g in 0..200 {
            let own: Vec<&PlantedLink> = links.iter().filter(|l| l.gene == g).collect();
            assert_eq!(own.len(), 3);
            let pairs = cis.gene(g);
            for l in &own {
                let k = pairs
                    .clone()
                    .find(|&k| cis.peak[k] as usize == l.peak)
                    .expect("a cis peak of its gene");
                assert_eq!(cis.dist[k], l.distance);
            }
            let mut peaks: Vec<usize> = own.iter().map(|l| l.peak).collect();
            peaks.sort_unstable();
            peaks.dedup();
            assert_eq!(peaks.len(), 3);
        }
    }

    #[test]
    fn a_gene_with_few_cis_peaks_links_them_all() {
        let cis = ladder(10, 50_000, 50_000);
        let params = LinkParams {
            linked_fraction: 1.0,
            causal_per_gene: 5,
            ..LinkParams::default()
        };
        assert_eq!(plant_links(&cis, &params).len(), 10 * 2);
    }

    #[test]
    fn distances_follow_encode_e2g() {
        // peaks every kb: the nearest one to a drawn distance is within 500 bp
        let cis = ladder(3000, 1_000, 500_000);
        let params = LinkParams {
            linked_fraction: 1.0,
            causal_per_gene: 1,
            ..LinkParams::default()
        };
        let mut d: Vec<f64> = plant_links(&cis, &params)
            .iter()
            .map(|l| l.distance as f64)
            .collect();
        // E2G's distances cut at the ladder's reach
        let top = e2g_quantile(500_000.0);
        let mut near = |q: f64| {
            let (got, want) = (quantile(&mut d, q), e2g_distance(q * top));
            assert!((got / want - 1.0).abs() < 0.1, "q{q}: {got} vs {want}");
        };
        near(0.5);
        near(0.9);
    }

    #[test]
    fn the_quantile_inverts_the_distance() {
        for u in [0.02, 0.1, 0.5, 0.9, 0.995] {
            assert!((e2g_quantile(e2g_distance(u)) - u).abs() < 1e-9, "{u}");
        }
        assert_eq!(e2g_quantile(-1.0), 0.0);
        assert_eq!(e2g_quantile(1e9), 1.0);
    }

    #[test]
    fn a_short_window_truncates_the_distances() {
        // about a fifth of E2G links lie beyond 100 kb: none may pile at the edge
        let cis = ladder(3000, 1_000, 100_000);
        let params = LinkParams {
            linked_fraction: 1.0,
            causal_per_gene: 1,
            ..LinkParams::default()
        };
        let d: Vec<i64> = plant_links(&cis, &params)
            .iter()
            .map(|l| l.distance)
            .collect();
        let edge = d.iter().filter(|&&x| x >= 99_000).count() as f64 / d.len() as f64;
        assert!(edge < 0.02, "share at the window's edge {edge}");
    }

    #[test]
    fn a_share_of_genes_is_linked_with_the_effect_asked() {
        let cis = ladder(4000, 10_000, 100_000);
        let params = LinkParams {
            linked_fraction: 0.3,
            causal_per_gene: 1,
            effect: 0.7,
            positive_share: 0.75,
            seed: 3,
        };
        let links = plant_links(&cis, &params);
        let share = links.len() as f64 / 4000.0;
        assert!((0.27..0.33).contains(&share), "linked share {share}");
        assert!(links.iter().all(|l| (l.beta.abs() - 0.7).abs() < 1e-12));
        let up = links.iter().filter(|l| l.beta > 0.0).count() as f64 / links.len() as f64;
        assert!((0.7..0.8).contains(&up), "positive share {up}");
    }

    #[test]
    fn links_are_fixed_by_the_seed() {
        let cis = ladder(300, 10_000, 200_000);
        let at = |seed| {
            plant_links(
                &cis,
                &LinkParams {
                    seed,
                    ..LinkParams::default()
                },
            )
        };
        assert_eq!(at(1), at(1));
        assert_ne!(at(1), at(2));
    }
}
