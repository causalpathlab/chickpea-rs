//! ArchR's clusters within IterativeLSI: `addClusters` as `.LSICluster`
//! calls it (ArchR master 6feec35, `R/Clustering.R`), on the cells' scaled
//! LSI dimensions:
//!
//! 1. Seurat's `FindNeighbors` and `FindClusters`: each cell's 20 nearest
//!    cells (itself among them), a shared-neighbour graph of Jaccard weights
//!    `s / (2k - s)` over every pair sharing a neighbour, pruned below 1/15,
//!    and Louvain's modularity at resolution 2, the best of 10 starts of at
//!    most 10 iterations each (legume-numeric's Louvain);
//! 2. bias (from 500 cells): a cluster of under 1% of the cells whose depth
//!    quantiles sit past 0.05 or 0.95 more than 10 times as often as 500
//!    permuted draws, in over half its cells, at p ≤ 0.05, has its cells
//!    reassigned to the cluster most of their 10 nearest other cells are in;
//! 3. clusters of fewer than 5 cells are reassigned alike;
//! 4. over 6 clusters are merged by `hclust` (complete linkage) of the
//!    clusters' mean coordinates, cut at 6.
//!
//! Over 10,000 cells, the clusters are found on 10,000 drawn at random and
//! the rest take the cluster most of their 10 nearest drawn cells are in.

use super::archr_statistics::rank_quantiles;
use legume_numeric::leiden::louvain::Louvain;
use legume_numeric::leiden::objective::cpm;
use legume_numeric::leiden::{Clustering, Network, SimpleClustering};
use legume_numeric::matrix::knn::knn_rows;
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use statrs::statistics::{Data, Median};

/// Seurat's `k.param`, the cell itself included.
const K_PARAM: usize = 20;
/// Seurat's `prune.SNN`.
const PRUNE_SNN: f64 = 1.0 / 15.0;
/// IterativeLSI's `clusterParams`: resolution, `n.start`, `maxClusters`,
/// `sampleCells`.
const RESOLUTION: f64 = 2.0;
const N_START: usize = 10;
const N_ITER: usize = 10;
const MAX_CLUSTERS: usize = 6;
const SAMPLE_CELLS: usize = 10_000;
/// `addClusters`' `knnAssign`, `nOutlier`, `biasClusters`,
/// `biasQuantiles`, `biasEnrich`, `biasProportion`, `biasPval`, `nPerm`.
const KNN_ASSIGN: usize = 10;
const N_OUTLIER: usize = 5;
const BIAS_CLUSTERS: f64 = 0.01;
const BIAS_QUANTILES: [f64; 2] = [0.05, 0.95];
const BIAS_ENRICH: f64 = 10.0;
const BIAS_PROPORTION: f64 = 0.5;
const BIAS_PVAL: f64 = 0.05;
const N_PERM: usize = 500;

/// The cluster of each row (cell) of `x` (cells × dimensions), from 0;
/// `depth`, per cell, is what bias is tested on when `test_bias`.
#[must_use]
pub fn archr_lsi_clusters(
    x: &DMatrix<f64>,
    depth: &[f64],
    test_bias: bool,
    seed: u64,
) -> Vec<usize> {
    let n = x.nrows();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut clust = if n > SAMPLE_CELLS {
        let mut drawn: Vec<usize> = (0..n).collect();
        drawn.shuffle(&mut rng);
        drawn.truncate(SAMPLE_CELLS);
        drawn.sort_unstable();
        let found = seurat_clusters(&x.select_rows(&drawn));
        let mut clust = vec![usize::MAX; n];
        for (&i, &c) in drawn.iter().zip(&found) {
            clust[i] = c;
        }
        let rest: Vec<usize> = (0..n).filter(|&i| clust[i] == usize::MAX).collect();
        let assigned = nearest_majority(x, &rest, &drawn, &clust);
        for (&i, c) in rest.iter().zip(assigned) {
            clust[i] = c;
        }
        clust
    } else {
        seurat_clusters(x)
    };
    if test_bias {
        reassign_biased(x, depth, &mut clust, &mut rng);
    }
    // clusters of fewer than nOutlier cells, one after another
    for c in distinct(&clust) {
        let members = members(&clust, c);
        if members.len() < N_OUTLIER {
            reassign(x, &mut clust, &members);
        }
    }
    if distinct(&clust).len() > MAX_CLUSTERS {
        clust = merged_by_complete_linkage(x, &clust, MAX_CLUSTERS);
    }
    relabelled(&clust)
}

/// Seurat's shared-neighbour graph and Louvain clusters of the rows of `x`.
fn seurat_clusters(x: &DMatrix<f64>) -> Vec<usize> {
    let n = x.nrows();
    if n <= K_PARAM {
        return vec![0; n];
    }
    let (others, _) = knn_rows(&x.map(|v| v as f32), K_PARAM - 1);
    // each cell's neighbours, itself first, and who holds each as one
    let near: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            std::iter::once(i)
                .chain(others[i].iter().copied())
                .collect()
        })
        .collect();
    let mut holders: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, nn) in near.iter().enumerate() {
        for &m in nn {
            holders[m].push(i);
        }
    }
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut strength = vec![0.0; n];
    let k = K_PARAM as f64;
    for i in 0..n {
        let mut shared: FxHashMap<usize, f64> = FxHashMap::default();
        for &m in &near[i] {
            for &j in &holders[m] {
                if j > i {
                    *shared.entry(j).or_insert(0.0) += 1.0;
                }
            }
        }
        let mut row: Vec<(usize, f64)> = shared.into_iter().collect();
        row.sort_unstable_by_key(|&(j, _)| j);
        for (j, s) in row {
            let w = s / (2.0 * k - s);
            if w >= PRUNE_SNN {
                edges.push((i, j, w));
                strength[i] += w;
                strength[j] += w;
            }
        }
    }
    let mut network = Network::with_capacity(n);
    for &s in &strength {
        network.add_node(s as f32);
    }
    for &(i, j, w) in &edges {
        network.add_edge(i, j, w as f32);
    }
    // modularity: node weights are their strengths, and legume's local
    // moving divides the resolution by twice the total edge weight
    // the best of the starts (the first of equals)
    let starts: Vec<(f64, SimpleClustering)> = (0..N_START)
        .into_par_iter()
        .map(|start| {
            let mut louvain = Louvain::new(RESOLUTION, Some(start));
            let mut c = SimpleClustering::init_different_clusters(n);
            for _ in 0..N_ITER {
                if !louvain.iterate(&network, &mut c) {
                    break;
                }
            }
            (cpm(RESOLUTION, &network, &c), c)
        })
        .collect();
    let (_, c) = starts
        .into_iter()
        .reduce(|best, next| if next.0 > best.0 { next } else { best })
        .expect("at least one start");
    (0..n).map(|i| c.get(i)).collect()
}

/// `addClusters`' bias test: clusters under `biasClusters` of the cells
/// whose depth quantiles are enriched past `biasQuantiles` against
/// `nPerm` draws from the other cells; their cells reassigned.
fn reassign_biased(x: &DMatrix<f64>, depth: &[f64], clust: &mut [usize], rng: &mut StdRng) {
    let n = clust.len();
    let q = rank_quantiles(depth);
    let [lo, hi] = BIAS_QUANTILES;
    let mut flagged = Vec::new();
    for c in distinct(clust) {
        let members = members(clust, c);
        if (members.len() as f64) / (n as f64) >= BIAS_CLUSTERS {
            continue;
        }
        let others: Vec<f64> = (0..n).filter(|&i| clust[i] != c).map(|i| q[i]).collect();
        let m = members.len();
        let draws = N_PERM * m;
        let bg: Vec<f64> = if draws > others.len() {
            (0..draws)
                .map(|_| others[rng.random_range(0..others.len())])
                .collect()
        } else {
            let mut pool = others.clone();
            pool.shuffle(rng);
            pool.truncate(draws);
            pool
        };
        // a column per permutation, filled by column as R's matrix()
        let (mut n1, mut n2) = (vec![0.0; N_PERM], vec![0.0; N_PERM]);
        for (k, &b) in bg.iter().enumerate() {
            n1[k / m] += f64::from(u8::from(b >= hi));
            n2[k / m] += f64::from(u8::from(b <= lo));
        }
        let obs1 = members.iter().filter(|&&i| q[i] >= hi).count() as f64;
        let obs2 = members.iter().filter(|&&i| q[i] <= lo).count() as f64;
        let pval = |obs: f64, null: &[f64]| {
            let beaten = null.iter().filter(|&&v| obs < v).count() as f64;
            ((beaten * 2.0).max(1.0) / N_PERM as f64).min(1.0)
        };
        let enrich = |obs: f64, null: &[f64]| obs / Data::new(null.to_vec()).median().max(1.0);
        let (e1, e2) = (enrich(obs1, &n1), enrich(obs2, &n2));
        let (e, p, share) = if e1 > e2 {
            (e1, pval(obs1, &n1), obs1 / m as f64)
        } else {
            (e2, pval(obs2, &n2), obs2 / m as f64)
        };
        if e > BIAS_ENRICH && share > BIAS_PROPORTION && p <= BIAS_PVAL {
            flagged.push(c);
        }
    }
    // each flagged cluster's cells as they are when its turn comes, as
    // ArchR's `which(clust == clusti)`
    for c in flagged {
        let members = members(clust, c);
        reassign(x, clust, &members);
    }
}

/// Give `members` the cluster most of their `knnAssign` nearest cells
/// outside them are in.
fn reassign(x: &DMatrix<f64>, clust: &mut [usize], members: &[usize]) {
    let others: Vec<usize> = (0..clust.len())
        .filter(|i| members.binary_search(i).is_err())
        .collect();
    if others.is_empty() {
        return;
    }
    let assigned = nearest_majority(x, members, &others, clust);
    for (&i, c) in members.iter().zip(assigned) {
        clust[i] = c;
    }
}

/// For each of `query`, the cluster most of its `knnAssign` nearest
/// `candidates` are in (the smallest such label on a tie).
fn nearest_majority(
    x: &DMatrix<f64>,
    query: &[usize],
    candidates: &[usize],
    clust: &[usize],
) -> Vec<usize> {
    query
        .par_iter()
        .map(|&i| {
            let mut d: Vec<(f64, usize)> = candidates
                .iter()
                .map(|&j| ((x.row(i) - x.row(j)).norm_squared(), j))
                .collect();
            let k = KNN_ASSIGN.min(d.len());
            d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut votes: FxHashMap<usize, usize> = FxHashMap::default();
            for &(_, j) in &d[..k] {
                *votes.entry(clust[j]).or_insert(0) += 1;
            }
            votes
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
                .map(|(c, _)| c)
                .expect("at least one candidate")
        })
        .collect()
}

/// `hclust(dist(cluster means))`, complete linkage, cut into `k` groups.
fn merged_by_complete_linkage(x: &DMatrix<f64>, clust: &[usize], k: usize) -> Vec<usize> {
    let labels = distinct(clust);
    let means: Vec<nalgebra::RowDVector<f64>> = labels
        .iter()
        .map(|&c| x.select_rows(&members(clust, c)).row_mean())
        .collect();
    let m = labels.len();
    let dist = |a: usize, b: usize| (&means[a] - &means[b]).norm();
    let mut groups: Vec<Vec<usize>> = (0..m).map(|a| vec![a]).collect();
    while groups.len() > k {
        let mut best = (f64::INFINITY, 0, 1);
        for a in 0..groups.len() {
            for b in a + 1..groups.len() {
                let d = groups[a]
                    .iter()
                    .flat_map(|&p| groups[b].iter().map(move |&q| (p, q)))
                    .map(|(p, q)| dist(p, q))
                    .fold(0.0, f64::max);
                if d < best.0 {
                    best = (d, a, b);
                }
            }
        }
        let (_, a, b) = best;
        let merged = groups.remove(b);
        groups[a].extend(merged);
    }
    let mut group_of = FxHashMap::default();
    for (g, members) in groups.iter().enumerate() {
        for &a in members {
            group_of.insert(labels[a], g);
        }
    }
    clust.iter().map(|c| group_of[c]).collect()
}

/// The cells in cluster `c`, ascending.
fn members(clust: &[usize], c: usize) -> Vec<usize> {
    (0..clust.len()).filter(|&i| clust[i] == c).collect()
}

/// The distinct labels, sorted.
fn distinct(clust: &[usize]) -> Vec<usize> {
    let mut l = clust.to_vec();
    l.sort_unstable();
    l.dedup();
    l
}

/// Labels renumbered 0, 1, ... in order of first appearance.
fn relabelled(clust: &[usize]) -> Vec<usize> {
    let mut map = FxHashMap::default();
    clust
        .iter()
        .map(|&c| {
            let next = map.len();
            *map.entry(c).or_insert(next)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_to_gene::test_data::{normal, rng};

    /// No cluster spans two well-separated blobs (at resolution 2 a blob
    /// may split in two).
    #[test]
    fn separated_blobs_are_separate_clusters() {
        let mut r = rng(3);
        let centres = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]];
        let x = DMatrix::from_fn(300, 2, |i, j| centres[i / 100][j] + normal(&mut r));
        let c = archr_lsi_clusters(&x, &vec![1.0; 300], false, 1);
        assert!((3..=6).contains(&distinct(&c).len()), "{c:?}");
        for (i, j) in (0..300).flat_map(|i| (0..300).map(move |j| (i, j))) {
            if i / 100 != j / 100 {
                assert_ne!(c[i], c[j], "{i} {j}");
            }
        }
    }

    #[test]
    fn complete_linkage_merges_the_nearest_clusters_first() {
        // cluster means at 0, 1, 10, 30 on a line: cut at 3, 0 and 1 merge
        let x = DMatrix::from_column_slice(4, 1, &[0.0, 1.0, 10.0, 30.0]);
        let c = merged_by_complete_linkage(&x, &[0, 1, 2, 3], 3);
        assert_eq!(c[0], c[1]);
        assert!(c[1] != c[2] && c[2] != c[3]);
    }

    #[test]
    fn a_tiny_cluster_joins_its_neighbours() {
        let x = DMatrix::from_fn(40, 1, |i, _| if i < 38 { i as f64 * 0.01 } else { 0.2 });
        let mut c: Vec<usize> = (0..40).map(|i| usize::from(i >= 38)).collect();
        reassign(&x, &mut c, &[38, 39]);
        assert!(c.iter().all(|&l| l == 0));
    }
}
