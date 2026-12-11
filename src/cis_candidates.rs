//! Cis peak-to-gene candidates and fixed ABC-style contact weights.
//!
//! Every gene with a position gets the peaks whose midpoint lies within
//! `window` bp of its TSS, capped at the `max_per_gene` nearest. Each pair
//! carries a power-law contact in the distance `d` ([`AbcKernel::contact`]),
//! normalised over the gene's candidates, so a gene's weights are its
//! shares of regulatory input. A peak near several genes is a candidate for
//! each.
//!
//! Peaks are sorted by midpoint per chromosome and each gene's window is found
//! by binary search: `O(P log P + G log P + pairs)`, never a scan over every
//! peak per gene.

use genomic_data::coordinates::{chr_stripped, GeneTss, PeakCoord};
use rustc_hash::FxHashMap;
use std::ops::Range;

/// Window, cap and contact kernel for the fixed peak-to-gene weights.
#[derive(Debug, Clone)]
pub struct AbcKernel {
    /// Max |peak midpoint − TSS| (bp) for a candidate.
    pub window: i64,
    /// Keep at most this many candidates per gene, nearest first.
    pub max_per_gene: usize,
    /// Power-law exponent `γ` of the contact `(max(d, min_distance) + c)^-γ`.
    pub gamma: f32,
    /// Distance pseudocount `c` (bp) so a peak at the TSS has finite contact.
    pub pseudocount: f32,
    /// Distances below this count as it (bp): the contact is flat there.
    pub min_distance: f32,
}

/// The ABC model's `hic_gamma`.
pub const ABC_GAMMA: f32 = 1.024;

/// The ABC model's floor on the distance: its power law is flat below 5 kb.
pub const ABC_MIN_DISTANCE: f32 = 5_000.0;

impl Default for AbcKernel {
    fn default() -> Self {
        Self {
            window: 500_000,
            max_per_gene: 200,
            gamma: 1.0,
            pseudocount: 5_000.0,
            min_distance: 0.0,
        }
    }
}

impl AbcKernel {
    /// The ABC model's contact (`get_powerlaw_at_distance` in its
    /// `hic.py`): `(max(d, 5 kb) + 1)^-1.024`; its `exp(scale)` cancels in a
    /// gene's shares. In `window`, with at most `max_per_gene` candidates.
    #[must_use]
    pub fn abc_model(window: i64, max_per_gene: usize) -> Self {
        Self {
            window,
            max_per_gene,
            gamma: ABC_GAMMA,
            pseudocount: 1.0,
            min_distance: ABC_MIN_DISTANCE,
        }
    }

    /// Unnormalised contact at distance `d` (bp).
    #[must_use]
    pub fn contact(&self, d: i64) -> f32 {
        ((d.abs() as f32).max(self.min_distance) + self.pseudocount).powf(-self.gamma)
    }
}

/// Candidate pairs grouped by gene (CSR over genes). Within a gene the pairs
/// are in ascending peak order.
#[derive(Debug, Clone)]
pub struct CisPairs {
    /// `gene_ptr[g]..gene_ptr[g + 1]` indexes gene `g`'s pairs.
    pub gene_ptr: Vec<usize>,
    pub peak: Vec<u32>,
    /// |peak midpoint − TSS| in bp.
    pub dist: Vec<i64>,
    /// Contact normalised over the gene's candidates (sums to 1 per gene).
    pub weight: Vec<f32>,
    /// Genes that had a position (from a prior: genes with a pair kept).
    pub n_genes_placed: usize,
    /// Peaks whose name did not parse as a coordinate (from a prior: left
    /// to whoever knows the peaks' coordinates).
    pub n_unparsed_peaks: usize,
    /// Peaks that are no gene's candidate (unparsed ones included).
    pub n_unreached_peaks: usize,
    /// Each pair's PIP, when the pairs are a causal step's (see
    /// [`pairs_from_pips`]).
    pub pip: Option<Vec<f32>>,
}

impl CisPairs {
    #[must_use]
    pub fn n_genes(&self) -> usize {
        self.gene_ptr.len() - 1
    }

    #[must_use]
    pub fn n_pairs(&self) -> usize {
        self.peak.len()
    }

    /// Range of gene `g`'s pairs in `peak` / `dist` / `weight`.
    #[must_use]
    pub fn gene(&self, g: usize) -> Range<usize> {
        self.gene_ptr[g]..self.gene_ptr[g + 1]
    }

    /// Keep only the listed pair indices (`keep` sorted ascending),
    /// renormalising ABC per gene on the survivors.
    #[must_use]
    pub fn keep_indices(&self, keep: &[u32]) -> Self {
        let mut gene_ptr = Vec::with_capacity(self.n_genes() + 1);
        gene_ptr.push(0);
        let (mut peak, mut dist, mut weight) = (Vec::new(), Vec::new(), Vec::new());
        let mut pip = self.pip.as_ref().map(|_| Vec::new());
        let mut ki = 0usize;
        for g in 0..self.n_genes() {
            let r = self.gene(g);
            let start = peak.len();
            while ki < keep.len() {
                let k = keep[ki] as usize;
                if k >= r.end {
                    break;
                }
                if k >= r.start {
                    peak.push(self.peak[k]);
                    dist.push(self.dist[k]);
                    weight.push(self.weight[k]);
                    if let (Some(to), Some(from)) = (&mut pip, &self.pip) {
                        to.push(from[k]);
                    }
                }
                ki += 1;
            }
            let total: f32 = weight[start..].iter().sum();
            if total > 0.0 {
                for x in &mut weight[start..] {
                    *x /= total;
                }
            }
            gene_ptr.push(peak.len());
        }
        Self {
            gene_ptr,
            peak,
            dist,
            weight,
            n_genes_placed: self.n_genes_placed,
            n_unparsed_peaks: self.n_unparsed_peaks,
            n_unreached_peaks: self.n_unreached_peaks,
            pip,
        }
    }
}

/// Cis pairs from a causal step's PIPs, given per pair by name `(gene,
/// peak, distance, pip)`: each gene's pairs whose PIP is at least `min`
/// (and above 0), their weights the gene's shares of its PIP and their
/// [`CisPairs::pip`] the PIPs; a gene with none pools nothing. Also the
/// number of pairs naming a gene or peak not among `genes` or `peaks`.
#[must_use]
pub fn pairs_from_pips<'a>(
    genes: &[Box<str>],
    peaks: &[Box<str>],
    pips: impl IntoIterator<Item = (&'a str, &'a str, i64, f32)>,
    min: f32,
) -> (CisPairs, usize) {
    let gene_of: FxHashMap<&str, usize> =
        genes.iter().enumerate().map(|(i, g)| (&**g, i)).collect();
    let peak_of: FxHashMap<&str, u32> = peaks
        .iter()
        .enumerate()
        .map(|(i, p)| (&**p, i as u32))
        .collect();
    let mut per_gene: Vec<Vec<(u32, i64, f32)>> = vec![Vec::new(); genes.len()];
    let mut unmatched = 0;
    for (gene, peak, dist, pip) in pips {
        match (gene_of.get(gene), peak_of.get(peak)) {
            (Some(&g), Some(&p)) => {
                if pip >= min && pip > 0.0 {
                    per_gene[g].push((p, dist, pip));
                }
            }
            _ => unmatched += 1,
        }
    }
    let mut gene_ptr = vec![0];
    let (mut peak, mut dist, mut weight, mut pip) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut reached = vec![false; peaks.len()];
    for mut pairs in per_gene {
        pairs.sort_unstable_by_key(|&(p, _, _)| p);
        pairs.dedup_by_key(|&mut (p, _, _)| p);
        let total: f32 = pairs.iter().map(|&(_, _, w)| w).sum();
        for (p, d, w) in pairs {
            peak.push(p);
            dist.push(d);
            weight.push(w / total);
            pip.push(w);
            reached[p as usize] = true;
        }
        gene_ptr.push(peak.len());
    }
    let pairs = CisPairs {
        n_genes_placed: gene_ptr.windows(2).filter(|w| w[1] > w[0]).count(),
        gene_ptr,
        peak,
        dist,
        weight,
        n_unparsed_peaks: 0,
        n_unreached_peaks: reached.iter().filter(|&&r| !r).count(),
        pip: Some(pip),
    };
    (pairs, unmatched)
}

fn midpoint(p: &PeakCoord) -> i64 {
    (p.start + p.end) / 2
}

/// Genomic block of every peak: its chromosome and `window`-bp bin of its
/// midpoint, as one id. Every unparsed peak shares one block of its own. ATAC
/// modules never cross a block, so no module sits in every gene's window.
#[must_use]
pub fn peak_blocks(peaks: &[Option<PeakCoord>], window: i64) -> Vec<u32> {
    let window = window.max(1);
    let mut chr_id: FxHashMap<&str, u32> = FxHashMap::default();
    let mut id_of: FxHashMap<(u32, i64), u32> = FxHashMap::default();
    let unplaced = u32::MAX - 1;
    peaks
        .iter()
        .map(|p| match p {
            Some(p) => {
                let next = chr_id.len() as u32;
                let c = *chr_id.entry(chr_stripped(&p.chr)).or_insert(next);
                let key = (c, midpoint(p) / window);
                let next = id_of.len() as u32;
                *id_of.entry(key).or_insert(next)
            }
            None => unplaced,
        })
        .collect()
}

/// Build the cis candidates of every gene (`genes[g] = None`: no position, no
/// candidates) over `peaks` (`None`: an unparseable peak name).
#[must_use]
pub fn build_cis_pairs(
    genes: &[Option<GeneTss>],
    peaks: &[Option<PeakCoord>],
    kernel: &AbcKernel,
) -> CisPairs {
    // Peaks by chromosome, sorted by midpoint.
    let mut by_chr: FxHashMap<&str, Vec<(i64, u32)>> = FxHashMap::default();
    for (i, p) in peaks.iter().enumerate() {
        if let Some(p) = p {
            by_chr
                .entry(chr_stripped(&p.chr))
                .or_default()
                .push((midpoint(p), i as u32));
        }
    }
    for v in by_chr.values_mut() {
        v.sort_unstable();
    }

    let mut gene_ptr = Vec::with_capacity(genes.len() + 1);
    gene_ptr.push(0);
    let (mut peak, mut dist, mut weight) = (Vec::new(), Vec::new(), Vec::new());
    let mut reached = vec![false; peaks.len()];
    let mut n_genes_placed = 0;
    let mut cand: Vec<(i64, u32)> = Vec::new();

    for g in genes {
        if let Some(g) = g {
            n_genes_placed += 1;
            if let Some(sorted) = by_chr.get(chr_stripped(&g.chr)) {
                let lo = sorted.partition_point(|&(m, _)| m < g.tss - kernel.window);
                let hi = sorted.partition_point(|&(m, _)| m <= g.tss + kernel.window);
                cand.clear();
                cand.extend(sorted[lo..hi].iter().map(|&(m, i)| ((m - g.tss).abs(), i)));
                if cand.len() > kernel.max_per_gene {
                    cand.sort_unstable();
                    cand.truncate(kernel.max_per_gene);
                }
                cand.sort_unstable_by_key(|&(_, i)| i);
                let total: f32 = cand.iter().map(|&(d, _)| kernel.contact(d)).sum();
                for &(d, i) in &cand {
                    peak.push(i);
                    dist.push(d);
                    weight.push(kernel.contact(d) / total);
                    reached[i as usize] = true;
                }
            }
        }
        gene_ptr.push(peak.len());
    }

    CisPairs {
        gene_ptr,
        peak,
        dist,
        weight,
        n_genes_placed,
        n_unparsed_peaks: peaks.iter().filter(|p| p.is_none()).count(),
        n_unreached_peaks: reached.iter().filter(|&&r| !r).count(),
        pip: None,
    }
}
