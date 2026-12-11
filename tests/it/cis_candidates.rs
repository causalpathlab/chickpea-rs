//! Cis peak-to-gene candidates and the fixed ABC contact weights `W`.

use chickpea::cis_candidates::{build_cis_pairs, AbcKernel};
use genomic_data::coordinates::{GeneTss, PeakCoord};

fn gene(chr: &str, tss: i64) -> Option<GeneTss> {
    Some(GeneTss {
        chr: chr.into(),
        tss,
    })
}

fn peak(chr: &str, start: i64, end: i64) -> Option<PeakCoord> {
    Some(PeakCoord {
        chr: chr.into(),
        start,
        end,
    })
}

/// GENE1 and GENE2 on chr1 share a peak between them; GENE3 has no position;
/// GENE4 is on chr2, named without the `chr` prefix.
fn fixture() -> (Vec<Option<GeneTss>>, Vec<Option<PeakCoord>>) {
    let genes = vec![
        gene("chr1", 10_000),
        gene("chr1", 30_000),
        None,
        gene("2", 5_000),
    ];
    let peaks = vec![
        peak("chr1", 9_900, 10_100),    // at GENE1's TSS
        peak("chr1", 19_900, 20_100),   // 10 kb from both GENE1 and GENE2
        peak("chr1", 200_000, 200_200), // out of every window
        peak("chr2", 5_900, 6_100),     // 1 kb from GENE4
        None,                           // unparseable name
    ];
    (genes, peaks)
}

fn kernel() -> AbcKernel {
    AbcKernel {
        window: 15_000,
        ..AbcKernel::default()
    }
}

fn peaks_of(pairs: &chickpea::cis_candidates::CisPairs, g: usize) -> Vec<u32> {
    pairs.peak[pairs.gene(g)].to_vec()
}

#[test]
fn candidates_are_the_peaks_inside_each_genes_window() {
    let (genes, peaks) = fixture();
    let pairs = build_cis_pairs(&genes, &peaks, &kernel());
    assert_eq!(pairs.n_genes(), 4);
    // Peak 1, between GENE1 and GENE2, is a candidate for both.
    assert_eq!(peaks_of(&pairs, 0), vec![0, 1]);
    assert_eq!(peaks_of(&pairs, 1), vec![1]);
    assert!(
        peaks_of(&pairs, 2).is_empty(),
        "a gene without a position has no candidates"
    );
    assert_eq!(
        peaks_of(&pairs, 3),
        vec![3],
        "chr1 and 1 name the same chromosome"
    );
    assert_eq!(pairs.n_pairs(), 4);
    assert_eq!(pairs.n_genes_placed, 3);
}

#[test]
fn distances_are_from_the_peak_midpoint_to_the_tss() {
    let (genes, peaks) = fixture();
    let pairs = build_cis_pairs(&genes, &peaks, &kernel());
    let r = pairs.gene(0);
    assert_eq!(pairs.dist[r.clone()], [0, 10_000]);
    assert_eq!(pairs.dist[pairs.gene(3)], [1_000]);
}

#[test]
fn contact_weights_decay_with_distance_and_sum_to_one_per_gene() {
    let (genes, peaks) = fixture();
    let k = kernel();
    assert!(k.contact(0) > k.contact(1_000));
    assert!(k.contact(1_000) > k.contact(100_000));
    let pairs = build_cis_pairs(&genes, &peaks, &k);
    for g in [0usize, 1, 3] {
        let s: f32 = pairs.weight[pairs.gene(g)].iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "gene {g} weights sum to {s}");
    }
    let w = &pairs.weight[pairs.gene(0)];
    assert!(w[0] > w[1], "the nearer peak weighs more: {w:?}");
    let expect = k.contact(0) / (k.contact(0) + k.contact(10_000));
    assert!((w[0] - expect).abs() < 1e-6);
}

/// The ABC model's contact, as its `get_powerlaw_at_distance` gives it
/// with `hic_gamma` 1.024 (`scale` aside: it cancels in the shares): flat
/// below 5 kb.
#[test]
fn the_abc_model_contact_is_abc_s_power_law() {
    let k = AbcKernel::abc_model(500_000, 200);
    // numpy: np.exp(-1.024 * np.log(np.clip(d, 5000, np.inf) + 1))
    for (d, want) in [
        (0, 0.000_162_991_809_394_594_37),
        (-4_999, 0.000_162_991_809_394_594_37),
        (5_000, 0.000_162_991_809_394_594_37),
        (10_000, 8.015_959_798_608_436e-5),
        (100_000, 7.585_698_072_734_248e-6),
    ] {
        let got = f64::from(k.contact(d));
        assert!((got - want).abs() <= 1e-6 * want, "{d}: {got} vs {want}");
    }
}

#[test]
fn peaks_that_reach_no_gene_are_counted() {
    let (genes, peaks) = fixture();
    let pairs = build_cis_pairs(&genes, &peaks, &kernel());
    assert_eq!(pairs.n_unparsed_peaks, 1);
    assert_eq!(
        pairs.n_unreached_peaks, 2,
        "the far peak and the unparsed one"
    );
}

/// The default `max_per_gene` is far above the fixture's candidates, so it
/// keeps every in-window peak: the pairs are those of no cap at all.
#[test]
fn the_default_cap_keeps_every_in_window_peak() {
    let (genes, peaks) = fixture();
    let capped = build_cis_pairs(&genes, &peaks, &kernel());
    let uncapped = AbcKernel {
        max_per_gene: usize::MAX,
        ..kernel()
    };
    let all = build_cis_pairs(&genes, &peaks, &uncapped);
    assert_eq!(capped.gene_ptr, all.gene_ptr);
    assert_eq!(capped.peak, all.peak);
    assert_eq!(capped.weight, all.weight);
}

/// At most `max_per_gene` candidates per gene, nearest first, in ascending
/// peak order, and the ABC contact renormalised over the ones kept.
#[test]
fn the_cap_keeps_the_nearest_candidates() {
    let genes = vec![gene("chr1", 50_000)];
    let peaks = vec![
        peak("chr1", 30_000, 30_200), // 19.9 kb
        peak("chr1", 49_900, 50_100), // at the TSS
        peak("chr1", 55_000, 55_200), // 5.1 kb
        peak("chr1", 90_000, 90_200), // 40.1 kb
    ];
    let k = AbcKernel {
        window: 100_000,
        max_per_gene: 2,
        ..AbcKernel::default()
    };
    let pairs = build_cis_pairs(&genes, &peaks, &k);
    assert_eq!(peaks_of(&pairs, 0), vec![1, 2]);
    let w: f32 = pairs.weight[pairs.gene(0)].iter().sum();
    assert!((w - 1.0).abs() < 1e-6, "kept weights sum to {w}");
    let want = k.contact(0) / (k.contact(0) + k.contact(5_100));
    assert!((pairs.weight[pairs.gene(0)][0] - want).abs() < 1e-6);
}

/// Peaks map to genomic blocks: chromosome × `window`-bp bins by midpoint,
/// with every unparsed peak in one shared block.
#[test]
fn peaks_fall_in_chromosome_window_blocks() {
    let peaks = vec![
        peak("chr1", 100, 300),             // chr1 bin 0
        peak("chr1", 900_000, 900_200),     // chr1 bin 0
        peak("chr1", 1_500_000, 1_500_200), // chr1 bin 1
        peak("chr2", 100, 300),             // chr2 bin 0
        peak("2", 900_000, 900_200),        // chr2 bin 0, no `chr` prefix
        None,
        None,
    ];
    let b = chickpea::cis_candidates::peak_blocks(&peaks, 1_000_000);
    assert_eq!(b[0], b[1]);
    assert_ne!(b[0], b[2]);
    assert_ne!(b[0], b[3]);
    assert_eq!(b[3], b[4]);
    assert_eq!(b[5], b[6]);
    assert!(b[..5].iter().all(|&x| x != b[5]));
}

#[test]
fn a_prior_keeps_each_genes_pairs_above_min_as_shares() {
    use chickpea::cis_candidates::pairs_from_pips;
    let genes: Vec<Box<str>> = ["g1", "g2", "g3"].map(Into::into).to_vec();
    let peaks: Vec<Box<str>> = ["p1", "p2", "p3"].map(Into::into).to_vec();
    let prior = [
        ("g1", "p3", 30, 0.6),
        ("g1", "p1", 10, 0.2),
        ("g1", "p2", 20, 0.05), // below min
        ("g2", "p2", 5, 0.01),  // g2 keeps nothing
        ("g9", "p1", 5, 0.9),   // not a gene of the run
    ];
    let (pairs, unmatched) = pairs_from_pips(&genes, &peaks, prior, 0.1);
    assert_eq!(unmatched, 1);
    assert_eq!(peaks_of(&pairs, 0), [0, 2]);
    assert_eq!(pairs.dist[pairs.gene(0)], [10, 30]);
    let w = &pairs.weight[pairs.gene(0)];
    assert!((w[0] - 0.25).abs() < 1e-6 && (w[1] - 0.75).abs() < 1e-6);
    assert!(pairs.gene(1).is_empty() && pairs.gene(2).is_empty());
    assert_eq!((pairs.n_genes_placed, pairs.n_unreached_peaks), (1, 1));
}
