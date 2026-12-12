use super::*;
use crate::peak_to_gene::pair_scores::pearson_dense as corr;
use statrs::statistics::Statistics;

fn mixture(rates: &[f64], weights: &[f64]) -> PoissonMixture {
    PoissonMixture {
        rates: rates.to_vec(),
        weights: weights.to_vec(),
    }
}

fn spread() -> PoissonMixture {
    mixture(&[0.2, 1.0, 4.0, 12.0], &[0.4, 0.3, 0.2, 0.1])
}

/// One group of `n` features of [`spread`], no depth coupling.
fn one_group(n: usize) -> JointModel {
    JointModel {
        groups: vec![GroupModel {
            share: 1.0,
            marginals: vec![spread(); n],
            depth_rho: vec![0.0; n],
            depth_corr: 1.0,
        }],
    }
}

/// `pve` carried by one factor the features `on` load on (by 1).
fn one_factor(n: usize, pve: f64, on: &[usize]) -> Factors {
    Factors::new(
        pve,
        (0..n).map(|f| on.contains(&f).then(|| vec![1.0])).collect(),
    )
}

/// Links `(gene, peak, positive)`.
fn links(l: &[(usize, usize, bool)]) -> Vec<PlantedLink> {
    l.iter()
        .map(|&(gene, peak, positive)| PlantedLink {
            gene,
            peak,
            distance: 0,
            positive,
        })
        .collect()
}

/// Per row of `rows`, its counts over `n` cells.
fn dense(t: &Triplets, rows: usize, n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; rows];
    for &(r, c, v) in t {
        m[r as usize][c as usize] = f64::from(v);
    }
    m
}

fn var(a: &[f64]) -> f64 {
    a.iter().population_variance()
}

#[test]
fn confounders_tie_a_peak_and_a_gene() {
    // features: 0 a peak, 1 a gene; no link between them
    let n = 4000;
    let model = one_group(2);
    let count_corr = |pve: f64| {
        let design = LatentDesign {
            confounders: one_factor(2, pve, &[0, 1]),
            ..LatentDesign::default()
        };
        let plan = LatentPlan::new(&model, &design, &[1], &[0], &[]);
        let s = sample_cells(&plan, n, 1);
        assert!(s.confounders.iter().all(|c| c.confounders.len() == 1));
        corr(&dense(&s.rna, 1, n)[0], &dense(&s.atac, 1, n)[0])
    };
    assert!(count_corr(0.5) > 0.2, "confounded {}", count_corr(0.5));
    assert!(count_corr(0.0).abs() < 0.05, "none {}", count_corr(0.0));
}

/// A covariate factor moves the features on it, peaks and genes alike, and
/// is recorded per cell; with none, the cells are drawn as without it.
#[test]
fn a_covariate_factor_ties_its_features_and_is_recorded() {
    // features: 0 and 1 peaks, 2 and 3 genes; the factor on peak 0, gene 2
    let n = 4000;
    let model = one_group(4);
    let design = LatentDesign {
        covariates: one_factor(4, 0.5, &[0, 2]),
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[2, 3], &[0, 1], &[]);
    let s = sample_cells(&plan, n, 4);
    assert!(s.confounders.iter().all(|c| c.covariates.len() == 1));
    let (rna, atac) = (dense(&s.rna, 2, n), dense(&s.atac, 2, n));
    let truth: Vec<f64> = s.confounders.iter().map(|c| c.covariates[0]).collect();
    let r = corr(&rna[0], &atac[0]);
    assert!(r > 0.2, "on the factor {r}");
    assert!(corr(&rna[0], &truth) > 0.4);
    for (g, p) in [(0, 1), (1, 0), (1, 1)] {
        let r = corr(&rna[g], &atac[p]);
        assert!(r.abs() < 0.05, "gene {g} peak {p}: {r}");
    }
    let without = LatentDesign::default();
    let none = LatentPlan::new(&model, &without, &[2, 3], &[0, 1], &[]);
    let plain = sample_cells(&none, n, 4);
    // the factor's own stream leaves every other draw as it was: the
    // features off it keep their counts, cell by cell
    assert_eq!(dense(&s.rna, 2, n)[1], dense(&plain.rna, 2, n)[1]);
    assert_eq!(dense(&s.atac, 2, n)[1], dense(&plain.atac, 2, n)[1]);
    for (a, b) in s.confounders.iter().zip(&plain.confounders) {
        assert_eq!((a.group, a.depth), (b.group, b.depth));
    }
}

#[test]
fn modality_only_factors_stay_in_their_modality() {
    // features: 0 and 1 peaks, 2 and 3 genes
    let n = 4000;
    let model = one_group(4);
    let design = LatentDesign {
        atac_only: one_factor(4, 0.5, &[0, 1]),
        rna_only: one_factor(4, 0.5, &[2, 3]),
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[2, 3], &[0, 1], &[]);
    let s = sample_cells(&plan, n, 2);
    let (rna, atac) = (dense(&s.rna, 2, n), dense(&s.atac, 2, n));
    let r = corr(&atac[0], &atac[1]);
    assert!(r > 0.2, "peaks {r}");
    let r = corr(&rna[0], &rna[1]);
    assert!(r > 0.2, "genes {r}");
    for (g, p) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let r = corr(&rna[g], &atac[p]);
        assert!(r.abs() < 0.05, "gene {g} peak {p}: {r}");
    }
}

#[test]
fn random_loadings_are_unit_vectors_on_their_features() {
    let pve = 0.2;
    let f = Factors::random(50, 3, pve, 7, |i| i % 2 == 0);
    assert_eq!(f.count, 3);
    for i in 0..50 {
        if i % 2 == 0 {
            assert!(f.row(i).len() == 3 && (f.cov(i, i) - pve).abs() < 1e-12);
        } else {
            assert!(f.row(i).is_empty() && f.pve_of(i) == 0.0);
        }
    }
}

#[test]
fn a_planted_link_moves_its_gene_alone() {
    // features: 0 a peak; 1 its gene; 2 a gene with no link
    let n = 4000;
    let model = one_group(3);
    let design = LatentDesign {
        link_pve: 0.5,
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[1, 2], &[0], &links(&[(0, 0, true)]));
    let s = sample_cells(&plan, n, 2);
    let (rna, atac) = (dense(&s.rna, 2, n), dense(&s.atac, 1, n));
    let r = corr(&rna[0], &atac[0]);
    assert!(r > 0.2, "linked {r}");
    let r = corr(&rna[1], &atac[0]);
    assert!(r.abs() < 0.05, "unlinked {r}");
}

#[test]
fn a_link_keeps_its_genes_distribution() {
    let n = 8000;
    let model = one_group(2);
    let design = LatentDesign {
        link_pve: 0.6,
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[1], &[0], &links(&[(0, 0, false)]));
    let got = dense(&sample_cells(&plan, n, 3).rna, 1, n).remove(0);
    let want = spread();
    let mean = got.iter().mean();
    assert!(
        (mean / want.mean() - 1.0).abs() < 0.06,
        "mean {mean} vs {}",
        want.mean()
    );
    let zeros = got.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let want_zeros: f64 = want
        .rates
        .iter()
        .zip(&want.weights)
        .map(|(r, w)| w * (-r).exp())
        .sum();
    assert!(
        (zeros - want_zeros).abs() < 0.02,
        "zeros {zeros} vs {want_zeros}"
    );
}

#[test]
fn a_linked_genes_latent_has_unit_variance_and_the_links_their_share() {
    // features: 0 and 1 peaks, 2 their gene; confounders on all three
    let model = one_group(3);
    let design = LatentDesign {
        confounders: one_factor(3, 0.3, &[0, 1, 2]),
        atac_only: one_factor(3, 0.2, &[0, 1]),
        link_pve: 0.2,
        ..LatentDesign::default()
    };
    let planted = links(&[(0, 0, true), (0, 1, true)]);
    let plan = LatentPlan::new(&model, &design, &[2], &[0, 1], &planted);
    let draws: Vec<CellDraw> = (0..20_000).map(|j| draw_cell(&plan, 9, j)).collect();
    let gene: Vec<f64> = draws.iter().map(|d| d.latent[0]).collect();
    let link: Vec<f64> = draws
        .iter()
        .map(|d| {
            plan.links()
                .iter()
                .map(|l| l.beta * d.latent[1 + l.link.peak])
                .sum()
        })
        .collect();
    assert!((var(&gene) - 1.0).abs() < 0.04, "gene var {}", var(&gene));
    assert!((var(&link) - 0.2).abs() < 0.02, "link var {}", var(&link));
    for p in [1, 2] {
        let peak: Vec<f64> = draws.iter().map(|d| d.latent[p]).collect();
        assert!((var(&peak) - 1.0).abs() < 0.04, "peak var {}", var(&peak));
    }
    let s = plan.mean_shares().linked_genes;
    assert!(
        (s.total() - 1.0).abs() < 1e-12 && (s.link - 0.2).abs() < 1e-12,
        "{s:?}"
    );
}

/// The same with a covariate factor on the gene and one of its causal
/// peaks: its overlap with the links counts, so the gene's latent keeps
/// unit variance and its shares sum to 1.
#[test]
fn a_covariate_overlap_counts_in_the_link_cap() {
    // features: 0 and 1 peaks, 2 their gene; a covariate on 0 and 2
    let model = one_group(3);
    let design = LatentDesign {
        confounders: one_factor(3, 0.2, &[0, 1, 2]),
        covariates: one_factor(3, 0.3, &[0, 2]),
        link_pve: 0.4,
        ..LatentDesign::default()
    };
    let planted = links(&[(0, 0, true), (0, 1, true)]);
    let plan = LatentPlan::new(&model, &design, &[2], &[0, 1], &planted);
    let draws: Vec<CellDraw> = (0..20_000).map(|j| draw_cell(&plan, 11, j)).collect();
    let gene: Vec<f64> = draws.iter().map(|d| d.latent[0]).collect();
    assert!((var(&gene) - 1.0).abs() < 0.04, "gene var {}", var(&gene));
    let s = plan.mean_shares().linked_genes;
    assert!(
        (s.total() - 1.0).abs() < 1e-12 && s.covariates > 0.0 && s.own >= 0.0,
        "{s:?}"
    );
}

#[test]
fn each_modality_has_its_own_depth() {
    // features: 0 and 1 peaks, 2 a gene; all strongly coupled to depth
    let n = 4000;
    let design = LatentDesign::default();
    let count_corr = |depth_corr: f64| {
        let mut model = one_group(3);
        model.groups[0].depth_rho = vec![0.7; 3];
        model.groups[0].depth_corr = depth_corr;
        let plan = LatentPlan::new(&model, &design, &[2], &[0, 1], &[]);
        let s = sample_cells(&plan, n, 4);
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
    let model = one_group(2);
    let design = LatentDesign {
        confounders: one_factor(2, 0.3, &[0, 1]),
        link_pve: 0.2,
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[1], &[0], &links(&[(0, 0, true)]));
    let draw = |seed| sample_cells(&plan, 300, seed).rna;
    assert_eq!(draw(5), draw(5));
    assert_ne!(draw(5), draw(6));
}

#[test]
fn links_are_capped_where_a_genes_shares_would_pass_one() {
    // features: 0 a peak, 1 its gene, both on one confounder: the link's
    // overlap with the gene's confounder term leaves less room than asked
    let model = one_group(2);
    let design = LatentDesign {
        confounders: one_factor(2, 0.5, &[0, 1]),
        rna_only: one_factor(2, 0.3, &[1]),
        link_pve: 0.2,
        ..LatentDesign::default()
    };
    let plan = LatentPlan::new(&model, &design, &[1], &[0], &links(&[(0, 0, true)]));
    let b = plan.links()[0].beta;
    // 0.5 + 0.3 + b^2 + 2 b 0.5 = 1
    assert!(
        (0.8 + b * b + b - 1.0).abs() < 1e-12 && b * b < 0.2,
        "beta {b}"
    );
    let draws: Vec<CellDraw> = (0..20_000).map(|j| draw_cell(&plan, 3, j)).collect();
    let gene: Vec<f64> = draws.iter().map(|d| d.latent[0]).collect();
    assert!((var(&gene) - 1.0).abs() < 0.04, "gene var {}", var(&gene));
    let s = plan.mean_shares().linked_genes;
    assert!(
        s.own.abs() < 1e-9 && (s.link - b * b).abs() < 1e-12,
        "{s:?}"
    );
}

#[test]
fn links_with_no_effect_are_not_planted() {
    let model = one_group(3);
    let planted = links(&[(0, 0, true), (0, 1, false)]);
    let mut design = LatentDesign::default();
    let plan = LatentPlan::new(&model, &design, &[2], &[0, 1], &planted);
    assert!(plan.links().is_empty());
    assert_eq!(plan.mean_shares().unlinked_genes.own, 1.0);
    design.link_pve = 0.3;
    let plan = LatentPlan::new(&model, &design, &[2], &[0, 1], &planted);
    let kept = plan.links();
    assert_eq!(kept.len(), 2);
    assert!(
        kept[0].beta > 0.0 && kept[1].beta < 0.0,
        "signs kept: {kept:?}"
    );
}

#[test]
fn counts_from_a_table_match_the_walk() {
    let m = spread();
    let (table, walk) = (CountDraw::of(&m), CountDraw::Walk(m.prepare()));
    assert!(matches!(table, CountDraw::Table(_)));
    for k in 1..1000 {
        let u = f64::from(k) / 1000.0;
        assert_eq!(table.count(u), walk.count(u), "u {u}");
    }
}
