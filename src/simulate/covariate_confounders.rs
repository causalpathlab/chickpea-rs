//! Confounders shaped like the per-cell covariates natto scores
//! (`--covariate`): one factor per built-in gene set (cell cycle S and G2/M,
//! mito and ribo shares, stress, ...), moving the set's genes and the peaks
//! near them. Its cell-level value is what a covariate score of the set
//! recovers, so a run that bins the covariates adjusts for it, and one that
//! does not leaves those genes' cis pairs confounded.

use super::joint_sampler::{unit_vector, Factors};
use super::reference_fit::Reference;
use crate::cis_candidates::{build_cis_pairs, AbcKernel};
use genomic_data::gene_sets::CovariateSets;
use genomic_data::name_matching::GeneIndex;

/// One covariate set's factor: its label (`covariate` or `covariate/set`),
/// the genes in the set and the peaks near them (indices into the
/// reference's genes and peaks).
#[derive(Debug, Clone)]
pub struct CovariateFactor {
    pub label: String,
    pub genes: Vec<usize>,
    pub peaks: Vec<usize>,
}

/// The factors of the built-in covariates `names` (each a covariate of
/// [`CovariateSets::builtin`], one factor per set of it) whose genes are in
/// the reference: each moves its set's genes and the peaks within `window`
/// bp of one's TSS. Sets with no gene in the reference are left out.
///
/// # Errors
/// A name that is no built-in covariate, or one given twice.
pub fn covariate_factors(
    reference: &Reference,
    names: &[String],
    window: i64,
) -> anyhow::Result<Vec<CovariateFactor>> {
    let sets = CovariateSets::builtin();
    let known = sets.covariates();
    for (i, n) in names.iter().enumerate() {
        anyhow::ensure!(
            !names[..i].contains(n),
            "--covariate-confounders: {n} is given twice"
        );
        anyhow::ensure!(
            known.contains(&n.as_str()),
            "--covariate-confounders: {n} is no built-in covariate (built-in: {})",
            known.join(", ")
        );
    }
    let index = GeneIndex::build(&reference.genes);
    let coords: Vec<_> = reference.coords.iter().cloned().map(Some).collect();
    let mut factors = Vec::new();
    for name in names {
        for set in sets.of(name) {
            let mut genes = set.matched_rows(&index);
            genes.sort_unstable();
            if genes.is_empty() {
                continue;
            }
            let peaks = peaks_near(reference, &coords, &genes, window);
            factors.push(CovariateFactor {
                label: set.label(),
                genes,
                peaks,
            });
        }
    }
    Ok(factors)
}

/// The peaks (`coords`, the reference's) within `window` bp of a TSS of
/// `genes` (sorted), by the cis rule planted links use, in index order.
fn peaks_near(
    reference: &Reference,
    coords: &[Option<genomic_data::coordinates::PeakCoord>],
    genes: &[usize],
    window: i64,
) -> Vec<usize> {
    let tss: Vec<_> = (0..reference.tss.len())
        .map(|g| {
            genes
                .binary_search(&g)
                .is_ok()
                .then(|| reference.tss[g].clone())
        })
        .collect();
    let kernel = AbcKernel {
        window,
        max_per_gene: usize::MAX,
        ..AbcKernel::default()
    };
    let mut peaks: Vec<usize> = build_cis_pairs(&tss, coords, &kernel)
        .peak
        .into_iter()
        .map(|p| p as usize)
        .collect();
    peaks.sort_unstable();
    peaks.dedup();
    peaks
}

/// The factors as model loadings over `n_genes` genes then `n_peaks` peaks,
/// carrying `pve` of each moved feature's variance: a feature moved by
/// several factors loads on each equally (a unit vector). No factors: none.
#[must_use]
pub fn covariate_loadings(
    factors: &[CovariateFactor],
    n_genes: usize,
    n_peaks: usize,
    pve: f64,
) -> Factors {
    if factors.is_empty() {
        return Factors::default();
    }
    let mut on: Vec<Option<Vec<f64>>> = vec![None; n_genes + n_peaks];
    for (k, f) in factors.iter().enumerate() {
        let features = f.genes.iter().copied();
        for i in features.chain(f.peaks.iter().map(|&p| n_genes + p)) {
            on[i].get_or_insert_with(|| vec![0.0; factors.len()])[k] = 1.0;
        }
    }
    Factors::new(pve, on.into_iter().map(|l| l.map(unit_vector)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factor(genes: &[usize], peaks: &[usize]) -> CovariateFactor {
        CovariateFactor {
            label: "x".into(),
            genes: genes.to_vec(),
            peaks: peaks.to_vec(),
        }
    }

    /// A feature in two sets loads on both equally, at unit length; one in
    /// none carries no share.
    #[test]
    fn loadings_are_unit_vectors_over_the_sets_a_feature_is_in() {
        let f = covariate_loadings(&[factor(&[0, 1], &[0]), factor(&[1], &[])], 2, 2, 0.3);
        assert!((f.cov(1, 1) - 0.3).abs() < 1e-12);
        assert!((f.cov(0, 2) - 0.3).abs() < 1e-12);
        assert!((f.cov(0, 1) - 0.3 / 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(f.cov(3, 3), 0.0);
    }
}
