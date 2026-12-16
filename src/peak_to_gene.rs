//! peak-to-gene: links of each gene's cis peaks, by any of its methods,
//! each a subcommand ([`PeakToGeneMethod`], [`run_peak_to_gene`]) on the
//! same cells and cis pairs (`run`):
//!
//! - `natto` ([`natto`]): causal links, fine-mapped on cells. Averaging
//!   cells into pseudobulks would remove the within-state variation in
//!   accessibility that identifies a causal peak. The confounders are each
//!   cell's depth, batch, covariate scores, and expression PCs and
//!   accessibility LSI over the other chromosomes (`loco_confounders`); the
//!   tables are [`natto::causal_links`]'. Per gene, every cis peak's
//!   accessibility is a treatment of the gene's expression, adjusted for
//!   measured confounders by cross-fitted propensity scores
//!   (`propensity_logistic`) and expected outcomes by ridge on a natural
//!   spline basis of the confounders (`expected_outcome`,
//!   `confounder_splines`), and estimated by overlap-weighted contrasts
//!   (`natto::effect_contrasts`) at each of its break points, merged into
//!   one effect and one permutation test (`natto::break_point_merge`,
//!   `natto::permutation_tail`); peaks are then selected one effect at a time, each selection entering the other
//!   peaks' propensity models (`natto`'s `selection_rounds`). Entry point:
//!   [`fine_map_gene`], with the confounders and folds shared by every gene in [`Confounders`], and
//!   each peak's sparse counts and round-1 propensities shared by every
//!   gene in cis of it in [`PeakExposures`].
//! - `scarlink`, `snapatac`, `ols`, `corr`, `corr-bg`, `abc`
//!   (`pair_scores`, run by `pair_scores`'s `run`): each scores every cis
//!   pair: SCARlink's gene model (`pair_scores::scarlink`, fitted by
//!   `pair_scores::poisson_regression`), SnapATAC's logistic regression
//!   (`pair_scores::snapatac_logistic_regression`), least squares (on the same
//!   confounders with `--adjust`), correlation (plain, and against
//!   matched background peaks), and the ABC contact share.

mod cell_counts;
mod confounder_splines;
mod expected_outcome;
pub mod job_array;
mod loco_confounders;
pub mod method_files;
pub mod natto;
mod pair_columns;
pub(crate) mod pair_scores;
mod peak_exposures;
mod propensity_logistic;
mod run;

pub use natto::{
    bonferroni_cutoff, fine_map_gene, run_natto, BreakPointStats, FineMap, FineMapArgs,
    FineMapParams, GeneInput, NattoArgs, RoundStats,
};
pub use pair_scores::{CorrBgArgs, OlsArgs, ScoredMethod};
pub use peak_exposures::{Confounders, PeakExposures, SparseCounts};
pub use propensity_logistic::LogitParams;
pub use run::{
    run_peak_to_gene, ConfounderArgs, Expression, PeakToGeneArgs, PeakToGeneMethod, SharedArgs,
    BLOCK_GENES, MIN_ARM_CELLS,
};

/// Random data for the tests.
#[cfg(test)]
pub(crate) mod test_data {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    pub fn rng(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// A sparse column of `n` cells, each nonzero with probability
    /// `density`, its value uniform on [0, 1).
    pub fn sparse_column(r: &mut StdRng, n: usize, density: f64) -> (Vec<u32>, Vec<f64>) {
        let (mut cells, mut values) = (Vec::new(), Vec::new());
        for i in 0..n as u32 {
            if r.random::<f64>() < density {
                cells.push(i);
                values.push(r.random());
            }
        }
        (cells, values)
    }

    /// A Poisson draw with mean `mu`, by inversion (small means).
    pub fn poisson(r: &mut StdRng, mu: f64) -> f64 {
        let (mut k, mut p) = (0.0, (-mu).exp());
        let mut cdf = p;
        let u: f64 = r.random();
        while u > cdf && k < 1000.0 {
            k += 1.0;
            p *= mu / k;
            cdf += p;
        }
        k
    }

    /// A standard normal draw (Box–Muller).
    pub fn normal(r: &mut StdRng) -> f64 {
        let u1: f64 = r.random::<f64>().max(f64::MIN_POSITIVE);
        let u2: f64 = r.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}
