//! peak-to-gene: causal links of each gene's cis peaks.
//!
//! Per gene, every cis peak's accessibility is a treatment of the gene's
//! expression, adjusted for measured confounders by cross-fitted propensity
//! scores (`propensity_logistic`) and estimated by Hájek contrasts
//! (`hajek_contrast`) at each of its break points, merged into one effect
//! and one Wald z (`break_point_merge`); peaks are then selected one effect
//! at a time, each selection entering the other peaks' propensity models
//! (`selection_rounds`). Entry point: [`fine_map_gene`], with the
//! confounders and folds shared by every gene in [`Confounders`].

mod break_point_merge;
mod hajek_contrast;
mod propensity_logistic;
mod selection_rounds;

pub use propensity_logistic::LogitParams;
pub use selection_rounds::{
    bonferroni_cutoff, fine_map_gene, BreakPointStats, Confounders, FineMap, FineMapParams,
    GeneInput, RoundStats,
};

/// Random data for the tests.
#[cfg(test)]
pub(crate) mod test_data {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    pub fn rng(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// A standard normal draw (Box–Muller).
    pub fn normal(r: &mut StdRng) -> f64 {
        let u1: f64 = r.random::<f64>().max(f64::MIN_POSITIVE);
        let u2: f64 = r.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}
