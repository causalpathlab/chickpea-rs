//! `chickpea simulate`: paired RNA and ATAC counts drawn from a copula
//! fitted to a real multiome dataset, with causal peak-to-gene links
//! planted on top.
//!
//! Genes and peaks are fitted jointly: each feature's count distribution
//! within each cell group, and a low-rank latent factor shared by both
//! modalities. The cell group, the two (correlated) depths and the factor
//! are what peaks and genes share, written as each cell's true
//! confounders; given them, a peak and a gene are independent but for a
//! planted link. The
//! residual of each feature is its own, so the data's own peak-gene links do
//! not survive the fit; the planted links ([`planted_links`]) are the only
//! ones, each with one effect in every cell type.

pub mod covariate_confounders;
pub mod joint_sampler;
pub mod planted_links;
pub mod reference_fit;
pub mod run;

pub use run::{run_simulate, SimulateArgs};
