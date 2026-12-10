//! chickpea: cis-regulatory peak-to-gene linkage for paired single-cell RNA + ATAC.
//! The library holds the pipeline; `main.rs` is the CLI over it.

pub mod cell_covariates;
pub mod cell_groups;
pub mod cell_qc;
pub mod cis_candidates;
pub mod common;
pub mod embed_peak_to_gene;
pub mod gene_positions;
pub mod link;
pub mod mcp;
pub mod paired_counts;
pub mod paired_inputs;
pub mod paired_samples;
pub mod peak_to_gene;
#[cfg(feature = "tui")]
pub mod run;
pub mod run_record;
pub mod steps;
#[cfg(feature = "tui")]
pub mod tui;
#[cfg(feature = "tui")]
pub mod view;
