//! The integration tests, one binary: the shared fixture is compiled once
//! and every helper of it is some test's.

mod cell_covariates;
mod cis_candidates;
mod cli;
mod common;
mod job_array;
mod joint_embedding;
mod link;
mod link_tables;
mod links_by_cluster;
mod mcp;
mod peak_to_gene;
#[cfg(feature = "tui")]
mod view;
