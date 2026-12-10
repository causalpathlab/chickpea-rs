//! embed-peak-to-gene: cis-regulatory links read off a joint multiome embedding.
//! Entry point: [`run::run_embed_peak_to_gene`].
//!
//! RNA genes and ATAC peaks share one multiome axis ([`joint_embedding`]); ATAC
//! is module-only. Cis ABC pairs feed phase-1 ReLU gates (engine mix); link
//! tables come from [`link_tables`].

pub mod joint_embedding;
pub mod link_tables;
pub mod links_by_cluster;
pub mod regroup;
pub mod run;
mod training_data;

pub use regroup::{run_regroup, RegroupArgs};
pub use run::{run_embed_peak_to_gene, EmbedPeakToGeneArgs, EmbeddingArgs};
