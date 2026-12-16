//! `chickpea link`: peak-to-gene natto, then embed-peak-to-gene with its
//! causal links as the gate prior (`--links`), under one output prefix. Both
//! steps keep their own tables and records there, and each stays runnable
//! alone.

use crate::embed_peak_to_gene::{run_embed_peak_to_gene, EmbedPeakToGeneArgs, EmbeddingArgs};
use crate::paired_inputs::{CisWindowArgs, PairedInputArgs, MAX_CIS};
use crate::peak_to_gene::{
    run_natto, ConfounderArgs, FineMapArgs, NattoArgs, PeakToGeneArgs, SharedArgs, BLOCK_GENES,
};
use crate::prelude::*;

#[derive(Args, Debug)]
pub struct LinkArgs {
    #[command(flatten)]
    pub inputs: PairedInputArgs,

    #[command(flatten)]
    pub shared: SharedArgs,

    #[command(flatten, next_help_heading = "Confounders (peak-to-gene natto)")]
    pub confounders: ConfounderArgs,

    #[command(
        flatten,
        next_help_heading = "Causal fine-mapping (peak-to-gene natto)"
    )]
    pub fine_map: FineMapArgs,

    #[arg(
        long,
        default_value_t = BLOCK_GENES,
        help = "Consecutive genes read together, sharing their cis peaks"
    )]
    pub block_genes: usize,

    #[command(flatten, next_help_heading = "Embedding (embed-peak-to-gene)")]
    pub embedding: EmbeddingArgs,

    #[arg(
        long,
        default_value_t = 0.1,
        help = "Least PIP of a cis pair the embedding pools"
    )]
    pub min_pip: f32,

    #[arg(long, default_value_t = 42, help = "Random seed of both steps")]
    pub seed: u64,

    #[arg(long, short, help = "Output prefix of both steps' tables")]
    pub out: Box<str>,
}

impl LinkArgs {
    /// The causal step.
    #[must_use]
    pub fn peak_to_gene(&self) -> NattoArgs {
        NattoArgs {
            common: PeakToGeneArgs {
                inputs: self.inputs.clone(),
                shared: self.shared.clone(),
                // Every gene: the embedding is genome-wide.
                region: None,
                job: None,
                block_genes: self.block_genes,
                seed: self.seed,
                out: self.out.clone(),
            },
            confounders: self.confounders.clone(),
            fine_map: self.fine_map.clone(),
        }
    }

    /// The embedding, its prior the causal step's links. The QC report,
    /// the same cells', is the causal step's.
    #[must_use]
    pub fn embed(&self) -> EmbedPeakToGeneArgs {
        let mut inputs = self.inputs.clone();
        inputs.qc.qc_report = None;
        EmbedPeakToGeneArgs {
            inputs,
            // its pairs are the causal step's (--links): the cap is not read
            cis: CisWindowArgs {
                cis_window: self.shared.cis_window,
                max_cis: MAX_CIS,
            },
            embedding: self.embedding.clone(),
            links: Some(self.out.clone()),
            min_pip: self.min_pip,
            seed: self.seed,
            out: self.out.clone(),
        }
    }

    /// Every file a run with output prefix `out` may write: both steps'.
    #[must_use]
    pub fn outputs_of(out: &str) -> Vec<std::path::PathBuf> {
        let mut made = NattoArgs::outputs_of(out);
        made.extend(EmbedPeakToGeneArgs::outputs_of(out));
        made
    }

    /// Every file both steps are sure to write.
    #[must_use]
    pub fn outputs(&self) -> Vec<std::path::PathBuf> {
        let mut made = self.peak_to_gene().outputs();
        for f in self.embed().outputs() {
            if !made.contains(&f) {
                made.push(f);
            }
        }
        made
    }
}

/// Run peak-to-gene, then the embedding over its causal links.
pub fn run_link(args: &LinkArgs) -> anyhow::Result<()> {
    info!(
        "link: peak-to-gene natto, then embed-peak-to-gene --links {}",
        args.out
    );
    run_natto(&args.peak_to_gene())?;
    run_embed_peak_to_gene(&args.embed())
}
