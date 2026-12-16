//! `peak-to-gene natto`: NATTO's causal fine-mapping of each gene's cis
//! peaks. `run` runs it; `selection_rounds` fine-maps one gene, round by
//! round, from each peak's overlap-weighted contrasts (`effect_contrasts`,
//! tested by `permutation_tail`) merged over its break points
//! (`break_point_merge`); [`causal_links`] writes and reads its tables.

#[cfg(test)]
mod acceptance_grid;
mod break_point_merge;
pub mod causal_links;
mod effect_contrasts;
mod overlap_rule;
mod permutation_tail;
mod run;
mod selection_rounds;

pub use run::{run_natto, FineMapArgs, NattoArgs};
pub use selection_rounds::{
    bonferroni_cutoff, fine_map_gene, BreakPointStats, FineMap, FineMapParams, GeneInput,
    RoundStats,
};
