//! The peak-to-gene methods, natto and those that score pairs, by name and
//! by the files a run of each writes at its output prefix.

use super::natto::causal_links;
use super::pair_scores::{self, ScoredMethod};

/// A peak-to-gene method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Method {
    Natto,
    Scored(ScoredMethod),
}

impl Method {
    /// Every one, in the order `peak-to-gene` lists them.
    pub fn all() -> impl Iterator<Item = Self> {
        std::iter::once(Self::Natto).chain(ScoredMethod::ALL.map(Self::Scored))
    }

    /// Their subcommands.
    #[must_use]
    pub fn names() -> Vec<&'static str> {
        Self::all().map(Self::name).collect()
    }

    /// Its subcommand.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Natto => "natto",
            Self::Scored(m) => m.name(),
        }
    }

    /// The one whose subcommand is `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::all().find(|m| m.name() == name)
    }

    /// The prefix of its run's record, for a run at output prefix `out`.
    #[must_use]
    pub fn record_prefix(self, out: &str) -> String {
        match self {
            Self::Natto => causal_links::record_prefix(out),
            Self::Scored(m) => pair_scores::record_prefix(m, out),
        }
    }

    /// The method and output prefix of the run that wrote `file`, one of its
    /// tables or its record.
    #[must_use]
    pub fn of_file(file: &str) -> Option<(Self, &str)> {
        if let Some((m, out)) = pair_scores::method_of(file) {
            return Some((Self::Scored(m), out));
        }
        let out = causal_links::prefix_of(file);
        (out != file).then_some((Self::Natto, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_record::run_record;

    #[test]
    fn a_methods_files_and_name_are_its_own() {
        for m in Method::all() {
            assert_eq!(Method::named(m.name()), Some(m));
            let record = run_record(&m.record_prefix("out/r.v2"));
            assert_eq!(Method::of_file(&record), Some((m, "out/r.v2")));
        }
        assert_eq!(
            Method::of_file("out/r.causal_genes.parquet"),
            Some((Method::Natto, "out/r"))
        );
        assert_eq!(Method::of_file("out/r"), None);
    }
}
