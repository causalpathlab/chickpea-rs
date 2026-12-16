//! Peak-to-gene runs, as the viewer shows them: natto's PIPs and the pair
//! scores' (`chickpea peak-to-gene <method>`) values, each method a
//! marginal row of a locus, one value per link over all the cells, beside
//! or without an embedding's per-group rows.

use crate::embed_peak_to_gene::link_tables;
use crate::peak_to_gene::method_files;
use crate::peak_to_gene::natto::causal_links;
use crate::peak_to_gene::pair_scores::{self, links_table, LinkCalledBy};
use crate::peak_to_gene::{bonferroni_cutoff, ScoredMethod};
use std::path::Path;

/// natto's floor: the least PIP drawn, as `embed-peak-to-gene --links`
/// keeps by default.
pub const PIP_FLOOR: f32 = 0.1;

/// The level of the Bonferroni cutoff a z is drawn from, over the gene's
/// candidates in its run.
pub const Z_LEVEL: f64 = 0.05;

/// What a method's row holds for each link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// natto's posterior inclusion probability: drawn from [`PIP_FLOOR`].
    Pip,
    /// A test's z (ols, corr, corr-bg, snapatac: its positive part alone):
    /// drawn from the gene's Bonferroni cutoff.
    Z,
    /// A score ranked within the gene (abc, scarlink): drawn by the
    /// locus's cutoff alone.
    Score,
}

impl Value {
    /// The value's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Value::Pip => "PIP",
            Value::Z => "z",
            Value::Score => "score",
        }
    }

    /// The least drawn, in a few words: `PIP ≥ 0.1`, `|z| ≥ 3.5`, `score`.
    #[must_use]
    pub fn floor_text(self, floor: f32) -> String {
        match self {
            Value::Pip => format!("PIP ≥ {floor}"),
            Value::Z => format!("|z| ≥ {floor:.1}"),
            Value::Score => "score".into(),
        }
    }
}

/// One peak-to-gene method's links, merged into the run's.
#[derive(Clone, Debug, PartialEq)]
pub struct Method {
    /// Its name, as rows and measures take it: the method's (`natto`,
    /// `ols`), and its run's after it where two runs share a method.
    pub name: String,
    pub value: Value,
    /// The run it was read from (its out prefix).
    pub from: String,
    /// Each link's value, in the order of the run's links: NaN where this
    /// method's run did not score the pair.
    pub(super) values: Vec<f32>,
    /// Each link's effect size and its standard error, in the same order,
    /// for a method that estimates one (natto's θ, ols's coefficient).
    pub(super) effect: Option<Effects>,
}

/// Each link's effect size and its standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct Effects {
    pub effect: Vec<f32>,
    pub se: Vec<f32>,
}

impl Method {
    /// The floor of a gene with these `links` (rows of the run's), the
    /// least |value| drawn or counted: [`PIP_FLOOR`]; for a z, the
    /// Bonferroni cutoff at [`Z_LEVEL`] over the gene's candidates in this
    /// method's run; 0 for a score.
    #[must_use]
    pub fn floor(&self, links: std::ops::Range<usize>) -> f32 {
        let candidates = self.values[links].iter().filter(|v| v.is_finite()).count();
        floor(self.value, candidates)
    }
}

/// A method's links as its table has them, before they are merged.
pub(super) struct Found {
    pub method: &'static str,
    pub value: Value,
    pub from: String,
    pub gene: Vec<Box<str>>,
    pub peak: Vec<Box<str>>,
    pub distance: Vec<f64>,
    pub values: Vec<f64>,
    /// Each link's effect size and standard error, where the method has them.
    pub effect: Option<(Vec<f64>, Vec<f64>)>,
}

/// The peak-to-gene runs `path` names: one table or record names its
/// method's run; an out prefix (or an embedding's table there), every
/// method that wrote there.
pub(super) fn find(path: &str) -> anyhow::Result<Vec<Found>> {
    match method_files::Method::of_file(path) {
        Some((method_files::Method::Natto, out)) => return Ok(vec![natto(out)?]),
        Some((method_files::Method::Scored(m), out)) => return Ok(vec![scored(m, out)?]),
        None => {}
    }
    let embedding = link_tables::prefix_of(path);
    let path = if embedding != path && link_tables::is_run(&embedding) {
        embedding.as_str()
    } else {
        path
    };
    let mut found = Vec::new();
    if causal_links::is_run(path) {
        found.push(natto(path)?);
    }
    for m in ScoredMethod::ALL {
        if Path::new(&links_table(m, path)).exists() {
            found.push(scored(m, path)?);
        }
    }
    Ok(found)
}

fn natto(out: &str) -> anyhow::Result<Found> {
    let l = causal_links::read_links(out)?;
    Ok(Found {
        method: "natto",
        value: Value::Pip,
        from: out.to_string(),
        gene: l.gene,
        peak: l.peak,
        distance: l.distance,
        values: l.pip,
        effect: Some((l.theta, l.se)),
    })
}

fn scored(m: ScoredMethod, out: &str) -> anyhow::Result<Found> {
    let l = pair_scores::read_links(&links_table(m, out))?;
    let called_by = m.links_called_by();
    let value = match called_by {
        LinkCalledBy::Score => Value::Score,
        LinkCalledBy::TwoSidedZ | LinkCalledBy::PositiveZ => Value::Z,
    };
    let values = l
        .score
        .iter()
        .zip(&l.z)
        .map(|(&s, &z)| called_by.link_value(s, z))
        .collect();
    // a coefficient's z gives its standard error: the effect size
    let effect = m.score_has_standard_error().then(|| {
        let se = l.score.iter().zip(&l.z).map(|(b, z)| b / z).collect();
        (l.score, se)
    });
    Ok(Found {
        method: m.name(),
        value,
        from: out.to_string(),
        gene: l.gene,
        peak: l.peak,
        distance: l.distance,
        values,
        effect,
    })
}

/// Each found method's name: its own, or where runs share a method, what
/// tells their file names apart after it (runs `out/ols` and
/// `out/ols_adjusted`: `ols` and `ols adjusted`), or their paths where the
/// file names are the same. Beside an embedding, a method named as one of
/// its measures (abc, corr) is `p2g abc`, `p2g corr`.
pub(super) fn names(found: &[Found], embedding: bool) -> Vec<String> {
    let file_name = |f: &Found| {
        Path::new(&f.from)
            .file_name()
            .map_or_else(|| f.from.clone(), |n| n.to_string_lossy().into_owned())
    };
    let same_files = found.iter().enumerate().any(|(i, f)| {
        found[..i]
            .iter()
            .any(|o| o.method == f.method && file_name(o) == file_name(f))
    });
    let file = |f: &Found| {
        if same_files {
            f.from.clone()
        } else {
            file_name(f)
        }
    };
    let method = |f: &Found| {
        let clash = embedding && super::Measure::ALL.iter().any(|m| m.name() == f.method);
        if clash {
            format!("p2g {}", f.method)
        } else {
            f.method.to_string()
        }
    };
    found
        .iter()
        .map(|f| {
            let mine = file(f);
            let shared: Vec<String> = found
                .iter()
                .filter(|o| o.method == f.method)
                .map(file)
                .collect();
            if shared.len() < 2 {
                return method(f);
            }
            let common = shared
                .iter()
                .map(|o| {
                    o.chars()
                        .zip(mine.chars())
                        .take_while(|(a, b)| a == b)
                        .count()
                })
                .min()
                .unwrap_or(0);
            let rest: String = mine.chars().skip(common).collect();
            let rest = rest.trim_matches(|c: char| "_-. ".contains(c));
            if rest.is_empty() {
                method(f)
            } else {
                format!("{} {rest}", method(f))
            }
        })
        .collect()
}

/// A gene's floor for `value`, `n` its candidates in the method's run.
fn floor(value: Value, n: usize) -> f32 {
    match value {
        Value::Pip => PIP_FLOOR,
        Value::Z => bonferroni_cutoff(n, Z_LEVEL) as f32,
        Value::Score => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(method: &'static str, from: &str) -> Found {
        Found {
            method,
            value: Value::Z,
            from: from.into(),
            gene: Vec::new(),
            peak: Vec::new(),
            distance: Vec::new(),
            values: Vec::new(),
            effect: None,
        }
    }

    #[test]
    fn runs_of_one_method_are_told_apart_by_their_names() {
        let f = [
            found("natto", "out/natto"),
            found("ols", "out/r_ols"),
            found("ols", "out/r_ols_adjusted"),
        ];
        assert_eq!(names(&f, false), ["natto", "ols", "ols adjusted"]);
        let f = [found("ols", "a/out"), found("ols", "b/out")];
        assert_eq!(names(&f, false), ["ols a/out", "ols b/out"]);
    }

    #[test]
    fn beside_an_embedding_a_method_named_as_its_measure_is_told_apart() {
        let f = [found("abc", "out/abc"), found("ols", "out/ols")];
        assert_eq!(names(&f, true), ["p2g abc", "ols"]);
        assert_eq!(names(&f, false), ["abc", "ols"]);
    }

    #[test]
    fn a_z_is_drawn_from_its_genes_bonferroni_cutoff() {
        assert!((floor(Value::Z, 1) - 1.96).abs() < 0.01);
        assert!(floor(Value::Z, 100) > 3.4);
        assert_eq!(floor(Value::Pip, 100), PIP_FLOOR);
        assert_eq!(floor(Value::Score, 100), 0.0);
    }
}
