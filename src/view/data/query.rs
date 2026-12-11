//! What the views ask of an open run: loci, rows, genes, summaries.

use super::*;

impl Run {
    /// Whether the run kept its peaks' accessibility (runs before the
    /// `peak_rates` table did not).
    #[must_use]
    pub fn has_rates(&self) -> bool {
        self.rates.is_some()
    }

    /// Gene `g`'s locus by `m`: `half` bp each side of its TSS (by default
    /// its farthest link and a tenth more, at least 20 kb; never under
    /// 1 kb). Its rows: each method's links, marginal, over all the cells;
    /// then the embedding's in all the cells and in each cluster, by `m`
    /// (by the score when `m` is a method).
    ///
    /// In an embedding row, a link's share is its weight (the gate, or the
    /// ABC prior for [`Measure::Abc`]) times its peak's accessibility there,
    /// over the gene's candidates (as `links_by_cluster` has it);
    /// [`Measure::Score`] is that share times the link's corr. The corr is
    /// marginal, one per link, so [`Measure::Corr`] is drawn in the row of
    /// all the cells only (where the peak is open). Without the
    /// accessibility, every row has the run's values.
    #[must_use]
    pub fn locus(&self, g: usize, m: Measure, half: Option<i64>) -> Option<Locus> {
        let m = m.of_embedding();
        let tss = self.tss[g].clone()?;
        let rows_of_g = self.by_gene[g].clone();
        let far = rows_of_g
            .clone()
            .map(|r| self.distance[r])
            .max()
            .unwrap_or(0);
        let half = half.unwrap_or((far + far / 10).max(20_000)).max(1_000);
        let (lo, hi) = ((tss.tss - half).max(0), tss.tss + half);
        let inside = |p: &Place| {
            chr_stripped(&p.chr) == chr_stripped(&tss.chr) && p.end >= lo && p.start <= hi
        };
        let shown: Vec<usize> = rows_of_g
            .clone()
            .filter(|&r| {
                self.place[self.link_peak[r] as usize]
                    .as_ref()
                    .is_some_and(inside)
            })
            .collect();
        let chrom = self.by_chr.get(chr_stripped(&tss.chr));
        let peaks: Vec<u32> = chrom.map_or_else(Vec::new, |c| {
            let start = |p: u32| self.place[p as usize].as_ref().map_or(0, |q| q.start);
            let a = c.peaks.partition_point(|&p| start(p) < lo - c.widest);
            let b = c.peaks.partition_point(|&p| start(p) <= hi);
            c.peaks[a..b]
                .iter()
                .copied()
                .filter(|&p| self.place[p as usize].as_ref().is_some_and(inside))
                .collect()
        });
        let genes: Vec<(Box<str>, i64)> = chrom.map_or_else(Vec::new, |c| {
            let a = c.genes.partition_point(|&i| self.placed[i].1.tss < lo);
            let b = c.genes.partition_point(|&i| self.placed[i].1.tss <= hi);
            c.genes[a..b]
                .iter()
                .map(|&i| (self.placed[i].0.clone(), self.placed[i].1.tss))
                .collect()
        });

        // A method's row: all the cells' accessibility, where it was kept.
        let all_rates: Vec<f32> = self.rates.as_ref().map_or_else(Vec::new, |_| {
            peaks.iter().map(|&p| self.rate(p, 0)).collect()
        });
        let method_rows = self.methods.iter().map(|method| {
            // natto's PIP takes its θ's sign, so a link that lowers the
            // gene's expression is drawn as negative.
            let value: Vec<f32> = shown
                .iter()
                .map(|&k| {
                    let v = method.values[k];
                    match &method.effect {
                        Some(e) if method.value == methods::Value::Pip && e.effect[k] < 0.0 => -v,
                        _ => v,
                    }
                })
                .collect();
            let scale = match method.value {
                methods::Value::Pip => 1.0,
                _ => super::super::figure::row_strongest(&value),
            };
            Row {
                label: method.name.clone(),
                cells: None,
                method: Some(RowMethod {
                    value: method.value,
                    floor: method.floor(rows_of_g.clone()),
                }),
                scale: Some(scale),
                value,
                rate: all_rates.clone(),
                activity: 0.0,
            }
        });
        let embedding_rows = (0..self.n_embedding_rows()).map(|r| {
            let (label, cells) = match r {
                0 => ("All cells".to_string(), Some(self.n_cells)),
                r => (
                    self.cluster_names
                        .get(r - 1)
                        .cloned()
                        .unwrap_or_else(|| format!("C{}", r - 1)),
                    self.cluster_sizes.get(r - 1).copied(),
                ),
            };
            let activity = self.activity(g, m, r);
            let value = self.values(&shown, m, r, activity);
            let rate = peaks.iter().map(|&p| self.rate(p, r)).collect();
            Row {
                label,
                cells,
                method: None,
                scale: None,
                value,
                rate,
                activity,
            }
        });
        let rows = method_rows.chain(embedding_rows).collect();
        Some(Locus {
            gene: self.genes[g].clone(),
            tss,
            lo,
            hi,
            measure: m,
            links: shown.into_iter().map(|r| self.link(r)).collect(),
            peaks: peaks
                .into_iter()
                .filter_map(|p| {
                    Some((
                        self.peaks[p as usize].clone(),
                        self.place[p as usize].clone()?,
                    ))
                })
                .collect(),
            rows,
            genes,
            steps: [-1, 1].map(|by| self.neighbour(g, by).map(|o| self.genes[o].clone())),
        })
    }

    /// Peak `p`'s accessibility in row `r` of a locus (0 all the cells,
    /// `k + 1` group `k`); 1 where the run kept none.
    fn rate(&self, p: u32, r: usize) -> f32 {
        self.rates.as_ref().map_or(1.0, |rt| rt.get(p, r))
    }

    /// The weights a gene's links pool its peaks by: their ABC prior by
    /// abc, else their gates.
    fn weight(&self, m: Measure) -> &[f32] {
        if m == Measure::Abc {
            &self.abc
        } else {
            &self.gate
        }
    }

    /// Gene `g`'s candidates' accessibility in row `r`, pooled through
    /// [`Run::weight`]: the gene's ATAC side there.
    fn activity(&self, g: usize, m: Measure, r: usize) -> f32 {
        let weight = self.weight(m);
        self.by_gene[g]
            .clone()
            .map(|k| weight[k] * self.rate(self.link_peak[k], r))
            .sum()
    }

    /// A gene's links `shown` (rows of the link columns), valued by `m` in
    /// row `r`: each one's share of `total`, the gene's [`Run::activity`]
    /// over all its candidates, not only those shown, so a link's value
    /// does not change with the window.
    fn values(&self, shown: &[usize], m: Measure, r: usize, total: f32) -> Vec<f32> {
        let weight = self.weight(m);
        shown
            .iter()
            .map(|&k| {
                let open = self.rate(self.link_peak[k], r);
                // A pair only a method scored has no corr here.
                let corr = if self.corr[k].is_finite() {
                    self.corr[k]
                } else {
                    0.0
                };
                let share = if total > 0.0 {
                    weight[k] * open / total
                } else {
                    0.0
                };
                match m {
                    Measure::Score | Measure::Method(_) => share * corr,
                    Measure::Gate | Measure::Abc => share,
                    Measure::Corr if r == 0 && open > 0.0 => corr,
                    Measure::Corr => 0.0,
                }
            })
            .collect()
    }

    /// Up to `n` of the run's genes named most like `name`: those holding
    /// it (any case), then those sharing the longest start with it.
    #[must_use]
    pub fn genes_like(&self, name: &str, n: usize) -> Vec<String> {
        let q = name.to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let common = |g: &str| g.chars().zip(q.chars()).take_while(|(a, b)| a == b).count();
        let mut scored: Vec<(usize, usize, &str)> = self
            .genes
            .iter()
            .filter_map(|g| {
                let l = g.to_lowercase();
                let holds = l.contains(&q) || q.contains(&l);
                let c = common(&l);
                (holds || c >= 2).then_some((usize::from(!holds), usize::MAX - c, &**g))
            })
            .collect();
        scored.sort_by(|a, b| (a.0, a.1, a.2.len(), a.2).cmp(&(b.0, b.1, b.2.len(), b.2)));
        scored
            .into_iter()
            .take(n)
            .map(|(_, _, g)| g.to_string())
            .collect()
    }

    /// The locus row `name` names: a method's name, `all` (all the
    /// cells), a group's name (any case), or a row's number as the locus
    /// lists them (the methods first).
    pub fn row_of(&self, name: &str) -> anyhow::Result<usize> {
        let n = name.trim();
        let n = if n.eq_ignore_ascii_case("all cells") {
            "all"
        } else {
            n
        };
        let names = self.row_names();
        if let Some(r) = names.iter().position(|x| x.eq_ignore_ascii_case(n)) {
            return Ok(r);
        }
        if let Some(r) = n.parse::<usize>().ok().filter(|&r| r < names.len()) {
            return Ok(r);
        }
        anyhow::ensure!(
            !(self.has_embedding && self.cluster_names.iter().any(|g| g.eq_ignore_ascii_case(n))),
            "no row {n:?}: this run kept no peak_rates, so a locus has no group rows"
        );
        anyhow::bail!("no row {n:?}: one of {}", names.join(", "))
    }

    /// Rows of the embedding in each locus: none without one; else all the
    /// cells, then each group when the run kept its peaks' accessibility.
    fn n_embedding_rows(&self) -> usize {
        if self.has_embedding {
            1 + self.rates.as_ref().map_or(0, |r| r.clusters.len())
        } else {
            0
        }
    }

    /// Rows in each locus: each method's, then the embedding's.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.methods.len() + self.n_embedding_rows()
    }

    /// Row `r`'s name, as [`Run::row_of`] reads it.
    #[must_use]
    pub fn row_name(&self, r: usize) -> String {
        let mut names = self.row_names();
        if r < names.len() {
            names.swap_remove(r)
        } else {
            r.to_string()
        }
    }

    /// Every locus row's name, in order: the methods', `all`, then the
    /// groups kept.
    fn row_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.methods.iter().map(|m| m.name.clone()).collect();
        if self.has_embedding {
            names.push("all".into());
            names.extend(
                self.cluster_names
                    .iter()
                    .take(self.n_embedding_rows() - 1)
                    .cloned(),
            );
        }
        names
    }

    /// What links can be measured by: the embedding's measures, when it is
    /// open, then each method.
    #[must_use]
    pub fn measures(&self) -> Vec<Measure> {
        let embedding = if self.has_embedding {
            &Measure::ALL[..]
        } else {
            &[]
        };
        embedding
            .iter()
            .copied()
            .chain((0..self.methods.len()).map(|i| Measure::Method(i as u8)))
            .collect()
    }

    /// The measure links are first shown by: the score, or without an
    /// embedding, the first method.
    #[must_use]
    pub fn first_measure(&self) -> Measure {
        self.measures().first().copied().unwrap_or(Measure::Score)
    }

    /// The measure after `m` in [`Run::measures`], round to the first.
    #[must_use]
    pub fn next_measure(&self, m: Measure) -> Measure {
        let all = self.measures();
        let i = all.iter().position(|&o| o == m).map_or(0, |i| i + 1);
        all.get(i % all.len().max(1)).copied().unwrap_or(m)
    }

    /// `m`'s name: the embedding's (`score`), or a method's (`natto`).
    #[must_use]
    pub fn measure_name(&self, m: Measure) -> String {
        match m {
            Measure::Method(i) => self
                .methods
                .get(usize::from(i))
                .map_or_else(|| "method".into(), |m| m.name.clone()),
            m => m.name().into(),
        }
    }

    /// The measure named `s`, among [`Run::measures`].
    pub fn measure(&self, s: &str) -> anyhow::Result<Measure> {
        let all = self.measures();
        all.iter()
            .copied()
            .find(|&m| self.measure_name(m).eq_ignore_ascii_case(s.trim()))
            .with_context(|| {
                let names: Vec<String> = all.iter().map(|&m| self.measure_name(m)).collect();
                format!("measure {s:?}: one of {}", names.join(", "))
            })
    }

    #[must_use]
    pub fn n_pairs(&self) -> usize {
        self.link_peak.len()
    }

    /// The gene named `name`: by its whole name, else as legume matches
    /// gene names across files ([`GeneIndex`]): by its symbol (`TGFB1`),
    /// its Ensembl id (`ENSG00000105329`), a renamed HGNC symbol, or the
    /// same gene joined differently.
    ///
    /// [`GeneIndex`]: genomic_data::name_matching::GeneIndex
    #[must_use]
    pub fn gene(&self, name: &str) -> Option<usize> {
        self.gene_of.get(name).copied().or_else(|| {
            self.gene_index
                .get_or_init(|| genomic_data::name_matching::GeneIndex::build(&self.genes))
                .match_gene(name)
        })
    }

    /// Gene `g`'s links by `m`, the strongest first ([`Measure::size`]).
    #[must_use]
    pub fn ranked_links(&self, g: usize, m: Measure) -> Vec<Link> {
        let mut links = self.links(g);
        links.sort_by(|a, b| m.size(b.get(m)).total_cmp(&m.size(a.get(m))));
        links
    }

    /// Gene `g`'s links, nearest first.
    #[must_use]
    pub fn links(&self, g: usize) -> Vec<Link> {
        self.by_gene[g].clone().map(|r| self.link(r)).collect()
    }

    fn link(&self, r: usize) -> Link {
        let p = self.link_peak[r] as usize;
        Link {
            peak: self.peaks[p].clone(),
            place: self.place[p].clone(),
            distance: self.distance[r],
            score: self.score[r],
            gate: self.gate[r],
            corr: self.corr[r],
            abc: self.abc[r],
            methods: self.methods.iter().map(|m| m.values[r]).collect(),
        }
    }

    /// The linked gene next to `g` along its chromosome by TSS, `step` of
    /// them on (back when negative); genes without links are stepped over.
    #[must_use]
    pub fn neighbour(&self, g: usize, step: isize) -> Option<usize> {
        let tss = self.tss[g].as_ref()?;
        let along = &self.by_chr.get(chr_stripped(&tss.chr))?.genes;
        // The gene among the chromosome's, by TSS (those at the same TSS
        // by name), then the linked ones from there.
        let from = along.partition_point(|&i| self.placed[i].1.tss < tss.tss);
        let at = from
            + along[from..]
                .iter()
                .position(|&i| self.placed[i].0 == self.genes[g])?;
        let linked = |&i: &usize| {
            self.gene_of
                .get(&self.placed[i].0)
                .copied()
                .filter(|&o| o != g && !self.by_gene[o].is_empty())
        };
        let n = step.unsigned_abs().checked_sub(1)?;
        if step > 0 {
            along[at + 1..].iter().filter_map(linked).nth(n)
        } else {
            along[..at].iter().rev().filter_map(linked).nth(n)
        }
    }

    /// Gene `g`'s links in one number. By a method, a z counts by its size,
    /// and a link counts only past the gene's floor too.
    #[must_use]
    pub fn summary(&self, g: usize, m: Measure, how: Summary) -> f32 {
        let column = self.column(m);
        let values = self.by_gene[g]
            .clone()
            .map(|r| m.size(column[r]))
            .filter(|&v| v > f32::NEG_INFINITY);
        match how {
            Summary::Best => values.fold(f32::NAN, f32::max),
            Summary::Count(cut) => {
                let floor = self.floor(g, m);
                values.filter(|&v| v >= cut.max(floor)).count() as f32
            }
            Summary::Effect(_) => self.lead_effect(g, m).map_or(f32::NAN, |e| e.0),
        }
    }

    /// The least |value| of `m` gene `g`'s links are drawn or counted at:
    /// a method's floor ([`methods::Method::floor`]), none for the
    /// embedding's measures.
    fn floor(&self, g: usize, m: Measure) -> f32 {
        match m {
            Measure::Method(i) => self.methods[usize::from(i)].floor(self.by_gene[g].clone()),
            _ => f32::NEG_INFINITY,
        }
    }

    /// What `m`'s links hold, for a method: a PIP, a z or a score.
    #[must_use]
    pub fn value(&self, m: Measure) -> Option<methods::Value> {
        match m {
            Measure::Method(i) => Some(self.methods[usize::from(i)].value),
            _ => None,
        }
    }

    /// Whether `m` estimates an effect size for each link, so the
    /// genome-wide view can show [`Summary::Effect`]: natto and ols.
    #[must_use]
    pub fn has_effect(&self, m: Measure) -> bool {
        self.effects(m).is_some()
    }

    fn effects(&self, m: Measure) -> Option<&methods::Effects> {
        match m {
            Measure::Method(i) => self.methods[usize::from(i)].effect.as_ref(),
            _ => None,
        }
    }

    /// Gene `g`'s lead link by `m`, its highest PIP or |z| among those with
    /// an effect: the effect size, its standard error and the link's value
    /// by its size.
    fn lead_effect(&self, g: usize, m: Measure) -> Option<(f32, f32, f32)> {
        let effects = self.effects(m)?;
        let column = self.column(m);
        let r = self.by_gene[g]
            .clone()
            .filter(|&r| effects.effect[r].is_finite())
            .max_by(|&a, &b| m.size(column[a]).total_cmp(&m.size(column[b])))?;
        Some((effects.effect[r], effects.se[r], m.size(column[r])))
    }

    /// Every gene's [`Run::summary`] and, by [`Summary::Effect`], whether
    /// its lead link is a call (its standard error then), worked out once
    /// for the measure and summary last asked.
    fn summaries(&self, m: Measure, how: Summary) -> Arc<Summaries> {
        let mut held = self.summaries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((hm, hh, v)) = &*held {
            if *hm == m && *hh == how {
                return Arc::clone(v);
            }
        }
        let (value, call_se) = (0..self.genes.len())
            .map(|g| match how {
                Summary::Effect(cut) => match self.lead_effect(g, m) {
                    Some((effect, se, v)) => {
                        let call = v >= cut.max(self.floor(g, m)) && se.is_finite();
                        (effect, call.then_some(se))
                    }
                    None => (f32::NAN, None),
                },
                _ => (self.summary(g, m, how), None),
            })
            .unzip();
        let v = Arc::new(Summaries { value, call_se });
        *held = Some((m, how, Arc::clone(&v)));
        v
    }

    /// Candidates gene `g` has.
    #[must_use]
    pub fn n_candidates(&self, g: usize) -> usize {
        self.by_gene[g].len()
    }

    /// Each link's `m`, in row order.
    fn column(&self, m: Measure) -> &[f32] {
        match m {
            Measure::Score => &self.score,
            Measure::Gate => &self.gate,
            Measure::Corr => &self.corr,
            Measure::Abc => &self.abc,
            Measure::Method(i) => &self.methods[usize::from(i)].values,
        }
    }

    /// Genes ordered by their summary, the highest first, undefined last;
    /// by [`Summary::Effect`], the calls first, then the rest, each by the
    /// size of its effect.
    #[must_use]
    pub fn ranked(&self, m: Measure, how: Summary) -> Vec<(usize, f32)> {
        let s = self.summaries(m, how);
        let mut v: Vec<(usize, f32)> = s.value.iter().copied().enumerate().collect();
        let key = |x: f32| {
            let x = if how.is_effect() { x.abs() } else { x };
            if x.is_nan() {
                f32::NEG_INFINITY
            } else {
                x
            }
        };
        v.sort_by(|a, b| {
            let call = |g: usize| s.call_se[g].is_some();
            call(b.0)
                .cmp(&call(a.0))
                .then(key(b.1).total_cmp(&key(a.1)))
        });
        v
    }

    /// The genome end to end, each linked gene with a place on it by its
    /// links in one number.
    #[must_use]
    pub fn genome(&self, m: Measure, how: Summary) -> Genome {
        let s = self.summaries(m, how);
        let points: Vec<(usize, u64, f32)> = (0..self.genes.len())
            .filter_map(|g| {
                let t = self.tss[g].as_ref()?;
                Some((g, self.offset[&*t.chr] + t.tss.max(0) as u64, s.value[g]))
            })
            .filter(|&(_, _, v)| v.is_finite())
            .collect();
        let calls = points
            .iter()
            .filter_map(|&(g, _, _)| Some((g, s.call_se[g]?)))
            .collect();
        Genome {
            chroms: self.chroms.clone(),
            points,
            measure: m,
            measure_name: self.measure_name(m),
            summary: how,
            value: self.value(m),
            calls,
            bar_se: BAR_SE,
        }
    }

    /// The run in a few numbers, for `view_open` and the screen's head.
    #[must_use]
    pub fn describe(&self) -> serde_json::Value {
        let placed = self.tss.iter().filter(|t| t.is_some()).count();
        let inferred = self.tss.iter().flatten().filter(|t| t.inferred).count();
        let mut chrs: Vec<&str> = self.tss.iter().flatten().map(|t| &*t.chr).collect();
        chrs.sort_by_key(|c| chrom_order(c));
        chrs.dedup();
        serde_json::json!({
            "run": self.prefix,
            "genes": self.genes.len(),
            "pairs": self.n_pairs(),
            "peaks_placed": self.place.iter().flatten().count(),
            "genes_placed": placed,
            "tss_inferred": inferred,
            "chromosomes": chrs,
            "cells": self.n_cells,
            "groups": self.cluster_names,
            "peak_rates": self.has_rates(),
            "group_cells": self.cluster_sizes,
            "measures": self.measures().into_iter().map(|m| self.measure_name(m)).collect::<Vec<_>>(),
            "methods": self.methods.iter().map(|m| serde_json::json!({
                "name": m.name,
                "value": m.value.name(),
                "run": m.from,
            })).collect::<Vec<_>>(),
            "embedding": self.has_embedding,
        })
    }
}
