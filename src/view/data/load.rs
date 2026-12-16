//! Opening a run: its links, places, TSSs, accessibility and groups.

use super::*;
use crate::embed_peak_to_gene::link_tables::is_run;
use crate::peak_to_gene::job_array::unjoined;
use genomic_data::coordinates::parse_interval;

/// The pairs of every run opened, each once, in the order first met: by
/// their gene's and peak's ids, each name kept once.
#[derive(Default)]
struct Pairs {
    gene: Vec<u32>,
    peak: Vec<u32>,
    distance: Vec<f64>,
    index: FxHashMap<(u32, u32), usize>,
    genes: Vec<Box<str>>,
    gene_id: FxHashMap<Box<str>, u32>,
    peaks: Vec<Box<str>>,
    peak_id: FxHashMap<Box<str>, u32>,
}

/// `name`'s id among `names`, added when new.
fn intern_name(names: &mut Vec<Box<str>>, ids: &mut FxHashMap<Box<str>, u32>, name: &str) -> u32 {
    if let Some(&i) = ids.get(name) {
        return i;
    }
    let i = names.len() as u32;
    names.push(name.into());
    ids.insert(name.into(), i);
    i
}

impl Pairs {
    /// The pair's index, added when new.
    fn at(&mut self, gene: &str, peak: &str, distance: f64) -> usize {
        let g = intern_name(&mut self.genes, &mut self.gene_id, gene);
        let p = intern_name(&mut self.peaks, &mut self.peak_id, peak);
        let n = self.gene.len();
        *self.index.entry((g, p)).or_insert_with(|| {
            self.gene.push(g);
            self.peak.push(p);
            self.distance.push(distance);
            n
        })
    }
}

impl Run {
    /// Open the runs at `paths` (each an out prefix, or one of a run's
    /// tables): at most one embed-peak-to-gene run, and any peak-to-gene
    /// runs, their links merged by gene and peak.
    pub fn open(paths: &[String]) -> anyhow::Result<Self> {
        anyhow::ensure!(!paths.is_empty(), "give a run: chickpea view <out>");
        let mut embedding: Option<(String, String, LinkColumns)> = None;
        let mut found = Vec::new();
        for path in paths {
            let methods: Vec<methods::Found> = methods::find(path)?
                .into_iter()
                .filter(|f| {
                    !found
                        .iter()
                        .any(|o: &methods::Found| o.method == f.method && o.from == f.from)
                })
                .collect();
            let prefix = prefix_of(path);
            if is_run(&prefix) {
                anyhow::ensure!(
                    embedding.is_none(),
                    "{path}: a second embed-peak-to-gene run; view shows one, with any \
                     peak-to-gene runs beside it"
                );
                let trained = trained_run(&prefix)?;
                let links = read_links(&table(&trained, LINKS))?;
                embedding = Some((prefix, trained, links));
            } else {
                if methods.is_empty() {
                    let no_run = || {
                        format!(
                            "{path}: no run there; give the out of an embed-peak-to-gene or a \
                             peak-to-gene run"
                        )
                    };
                    anyhow::bail!(unjoined(path).unwrap_or_else(no_run));
                }
            }
            found.extend(methods);
        }
        let (prefix, trained) = embedding.as_ref().map_or_else(
            || {
                let p = found.first().map_or_else(String::new, |f| f.from.clone());
                (p.clone(), p)
            },
            |(p, t, _)| (p.clone(), t.clone()),
        );
        let has_embedding = embedding.is_some();
        let mut pairs = Pairs::default();
        let (mut abc, mut gate, mut corr, mut score) = Default::default();
        // A run that took causal links (`--links`) has their PIPs, on its
        // own rows: natto's row, unless natto's own run is open.
        let mut embedded_pip = None;
        if let Some((from, _, mut l)) = embedding {
            for i in 0..l.gene.len() {
                pairs.at(&l.gene[i], &l.peak[i], l.distance[i]);
            }
            if !found.iter().any(|f| f.method == "natto") {
                embedded_pip = l.pip.take().map(|pip| methods::Found {
                    method: "natto",
                    value: methods::Value::Pip,
                    from,
                    gene: Vec::new(),
                    peak: Vec::new(),
                    distance: Vec::new(),
                    values: pip,
                    effect: None,
                });
            }
            (abc, gate, corr, score) = (l.abc, l.gate, l.corr, l.score);
        }
        let mut at: Vec<Vec<u32>> = found
            .iter()
            .map(|f| {
                (0..f.gene.len())
                    .map(|i| pairs.at(&f.gene[i], &f.peak[i], f.distance[i]) as u32)
                    .collect()
            })
            .collect();
        if let Some(pip) = embedded_pip {
            at.push((0..pip.values.len() as u32).collect());
            found.push(pip);
        }
        // Pairs only a method scored: no weight in the embedding's rows.
        let n = pairs.gene.len();
        abc.resize(n, 0.0);
        gate.resize(n, 0.0);
        corr.resize(n, f64::NAN);
        score.resize(n, f64::NAN);
        let Pairs {
            gene,
            peak,
            distance,
            genes,
            peaks,
            ..
        } = pairs;

        // Genes by name; a run writes each gene's links together, but any
        // order is taken.
        let mut sorted: Vec<u32> = (0..genes.len() as u32).collect();
        sorted.sort_unstable_by(|&a, &b| genes[a as usize].cmp(&genes[b as usize]));
        let mut rank = vec![0usize; genes.len()];
        for (r, &g) in sorted.iter().enumerate() {
            rank[g as usize] = r;
        }
        let id: Vec<usize> = gene.iter().map(|&g| rank[g as usize]).collect();
        let genes: Vec<Box<str>> = sorted.iter().map(|&g| genes[g as usize].clone()).collect();
        let gene_of = data_beans::sparse_io::build_name2index_map(&genes);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| {
            id[i]
                .cmp(&id[j])
                .then(distance[i].total_cmp(&distance[j]))
                .then(i.cmp(&j))
        });
        let mut by_gene: Vec<Range<usize>> = vec![0..0; genes.len()];
        let mut row_of_pair = vec![0usize; n];
        for (r, &i) in order.iter().enumerate() {
            row_of_pair[i] = r;
            let b = &mut by_gene[id[i]];
            if r == 0 || id[order[r - 1]] != id[i] {
                b.start = r;
            }
            b.end = r + 1;
        }
        let take = |v: &[f64]| order.iter().map(|&i| v[i] as f32).collect::<Vec<_>>();
        let names = methods::names(&found, has_embedding);
        let methods = found
            .into_iter()
            .zip(at)
            .zip(names)
            .map(|((f, at), name)| {
                let in_rows = |v: &[f64]| {
                    let mut rows = vec![f32::NAN; n];
                    for (&i, &x) in at.iter().zip(v) {
                        rows[row_of_pair[i as usize]] = x as f32;
                    }
                    rows
                };
                methods::Method {
                    name,
                    value: f.value,
                    from: f.from,
                    values: in_rows(&f.values),
                    effect: f.effect.as_ref().map(|(e, se)| methods::Effects {
                        effect: in_rows(e),
                        se: in_rows(se),
                    }),
                }
            })
            .collect();

        let mut run = Run {
            sources: paths.to_vec(),
            prefix,
            trained,
            tss: vec![None; genes.len()],
            genes,
            by_gene,
            gene_of,
            link_peak: Vec::with_capacity(n),
            distance: order.iter().map(|&i| distance[i] as i64).collect(),
            score: take(&score),
            gate: take(&gate),
            corr: take(&corr),
            abc: take(&abc),
            methods,
            has_embedding,
            peaks: Vec::new(),
            peak_of: FxHashMap::default(),
            place: Vec::new(),
            cluster_sizes: Vec::new(),
            cluster_names: Vec::new(),
            n_cells: 0,
            placed: Vec::new(),
            by_chr: FxHashMap::default(),
            chroms: Vec::new(),
            offset: FxHashMap::default(),
            rates: None,
            summaries: Mutex::new(None),
            gene_index: std::sync::OnceLock::new(),
        };
        run.link_peak = order
            .iter()
            .map(|&i| run.intern(&peaks[peak[i] as usize]))
            .collect();
        // Peaks placed (by the table, then by name) before any TSS is
        // inferred from them.
        if has_embedding {
            run.read_places()?;
        }
        run.place_by_name();
        if has_embedding {
            run.read_tss()?;
            run.read_clusters()?;
            run.read_rates()?;
        } else {
            run.infer_tss();
        }
        run.index_chroms();
        Ok(run)
    }

    /// Peaks with no place in the run's `peaks` table (or none read):
    /// placed by their names (`chr1:100-600`) where those give one.
    fn place_by_name(&mut self) {
        for (name, place) in self.peaks.iter().zip(&mut self.place) {
            if place.is_none() {
                *place = parse_interval(name).map(|c| Place {
                    chr: c.chr,
                    start: c.start,
                    end: c.end,
                });
            }
        }
    }

    /// Peak `name`'s index in [`Run::peaks`], adding it when new.
    fn intern(&mut self, name: &str) -> u32 {
        if let Some(&p) = self.peak_of.get(name) {
            return p;
        }
        let p = self.peaks.len() as u32;
        self.peaks.push(name.into());
        self.peak_of.insert(name.into(), p);
        self.place.push(None);
        p
    }

    fn read_places(&mut self) -> anyhow::Result<()> {
        let path = table(&self.trained, PEAKS);
        if !Path::new(&path).exists() {
            return Ok(());
        }
        let (s, n) = read_table_columns(&path, &["peak", "chromosome"], &["start", "end"])?;
        let ([peak, chr], [start, end]) = (&s[..], &n[..]) else {
            unreachable!("the columns asked for")
        };
        for i in 0..peak.len() {
            let p = self.intern(&peak[i]) as usize;
            if start[i] >= 0.0 {
                self.place[p] = Some(Place {
                    chr: chr[i].clone(),
                    start: start[i] as i64,
                    end: end[i] as i64,
                });
            }
        }
        Ok(())
    }

    fn read_tss(&mut self) -> anyhow::Result<()> {
        let path = table(&self.trained, GENES);
        if Path::new(&path).exists() {
            let (s, n) = read_table_columns(&path, &["gene", "chromosome"], &["tss"])?;
            let ([gene, chr], [tss]) = (&s[..], &n[..]) else {
                unreachable!("the columns asked for")
            };
            for i in 0..gene.len() {
                let t = Tss {
                    chr: chr[i].clone(),
                    tss: tss[i] as i64,
                    inferred: false,
                };
                if let Some(&g) = self.gene_of.get(&gene[i]) {
                    self.tss[g] = Some(t.clone());
                }
                self.placed.push((gene[i].clone(), t));
            }
            return Ok(());
        }
        self.infer_tss();
        Ok(())
    }

    /// Each gene's TSS from its links, where no `genes` table gives it (an
    /// older run, or peak-to-gene runs alone): the TSS each peak allows
    /// (its midpoint ± its distance), the one most of them agree on.
    fn infer_tss(&mut self) {
        for g in 0..self.genes.len() {
            let mut votes: FxHashMap<(Box<str>, i64), usize> = FxHashMap::default();
            for r in self.by_gene[g].clone() {
                if let Some(p) = &self.place[self.link_peak[r] as usize] {
                    let d = self.distance[r];
                    for t in [p.mid() - d, p.mid() + d] {
                        *votes.entry((p.chr.clone(), t)).or_default() += 1;
                    }
                }
            }
            self.tss[g] = votes
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0 .1.cmp(&a.0 .1)))
                .map(|((chr, tss), _)| Tss {
                    chr,
                    tss,
                    inferred: true,
                });
            if let Some(t) = &self.tss[g] {
                self.placed.push((self.genes[g].clone(), t.clone()));
            }
        }
    }

    fn read_rates(&mut self) -> anyhow::Result<()> {
        let path = table(&self.prefix, PEAK_RATES);
        if !Path::new(&path).exists() {
            return Ok(());
        }
        let names: Vec<String> = (0..self.cluster_sizes.len())
            .map(|k| k.to_string())
            .collect();
        let mut numeric: Vec<&str> = vec!["all"];
        numeric.extend(names.iter().map(String::as_str));
        let (s, n) = read_table_columns(&path, &["peak"], &numeric)
            .with_context(|| format!("reading {path}"))?;
        let at: Vec<usize> = s[0].iter().map(|p| self.intern(p) as usize).collect();
        let by_peak = |v: &[f64]| {
            let mut out = vec![0f32; self.peaks.len()];
            for (&p, &x) in at.iter().zip(v) {
                out[p] = x as f32;
            }
            out
        };
        let mut rows = n.iter().map(|v| by_peak(v));
        let all = rows.next().expect("the all column");
        self.rates = Some(Rates {
            all,
            clusters: rows.collect(),
        });
        Ok(())
    }

    /// Each chromosome's peaks and genes in order, and the chromosomes end
    /// to end (each to its last gene or peak).
    fn index_chroms(&mut self) {
        let mut by_chr: FxHashMap<Box<str>, Chrom> = FxHashMap::default();
        for (p, place) in self.place.iter().enumerate() {
            if let Some(place) = place {
                let c = by_chr.entry(chr_stripped(&place.chr).into()).or_default();
                c.peaks.push(p as u32);
                c.widest = c.widest.max(place.end - place.start);
            }
        }
        for (i, (_, t)) in self.placed.iter().enumerate() {
            by_chr
                .entry(chr_stripped(&t.chr).into())
                .or_default()
                .genes
                .push(i);
        }
        for c in by_chr.values_mut() {
            c.peaks
                .sort_by_key(|&p| self.place[p as usize].as_ref().map_or(0, |q| q.start));
            c.genes.sort_by_key(|&i| self.placed[i].1.tss);
        }
        self.by_chr = by_chr;

        let mut len: FxHashMap<&str, u64> = FxHashMap::default();
        for t in self.tss.iter().flatten() {
            let e = len.entry(&t.chr).or_default();
            *e = (*e).max(t.tss.max(0) as u64);
        }
        for p in self.place.iter().flatten() {
            if let Some(e) = len.get_mut(&*p.chr) {
                *e = (*e).max(p.end.max(0) as u64);
            }
        }
        let mut names: Vec<&str> = len.keys().copied().collect();
        names.sort_by_key(|c| chrom_order(c));
        let mut at = 0u64;
        for c in names {
            self.offset.insert(c.into(), at);
            let l = len[c].max(1);
            self.chroms.push((chr_stripped(c).into(), at, l));
            at += l;
        }
    }

    /// The groups, from `groups` (named) or, for runs before it,
    /// `cell_clusters` (numbered); a cell in no group (`-1`) counts only
    /// among all the cells.
    fn read_clusters(&mut self) -> anyhow::Result<()> {
        let path = table(&self.prefix, CELL_CLUSTERS);
        if !Path::new(&path).exists() {
            return Ok(());
        }
        let (_, n) = read_table_columns(&path, &[], &["cluster"])?;
        self.n_cells = n[0].len();
        let groups = table(&self.prefix, GROUPS);
        if Path::new(&groups).exists() {
            let (s, n) = read_table_columns(&groups, &["group"], &["cluster", "cells"])
                .with_context(|| format!("reading {groups}"))?;
            let mut rows: Vec<(usize, String, usize)> = (0..s[0].len())
                .map(|i| (n[0][i] as usize, s[0][i].to_string(), n[1][i] as usize))
                .collect();
            rows.sort_by_key(|r| r.0);
            self.cluster_names = rows.iter().map(|r| r.1.clone()).collect();
            self.cluster_sizes = rows.iter().map(|r| r.2).collect();
            return Ok(());
        }
        for &k in n[0].iter().filter(|&&k| k >= 0.0) {
            let k = k as usize;
            if k >= self.cluster_sizes.len() {
                self.cluster_sizes.resize(k + 1, 0);
            }
            self.cluster_sizes[k] += 1;
        }
        self.cluster_names = (0..self.cluster_sizes.len())
            .map(|k| format!("C{k}"))
            .collect();
        Ok(())
    }
}
