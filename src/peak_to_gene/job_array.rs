//! A peak-to-gene run split into the tasks of a job array, and joined.
//!
//! `--job K/N` takes the `K`th of `N` shares of the run's genes
//! ([`Job::share`]): consecutive along the genome, about as many cis pairs
//! in each. Every job reads the same cells and the same confounders from the
//! same seed and waits for no other, so a gene's rows are those of the whole
//! run. Each writes its own tables and record at `{out}.job{K}of{N}`, the
//! record last: a job without one has not finished, and one run again loses
//! its old one as it starts ([`begin`]).
//!
//! `peak-to-gene join` ([`run_join`]) puts the tables of every job together
//! at `{out}`, in the jobs' order, which is the whole run's. It refuses a
//! split with a job unfinished, and jobs split or set differently.

use super::method_files::Method;
use super::natto::causal_links;
use super::pair_scores::links_table;
use crate::paired_inputs::PairedInputArgs;
use crate::prelude::*;
use crate::run_record::{folder, read_json, run_record, write_json, RUN_JSON};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One of the `of` jobs a run is split into, from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Job {
    task: usize,
    of: usize,
}

impl std::str::FromStr for Job {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let parsed = s
            .split_once('/')
            .and_then(|(k, n)| Some((k.trim().parse().ok()?, n.trim().parse().ok()?)));
        match parsed {
            Some((task, of)) if (1..=of).contains(&task) => Ok(Self { task, of }),
            _ => Err("not K/N, job K of N, K from 1 to N (as 3/50)".into()),
        }
    }
}

impl std::fmt::Display for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}/{}", self.task, self.of)
    }
}

impl Job {
    /// Whether it is the first, which writes what the jobs would share.
    #[must_use]
    pub fn is_first(self) -> bool {
        self.task == 1
    }

    /// The output prefix of its own tables, for jobs given `out`.
    #[must_use]
    pub fn prefix(self, out: &str) -> String {
        format!("{out}.job{}of{}", self.task, self.of)
    }

    /// The job whose own output prefix is `prefix`, and the `out` it was
    /// given.
    fn at(prefix: &str) -> Option<(Self, &str)> {
        let (out, job) = prefix.rsplit_once(".job")?;
        Some((job.replacen("of", "/", 1).parse().ok()?, out))
    }

    /// Its genes among those whose costs (1 or more) are `cost`:
    /// consecutive, each gene in one job alone, the one its middle falls in
    /// when the total cost is cut in even parts.
    #[must_use]
    pub fn share(self, cost: &[usize]) -> std::ops::Range<usize> {
        let total: usize = cost.iter().sum();
        let mut before = 0;
        // rising along the genes
        let tasks: Vec<usize> = cost
            .iter()
            .map(|&c| {
                before += c;
                (2 * before - c) * self.of / (2 * total) + 1
            })
            .collect();
        tasks.partition_point(|&t| t < self.task)..tasks.partition_point(|&t| t <= self.task)
    }
}

/// `tasks` as Slurm's `--array` takes them: `1,3-5`.
fn as_array(tasks: &[usize]) -> String {
    tasks
        .chunk_by(|a, b| a + 1 == *b)
        .map(|run| match run {
            [one] => one.to_string(),
            [first, .., last] => format!("{first}-{last}"),
            [] => unreachable!("a chunk has an element"),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// join's flags.
#[derive(Args, Debug)]
pub struct JoinArgs {
    #[arg(
        long,
        short,
        help = "The jobs' output prefix: the -o each was given, where the joined tables go"
    )]
    pub out: Box<str>,

    #[arg(
        long,
        value_parser = clap::builder::PossibleValuesParser::new(Method::names()),
        help = "Join this method's jobs alone [default: every method with jobs at out]"
    )]
    pub method: Option<String>,
}

/// The finished jobs of one method's run.
struct Split {
    method: Method,
    out: Box<str>,
    /// All of them, in order.
    jobs: Vec<Job>,
    /// The record each wrote, which is the whole run's.
    record: Value,
}

/// What the record `b` says otherwise than `a`: the data read (`inputs`),
/// the version of `chickpea`, or the flags.
fn differing(a: &Value, b: &Value) -> Vec<String> {
    let (flags, others) = (
        PairedInputArgs::without_files(&a["flags"]),
        PairedInputArgs::without_files(&b["flags"]),
    );
    let flags = flags.as_object().into_iter().flatten();
    let flags = flags.filter(|(k, v)| others[k.as_str()] != **v);
    ["inputs", "chickpea"]
        .into_iter()
        .filter(|k| a[k] != b[k])
        .chain(flags.map(|(k, _)| k.as_str()))
        .map(String::from)
        .collect()
}

/// Shell patterns of the files that the jobs of `method` at `out`, split
/// into `of`, wrote, and no other method's.
fn patterns(method: Method, out: &str, of: usize) -> String {
    let jobs = format!("{out}.job*of{of}");
    let record = method.record_prefix(&jobs);
    match method {
        Method::Natto => format!("{record}*"),
        Method::Scored(m) => format!("{} {}", links_table(m, &jobs), run_record(&record)),
    }
}

impl Split {
    /// The split of `method` at `out` whose jobs are `jobs`: an error unless
    /// all of one split have finished, with the same data and flags.
    fn new(method: Method, out: &str, jobs: &Jobs) -> anyhow::Result<Self> {
        let name = method.name();
        let sizes: BTreeSet<usize> = jobs.keys().map(|j| j.of).collect();
        let sizes: Vec<usize> = sizes.into_iter().collect();
        let [of] = sizes[..] else {
            let files: Vec<String> = sizes
                .iter()
                .map(|&of| format!("of {of}: {}", patterns(method, out, of)))
                .collect();
            let sizes: Vec<String> = sizes.iter().map(usize::to_string).collect();
            anyhow::bail!(
                "{name} at {out} has jobs of runs split differently, into {}: every job takes \
                 the same N in --job K/N, also one run again; remove the files of the others \
                 ({})",
                sizes.join(" and "),
                files.join("; ")
            );
        };
        let missing: Vec<usize> = (1..=of)
            .filter(|&task| jobs.get(&Job { task, of }) != Some(&true))
            .collect();
        anyhow::ensure!(
            missing.is_empty(),
            "{name} at {out}: {} of {of} jobs have not finished; run them again \
             (Slurm: --array={}), then join",
            missing.len(),
            as_array(&missing)
        );
        let jobs: Vec<Job> = jobs.keys().copied().collect();
        let record_of = |j: Job| read_json(&run_record(&method.record_prefix(&j.prefix(out))));
        let mut records = jobs
            .iter()
            .map(|&j| record_of(j))
            .collect::<anyhow::Result<Vec<Value>>>()?;
        for (j, its) in jobs.iter().zip(&records) {
            anyhow::ensure!(
                its["inputs"].is_string(),
                "{name} at {out}: the record of job {} does not say what data it read, as \
                 another version of chickpea leaves it; run the jobs again with this one",
                j.task
            );
            let other = differing(&records[0], its);
            anyhow::ensure!(
                other.is_empty(),
                "{name} at {out}: job {} ran with other settings than job 1 ({}); run it \
                 again with the same",
                j.task,
                other.join(", ")
            );
        }
        Ok(Self {
            method,
            out: out.into(),
            jobs,
            record: records.swap_remove(0),
        })
    }

    /// The tables each job wrote, and the whole run writes, at `prefix`.
    fn tables(&self, prefix: &str) -> Vec<String> {
        match self.method {
            Method::Natto => {
                causal_links::tables(prefix, self.record["flags"]["write_rounds"] == true)
            }
            Method::Scored(m) => vec![links_table(m, prefix)],
        }
    }

    /// Where the whole run's record goes.
    fn record_file(&self) -> String {
        run_record(&self.method.record_prefix(&self.out))
    }

    /// Write the whole run's tables and record: nothing, and what was there
    /// kept, unless every table can be.
    fn join(&self) -> anyhow::Result<()> {
        let of_jobs: Vec<Vec<String>> = self
            .jobs
            .iter()
            .map(|j| self.tables(&j.prefix(&self.out)))
            .collect();
        let tables = self.tables(&self.out);
        // whole under another name first
        let partial = |to: &str| format!("{to}.partial");
        let copied = tables.par_iter().enumerate().try_for_each(|(t, to)| {
            let rows = concatenate(of_jobs.iter().map(|tables| &*tables[t]), &partial(to))?;
            info!("{to}: {rows} rows of {} jobs", self.jobs.len());
            anyhow::Ok(())
        });
        if let Err(e) = copied {
            for to in &tables {
                remove(&partial(to))?;
            }
            return Err(e);
        }
        let record = self.record_file();
        remove(&record)?;
        for to in &tables {
            std::fs::rename(partial(to), to).map_err(|e| anyhow::anyhow!("writing {to}: {e}"))?;
        }
        write_json(&record, &self.record)
    }
}

/// Start the job `job`, if the run is one, whose record is `record`: one run
/// again has not finished until it writes it anew, so a join does not take
/// its old tables should it die.
pub fn begin(job: Option<Job>, record: &str) -> anyhow::Result<()> {
    match job {
        Some(_) => remove(record),
        None => Ok(()),
    }
}

/// Remove `file`, if there.
fn remove(file: &str) -> anyhow::Result<()> {
    match std::fs::remove_file(file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(anyhow::anyhow!("removing {file}: {e}"))
        }
        _ => Ok(()),
    }
}

/// The rows of the tables `parts`, one after the other, as the table `to`.
/// The number of rows.
fn concatenate<'a>(parts: impl Iterator<Item = &'a str>, to: &str) -> anyhow::Result<i64> {
    let (mut made, mut rows) = (None, 0);
    for part in parts {
        rows += append(part, to, &mut made).map_err(|e| anyhow::anyhow!("{part}: {e:#}"))?;
    }
    if let Some(made) = made {
        made.close()?;
    }
    Ok(rows)
}

/// Append the table `part` to the table `made`, created at `to` for the
/// first: its row groups as they are, so every value and type is kept. The
/// number of rows.
fn append(
    part: &str,
    to: &str,
    made: &mut Option<SerializedFileWriter<File>>,
) -> anyhow::Result<i64> {
    let file = File::open(part)?;
    let metadata = ParquetMetaDataReader::new().parse_and_finish(&file)?;
    let schema = metadata.file_metadata().schema_descr();
    let made = match made {
        Some(made) => made,
        None => made.insert(SerializedFileWriter::new(
            File::create(to)?,
            schema.root_schema_ptr(),
            Arc::new(WriterProperties::new()),
        )?),
    };
    anyhow::ensure!(
        made.schema_descr().root_schema() == schema.root_schema(),
        "its columns are not the first job's: run by another version of chickpea?"
    );
    for group in metadata.row_groups() {
        let mut to = made.next_row_group()?;
        for column in group.columns() {
            let copied = ColumnCloseResult {
                bytes_written: column.compressed_size() as u64,
                rows_written: group.num_rows() as u64,
                metadata: column.clone(),
                bloom_filter: None,
                column_index: None,
                offset_index: None,
            };
            to.append_column(&file, copied)?;
        }
        to.close()?;
    }
    Ok(metadata.file_metadata().num_rows())
}

/// Jobs, each with whether its record is there.
type Jobs = BTreeMap<Job, bool>;

/// The jobs at `out`, by method.
fn jobs_at(out: &str) -> anyhow::Result<BTreeMap<Method, Jobs>> {
    // the folder of a file there: `results/` is itself one
    let record = run_record(out);
    let base = out.rsplit('/').next().unwrap_or(out);
    let mut found: BTreeMap<Method, Jobs> = BTreeMap::new();
    let Ok(files) = std::fs::read_dir(folder(&record)) else {
        return Ok(found);
    };
    for file in files {
        let name = file?.file_name();
        let name = name.to_string_lossy();
        let Some((method, prefix)) = Method::of_file(&name) else {
            continue;
        };
        if let Some((job, _)) = Job::at(prefix).filter(|(_, out)| base == *out) {
            let recorded = found.entry(method).or_default().entry(job).or_default();
            *recorded |= name.ends_with(&format!(".{RUN_JSON}"));
        }
    }
    Ok(found)
}

/// What to do about `missing`, a run's output prefix or one of its files,
/// when the jobs of that run are there: join them.
#[must_use]
pub fn unjoined(missing: &str) -> Option<String> {
    let (method, out) = match Method::of_file(missing) {
        Some((m, out)) => (Some(m), out),
        None => (None, missing),
    };
    let jobs = jobs_at(out).ok()?;
    jobs.keys()
        .any(|m| method.is_none_or(|want| want == *m))
        .then(|| {
            format!("{out} has the jobs of a split run: chickpea peak-to-gene join -o {out} first")
        })
}

/// Refuse to read the links table `table` of a run whose jobs are not
/// joined, saying so.
pub fn ensure_joined(table: &str) -> anyhow::Result<()> {
    if Path::new(table).exists() {
        return Ok(());
    }
    unjoined(table).map_or(Ok(()), |why| Err(anyhow::anyhow!(why)))
}

/// Whether `file` is one of a job's own, its tables and its record.
#[must_use]
pub fn is_job_file(file: &Path) -> bool {
    Method::of_file(&file.to_string_lossy()).is_some_and(|(_, prefix)| Job::at(prefix).is_some())
}

/// Whether `file` is the record of a job: of the files a job writes, the one
/// that says it has finished.
#[must_use]
pub fn is_job_record(file: &Path) -> bool {
    file.to_string_lossy().ends_with(RUN_JSON) && is_job_file(file)
}

impl JoinArgs {
    /// The splits to join, each checked whole.
    fn splits(&self) -> anyhow::Result<Vec<Split>> {
        let out = &*self.out;
        let method = self.method.as_deref().and_then(Method::named);
        let splits: Vec<Split> = jobs_at(out)?
            .iter()
            .filter(|(m, _)| method.is_none_or(|want| want == **m))
            .map(|(m, jobs)| Split::new(*m, out, jobs))
            .collect::<anyhow::Result<_>>()?;
        anyhow::ensure!(
            !splits.is_empty(),
            "no job{} at {out}: give the -o the jobs were given (their files are \
             {out}.job{{K}}of{{N}}.*)",
            method.map_or_else(String::new, |m| format!(" of {}", m.name())),
        );
        Ok(splits)
    }

    /// The files the join writes: the whole runs' tables and records.
    pub fn outputs(&self) -> anyhow::Result<Vec<PathBuf>> {
        let files = |s: &Split| [s.tables(&s.out), vec![s.record_file()]].concat();
        let splits = self.splits()?;
        Ok(splits.iter().flat_map(files).map(Into::into).collect())
    }
}

/// Join the jobs at `args.out`.
pub fn run_join(args: &JoinArgs) -> anyhow::Result<()> {
    for split in args.splits()? {
        split.join()?;
        info!(
            "Joined {} jobs of {} → {}; their own files can go: {}",
            split.jobs.len(),
            split.method.name(),
            args.out,
            patterns(split.method, &split.out, split.jobs.len())
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(s: &str) -> Job {
        s.parse().unwrap()
    }

    #[test]
    fn a_job_is_k_of_n_from_1() {
        assert_eq!(job("3/50"), Job { task: 3, of: 50 });
        for not in ["0/3", "4/3", "3", "a/b", "1/0", "1/-2", ""] {
            assert!(not.parse::<Job>().is_err(), "{not}");
        }
    }

    #[test]
    fn the_shares_hold_each_gene_once_in_order_and_evenly() {
        let cost: Vec<usize> = (0..500).map(|i| 1 + (i * 7919) % 90).collect();
        let total: usize = cost.iter().sum();
        for of in [1, 2, 7, 50, 499, 500, 700] {
            let mut next = 0;
            for task in 1..=of {
                let r = Job { task, of }.share(&cost);
                assert_eq!(r.start, next, "{task}/{of}");
                next = r.end;
                let held: usize = cost[r].iter().sum();
                let even = total as f64 / of as f64;
                assert!(
                    (held as f64 - even).abs() <= 90.0,
                    "{task}/{of} holds {held}, not {even:.0}"
                );
            }
            assert_eq!(next, cost.len(), "{of} jobs");
        }
        assert_eq!(job("1/3").share(&[]), 0..0);
    }

    #[test]
    fn a_jobs_files_name_it() {
        let prefix = job("3/22").prefix("out/run.v2");
        assert_eq!(prefix, "out/run.v2.job3of22");
        assert_eq!(Job::at(&prefix), Some((job("3/22"), "out/run.v2")));
        for other in ["run.v2", "run.v2.job3", "run.job3of22.x"] {
            assert_eq!(Job::at(other), None, "{other}");
        }
        assert!(is_job_record(Path::new("out/r.job3of22.causal.run.json")));
        for other in ["out/r.causal.run.json", "out/r.job3of22.corr_links.parquet"] {
            assert!(!is_job_record(Path::new(other)), "{other}");
        }
    }

    #[test]
    fn tasks_are_named_as_an_array() {
        assert_eq!(as_array(&[1, 3, 4, 5, 9]), "1,3-5,9");
        assert_eq!(as_array(&[4]), "4");
    }
}
