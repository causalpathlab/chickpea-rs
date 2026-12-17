//! A peak-to-gene run split into the tasks of a job array (`--job K/N`) and
//! joined: the run it would have been, whole.

use crate::common::{
    assert_ok, chickpea, embed_p2g_cmd_on, gene_names, p2g_cmd, p2g_cmd_at, tss,
    write_fixture_with_background, N_GENES,
};
use chickpea::run_record::read_json;
use legume_numeric::matrix::parquet::{
    peek_parquet_field_names, read_parquet_string_columns_by_name,
};
use std::path::Path;
use std::process::Output;

/// The fixture in `dir`, its peaks on two chromosomes (corr-bg needs both).
struct Data<'a> {
    dir: &'a Path,
    counts: (String, String),
}

impl<'a> Data<'a> {
    fn new(dir: &'a Path) -> Self {
        let counts = write_fixture_with_background(dir, 40);
        Self { dir, counts }
    }

    /// `chickpea peak-to-gene {method}` with output prefix `out`, then `extra`.
    fn run(&self, method: &str, out: &str, extra: &[&str]) -> Output {
        let mut cmd = p2g_cmd(self.dir, &self.counts, method, out);
        cmd.args(extra).output().unwrap()
    }
}

fn join(out: &str, extra: &[&str]) -> Output {
    chickpea()
        .args(["peak-to-gene", "join", "-o", out])
        .args(extra)
        .output()
        .unwrap()
}

fn refused(done: &Output) -> String {
    assert!(!done.status.success(), "not refused");
    String::from_utf8_lossy(&done.stderr).into_owned()
}

/// Every column of the table `file`, as text, in its own order.
fn columns(file: &str) -> Vec<(Box<str>, Vec<Box<str>>)> {
    let names = peek_parquet_field_names(file).unwrap();
    let wanted: Vec<&str> = names.iter().map(|n| &**n).collect();
    let cells = read_parquet_string_columns_by_name(file, &wanted).unwrap();
    names.into_iter().zip(cells).collect()
}

#[test]
fn jobs_joined_are_the_whole_run() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let (whole, split) = (dir.path().join("whole"), dir.path().join("split"));
    let (whole, split) = (whole.to_str().unwrap(), split.to_str().unwrap());
    let natto: &[&str] = &["--num-pcs", "2", "--write-rounds"];
    let causal: &[&str] = &[
        "causal_links",
        "causal_effects",
        "causal_break_points",
        "causal_genes",
        "causal_rounds",
    ];
    for (method, extra, tables, record) in [
        ("natto", natto, causal, "causal"),
        ("scarlink", &[], &["scarlink_links"], "scarlink"),
        ("snapatac", &[], &["snapatac_links"], "snapatac"),
        ("ols", &["--adjust"], &["ols_links"], "ols"),
        ("corr", &[], &["corr_links"], "corr"),
        (
            "corr-bg",
            &["--background-peaks", "10"],
            &["corr_bg_links"],
            "corr_bg",
        ),
        ("abc", &[], &["abc_links"], "abc"),
    ] {
        assert_ok(&data.run(method, whole, extra));
        for job in ["2/3", "1/3", "3/3"] {
            assert_ok(&data.run(method, split, &[extra, &["--job", job]].concat()));
        }
        assert_ok(&join(split, &["--method", method]));
        for table in tables {
            let (w, s) = (
                columns(&format!("{whole}.{table}.parquet")),
                columns(&format!("{split}.{table}.parquet")),
            );
            assert!(!w[0].1.is_empty(), "{table}: no rows to compare");
            assert_eq!(w, s, "{method}: {table}");
        }
        // and the record is a whole run's
        assert_eq!(
            read_json(&format!("{whole}.{record}.run.json")).unwrap(),
            read_json(&format!("{split}.{record}.run.json")).unwrap(),
            "{method}"
        );
    }
}

#[test]
fn more_jobs_than_genes_still_join() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let n = N_GENES + 2;
    for k in 1..=n {
        assert_ok(&data.run("corr", &out, &["--job", &format!("{k}/{n}")]));
    }
    // every method there, when none is named
    assert_ok(&join(&out, &[]));
    let genes = columns(&format!("{out}.corr_links.parquet"))
        .into_iter()
        .find(|(name, _)| &**name == "gene")
        .unwrap()
        .1;
    let genes: std::collections::BTreeSet<_> = genes.into_iter().collect();
    assert_eq!(genes.len(), N_GENES);
}

#[test]
fn an_unfinished_or_mixed_split_is_not_joined() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let corr = |job: &str, extra: &[&str]| {
        assert_ok(&data.run("corr", &out, &[&["--job", job], extra].concat()));
    };
    let err = refused(&join(&out, &[]));
    assert!(err.contains("no job"), "{err}");

    // the jobs not done are named as Slurm's --array takes them
    corr("2/5", &[]);
    let err = refused(&join(&out, &[]));
    assert!(err.contains("--array=1,3-5"), "{err}");
    // a job stopped while writing leaves its tables without a record
    for job in ["1/5", "3/5", "4/5", "5/5"] {
        corr(job, &[]);
    }
    let record = format!("{out}.job4of5.corr.run.json");
    std::fs::rename(&record, format!("{record}.aside")).unwrap();
    let err = refused(&join(&out, &[]));
    assert!(err.contains("--array=4"), "{err}");
    std::fs::rename(format!("{record}.aside"), &record).unwrap();
    assert_ok(&join(&out, &[]));

    // one job with other settings
    corr("3/5", &["--expression", "counts"]);
    let err = refused(&join(&out, &[]));
    assert!(err.contains("job 3") && err.contains("expression"), "{err}");
    corr("3/5", &[]);

    // one resubmitted as a smaller array, so split otherwise
    corr("1/2", &[]);
    let err = refused(&join(&out, &[]));
    assert!(err.contains("2 and 5"), "{err}");
}

#[test]
fn links_whose_jobs_are_not_joined_are_not_just_missing() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let embed = || {
        let links = ["--links", &out];
        let (mut cmd, _) = embed_p2g_cmd_on(dir.path(), data.counts.clone(), &links);
        refused(&cmd.output().unwrap())
    };
    // another method's jobs are not natto's, whose links these are
    assert_ok(&data.run("corr", &out, &["--job", "1/2"]));
    let err = embed();
    assert!(!err.contains("peak-to-gene join"), "{err}");
    assert_ok(&data.run("natto", &out, &["--num-pcs", "2", "--job", "1/2"]));
    let err = embed();
    assert!(err.contains("peak-to-gene join"), "{err}");
}

#[test]
fn a_job_run_again_is_unfinished_until_it_ends() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    for job in ["1/2", "2/2"] {
        assert_ok(&data.run("corr", &out, &["--job", job]));
        assert_ok(&data.run("natto", &out, &["--num-pcs", "2", "--job", job]));
    }
    assert_ok(&join(&out, &[]));
    // run again, job 2 dies before it writes: its old tables are not taken
    let (rna, aside) = (&data.counts.0, dir.path().join("aside"));
    std::fs::rename(rna, &aside).unwrap();
    for method in ["corr", "natto"] {
        refused(&data.run(method, &out, &["--job", "2/2"]));
        let err = refused(&join(&out, &["--method", method]));
        assert!(err.contains("--array=2"), "{method}: {err}");
    }
    std::fs::rename(&aside, rna).unwrap();
    // nor are those of another version
    assert_ok(&data.run("corr", &out, &["--job", "2/2"]));
    let record = format!("{out}.job2of2.corr.run.json");
    let good = read_json(&record).unwrap();
    let mut older = good.clone();
    older["chickpea"] = "0.0.1".into();
    std::fs::write(&record, older.to_string()).unwrap();
    let err = refused(&join(&out, &["--method", "corr"]));
    assert!(err.contains("job 2") && err.contains("chickpea"), "{err}");
    // nor one that does not say what it read
    let mut silent = good;
    silent.as_object_mut().unwrap().remove("inputs");
    std::fs::write(&record, silent.to_string()).unwrap();
    let err = refused(&join(&out, &["--method", "corr"]));
    assert!(
        err.contains("job 2") && err.contains("data it read"),
        "{err}"
    );
}

#[test]
fn a_join_that_fails_leaves_what_was_there() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    for job in ["1/2", "2/2"] {
        assert_ok(&data.run("natto", &out, &["--num-pcs", "2", "--job", job]));
    }
    let files = || {
        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|f| f.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    // the last table of the last job cannot be read
    let table = format!("{out}.job2of2.causal_genes.parquet");
    let good = std::fs::read(&table).unwrap();
    std::fs::write(&table, "not a table").unwrap();
    let before = files();
    let err = refused(&join(&out, &[]));
    assert!(err.contains("job2of2.causal_genes"), "{err}");
    assert_eq!(files(), before, "a failed join writes nothing");

    std::fs::write(&table, good).unwrap();
    assert_ok(&join(&out, &[]));
    let joined = columns(&format!("{out}.causal_links.parquet"));
    std::fs::write(&table, "not a table").unwrap();
    let before = files();
    refused(&join(&out, &[]));
    assert_eq!(files(), before, "nor does it take the last one away");
    assert_eq!(columns(&format!("{out}.causal_links.parquet")), joined);
}

#[test]
fn only_the_first_job_writes_the_qc_report() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    let report = dir.path().join("qc.tsv").to_string_lossy().into_owned();
    let run = |job: &str| {
        assert_ok(&data.run("abc", &out, &["--job", job, "--qc-report", &report]));
    };
    run("2/2");
    assert!(
        !Path::new(&report).exists(),
        "job 2 wrote the shared report"
    );
    run("1/2");
    assert!(Path::new(&report).exists());
    assert_ok(&join(&out, &[]));
}

/// Jobs on other machines can have the same files in other places; other
/// data is refused, also from files of the same names.
#[test]
fn jobs_join_by_the_data_they_read_not_where_it_was() {
    let (here, there) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let out = here.path().join("run").to_string_lossy().into_owned();
    let data = Data::new(here.path());
    assert_ok(&data.run("corr", &out, &["--job", "1/2"]));
    let copy = Data::new(there.path());
    assert_ok(&copy.run("corr", &out, &["--job", "2/2"]));
    assert_ok(&join(&out, &[]));

    let other = tempfile::tempdir().unwrap();
    let other = Data {
        dir: other.path(),
        counts: write_fixture_with_background(other.path(), 41),
    };
    let name = |file: &str| Path::new(file).file_name().unwrap().to_owned();
    assert_eq!(name(&other.counts.1), name(&data.counts.1));
    assert_ok(&other.run("corr", &out, &["--job", "2/2"]));
    let err = refused(&join(&out, &[]));
    assert!(err.contains("job 2") && err.contains("inputs"), "{err}");

    // the same counts, the genes elsewhere
    let genes = there
        .path()
        .join("moved.tsv")
        .to_string_lossy()
        .into_owned();
    let mut table = String::from("gene\tchr\ttss\n");
    for (g, name) in gene_names().iter().enumerate() {
        table.push_str(&format!("{name}\tchr1\t{}\n", tss(g) + 1));
    }
    std::fs::write(&genes, table).unwrap();
    let st = p2g_cmd_at(&genes, (&data.counts.0, &data.counts.1), "corr", &out)
        .args(["--job", "2/2"])
        .output()
        .unwrap();
    assert_ok(&st);
    let err = refused(&join(&out, &[]));
    assert!(err.contains("job 2") && err.contains("inputs"), "{err}");
}

#[test]
fn jobs_of_a_prefix_that_is_a_folder_join() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    std::fs::create_dir(dir.path().join("results")).unwrap();
    let out = format!("{}/results/", dir.path().display());
    for job in ["1/2", "2/2"] {
        assert_ok(&data.run("corr", &out, &["--job", job]));
    }
    assert_ok(&join(&out, &[]));
    assert!(Path::new(&format!("{out}.corr_links.parquet")).exists());
}

/// What join says can go must not match another method's jobs.
#[test]
fn join_names_only_the_files_it_joined() {
    let dir = tempfile::tempdir().unwrap();
    let data = Data::new(dir.path());
    let out = dir.path().join("run").to_string_lossy().into_owned();
    for job in ["1/2", "2/2"] {
        assert_ok(&data.run("corr", &out, &["--job", job]));
    }
    let done = chickpea()
        .args(["peak-to-gene", "join", "-o", &out])
        .env("RUST_LOG", "info")
        .output()
        .unwrap();
    assert_ok(&done);
    let said = String::from_utf8_lossy(&done.stderr);
    assert!(said.contains("run.job*of2.corr_links.parquet"), "{said}");
    assert!(said.contains("run.job*of2.corr.run.json"), "{said}");
    assert!(!said.contains("job*of*"), "{said}");
    assert_ok(&data.run("corr", &out, &["--job", "1/3"]));
    let err = refused(&join(&out, &[]));
    assert!(err.contains("job*of3.corr_links.parquet"), "{err}");
    assert!(!err.contains("job*of*"), "{err}");
}
