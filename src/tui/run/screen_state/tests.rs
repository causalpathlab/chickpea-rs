use super::*;
use crate::steps::{step, STEPS};
use crate::tui::run::data::Pair;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent};
use ratatui::Terminal;

fn screen(app: &App) -> String {
    let mut t = Terminal::new(TestBackend::new(120, 30)).unwrap();
    t.draw(|f| crate::tui::run::draw::draw(f, app)).unwrap();
    let b = t.backend().buffer().clone();
    (0..b.area.height)
        .map(|y| {
            (0..b.area.width)
                .map(|x| b[(x, y)].symbol().to_string())
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn key(app: &mut App, code: KeyCode) {
    app.key(KeyEvent::from(code), &legume_tui::ChildEnv::default());
}

#[test]
fn files_are_added_from_the_browser_and_paired() {
    let dir = tempfile::tempdir().unwrap();
    for f in [
        "s1.rna.zarr.zip",
        "s1.atac.zarr.zip",
        "s2.rna.zarr.zip",
        "s2.atac.zarr.zip",
        "notes.txt",
    ] {
        std::fs::write(dir.path().join(f), "x").unwrap();
    }
    let mut app = App::new(&STEPS[0], &[]);
    app.browse_dir = dir.path().to_path_buf();
    assert_eq!(app.pane, Pane::Data);
    key(&mut app, KeyCode::Char('a'));
    let shown = screen(&app);
    assert!(shown.contains("s1.atac.zarr.zip"), "{shown}");
    assert!(!shown.contains("notes.txt"), "{shown}");
    // Mark all four with space; enter takes them.
    for _ in 0..4 {
        key(&mut app, KeyCode::Char(' '));
    }
    key(&mut app, KeyCode::Enter);
    assert!(app.pick.is_none());
    assert_eq!(app.data.as_ref().unwrap().pairs.len(), 2);
    let shown = screen(&app);
    println!("{shown}");
    assert!(shown.contains("s2"), "{shown}");
    let argv = app.argv().join(" ");
    assert!(argv.contains("--rna"), "{argv}");
    // A click on a tab opens its pane.
    let x = app.drawn.borrow().tabs[1].1.start;
    app.mouse(
        MouseEvent {
            kind: ratatui::crossterm::event::MouseEventKind::Down(
                ratatui::crossterm::event::MouseButton::Left,
            ),
            column: x + 1,
            row: 0,
            modifiers: ratatui::crossterm::event::KeyModifiers::NONE,
        },
        &legume_tui::ChildEnv::default(),
    );
    assert_eq!(app.pane, Pane::Form);
    println!("{}", screen(&app));
    key(&mut app, KeyCode::Enter);
    assert!(
        matches!(&app.pick, Some(p) if p.want == Want::Flag { long: "gene-coords".into(), many: false }),
        "enter on --gene-coords browses"
    );
    println!("{}", screen(&app));
}

#[test]
fn a_step_without_count_files_opens_on_its_flags() {
    let app = App::new(step("regroup").unwrap(), &[]);
    assert_eq!(app.pane, Pane::Form);
    assert_eq!(app.panes(), [Pane::Form]);
    assert!(app.form.fields.iter().any(|f| &*f.long == "atac"));
    let shown = screen(&app);
    assert!(!shown.contains(" data ("), "{shown}");

    // Its --atac, given, is its own flag once, not a hidden sample's.
    let argv: Vec<String> = ["--run", "r", "--atac", "f", "--groups", "g", "-o", "o"]
        .map(String::from)
        .into();
    let app = App::new(step("regroup").unwrap(), &argv);
    assert!(app.data.is_none());
    let argv = app.argv();
    assert_eq!(
        argv.iter().filter(|a| *a == "--atac").count(),
        1,
        "{argv:?}"
    );
}

fn words(ws: &[&str]) -> Vec<String> {
    ws.iter().map(|w| w.to_string()).collect()
}

/// Each of `line`'s values (`step` after `chickpea`), by clap id.
fn values(step: &Step, line: &[String]) -> Vec<(String, Option<Vec<String>>)> {
    let cmd = step.command();
    let m = legume_tui::form::parse(&cmd, line).unwrap();
    cmd.get_arguments()
        .map(|a| {
            let id = a.get_id().as_str();
            let words = m
                .get_raw(id)
                .map(|r| r.map(|v| v.to_string_lossy().into_owned()).collect());
            (id.to_string(), words)
        })
        .collect()
}

#[test]
fn every_flag_but_the_count_files_is_a_row() {
    for step in STEPS {
        let app = App::new(step, &[]);
        for a in step.command().get_arguments() {
            let Some(long) = a.get_long().filter(|l| *l != "help") else {
                continue;
            };
            let counts = step.data && (long == DATA || SIDES.iter().any(|s| s.long() == long));
            assert_eq!(app.form.get(long).is_some(), !counts, "--{long}");
            if let Some(f) = app.form.get(long) {
                assert_eq!(f.advanced, a.is_hide_set(), "--{long}");
            }
        }
        // The advanced rows last.
        let first = app.form.fields.iter().position(|f| f.advanced);
        assert!(first.is_none_or(|i| app.form.fields[i..].iter().all(|f| f.advanced)));
    }
}

/// Wait for the files being told apart, as the run loop's ticks do.
fn settle(app: &mut App) {
    while let Some(reading) = app.reading.as_mut() {
        reading.pending.wait_for(TICK);
        app.tick();
    }
}

/// A count file at `dir/name` whose rows are `rows`, over two cells.
fn counts(dir: &std::path::Path, name: &str, rows: &[&str]) -> String {
    use crate::prelude::{create_sparse_from_triplets, SparseIoBackend};
    let path = dir.join(name).to_string_lossy().into_owned();
    let trip: Vec<(u64, u64, f32)> = (0..rows.len() as u64).map(|r| (r, r % 2, 1.0)).collect();
    let mut m = create_sparse_from_triplets(
        &trip,
        (rows.len(), 2, trip.len()),
        Some(&path),
        Some(&SparseIoBackend::Zarr),
    )
    .unwrap();
    let rows: Vec<Box<str>> = rows.iter().map(|&r| r.into()).collect();
    m.register_row_names_vec(&rows);
    m.register_column_names_vec(&["c1".into(), "c2".into()]);
    path
}

/// `step`'s line as clap parses it: a word for the program's name,
/// then `argv`.
fn line(step: &Step, argv: &[String]) -> Vec<String> {
    std::iter::once(step.name.to_string())
        .chain(argv.iter().cloned())
        .collect()
}

#[test]
fn a_step_given_after_dashes_runs_as_given() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let p = dir.path().join(name);
        std::fs::write(&p, "x").unwrap();
        p.to_string_lossy().into_owned()
    };
    let (a, b, g) = (file("s1_atac.h5"), file("s1_gex.h5"), file("g.tsv"));
    let out = dir.path().join("out").to_string_lossy().into_owned();
    // --data, and flags the form has as rows, a hidden one among them.
    let argv = words(&[
        "--data",
        &a,
        &b,
        "--gene-coords",
        &g,
        "--qc-min-counts",
        "7",
        "--no-qc",
        "--cis-window=1000",
        "--qc-mad-on-genes=false",
        "-o",
        &out,
    ]);
    let mut app = App::new(&STEPS[0], &argv);
    // Unedited, it is the line given, word for word, and checked as it.
    assert_eq!(app.command(), STEPS[0].line(&argv));
    assert!(app.check.is_ok(), "{:?}", app.check);
    let shown = screen(&app);
    assert!(shown.contains("runs as given"), "{shown}");
    settle(&mut app);
    assert_eq!(app.command(), STEPS[0].line(&argv));
    // The files cannot be read: said, and not guessed at.
    assert!(app.data.as_ref().unwrap().pairs.is_empty());
    let note = app.note.clone().unwrap_or_default();
    assert!(
        note.contains("s1_atac.h5") && note.contains("s1_gex.h5"),
        "{note}"
    );
    // The form holds every flag as given, the hidden one too.
    let mut rows = app.argv();
    rows.extend(words(&["--data", &a, &b]));
    let ran = values(&STEPS[0], &line(&STEPS[0], &rows));
    let given = values(&STEPS[0], &line(&STEPS[0], &argv));
    for ((id, ran), (_, given)) in ran.iter().zip(&given) {
        if !["data", "rna", "atac"].contains(&id.as_str()) {
            assert_eq!(ran, given, "{id}");
        }
    }

    // Its inputs must be there.
    let mut gone = argv.clone();
    gone[1] = dir.path().join("no_atac.h5").to_string_lossy().into_owned();
    let why = checked(&STEPS[0], &gone).unwrap_err();
    assert!(
        why.contains("--data") && why.contains("no_atac.h5"),
        "{why}"
    );
    let app = App::new(&STEPS[0], &gone);
    let why = app.check.clone().unwrap_err();
    assert!(
        why.contains("no_atac.h5") && why.contains("does not exist"),
        "{why}"
    );
}

#[test]
fn a_given_path_with_a_space_runs_unchanged() {
    let step = step("regroup").unwrap();
    let argv = words(&[
        "--run",
        "/data/My Project/run",
        "--atac",
        "/data/My Project/s1_atac.h5",
        "--groups",
        "/data/My Project/groups.tsv",
        "-o",
        "/data/My Project/out",
    ]);
    let app = App::new(step, &argv);
    assert_eq!(app.as_given(), Some(argv.as_slice()));
    assert_eq!(app.command(), step.line(&argv));
    // The form's row splits it: the line given is what runs.
    assert_ne!(app.argv(), argv);
}

#[test]
fn an_edit_runs_the_screens_line() {
    let step = step("regroup").unwrap();
    let argv = words(&["--run", "r", "--atac", "a b.h5", "--groups", "g", "-o", "o"]);
    let at = |app: &App, long: &str| app.form.fields.iter().position(|f| f.long == long);

    // A row typed into.
    let mut app = App::new(step, &argv);
    app.at = at(&app, "out").unwrap();
    key(&mut app, KeyCode::Char('e'));
    app.editing = Some("elsewhere".into());
    key(&mut app, KeyCode::Enter);
    assert!(app.as_given().is_none());
    assert_eq!(app.command(), step.line(&app.argv()));
    assert!(app.command().contains(&"elsewhere".to_string()));
    // Changed back, it stays edited.
    app.editing = Some("o".into());
    key(&mut app, KeyCode::Enter);
    assert!(app.as_given().is_none());

    // The reset key, even on a row at its default.
    let mut app = App::new(step, &argv);
    app.at = app.form.fields.iter().position(Field::is_default).unwrap();
    key(&mut app, KeyCode::Char('d'));
    assert_eq!(app.command(), step.line(&app.argv()));

    // A row changed by any way, the screen's own keys aside: the next
    // tick sees it.
    let mut app = App::new(step, &argv);
    let i = at(&app, "groups").unwrap();
    app.form.fields[i].set_text("h");
    assert_eq!(app.command(), step.line(&app.argv()));
    app.tick();
    assert!(app.given.is_none());

    // A sample dropped from the data pane.
    let p2g = words(&[
        "--rna",
        "r.h5",
        "--atac",
        "a.h5",
        "--gene-coords",
        "g",
        "-o",
        "o",
    ]);
    let mut app = App::new(&STEPS[0], &p2g);
    assert_eq!(app.command(), STEPS[0].line(&p2g));
    app.pane = Pane::Data;
    key(&mut app, KeyCode::Char('x'));
    assert!(app.data.as_ref().unwrap().pairs.is_empty());
    assert_eq!(app.command(), STEPS[0].line(&app.argv()));
    assert!(app.check.is_err());
    assert!(!app.command().contains(&"--rna".to_string()));
}

#[test]
fn the_given_data_filling_its_pane_is_no_edit() {
    let dir = tempfile::tempdir().unwrap();
    // Names that say nothing: told apart by their rows, as the run does.
    let rna = counts(dir.path(), "x.zarr", &["GENE1", "GENE2"]);
    let atac = counts(dir.path(), "y.zarr", &["chr1:1-500", "chr1:900-1400"]);
    let argv = words(&["--data", &atac, &rna, "--gene-coords", "g", "-o", "o"]);
    let mut app = App::new(&STEPS[0], &argv);
    assert!(app.reading.is_some());
    settle(&mut app);
    let d = app.data.as_ref().unwrap();
    assert_eq!(
        d.pairs,
        [Pair([
            Some(PathBuf::from(&rna)),
            Some(PathBuf::from(&atac))
        ])]
    );
    assert_eq!(app.as_given(), Some(argv.as_slice()));
    assert_eq!(app.command(), STEPS[0].line(&argv));

    // An edit made while they are read is one still once they are in.
    let mut app = App::new(&STEPS[0], &argv);
    let i = app
        .form
        .fields
        .iter()
        .position(|f| f.long == "out")
        .unwrap();
    app.form.fields[i].set_text("p");
    settle(&mut app);
    assert!(app.as_given().is_none());
    assert!(app.command().contains(&"--rna".to_string()));
}

#[test]
fn a_require_equals_flag_has_each_value_in_its_word() {
    let arg = clap::Arg::new("f")
        .long("f")
        .require_equals(true)
        .num_args(1..);
    let mut f = Field::from_arg(&arg).unwrap();
    f.set_text("a b");
    assert_eq!(with_equals(&f), ["--f=a", "--f=b"]);
    f.set_text("-1");
    assert_eq!(with_equals(&f), ["--f=-1"]);
}

#[test]
fn keys_held_with_ctrl_or_alt_are_not_plain_keys() {
    let mut app = App::new(step("regroup").unwrap(), &[]);
    let env = legume_tui::ChildEnv::default();
    app.key(
        KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
        &env,
    );
    app.key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::ALT), &env);
    assert!(!app.quit);

    // Typed text takes plain and shifted characters only.
    let at = app
        .form
        .fields
        .iter()
        .position(|f| &*f.long == "block-size")
        .unwrap();
    app.at = at;
    key(&mut app, KeyCode::Char('e'));
    app.editing = Some(String::new());
    app.key(
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL),
        &env,
    );
    app.key(KeyEvent::new(KeyCode::Char('B'), KeyModifiers::SHIFT), &env);
    key(&mut app, KeyCode::Char('c'));
    assert_eq!(app.editing.as_deref(), Some("Bc"));

    app.editing = None;
    key(&mut app, KeyCode::Char('q'));
    assert!(app.quit);
}

#[test]
fn the_log_scrolls_no_further_back_than_it_goes() {
    let mut app = App::new(&STEPS[0], &[]);
    app.run_key(KeyEvent::from(KeyCode::PageUp));
    assert_eq!(app.scroll, 0);
}

#[test]
fn files_whose_names_do_not_say_are_read_off_the_screen() {
    let dir = tempfile::tempdir().unwrap();
    let files: Vec<PathBuf> = ["x.h5", "y.h5"].map(|f| dir.path().join(f)).into();
    for f in &files {
        std::fs::write(f, "x").unwrap();
    }
    let mut app = App::new(&STEPS[0], &[]);
    app.chosen(Want::Data, files);
    assert_eq!(app.note.as_deref(), Some("reading…"));
    assert!(app.check.is_err());
    for _ in 0..500 {
        if app.reading.is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
        app.tick();
    }
    assert!(app.reading.is_none());
    // Unreadable, both are taken as RNA.
    assert_eq!(app.data.as_ref().unwrap().pairs.len(), 2);
    assert!(
        app.note.as_deref().unwrap().contains("2 RNA"),
        "{:?}",
        app.note
    );
}
