//! The run screen's state and keys: a step's count files (the data pane)
//! and its other flags as a form, then its run.

use super::checked;
use super::data::{self, Data, SIDES};
use super::pick::{Pick, Want};
use super::worker::Job;
use crate::steps::Step;
use crate::steps::{is_path, not_over};
use crate::tui::ListHit;
use legume_tui::browse::shown;
use legume_tui::form::{given_words, Field, Form, Kind};
use std::cell::RefCell;
use std::path::PathBuf;
use std::time::Duration;

mod event_loop;
mod given_line;
mod keys;
mod mouse;

pub use event_loop::run;
use given_line::{spawn_read, Given, Reading};

/// How long a round waits for a key.
const TICK: Duration = Duration::from_millis(100);

/// What the screen shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    /// The step's count files, a row per sample.
    Data,
    /// The step's other flags.
    Form,
    /// The run and its log.
    Run,
}

/// Where the last draw put what a click can land on.
#[derive(Clone, Debug, Default)]
pub struct Drawn {
    /// The tabs drawn in the head line, and the columns each spans.
    pub tabs: Vec<(Pane, std::ops::Range<u16>)>,
    /// The pane's list.
    pub list: ListHit,
    /// The data pane's columns: where each side's starts.
    pub cols: Vec<u16>,
}

/// The screen.
pub struct App {
    pub step: &'static Step,
    /// The data pane, for a step with count files.
    pub data: Option<Data>,
    /// The files being told apart off the screen's thread (those whose
    /// names do not say what they hold are opened), for the data pane.
    reading: Option<Reading>,
    /// The line given after `--`, run word for word while the screen is
    /// as that line filled it: the form's rows and the data pane cannot
    /// always say it (a path with a space, in a row split on spaces), nor
    /// `--data` as given. The first edit drops it; [`App::command`] is the
    /// screen's own line from then on.
    given: Option<Given>,
    /// Every flag but the count files, the hidden ones as advanced rows
    /// (last), so a line given after `--` is all here.
    pub form: Form,
    /// The row under the cursor.
    pub at: usize,
    /// The text being typed into the row under the cursor.
    pub editing: Option<String>,
    /// The file browser, when open.
    pub pick: Option<Pick>,
    /// Where the browser opens next: where files were last taken from.
    pub browse_dir: PathBuf,
    pub pane: Pane,
    pub job: Option<Job>,
    /// What the form's line would write, or why it cannot run.
    pub check: Result<Vec<PathBuf>, String>,
    /// A line for the user: why a run did not start, say.
    pub note: Option<String>,
    /// Log lines scrolled back from the newest.
    pub scroll: usize,
    pub quit: bool,
    pub drawn: RefCell<Drawn>,
    /// The flags (long names) clap takes only as `--flag=value`
    /// (data-beans' `--qc-mad-on-genes=false`), which the form's rows
    /// would give as two words.
    equals: Vec<String>,
}

impl App {
    /// The screen for `step`, its form filled from `argv` (its flags),
    /// which it runs as given until it is edited.
    pub fn new(step: &'static Step, argv: &[String]) -> Self {
        let cmd = step.command();
        let mut form = Form::new(&cmd, |_| true);
        let first = |long: &str| {
            step.inputs
                .iter()
                .position(|l| *l == long)
                .unwrap_or(step.inputs.len())
        };
        form.fields.sort_by_key(|f| (f.advanced, first(&f.long)));
        let m = super::parse(step, &cmd, argv).ok();
        if let Some(m) = &m {
            form.prefill(m);
        }
        let given = |long: &str| {
            m.as_ref()
                .and_then(|m| given_words(m, long))
                .unwrap_or_default()
        };
        // The count files are the data pane's, not rows of the form: by
        // side (`--rna`, `--atac`), or in any order (`--data`), told apart
        // by their rows as the run does.
        let (mut reading, mut note) = (None, None);
        let data = step.data.then(|| {
            let mut data = Data::default();
            data.prefill(|side| given(side.long()));
            let files: Vec<PathBuf> = given(DATA).into_iter().map(PathBuf::from).collect();
            if !files.is_empty() {
                match spawn_read(move || data::told_as_run(files)) {
                    Ok(pending) => {
                        reading = Some(Reading {
                            pending,
                            given: true,
                        });
                    }
                    Err(why) => note = Some(why),
                }
            }
            form.fields
                .retain(|f| f.long != DATA && !SIDES.iter().any(|s| s.long() == f.long));
            data
        });
        let pane = if data.as_ref().is_some_and(|d| d.pairs.is_empty()) {
            Pane::Data
        } else {
            Pane::Form
        };
        let mut app = Self {
            step,
            data,
            reading,
            given: None,
            form,
            at: 0,
            editing: None,
            pick: None,
            browse_dir: std::env::current_dir().unwrap_or_default(),
            pane,
            job: None,
            check: Err(String::new()),
            note,
            scroll: 0,
            quit: false,
            drawn: RefCell::new(Drawn::default()),
            equals: cmd
                .get_arguments()
                .filter(|a| a.is_require_equals_set())
                .filter_map(|a| a.get_long().map(String::from))
                .collect(),
        };
        if !argv.is_empty() {
            app.given = Some(Given {
                argv: argv.to_vec(),
                shot: app.shot(),
            });
        }
        app.recheck();
        app
    }

    /// The step's flags the screen stands for: the count files, then the
    /// form's.
    #[must_use]
    pub fn argv(&self) -> Vec<String> {
        let rows = self.form.fields.iter().flat_map(|f| {
            if self.equals.contains(&f.long) {
                with_equals(f)
            } else {
                f.argv()
            }
        });
        self.data.iter().flat_map(Data::argv).chain(rows).collect()
    }

    /// The line a run starts, as typed after `chickpea`: the step's name,
    /// then the line given as it was, until something on the screen is
    /// changed; then its flags as the screen has them.
    #[must_use]
    pub fn command(&self) -> Vec<String> {
        let argv = match self.as_given() {
            Some(given) => given.to_vec(),
            None => self.argv(),
        };
        self.step.line(&argv)
    }

    fn recheck(&mut self) {
        self.sync();
        self.check = if let Some(given) = self.as_given() {
            checked(self.step, given)
        } else if self.reading.is_some() {
            Err("reading the files chosen…".into())
        } else {
            match self.data.as_ref().and_then(Data::problem) {
                Some(why) => Err(why),
                None => checked(self.step, &self.argv()),
            }
        };
    }

    /// What goes on between keys: the browser's listing, and the files
    /// being told apart, folded into the data pane once they are.
    pub fn tick(&mut self) {
        if let Some(pick) = self.pick.as_mut() {
            pick.tick();
        }
        self.sync();
        let Some(reading) = self.reading.as_mut() else {
            return;
        };
        let Some(told) = reading
            .pending
            .try_take("the files chosen could not be told apart")
        else {
            return;
        };
        let given = reading.given;
        self.reading = None;
        self.note = match told {
            Ok(told) => self.data.as_mut().map(|d| d.add_read(told)),
            Err(why) => Some(why),
        };
        // The given line's own files fill the pane as it was given.
        if given {
            let shot = self.shot();
            if let Some(g) = self.given.as_mut() {
                g.shot = shot;
            }
        }
        self.recheck();
    }

    /// Add `files` to the data pane: at once when their names say what
    /// they hold, else read on a thread of their own, so the screen stays
    /// live, and folded in by [`App::tick`].
    fn add_files(&mut self, files: Vec<PathBuf>) {
        let Some(d) = self.data.as_mut() else { return };
        if self.reading.is_some() {
            self.note = Some("still reading the files chosen before".into());
            return;
        }
        if data::told_by_name(&files) {
            self.note = Some(d.add(files));
            return;
        }
        self.note = Some(match spawn_read(move || data::told(files)) {
            Ok(pending) => {
                self.reading = Some(Reading {
                    pending,
                    given: false,
                });
                "reading…".into()
            }
            Err(why) => why,
        });
    }

    /// Start the run the form stands for, unless the line is refused or it
    /// would write over a run.
    pub fn start(&mut self, env: legume_tui::ChildEnv) {
        self.recheck();
        self.note = match &self.check {
            Err(why) => Some(why.clone()),
            Ok(made) => match not_over(made, "change --out") {
                Err(e) => Some(format!("{e:#}")),
                Ok(()) => match Job::start(self.command(), env) {
                    Ok(job) => {
                        self.job = Some(job);
                        self.pane = Pane::Run;
                        self.scroll = 0;
                        None
                    }
                    Err(e) => Some(format!("cannot start: {e:#}")),
                },
            },
        };
    }

    /// Whether a run is going on.
    #[must_use]
    pub fn running(&self) -> bool {
        self.job.as_ref().is_some_and(Job::running)
    }

    /// The panes Tab goes through.
    pub(super) fn panes(&self) -> Vec<Pane> {
        let mut v = Vec::with_capacity(3);
        if self.data.is_some() {
            v.push(Pane::Data);
        }
        v.push(Pane::Form);
        if self.job.is_some() {
            v.push(Pane::Run);
        }
        v
    }

    fn next_pane(&mut self, d: isize) {
        let panes = self.panes();
        let at = panes.iter().position(|p| *p == self.pane).unwrap_or(0) as isize;
        self.pane = panes[(at + d).rem_euclid(panes.len() as isize) as usize];
    }

    /// Open the browser for `want`, at `at` when a file is set.
    fn browse(&mut self, want: Want, at: Option<PathBuf>) {
        self.pick = Some(Pick::new(&self.browse_dir, want, at.as_deref()));
    }

    /// What the browser chose goes where it was opened for.
    fn chosen(&mut self, want: Want, files: Vec<PathBuf>) {
        if let Some(dir) = files.first().and_then(|f| f.parent()) {
            self.browse_dir = dir.to_path_buf();
        }
        match want {
            Want::Data => self.add_files(files),
            Want::Cell => {
                if let (Some(d), Some(f)) = (self.data.as_mut(), files.into_iter().next()) {
                    d.set(f);
                }
            }
            Want::Flag { long, .. } => {
                if let Some(field) = self.form.get_mut(&long).filter(|_| !files.is_empty()) {
                    let names: Vec<String> = files.iter().map(|f| shown(f)).collect();
                    field.set_text(&names.join(" "));
                }
            }
        }
        self.recheck();
    }
}

/// The count files given in any order, set on the data pane.
const DATA: &str = "data";

/// Whether enter on `f` opens the file browser: its value is a path, by
/// the test every front end uses ([`is_path`]).
#[must_use]
pub fn browses(f: &Field) -> bool {
    is_path(f.value_hint, &f.value_name)
}

/// The words of `f`, a flag clap takes only as `--flag=value`: each value
/// in its flag's word (`--flag=a --flag=b`), as the row would give them.
fn with_equals(f: &Field) -> Vec<String> {
    let words = f.argv();
    if matches!(f.kind, Kind::Flag { .. }) {
        return words;
    }
    let flag = format!("--{}", f.long);
    let eq = format!("{flag}=");
    words
        .into_iter()
        .filter(|w| *w != flag)
        .map(|w| {
            if w.starts_with(&eq) {
                w
            } else {
                format!("{eq}{w}")
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
