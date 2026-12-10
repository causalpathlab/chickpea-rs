//! The run screen's keys: a key goes to the file browser when it is open,
//! else to the pane it is on (the count files, the form, or the run).

use super::{browses, App, Pane};
use crate::tui::run::data::SIDES;
use crate::tui::run::pick::{Outcome, Want};
use legume_tui::form::{Kind, Many};
use legume_tui::is_run_key;
use legume_tui::keys::{is_stray, list_move};
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use std::path::PathBuf;

impl App {
    /// Take a key.
    pub fn key(&mut self, k: KeyEvent, env: &legume_tui::ChildEnv) {
        if let Some(pick) = self.pick.as_mut() {
            let out = pick.key(k);
            self.picked(out);
            return;
        }
        if let Some(text) = self.editing.as_mut() {
            match k.code {
                KeyCode::Enter => {
                    let text = std::mem::take(text);
                    self.form.fields[self.at].set_text(&text);
                    self.editing = None;
                    self.recheck();
                }
                KeyCode::Esc => self.editing = None,
                KeyCode::Backspace => {
                    text.pop();
                }
                // Typed text: a character as it is, shifted, or by AltGr
                // (sent as Ctrl+Alt); not one held with Ctrl or Alt alone.
                KeyCode::Char(c) if crate::tui::typed(k.modifiers) => {
                    text.push(c);
                }
                _ => {}
            }
            return;
        }
        if is_run_key(&k) {
            if !self.running() {
                self.start(env.clone());
            }
            return;
        }
        // Ctrl+x is not x (which stops a run), nor Alt+q q.
        if is_stray(&k) {
            return;
        }
        match k.code {
            KeyCode::Tab => return self.next_pane(1),
            KeyCode::BackTab => return self.next_pane(-1),
            _ => {}
        }
        match self.pane {
            Pane::Data => self.data_key(k),
            Pane::Form => self.form_key(k),
            Pane::Run => self.run_key(k),
        }
    }

    pub(super) fn picked(&mut self, out: Outcome) {
        match out {
            Outcome::Open => {}
            Outcome::Cancelled => self.pick = None,
            Outcome::Chosen(files) => {
                if let Some(p) = self.pick.take() {
                    self.chosen(p.want, files);
                }
            }
        }
    }

    pub(super) fn quit_key(&mut self) {
        if self.running() {
            self.note = Some("a run is going on: x on the run pane stops it, then q quits".into());
        } else {
            self.quit = true;
        }
    }

    pub(super) fn data_key(&mut self, k: KeyEvent) {
        if matches!(k.code, KeyCode::Char('q') | KeyCode::Esc) {
            return self.quit_key();
        }
        let Some(d) = self.data.as_mut() else { return };
        let n = d.pairs.len();
        // The rows, and the "add" row after them.
        if let Some(at) = list_move(&k, d.at, n + 1, true) {
            d.at = at;
            return;
        }
        match k.code {
            KeyCode::Left | KeyCode::Char('h') => d.col = d.col.saturating_sub(1),
            KeyCode::Right | KeyCode::Char('l') => d.col = (d.col + 1).min(SIDES.len() - 1),
            KeyCode::Char('a') | KeyCode::Char('+') => self.browse(Want::Data, None),
            KeyCode::Enter | KeyCode::Char(' ') if d.at >= n => self.browse(Want::Data, None),
            KeyCode::Enter | KeyCode::Char(' ') => {
                let at = d.pairs[d.at].get(d.side()).cloned();
                self.browse(Want::Cell, at);
            }
            KeyCode::Char('x') | KeyCode::Delete | KeyCode::Backspace => {
                d.remove();
                d.at = d.at.min(d.pairs.len());
                self.recheck();
            }
            _ => {}
        }
    }

    pub(super) fn form_key(&mut self, k: KeyEvent) {
        if let Some(at) = list_move(&k, self.at, self.form.fields.len(), true) {
            self.at = at;
            return;
        }
        match k.code {
            KeyCode::Char('q') | KeyCode::Esc => self.quit_key(),
            KeyCode::Char('d') => {
                self.form.fields[self.at].reset();
                self.edited();
                self.recheck();
            }
            KeyCode::Char('e') => self.editing = Some(self.form.fields[self.at].value.clone()),
            KeyCode::Enter | KeyCode::Char(' ') => self.change(),
            KeyCode::Left | KeyCode::Right => {
                let d = if k.code == KeyCode::Left { -1 } else { 1 };
                self.form.fields[self.at].cycle(d);
                self.recheck();
            }
            _ => {}
        }
    }

    /// Change the row under the cursor: flip it, step it, browse for its
    /// file, or type it.
    pub(super) fn change(&mut self) {
        let f = &mut self.form.fields[self.at];
        match f.kind {
            Kind::Flag { .. } => f.toggle(),
            Kind::Choice(_) => f.cycle(1),
            Kind::Text if browses(f) => {
                let many = f.many != Many::One;
                let at = if many {
                    f.value.split([',', ' ']).find(|v| !v.is_empty())
                } else {
                    Some(f.value.trim()).filter(|v| !v.is_empty())
                };
                let at = at.map(PathBuf::from);
                let want = Want::Flag {
                    long: f.long.clone(),
                    many,
                };
                return self.browse(want, at);
            }
            Kind::Text => self.editing = Some(f.value.clone()),
        }
        self.recheck();
    }

    pub(super) fn run_key(&mut self, k: KeyEvent) {
        match k.code {
            KeyCode::Char('x') => {
                if let Some(job) = &self.job {
                    job.stop();
                }
            }
            KeyCode::Char('q') | KeyCode::Esc => self.quit_key(),
            KeyCode::Char('e') => self.pane = Pane::Form,
            KeyCode::Up | KeyCode::Char('k') => self.scroll += 1,
            KeyCode::Down | KeyCode::Char('j') => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::PageUp => self.scroll += 20,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(20),
            KeyCode::End => self.scroll = 0,
            _ => {}
        }
        // No further back than the oldest line kept.
        let n = self.job.as_ref().map_or(0, |j| j.log().lines.len());
        self.scroll = self.scroll.min(n.saturating_sub(1));
    }
}
