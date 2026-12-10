//! What the terminal front ends, `chickpea run` and `chickpea view`, share:
//! the tool their sessions belong to, the screen modes, list hits and key
//! hints. [`run`] is all screen, so all of it is here; of `chickpea view`
//! only its screen ([`view`]) is: what it shows, the run's data, its
//! figures and text and its MCP tools, is [`crate::view`], used by
//! `chickpea mcp` and the exports as much as by the screen.

pub mod run;
pub mod view;

/// The tool `chickpea run` and `chickpea view` sessions belong to: they are
/// named `chickpea-run-1`, `chickpea-view-2`, and `chickpea attach` finds
/// them.
pub const TOOL: legume_tui::Tool = legume_tui::Tool::new("chickpea");

/// The modes of a screen: keys with their modifiers where the terminal
/// reports them, and the mouse's buttons and wheel (shift+drag still
/// selects text in most terminals).
#[must_use]
pub fn modes() -> legume_tui::Modes {
    legume_tui::Modes::disambiguated().mouse(legume_tui::Mouse::Buttons)
}

/// A screen's key hints, the session's keys after them, as one line.
#[must_use]
pub fn key_line(keys: Vec<(String, String)>) -> String {
    keys.into_iter()
        .chain(legume_tui::view::session_keys())
        .map(|(k, what)| format!("{k} {what}"))
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Where a list was drawn: the area of its rows and the first item shown,
/// so a click finds its item.
#[derive(Clone, Copy, Debug, Default)]
pub struct ListHit {
    pub rows: ratatui::layout::Rect,
    pub first: usize,
}

impl ListHit {
    /// The item drawn at `(x, y)`, if the point is on the list.
    #[must_use]
    pub fn row_at(&self, x: u16, y: u16) -> Option<usize> {
        self.rows
            .contains((x, y).into())
            .then(|| self.first + usize::from(y - self.rows.y))
    }
}

/// A wheel turn as a step through a list: up −1, down +1.
#[must_use]
pub fn wheel(m: &ratatui::crossterm::event::MouseEvent) -> Option<isize> {
    use ratatui::crossterm::event::MouseEventKind;
    match m.kind {
        MouseEventKind::ScrollUp => Some(-1),
        MouseEventKind::ScrollDown => Some(1),
        _ => None,
    }
}

/// Whether `m` is a press of the left button.
#[must_use]
pub fn click(m: &ratatui::crossterm::event::MouseEvent) -> bool {
    use ratatui::crossterm::event::{MouseButton, MouseEventKind};
    m.kind == MouseEventKind::Down(MouseButton::Left)
}

/// Whether a character held with `m` is typed text: as it is, shifted, or
/// by AltGr, which terminals send as Ctrl+Alt.
#[must_use]
pub fn typed(m: ratatui::crossterm::event::KeyModifiers) -> bool {
    use ratatui::crossterm::event::KeyModifiers;
    let m = m - KeyModifiers::SHIFT;
    m.is_empty() || m == KeyModifiers::CONTROL | KeyModifiers::ALT
}
