//! Pointing at things, old-MMO style: the choices on offer for whatever is
//! under the cursor, the right-click menu that lists them, and the chat box
//! that reports what happened.

use crate::hud::Rect;
use std::collections::VecDeque;
use xenon::color::{hex, rgba, Color};
use xenon::math::*;
use xenon::render::Ui;

/// Colour of text the game itself says.
pub const SYSTEM: Color = hex(0xffd23f);
/// Colour of things characters say.
pub const SPEECH: Color = hex(0x9fd3ff);
/// Colour of descriptions.
pub const PLAIN: Color = hex(0xf4e9c8);
/// Colour of villagers' names in choices.
pub const PERSON: Color = hex(0xffe14a);
/// Colour of animals and scenery in choices.
pub const THING: Color = hex(0x7fe0e8);

/// What choosing an entry does.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Walk to a tile (or as near as possible).
    WalkTo(IVec2),
    /// Greet the villager with this index.
    Greet(usize),
    /// Print a description.
    Examine(String),
    Cancel,
}

/// One thing that can be done to whatever is under the cursor.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    /// "Walk here", "Greet", "Examine".
    pub verb: &'static str,
    /// What it applies to (may be empty), drawn in its own colour.
    pub object: String,
    pub object_color: Color,
    pub action: Action,
}

impl Choice {
    pub fn new(verb: &'static str, object: impl Into<String>, object_color: Color, action: Action) -> Self {
        Choice {
            verb,
            object: object.into(),
            object_color,
            action,
        }
    }

    pub fn walk_here(tile: IVec2) -> Self {
        Choice::new("Walk here", "", PLAIN, Action::WalkTo(tile))
    }

    pub fn cancel() -> Self {
        Choice::new("Cancel", "", PLAIN, Action::Cancel)
    }

    /// The whole label as plain text.
    pub fn label(&self) -> String {
        if self.object.is_empty() {
            self.verb.to_string()
        } else {
            format!("{} {}", self.verb, self.object)
        }
    }

    fn width(&self, scale: f32) -> f32 {
        Ui::measure_text(&self.label(), scale).x
    }

    /// Draws the label with the verb in white and the object in its colour.
    pub fn draw(&self, ui: &mut Ui, x: f32, y: f32, scale: f32, verb_color: Color) {
        ui.text_shadowed(x, y, self.verb, scale, verb_color);
        if !self.object.is_empty() {
            let offset = Ui::measure_text(&format!("{} ", self.verb), scale).x;
            ui.text_shadowed(x + offset, y, &self.object, scale, self.object_color);
        }
    }
}

const MENU_FILL: Color = rgba(58, 50, 38, 240);
const MENU_HEADER: Color = rgba(18, 16, 14, 250);
const MENU_BORDER: Color = hex(0x0e0c0a);
const MENU_HOVER: Color = rgba(255, 226, 64, 60);

/// The list of choices that opens under a right click.
pub struct ContextMenu {
    origin: Vec2,
    pub choices: Vec<Choice>,
}

impl ContextMenu {
    const TITLE: &'static str = "Choose Option";

    /// Opens a menu with its top edge at the cursor, moved as needed to
    /// stay on the screen.
    pub fn open(at: Vec2, choices: Vec<Choice>, screen: Vec2, scale: f32) -> Self {
        let mut menu = ContextMenu { origin: Vec2::ZERO, choices };
        let size = menu.size(scale);
        let x = (at.x - size.x * 0.5).clamp(0.0, (screen.x - size.x).max(0.0));
        let y = at.y.clamp(0.0, (screen.y - size.y).max(0.0));
        menu.origin = vec2(x.round(), y.round());
        menu
    }

    fn row_height(scale: f32) -> f32 {
        12.0 * scale
    }

    fn header_height(scale: f32) -> f32 {
        13.0 * scale
    }

    fn size(&self, scale: f32) -> Vec2 {
        let widest = self
            .choices
            .iter()
            .map(|c| c.width(scale))
            .fold(Ui::measure_text(Self::TITLE, scale).x, f32::max);
        vec2(
            widest + 12.0 * scale,
            Self::header_height(scale) + self.choices.len() as f32 * Self::row_height(scale) + 3.0 * scale,
        )
    }

    pub fn rect(&self, scale: f32) -> Rect {
        let size = self.size(scale);
        Rect {
            x: self.origin.x,
            y: self.origin.y,
            w: size.x,
            h: size.y,
        }
    }

    fn row(&self, index: usize, scale: f32) -> Rect {
        Rect {
            x: self.origin.x,
            y: self.origin.y + Self::header_height(scale) + index as f32 * Self::row_height(scale),
            w: self.size(scale).x,
            h: Self::row_height(scale),
        }
    }

    /// Where to click to pick a choice.
    #[cfg(test)]
    pub fn row_center(&self, index: usize, scale: f32) -> Vec2 {
        let r = self.row(index, scale);
        vec2(r.x + r.w * 0.5, r.y + r.h * 0.5)
    }

    /// The choice under a screen position, if any.
    pub fn choice_at(&self, p: Vec2, scale: f32) -> Option<usize> {
        (0..self.choices.len()).find(|&i| self.row(i, scale).contains(p))
    }

    /// True once the pointer has wandered well away from the menu, which
    /// dismisses it.
    pub fn abandoned_by(&self, p: Vec2, scale: f32) -> bool {
        let r = self.rect(scale);
        let m = 28.0 * scale;
        !Rect {
            x: r.x - m,
            y: r.y - m,
            w: r.w + 2.0 * m,
            h: r.h + 2.0 * m,
        }
        .contains(p)
    }

    pub fn draw(&self, ui: &mut Ui, scale: f32, mouse: Vec2) {
        let r = self.rect(scale);
        ui.rect(r.x - scale, r.y - scale, r.w + 2.0 * scale, r.h + 2.0 * scale, MENU_BORDER);
        ui.rect(r.x, r.y, r.w, r.h, MENU_FILL);
        ui.rect(r.x, r.y, r.w, Self::header_height(scale) - scale, MENU_HEADER);
        ui.text(r.x + 6.0 * scale, r.y + 2.5 * scale, Self::TITLE, scale, hex(0x9a8f78));
        let hovered = self.choice_at(mouse, scale);
        for (i, choice) in self.choices.iter().enumerate() {
            let row = self.row(i, scale);
            if hovered == Some(i) {
                ui.rect(row.x, row.y, row.w, row.h, MENU_HOVER);
            }
            let verb = if hovered == Some(i) { SYSTEM } else { Color::WHITE };
            choice.draw(ui, row.x + 6.0 * scale, row.y + 2.0 * scale, scale, verb);
        }
    }
}

struct Line {
    text: String,
    color: Color,
    age: f32,
}

/// The last few things that happened, shown bottom-left and faded out
/// after a while.
#[derive(Default)]
pub struct ChatLog {
    lines: VecDeque<Line>,
}

impl ChatLog {
    const MAX_LINES: usize = 7;
    /// Seconds a line stays fully visible, and how long it then takes to go.
    const HOLD: f32 = 14.0;
    const FADE: f32 = 3.0;

    pub fn say(&mut self, text: impl Into<String>, color: Color) {
        if self.lines.len() == Self::MAX_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(Line {
            text: text.into(),
            color,
            age: 0.0,
        });
    }

    /// The most recent line, however old.
    #[cfg(test)]
    pub fn last(&self) -> Option<&str> {
        self.lines.back().map(|l| l.text.as_str())
    }

    /// Every line still held, oldest first.
    #[cfg(test)]
    pub fn lines(&self) -> impl Iterator<Item = &str> {
        self.lines.iter().map(|l| l.text.as_str())
    }

    pub fn update(&mut self, dt: f32) {
        for line in &mut self.lines {
            line.age += dt;
        }
    }

    pub fn draw(&self, ui: &mut Ui, scale: f32) {
        let visible: Vec<(&Line, f32)> = self
            .lines
            .iter()
            .map(|l| (l, 1.0 - ((l.age - Self::HOLD) / Self::FADE).clamp(0.0, 1.0)))
            .filter(|(_, alpha)| *alpha > 0.0)
            .collect();
        if visible.is_empty() {
            return;
        }
        let line_h = 10.0 * scale;
        let pad = 5.0 * scale;
        let width = visible.iter().map(|(l, _)| Ui::measure_text(&l.text, scale).x).fold(0.0, f32::max);
        let height = visible.len() as f32 * line_h + pad * 2.0 - 2.0 * scale;
        let x = 10.0 * scale;
        let y = ui.screen.y - 10.0 * scale - height;
        let strongest = visible.iter().map(|(_, a)| *a).fold(0.0, f32::max);
        ui.rect(x, y, width + pad * 2.0, height, rgba(18, 16, 14, (150.0 * strongest) as u8));
        for (i, (line, alpha)) in visible.iter().enumerate() {
            let color = line.color.with_alpha((255.0 * alpha) as u8);
            ui.text(x + pad, y + pad + i as f32 * line_h, &line.text, scale, color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu() -> ContextMenu {
        let choices = vec![
            Choice::new("Greet", "Fabeth", PERSON, Action::Greet(3)),
            Choice::walk_here(ivec2(4, 5)),
            Choice::new("Examine", "Fabeth", PERSON, Action::Examine("A villager.".into())),
            Choice::cancel(),
        ];
        ContextMenu::open(vec2(300.0, 200.0), choices, vec2(640.0, 360.0), 1.0)
    }

    #[test]
    fn labels_join_verb_and_object() {
        let m = menu();
        assert_eq!(m.choices[0].label(), "Greet Fabeth");
        assert_eq!(m.choices[1].label(), "Walk here");
        assert_eq!(m.choices[3].label(), "Cancel");
    }

    #[test]
    fn each_row_picks_its_own_choice_and_the_header_picks_none() {
        let m = menu();
        for i in 0..m.choices.len() {
            assert_eq!(m.choice_at(m.row_center(i, 1.0), 1.0), Some(i));
        }
        let r = m.rect(1.0);
        assert_eq!(m.choice_at(vec2(r.x + r.w * 0.5, r.y + 3.0), 1.0), None, "the title row is not a choice");
        assert_eq!(m.choice_at(vec2(r.x - 5.0, r.y + 30.0), 1.0), None);
        assert!(!m.abandoned_by(vec2(r.x - 5.0, r.y + 30.0), 1.0), "just outside is still close");
        assert!(m.abandoned_by(vec2(r.x - 80.0, r.y + 30.0), 1.0));
    }

    #[test]
    fn menus_stay_on_the_screen() {
        let screen = vec2(640.0, 360.0);
        for at in [vec2(0.0, 0.0), vec2(639.0, 359.0), vec2(639.0, 0.0), vec2(0.0, 359.0)] {
            for scale in [1.0, 2.0] {
                let m = ContextMenu::open(at, menu().choices, screen, scale);
                let r = m.rect(scale);
                assert!(r.x >= 0.0 && r.y >= 0.0, "menu at {at} starts off screen");
                assert!(r.x + r.w <= screen.x && r.y + r.h <= screen.y, "menu at {at} runs off screen");
            }
        }
    }

    #[test]
    fn the_chat_log_keeps_only_the_latest_lines() {
        let mut chat = ChatLog::default();
        assert_eq!(chat.last(), None);
        for i in 0..20 {
            chat.say(format!("line {i}"), PLAIN);
        }
        assert_eq!(chat.last(), Some("line 19"));
        assert_eq!(chat.lines().count(), ChatLog::MAX_LINES);
        assert_eq!(chat.lines().next(), Some("line 13"));
        chat.update(100.0);
        assert_eq!(chat.last(), Some("line 19"), "old lines fade from view but are remembered");
    }
}
