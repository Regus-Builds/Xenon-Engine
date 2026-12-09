//! Keyboard and mouse state, sampled once per frame.

use crate::math::*;
use std::collections::HashSet;

pub use winit::keyboard::KeyCode;

/// A mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

impl MouseButton {
    fn index(self) -> usize {
        self as usize
    }
}

/// Input state for the current frame.
///
/// "Down" is the held state; "pressed" and "released" are true only on the
/// frame the change happened. The window loop feeds it real events; tests
/// and headless tools can feed it synthetic ones with the `inject_*`
/// methods.
#[derive(Clone, Debug, Default)]
pub struct Input {
    keys_down: HashSet<KeyCode>,
    keys_pressed: HashSet<KeyCode>,
    keys_released: HashSet<KeyCode>,
    buttons_down: [bool; 3],
    buttons_pressed: [bool; 3],
    buttons_released: [bool; 3],
    /// Where each button went down, to tell clicks from drags.
    press_position: [Vec2; 3],
    drag_distance: [f32; 3],
    mouse: Vec2,
    mouse_delta: Vec2,
    mouse_inside: bool,
    scroll: f32,
    text: String,
}

/// How far (in pixels) the pointer may travel between press and release
/// for the gesture to still count as a click.
pub const CLICK_SLOP: f32 = 5.0;

impl Input {
    pub fn key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    pub fn key_pressed(&self, key: KeyCode) -> bool {
        self.keys_pressed.contains(&key)
    }

    pub fn key_released(&self, key: KeyCode) -> bool {
        self.keys_released.contains(&key)
    }

    /// `+1`, `-1` or `0` depending on which of two keys is held.
    pub fn axis(&self, negative: KeyCode, positive: KeyCode) -> f32 {
        (self.key_down(positive) as i32 - self.key_down(negative) as i32) as f32
    }

    pub fn shift(&self) -> bool {
        self.key_down(KeyCode::ShiftLeft) || self.key_down(KeyCode::ShiftRight)
    }

    pub fn ctrl(&self) -> bool {
        self.key_down(KeyCode::ControlLeft) || self.key_down(KeyCode::ControlRight)
    }

    pub fn button_down(&self, button: MouseButton) -> bool {
        self.buttons_down[button.index()]
    }

    pub fn button_pressed(&self, button: MouseButton) -> bool {
        self.buttons_pressed[button.index()]
    }

    pub fn button_released(&self, button: MouseButton) -> bool {
        self.buttons_released[button.index()]
    }

    /// True on the frame a button is released without the pointer having
    /// moved far since it was pressed - a click rather than a drag.
    pub fn clicked(&self, button: MouseButton) -> bool {
        let i = button.index();
        self.buttons_released[i] && self.drag_distance[i] <= CLICK_SLOP
    }

    /// True while a button is held and the pointer has moved far enough
    /// from where it went down to count as a drag.
    pub fn dragging(&self, button: MouseButton) -> bool {
        let i = button.index();
        self.buttons_down[i] && self.drag_distance[i] > CLICK_SLOP
    }

    /// Pointer position in pixels from the top-left of the window.
    pub fn mouse_position(&self) -> Vec2 {
        self.mouse
    }

    /// Pointer movement since the previous frame, in pixels.
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Whether the pointer is over the window.
    pub fn mouse_inside(&self) -> bool {
        self.mouse_inside
    }

    /// Scroll wheel movement this frame, in notches (positive = away from
    /// the user).
    pub fn scroll(&self) -> f32 {
        self.scroll
    }

    /// Text typed this frame.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Clears the per-frame state. The application loop calls this after
    /// every update.
    pub fn end_frame(&mut self) {
        self.keys_pressed.clear();
        self.keys_released.clear();
        self.buttons_pressed = [false; 3];
        self.buttons_released = [false; 3];
        self.mouse_delta = Vec2::ZERO;
        self.scroll = 0.0;
        self.text.clear();
    }

    /// Releases everything, for when the window loses focus.
    pub fn release_all(&mut self) {
        for key in self.keys_down.drain() {
            self.keys_released.insert(key);
        }
        for i in 0..3 {
            if self.buttons_down[i] {
                self.buttons_down[i] = false;
                // Not a click: nobody let go on purpose.
                self.drag_distance[i] = f32::INFINITY;
                self.buttons_released[i] = true;
            }
        }
    }

    // --- Event injection ---------------------------------------------------

    pub fn inject_key(&mut self, key: KeyCode, down: bool) {
        if down {
            if self.keys_down.insert(key) {
                self.keys_pressed.insert(key);
            }
        } else if self.keys_down.remove(&key) {
            self.keys_released.insert(key);
        }
    }

    pub fn inject_button(&mut self, button: MouseButton, down: bool) {
        let i = button.index();
        if down && !self.buttons_down[i] {
            self.buttons_down[i] = true;
            self.buttons_pressed[i] = true;
            self.press_position[i] = self.mouse;
            self.drag_distance[i] = 0.0;
        } else if !down && self.buttons_down[i] {
            self.buttons_down[i] = false;
            self.buttons_released[i] = true;
        }
    }

    pub fn inject_mouse_move(&mut self, position: Vec2) {
        if self.mouse_inside {
            self.mouse_delta += position - self.mouse;
        }
        self.mouse = position;
        self.mouse_inside = true;
        for i in 0..3 {
            if self.buttons_down[i] {
                let d = position.distance(self.press_position[i]);
                self.drag_distance[i] = self.drag_distance[i].max(d);
            }
        }
    }

    pub fn inject_mouse_left(&mut self) {
        self.mouse_inside = false;
    }

    pub fn inject_scroll(&mut self, notches: f32) {
        self.scroll += notches;
    }

    pub fn inject_text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Presses and releases a button at a position within one frame.
    pub fn inject_click(&mut self, button: MouseButton, position: Vec2) {
        self.inject_mouse_move(position);
        self.inject_button(button, true);
        self.inject_button(button, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_report_edges_for_one_frame() {
        let mut i = Input::default();
        i.inject_key(KeyCode::KeyW, true);
        assert!(i.key_down(KeyCode::KeyW) && i.key_pressed(KeyCode::KeyW));
        // Key repeat does not re-trigger "pressed".
        i.end_frame();
        i.inject_key(KeyCode::KeyW, true);
        assert!(i.key_down(KeyCode::KeyW) && !i.key_pressed(KeyCode::KeyW));
        assert_eq!(i.axis(KeyCode::KeyS, KeyCode::KeyW), 1.0);
        i.inject_key(KeyCode::KeyW, false);
        assert!(!i.key_down(KeyCode::KeyW) && i.key_released(KeyCode::KeyW));
        i.end_frame();
        assert!(!i.key_released(KeyCode::KeyW));
    }

    #[test]
    fn clicks_and_drags_are_told_apart() {
        let mut i = Input::default();
        i.inject_click(MouseButton::Left, vec2(100.0, 80.0));
        assert!(i.clicked(MouseButton::Left));
        i.end_frame();
        assert!(!i.clicked(MouseButton::Left));

        i.inject_button(MouseButton::Right, true);
        i.inject_mouse_move(vec2(140.0, 80.0));
        assert!(i.dragging(MouseButton::Right));
        assert_eq!(i.mouse_delta(), vec2(40.0, 0.0));
        // Returning to the start does not turn the drag back into a click.
        i.inject_mouse_move(vec2(100.0, 80.0));
        i.inject_button(MouseButton::Right, false);
        assert!(i.button_released(MouseButton::Right) && !i.clicked(MouseButton::Right));
    }

    #[test]
    fn losing_focus_releases_without_clicking() {
        let mut i = Input::default();
        i.inject_mouse_move(vec2(5.0, 5.0));
        i.inject_button(MouseButton::Left, true);
        i.inject_key(KeyCode::ShiftLeft, true);
        assert!(i.shift());
        i.end_frame();
        i.release_all();
        assert!(!i.shift() && !i.button_down(MouseButton::Left));
        assert!(!i.clicked(MouseButton::Left));
    }
}
