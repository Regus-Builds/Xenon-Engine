//! Immediate-mode 2D drawing for HUDs, menus and maps.
//!
//! Coordinates are pixels with the origin in the top-left corner. Text uses
//! a built-in 8x8 pixel font, which suits the chunky look and needs no font
//! files. The batch is rebuilt every frame.

use super::TextureId;
use crate::color::Color;
use crate::math::*;
use bytemuck::{Pod, Zeroable};
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

/// Width and height of one glyph cell in the font atlas, in pixels.
pub const GLYPH_SIZE: f32 = 8.0;
pub(crate) const ATLAS_W: u32 = 128;
pub(crate) const ATLAS_H: u32 = 64;

/// Builds the RGBA font atlas: 16 x 8 glyph cells of 8 x 8 pixels covering
/// ASCII. Cell 0 is solid white and is used for untextured shapes.
pub(crate) fn build_font_atlas() -> Vec<u8> {
    let mut px = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
    for (code, glyph) in font8x8::legacy::BASIC_LEGACY.iter().enumerate() {
        let cx = (code % 16) as u32 * 8;
        let cy = (code / 16) as u32 * 8;
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..8u32 {
                let on = code == 0 || (bits >> col) & 1 == 1;
                let o = (((cy + row as u32) * ATLAS_W + cx + col) * 4) as usize;
                px[o..o + 4].copy_from_slice(&[255, 255, 255, if on { 255 } else { 0 }]);
            }
        }
    }
    px
}

/// A batch of 2D shapes, text and images.
pub struct Ui {
    pub(crate) vertices: Vec<UiVertex>,
    pub(crate) commands: Vec<(Option<TextureId>, Range<u32>)>,
    /// Size of the drawing surface in pixels, set by the engine each frame.
    pub screen: Vec2,
}

impl Default for Ui {
    fn default() -> Self {
        Ui {
            vertices: Vec::new(),
            commands: Vec::new(),
            screen: vec2(1280.0, 720.0),
        }
    }
}

/// UV of the centre of the solid white atlas cell.
const WHITE_UV: [f32; 2] = [4.0 / ATLAS_W as f32, 4.0 / ATLAS_H as f32];

impl Ui {
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.commands.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    fn begin(&mut self, texture: Option<TextureId>) -> u32 {
        let start = self.vertices.len() as u32;
        match self.commands.last_mut() {
            Some((t, _)) if *t == texture => {}
            _ => self.commands.push((texture, start..start)),
        }
        start
    }

    fn end(&mut self) {
        let end = self.vertices.len() as u32;
        if let Some((_, r)) = self.commands.last_mut() {
            r.end = end;
        }
    }

    #[inline]
    fn v(&mut self, x: f32, y: f32, uv: [f32; 2], c: Color) {
        self.vertices.push(UiVertex {
            pos: [x, y],
            uv,
            color: c.to_array(),
        });
    }

    fn quad_uv(&mut self, texture: Option<TextureId>, x: f32, y: f32, w: f32, h: f32, uv0: [f32; 2], uv1: [f32; 2], c: Color) {
        self.begin(texture);
        self.v(x, y, uv0, c);
        self.v(x, y + h, [uv0[0], uv1[1]], c);
        self.v(x + w, y + h, uv1, c);
        self.v(x, y, uv0, c);
        self.v(x + w, y + h, uv1, c);
        self.v(x + w, y, [uv1[0], uv0[1]], c);
        self.end();
    }

    /// A filled rectangle.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color) {
        self.quad_uv(None, x, y, w, h, WHITE_UV, WHITE_UV, color);
    }

    /// The outline of a rectangle, drawn inside its bounds.
    pub fn rect_outline(&mut self, x: f32, y: f32, w: f32, h: f32, thickness: f32, color: Color) {
        let t = thickness;
        self.rect(x, y, w, t, color);
        self.rect(x, y + h - t, w, t, color);
        self.rect(x, y + t, t, h - 2.0 * t, color);
        self.rect(x + w - t, y + t, t, h - 2.0 * t, color);
    }

    /// A filled triangle.
    pub fn triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, color: Color) {
        self.begin(None);
        self.v(a.x, a.y, WHITE_UV, color);
        self.v(b.x, b.y, WHITE_UV, color);
        self.v(c.x, c.y, WHITE_UV, color);
        self.end();
    }

    /// A straight line of the given thickness.
    pub fn line(&mut self, a: Vec2, b: Vec2, thickness: f32, color: Color) {
        let d = (b - a).normalize_or_zero();
        let n = vec2(-d.y, d.x) * (thickness * 0.5);
        self.triangle(a - n, a + n, b + n, color);
        self.triangle(a - n, b + n, b - n, color);
    }

    /// Draws a texture stretched over a rectangle.
    pub fn image(&mut self, texture: TextureId, x: f32, y: f32, w: f32, h: f32, tint: Color) {
        self.quad_uv(Some(texture), x, y, w, h, [0.0, 0.0], [1.0, 1.0], tint);
    }

    /// Draws part of a texture (`uv0..uv1`, in `0..1` texture coordinates)
    /// stretched over a rectangle.
    pub fn image_region(&mut self, texture: TextureId, x: f32, y: f32, w: f32, h: f32, uv0: Vec2, uv1: Vec2, tint: Color) {
        self.quad_uv(Some(texture), x, y, w, h, uv0.to_array(), uv1.to_array(), tint);
    }

    /// Size in pixels that `text` occupies at the given scale. Handles
    /// multiple lines.
    pub fn measure_text(text: &str, scale: f32) -> Vec2 {
        let mut width = 0usize;
        let mut lines = 0usize;
        for line in text.split('\n') {
            width = width.max(line.chars().count());
            lines += 1;
        }
        vec2(width as f32, lines as f32) * GLYPH_SIZE * scale
    }

    /// Draws text with its top-left corner at `(x, y)`. `scale` multiplies
    /// the 8-pixel glyphs; whole numbers keep them crisp. Characters outside
    /// ASCII are drawn as `?`.
    pub fn text(&mut self, x: f32, y: f32, text: &str, scale: f32, color: Color) {
        let size = GLYPH_SIZE * scale;
        let (mut cx, mut cy) = (x.round(), y.round());
        for ch in text.chars() {
            if ch == '\n' {
                cx = x.round();
                cy += size;
                continue;
            }
            let code = if (ch as u32) < 128 { ch as u32 } else { '?' as u32 };
            if code > 32 {
                let u = (code % 16) as f32 * 8.0 / ATLAS_W as f32;
                let v = (code / 16) as f32 * 8.0 / ATLAS_H as f32;
                let du = 8.0 / ATLAS_W as f32;
                let dv = 8.0 / ATLAS_H as f32;
                self.quad_uv(None, cx, cy, size, size, [u, v], [u + du, v + dv], color);
            }
            cx += size;
        }
    }

    /// Text with a one-pixel drop shadow, readable over any background.
    pub fn text_shadowed(&mut self, x: f32, y: f32, text: &str, scale: f32, color: Color) {
        self.text(x + scale, y + scale, text, scale, Color::BLACK.with_alpha(((color.a as u32 * 200) / 255) as u8));
        self.text(x, y, text, scale, color);
    }

    /// Text horizontally centred on `cx`.
    pub fn text_centered(&mut self, cx: f32, y: f32, text: &str, scale: f32, color: Color) {
        let w = Self::measure_text(text, scale).x;
        self.text_shadowed(cx - w * 0.5, y, text, scale, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_has_a_white_cell_and_real_glyphs() {
        let px = build_font_atlas();
        assert_eq!(px.len(), (ATLAS_W * ATLAS_H * 4) as usize);
        // Cell 0 is solid.
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(px[((y * ATLAS_W + x) * 4 + 3) as usize], 255);
            }
        }
        // 'A' has some lit and some unlit pixels.
        let (cx, cy) = (('A' as u32 % 16) * 8, ('A' as u32 / 16) * 8);
        let lit = (0..64)
            .filter(|i| px[(((cy + i / 8) * ATLAS_W + cx + i % 8) * 4 + 3) as usize] == 255)
            .count();
        assert!(lit > 10 && lit < 50, "'A' has {lit} lit pixels");
        // Space is empty.
        let (cx, cy) = ((' ' as u32 % 16) * 8, (' ' as u32 / 16) * 8);
        assert!((0..64).all(|i| px[(((cy + i / 8) * ATLAS_W + cx + i % 8) * 4 + 3) as usize] == 0));
    }

    #[test]
    fn batches_split_on_texture_changes_only() {
        let mut ui = Ui::default();
        ui.rect(0.0, 0.0, 10.0, 10.0, Color::WHITE);
        ui.text(0.0, 0.0, "Hi", 1.0, Color::WHITE);
        assert_eq!(ui.commands.len(), 1);
        assert_eq!(ui.commands[0].1, 0..18);
        assert_eq!(Ui::measure_text("Hello\nWorld!", 2.0), vec2(96.0, 32.0));
        // Spaces take room but emit no geometry.
        let before = ui.vertices.len();
        ui.text(0.0, 0.0, "a b", 1.0, Color::WHITE);
        assert_eq!(ui.vertices.len() - before, 12);
        ui.clear();
        assert!(ui.is_empty() && ui.commands.is_empty());
    }
}
