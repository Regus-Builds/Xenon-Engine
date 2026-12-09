//! Minimap, world map and on-screen text.

use xenon::color::{hex, rgba, Color};
use xenon::math::*;
use xenon::render::{Renderer, TextureFilter, TextureId, Ui};
use xenon::world::chunk::flags;
use xenon::world::{Terrain, WorldGen};

/// Tiles from the centre of the minimap to its edge.
pub const MINIMAP_RADIUS: i32 = 48;
const MINIMAP_TEXELS: u32 = (MINIMAP_RADIUS * 2) as u32;

const PANEL: Color = rgba(18, 16, 14, 215);
const BORDER: Color = hex(0x5a4a34);
const TEXT: Color = hex(0xf4e9c8);
const GOLD: Color = hex(0xffd23f);

pub struct Hud {
    minimap: TextureId,
    minimap_pixels: Vec<u8>,
    minimap_center: IVec2,
    minimap_age: f32,
    world_map: TextureId,
    world_map_size: Vec2,
}

/// Screen rectangle: x, y, width, height.
#[derive(Clone, Copy)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, p: Vec2) -> bool {
        p.x >= self.x && p.y >= self.y && p.x < self.x + self.w && p.y < self.y + self.h
    }
}

impl Hud {
    pub fn new(renderer: &mut Renderer, gen: &WorldGen) -> Self {
        let minimap_pixels = vec![0u8; (MINIMAP_TEXELS * MINIMAP_TEXELS * 4) as usize];
        let minimap = renderer.create_texture(MINIMAP_TEXELS, MINIMAP_TEXELS, &minimap_pixels, TextureFilter::Nearest);
        let (w, h, pixels) = gen.overview().render_map();
        let world_map = renderer.create_texture(w, h, &pixels, TextureFilter::Linear);
        Hud {
            minimap,
            minimap_pixels,
            minimap_center: IVec2::MIN,
            minimap_age: f32::INFINITY,
            world_map,
            world_map_size: vec2(w as f32, h as f32),
        }
    }

    /// Redraws the minimap texture when the player has moved to another
    /// tile (or now and then, to pick up newly loaded chunks).
    pub fn update_minimap(&mut self, renderer: &mut Renderer, terrain: &Terrain, center: IVec2, dt: f32) {
        self.minimap_age += dt;
        if center == self.minimap_center && self.minimap_age < 0.75 {
            return;
        }
        self.minimap_center = center;
        self.minimap_age = 0.0;
        let n = MINIMAP_TEXELS as i32;
        for pz in 0..n {
            for px in 0..n {
                let (tx, tz) = (center.x - MINIMAP_RADIUS + px, center.y - MINIMAP_RADIUS + pz);
                let color = match terrain.tile(tx, tz) {
                    None => [24, 26, 30],
                    Some(t) if t.has(flags::WATER) => [52, 104, 160],
                    Some(t) => {
                        let mut c = t.color;
                        if t.has(flags::PROP) && !t.is_walkable() {
                            // Trees and boulders read as darker specks.
                            c = [c[0] / 2, (c[1] as u16 * 3 / 5) as u8, c[2] / 2];
                        } else if t.has(flags::STEEP) {
                            c = [(c[0] as u16 * 3 / 4) as u8, (c[1] as u16 * 3 / 4) as u8, (c[2] as u16 * 3 / 4) as u8];
                        } else if (tx + tz) & 1 == 0 {
                            // A faint checker makes the tile grid readable.
                            c = [c[0].saturating_add(6), c[1].saturating_add(6), c[2].saturating_add(6)];
                        }
                        c
                    }
                };
                let i = ((pz * n + px) * 4) as usize;
                self.minimap_pixels[i..i + 3].copy_from_slice(&color);
                self.minimap_pixels[i + 3] = 255;
            }
        }
        renderer.update_texture(self.minimap, &self.minimap_pixels);
    }

    pub fn minimap_rect(screen: Vec2, scale: f32) -> Rect {
        let size = MINIMAP_TEXELS as f32 * 2.0 * scale;
        Rect {
            x: screen.x - size - 14.0 * scale,
            y: 14.0 * scale,
            w: size,
            h: size,
        }
    }

    /// The tile under a screen position, if it is over the minimap.
    pub fn minimap_tile_at(&self, screen: Vec2, scale: f32, p: Vec2) -> Option<IVec2> {
        let r = Self::minimap_rect(screen, scale);
        if !r.contains(p) || self.minimap_center == IVec2::MIN {
            return None;
        }
        let texel = r.w / MINIMAP_TEXELS as f32;
        let tx = ((p.x - r.x) / texel).floor() as i32 - MINIMAP_RADIUS;
        let tz = ((p.y - r.y) / texel).floor() as i32 - MINIMAP_RADIUS;
        Some(self.minimap_center + ivec2(tx, tz))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_minimap(
        &self,
        ui: &mut Ui,
        scale: f32,
        player: Vec3,
        player_yaw: f32,
        camera_yaw: f32,
        others: impl Iterator<Item = Vec3>,
        destination: Option<IVec2>,
    ) {
        let r = Self::minimap_rect(ui.screen, scale);
        let b = 3.0 * scale;
        ui.rect(r.x - b, r.y - b, r.w + 2.0 * b, r.h + 2.0 * b, BORDER);
        ui.image(self.minimap, r.x, r.y, r.w, r.h, Color::WHITE);

        let texel = r.w / MINIMAP_TEXELS as f32;
        let origin = vec2(
            (self.minimap_center.x - MINIMAP_RADIUS) as f32,
            (self.minimap_center.y - MINIMAP_RADIUS) as f32,
        );
        let to_screen = |world: Vec2| vec2(r.x, r.y) + (world - origin) * texel;
        let dot = |ui: &mut Ui, world: Vec2, size: f32, color: Color| {
            let p = to_screen(world);
            if r.contains(p) {
                ui.rect(p.x - size * 0.5 - 1.0, p.y - size * 0.5 - 1.0, size + 2.0, size + 2.0, Color::BLACK);
                ui.rect(p.x - size * 0.5, p.y - size * 0.5, size, size, color);
            }
        };
        for other in others {
            dot(ui, other.xz(), 3.0 * scale, GOLD);
        }
        if let Some(d) = destination {
            let p = to_screen(vec2(d.x as f32 + 0.5, d.y as f32 + 0.5));
            if r.contains(p) {
                // A little red flag, as the classics do.
                ui.rect(p.x - scale, p.y - 6.0 * scale, 1.5 * scale, 7.0 * scale, Color::BLACK);
                ui.rect(p.x, p.y - 6.0 * scale, 4.0 * scale, 3.0 * scale, hex(0xe02020));
            }
        }

        // The player: an arrow pointing the way they face.
        let p = to_screen(player.xz());
        let f = vec2(player_yaw.sin(), player_yaw.cos());
        let side = vec2(-f.y, f.x);
        let s = 5.0 * scale;
        ui.triangle(p + f * (s + 1.5), p - f * s * 0.7 + side * (s * 0.75 + 1.0), p - f * s * 0.7 - side * (s * 0.75 + 1.0), Color::BLACK);
        ui.triangle(p + f * s, p - f * s * 0.6 + side * s * 0.6, p - f * s * 0.6 - side * s * 0.6, Color::WHITE);

        // The camera's field of view, as two faint lines.
        let look = vec2(-camera_yaw.sin(), -camera_yaw.cos());
        for a in [-0.45f32, 0.45] {
            let (sn, cs) = a.sin_cos();
            let d = vec2(look.x * cs - look.y * sn, look.x * sn + look.y * cs);
            ui.line(p + d * 8.0 * scale, p + d * 26.0 * scale, scale, rgba(255, 255, 255, 110));
        }

        // Compass.
        ui.text_centered(r.x + r.w * 0.5, r.y + 3.0 * scale, "N", 1.0 * scale, TEXT);
    }

    /// Draws the whole-world map over the middle of the screen.
    pub fn draw_world_map(&self, ui: &mut Ui, scale: f32, world_tiles: Vec2, player: Vec3, title: &str) {
        let screen = ui.screen;
        ui.rect(0.0, 0.0, screen.x, screen.y, rgba(0, 0, 0, 205));
        let margin = 60.0 * scale;
        let fit = ((screen.x - margin * 2.0) / self.world_map_size.x).min((screen.y - margin * 2.0) / self.world_map_size.y);
        let size = self.world_map_size * fit;
        let pos = (screen - size) * 0.5;
        let b = 4.0 * scale;
        ui.rect(pos.x - b, pos.y - b, size.x + 2.0 * b, size.y + 2.0 * b, BORDER);
        ui.image(self.world_map, pos.x, pos.y, size.x, size.y, Color::WHITE);

        let p = pos + player.xz() / world_tiles * size;
        let s = 4.0 * scale;
        ui.rect(p.x - s - 1.0, p.y - s - 1.0, 2.0 * s + 2.0, 2.0 * s + 2.0, Color::BLACK);
        ui.rect(p.x - s, p.y - s, 2.0 * s, 2.0 * s, hex(0xff3030));
        ui.text_shadowed(p.x + s + 4.0, p.y - 4.0 * scale, "You", scale, Color::WHITE);

        ui.text_centered(screen.x * 0.5, pos.y - 26.0 * scale, title, 2.0 * scale, TEXT);
        ui.text_centered(screen.x * 0.5, pos.y + size.y + 10.0 * scale, "Press M to close", scale, TEXT);
    }

    /// A translucent panel of text lines anchored at its top-left corner.
    /// Returns the y coordinate of its bottom edge.
    pub fn text_panel(ui: &mut Ui, x: f32, y: f32, scale: f32, lines: &[String]) -> f32 {
        let line_h = 10.0 * scale;
        let width = lines.iter().map(|l| Ui::measure_text(l, scale).x).fold(0.0, f32::max);
        let pad = 6.0 * scale;
        let height = lines.len() as f32 * line_h + pad * 2.0 - 2.0 * scale;
        ui.rect(x, y, width + pad * 2.0, height, PANEL);
        for (i, line) in lines.iter().enumerate() {
            ui.text(x + pad, y + pad + i as f32 * line_h, line, scale, TEXT);
        }
        y + height
    }

    pub fn destroy(&mut self, renderer: &mut Renderer) {
        renderer.destroy_texture(self.minimap);
        renderer.destroy_texture(self.world_map);
    }
}
