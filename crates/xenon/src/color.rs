//! 8-bit sRGB colours and the handful of operations low-poly art needs.
//!
//! Everything in the engine is vertex coloured - there are no textures on 3D
//! geometry - so colours are authored as plain sRGB bytes and converted to
//! linear light inside the shaders.

/// An sRGB colour with straight alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

/// Shorthand for an opaque colour.
#[inline]
pub const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color { r, g, b, a: 255 }
}

/// Shorthand for a colour with alpha.
#[inline]
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color { r, g, b, a }
}

/// Opaque colour from a `0xRRGGBB` literal.
#[inline]
pub const fn hex(v: u32) -> Color {
    Color {
        r: ((v >> 16) & 0xff) as u8,
        g: ((v >> 8) & 0xff) as u8,
        b: (v & 0xff) as u8,
        a: 255,
    }
}

impl Color {
    pub const WHITE: Color = rgb(255, 255, 255);
    pub const BLACK: Color = rgb(0, 0, 0);
    pub const TRANSPARENT: Color = rgba(0, 0, 0, 0);

    #[inline]
    pub const fn to_array(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }

    #[inline]
    pub const fn from_array(c: [u8; 4]) -> Color {
        Color {
            r: c[0],
            g: c[1],
            b: c[2],
            a: c[3],
        }
    }

    #[inline]
    pub const fn with_alpha(self, a: u8) -> Color {
        Color { a, ..self }
    }

    /// Components as floats in `[0, 1]` (still sRGB encoded).
    #[inline]
    pub fn to_f32(self) -> [f32; 4] {
        [
            self.r as f32 / 255.0,
            self.g as f32 / 255.0,
            self.b as f32 / 255.0,
            self.a as f32 / 255.0,
        ]
    }

    /// Builds a colour from float components in `[0, 1]` (sRGB encoded).
    #[inline]
    pub fn from_f32(c: [f32; 4]) -> Color {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        Color {
            r: q(c[0]),
            g: q(c[1]),
            b: q(c[2]),
            a: q(c[3]),
        }
    }

    /// Linear-light RGBA, for values passed straight to shaders as uniforms.
    pub fn to_linear(self) -> [f32; 4] {
        let f = |v: u8| srgb_to_linear(v as f32 / 255.0);
        [f(self.r), f(self.g), f(self.b), self.a as f32 / 255.0]
    }

    /// Blends towards `other` by `t` in `[0, 1]` (in sRGB space, which is
    /// what you want for palette work).
    pub fn lerp(self, other: Color, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        let m = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * t + 0.5) as u8;
        Color {
            r: m(self.r, other.r),
            g: m(self.g, other.g),
            b: m(self.b, other.b),
            a: m(self.a, other.a),
        }
    }

    /// Scales brightness. `1.0` is unchanged, `0.0` is black, values above
    /// one brighten (clamped).
    pub fn scale(self, k: f32) -> Color {
        let m = |a: u8| (a as f32 * k).clamp(0.0, 255.0) as u8;
        Color {
            r: m(self.r),
            g: m(self.g),
            b: m(self.b),
            a: self.a,
        }
    }

    /// Lightens (`amount > 0`) towards white or darkens (`amount < 0`)
    /// towards black. `amount` is in `[-1, 1]`.
    pub fn shade(self, amount: f32) -> Color {
        if amount >= 0.0 {
            self.lerp(Color::WHITE.with_alpha(self.a), amount)
        } else {
            self.lerp(Color::BLACK.with_alpha(self.a), -amount)
        }
    }

    /// Converts to hue (`[0, 1)`), saturation and lightness.
    pub fn to_hsl(self) -> (f32, f32, f32) {
        let [r, g, b, _] = self.to_f32();
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let l = (max + min) * 0.5;
        let d = max - min;
        if d < 1e-6 {
            return (0.0, 0.0, l);
        }
        let s = d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6);
        let h = if max == r {
            ((g - b) / d).rem_euclid(6.0)
        } else if max == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        } / 6.0;
        (h.rem_euclid(1.0), s.clamp(0.0, 1.0), l)
    }

    /// Builds an opaque colour from hue (`[0, 1)`, wraps), saturation and
    /// lightness.
    pub fn from_hsl(h: f32, s: f32, l: f32) -> Color {
        let h = h.rem_euclid(1.0) * 6.0;
        let s = s.clamp(0.0, 1.0);
        let l = l.clamp(0.0, 1.0);
        let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
        let x = c * (1.0 - (h % 2.0 - 1.0).abs());
        let (r, g, b) = match h as u32 {
            0 => (c, x, 0.0),
            1 => (x, c, 0.0),
            2 => (0.0, c, x),
            3 => (0.0, x, c),
            4 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        let m = l - c * 0.5;
        Color::from_f32([r + m, g + m, b + m, 1.0])
    }

    /// Shifts hue, saturation and lightness by the given deltas. Handy for
    /// giving every tree or tile a slightly different tone.
    pub fn adjust_hsl(self, dh: f32, ds: f32, dl: f32) -> Color {
        let (h, s, l) = self.to_hsl();
        Color::from_hsl(h + dh, s + ds, l + dl).with_alpha(self.a)
    }
}

impl From<[u8; 3]> for Color {
    fn from(c: [u8; 3]) -> Self {
        rgb(c[0], c[1], c[2])
    }
}

impl From<[u8; 4]> for Color {
    fn from(c: [u8; 4]) -> Self {
        Color::from_array(c)
    }
}

/// Exact sRGB transfer function (decode).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact sRGB transfer function (encode).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_and_arrays_round_trip() {
        let c = hex(0x3a7f12);
        assert_eq!(c, rgb(0x3a, 0x7f, 0x12));
        assert_eq!(Color::from_array(c.to_array()), c);
        assert_eq!(Color::from_f32(c.to_f32()), c);
    }

    #[test]
    fn hsl_round_trips_within_one_step() {
        for &c in &[
            rgb(200, 30, 30),
            rgb(30, 200, 60),
            rgb(20, 40, 220),
            rgb(128, 128, 128),
            rgb(250, 240, 10),
            rgb(77, 131, 59),
        ] {
            let (h, s, l) = c.to_hsl();
            let back = Color::from_hsl(h, s, l);
            for (a, b) in c.to_array().iter().zip(back.to_array()) {
                assert!((*a as i32 - b as i32).abs() <= 1, "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn shade_and_lerp_hit_their_endpoints() {
        let c = rgb(100, 150, 200);
        assert_eq!(c.shade(1.0), Color::WHITE);
        assert_eq!(c.shade(-1.0), Color::BLACK);
        assert_eq!(c.shade(0.0), c);
        assert_eq!(c.lerp(Color::BLACK, 0.0), c);
        assert_eq!(c.lerp(Color::BLACK, 1.0), Color::BLACK);
    }

    #[test]
    fn srgb_transfer_is_invertible() {
        for i in 0..=255 {
            let c = i as f32 / 255.0;
            assert!((linear_to_srgb(srgb_to_linear(c)) - c).abs() < 1e-4);
        }
    }
}
