//! Immediate-mode 3D drawing: unlit, alpha-blended triangles in world space.
//!
//! Use it for click markers, tile highlights, path previews and debug
//! shapes. The batch is rebuilt every frame.

use crate::color::Color;
use crate::math::*;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ImmediateVertex {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// A batch of world-space triangles drawn on top of the scene (depth
/// tested, not depth written).
#[derive(Default)]
pub struct Immediate3d {
    pub(crate) vertices: Vec<ImmediateVertex>,
}

impl Immediate3d {
    pub fn clear(&mut self) {
        self.vertices.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    #[inline]
    fn push(&mut self, p: Vec3, c: Color) {
        self.vertices.push(ImmediateVertex {
            pos: p.to_array(),
            color: c.to_array(),
        });
    }

    pub fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: Color) {
        self.push(a, color);
        self.push(b, color);
        self.push(c, color);
    }

    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Color) {
        self.tri(a, b, c, color);
        self.tri(a, c, d, color);
    }

    /// A line drawn as a ribbon `width` units wide that faces `eye`.
    pub fn line(&mut self, a: Vec3, b: Vec3, width: f32, color: Color, eye: Vec3) {
        let dir = b - a;
        let mut side = dir.cross(eye - (a + b) * 0.5).normalize_or_zero();
        if side == Vec3::ZERO {
            side = dir.cross(Vec3::Y).normalize_or_zero();
        }
        let s = side * (width * 0.5);
        self.quad(a - s, a + s, b + s, b - s, color);
    }

    /// A flat ring in the XZ plane.
    pub fn ring(&mut self, center: Vec3, inner: f32, outer: f32, segments: u32, color: Color) {
        let n = segments.max(3);
        let at = |i: u32, r: f32| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            center + vec3(a.cos() * r, 0.0, a.sin() * r)
        };
        for i in 0..n {
            let j = (i + 1) % n;
            self.quad(at(i, inner), at(i, outer), at(j, outer), at(j, inner), color);
        }
    }

    /// A flat disc in the XZ plane.
    pub fn disc(&mut self, center: Vec3, radius: f32, segments: u32, color: Color) {
        let n = segments.max(3);
        let at = |i: u32| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            center + vec3(a.cos() * radius, 0.0, a.sin() * radius)
        };
        for i in 0..n {
            self.tri(center, at(i), at((i + 1) % n), color);
        }
    }

    /// The wireframe of a box, drawn with ribbons.
    pub fn wire_box(&mut self, b: &Aabb, width: f32, color: Color, eye: Vec3) {
        let c = b.corners();
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(c[i], c[j], width, color, eye);
        }
    }
}
