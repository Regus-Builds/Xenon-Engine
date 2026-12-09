//! Math helpers shared by the whole engine.
//!
//! Xenon uses a right-handed, Y-up coordinate system. One world unit is one
//! tile; tile `(x, z)` covers the square `[x, x + 1] x [z, z + 1]`. North is
//! `-Z`, east is `+X`, which makes top-down maps line up with image
//! coordinates (x to the right, z downwards).

pub use glam::{
    ivec2, ivec3, vec2, vec3, vec4, EulerRot, IVec2, IVec3, Mat3, Mat4, Quat, UVec2, Vec2, Vec3,
    Vec3Swizzles, Vec4, Vec4Swizzles,
};

/// Linear interpolation.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Hermite smoothstep, clamped to `[0, 1]`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge0 == edge1 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Inverse lerp, clamped to `[0, 1]`.
#[inline]
pub fn saturate_range(a: f32, b: f32, x: f32) -> f32 {
    if a == b {
        return if x < a { 0.0 } else { 1.0 };
    }
    ((x - a) / (b - a)).clamp(0.0, 1.0)
}

/// Wraps an angle in radians to `(-PI, PI]`.
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let mut a = a % TAU;
    if a > PI {
        a -= TAU;
    } else if a <= -PI {
        a += TAU;
    }
    a
}

/// Moves `current` towards `target` along the shortest arc by at most
/// `max_step` radians.
#[inline]
pub fn approach_angle(current: f32, target: f32, max_step: f32) -> f32 {
    let diff = wrap_angle(target - current);
    if diff.abs() <= max_step {
        target
    } else {
        wrap_angle(current + diff.signum() * max_step)
    }
}

/// Frame-rate independent exponential smoothing factor.
///
/// `sharpness` is roughly "how many times per second the remaining distance
/// is divided by e".
#[inline]
pub fn damp_factor(sharpness: f32, dt: f32) -> f32 {
    1.0 - (-sharpness * dt).exp()
}

// ---------------------------------------------------------------------------
// Hashing and deterministic random numbers
// ---------------------------------------------------------------------------

/// A fast, well-mixed 32-bit integer hash (lowbias32).
#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Hashes a 2D integer lattice point together with a seed.
#[inline]
pub fn hash2(seed: u32, x: i32, y: i32) -> u32 {
    let mut h = seed ^ 0x9e37_79b9;
    h = hash_u32(h ^ (x as u32).wrapping_mul(0x85eb_ca6b));
    h = hash_u32(h ^ (y as u32).wrapping_mul(0xc2b2_ae35));
    h
}

/// Hash of a lattice point mapped to `[0, 1)`.
#[inline]
pub fn hash2_f32(seed: u32, x: i32, y: i32) -> f32 {
    (hash2(seed, x, y) >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Folds a 64-bit seed and a stream index into a 32-bit seed. Used to derive
/// independent noise channels from one world seed.
#[inline]
pub fn derive_seed(seed: u64, stream: u32) -> u32 {
    let mut z = seed.wrapping_add((stream as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u32
}

/// Small, fast, deterministic random number generator (SplitMix64).
///
/// World generation must be reproducible across platforms, so the engine
/// never uses a system RNG for anything that affects the world.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x2545_f491_4f6c_dd1d)
    }

    /// Creates a generator from a seed and a 2D lattice point, so that
    /// per-tile or per-chunk content is independent of generation order.
    pub fn from_cell(seed: u32, x: i32, y: i32) -> Self {
        let a = hash2(seed, x, y) as u64;
        let b = hash2(seed ^ 0x5bd1_e995, y, x) as u64;
        Rng::new((a << 32) | b)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform float in `[lo, hi)`.
    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Uniform float in `[-1, 1)`.
    #[inline]
    pub fn signed(&mut self) -> f32 {
        self.f32() * 2.0 - 1.0
    }

    /// Uniform integer in `[0, n)`. Returns 0 when `n == 0`.
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            ((self.next_u32() as u64 * n as u64) >> 32) as u32
        }
    }

    /// Uniform integer in `[lo, hi]` (inclusive).
    #[inline]
    pub fn int(&mut self, lo: i32, hi: i32) -> i32 {
        debug_assert!(hi >= lo);
        lo + self.below((hi - lo + 1) as u32) as i32
    }

    /// Returns true with probability `p`.
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }

    /// Picks a random element of a non-empty slice.
    #[inline]
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u32) as usize]
    }
}

// ---------------------------------------------------------------------------
// Bounding volumes
// ---------------------------------------------------------------------------

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Aabb::EMPTY
    }
}

impl Aabb {
    /// An inverted box that any point will expand.
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn new(min: Vec3, max: Vec3) -> Self {
        Aabb { min, max }
    }

    pub fn from_points<I: IntoIterator<Item = Vec3>>(points: I) -> Self {
        let mut b = Aabb::EMPTY;
        for p in points {
            b.expand(p);
        }
        b
    }

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    #[inline]
    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn union(&self, other: &Aabb) -> Aabb {
        Aabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    pub fn contains(&self, p: Vec3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    /// The eight corners of the box.
    pub fn corners(&self) -> [Vec3; 8] {
        let (a, b) = (self.min, self.max);
        [
            vec3(a.x, a.y, a.z),
            vec3(b.x, a.y, a.z),
            vec3(a.x, b.y, a.z),
            vec3(b.x, b.y, a.z),
            vec3(a.x, a.y, b.z),
            vec3(b.x, a.y, b.z),
            vec3(a.x, b.y, b.z),
            vec3(b.x, b.y, b.z),
        ]
    }

    /// Bounding box of this box after an affine transform.
    pub fn transformed(&self, m: &Mat4) -> Aabb {
        Aabb::from_points(self.corners().iter().map(|c| m.transform_point3(*c)))
    }
}

/// A view frustum as six inward-facing planes (`xyz` = normal, `w` = offset).
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts the planes from a view-projection matrix that maps depth to
    /// `[0, 1]` (the wgpu / Direct3D convention, **not** reversed).
    pub fn from_view_proj(m: &Mat4) -> Self {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let mut planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        for p in &mut planes {
            let len = p.xyz().length();
            if len > 0.0 {
                *p /= len;
            }
        }
        Frustum { planes }
    }

    /// Conservative box test: false only when the box is entirely outside.
    pub fn intersects_aabb(&self, b: &Aabb) -> bool {
        let c = b.center();
        let e = b.half_extents();
        for p in &self.planes {
            let n = p.xyz();
            let r = e.dot(n.abs());
            if n.dot(c) + p.w < -r {
                return false;
            }
        }
        true
    }

    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|p| p.xyz().dot(center) + p.w >= -radius)
    }
}

/// A ray with a normalised direction.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Ray {
            origin,
            dir: dir.normalize_or_zero(),
        }
    }

    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }

    /// Möller–Trumbore ray/triangle intersection (double sided). Returns the
    /// distance along the ray.
    pub fn intersect_triangle(&self, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        let e1 = b - a;
        let e2 = c - a;
        let p = self.dir.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-8 {
            return None;
        }
        let inv = 1.0 / det;
        let s = self.origin - a;
        let u = s.dot(p) * inv;
        if !(-1e-5..=1.0 + 1e-5).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = self.dir.dot(q) * inv;
        if v < -1e-5 || u + v > 1.0 + 1e-5 {
            return None;
        }
        let t = e2.dot(q) * inv;
        (t >= 0.0).then_some(t)
    }

    /// Slab test. Returns the entry and exit distances (entry clamped to 0).
    pub fn intersect_aabb(&self, b: &Aabb) -> Option<(f32, f32)> {
        let inv = self.dir.recip();
        let t0 = (b.min - self.origin) * inv;
        let t1 = (b.max - self.origin) * inv;
        let tmin = t0.min(t1);
        let tmax = t0.max(t1);
        let enter = tmin.max_element().max(0.0);
        let exit = tmax.min_element();
        (exit >= enter).then_some((enter, exit))
    }

    /// Intersection with the horizontal plane `y = height`.
    pub fn intersect_plane_y(&self, height: f32) -> Option<f32> {
        if self.dir.y.abs() < 1e-8 {
            return None;
        }
        let t = (height - self.origin.y) / self.dir.y;
        (t >= 0.0).then_some(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let x = a.f32();
            assert_eq!(x, b.f32());
            assert!((0.0..1.0).contains(&x));
        }
        let mut c = Rng::new(43);
        assert_ne!(Rng::new(42).next_u64(), c.next_u64());
        for _ in 0..1000 {
            let v = c.int(-3, 7);
            assert!((-3..=7).contains(&v));
            assert!(c.below(5) < 5);
        }
    }

    #[test]
    fn hash_distribution_is_roughly_uniform() {
        let mut buckets = [0u32; 16];
        for x in -50..50 {
            for y in -50..50 {
                buckets[(hash2(7, x, y) & 15) as usize] += 1;
            }
        }
        // 10_000 samples in 16 buckets -> 625 expected each.
        for b in buckets {
            assert!((500..750).contains(&b), "bucket count {b} is far from uniform");
        }
    }

    #[test]
    fn angles_wrap_and_approach() {
        use std::f32::consts::PI;
        // +-PI are the same direction; rounding decides which one comes back.
        assert!((wrap_angle(3.0 * PI).abs() - PI).abs() < 1e-5);
        assert!((wrap_angle(-3.0 * PI).abs() - PI).abs() < 1e-5);
        assert!((wrap_angle(2.5 * PI) - 0.5 * PI).abs() < 1e-5);
        assert!((wrap_angle(-2.5 * PI) + 0.5 * PI).abs() < 1e-5);
        // Shortest path from 170deg to -170deg crosses 180deg.
        let a = approach_angle(170f32.to_radians(), -170f32.to_radians(), 5f32.to_radians());
        assert!((a - 175f32.to_radians()).abs() < 1e-4);
        assert_eq!(approach_angle(0.0, 0.1, 1.0), 0.1);
    }

    #[test]
    fn frustum_culls_boxes_behind_and_beside() {
        let proj = Mat4::perspective_rh(60f32.to_radians(), 1.0, 0.1, 100.0);
        let view = Mat4::look_at_rh(Vec3::ZERO, vec3(0.0, 0.0, -1.0), Vec3::Y);
        let f = Frustum::from_view_proj(&(proj * view));
        let unit = |c: Vec3| Aabb::new(c - Vec3::ONE, c + Vec3::ONE);
        assert!(f.intersects_aabb(&unit(vec3(0.0, 0.0, -10.0))));
        assert!(!f.intersects_aabb(&unit(vec3(0.0, 0.0, 10.0))));
        assert!(!f.intersects_aabb(&unit(vec3(50.0, 0.0, -10.0))));
        assert!(!f.intersects_aabb(&unit(vec3(0.0, 0.0, -200.0))));
        assert!(f.intersects_sphere(vec3(0.0, 0.0, -5.0), 1.0));
        assert!(!f.intersects_sphere(vec3(0.0, 0.0, 5.0), 1.0));
    }

    #[test]
    fn ray_hits_triangle_and_box() {
        let r = Ray::new(vec3(0.25, 5.0, 0.25), vec3(0.0, -1.0, 0.0));
        let t = r
            .intersect_triangle(Vec3::ZERO, vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0))
            .unwrap();
        assert!((t - 5.0).abs() < 1e-5);
        assert!(r
            .intersect_triangle(vec3(2.0, 0.0, 2.0), vec3(2.0, 0.0, 3.0), vec3(3.0, 0.0, 2.0))
            .is_none());
        let b = Aabb::new(vec3(-1.0, -1.0, -1.0), vec3(1.0, 1.0, 1.0));
        let (enter, exit) = r.intersect_aabb(&b).unwrap();
        assert!((enter - 4.0).abs() < 1e-5 && (exit - 6.0).abs() < 1e-5);
        assert!((r.intersect_plane_y(1.0).unwrap() - 4.0).abs() < 1e-5);
    }

    #[test]
    fn aabb_transform_keeps_points_inside() {
        let b = Aabb::new(vec3(-1.0, 0.0, -2.0), vec3(1.0, 3.0, 2.0));
        let m = Mat4::from_rotation_y(0.7) * Mat4::from_translation(vec3(4.0, 1.0, 0.0));
        let t = b.transformed(&m);
        for c in b.corners() {
            assert!(t.contains(m.transform_point3(c)));
        }
    }
}
