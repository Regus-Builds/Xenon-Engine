//! CPU-side geometry: vertex formats, meshes and a builder for low-poly,
//! vertex-coloured shapes.
//!
//! Nothing here touches the GPU, so meshes can be built on worker threads and
//! in tests. The renderer uploads them with `Renderer::create_mesh`.

use crate::color::Color;
use crate::math::*;
use bytemuck::{Pod, Zeroable};

/// Vertex of static geometry (terrain, scenery, props). 20 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    /// Signed-normalised normal in `xyz`; `w` is the wind sway weight
    /// (0 = rigid, 127 = sways fully).
    pub normal: [i8; 4],
    /// sRGB colour. Alpha says how much the surface is self-lit: 255 is an
    /// ordinary surface, 0 one that takes on the environment's lamp colour
    /// after dark (see [`MeshBuilder::glow`]).
    pub color: [u8; 4],
}

/// Vertex of a rigidly skinned character mesh. 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinVertex {
    pub pos: [f32; 3],
    pub normal: [i8; 4],
    pub color: [u8; 4],
    /// `[0]` is the index of the single bone this vertex follows.
    pub bone: [u8; 4],
}

#[inline]
pub fn pack_normal(n: Vec3, w: f32) -> [i8; 4] {
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8;
    [q(n.x), q(n.y), q(n.z), q(w)]
}

#[inline]
pub fn unpack_normal(n: [i8; 4]) -> Vec3 {
    vec3(n[0] as f32, n[1] as f32, n[2] as f32) / 127.0
}

/// An indexed triangle mesh of static geometry.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(vertices: usize, indices: usize) -> Self {
        Mesh {
            vertices: Vec::with_capacity(vertices),
            indices: Vec::with_capacity(indices),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> Aabb {
        Aabb::from_points(self.vertices.iter().map(|v| Vec3::from(v.pos)))
    }

    /// Appends one vertex and returns its index.
    #[inline]
    pub fn push_vertex(&mut self, pos: Vec3, normal: Vec3, color: Color) -> u32 {
        let i = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            pos: pos.to_array(),
            normal: pack_normal(normal, 0.0),
            color: color.to_array(),
        });
        i
    }

    /// Appends a flat-shaded triangle (counter-clockwise when seen from the
    /// front) with a per-corner colour.
    #[inline]
    pub fn push_tri(&mut self, p: [Vec3; 3], c: [Color; 3]) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let base = self.vertices.len() as u32;
        let packed = pack_normal(n, 0.0);
        for k in 0..3 {
            self.vertices.push(Vertex {
                pos: p[k].to_array(),
                normal: packed,
                color: c[k].to_array(),
            });
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    /// Appends another mesh, rotated about Y, uniformly scaled, translated
    /// and with its colours multiplied by `tint` (255 = unchanged). This is
    /// the hot path for baking scenery into chunk meshes.
    pub fn append_instance(&mut self, other: &Mesh, pos: Vec3, yaw: f32, scale: f32, tint: [u8; 3]) {
        let (s, c) = yaw.sin_cos();
        let base = self.vertices.len() as u32;
        self.vertices.reserve(other.vertices.len());
        self.indices.reserve(other.indices.len());
        let tint_is_identity = tint == [255, 255, 255];
        for v in &other.vertices {
            let [x, y, z] = v.pos;
            let nx = v.normal[0] as f32;
            let nz = v.normal[2] as f32;
            let mut color = v.color;
            if !tint_is_identity {
                for k in 0..3 {
                    color[k] = ((color[k] as u32 * tint[k] as u32 + 127) / 255) as u8;
                }
            }
            self.vertices.push(Vertex {
                pos: [
                    pos.x + (x * c + z * s) * scale,
                    pos.y + y * scale,
                    pos.z + (-x * s + z * c) * scale,
                ],
                normal: [
                    (nx * c + nz * s).round() as i8,
                    v.normal[1],
                    (-nx * s + nz * c).round() as i8,
                    v.normal[3],
                ],
                color,
            });
        }
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    /// Appends another mesh transformed by an arbitrary affine matrix.
    pub fn append_transformed(&mut self, other: &Mesh, m: &Mat4) {
        let base = self.vertices.len() as u32;
        let nm = Mat3::from_mat4(*m).inverse().transpose();
        for v in &other.vertices {
            let n = (nm * unpack_normal(v.normal)).normalize_or_zero();
            self.vertices.push(Vertex {
                pos: m.transform_point3(Vec3::from(v.pos)).to_array(),
                normal: pack_normal(n, v.normal[3] as f32 / 127.0),
                color: v.color,
            });
        }
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }
}

/// An indexed triangle mesh whose vertices each follow one bone.
#[derive(Clone, Debug, Default)]
pub struct SkinnedMesh {
    pub vertices: Vec<SkinVertex>,
    pub indices: Vec<u32>,
}

impl SkinnedMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> Aabb {
        Aabb::from_points(self.vertices.iter().map(|v| Vec3::from(v.pos)))
    }
}

#[derive(Clone, Copy, Debug)]
struct BuilderVertex {
    pos: Vec3,
    normal: Vec3,
    color: Color,
    bone: u8,
    sway: f32,
}

/// Builds low-poly meshes out of flat-shaded primitives.
///
/// The builder keeps a current colour, bone, sway weight and transform; every
/// primitive added picks those up. Faces are flat shaded by default, which is
/// the look the engine is going for.
///
/// ```
/// use xenon::mesh::MeshBuilder;
/// use xenon::color::hex;
/// use xenon::math::*;
///
/// let mut b = MeshBuilder::new();
/// b.color(hex(0x6b4a2b));
/// b.prism(6, Vec3::ZERO, 0.2, vec3(0.0, 1.5, 0.0), 0.15, false);
/// b.color(hex(0x2f7d32)).jitter(0.08);
/// b.blob(vec3(0.0, 2.2, 0.0), Vec3::splat(1.0), 0.15, 7);
/// let tree = b.build();
/// assert!(tree.triangle_count() > 20);
/// ```
#[derive(Clone, Debug)]
pub struct MeshBuilder {
    vertices: Vec<BuilderVertex>,
    indices: Vec<u32>,
    transform: Mat4,
    flip: bool,
    stack: Vec<Mat4>,
    color: Color,
    bone: u8,
    sway: f32,
    jitter: f32,
    glow: f32,
    face_counter: u32,
    two_sided: bool,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshBuilder {
    pub fn new() -> Self {
        MeshBuilder {
            vertices: Vec::new(),
            indices: Vec::new(),
            transform: Mat4::IDENTITY,
            flip: false,
            stack: Vec::new(),
            color: Color::WHITE,
            bone: 0,
            sway: 0.0,
            jitter: 0.0,
            glow: 0.0,
            face_counter: 0,
            two_sided: false,
        }
    }

    /// When enabled, every face added also gets a back face. Use it for
    /// thin things such as leaves, grass blades and cloth, which would
    /// otherwise vanish when seen from behind.
    pub fn two_sided(&mut self, on: bool) -> &mut Self {
        self.two_sided = on;
        self
    }

    /// Sets the colour of subsequently added faces.
    pub fn color(&mut self, c: Color) -> &mut Self {
        self.color = c;
        self
    }

    /// Makes subsequently added faces self-lit (`0..=1`): lamp glass,
    /// windows, embers. By day they look like any other surface; as
    /// [`Environment::lamp_strength`](crate::render::Environment::lamp_strength)
    /// rises they take on the environment's lamp colour, however dark it
    /// is around them. Static meshes only - skinned meshes ignore it.
    pub fn glow(&mut self, amount: f32) -> &mut Self {
        self.glow = amount.clamp(0.0, 1.0);
        self
    }

    /// Sets the bone subsequently added vertices follow (skinned meshes).
    pub fn bone(&mut self, bone: u8) -> &mut Self {
        self.bone = bone;
        self
    }

    /// Sets how strongly subsequently added vertices sway in the wind
    /// (`0..=1`).
    pub fn sway(&mut self, sway: f32) -> &mut Self {
        self.sway = sway.clamp(0.0, 1.0);
        self
    }

    /// Sets a random per-face brightness variation (`0.1` = +-10%). Gives
    /// faceted shapes a hand-painted look.
    pub fn jitter(&mut self, amount: f32) -> &mut Self {
        self.jitter = amount.max(0.0);
        self
    }

    /// Re-seeds the per-face colour jitter so two otherwise identical shapes
    /// get different patterns.
    pub fn jitter_seed(&mut self, seed: u32) -> &mut Self {
        self.face_counter = hash_u32(seed);
        self
    }

    /// Pushes a transform; primitives added until the matching [`pop`] are
    /// transformed by it (and by every transform already on the stack).
    ///
    /// [`pop`]: MeshBuilder::pop
    pub fn push(&mut self, m: Mat4) -> &mut Self {
        self.stack.push(self.transform);
        self.transform *= m;
        self.flip = self.transform.determinant() < 0.0;
        self
    }

    pub fn pop(&mut self) -> &mut Self {
        if let Some(m) = self.stack.pop() {
            self.transform = m;
            self.flip = self.transform.determinant() < 0.0;
        }
        self
    }

    /// Runs `f` with an extra transform applied.
    pub fn with(&mut self, m: Mat4, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.push(m);
        f(self);
        self.pop();
        self
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    fn face_color(&mut self) -> Color {
        if self.jitter <= 0.0 {
            return self.color;
        }
        self.face_counter = hash_u32(self.face_counter.wrapping_add(0x9e37_79b9));
        let r = (self.face_counter >> 8) as f32 * (1.0 / 16_777_216.0) * 2.0 - 1.0;
        self.color.scale(1.0 + r * self.jitter)
    }

    #[inline]
    fn raw(&mut self, pos: Vec3, normal: Vec3, color: Color) -> u32 {
        let i = self.vertices.len() as u32;
        let color = color.with_alpha(255 - (self.glow * 255.0).round() as u8);
        self.vertices.push(BuilderVertex {
            pos,
            normal,
            color,
            bone: self.bone,
            sway: self.sway,
        });
        i
    }

    /// Adds a flat-shaded triangle. Corners are counter-clockwise when seen
    /// from the front.
    pub fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3) -> &mut Self {
        let color = self.face_color();
        self.tri_colored(a, b, c, color)
    }

    fn tri_colored(&mut self, a: Vec3, b: Vec3, c: Vec3, color: Color) -> &mut Self {
        let a = self.transform.transform_point3(a);
        let mut b = self.transform.transform_point3(b);
        let mut c = self.transform.transform_point3(c);
        if self.flip {
            std::mem::swap(&mut b, &mut c);
        }
        let n = (b - a).cross(c - a).normalize_or_zero();
        if n == Vec3::ZERO {
            return self; // degenerate
        }
        let i = self.raw(a, n, color);
        self.raw(b, n, color);
        self.raw(c, n, color);
        self.indices.extend_from_slice(&[i, i + 1, i + 2]);
        if self.two_sided {
            let i = self.raw(a, -n, color);
            self.raw(c, -n, color);
            self.raw(b, -n, color);
            self.indices.extend_from_slice(&[i, i + 1, i + 2]);
        }
        self
    }

    /// Adds a flat-shaded quad (two triangles). Corners are counter-clockwise
    /// when seen from the front.
    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> &mut Self {
        let color = self.face_color();
        let a = self.transform.transform_point3(a);
        let mut b = self.transform.transform_point3(b);
        let c = self.transform.transform_point3(c);
        let mut d = self.transform.transform_point3(d);
        if self.flip {
            std::mem::swap(&mut b, &mut d);
        }
        // Newell-style normal so slightly non-planar quads still shade well.
        let n = (c - a).cross(d - b).normalize_or_zero();
        if n == Vec3::ZERO {
            return self;
        }
        let i = self.raw(a, n, color);
        self.raw(b, n, color);
        self.raw(c, n, color);
        self.raw(d, n, color);
        self.indices
            .extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
        if self.two_sided {
            let i = self.raw(a, -n, color);
            self.raw(d, -n, color);
            self.raw(c, -n, color);
            self.raw(b, -n, color);
            self.indices
                .extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
        }
        self
    }

    /// Adds a flat-shaded convex polygon as a triangle fan.
    pub fn polygon(&mut self, points: &[Vec3]) -> &mut Self {
        if points.len() < 3 {
            return self;
        }
        let color = self.face_color();
        for k in 1..points.len() - 1 {
            self.tri_colored(points[0], points[k], points[k + 1], color);
        }
        self
    }

    /// Adds an axis-aligned box spanning `min..max`.
    pub fn cuboid(&mut self, min: Vec3, max: Vec3) -> &mut Self {
        let c = (min + max) * 0.5;
        let h = (max - min) * 0.5;
        self.tapered_box(min.y, c.xz(), h.xz(), max.y, c.xz(), h.xz())
    }

    /// Adds a box given its centre and full size.
    pub fn box_at(&mut self, center: Vec3, size: Vec3) -> &mut Self {
        self.cuboid(center - size * 0.5, center + size * 0.5)
    }

    /// Adds a six-sided solid between two horizontal rectangles: one at
    /// height `y0` centred on `c0` with half-size `h0`, the other at `y1`.
    /// With different rectangles this makes the tapered limbs, torsos and
    /// trunks that characters and scenery are built from.
    pub fn tapered_box(&mut self, y0: f32, c0: Vec2, h0: Vec2, y1: f32, c1: Vec2, h1: Vec2) -> &mut Self {
        let b = [
            vec3(c0.x - h0.x, y0, c0.y - h0.y),
            vec3(c0.x + h0.x, y0, c0.y - h0.y),
            vec3(c0.x + h0.x, y0, c0.y + h0.y),
            vec3(c0.x - h0.x, y0, c0.y + h0.y),
        ];
        let t = [
            vec3(c1.x - h1.x, y1, c1.y - h1.y),
            vec3(c1.x + h1.x, y1, c1.y - h1.y),
            vec3(c1.x + h1.x, y1, c1.y + h1.y),
            vec3(c1.x - h1.x, y1, c1.y + h1.y),
        ];
        // Sides. Seen from above the rings run counter-clockwise starting at
        // the (-x, -z) corner, so each side lists bottom -> top going
        // backwards around the ring to face outwards.
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.quad(b[j], b[i], t[i], t[j]);
        }
        self.quad(t[0], t[3], t[2], t[1]); // top (+y)
        self.quad(b[0], b[1], b[2], b[3]); // bottom (-y)
        self
    }

    /// Adds an n-sided prism between two circles: radius `r0` around `base`
    /// and radius `r1` around `top`. A zero radius at either end makes a
    /// cone. `caps` closes the ends.
    pub fn prism(&mut self, sides: u32, base: Vec3, r0: f32, top: Vec3, r1: f32, caps: bool) -> &mut Self {
        let sides = sides.max(3);
        let ring = |center: Vec3, r: f32, i: u32| {
            let a = i as f32 / sides as f32 * std::f32::consts::TAU;
            center + vec3(a.cos() * r, 0.0, a.sin() * r)
        };
        for i in 0..sides {
            let j = (i + 1) % sides;
            let (b0, b1) = (ring(base, r0, i), ring(base, r0, j));
            let (t0, t1) = (ring(top, r1, i), ring(top, r1, j));
            if r1 <= 1e-6 {
                self.tri(b0, top, b1);
            } else if r0 <= 1e-6 {
                self.tri(base, t0, t1);
            } else {
                self.quad(b0, t0, t1, b1);
            }
        }
        if caps {
            if r0 > 1e-6 {
                let pts: Vec<Vec3> = (0..sides).map(|i| ring(base, r0, i)).collect();
                self.polygon(&pts);
            }
            if r1 > 1e-6 {
                let pts: Vec<Vec3> = (0..sides).rev().map(|i| ring(top, r1, i)).collect();
                self.polygon(&pts);
            }
        }
        self
    }

    /// Adds a cone with an n-sided base.
    pub fn cone(&mut self, sides: u32, base: Vec3, radius: f32, apex: Vec3) -> &mut Self {
        self.prism(sides, base, radius, apex, 0.0, false)
    }

    /// Adds a faceted lump: an icosahedron stretched to `radii` whose corners
    /// are pushed in and out by up to `roughness` (a fraction of the radius).
    /// This is the workhorse for tree canopies, bushes and rocks.
    pub fn blob(&mut self, center: Vec3, radii: Vec3, roughness: f32, seed: u32) -> &mut Self {
        let t = (1.0 + 5f32.sqrt()) * 0.5;
        let raw = [
            vec3(-1.0, t, 0.0),
            vec3(1.0, t, 0.0),
            vec3(-1.0, -t, 0.0),
            vec3(1.0, -t, 0.0),
            vec3(0.0, -1.0, t),
            vec3(0.0, 1.0, t),
            vec3(0.0, -1.0, -t),
            vec3(0.0, 1.0, -t),
            vec3(t, 0.0, -1.0),
            vec3(t, 0.0, 1.0),
            vec3(-t, 0.0, -1.0),
            vec3(-t, 0.0, 1.0),
        ];
        const FACES: [[usize; 3]; 20] = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        let mut rng = Rng::new(seed as u64 ^ 0xb10b);
        let mut pts = [Vec3::ZERO; 12];
        for (p, r) in pts.iter_mut().zip(raw) {
            let k = 1.0 + rng.signed() * roughness;
            *p = center + r.normalize() * radii * k;
        }
        for f in FACES {
            let (a, mut b, mut c) = (pts[f[0]], pts[f[1]], pts[f[2]]);
            // Keep faces pointing outwards even after heavy jitter.
            if (b - a).cross(c - a).dot((a + b + c) / 3.0 - center) < 0.0 {
                std::mem::swap(&mut b, &mut c);
            }
            self.tri(a, b, c);
        }
        self
    }

    /// Adds a four-sided pyramid on a rectangular base.
    pub fn pyramid(&mut self, base_center: Vec3, half: Vec2, apex: Vec3) -> &mut Self {
        let c = base_center;
        let b = [
            vec3(c.x - half.x, c.y, c.z - half.y),
            vec3(c.x + half.x, c.y, c.z - half.y),
            vec3(c.x + half.x, c.y, c.z + half.y),
            vec3(c.x - half.x, c.y, c.z + half.y),
        ];
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.tri(b[j], b[i], apex);
        }
        self.quad(b[0], b[1], b[2], b[3]);
        self
    }

    /// Adds a gabled (ridge along X) roof over the rectangle `min..max` in
    /// the XZ plane, starting at height `y` and rising by `rise`. `overhang`
    /// extends the eaves past the walls.
    pub fn gable_roof(&mut self, min: Vec2, max: Vec2, y: f32, rise: f32, overhang: f32) -> &mut Self {
        let (x0, x1) = (min.x - overhang, max.x + overhang);
        let (z0, z1) = (min.y - overhang, max.y + overhang);
        let zc = (z0 + z1) * 0.5;
        let r0 = vec3(x0, y + rise, zc);
        let r1 = vec3(x1, y + rise, zc);
        let a = vec3(x0, y, z0);
        let b = vec3(x1, y, z0);
        let c = vec3(x1, y, z1);
        let d = vec3(x0, y, z1);
        self.quad(b, a, r0, r1); // north slope (-z)
        self.quad(d, c, r1, r0); // south slope (+z)
        self.tri(a, d, r0); // west gable
        self.tri(c, b, r1); // east gable
        self.quad(a, b, c, d); // underside
        self
    }

    /// Appends an already built mesh, applying the current transform. The
    /// current bone and sway weight are assigned to its vertices.
    pub fn mesh(&mut self, mesh: &Mesh) -> &mut Self {
        let base = self.vertices.len() as u32;
        let nm = Mat3::from_mat4(self.transform).inverse().transpose();
        for v in &mesh.vertices {
            let pos = self.transform.transform_point3(Vec3::from(v.pos));
            let normal = (nm * unpack_normal(v.normal)).normalize_or_zero();
            self.vertices.push(BuilderVertex {
                pos,
                normal,
                color: Color::from_array(v.color),
                bone: self.bone,
                sway: (v.normal[3] as f32 / 127.0).max(self.sway),
            });
        }
        if self.flip {
            for tri in mesh.indices.chunks_exact(3) {
                self.indices
                    .extend_from_slice(&[tri[0] + base, tri[2] + base, tri[1] + base]);
            }
        } else {
            self.indices.extend(mesh.indices.iter().map(|i| i + base));
        }
        self
    }

    /// Recolours every vertex added since `first_vertex` whose normal points
    /// within `min_dot` of `dir`. `recolor_facing(n, Vec3::Y, 0.5, snow)`
    /// dusts the tops of a shape with snow.
    pub fn recolor_facing(&mut self, first_vertex: usize, dir: Vec3, min_dot: f32, color: Color) -> &mut Self {
        let dir = dir.normalize_or_zero();
        for v in self.vertices.iter_mut().skip(first_vertex) {
            if v.normal.dot(dir) >= min_dot {
                v.color = color.with_alpha(v.color.a);
            }
        }
        self
    }

    /// Scales the sway weight of every vertex by its height between `y0`
    /// (rigid) and `y1` (full weight), so trunks stay planted while the
    /// canopy moves.
    pub fn sway_by_height(&mut self, y0: f32, y1: f32, max: f32) -> &mut Self {
        for v in &mut self.vertices {
            v.sway = saturate_range(y0, y1, v.pos.y) * max;
        }
        self
    }

    /// Finishes a static mesh.
    pub fn build(&self) -> Mesh {
        Mesh {
            vertices: self
                .vertices
                .iter()
                .map(|v| Vertex {
                    pos: v.pos.to_array(),
                    normal: pack_normal(v.normal, v.sway),
                    color: v.color.to_array(),
                })
                .collect(),
            indices: self.indices.clone(),
        }
    }

    /// Finishes a skinned mesh, keeping each vertex's bone index.
    pub fn build_skinned(&self) -> SkinnedMesh {
        SkinnedMesh {
            vertices: self
                .vertices
                .iter()
                .map(|v| SkinVertex {
                    pos: v.pos.to_array(),
                    normal: pack_normal(v.normal, 0.0),
                    color: v.color.to_array(),
                    bone: [v.bone, 0, 0, 0],
                })
                .collect(),
            indices: self.indices.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;

    /// Every face of a closed convex shape must point away from its centre.
    fn assert_faces_outward(mesh: &Mesh, center: Vec3) {
        assert!(!mesh.is_empty());
        for tri in mesh.indices.chunks_exact(3) {
            let p: Vec<Vec3> = tri
                .iter()
                .map(|&i| Vec3::from(mesh.vertices[i as usize].pos))
                .collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let centroid = (p[0] + p[1] + p[2]) / 3.0;
            assert!(
                n.dot(centroid - center) > 0.0,
                "face {p:?} points inwards"
            );
            // The stored normal must agree with the winding.
            let stored = unpack_normal(mesh.vertices[tri[0] as usize].normal);
            assert!(stored.dot(n.normalize()) > 0.9);
        }
    }

    #[test]
    fn glow_is_stored_in_alpha_and_survives_recolouring() {
        let mut b = MeshBuilder::new();
        b.color(rgb(200, 100, 50));
        b.cuboid(Vec3::ZERO, Vec3::ONE);
        b.glow(1.0).cuboid(vec3(2.0, 0.0, 0.0), vec3(3.0, 1.0, 1.0));
        b.glow(0.25).jitter(0.2).cuboid(vec3(4.0, 0.0, 0.0), vec3(5.0, 1.0, 1.0));
        b.recolor_facing(0, Vec3::Y, 0.5, rgb(255, 255, 255));
        b.glow(0.0).cuboid(vec3(6.0, 0.0, 0.0), vec3(7.0, 1.0, 1.0));
        let m = b.build();
        for v in &m.vertices {
            let expect = match v.pos[0] {
                x if x <= 1.0 => 255,
                x if x <= 3.0 => 0,
                x if x <= 5.0 => 191,
                _ => 255,
            };
            assert_eq!(v.color[3], expect, "at x = {}", v.pos[0]);
        }
        // Baking a mesh into a chunk keeps the glow, whatever the tint.
        let mut baked = Mesh::default();
        baked.append_instance(&m, vec3(10.0, 0.0, 0.0), 1.0, 2.0, [200, 180, 160]);
        baked.append_transformed(&m, &Mat4::from_translation(Vec3::Y));
        let alphas = |mesh: &Mesh| mesh.vertices.iter().map(|v| v.color[3]).collect::<Vec<_>>();
        assert_eq!(alphas(&baked), [alphas(&m), alphas(&m)].concat());
    }

    #[test]
    fn vertex_layouts_are_tightly_packed() {
        assert_eq!(std::mem::size_of::<Vertex>(), 20);
        assert_eq!(std::mem::size_of::<SkinVertex>(), 24);
    }

    #[test]
    fn primitives_face_outwards() {
        let mut b = MeshBuilder::new();
        b.cuboid(vec3(-1.0, -2.0, -3.0), vec3(1.0, 2.0, 3.0));
        let m = b.build();
        assert_eq!(m.triangle_count(), 12);
        assert_faces_outward(&m, Vec3::ZERO);

        let mut b = MeshBuilder::new();
        b.prism(7, vec3(0.0, -1.0, 0.0), 1.0, vec3(0.0, 1.0, 0.0), 0.6, true);
        assert_faces_outward(&b.build(), Vec3::ZERO);

        let mut b = MeshBuilder::new();
        b.cone(5, vec3(0.0, -1.0, 0.0), 1.0, vec3(0.0, 1.0, 0.0));
        assert_faces_outward(&b.build(), vec3(0.0, -0.5, 0.0));

        let mut b = MeshBuilder::new();
        b.blob(vec3(1.0, 2.0, 3.0), vec3(1.0, 0.7, 1.3), 0.25, 99);
        let m = b.build();
        assert_eq!(m.triangle_count(), 20);
        assert_faces_outward(&m, vec3(1.0, 2.0, 3.0));

        let mut b = MeshBuilder::new();
        b.pyramid(Vec3::ZERO, vec2(1.0, 1.0), vec3(0.0, 1.5, 0.0));
        assert_faces_outward(&b.build(), vec3(0.0, 0.4, 0.0));

        let mut b = MeshBuilder::new();
        b.gable_roof(vec2(-2.0, -1.0), vec2(2.0, 1.0), 0.0, 1.0, 0.2);
        assert_faces_outward(&b.build(), vec3(0.0, 0.3, 0.0));

        let mut b = MeshBuilder::new();
        b.tapered_box(0.0, vec2(0.0, 0.0), vec2(1.0, 0.5), 2.0, vec2(0.2, 0.0), vec2(0.5, 0.25));
        assert_faces_outward(&b.build(), vec3(0.1, 1.0, 0.0));
    }

    #[test]
    fn inverted_cone_faces_outward() {
        let mut b = MeshBuilder::new();
        b.prism(5, vec3(0.0, -1.0, 0.0), 0.0, vec3(0.0, 1.0, 0.0), 1.0, true);
        assert_faces_outward(&b.build(), vec3(0.0, 0.5, 0.0));
    }

    #[test]
    fn two_sided_faces_come_in_opposite_pairs() {
        let mut b = MeshBuilder::new();
        b.two_sided(true);
        b.tri(Vec3::ZERO, Vec3::Z, Vec3::X);
        b.quad(Vec3::ZERO, Vec3::Z, vec3(1.0, 0.0, 1.0), Vec3::X);
        let m = b.build();
        assert_eq!(m.triangle_count(), 6);
        let up = m.vertices.iter().filter(|v| v.normal[1] == 127).count();
        let down = m.vertices.iter().filter(|v| v.normal[1] == -127).count();
        assert_eq!(up, 7);
        assert_eq!(down, 7);
        // Windings must agree with the stored normals on both sides.
        for tri in m.indices.chunks_exact(3) {
            let p: Vec<Vec3> = tri.iter().map(|&i| Vec3::from(m.vertices[i as usize].pos)).collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            assert!(n.dot(unpack_normal(m.vertices[tri[0] as usize].normal)) > 0.9);
        }
    }

    #[test]
    fn recolor_facing_only_touches_matching_faces() {
        let mut b = MeshBuilder::new();
        b.color(rgb(10, 10, 10));
        b.cuboid(Vec3::ZERO, Vec3::ONE);
        b.recolor_facing(0, Vec3::Y, 0.5, rgb(255, 255, 255));
        let m = b.build();
        for v in &m.vertices {
            let expect = if v.normal[1] > 60 { 255 } else { 10 };
            assert_eq!(v.color[0], expect);
        }
    }

    #[test]
    fn mirrored_transforms_keep_faces_outward() {
        let mut b = MeshBuilder::new();
        b.push(Mat4::from_scale(vec3(-1.0, 1.0, 1.0)) * Mat4::from_translation(vec3(3.0, 0.0, 0.0)));
        b.cuboid(Vec3::splat(-0.5), Vec3::splat(0.5));
        b.pop();
        assert_faces_outward(&b.build(), vec3(-3.0, 0.0, 0.0));
    }

    #[test]
    fn transforms_nest_and_restore() {
        let mut b = MeshBuilder::new();
        b.push(Mat4::from_translation(vec3(10.0, 0.0, 0.0)));
        b.push(Mat4::from_translation(vec3(0.0, 5.0, 0.0)));
        b.tri(Vec3::ZERO, Vec3::Z, Vec3::X);
        b.pop();
        b.pop();
        b.tri(Vec3::ZERO, Vec3::Z, Vec3::X);
        let m = b.build();
        assert_eq!(m.vertices[0].pos, [10.0, 5.0, 0.0]);
        assert_eq!(m.vertices[3].pos, [0.0, 0.0, 0.0]);
        // Up-facing triangle.
        assert_eq!(m.vertices[0].normal[1], 127);
    }

    #[test]
    fn append_instance_rotates_scales_and_tints() {
        let mut b = MeshBuilder::new();
        b.color(rgb(200, 100, 50));
        b.tri(vec3(1.0, 0.0, 0.0), vec3(1.0, 0.0, -1.0), vec3(1.0, 1.0, 0.0));
        let src = b.build();
        // The source triangle faces +X.
        assert_eq!(src.vertices[0].normal[0], 127);

        let mut dst = Mesh::new();
        dst.append_instance(&src, vec3(5.0, 1.0, 5.0), std::f32::consts::FRAC_PI_2, 2.0, [255, 128, 255]);
        assert_eq!(dst.indices, vec![0, 1, 2]);
        // A +90 degree yaw turns +X into -Z.
        let p = Vec3::from(dst.vertices[0].pos);
        assert!((p - vec3(5.0, 1.0, 3.0)).length() < 1e-4, "{p:?}");
        assert_eq!(dst.vertices[0].normal[2], -127);
        assert_eq!(dst.vertices[0].color, [200, 50, 50, 255]);

        // The fast path must agree with the general matrix path.
        let m = Mat4::from_translation(vec3(5.0, 1.0, 5.0))
            * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)
            * Mat4::from_scale(Vec3::splat(2.0));
        let mut general = Mesh::new();
        general.append_transformed(&src, &m);
        for (a, b) in dst.vertices.iter().zip(&general.vertices) {
            assert!((Vec3::from(a.pos) - Vec3::from(b.pos)).length() < 1e-4);
            assert_eq!(a.normal, b.normal);
        }
    }

    #[test]
    fn skinned_build_keeps_bone_indices() {
        let mut b = MeshBuilder::new();
        b.bone(3).cuboid(Vec3::ZERO, Vec3::ONE);
        b.bone(7).cuboid(Vec3::ONE, Vec3::splat(2.0));
        let m = b.build_skinned();
        assert_eq!(m.vertices.first().unwrap().bone[0], 3);
        assert_eq!(m.vertices.last().unwrap().bone[0], 7);
        assert_eq!(m.triangle_count(), 24);
    }

    #[test]
    fn jitter_varies_faces_but_is_deterministic() {
        let build = || {
            let mut b = MeshBuilder::new();
            b.color(rgb(100, 100, 100)).jitter(0.2);
            b.blob(Vec3::ZERO, Vec3::ONE, 0.1, 5);
            b.build()
        };
        let a = build();
        let b = build();
        assert_eq!(a.vertices, b.vertices);
        let distinct: std::collections::HashSet<[u8; 4]> =
            a.vertices.iter().map(|v| v.color).collect();
        assert!(distinct.len() > 5);
    }
}
