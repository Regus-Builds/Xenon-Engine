//! Scenery: the kinds of props the generator scatters over the world and a
//! library of procedurally built low-poly meshes for them.
//!
//! There are no model files. Every tree, rock and plant is assembled from a
//! few faceted primitives, with several shape variants per kind and three
//! levels of detail. The chunk mesher bakes copies of these into each
//! chunk's vertex buffer, so a whole chunk of forest is still one draw call.

use crate::color::{hex, Color};
use crate::math::*;
use crate::mesh::{Mesh, MeshBuilder};

/// Number of prop detail levels (0 = full detail).
pub const PROP_LODS: usize = 3;

/// A kind of scenery.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PropKind {
    Oak = 0,
    Birch,
    Pine,
    SnowPine,
    Palm,
    JungleTree,
    Acacia,
    SwampTree,
    DeadTree,
    Cactus,
    Bush,
    DryBush,
    Fern,
    Flowers,
    GrassTuft,
    Reeds,
    Mushroom,
    Rock,
    SnowRock,
    Boulder,
    Stump,
    Driftwood,
    // Settlement furniture.
    Fence,
    Well,
    Barrel,
    Crate,
    HayBale,
    LampPost,
    MarketStall,
    Signpost,
    /// A cottage. Its footprint depends on the variant; see
    /// [`house_footprint`].
    House,
}

impl PropKind {
    pub const COUNT: usize = 31;

    pub const ALL: [PropKind; PropKind::COUNT] = [
        PropKind::Oak,
        PropKind::Birch,
        PropKind::Pine,
        PropKind::SnowPine,
        PropKind::Palm,
        PropKind::JungleTree,
        PropKind::Acacia,
        PropKind::SwampTree,
        PropKind::DeadTree,
        PropKind::Cactus,
        PropKind::Bush,
        PropKind::DryBush,
        PropKind::Fern,
        PropKind::Flowers,
        PropKind::GrassTuft,
        PropKind::Reeds,
        PropKind::Mushroom,
        PropKind::Rock,
        PropKind::SnowRock,
        PropKind::Boulder,
        PropKind::Stump,
        PropKind::Driftwood,
        PropKind::Fence,
        PropKind::Well,
        PropKind::Barrel,
        PropKind::Crate,
        PropKind::HayBale,
        PropKind::LampPost,
        PropKind::MarketStall,
        PropKind::Signpost,
        PropKind::House,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PropKind::Oak => "Oak",
            PropKind::Birch => "Birch",
            PropKind::Pine => "Pine",
            PropKind::SnowPine => "Snowy pine",
            PropKind::Palm => "Palm",
            PropKind::JungleTree => "Jungle tree",
            PropKind::Acacia => "Acacia",
            PropKind::SwampTree => "Swamp tree",
            PropKind::DeadTree => "Dead tree",
            PropKind::Cactus => "Cactus",
            PropKind::Bush => "Bush",
            PropKind::DryBush => "Dry bush",
            PropKind::Fern => "Fern",
            PropKind::Flowers => "Flowers",
            PropKind::GrassTuft => "Grass",
            PropKind::Reeds => "Reeds",
            PropKind::Mushroom => "Mushrooms",
            PropKind::Rock => "Rock",
            PropKind::SnowRock => "Snowy rock",
            PropKind::Boulder => "Boulder",
            PropKind::Stump => "Tree stump",
            PropKind::Driftwood => "Driftwood",
            PropKind::Fence => "Fence",
            PropKind::Well => "Well",
            PropKind::Barrel => "Barrel",
            PropKind::Crate => "Crate",
            PropKind::HayBale => "Hay bale",
            PropKind::LampPost => "Lamp post",
            PropKind::MarketStall => "Market stall",
            PropKind::Signpost => "Signpost",
            PropKind::House => "House",
        }
    }

    /// Trees gather into woods: their density follows the forest noise.
    pub fn is_tree(self) -> bool {
        matches!(
            self,
            PropKind::Oak
                | PropKind::Birch
                | PropKind::Pine
                | PropKind::SnowPine
                | PropKind::Palm
                | PropKind::JungleTree
                | PropKind::Acacia
                | PropKind::SwampTree
                | PropKind::DeadTree
        )
    }

    /// Whether the prop stops characters walking through its tile.
    pub fn blocks_movement(self) -> bool {
        !matches!(
            self,
            PropKind::Bush
                | PropKind::DryBush
                | PropKind::Fern
                | PropKind::Flowers
                | PropKind::GrassTuft
                | PropKind::Reeds
                | PropKind::Mushroom
                | PropKind::Rock
                | PropKind::SnowRock
                | PropKind::Driftwood
        )
    }

    /// The coarsest *chunk* level of detail at which the prop is still drawn.
    /// Small ground clutter disappears first; trees are visible to the
    /// horizon.
    pub fn max_chunk_lod(self) -> u8 {
        match self {
            PropKind::Fern
            | PropKind::Flowers
            | PropKind::GrassTuft
            | PropKind::Reeds
            | PropKind::Mushroom
            | PropKind::DryBush
            | PropKind::Driftwood => 0,
            PropKind::Bush
            | PropKind::Rock
            | PropKind::SnowRock
            | PropKind::Stump
            | PropKind::Cactus
            | PropKind::Barrel
            | PropKind::Crate
            | PropKind::Fence
            | PropKind::Signpost
            | PropKind::LampPost => 1,
            PropKind::Boulder | PropKind::HayBale | PropKind::Well | PropKind::MarketStall => 2,
            _ => 3,
        }
    }

    /// Range of random uniform scales applied per instance.
    pub fn scale_range(self) -> (f32, f32) {
        match self {
            k if k.is_tree() => (0.8, 1.3),
            PropKind::Rock | PropKind::SnowRock => (0.6, 1.5),
            PropKind::Boulder => (0.8, 1.6),
            PropKind::Bush | PropKind::DryBush | PropKind::Fern => (0.8, 1.3),
            PropKind::GrassTuft | PropKind::Reeds | PropKind::Flowers => (0.8, 1.25),
            PropKind::Cactus => (0.8, 1.3),
            _ => (1.0, 1.0),
        }
    }

    /// Where the prop sheds light after dark, if it does: the height of
    /// the light above the prop's base and how far it reaches.
    pub fn light(self) -> Option<(f32, f32)> {
        match self {
            PropKind::LampPost => Some((2.5, 11.0)),
            _ => None,
        }
    }

    /// Whether instances take their colour from the ground they grow on
    /// (grass tufts match the meadow they are in).
    pub fn tinted_by_ground(self) -> bool {
        matches!(self, PropKind::GrassTuft)
    }

    pub fn from_u8(v: u8) -> PropKind {
        PropKind::ALL[(v as usize).min(PropKind::COUNT - 1)]
    }
}

/// Maps a chunk level of detail to the prop level of detail baked into it.
#[inline]
pub fn prop_lod_for_chunk_lod(chunk_lod: u8) -> usize {
    match chunk_lod {
        0 => 0,
        1 => 1,
        _ => 2,
    }
}

/// Pre-built meshes for every prop kind, variant and level of detail.
pub struct PropLibrary {
    /// `meshes[kind][variant][lod]`
    meshes: Vec<Vec<[Mesh; PROP_LODS]>>,
}

impl PropLibrary {
    /// Shape variants built per kind.
    pub const VARIANTS: usize = 6;

    /// Builds the whole library. Takes a few milliseconds.
    pub fn new() -> Self {
        let mut meshes = Vec::with_capacity(PropKind::COUNT);
        for kind in PropKind::ALL {
            let mut variants = Vec::with_capacity(Self::VARIANTS);
            for v in 0..Self::VARIANTS {
                let seed = hash_u32((kind as u32) << 8 | v as u32).wrapping_add(0x51ed_270b);
                variants.push([
                    build_variant(kind, v, seed, 0),
                    build_variant(kind, v, seed, 1),
                    build_variant(kind, v, seed, 2),
                ]);
            }
            meshes.push(variants);
        }
        PropLibrary { meshes }
    }

    /// Number of shape variants available for a kind.
    pub fn variant_count(&self, kind: PropKind) -> usize {
        self.meshes[kind as usize].len()
    }

    /// The mesh for a prop at the given prop level of detail. Variants wrap
    /// around, so any `u8` is valid.
    pub fn mesh(&self, kind: PropKind, variant: u8, lod: usize) -> &Mesh {
        let variants = &self.meshes[kind as usize];
        &variants[variant as usize % variants.len()][lod.min(PROP_LODS - 1)]
    }
}

impl Default for PropLibrary {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds one prop mesh. Local space: origin on the ground, Y up, one unit =
/// one tile (a person is about 1.8 units tall).
pub fn build_prop(kind: PropKind, seed: u32, lod: usize) -> Mesh {
    build_variant(kind, seed as usize % PropLibrary::VARIANTS, seed, lod)
}

/// Footprint of a house variant in tiles: width (along the roof ridge, X)
/// and depth (Z). The door is in the middle of the `+Z` side.
pub fn house_footprint(variant: u8) -> IVec2 {
    const SIZES: [(i32, i32); PropLibrary::VARIANTS] = [(5, 4), (6, 4), (5, 5), (7, 5), (4, 4), (6, 5)];
    let (w, d) = SIZES[variant as usize % SIZES.len()];
    ivec2(w, d)
}

fn build_variant(kind: PropKind, variant: usize, seed: u32, lod: usize) -> Mesh {
    let mut b = MeshBuilder::new();
    b.jitter_seed(seed);
    let mut r = Rng::new(seed as u64);
    match kind {
        PropKind::Oak => oak(&mut b, &mut r, lod),
        PropKind::Birch => birch(&mut b, &mut r, lod),
        PropKind::Pine => pine(&mut b, &mut r, lod, false),
        PropKind::SnowPine => pine(&mut b, &mut r, lod, true),
        PropKind::Palm => palm(&mut b, &mut r, lod),
        PropKind::JungleTree => jungle_tree(&mut b, &mut r, lod),
        PropKind::Acacia => acacia(&mut b, &mut r, lod),
        PropKind::SwampTree => swamp_tree(&mut b, &mut r, lod),
        PropKind::DeadTree => dead_tree(&mut b, &mut r, lod),
        PropKind::Cactus => cactus(&mut b, &mut r, lod),
        PropKind::Bush => bush(&mut b, &mut r, lod),
        PropKind::DryBush => dry_bush(&mut b, &mut r),
        PropKind::Fern => fern(&mut b, &mut r),
        PropKind::Flowers => flowers(&mut b, &mut r, seed),
        PropKind::GrassTuft => grass_tuft(&mut b, &mut r),
        PropKind::Reeds => reeds(&mut b, &mut r),
        PropKind::Mushroom => mushrooms(&mut b, &mut r),
        PropKind::Rock => rock(&mut b, &mut r, seed, false),
        PropKind::SnowRock => rock(&mut b, &mut r, seed, true),
        PropKind::Boulder => boulder(&mut b, &mut r, seed, lod),
        PropKind::Stump => stump(&mut b, &mut r),
        PropKind::Driftwood => driftwood(&mut b, &mut r),
        PropKind::Fence => fence(&mut b),
        PropKind::Well => well(&mut b, lod),
        PropKind::Barrel => barrel(&mut b),
        PropKind::Crate => crate_box(&mut b, &mut r),
        PropKind::HayBale => hay_bale(&mut b),
        PropKind::LampPost => lamp_post(&mut b),
        PropKind::MarketStall => market_stall(&mut b, &mut r),
        PropKind::Signpost => signpost(&mut b),
        PropKind::House => house(&mut b, &mut r, variant, lod),
    }
    b.build()
}

const SNOW: Color = hex(0xeef3f7);

fn vary(c: Color, r: &mut Rng, hue: f32, sat: f32, light: f32) -> Color {
    c.adjust_hsl(r.signed() * hue, r.signed() * sat, r.signed() * light)
}

/// A faceted double cone: the cheapest shape that still reads as a tree
/// crown from far away.
fn bipyramid(b: &mut MeshBuilder, center: Vec3, radius: f32, up: f32, down: f32) {
    b.prism(5, center - Vec3::Y * down, 0.0, center, radius, false);
    b.cone(5, center, radius, center + Vec3::Y * up);
}

fn oak(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let trunk_h = r.range(1.5, 2.3);
    let trunk_r = r.range(0.2, 0.28);
    let lean = vec2(r.signed(), r.signed()) * 0.2;
    let leaf = vary(hex(0x3f8c36), r, 0.03, 0.06, 0.04);
    let bark = vary(hex(0x6b4a2e), r, 0.0, 0.03, 0.04);
    let crown = r.range(1.25, 1.65);
    let extras: Vec<(Vec3, f32, u32)> = (0..3)
        .map(|_| {
            (
                vec3(r.signed() * 0.95, r.range(-0.2, 0.55), r.signed() * 0.95),
                r.range(0.65, 0.95),
                r.next_u32(),
            )
        })
        .collect();
    let n_extra = r.int(1, 3) as usize;
    let blob_seed = r.next_u32();

    let top = vec3(lean.x, trunk_h, lean.y);
    let center = top + Vec3::Y * crown * 0.55;
    if lod == 2 {
        b.color(leaf).jitter(0.1);
        bipyramid(b, center, crown * 1.05, crown * 0.95, crown * 0.9);
        return;
    }
    b.color(bark).jitter(0.07);
    b.prism(if lod == 0 { 6 } else { 4 }, vec3(0.0, -0.3, 0.0), trunk_r, top, trunk_r * 0.68, false);
    b.color(leaf).jitter(0.11);
    b.blob(center, vec3(crown, crown * 0.78, crown), 0.2, blob_seed);
    if lod == 0 {
        for (off, size, s) in extras.iter().take(n_extra) {
            b.blob(center + *off, Vec3::splat(crown * size * 0.72), 0.22, *s);
        }
    }
    b.sway_by_height(trunk_h * 0.6, trunk_h + crown * 1.5, 0.7);
}

fn birch(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let trunk_h = r.range(2.2, 3.0);
    let lean = vec2(r.signed(), r.signed()) * 0.15;
    let leaf = vary(hex(0x84b848), r, 0.025, 0.05, 0.04);
    let bark = hex(0xdcd7c6);
    let crown = r.range(0.75, 1.0);
    let s1 = r.next_u32();
    let s2 = r.next_u32();
    let off = vec3(r.signed() * 0.35, r.range(-0.9, -0.5), r.signed() * 0.35);

    let top = vec3(lean.x, trunk_h, lean.y);
    let center = top + Vec3::Y * crown * 0.5;
    if lod == 2 {
        b.color(leaf).jitter(0.1);
        bipyramid(b, center, crown, crown * 1.5, crown * 1.4);
        return;
    }
    b.color(bark).jitter(0.05);
    let first = b.vertex_count();
    b.prism(if lod == 0 { 5 } else { 3 }, vec3(0.0, -0.3, 0.0), 0.13, top, 0.08, false);
    // Dark bands: recolour one side of the trunk for the classic look.
    b.recolor_facing(first, vec3(lean.y + 0.6, 0.0, 0.8), 0.75, hex(0x4a463f));
    b.color(leaf).jitter(0.11);
    b.blob(center, vec3(crown, crown * 1.35, crown), 0.2, s1);
    if lod == 0 {
        b.blob(center + off, vec3(crown * 0.8, crown * 0.9, crown * 0.8), 0.2, s2);
    }
    b.sway_by_height(trunk_h * 0.5, trunk_h + crown * 2.0, 0.85);
}

fn pine(b: &mut MeshBuilder, r: &mut Rng, lod: usize, snowy: bool) {
    let trunk_h = r.range(0.7, 1.2);
    let height = r.range(3.6, 5.0);
    let base_r = r.range(1.05, 1.4);
    let tiers = r.int(3, 4) as usize;
    let needle = vary(
        if snowy { hex(0x3b6b55) } else { hex(0x2f6c44) },
        r,
        0.02,
        0.05,
        0.035,
    );
    let bark = vary(hex(0x5a4030), r, 0.0, 0.03, 0.03);
    let lean = vec2(r.signed(), r.signed()) * 0.08;

    if lod == 2 {
        b.color(if snowy { needle.lerp(SNOW, 0.55) } else { needle }).jitter(0.1);
        b.cone(5, vec3(0.0, trunk_h * 0.7, 0.0), base_r, vec3(lean.x, trunk_h + height, lean.y));
        return;
    }
    let sides = if lod == 0 { 7 } else { 5 };
    b.color(bark).jitter(0.06);
    b.prism(if lod == 0 { 5 } else { 3 }, vec3(0.0, -0.3, 0.0), 0.17, vec3(0.0, trunk_h + 0.4, 0.0), 0.12, false);
    let tier_h = height / tiers as f32;
    for i in 0..tiers {
        let t = i as f32 / tiers as f32;
        let y0 = trunk_h + t * height * 0.82;
        let radius = base_r * (1.0 - t * 0.72);
        let apex = vec3(lean.x * (t + 0.3), y0 + tier_h * 1.35, lean.y * (t + 0.3));
        let base = vec3(lean.x * t, y0, lean.y * t);
        let snow_amount = if snowy { 0.35 + 0.5 * t } else { 0.0 };
        b.color(needle.lerp(SNOW, snow_amount)).jitter(0.1);
        b.cone(sides, base, radius, apex);
        if lod == 0 {
            // Underside, visible when looking up a slope at the tree.
            b.color(needle.scale(0.7)).jitter(0.0);
            let pts: Vec<Vec3> = (0..sides)
                .map(|k| {
                    let a = k as f32 / sides as f32 * std::f32::consts::TAU;
                    base + vec3(a.cos() * radius, 0.0, a.sin() * radius)
                })
                .collect();
            b.polygon(&pts);
        }
    }
    b.sway_by_height(trunk_h, trunk_h + height, 0.6);
}

fn palm(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let height = r.range(3.2, 4.4);
    let bend = r.range(0.4, 1.1);
    let bend_dir = r.range(0.0, std::f32::consts::TAU);
    let frond_c = vary(hex(0x4fa23d), r, 0.02, 0.05, 0.04);
    let bark = vary(hex(0x8a6f4a), r, 0.0, 0.03, 0.04);
    let frond_len = r.range(0.9, 1.15);
    let spin = r.range(0.0, 1.0);
    let droops: Vec<f32> = (0..8).map(|_| r.range(0.8, 1.25)).collect();

    let dir = vec3(bend_dir.cos(), 0.0, bend_dir.sin());
    let spine = |t: f32| dir * (bend * t * t) + Vec3::Y * (height * t);
    let top = spine(1.0);

    if lod == 2 {
        b.color(bark);
        b.prism(3, vec3(0.0, -0.2, 0.0), 0.14, top, 0.1, false);
        b.color(frond_c).jitter(0.1);
        bipyramid(b, top, 1.7 * frond_len, 0.45, 0.35);
        return;
    }
    let segs = if lod == 0 { 4 } else { 2 };
    let sides = if lod == 0 { 5 } else { 3 };
    b.color(bark).jitter(0.08);
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let p0 = if i == 0 { spine(0.0) - Vec3::Y * 0.3 } else { spine(t0) };
        b.prism(sides, p0, lerp(0.18, 0.11, t0), spine(t1), lerp(0.18, 0.11, t1), false);
    }
    let fronds = if lod == 0 { 7 } else { 5 };
    b.color(frond_c).jitter(0.12).two_sided(true);
    for i in 0..fronds {
        let a = (i as f32 + spin) / fronds as f32 * std::f32::consts::TAU;
        let droop = droops[i];
        let l = frond_len;
        b.push(Mat4::from_translation(top) * Mat4::from_rotation_y(a));
        let s0 = vec3(0.0, 0.0, 0.0);
        let s1 = vec3(0.85 * l, 0.3, 0.0);
        let s2 = vec3(1.6 * l, -0.2 * droop, 0.0);
        let s3 = vec3(2.15 * l, -0.95 * droop, 0.0);
        let w = |p: Vec3, half: f32, sign: f32| p + vec3(0.0, -half * 0.35, half * sign);
        b.quad(w(s0, 0.1, -1.0), w(s0, 0.1, 1.0), w(s1, 0.34, 1.0), w(s1, 0.34, -1.0));
        if lod == 0 {
            b.quad(w(s1, 0.34, -1.0), w(s1, 0.34, 1.0), w(s2, 0.26, 1.0), w(s2, 0.26, -1.0));
            b.tri(w(s2, 0.26, -1.0), w(s2, 0.26, 1.0), s3);
        } else {
            b.tri(w(s1, 0.34, -1.0), w(s1, 0.34, 1.0), s3);
        }
        b.pop();
    }
    b.two_sided(false);
    b.sway_by_height(height * 0.4, height + 0.5, 0.9);
}

fn jungle_tree(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let height = r.range(3.8, 5.4);
    let lean = vec2(r.signed(), r.signed()) * 0.3;
    let leaf = vary(hex(0x2c9143), r, 0.025, 0.05, 0.035);
    let bark = vary(hex(0x5d4632), r, 0.0, 0.03, 0.03);
    let crown = r.range(1.8, 2.4);
    let s1 = r.next_u32();
    let subs: Vec<(Vec3, f32, u32)> = (0..3)
        .map(|_| {
            let a = r.range(0.0, std::f32::consts::TAU);
            let d = r.range(0.9, 1.5);
            (
                vec3(a.cos() * d, r.range(-1.9, -0.9), a.sin() * d),
                r.range(0.7, 1.0),
                r.next_u32(),
            )
        })
        .collect();
    let root_spin = r.range(0.0, 2.0);

    let top = vec3(lean.x, height, lean.y);
    let center = top + Vec3::Y * 0.3;
    if lod == 2 {
        b.color(leaf).jitter(0.1);
        bipyramid(b, center, crown, crown * 0.6, crown * 0.75);
        return;
    }
    b.color(bark).jitter(0.07);
    b.prism(if lod == 0 { 6 } else { 4 }, vec3(0.0, -0.3, 0.0), 0.34, top, 0.2, false);
    if lod == 0 {
        // Buttress roots.
        b.two_sided(true);
        for i in 0..3 {
            let a = (i as f32 + root_spin) / 3.0 * std::f32::consts::TAU;
            b.push(Mat4::from_rotation_y(a));
            b.tri(vec3(0.25, -0.2, 0.0), vec3(1.0, -0.2, 0.0), vec3(0.25, 1.1, 0.0));
            b.pop();
        }
        b.two_sided(false);
    }
    b.color(leaf).jitter(0.12);
    b.blob(center, vec3(crown, crown * 0.45, crown), 0.2, s1);
    if lod == 0 {
        for (off, size, s) in &subs {
            b.blob(center + *off, vec3(size * 1.1, size * 0.6, size * 1.1), 0.22, *s);
        }
    }
    b.sway_by_height(height * 0.6, height + crown, 0.6);
}

fn acacia(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let fork_h = r.range(1.2, 1.7);
    let leaf = vary(hex(0x8aa13c), r, 0.02, 0.05, 0.04);
    let bark = vary(hex(0x6a5540), r, 0.0, 0.03, 0.03);
    let lean = vec2(r.signed(), r.signed()) * 0.35;
    let spin = r.range(0.0, std::f32::consts::TAU);
    let branches: Vec<(f32, f32, f32, u32)> = (0..3)
        .map(|_| (r.range(0.9, 1.5), r.range(1.0, 1.6), r.range(1.0, 1.45), r.next_u32()))
        .collect();
    let n = r.int(2, 3) as usize;

    let fork = vec3(lean.x, fork_h, lean.y);
    if lod == 2 {
        b.color(leaf).jitter(0.1);
        bipyramid(b, fork + Vec3::Y * 1.3, 2.0, 0.35, 0.5);
        return;
    }
    let sides = if lod == 0 { 5 } else { 3 };
    b.color(bark).jitter(0.07);
    b.prism(sides, vec3(0.0, -0.3, 0.0), 0.2, fork, 0.14, false);
    for (i, (reach, rise, pad, s)) in branches.iter().take(n).enumerate() {
        let a = spin + i as f32 / n as f32 * std::f32::consts::TAU;
        let tip = fork + vec3(a.cos() * reach, *rise, a.sin() * reach);
        b.color(bark).jitter(0.07);
        b.prism(sides.min(4), fork, 0.11, tip, 0.06, false);
        b.color(leaf).jitter(0.11);
        b.blob(tip + Vec3::Y * 0.12, vec3(*pad, 0.3, *pad), 0.18, *s);
    }
    b.sway_by_height(fork_h, fork_h + 2.0, 0.5);
}

fn swamp_tree(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let height = r.range(2.0, 2.8);
    let lean = vec2(r.signed(), r.signed()) * 0.35;
    let leaf = vary(hex(0x5f7d3b), r, 0.02, 0.05, 0.035);
    let moss = leaf.adjust_hsl(0.02, -0.05, 0.08);
    let bark = vary(hex(0x4f4436), r, 0.0, 0.03, 0.03);
    let crown = r.range(1.4, 1.9);
    let s1 = r.next_u32();
    let spin = r.range(0.0, 1.0);
    let hangs: Vec<f32> = (0..7).map(|_| r.range(0.7, 1.4)).collect();

    let top = vec3(lean.x, height, lean.y);
    let center = top + Vec3::Y * 0.35;
    if lod == 2 {
        b.color(leaf).jitter(0.1);
        bipyramid(b, center, crown, crown * 0.5, crown * 0.7);
        return;
    }
    b.color(bark).jitter(0.08);
    b.prism(if lod == 0 { 6 } else { 4 }, vec3(0.0, -0.3, 0.0), 0.42, top, 0.2, false);
    b.color(leaf).jitter(0.12);
    b.blob(center, vec3(crown, crown * 0.42, crown), 0.22, s1);
    if lod == 0 {
        // Curtains of hanging moss around the rim.
        b.color(moss).jitter(0.1).two_sided(true);
        for (i, len) in hangs.iter().enumerate() {
            let a = (i as f32 + spin) / hangs.len() as f32 * std::f32::consts::TAU;
            let rim = center + vec3(a.cos(), -0.15, a.sin()) * vec3(crown * 0.8, 1.0, crown * 0.8);
            let side = vec3(-a.sin(), 0.0, a.cos()) * 0.22;
            b.tri(rim - side, rim + side, rim - Vec3::Y * *len);
        }
        b.two_sided(false);
    }
    b.sway_by_height(height * 0.5, height + crown, 0.6);
}

fn dead_tree(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let height = r.range(2.2, 3.2);
    let lean = vec2(r.signed(), r.signed()) * 0.4;
    let bark = vary(hex(0x6f655a), r, 0.0, 0.02, 0.04);
    let branches: Vec<(f32, f32, f32, f32)> = (0..4)
        .map(|_| {
            (
                r.range(0.4, 0.85),
                r.range(0.0, std::f32::consts::TAU),
                r.range(0.6, 1.2),
                r.range(0.4, 1.0),
            )
        })
        .collect();
    let n = r.int(2, 4) as usize;

    let top = vec3(lean.x, height, lean.y);
    b.color(bark).jitter(0.08);
    if lod == 2 {
        b.prism(3, vec3(0.0, -0.2, 0.0), 0.2, top, 0.05, false);
        return;
    }
    let sides = if lod == 0 { 5 } else { 3 };
    b.prism(sides, vec3(0.0, -0.3, 0.0), 0.22, top, 0.06, false);
    for (t, a, len, rise) in branches.iter().take(n) {
        let p = top * *t;
        let tip = p + vec3(a.cos() * len, *rise, a.sin() * len);
        b.prism(sides.min(4), p, 0.07, tip, 0.02, false);
    }
}

fn cactus(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let height = r.range(1.7, 2.6);
    let green = vary(hex(0x4f8f45), r, 0.02, 0.05, 0.035);
    let arms: Vec<(f32, f32, f32, f32)> = (0..2)
        .map(|_| {
            (
                r.range(0.0, std::f32::consts::TAU),
                r.range(0.6, 1.2),
                r.range(0.5, 0.95),
                r.range(0.5, 0.65),
            )
        })
        .collect();
    let n = r.int(0, 2) as usize;

    let sides = if lod == 0 { 6 } else { 4 };
    b.color(green).jitter(0.09);
    b.prism(sides, vec3(0.0, -0.2, 0.0), 0.3, vec3(0.0, height, 0.0), 0.27, false);
    b.cone(sides, vec3(0.0, height, 0.0), 0.27, vec3(0.0, height + 0.2, 0.0));
    for (i, (a, y, up, out)) in arms.iter().take(n).enumerate() {
        let a = *a + i as f32 * std::f32::consts::PI;
        b.push(Mat4::from_translation(vec3(0.0, *y, 0.0)) * Mat4::from_rotation_y(a));
        b.cuboid(vec3(0.15, -0.13, -0.13), vec3(*out + 0.13, 0.13, 0.13));
        b.prism(sides.min(5), vec3(*out, 0.0, 0.0), 0.15, vec3(*out, *up, 0.0), 0.13, false);
        b.cone(sides.min(5), vec3(*out, *up, 0.0), 0.13, vec3(*out, *up + 0.14, 0.0));
        b.pop();
    }
}

fn bush(b: &mut MeshBuilder, r: &mut Rng, lod: usize) {
    let leaf = vary(hex(0x4a8f3a), r, 0.03, 0.06, 0.04);
    let size = r.range(0.45, 0.62);
    let s1 = r.next_u32();
    let s2 = r.next_u32();
    let off = vec3(r.signed() * 0.3, r.range(-0.05, 0.1), r.signed() * 0.3);
    b.color(leaf).jitter(0.12);
    if lod >= 1 {
        b.cone(5, vec3(0.0, -0.05, 0.0), size * 1.1, vec3(off.x * 0.3, size * 1.5, off.z * 0.3));
        return;
    }
    b.blob(vec3(0.0, size * 0.6, 0.0), vec3(size, size * 0.8, size), 0.22, s1);
    b.blob(vec3(0.0, size * 0.5, 0.0) + off, Vec3::splat(size * 0.7), 0.22, s2);
    b.sway_by_height(0.1, size * 1.6, 0.4);
}

fn dry_bush(b: &mut MeshBuilder, r: &mut Rng) {
    let twig = vary(hex(0x9a8a5a), r, 0.01, 0.04, 0.04);
    b.color(twig).jitter(0.12).two_sided(true);
    let n = r.int(5, 7);
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU + r.range(-0.3, 0.3);
        let reach = r.range(0.25, 0.5);
        let h = r.range(0.35, 0.65);
        let tip = vec3(a.cos() * reach, h, a.sin() * reach);
        let side = vec3(-a.sin(), 0.0, a.cos()) * 0.07;
        b.tri(-side, side, tip);
    }
    b.two_sided(false);
    b.sway_by_height(0.0, 0.6, 0.5);
}

fn fern(b: &mut MeshBuilder, r: &mut Rng) {
    let leaf = vary(hex(0x4c9a3e), r, 0.02, 0.05, 0.04);
    b.color(leaf).jitter(0.12).two_sided(true);
    let n = r.int(5, 7);
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU + r.range(-0.25, 0.25);
        let len = r.range(0.55, 0.85);
        b.push(Mat4::from_rotation_y(a));
        let base = vec3(0.0, 0.03, 0.0);
        let l = vec3(len * 0.6, 0.38, -0.13);
        let rr = vec3(len * 0.6, 0.38, 0.13);
        let tip = vec3(len, 0.16, 0.0);
        b.tri(base, rr, l);
        b.tri(l, rr, tip);
        b.pop();
    }
    b.two_sided(false);
    b.sway_by_height(0.0, 0.45, 0.6);
}

fn flowers(b: &mut MeshBuilder, r: &mut Rng, seed: u32) {
    const PETALS: [u32; 6] = [0xd9423a, 0xf2c230, 0xf4f1e8, 0x5b7fe0, 0xb565d8, 0xf08a3c];
    let petal = hex(PETALS[(seed >> 3) as usize % PETALS.len()]);
    let stem = hex(0x4c8f3a);
    let n = r.int(3, 5);
    for _ in 0..n {
        let p = vec3(r.signed() * 0.32, 0.0, r.signed() * 0.32);
        let h = r.range(0.22, 0.4);
        let a = r.range(0.0, std::f32::consts::TAU);
        let side = vec3(a.cos(), 0.0, a.sin()) * 0.025;
        b.color(stem).jitter(0.08).two_sided(true);
        b.tri(p - side, p + side, p + Vec3::Y * h);
        b.two_sided(false);
        b.color(vary(petal, r, 0.01, 0.0, 0.04)).jitter(0.1);
        b.pyramid(p + Vec3::Y * (h - 0.02), vec2(0.065, 0.065), p + Vec3::Y * (h + 0.1));
    }
    b.sway_by_height(0.0, 0.4, 0.8);
}

fn grass_tuft(b: &mut MeshBuilder, r: &mut Rng) {
    // Authored nearly white: instances are tinted by the ground colour.
    b.color(hex(0xf0f4e4)).jitter(0.14).two_sided(true);
    let n = r.int(4, 6);
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU + r.range(-0.4, 0.4);
        let d = r.range(0.02, 0.14);
        let base = vec3(a.cos() * d, 0.0, a.sin() * d);
        let h = r.range(0.28, 0.5);
        let tip = base + vec3(a.cos() * 0.16, h, a.sin() * 0.16);
        let side = vec3(-a.sin(), 0.0, a.cos()) * 0.05;
        b.tri(base - side, base + side, tip);
    }
    b.two_sided(false);
    b.sway_by_height(0.0, 0.45, 1.0);
}

fn reeds(b: &mut MeshBuilder, r: &mut Rng) {
    let green = vary(hex(0x7a9a4a), r, 0.02, 0.04, 0.04);
    let n = r.int(5, 7);
    for i in 0..n {
        let p = vec3(r.signed() * 0.3, 0.0, r.signed() * 0.3);
        let h = r.range(0.9, 1.45);
        let a = r.range(0.0, std::f32::consts::TAU);
        let side = vec3(a.cos(), 0.0, a.sin()) * 0.035;
        let tip = p + vec3(r.signed() * 0.12, h, r.signed() * 0.12);
        b.color(green).jitter(0.1).two_sided(true);
        b.tri(p - side, p + side, tip);
        b.two_sided(false);
        if i % 3 == 0 {
            b.color(hex(0x5a3d26)).jitter(0.05);
            b.prism(4, tip - Vec3::Y * 0.3, 0.04, tip - Vec3::Y * 0.08, 0.04, true);
        }
    }
    b.sway_by_height(0.0, 1.4, 0.9);
}

fn mushrooms(b: &mut MeshBuilder, r: &mut Rng) {
    let cap = if r.chance(0.6) { hex(0xc0392b) } else { hex(0xb98a4e) };
    let n = r.int(1, 3);
    for _ in 0..n {
        let p = vec3(r.signed() * 0.25, 0.0, r.signed() * 0.25);
        let s = r.range(0.7, 1.3);
        b.color(hex(0xe8e2d0)).jitter(0.05);
        b.prism(5, p, 0.045 * s, p + Vec3::Y * 0.17 * s, 0.035 * s, false);
        b.color(cap).jitter(0.08);
        b.cone(6, p + Vec3::Y * 0.15 * s, 0.15 * s, p + Vec3::Y * 0.27 * s);
        b.color(hex(0xd8cfb8)).jitter(0.0);
        let pts: Vec<Vec3> = (0..6)
            .map(|k| {
                let a = k as f32 / 6.0 * std::f32::consts::TAU;
                p + vec3(a.cos() * 0.15 * s, 0.15 * s, a.sin() * 0.15 * s)
            })
            .collect();
        b.polygon(&pts);
    }
}

fn rock(b: &mut MeshBuilder, r: &mut Rng, seed: u32, snowy: bool) {
    let stone = vary(hex(0x8d8b84), r, 0.02, 0.02, 0.05);
    let radii = vec3(r.range(0.32, 0.48), r.range(0.22, 0.34), r.range(0.3, 0.44));
    b.color(stone).jitter(0.1);
    let first = b.vertex_count();
    b.blob(vec3(0.0, radii.y * 0.45, 0.0), radii, 0.28, seed);
    if snowy {
        b.recolor_facing(first, Vec3::Y, 0.35, SNOW);
    }
}

fn boulder(b: &mut MeshBuilder, r: &mut Rng, seed: u32, lod: usize) {
    let stone = vary(hex(0x86847d), r, 0.02, 0.02, 0.05);
    let radii = vec3(r.range(0.8, 1.1), r.range(0.65, 0.95), r.range(0.75, 1.0));
    let off = vec3(r.signed() * 0.7, 0.0, r.signed() * 0.7);
    let small = r.range(0.4, 0.6);
    b.color(stone).jitter(0.1);
    b.blob(vec3(0.0, radii.y * 0.5, 0.0), radii, 0.3, seed);
    if lod == 0 {
        b.blob(vec3(off.x, small * 0.5, off.z), Vec3::splat(small), 0.3, seed ^ 0x77);
    }
}

fn stump(b: &mut MeshBuilder, r: &mut Rng) {
    let bark = vary(hex(0x6b4a2e), r, 0.0, 0.03, 0.04);
    let radius = r.range(0.24, 0.32);
    let h = r.range(0.28, 0.42);
    b.color(bark).jitter(0.07);
    b.prism(7, vec3(0.0, -0.15, 0.0), radius * 1.15, vec3(0.0, h, 0.0), radius, false);
    b.color(hex(0xc9a66b)).jitter(0.03);
    let pts: Vec<Vec3> = (0..7)
        .rev()
        .map(|k| {
            let a = k as f32 / 7.0 * std::f32::consts::TAU;
            vec3(a.cos() * radius, h, a.sin() * radius)
        })
        .collect();
    b.polygon(&pts);
}

fn driftwood(b: &mut MeshBuilder, r: &mut Rng) {
    let wood = vary(hex(0x9a8f80), r, 0.0, 0.02, 0.04);
    let len = r.range(1.0, 1.6);
    b.color(wood).jitter(0.08);
    b.push(Mat4::from_translation(vec3(-len * 0.5, 0.1, 0.0)) * Mat4::from_rotation_z(-std::f32::consts::FRAC_PI_2));
    b.prism(5, Vec3::ZERO, 0.13, vec3(0.0, len, 0.0), 0.09, true);
    b.pop();
}

// --- Settlement furniture ---------------------------------------------------

const WOOD: Color = hex(0x8a6a44);
const WOOD_DARK: Color = hex(0x5e4630);
const STONE: Color = hex(0x9b978d);

/// One tile-wide fence section running along X, centred on the tile.
fn fence(b: &mut MeshBuilder) {
    b.color(WOOD_DARK).jitter(0.06);
    for x in [-0.5, 0.5] {
        b.cuboid(vec3(x - 0.06, -0.2, -0.06), vec3(x + 0.06, 0.95, 0.06));
    }
    b.color(WOOD).jitter(0.06);
    b.cuboid(vec3(-0.5, 0.62, -0.035), vec3(0.5, 0.76, 0.035));
    b.cuboid(vec3(-0.5, 0.28, -0.035), vec3(0.5, 0.42, 0.035));
}

fn well(b: &mut MeshBuilder, lod: usize) {
    let sides = if lod == 0 { 8 } else { 6 };
    b.color(STONE).jitter(0.1);
    b.prism(sides, vec3(0.0, -0.2, 0.0), 0.8, vec3(0.0, 0.7, 0.0), 0.8, false);
    // Rim (top ring) and the dark water inside.
    let ring = |radius: f32, y: f32, k: u32| {
        let a = k as f32 / sides as f32 * std::f32::consts::TAU;
        vec3(a.cos() * radius, y, a.sin() * radius)
    };
    for k in 0..sides {
        let j = (k + 1) % sides;
        b.quad(ring(0.8, 0.7, j), ring(0.8, 0.7, k), ring(0.58, 0.7, k), ring(0.58, 0.7, j));
    }
    b.color(hex(0x2c4a66)).jitter(0.0);
    let water: Vec<Vec3> = (0..sides).rev().map(|k| ring(0.58, 0.45, k)).collect();
    b.polygon(&water);
    if lod < 2 {
        b.color(WOOD_DARK).jitter(0.05);
        for x in [-0.7, 0.7] {
            b.cuboid(vec3(x - 0.07, 0.6, -0.07), vec3(x + 0.07, 1.9, 0.07));
        }
        b.color(hex(0x9c4a32)).jitter(0.08);
        b.gable_roof(vec2(-0.85, -0.45), vec2(0.85, 0.45), 1.85, 0.5, 0.1);
    }
}

fn barrel(b: &mut MeshBuilder) {
    b.color(WOOD).jitter(0.08);
    b.prism(8, vec3(0.0, 0.0, 0.0), 0.3, vec3(0.0, 0.42, 0.0), 0.36, false);
    b.prism(8, vec3(0.0, 0.42, 0.0), 0.36, vec3(0.0, 0.85, 0.0), 0.3, false);
    b.color(WOOD_DARK).jitter(0.03);
    let top: Vec<Vec3> = (0..8)
        .rev()
        .map(|k| {
            let a = k as f32 / 8.0 * std::f32::consts::TAU;
            vec3(a.cos() * 0.3, 0.85, a.sin() * 0.3)
        })
        .collect();
    b.polygon(&top);
}

fn crate_box(b: &mut MeshBuilder, r: &mut Rng) {
    let s = r.range(0.32, 0.42);
    b.color(vary(WOOD, r, 0.0, 0.03, 0.05)).jitter(0.08);
    b.cuboid(vec3(-s, 0.0, -s), vec3(s, s * 2.0, s));
}

fn hay_bale(b: &mut MeshBuilder) {
    b.color(hex(0xd8b84e)).jitter(0.1);
    b.push(Mat4::from_translation(vec3(-0.55, 0.55, 0.0)) * Mat4::from_rotation_z(-std::f32::consts::FRAC_PI_2));
    b.prism(8, Vec3::ZERO, 0.55, vec3(0.0, 1.1, 0.0), 0.55, true);
    b.pop();
}

fn lamp_post(b: &mut MeshBuilder) {
    b.color(hex(0x3d3d42)).jitter(0.04);
    b.prism(5, vec3(0.0, -0.2, 0.0), 0.08, vec3(0.0, 2.3, 0.0), 0.06, false);
    b.cuboid(vec3(-0.18, 2.3, -0.18), vec3(0.18, 2.36, 0.18));
    b.color(hex(0xffd978)).jitter(0.0).glow(1.0);
    b.cuboid(vec3(-0.13, 2.36, -0.13), vec3(0.13, 2.66, 0.13));
    b.color(hex(0x3d3d42)).jitter(0.04).glow(0.0);
    b.pyramid(vec3(0.0, 2.66, 0.0), vec2(0.2, 0.2), vec3(0.0, 2.86, 0.0));
}

fn market_stall(b: &mut MeshBuilder, r: &mut Rng) {
    const AWNINGS: [u32; 4] = [0xc0392b, 0x2f6fb5, 0x3c9a4b, 0xd9a520];
    let awning = hex(AWNINGS[r.below(4) as usize]);
    b.color(WOOD_DARK).jitter(0.05);
    for (x, z) in [(-0.9, -0.6), (0.9, -0.6), (-0.9, 0.6), (0.9, 0.6)] {
        b.cuboid(vec3(x - 0.06, -0.2, z - 0.06), vec3(x + 0.06, 2.0, z + 0.06));
    }
    b.color(WOOD).jitter(0.06);
    b.cuboid(vec3(-0.95, 0.75, -0.65), vec3(0.95, 0.88, 0.65));
    // Striped awning: alternate the stall colour with off-white.
    for i in 0..4 {
        let x0 = -1.05 + i as f32 * 0.525;
        b.color(if i % 2 == 0 { awning } else { hex(0xeee6d4) }).jitter(0.04);
        b.two_sided(true);
        b.quad(
            vec3(x0, 2.0, 0.8),
            vec3(x0 + 0.525, 2.0, 0.8),
            vec3(x0 + 0.525, 2.35, -0.75),
            vec3(x0, 2.35, -0.75),
        );
        b.two_sided(false);
    }
    // Goods on the counter.
    for i in 0..3 {
        b.color(hex([0xd9423a, 0xe8b53a, 0x6aa84f][i])).jitter(0.1);
        b.blob(vec3(-0.55 + i as f32 * 0.55, 0.98, 0.0), Vec3::splat(0.13), 0.1, r.next_u32());
    }
}

fn signpost(b: &mut MeshBuilder) {
    b.color(WOOD_DARK).jitter(0.05);
    b.cuboid(vec3(-0.06, -0.2, -0.06), vec3(0.06, 1.7, 0.06));
    b.color(WOOD).jitter(0.06);
    b.cuboid(vec3(-0.05, 1.25, -0.03), vec3(0.75, 1.55, 0.03));
    b.cuboid(vec3(-0.7, 0.9, -0.03), vec3(0.05, 1.18, 0.03));
}

fn house(b: &mut MeshBuilder, r: &mut Rng, variant: usize, lod: usize) {
    const WALLS: [u32; 6] = [0xd8cfb8, 0xb9a98a, 0x9f9a8e, 0xcdbb9c, 0x8f7050, 0xe2dacb];
    const ROOFS: [u32; 6] = [0x8f3d2b, 0x5e4a38, 0x4c5b6b, 0xb38d3c, 0x6e3232, 0x41603f];
    let size = house_footprint(variant as u8);
    // Leave a strip of ground between the walls and the edge of the
    // footprint so neighbouring tiles do not look walled-in.
    let hw = size.x as f32 * 0.5 - 0.4;
    let hd = size.y as f32 * 0.5 - 0.4;
    let wall_top = r.range(2.7, 3.2);
    let rise = hd * r.range(0.75, 0.95);
    let wall = hex(WALLS[variant % WALLS.len()]);
    let roof = hex(ROOFS[(variant + r.below(2) as usize * 3) % ROOFS.len()]);

    // Stone footing, sunk into the ground so slopes never show a gap.
    b.color(STONE.scale(0.85)).jitter(0.08);
    b.cuboid(vec3(-hw - 0.06, -0.9, -hd - 0.06), vec3(hw + 0.06, 0.3, hd + 0.06));
    b.color(wall).jitter(0.035);
    b.cuboid(vec3(-hw, 0.3, -hd), vec3(hw, wall_top, hd));
    // Gable ends: fill the triangle under the roof.
    for x in [-hw, hw] {
        let (a, c) = (vec3(x, wall_top, -hd), vec3(x, wall_top, hd));
        let top = vec3(x, wall_top + rise * 0.97, 0.0);
        if x < 0.0 {
            b.tri(a, c, top);
        } else {
            b.tri(c, a, top);
        }
    }
    b.color(roof).jitter(0.05);
    b.gable_roof(vec2(-hw, -hd), vec2(hw, hd), wall_top - 0.05, rise + 0.05, 0.35);

    if lod < 2 {
        // Door, in the middle of the front.
        b.color(WOOD_DARK).jitter(0.04);
        b.cuboid(vec3(-0.5, 0.2, hd - 0.02), vec3(0.5, 2.15, hd + 0.07));
        b.color(STONE).jitter(0.05);
        b.cuboid(vec3(-0.75, 0.0, hd), vec3(0.75, 0.22, hd + 0.55));
        // Chimney.
        let cx = hw * r.range(0.3, 0.7) * if r.chance(0.5) { 1.0 } else { -1.0 };
        b.color(STONE.scale(0.9)).jitter(0.07);
        b.cuboid(vec3(cx - 0.3, wall_top, -hd * 0.5 - 0.3), vec3(cx + 0.3, wall_top + rise + 0.75, -hd * 0.5 + 0.3));
    }
    if lod < 2 {
        // Windows either side of the door and on the back wall. Most have
        // a light behind them after dark; from a distance only the glass
        // is drawn, which is what shows a village at night.
        let glass = hex(0x34506a);
        let frame = WOOD_DARK;
        let mut window = |b: &mut MeshBuilder, x: f32, z: f32, out: f32| {
            if lod == 0 {
                b.color(frame).jitter(0.03);
                b.cuboid(vec3(x - 0.42, 1.25, z - 0.03 + out * 0.5), vec3(x + 0.42, 2.1, z + 0.03 + out * 0.5));
            }
            b.color(glass).jitter(0.02).glow(if r.chance(0.7) { 0.9 } else { 0.0 });
            if lod == 0 {
                b.cuboid(vec3(x - 0.33, 1.33, z - 0.03 + out), vec3(x + 0.33, 2.02, z + 0.03 + out));
            } else {
                // Just the pane, facing out of the wall.
                let (s, face) = (out.signum(), z + out + 0.03 * out.signum());
                b.quad(
                    vec3(x - 0.33 * s, 1.33, face),
                    vec3(x + 0.33 * s, 1.33, face),
                    vec3(x + 0.33 * s, 2.02, face),
                    vec3(x - 0.33 * s, 2.02, face),
                );
            }
            b.glow(0.0);
        };
        let wx = (hw - 0.9).max(1.2);
        window(b, -wx, hd, 0.04);
        window(b, wx, hd, 0.04);
        window(b, -wx * 0.5, -hd, -0.04);
        window(b, wx * 0.5, -hd, -0.04);
    }
    if lod == 0 {
        // Timber posts at the corners.
        b.color(WOOD_DARK).jitter(0.04);
        for (x, z) in [(-hw, -hd), (hw, -hd), (-hw, hd), (hw, hd)] {
            b.cuboid(vec3(x - 0.09, 0.3, z - 0.09), vec3(x + 0.09, wall_top, z + 0.09));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_round_trip() {
        for (i, k) in PropKind::ALL.iter().enumerate() {
            assert_eq!(*k as usize, i);
            assert_eq!(PropKind::from_u8(i as u8), *k);
            assert!(!k.name().is_empty());
            let (lo, hi) = k.scale_range();
            assert!(lo > 0.0 && hi >= lo);
        }
    }

    #[test]
    fn library_meshes_are_valid_and_get_cheaper_with_distance() {
        let lib = PropLibrary::new();
        for kind in PropKind::ALL {
            for variant in 0..PropLibrary::VARIANTS as u8 {
                let tris: Vec<usize> = (0..PROP_LODS)
                    .map(|lod| lib.mesh(kind, variant, lod).triangle_count())
                    .collect();
                assert!(tris[0] > 0, "{} has no geometry", kind.name());
                assert!(tris[0] >= tris[1] && tris[1] >= tris[2], "{}: {tris:?}", kind.name());
                assert!(tris[0] <= 400, "{} is too heavy: {tris:?}", kind.name());
                for lod in 0..PROP_LODS {
                    let m = lib.mesh(kind, variant, lod);
                    assert_eq!(m.indices.len() % 3, 0);
                    assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
                    let bounds = m.bounds();
                    // Props sit on the ground at the origin and stay near it.
                    assert!(bounds.min.y > -1.0 && bounds.max.y < 9.0, "{}: {bounds:?}", kind.name());
                    assert!(bounds.min.x > -4.0 && bounds.max.x < 4.0, "{}: {bounds:?}", kind.name());
                    for v in &m.vertices {
                        assert!(v.pos.iter().all(|c| c.is_finite()));
                    }
                }
            }
        }
    }

    #[test]
    fn only_lamps_and_windows_glow() {
        let lib = PropLibrary::new();
        let glowing = |kind, variant, lod| {
            let m: &Mesh = lib.mesh(kind, variant, lod);
            m.vertices.iter().filter(|v| v.color[3] < 255).count()
        };
        let mut lit_houses = 0;
        for kind in PropKind::ALL {
            for variant in 0..PropLibrary::VARIANTS as u8 {
                let counts = [glowing(kind, variant, 0), glowing(kind, variant, 1), glowing(kind, variant, 2)];
                match kind {
                    PropKind::LampPost => {
                        assert!(counts[0] > 0 && counts[1] > 0, "lamp glass must glow: {counts:?}");
                    }
                    PropKind::House => {
                        // Windows are lit at random, the same ones near and
                        // far; from very far away they are not drawn.
                        assert_eq!(counts[0] > 0, counts[1] > 0, "variant {variant}: {counts:?}");
                        assert_eq!(counts[2], 0);
                        lit_houses += (counts[0] > 0) as usize;
                    }
                    _ => assert_eq!(counts, [0, 0, 0], "{} should not glow", kind.name()),
                }
                assert_eq!(kind.light().is_some(), kind == PropKind::LampPost);
            }
        }
        assert!(lit_houses >= PropLibrary::VARIANTS - 1, "most houses should have a lit window");
        // The light sits inside the lamp's glass.
        let (height, reach) = PropKind::LampPost.light().unwrap();
        let glass = lib.mesh(PropKind::LampPost, 0, 0).vertices.iter().filter(|v| v.color[3] < 255);
        let (lo, hi) = glass.fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v.pos[1]), hi.max(v.pos[1])));
        assert!(lo < height && height < hi, "light at {height}, glass {lo}..{hi}");
        assert!(reach > 4.0);
    }

    #[test]
    fn library_is_deterministic() {
        let a = PropLibrary::new();
        let b = PropLibrary::new();
        for kind in [PropKind::Oak, PropKind::Palm, PropKind::Boulder, PropKind::Flowers] {
            assert_eq!(a.mesh(kind, 2, 0).vertices, b.mesh(kind, 2, 0).vertices);
        }
    }

    #[test]
    fn variants_differ() {
        let lib = PropLibrary::new();
        assert_ne!(
            lib.mesh(PropKind::Oak, 0, 0).vertices,
            lib.mesh(PropKind::Oak, 1, 0).vertices
        );
    }

    #[test]
    fn trees_sway_at_the_top_but_not_at_the_base() {
        let lib = PropLibrary::new();
        let m = lib.mesh(PropKind::Oak, 0, 0);
        let lowest = m.vertices.iter().min_by(|a, b| a.pos[1].total_cmp(&b.pos[1])).unwrap();
        let highest = m.vertices.iter().max_by(|a, b| a.pos[1].total_cmp(&b.pos[1])).unwrap();
        assert_eq!(lowest.normal[3], 0);
        assert!(highest.normal[3] > 40);
    }
}
