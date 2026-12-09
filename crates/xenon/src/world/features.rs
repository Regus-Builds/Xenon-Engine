//! Large-scale world features, planned once on the overview grid: rivers
//! that run from the hills to the sea, settlements on good land and the
//! roads that join them.
//!
//! Because the world is finite the whole of it can be analysed up front:
//!
//! * **Rivers** come from a drainage analysis. Depressions are filled with
//!   the priority-flood algorithm so every piece of land has a downhill
//!   route to the sea; the number of cells draining through each cell gives
//!   the flow, and cells with enough flow become river. Channels are carved
//!   into the terrain so the water surface only ever descends.
//! * **Settlements** go on flat, temperate land away from the water's edge,
//!   spaced well apart.
//! * **Roads** are least-cost paths between neighbouring settlements that
//!   prefer gentle slopes, and ford rivers where they must cross.
//!
//! The plan is stored as smoothed polylines in a spatial hash, so chunk
//! generation can ask "what is near this point?" in constant time.

use super::biome::{Biome, Ground, PATH_COLOR, PAVING_COLOR, RIVERBED_COLOR};
use super::chunk::{flags, Prop, Tile};
use super::overview::feature;
use super::props::{house_footprint, PropKind};
use super::{ChunkCoord, WorldConfig, CHUNK_SIZE};
use crate::color::Color;
use crate::math::*;
use crate::noise::simplex2;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Catchment area (in tiles squared) needed before a stream becomes a river.
const RIVER_CATCHMENT: f32 = 26_000.0;
/// How far below the surrounding land a river's surface sits.
const RIVER_CUT: f32 = 0.9;
/// Deepest gorge a river may cut to keep flowing downhill.
const MAX_GORGE: f32 = 12.0;
/// Height of the bank above the water at the edge of a river's influence.
const LEVEE: f32 = 0.35;
/// Width over which a raised bank falls back to the natural ground.
const APRON: f32 = 4.0;
/// Water depth at a ford: shallow enough to wade.
const FORD_DEPTH: f32 = 0.2;
/// Half-width of a road, in tiles.
const ROAD_HALF_WIDTH: f32 = 1.3;
/// Distance over which a road's cutting blends into the hillside.
const ROAD_BLEND: f32 = 4.0;
/// Distance over which a settlement's levelled ground blends out.
const SETTLEMENT_BLEND: f32 = 14.0;
/// Radius of the paved square at the heart of a settlement.
pub const PLAZA_RADIUS: f32 = 4.6;

const NONE: u32 = u32::MAX;
const BUCKET: f32 = 16.0;

// Attribute slots of river segments.
const R_LEVEL: usize = 0;
const R_DEPTH: usize = 1;
const R_HALF_WIDTH: usize = 2;
const R_BANK: usize = 3;
// Attribute slots of road segments.
const P_HEIGHT: usize = 0;
const P_HALF_WIDTH: usize = 1;

/// The coarse height survey the planner works from.
pub(crate) struct Survey<'a> {
    pub step: i32,
    pub nx: usize,
    pub nz: usize,
    pub sea: f32,
    pub heights: &'a [f32],
    pub biomes: &'a [u8],
}

impl Survey<'_> {
    fn is_land(&self, c: usize) -> bool {
        self.heights[c] > self.sea
    }

    fn position(&self, c: usize) -> Vec2 {
        vec2(((c % self.nx) as i32 * self.step) as f32, ((c / self.nx) as i32 * self.step) as f32)
    }

    fn cell_at(&self, p: Vec2) -> usize {
        let ix = ((p.x / self.step as f32).round() as i64).clamp(0, self.nx as i64 - 1) as usize;
        let iz = ((p.y / self.step as f32).round() as i64).clamp(0, self.nz as i64 - 1) as usize;
        iz * self.nx + ix
    }

    /// The up-to-eight neighbours of a cell with their distance in cells.
    fn neighbours(&self, c: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        const OFFSETS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)];
        let (ix, iz) = ((c % self.nx) as i32, (c / self.nx) as i32);
        OFFSETS.iter().filter_map(move |&(dx, dz)| {
            let (x, z) = (ix + dx, iz + dz);
            if x < 0 || z < 0 || x >= self.nx as i32 || z >= self.nz as i32 {
                return None;
            }
            let dist = if dx != 0 && dz != 0 { std::f32::consts::SQRT_2 } else { 1.0 };
            Some((z as usize * self.nx + x as usize, dist))
        })
    }
}

/// A heap entry ordered so the *smallest* key pops first.
#[derive(Clone, Copy, PartialEq)]
struct MinKey(f32, u32);

impl Eq for MinKey {}

impl Ord for MinKey {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then_with(|| other.1.cmp(&self.1))
    }
}

impl PartialOrd for MinKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A straight piece of a river or road with attributes at both ends.
#[derive(Clone, Copy, Debug)]
struct Segment {
    a: Vec2,
    b: Vec2,
    attr_a: [f32; 4],
    attr_b: [f32; 4],
}

/// Polylines in a spatial hash.
#[derive(Default)]
struct SegmentSet {
    segments: Vec<Segment>,
    buckets: HashMap<(i32, i32), Vec<u32>>,
}

impl SegmentSet {
    fn bucket_of(p: Vec2) -> (i32, i32) {
        ((p.x / BUCKET).floor() as i32, (p.y / BUCKET).floor() as i32)
    }

    /// Adds a segment that influences points up to `reach` away from it.
    fn push(&mut self, segment: Segment, reach: f32) {
        let index = self.segments.len() as u32;
        self.segments.push(segment);
        let lo = Self::bucket_of(segment.a.min(segment.b) - Vec2::splat(reach));
        let hi = Self::bucket_of(segment.a.max(segment.b) + Vec2::splat(reach));
        for bz in lo.1..=hi.1 {
            for bx in lo.0..=hi.0 {
                self.buckets.entry((bx, bz)).or_default().push(index);
            }
        }
    }

    /// Adds a polyline of `(position, attributes)` points.
    fn push_polyline(&mut self, points: &[(Vec2, [f32; 4])], reach: impl Fn(&[f32; 4]) -> f32) {
        for pair in points.windows(2) {
            let ((a, attr_a), (b, attr_b)) = (pair[0], pair[1]);
            if a.distance_squared(b) < 1e-6 {
                continue;
            }
            let r = reach(&attr_a).max(reach(&attr_b));
            self.push(Segment { a, b, attr_a, attr_b }, r);
        }
    }

    /// The segment whose edge (centre line widened by the half-width stored
    /// in attribute `width_slot`) is nearest to `p`. Returns the distance
    /// to its centre line and the attributes interpolated at the nearest
    /// point.
    fn nearest(&self, p: Vec2, width_slot: usize) -> Option<(f32, [f32; 4])> {
        let bucket = self.buckets.get(&Self::bucket_of(p))?;
        let mut best: Option<(f32, f32, [f32; 4])> = None;
        for &i in bucket {
            let s = &self.segments[i as usize];
            let ab = s.b - s.a;
            let t = ((p - s.a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
            let d = p.distance(s.a + ab * t);
            let width = lerp(s.attr_a[width_slot], s.attr_b[width_slot], t);
            let signed = d - width;
            if best.is_none_or(|b| signed < b.0) {
                let mut attr = [0.0; 4];
                for k in 0..4 {
                    attr[k] = lerp(s.attr_a[k], s.attr_b[k], t);
                }
                best = Some((signed, d, attr));
            }
        }
        best.map(|(_, d, attr)| (d, attr))
    }
}

/// Turns a chain of control points into a smooth polyline: a quadratic
/// B-spline, which passes through the midpoint of every control edge. That
/// property lets a tributary whose last two control points lie on another
/// river end exactly on that river's own curve.
fn smooth(points: &[(Vec2, [f32; 4])], ends_on_curve: bool) -> Vec<(Vec2, [f32; 4])> {
    let n = points.len();
    if n < 3 {
        return points.to_vec();
    }
    let mix = |a: &(Vec2, [f32; 4]), wa: f32, b: &(Vec2, [f32; 4]), wb: f32, c: &(Vec2, [f32; 4]), wc: f32| {
        let mut attr = [0.0; 4];
        for k in 0..4 {
            attr[k] = a.1[k] * wa + b.1[k] * wb + c.1[k] * wc;
        }
        (a.0 * wa + b.0 * wb + c.0 * wc, attr)
    };
    let mid = |a: &(Vec2, [f32; 4]), b: &(Vec2, [f32; 4])| mix(a, 0.5, b, 0.5, a, 0.0);
    let mut out = Vec::with_capacity(n * 3 + 2);
    out.push(points[0]);
    for i in 1..n - 1 {
        let m0 = mid(&points[i - 1], &points[i]);
        let m1 = mid(&points[i], &points[i + 1]);
        if i == 1 {
            out.push(m0);
        }
        for k in 1..=3 {
            let t = k as f32 / 3.0;
            out.push(mix(&m0, (1.0 - t) * (1.0 - t), &points[i], 2.0 * t * (1.0 - t), &m1, t * t));
        }
    }
    if !ends_on_curve {
        out.push(points[n - 1]);
    }
    out
}

/// A house in a settlement.
#[derive(Clone, Copy, Debug)]
struct Building {
    variant: u8,
    /// Quarter turns about the vertical axis; the door faces
    /// `(sin, cos)` of the resulting angle.
    quarter: u8,
    /// Footprint, in tiles, inclusive.
    min: IVec2,
    max: IVec2,
}

#[derive(Clone, Copy, Debug)]
struct Furniture {
    kind: PropKind,
    variant: u8,
    tile: IVec2,
    yaw: f32,
}

/// A village or town.
#[derive(Clone, Debug)]
pub struct Settlement {
    pub name: String,
    /// Centre of the main square.
    pub center: IVec2,
    /// Radius of the levelled, built-up area in tiles.
    pub radius: f32,
    /// Height of its levelled ground.
    pub height: f32,
    seed: u32,
    buildings: Vec<Building>,
    furniture: Vec<Furniture>,
}

impl Settlement {
    fn center_f(&self) -> Vec2 {
        vec2(self.center.x as f32 + 0.5, self.center.y as f32 + 0.5)
    }

    /// Number of houses.
    pub fn house_count(&self) -> usize {
        self.buildings.len()
    }
}

/// The complete feature plan of a world.
#[derive(Default)]
pub struct Features {
    sea: f32,
    rivers: SegmentSet,
    roads: SegmentSet,
    settlements: Vec<Settlement>,
    /// Settlements that may influence each chunk.
    settlement_chunks: HashMap<ChunkCoord, Vec<u16>>,
    /// Overview cells crossed by rivers and roads, for the world map.
    pub(crate) river_cells: Vec<u32>,
    pub(crate) road_cells: Vec<u32>,
}

struct Drainage {
    /// The cell each land cell drains into.
    receiver: Vec<u32>,
    /// Land cells from the highest (after filling) to the lowest.
    order: Vec<u32>,
    river: Vec<bool>,
    flow: Vec<f32>,
    /// Water surface height of river cells.
    level: Vec<f32>,
    ford: Vec<bool>,
    threshold: f32,
}

impl Features {
    pub(crate) fn plan(survey: &Survey, config: &WorldConfig) -> Features {
        let mut features = Features {
            sea: survey.sea,
            ..Default::default()
        };
        if survey.nx < 8 || survey.nz < 8 || !(config.rivers || config.settlements) {
            return features;
        }
        let seed = |stream| derive_seed(config.seed, stream);
        let mut drainage = analyse_drainage(survey);
        if !config.rivers {
            drainage.river.fill(false);
        }
        if config.settlements {
            features.settlements = choose_sites(survey, &drainage, seed(21));
            features.plan_roads(survey, &mut drainage);
        }
        if config.rivers {
            features.build_rivers(survey, &drainage, seed(22));
        }
        for i in 0..features.settlements.len() {
            let mut s = features.settlements[i].clone();
            lay_out(&mut s, &features.roads);
            features.settlements[i] = s;
        }
        features.index_settlements();
        features
    }

    pub fn settlements(&self) -> &[Settlement] {
        &self.settlements
    }

    pub fn is_empty(&self) -> bool {
        self.settlements.is_empty() && self.rivers.segments.is_empty() && self.roads.segments.is_empty()
    }

    fn index_settlements(&mut self) {
        for (i, s) in self.settlements.iter().enumerate() {
            let reach = s.radius + SETTLEMENT_BLEND + 2.0;
            let c = s.center_f();
            let lo = ChunkCoord::from_world(c.x - reach, c.y - reach);
            let hi = ChunkCoord::from_world(c.x + reach, c.y + reach);
            for cz in lo.z..=hi.z {
                for cx in lo.x..=hi.x {
                    self.settlement_chunks.entry(ChunkCoord::new(cx, cz)).or_default().push(i as u16);
                }
            }
        }
    }

    // --- Roads -----------------------------------------------------------------

    fn plan_roads(&mut self, survey: &Survey, drainage: &mut Drainage) {
        let n = self.settlements.len();
        if n < 2 {
            return;
        }
        // Join every settlement to its two nearest neighbours.
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            let mut others: Vec<(f32, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (self.settlements[i].center_f().distance(self.settlements[j].center_f()), j))
                .collect();
            others.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, j) in others.iter().take(2) {
                let pair = (i.min(j), i.max(j));
                if !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
        }

        let mut on_road = vec![false; survey.nx * survey.nz];
        for (i, j) in pairs {
            let (a, b) = (&self.settlements[i], &self.settlements[j]);
            let from = survey.cell_at(a.center_f());
            let to = survey.cell_at(b.center_f());
            let Some(path) = find_road(survey, drainage, &on_road, from, to) else {
                continue;
            };
            // Smooth the road's height along its length so it climbs evenly
            // instead of following every bump.
            let raw: Vec<f32> = path.iter().map(|&c| survey.heights[c as usize].max(survey.sea + 0.8)).collect();
            let mut points: Vec<(Vec2, [f32; 4])> = Vec::with_capacity(path.len() + 2);
            points.push((a.center_f(), [a.height, ROAD_HALF_WIDTH, 0.0, 0.0]));
            for (k, &c) in path.iter().enumerate().skip(1).take(path.len().saturating_sub(2)) {
                let lo = k.saturating_sub(2);
                let hi = (k + 2).min(raw.len() - 1);
                let h = raw[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32;
                points.push((survey.position(c as usize), [h, ROAD_HALF_WIDTH, 0.0, 0.0]));
            }
            points.push((b.center_f(), [b.height, ROAD_HALF_WIDTH, 0.0, 0.0]));
            for &c in &path {
                let c = c as usize;
                if !on_road[c] {
                    on_road[c] = true;
                    self.road_cells.push(c as u32);
                }
                // Where the road meets a river, the river runs shallow.
                if drainage.river[c] {
                    drainage.ford[c] = true;
                    let down = drainage.receiver[c];
                    if down != NONE {
                        drainage.ford[down as usize] = true;
                    }
                    for (m, _) in survey.neighbours(c) {
                        if drainage.river[m] && drainage.receiver[m] == c as u32 {
                            drainage.ford[m] = true;
                        }
                    }
                }
            }
            let line = smooth(&points, false);
            self.roads.push_polyline(&line, |_| ROAD_HALF_WIDTH + ROAD_BLEND + 1.0);
        }
    }

    // --- Rivers ----------------------------------------------------------------

    fn build_rivers(&mut self, survey: &Survey, d: &Drainage, seed: u32) {
        let total = survey.nx * survey.nz;
        let step = survey.step as f32;
        // Attributes of every river cell.
        let attrs = |c: usize| -> (Vec2, [f32; 4]) {
            let p = survey.position(c);
            if !survey.is_land(c) {
                // The mouth: the river meets the sea at sea level.
                return (p, [survey.sea, 1.0, 4.5, 4.0]);
            }
            let jitter = vec2(
                hash2_f32(seed, c as i32, 1) - 0.5,
                hash2_f32(seed, c as i32, 2) - 0.5,
            ) * step * 0.55;
            let p = p + jitter;
            let size = (d.flow[c] / d.threshold).max(1.0);
            let half_width = (1.1 + 0.55 * size.powf(0.4)).clamp(1.6, 5.5);
            // Depth wanders along the course; shallow stretches are natural
            // fords.
            let wander = simplex2(seed, p.x / 70.0, p.y / 70.0);
            let depth = if d.ford[c] {
                FORD_DEPTH
            } else {
                lerp(FORD_DEPTH, 1.15, smoothstep(-0.35, 0.3, wander))
            };
            let cut = (survey.heights[c] - d.level[c]).max(0.0);
            let bank = (3.0 + 1.4 * cut).clamp(3.5, 16.0);
            (p, [d.level[c], depth, half_width, bank])
        };

        // A source is a river cell that no other river cell drains into.
        let mut has_upstream = vec![false; total];
        for c in 0..total {
            if d.river[c] && d.receiver[c] != NONE {
                has_upstream[d.receiver[c] as usize] = true;
            }
        }
        let mut claimed = vec![false; total];
        for &c in &d.order {
            let c = c as usize;
            if !d.river[c] || has_upstream[c] {
                continue;
            }
            // Follow the water down to the sea or to a river already traced.
            let mut chain = vec![c];
            let mut joins = false;
            let mut cur = c;
            loop {
                let next = d.receiver[cur];
                if next == NONE {
                    break;
                }
                let next = next as usize;
                chain.push(next);
                if !survey.is_land(next) {
                    break;
                }
                if claimed[next] {
                    // Carry on one cell further so the smoothed curve ends
                    // on the other river's own curve.
                    let after = d.receiver[next];
                    if after != NONE {
                        chain.push(after as usize);
                        joins = true;
                    }
                    break;
                }
                cur = next;
            }
            let own = chain.len() - if joins { 2 } else { 0 };
            if own < 5 {
                continue; // too short to be worth a river
            }
            for &cell in &chain[..own] {
                if survey.is_land(cell) && !claimed[cell] {
                    claimed[cell] = true;
                    self.river_cells.push(cell as u32);
                }
            }
            let points: Vec<(Vec2, [f32; 4])> = chain.iter().map(|&cell| attrs(cell)).collect();
            let line = smooth(&points, joins);
            self.rivers
                .push_polyline(&line, |a| a[R_HALF_WIDTH] + a[R_BANK] + APRON + 1.0);
        }
    }

    // --- Queries used by chunk generation --------------------------------------

    /// Applies the plan to the raw terrain height at a world position.
    /// Returns the new height, the river surface over the point (if any)
    /// and [`feature`] bits.
    pub(crate) fn modify(&self, x: f32, z: f32, base: f32) -> (f32, Option<f32>, u8) {
        let p = vec2(x, z);
        let mut h = base;
        let mut bits = 0u8;
        let mut water = None;

        // Roads cut into slopes and fill hollows along their course.
        if let Some((d, a)) = self.roads.nearest(p, P_HALF_WIDTH) {
            let half = a[P_HALF_WIDTH];
            if d < half + ROAD_BLEND {
                h = lerp(a[P_HEIGHT], h, smoothstep(half, half + ROAD_BLEND, d));
                if d < half {
                    bits |= feature::ROAD;
                }
            }
        }

        // Settlements stand on levelled ground.
        if !self.settlement_chunks.is_empty() {
            if let Some(list) = self.settlement_chunks.get(&ChunkCoord::from_world(x, z)) {
                for &i in list {
                    let s = &self.settlements[i as usize];
                    let d = p.distance(s.center_f());
                    if d < s.radius + SETTLEMENT_BLEND {
                        h = lerp(s.height, h, smoothstep(s.radius * 0.9, s.radius + SETTLEMENT_BLEND, d));
                        if d < s.radius {
                            bits |= feature::SETTLEMENT;
                        }
                        if d < PLAZA_RADIUS {
                            bits |= feature::PAVED;
                        }
                    }
                }
            }
        }

        // Rivers carve a channel: a flat bed, banks that rise to at least a
        // little above the water (so it can never spill sideways), and an
        // apron where any raised bank falls back to the natural ground.
        if let Some((d, a)) = self.rivers.nearest(p, R_HALF_WIDTH) {
            let (level, depth, half, bank) = (a[R_LEVEL], a[R_DEPTH], a[R_HALF_WIDTH], a[R_BANK]);
            if d < half + bank + APRON {
                let bed = level - depth;
                let edge = bed + depth * 0.3;
                if d <= half {
                    let u = d / half;
                    h = h.min(bed + depth * 0.3 * u * u * u);
                } else if d < half + bank {
                    let t = smoothstep(0.0, 1.0, (d - half) / bank);
                    h = lerp(h.min(edge), h.max(level + LEVEE), t);
                } else {
                    let t = smoothstep(0.0, 1.0, (d - half - bank) / APRON);
                    h = lerp(h.max(level + LEVEE), h, t);
                }
                if d < half + bank && level > self.sea + 0.02 {
                    water = Some(level);
                }
                if d < half + 0.8 {
                    bits |= feature::RIVERBED;
                }
            }
        }
        (h, water, bits)
    }

    /// Ground colour of a tile carrying the given feature bits.
    pub(crate) fn tile_color(&self, bits: u8, natural: Color, tx: i32, tz: i32, seed: u32) -> Color {
        let grain = hash2_f32(seed, tx, tz) - 0.5;
        if bits & feature::RIVERBED != 0 {
            RIVERBED_COLOR.scale(1.0 + grain * 0.12)
        } else if bits & feature::PAVED != 0 {
            let checker = if (tx + tz) & 1 == 0 { 0.94 } else { 1.04 };
            PAVING_COLOR.scale(checker + grain * 0.06)
        } else if bits & feature::ROAD != 0 {
            PATH_COLOR.scale(1.0 + grain * 0.1)
        } else if bits & feature::SETTLEMENT != 0 {
            // Trodden ground: grass worn towards bare earth.
            natural.lerp(PATH_COLOR, 0.22 + grain * 0.08)
        } else {
            natural
        }
    }

    /// Updates a tile's ground type and flags from its feature bits.
    pub(crate) fn apply_to_tile(&self, bits: u8, tile: &mut Tile) {
        if bits & feature::SETTLEMENT != 0 {
            tile.flags |= flags::SETTLEMENT;
        }
        if bits & feature::RIVERBED != 0 {
            tile.ground = Ground::Sand;
        } else if bits & feature::PAVED != 0 {
            // Paving keeps its own colour tile by tile, which shows the
            // cobble pattern; dirt roads blend softly into their verges.
            tile.ground = Ground::Paving;
            tile.flags |= flags::ROAD | flags::OVERLAY;
        } else if bits & feature::ROAD != 0 {
            tile.ground = Ground::Path;
            tile.flags |= flags::ROAD;
        }
    }

    /// Adds the buildings and furniture of any settlement touching a chunk.
    pub(crate) fn place_structures(
        &self,
        coord: ChunkCoord,
        tiles: &mut [Tile],
        props: &mut Vec<Prop>,
        height_at: &dyn Fn(f32, f32) -> f32,
    ) {
        let Some(list) = self.settlement_chunks.get(&coord) else { return };
        let origin = coord.origin_tile();
        let inside = |t: IVec2| t.x >= origin.x && t.y >= origin.y && t.x < origin.x + CHUNK_SIZE && t.y < origin.y + CHUNK_SIZE;
        let index = |t: IVec2| ((t.y - origin.y) * CHUNK_SIZE + (t.x - origin.x)) as usize;
        for &i in list {
            let s = &self.settlements[i as usize];
            for b in &s.buildings {
                for tz in b.min.y.max(origin.y)..=b.max.y.min(origin.y + CHUNK_SIZE - 1) {
                    for tx in b.min.x.max(origin.x)..=b.max.x.min(origin.x + CHUNK_SIZE - 1) {
                        tiles[index(ivec2(tx, tz))].flags |= flags::BLOCKED | flags::PROP;
                    }
                }
                // The chunk holding the centre of the house owns its mesh.
                let cx = (b.min.x + b.max.x + 1) as f32 * 0.5;
                let cz = (b.min.y + b.max.y + 1) as f32 * 0.5;
                if inside(ivec2(cx.floor() as i32, cz.floor() as i32)) {
                    props.push(Prop {
                        kind: PropKind::House,
                        variant: b.variant,
                        pos: vec3(cx, s.height, cz),
                        yaw: b.quarter as f32 * std::f32::consts::FRAC_PI_2,
                        scale: 1.0,
                        tint: [255; 3],
                    });
                }
            }
            for f in &s.furniture {
                if !inside(f.tile) {
                    continue;
                }
                let (x, z) = (f.tile.x as f32 + 0.5, f.tile.y as f32 + 0.5);
                props.push(Prop {
                    kind: f.kind,
                    variant: f.variant,
                    pos: vec3(x, height_at(x, z), z),
                    yaw: f.yaw,
                    scale: 1.0,
                    tint: [255; 3],
                });
                if f.kind.blocks_movement() {
                    tiles[index(f.tile)].flags |= flags::BLOCKED | flags::PROP;
                }
            }
        }
    }

    /// Where a new player should appear: just off the main square of the
    /// first (largest) settlement.
    pub(crate) fn preferred_spawn(&self) -> Option<IVec2> {
        self.settlements.first().map(|s| s.center + ivec2(2, 3))
    }
}

/// Fills depressions, finds where every cell drains and marks the rivers.
fn analyse_drainage(s: &Survey) -> Drainage {
    let total = s.nx * s.nz;
    let mut filled = s.heights.to_vec();
    let mut done = vec![false; total];
    let mut heap = BinaryHeap::new();

    // Priority-flood from the coast inwards: the sea is the outlet.
    for c in 0..total {
        if !s.is_land(c) {
            done[c] = true;
        }
    }
    for c in 0..total {
        let (ix, iz) = (c % s.nx, c / s.nx);
        let border = ix == 0 || iz == 0 || ix == s.nx - 1 || iz == s.nz - 1;
        if !s.is_land(c) {
            if s.neighbours(c).any(|(n, _)| s.is_land(n)) {
                heap.push(MinKey(filled[c], c as u32));
            }
        } else if border {
            done[c] = true;
            heap.push(MinKey(filled[c], c as u32));
        }
    }
    while let Some(MinKey(level, c)) = heap.pop() {
        for (n, dist) in s.neighbours(c as usize) {
            if done[n] {
                continue;
            }
            done[n] = true;
            // The tiny rise keeps water moving across filled flats.
            filled[n] = filled[n].max(level + 1e-3 * dist);
            heap.push(MinKey(filled[n], n as u32));
        }
    }

    // Each land cell drains to its steepest downhill neighbour.
    let mut receiver = vec![NONE; total];
    let mut order: Vec<u32> = Vec::new();
    for c in 0..total {
        if !s.is_land(c) {
            continue;
        }
        order.push(c as u32);
        let mut best = 0.0;
        for (n, dist) in s.neighbours(c) {
            let slope = (filled[c] - filled[n]) / dist;
            if slope > best {
                best = slope;
                receiver[c] = n as u32;
            }
        }
    }
    order.sort_by(|&a, &b| filled[b as usize].total_cmp(&filled[a as usize]).then(a.cmp(&b)));

    // Flow: how many cells drain through each cell.
    let mut flow = vec![0.0f32; total];
    for &c in &order {
        let c = c as usize;
        flow[c] += 1.0;
        if receiver[c] != NONE {
            flow[receiver[c] as usize] += flow[c];
        }
    }
    let threshold = RIVER_CATCHMENT / (s.step * s.step) as f32;
    let river: Vec<bool> = (0..total).map(|c| s.is_land(c) && flow[c] >= threshold).collect();

    // Water level: just below the surrounding land, and never higher than
    // anywhere upstream - the river cuts a gorge rather than climb.
    let mut level = vec![f32::INFINITY; total];
    let mut incoming = vec![f32::INFINITY; total];
    for &c in &order {
        let c = c as usize;
        if !river[c] {
            continue;
        }
        let h = s.heights[c];
        let l = (h - RIVER_CUT).min(incoming[c]).max(h - MAX_GORGE).max(s.sea + 0.05);
        level[c] = l;
        let down = receiver[c];
        if down != NONE {
            incoming[down as usize] = incoming[down as usize].min(l);
        }
    }

    Drainage {
        receiver,
        order,
        river,
        flow,
        level,
        ford: vec![false; total],
        threshold,
    }
}

const NAME_STARTS: [&str; 16] = [
    "Ash", "Black", "Bram", "Cold", "Elm", "Fair", "Green", "High", "Kings", "Long", "Mill", "North", "Oak", "Red", "Stone",
    "West",
];
const NAME_ENDS: [&str; 14] = [
    "ford", "wick", "ton", "ham", "bury", "field", "stead", "bridge", "holt", "mere", "dale", "haven", "cross", "well",
];

/// Picks where settlements go: flat, temperate, dry land, well apart.
fn choose_sites(s: &Survey, drainage: &Drainage, seed: u32) -> Vec<Settlement> {
    let step = s.step as f32;
    let world = vec2((s.nx - 1) as f32 * step, (s.nz - 1) as f32 * step);
    let land_cells = (0..s.nx * s.nz).filter(|&c| s.is_land(c)).count();
    let land_tiles = land_cells as f32 * step * step;
    let wanted = ((land_tiles / (480.0 * 480.0)).round() as usize).clamp(1, 160);
    let spacing = (world.min_element() / 6.0).clamp(90.0, 300.0);
    let mut rng = Rng::new(seed as u64);

    let height_at = |p: Vec2| s.heights[s.cell_at(p)];
    let mut candidates: Vec<(f32, Vec2, f32)> = Vec::new();
    let margin = 56.0f32.min(world.min_element() * 0.2);
    for _ in 0..(wanted * 220).max(600) {
        let p = vec2(rng.range(margin, world.x - margin), rng.range(margin, world.y - margin));
        let c = s.cell_at(p);
        let h = s.heights[c];
        if h < s.sea + 2.0 || h > s.sea + 46.0 {
            continue;
        }
        let biome = Biome::from_u8(s.biomes[c]);
        let climate = match biome {
            Biome::Grassland | Biome::Plains => 1.0,
            Biome::Forest | Biome::Savanna => 0.6,
            Biome::Taiga | Biome::Desert | Biome::Jungle | Biome::Tundra => 0.2,
            _ => continue,
        };
        // The site must be dry land with little relief all around.
        let mut relief = 0.0f32;
        let mut sum = h;
        let mut dry = true;
        for ring in [12.0, 24.0, 34.0] {
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::FRAC_PI_4 + ring;
                let q = height_at(p + vec2(a.cos(), a.sin()) * ring);
                dry &= q > s.sea + 0.8;
                relief = relief.max((q - h).abs());
                sum += q;
            }
        }
        if !dry || relief > 6.0 {
            continue;
        }
        // Keep clear of rivers, but like having one within reach.
        let reach = (72.0 / step).ceil() as i32;
        let (cx, cz) = ((c % s.nx) as i32, (c / s.nx) as i32);
        let mut nearest_river = f32::INFINITY;
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                let (x, z) = (cx + dx, cz + dz);
                if x < 0 || z < 0 || x >= s.nx as i32 || z >= s.nz as i32 {
                    continue;
                }
                if drainage.river[z as usize * s.nx + x as usize] {
                    nearest_river = nearest_river.min(((dx * dx + dz * dz) as f32).sqrt() * step);
                }
            }
        }
        if nearest_river < 46.0 {
            continue;
        }
        let river_bonus = if nearest_river < 72.0 { 0.5 } else { 0.0 };
        let score = climate + river_bonus - relief * 0.12 + rng.f32() * 0.3;
        candidates.push((score, p, sum / 25.0));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut sites: Vec<Settlement> = Vec::new();
    let mut used_names: HashSet<String> = HashSet::new();
    for (_, p, mean_height) in candidates {
        if sites.len() >= wanted {
            break;
        }
        if sites.iter().any(|o| o.center_f().distance(p) < spacing) {
            continue;
        }
        let mut name = String::new();
        for _ in 0..8 {
            name = format!("{}{}", rng.pick(&NAME_STARTS), rng.pick(&NAME_ENDS));
            if !used_names.contains(&name) {
                break;
            }
        }
        used_names.insert(name.clone());
        // The first site is the best: make it the largest.
        let radius = if sites.is_empty() { 30.0 } else { rng.range(19.0, 27.0) };
        sites.push(Settlement {
            name,
            center: ivec2(p.x as i32, p.y as i32),
            radius,
            height: mean_height.max(s.sea + 1.5),
            seed: rng.next_u32(),
            buildings: Vec::new(),
            furniture: Vec::new(),
        });
    }
    sites
}

/// Least-cost path over the overview grid, preferring gentle gradients and
/// existing roads, and treating river crossings as costly.
fn find_road(s: &Survey, drainage: &Drainage, on_road: &[bool], from: usize, to: usize) -> Option<Vec<u32>> {
    let total = s.nx * s.nz;
    let step = s.step as f32;
    let goal = s.position(to);
    let mut cost = vec![f32::INFINITY; total];
    let mut parent = vec![NONE; total];
    let mut heap = BinaryHeap::new();
    cost[from] = 0.0;
    heap.push(MinKey(0.0, from as u32));
    let mut expanded = 0usize;
    while let Some(MinKey(_, c)) = heap.pop() {
        let c = c as usize;
        if c == to {
            let mut path = vec![to as u32];
            let mut cur = to;
            while parent[cur] != NONE {
                cur = parent[cur] as usize;
                path.push(cur as u32);
            }
            path.reverse();
            return Some(path);
        }
        expanded += 1;
        if expanded > 400_000 {
            return None;
        }
        for (n, dist) in s.neighbours(c) {
            let h = s.heights[n];
            if h < s.sea + 0.6 {
                continue;
            }
            let run = dist * step;
            let slope = (h - s.heights[c]).abs() / run;
            if slope > 0.55 {
                continue;
            }
            let mut step_cost = run * (1.0 + 14.0 * slope * slope);
            if on_road[n] {
                step_cost *= 0.4;
            }
            if drainage.river[n] {
                step_cost += 45.0 + 8.0 * (h - drainage.level[n]).max(0.0);
            }
            let new_cost = cost[c] + step_cost;
            if new_cost < cost[n] {
                cost[n] = new_cost;
                parent[n] = c as u32;
                let estimate = s.position(n).distance(goal) * 0.4;
                heap.push(MinKey(new_cost + estimate, n as u32));
            }
        }
    }
    None
}

/// Places a settlement's houses and street furniture.
fn lay_out(s: &mut Settlement, roads: &SegmentSet) {
    let mut rng = Rng::new(s.seed as u64);
    let center = s.center_f();
    let mut taken: HashSet<IVec2> = HashSet::new();
    let near_road = |p: Vec2, clearance: f32| {
        roads
            .nearest(p, P_HALF_WIDTH)
            .is_some_and(|(d, a)| d < a[P_HALF_WIDTH] + clearance)
    };

    // The well marks the middle of the square.
    s.furniture.push(Furniture {
        kind: PropKind::Well,
        variant: 0,
        tile: s.center,
        yaw: 0.0,
    });
    taken.insert(s.center);

    // Houses ring the square, doors facing it.
    let target = 5 + (s.radius / 3.5) as usize;
    for _ in 0..target * 30 {
        if s.buildings.len() >= target {
            break;
        }
        let angle = rng.range(0.0, std::f32::consts::TAU);
        let dist = rng.range(PLAZA_RADIUS + 5.5, s.radius - 4.5);
        let variant = rng.below(6) as u8;
        let dir = vec2(angle.cos(), angle.sin());
        // Quarter turn whose facing (sin, cos) points back at the square.
        let quarter = if dir.x.abs() > dir.y.abs() {
            if dir.x > 0.0 { 3 } else { 1 }
        } else if dir.y > 0.0 {
            2
        } else {
            0
        };
        let fp = house_footprint(variant);
        let size = if quarter % 2 == 1 { ivec2(fp.y, fp.x) } else { fp };
        let mid = center + dir * dist;
        let min = ivec2(
            (mid.x - size.x as f32 * 0.5).round() as i32,
            (mid.y - size.y as f32 * 0.5).round() as i32,
        );
        let max = min + size - IVec2::ONE;
        let mid = vec2((min.x + max.x + 1) as f32 * 0.5, (min.y + max.y + 1) as f32 * 0.5);
        let half_diagonal = vec2(size.x as f32, size.y as f32).length() * 0.5;
        if mid.distance(center) + half_diagonal > s.radius - 1.0 || near_road(mid, half_diagonal + 1.5) {
            continue;
        }
        // Leave a two-tile lane between neighbours.
        let clash = s.buildings.iter().any(|b| {
            min.x <= b.max.x + 2 && max.x >= b.min.x - 2 && min.y <= b.max.y + 2 && max.y >= b.min.y - 2
        });
        if clash {
            continue;
        }
        for tz in min.y..=max.y {
            for tx in min.x..=max.x {
                taken.insert(ivec2(tx, tz));
            }
        }
        s.buildings.push(Building {
            variant,
            quarter,
            min,
            max,
        });
    }

    let mut place = |s: &mut Settlement, kind: PropKind, tile: IVec2, yaw: f32, variant: u8| -> bool {
        let p = vec2(tile.x as f32 + 0.5, tile.y as f32 + 0.5);
        if taken.contains(&tile) || p.distance(center) > s.radius - 1.5 || near_road(p, 1.2) {
            return false;
        }
        taken.insert(tile);
        s.furniture.push(Furniture {
            kind,
            variant,
            tile,
            yaw,
        });
        // Stalls are two tiles wide: keep their surroundings clear.
        if kind == PropKind::MarketStall {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    taken.insert(tile + ivec2(dx, dz));
                }
            }
        }
        true
    };

    // Lamps at the corners of the square, stalls along its edge.
    for k in 0..4 {
        let a = std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::FRAC_PI_2;
        let p = center + vec2(a.cos(), a.sin()) * (PLAZA_RADIUS - 0.4);
        place(s, PropKind::LampPost, ivec2(p.x.floor() as i32, p.y.floor() as i32), 0.0, 0);
    }
    let stalls = 2 + rng.below(3);
    let first = rng.range(0.0, std::f32::consts::TAU);
    for k in 0..stalls {
        let a = first + k as f32 * std::f32::consts::TAU / stalls as f32 + rng.signed() * 0.2;
        let p = center + vec2(a.cos(), a.sin()) * (PLAZA_RADIUS + 2.2);
        let tile = ivec2(p.x.floor() as i32, p.y.floor() as i32);
        // Stalls open towards the square.
        let yaw = (-a.cos()).atan2(-a.sin());
        place(s, PropKind::MarketStall, tile, yaw, rng.below(6) as u8);
    }
    let p = center + vec2(1.0, -1.0).normalize() * (PLAZA_RADIUS + 1.0);
    place(s, PropKind::Signpost, ivec2(p.x.floor() as i32, p.y.floor() as i32), rng.range(0.0, std::f32::consts::TAU), 0);

    // Clutter beside the houses.
    for i in 0..s.buildings.len() {
        let b = s.buildings[i];
        for _ in 0..rng.below(4) {
            let kind = *rng.pick(&[PropKind::Barrel, PropKind::Barrel, PropKind::Crate, PropKind::HayBale]);
            // A tile along the back or side walls, never in front of the door.
            let side = rng.below(3);
            let tile = match (b.quarter + 1 + side as u8) % 4 {
                0 => ivec2(rng.int(b.min.x, b.max.x), b.max.y + 1),
                1 => ivec2(b.max.x + 1, rng.int(b.min.y, b.max.y)),
                2 => ivec2(rng.int(b.min.x, b.max.x), b.min.y - 1),
                _ => ivec2(b.min.x - 1, rng.int(b.min.y, b.max.y)),
            };
            place(s, kind, tile, rng.range(0.0, std::f32::consts::TAU), rng.below(6) as u8);
        }
    }
    // A few fences and hay bales towards the edge.
    for _ in 0..(s.radius as usize / 2) {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let p = center + vec2(a.cos(), a.sin()) * rng.range(s.radius * 0.6, s.radius - 2.5);
        let tile = ivec2(p.x.floor() as i32, p.y.floor() as i32);
        let crowded = s.buildings.iter().any(|b| {
            tile.x >= b.min.x - 1 && tile.x <= b.max.x + 1 && tile.y >= b.min.y - 1 && tile.y <= b.max.y + 1
        });
        if crowded {
            continue;
        }
        let kind = *rng.pick(&[PropKind::HayBale, PropKind::Fence, PropKind::Fence, PropKind::Crate]);
        let yaw = if kind == PropKind::Fence {
            // Fences run round the settlement, not towards it.
            (-a.sin()).atan2(a.cos()) + std::f32::consts::FRAC_PI_2
        } else {
            rng.range(0.0, std::f32::consts::TAU)
        };
        place(s, kind, tile, yaw, rng.below(6) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cone-shaped island with a dent in one flank.
    fn island(n: usize) -> Vec<f32> {
        let mut h = vec![0.0; n * n];
        let c = (n / 2) as f32;
        for z in 0..n {
            for x in 0..n {
                let d = ((x as f32 - c).powi(2) + (z as f32 - c).powi(2)).sqrt();
                let mut v = 60.0 - d * 1.5;
                // A closed hollow that the fill must drain.
                let dent = ((x as f32 - c - 12.0).powi(2) + (z as f32 - c).powi(2)).sqrt();
                if dent < 5.0 {
                    v -= 14.0 * (1.0 - dent / 5.0);
                }
                h[z * n + x] = v;
            }
        }
        h
    }

    #[test]
    fn every_land_cell_drains_to_the_sea() {
        let n = 96;
        let heights = island(n);
        let biomes = vec![Biome::Grassland as u8; n * n];
        let survey = Survey {
            step: 8,
            nx: n,
            nz: n,
            sea: 0.0,
            heights: &heights,
            biomes: &biomes,
        };
        let d = analyse_drainage(&survey);
        assert!(!d.order.is_empty());
        for &c in &d.order {
            let mut cur = c as usize;
            let mut steps = 0;
            while survey.is_land(cur) {
                let next = d.receiver[cur];
                assert_ne!(next, NONE, "cell {cur} has nowhere to drain");
                cur = next as usize;
                steps += 1;
                assert!(steps < n * n, "drainage loops");
            }
        }
        // Flow only ever grows downstream, and river levels only fall.
        for &c in &d.order {
            let c = c as usize;
            let down = d.receiver[c] as usize;
            if survey.is_land(down) {
                assert!(d.flow[down] > d.flow[c] - 1e-3);
                if d.river[c] && d.river[down] && survey.heights[down] - d.level[down] < MAX_GORGE - 0.01 {
                    assert!(d.level[down] <= d.level[c] + 1e-4);
                }
            }
        }
    }

    #[test]
    fn smoothing_passes_through_edge_midpoints() {
        let pts: Vec<(Vec2, [f32; 4])> = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0)]
            .iter()
            .enumerate()
            .map(|(i, &(x, z))| (vec2(x, z), [i as f32, 0.0, 0.0, 0.0]))
            .collect();
        let open = smooth(&pts, false);
        assert_eq!(open.first().unwrap().0, vec2(0.0, 0.0));
        assert_eq!(open.last().unwrap().0, vec2(20.0, 10.0));
        for mid in [vec2(5.0, 0.0), vec2(10.0, 5.0), vec2(15.0, 10.0)] {
            assert!(open.iter().any(|p| p.0.distance(mid) < 1e-4), "missing {mid}");
        }
        // Attributes are interpolated along with positions.
        let at_mid = open.iter().find(|p| p.0.distance(vec2(10.0, 5.0)) < 1e-4).unwrap();
        assert!((at_mid.1[0] - 1.5).abs() < 1e-4);
        // A joining line stops at the last midpoint instead of the last point.
        let joined = smooth(&pts, true);
        assert!(joined.last().unwrap().0.distance(vec2(15.0, 10.0)) < 1e-4);
    }

    #[test]
    fn nearest_segment_respects_reach_and_width() {
        let mut set = SegmentSet::default();
        set.push(
            Segment {
                a: vec2(0.0, 0.0),
                b: vec2(100.0, 0.0),
                attr_a: [1.0, 0.0, 2.0, 0.0],
                attr_b: [3.0, 0.0, 2.0, 0.0],
            },
            10.0,
        );
        let (d, attr) = set.nearest(vec2(50.0, 4.0), 2).expect("within reach");
        assert!((d - 4.0).abs() < 1e-4);
        assert!((attr[0] - 2.0).abs() < 1e-4);
        assert!(set.nearest(vec2(50.0, 400.0), 2).is_none());
        // Beyond the end the nearest point is the end itself.
        let (d, attr) = set.nearest(vec2(104.0, 3.0), 2).unwrap();
        assert!((d - 5.0).abs() < 1e-4 && (attr[0] - 3.0).abs() < 1e-4);
    }
}
