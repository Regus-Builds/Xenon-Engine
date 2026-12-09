//! The world generator.
//!
//! [`WorldGen`] turns a [`WorldConfig`] into terrain. Its sampling functions
//! are pure functions of world position, so any chunk can be generated at any
//! time, on any thread, and always matches its neighbours exactly.

use super::biome::{self, classify, Biome, Climate, Ground};
use super::chunk::{flags, tile_height, ChunkData, Prop, Tile, HEIGHT_GRID, VERTEX_GRID};
use super::overview::Overview;
use super::props::PropLibrary;
use super::{ChunkCoord, WorldConfig, CHUNK_SIZE};
use crate::color::Color;
use crate::math::*;
use crate::noise::{fbm2, ridged2, simplex2, warp2};

/// Tiles of padding generated around a chunk so ground colours blend
/// seamlessly across chunk borders.
const PAD: i32 = 2;

/// A tile is drawn as bare rock above this corner-to-corner height range...
const ROCK_SLOPE_START: f32 = 0.8;
/// ...fully rock above this one...
const ROCK_SLOPE_FULL: f32 = 1.3;
/// ...and cannot be walked on above this one.
pub const MAX_WALKABLE_SLOPE: f32 = 1.35;
/// Water deeper than this (at the tile centre) blocks walking.
pub const MAX_WADE_DEPTH: f32 = 0.35;

/// Raw terrain shape at a point, before rivers and roads are carved in.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// Terrain height in world units.
    pub height: f32,
    /// "Continentalness": negative in the ocean, zero at the shoreline and
    /// growing inland.
    pub continent: f32,
}

#[derive(Clone, Debug)]
struct Seeds {
    continent: u32,
    warp: u32,
    hills: u32,
    rolling: u32,
    mountain_mask: u32,
    ridges: u32,
    detail: u32,
    temperature: u32,
    moisture: u32,
    dither: u32,
    forest: u32,
    patches: u32,
    props: u32,
    tiles: u32,
}

/// Deterministic generator for one world.
pub struct WorldGen {
    config: WorldConfig,
    seeds: Seeds,
    width: f32,
    depth: f32,
    continent_freq: f32,
    overview: Overview,
}

impl WorldGen {
    /// Creates the generator and plans the world's large-scale features
    /// (rivers, settlements, roads). Planning cost grows with world area:
    /// well under a second for a 4,096-tile world.
    pub fn new(config: WorldConfig) -> Self {
        let s = |i| derive_seed(config.seed, i);
        let seeds = Seeds {
            continent: s(1),
            warp: s(2),
            hills: s(3),
            rolling: s(4),
            mountain_mask: s(5),
            ridges: s(6),
            detail: s(7),
            temperature: s(8),
            moisture: s(9),
            dither: s(10),
            forest: s(11),
            patches: s(12),
            props: s(13),
            tiles: s(14),
        };
        let width = config.width_tiles() as f32;
        let depth = config.depth_tiles() as f32;
        // Continents span a fixed distance in big worlds, and scale down with
        // small ones so even a tiny world gets an interesting coastline.
        let wavelength = (width.min(depth) * 0.62).clamp(500.0, 2600.0);
        let mut gen = WorldGen {
            config,
            seeds,
            width,
            depth,
            continent_freq: 1.0 / wavelength,
            overview: Overview::empty(),
        };
        gen.overview = Overview::build(&gen);
        gen
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    /// The coarse map of the whole world built at start-up.
    pub fn overview(&self) -> &Overview {
        &self.overview
    }

    /// Raw terrain shape at a world position: the noise-built landscape
    /// before rivers, roads and settlements modify it.
    pub fn shape(&self, x: f32, z: f32) -> Shape {
        let cfg = &self.config;
        let sea = cfg.sea_level;

        // Distance from the world border, on a rounded square: 1 at the
        // centre, 0 on (and beyond) the border.
        let u = (x / self.width) * 2.0 - 1.0;
        let v = (z / self.depth) * 2.0 - 1.0;
        let r = (u * u * u * u + v * v * v * v).sqrt().sqrt();
        let b = (1.0 - r).max(0.0);

        let (wx, wz) = warp2(self.seeds.warp, x, z, 1.0 / 700.0, 150.0, 3);
        let n = fbm2(
            self.seeds.continent,
            wx * self.continent_freq,
            wz * self.continent_freq,
            5,
            2.0,
            0.52,
        );
        // The bias guarantees open sea along the border (this is what makes
        // the world finite) and dry land around the centre. In between, the
        // noise decides, which is where bays, capes and islands come from.
        let bias = -1.3
            + (1.3 + cfg.land_bias) * smoothstep(0.0, 0.3, b)
            + 0.45 * smoothstep(0.45, 1.0, b);
        let c = n * 0.8 + bias;

        let detail = fbm2(self.seeds.detail, x / 34.0, z / 34.0, 3, 2.0, 0.5) * 0.9
            + simplex2(self.seeds.detail ^ 0x5f37, x / 9.0, z / 9.0) * 0.16;

        if c <= 0.0 {
            // Sea bed: a gentle shelf, then the deep.
            let d = -c;
            let floor = -1.5 * (d / 0.04).min(1.0) - 26.0 * smoothstep(0.04, 0.55, d);
            return Shape {
                height: sea + floor + detail * (0.35 + 1.2 * smoothstep(0.05, 0.4, d)),
                continent: c,
            };
        }

        let coast = smoothstep(0.0, 0.05, c);
        let inland = smoothstep(0.06, 0.5, c);
        let base = 1.2 * smoothstep(0.0, 0.035, c) + 2.4 * smoothstep(0.02, 0.14, c) + 5.0 * inland;

        let hn = fbm2(self.seeds.hills, x / 420.0, z / 420.0, 4, 2.0, 0.5) * 0.5 + 0.5;
        let hills = hn * hn * cfg.hill_height * (0.15 + 0.85 * inland);
        let rolling = fbm2(self.seeds.rolling, x / 130.0, z / 130.0, 3, 2.0, 0.5) * 2.6;

        let mm = fbm2(self.seeds.mountain_mask, x / 1700.0, z / 1700.0, 2, 2.0, 0.5);
        let mask = smoothstep(0.05, 0.5, mm) * smoothstep(0.1, 0.4, c);
        let mountains = if mask > 0.0 {
            let ridge = ridged2(self.seeds.ridges, wx / 620.0, wz / 620.0, 5, 2.0, 0.5);
            mask * (16.0 + ridge * ridge.sqrt() * cfg.mountain_height)
        } else {
            0.0
        };

        Shape {
            height: sea + base + coast * (hills + rolling) + mountains + detail * (0.35 + 0.65 * coast),
            continent: c,
        }
    }

    /// Final terrain height at a world position, including carved rivers
    /// and flattened settlements. Slower than reading a loaded chunk; use
    /// [`super::Terrain::height_at`] for gameplay.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let s = self.shape(x, z);
        self.overview.modify_height(x, z, s.height).height
    }

    /// Climate at a world position. `height` is the terrain height there.
    pub fn climate(&self, x: f32, z: f32, height: f32) -> Climate {
        let latitude = (z / self.depth).clamp(0.0, 1.0);
        let altitude = (height - self.config.sea_level - 10.0).max(0.0);
        let t = 0.06 + 0.88 * latitude
            + 0.17 * fbm2(self.seeds.temperature, x / 1300.0, z / 1300.0, 3, 2.0, 0.5)
            - altitude * 0.0042;
        let m = 0.5 + 0.62 * fbm2(self.seeds.moisture, x / 1000.0, z / 1000.0, 4, 2.0, 0.5);
        Climate {
            temperature: t.clamp(0.0, 1.0),
            moisture: m.clamp(0.0, 1.0),
        }
    }

    /// Climate with a little high-frequency noise mixed in, so biome borders
    /// wander instead of following smooth contour lines.
    fn dithered_climate(&self, x: f32, z: f32, height: f32) -> Climate {
        let mut c = self.climate(x, z, height);
        let d = fbm2(self.seeds.dither, x / 26.0, z / 26.0, 2, 2.0, 0.5);
        let e = simplex2(self.seeds.dither ^ 0x9d2c, x / 31.0, z / 31.0);
        c.temperature = (c.temperature + d * 0.03).clamp(0.0, 1.0);
        c.moisture = (c.moisture + e * 0.04).clamp(0.0, 1.0);
        c
    }

    /// Biome at a world position (using the raw terrain shape).
    pub fn biome(&self, x: f32, z: f32) -> Biome {
        let s = self.shape(x, z);
        let h = s.height - self.config.sea_level;
        classify(self.dithered_climate(x, z, s.height), h, s.continent)
    }

    /// How wooded a spot is, `0..=1`. Trees gather where this is high.
    pub fn forest_density(&self, x: f32, z: f32) -> f32 {
        let n = fbm2(self.seeds.forest, x / 95.0, z / 95.0, 3, 2.0, 0.5);
        smoothstep(-0.25, 0.4, n)
    }

    /// Unblended ground colour for a tile of the given biome.
    pub(crate) fn ground_color(&self, biome: Biome, tx: i32, tz: i32, height: f32, slope: f32) -> Color {
        let sea = self.config.sea_level;
        let mut c = biome.ground_color();
        match biome {
            Biome::Ocean => {
                // Sand near the shore fading to dark silt in the deep.
                let depth = sea - height;
                c = c.lerp(crate::color::hex(0x566a5c), smoothstep(0.5, 14.0, depth));
            }
            Biome::Beach => {
                // Wet sand at the waterline.
                c = c.lerp(crate::color::hex(0xc9b47c), 1.0 - smoothstep(0.0, 0.5, height - sea));
            }
            _ => {}
        }
        // Broad patches of lighter and darker ground plus a little per-tile
        // noise keep large areas from looking flat.
        let patch = fbm2(self.seeds.patches, tx as f32 / 21.0, tz as f32 / 21.0, 2, 2.0, 0.5);
        let grain = hash2_f32(self.seeds.tiles, tx, tz) - 0.5;
        let amount = if matches!(biome, Biome::Snow | Biome::SnowPeak) {
            0.35
        } else {
            1.0
        };
        c = c.scale(1.0 + (patch * 0.09 + grain * 0.05) * amount);
        if biome != Biome::Ocean {
            let rock = smoothstep(ROCK_SLOPE_START, ROCK_SLOPE_FULL, slope);
            if rock > 0.0 {
                let shade = 1.0 + grain * 0.12 + patch * 0.06;
                c = c.lerp(biome::ROCK_COLOR.scale(shade), rock);
            }
        }
        c
    }

    /// Generates the full data for one chunk. Pure and thread-safe.
    pub fn generate_chunk(&self, coord: ChunkCoord) -> ChunkData {
        let cfg = &self.config;
        let sea = cfg.sea_level;
        let origin = coord.origin_tile();
        let nt = (CHUNK_SIZE + 2 * PAD) as usize; // padded tiles per side
        let nv = nt + 1; // padded vertices per side

        // --- 1. Heights on the padded vertex grid ---------------------------
        let mut heights = vec![0.0f32; nv * nv];
        let mut continent = vec![0.0f32; nv * nv];
        let mut water = vec![f32::NEG_INFINITY; nv * nv];
        let mut feature = vec![0u8; nv * nv];
        let mut any_water = false;
        for vz in 0..nv {
            for vx in 0..nv {
                let wx = (origin.x - PAD + vx as i32) as f32;
                let wz = (origin.y - PAD + vz as i32) as f32;
                let s = self.shape(wx, wz);
                let m = self.overview.modify_height(wx, wz, s.height);
                let i = vz * nv + vx;
                heights[i] = m.height;
                continent[i] = s.continent;
                feature[i] = m.flags;
                if let Some(level) = m.water {
                    water[i] = level;
                    any_water = true;
                }
            }
        }

        // --- 2. Tiles on the padded grid ------------------------------------
        struct PadTile {
            biome: Biome,
            color: Color,
            slope: f32,
            center: f32,
            feature: u8,
        }
        let mut pad_tiles: Vec<PadTile> = Vec::with_capacity(nt * nt);
        for tz in 0..nt {
            for tx in 0..nt {
                let i = tz * nv + tx;
                let h = [heights[i], heights[i + 1], heights[i + nv], heights[i + nv + 1]];
                let lo = h[0].min(h[1]).min(h[2]).min(h[3]);
                let hi = h[0].max(h[1]).max(h[2]).max(h[3]);
                let center = (h[0] + h[1] + h[2] + h[3]) * 0.25;
                let c = (continent[i] + continent[i + 1] + continent[i + nv] + continent[i + nv + 1]) * 0.25;
                let wtx = origin.x - PAD + tx as i32;
                let wtz = origin.y - PAD + tz as i32;
                let climate = self.dithered_climate(wtx as f32 + 0.5, wtz as f32 + 0.5, center);
                let biome = classify(climate, center - sea, c);
                let slope = hi - lo;
                // A feature (road, river bed, ...) applies when all four
                // corners agree.
                let f = feature[i] & feature[i + 1] & feature[i + nv] & feature[i + nv + 1];
                let color = self.ground_color(biome, wtx, wtz, center, slope);
                let color = self.overview.tile_color(f, color, wtx, wtz, self.seeds.tiles);
                pad_tiles.push(PadTile {
                    biome,
                    color,
                    slope,
                    center,
                    feature: f,
                });
            }
        }

        // --- 3. Blended vertex colours --------------------------------------
        // Each vertex takes the average of the 4x4 tiles around it, the same
        // soft "underlay" blending classic tile-based 3D games use. Roads
        // and the like count for more than the ground they cross, so that
        // a path two tiles wide still reads as a path.
        let mut vertex_colors = vec![[0u8; 3]; VERTEX_GRID * VERTEX_GRID];
        for vz in 0..VERTEX_GRID {
            for vx in 0..VERTEX_GRID {
                let px = vx + PAD as usize;
                let pz = vz + PAD as usize;
                let mut sum = [0u32; 3];
                let mut total = 0;
                for dz in 0..4 {
                    for dx in 0..4 {
                        let t = &pad_tiles[(pz + dz - 2) * nt + (px + dx - 2)];
                        let w = Overview::color_weight(t.feature);
                        sum[0] += t.color.r as u32 * w;
                        sum[1] += t.color.g as u32 * w;
                        sum[2] += t.color.b as u32 * w;
                        total += w;
                    }
                }
                vertex_colors[vz * VERTEX_GRID + vx] =
                    [(sum[0] / total) as u8, (sum[1] / total) as u8, (sum[2] / total) as u8];
            }
        }

        // --- 4. Final tiles, flags and scenery ------------------------------
        let size = CHUNK_SIZE as usize;
        let mut tiles = Vec::with_capacity(size * size);
        let mut props = Vec::new();
        let (mut min_h, mut max_h) = (f32::MAX, f32::MIN);
        for tz in 0..size {
            for tx in 0..size {
                let px = tx + PAD as usize;
                let pz = tz + PAD as usize;
                let pt = &pad_tiles[pz * nt + px];
                let vi = pz * nv + px;
                let corners = [heights[vi], heights[vi + 1], heights[vi + nv], heights[vi + nv + 1]];
                let wtx = origin.x + tx as i32;
                let wtz = origin.y + tz as i32;

                let mut tile = Tile {
                    biome: pt.biome,
                    ground: pt.biome.ground(),
                    flags: 0,
                    color: [pt.color.r, pt.color.g, pt.color.b],
                };
                if pt.slope > ROCK_SLOPE_FULL {
                    tile.ground = Ground::Rock;
                }

                // Water: the sea, or a river / lake surface above the tile.
                let river_level = (0..4)
                    .map(|k| water[vi + (k & 1) + (k >> 1) * nv])
                    .fold(f32::NEG_INFINITY, f32::max);
                let surface = sea.max(river_level);
                if surface - pt.center > MAX_WADE_DEPTH {
                    tile.flags |= flags::WATER | flags::BLOCKED;
                }
                if pt.slope > MAX_WALKABLE_SLOPE {
                    tile.flags |= flags::STEEP | flags::BLOCKED;
                }
                self.overview.apply_tile_feature(pt.feature, &mut tile);

                // Scenery.
                let open = tile.flags & (flags::WATER | flags::ROAD | flags::SETTLEMENT) == 0
                    && surface - pt.center < 0.05;
                if open {
                    if let Some(p) = self.pick_prop(&tile, pt.slope, wtx, wtz, corners) {
                        if p.kind.blocks_movement() {
                            tile.flags |= flags::PROP | flags::BLOCKED;
                        }
                        props.push(p);
                    }
                }
                tiles.push(tile);
            }
        }

        // Settlements add their own buildings and furniture.
        self.overview
            .place_structures(coord, &mut tiles, &mut props, &|x: f32, z: f32| {
                let lx = (x - origin.x as f32 + PAD as f32).clamp(0.0, nt as f32 - 1e-3);
                let lz = (z - origin.y as f32 + PAD as f32).clamp(0.0, nt as f32 - 1e-3);
                let (ix, iz) = (lx as usize, lz as usize);
                let vi = iz * nv + ix;
                tile_height(
                    [heights[vi], heights[vi + 1], heights[vi + nv], heights[vi + nv + 1]],
                    lx - ix as f32,
                    lz - iz as f32,
                )
            });

        // --- 5. Pack ---------------------------------------------------------
        let mut stored = vec![0.0f32; HEIGHT_GRID * HEIGHT_GRID];
        for vz in 0..HEIGHT_GRID {
            for vx in 0..HEIGHT_GRID {
                // Stored grid has a 1-vertex border; the padded grid has PAD.
                let h = heights[(vz + PAD as usize - 1) * nv + (vx + PAD as usize - 1)];
                stored[vz * HEIGHT_GRID + vx] = h;
                let inner = (1..HEIGHT_GRID - 1).contains(&vx) && (1..HEIGHT_GRID - 1).contains(&vz);
                if inner {
                    min_h = min_h.min(h);
                    max_h = max_h.max(h);
                }
            }
        }
        let water_grid: Box<[f32]> = if any_water {
            let mut w = vec![f32::NEG_INFINITY; VERTEX_GRID * VERTEX_GRID];
            let mut used = false;
            for vz in 0..VERTEX_GRID {
                for vx in 0..VERTEX_GRID {
                    let level = water[(vz + PAD as usize) * nv + vx + PAD as usize];
                    if level > f32::NEG_INFINITY {
                        w[vz * VERTEX_GRID + vx] = level;
                        max_h = max_h.max(level);
                        used = true;
                    }
                }
            }
            if used {
                w.into_boxed_slice()
            } else {
                Box::new([])
            }
        } else {
            Box::new([])
        };

        ChunkData {
            coord,
            heights: stored.into_boxed_slice(),
            vertex_colors: vertex_colors.into_boxed_slice(),
            tiles: tiles.into_boxed_slice(),
            water: water_grid,
            props,
            min_height: min_h,
            max_height: max_h,
        }
    }

    /// Decides which prop (if any) grows on a tile.
    fn pick_prop(&self, tile: &Tile, slope: f32, wtx: i32, wtz: i32, corners: [f32; 4]) -> Option<Prop> {
        let table = tile.biome.props();
        if table.is_empty() || slope > MAX_WALKABLE_SLOPE {
            return None;
        }
        let mut rng = Rng::from_cell(self.seeds.props, wtx, wtz);
        let roll = rng.f32();
        // Cheap early out: most tiles are empty.
        if roll > 0.6 {
            return None;
        }
        let clump = self.forest_density(wtx as f32 + 0.5, wtz as f32 + 0.5);
        let tree_factor = match tile.biome {
            // Wooded biomes are woods with clearings...
            Biome::Forest | Biome::Jungle | Biome::Taiga | Biome::Swamp => 0.3 + 1.2 * clump,
            // ...open biomes are fields with the odd copse.
            _ => 0.15 + 2.6 * clump * clump,
        };
        let mut acc = 0.0;
        for &(kind, chance) in table {
            let mut p = chance * self.config.prop_density;
            if kind.is_tree() {
                p *= tree_factor;
                if slope > 0.95 {
                    continue;
                }
            }
            acc += p;
            if roll < acc {
                let fx = 0.5 + rng.signed() * 0.3;
                let fz = 0.5 + rng.signed() * 0.3;
                let (lo, hi) = kind.scale_range();
                let scale = rng.range(lo, hi);
                let tint = if kind.tinted_by_ground() {
                    let c = Color::from(tile.color).scale(1.18);
                    [c.r, c.g, c.b]
                } else {
                    let v = 255 - rng.below(28) as u8;
                    [v, v, v]
                };
                return Some(Prop {
                    kind,
                    variant: rng.below(PropLibrary::VARIANTS as u32) as u8,
                    pos: vec3(
                        wtx as f32 + fx,
                        tile_height(corners, fx, fz) - 0.04,
                        wtz as f32 + fz,
                    ),
                    yaw: rng.range(0.0, std::f32::consts::TAU),
                    scale,
                    tint,
                });
            }
        }
        None
    }

    /// Finds a pleasant place to start: dry, fairly flat land as close to
    /// the middle of the world as possible. Returns a tile coordinate.
    pub fn find_spawn(&self) -> IVec2 {
        if let Some(s) = self.overview.preferred_spawn() {
            return s;
        }
        let cx = self.width * 0.5;
        let cz = self.depth * 0.5;
        let sea = self.config.sea_level;
        let max_r = self.width.max(self.depth) * 0.5;
        let mut radius = 0.0;
        let mut best = None;
        while radius <= max_r {
            let steps = ((radius * 0.4) as i32).clamp(1, 64);
            for i in 0..steps {
                let a = i as f32 / steps as f32 * std::f32::consts::TAU;
                let x = (cx + a.cos() * radius).floor() + 0.5;
                let z = (cz + a.sin() * radius).floor() + 0.5;
                if x < 8.0 || z < 8.0 || x > self.width - 8.0 || z > self.depth - 8.0 {
                    continue;
                }
                let h = self.height(x, z);
                if h < sea + 1.5 || h > sea + 40.0 {
                    continue;
                }
                let dx = (self.height(x + 2.0, z) - self.height(x - 2.0, z)).abs();
                let dz = (self.height(x, z + 2.0) - self.height(x, z - 2.0)).abs();
                if dx.max(dz) > 1.2 {
                    continue;
                }
                let tile = ivec2(x as i32, z as i32);
                if best.is_none() {
                    best = Some(tile);
                }
                // Prefer mild climates over deserts and snowfields.
                if matches!(self.biome(x, z), Biome::Grassland | Biome::Plains | Biome::Forest) {
                    return tile;
                }
            }
            if best.is_some() && radius > 256.0 {
                break;
            }
            radius += 12.0;
        }
        best.unwrap_or(ivec2(cx as i32, cz as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::chunk::flags;

    fn small_world(seed: u64) -> WorldGen {
        let mut c = WorldConfig::new(seed, 16);
        c.rivers = false;
        c.settlements = false;
        WorldGen::new(c)
    }

    #[test]
    fn generation_is_deterministic() {
        let a = small_world(7);
        let b = small_world(7);
        let ca = a.generate_chunk(ChunkCoord::new(8, 8));
        let cb = b.generate_chunk(ChunkCoord::new(8, 8));
        assert_eq!(ca.heights, cb.heights);
        assert_eq!(ca.vertex_colors, cb.vertex_colors);
        assert_eq!(ca.tiles, cb.tiles);
        assert_eq!(ca.props, cb.props);
    }

    #[test]
    fn different_seeds_make_different_worlds() {
        let a = small_world(1).generate_chunk(ChunkCoord::new(8, 8));
        let b = small_world(2).generate_chunk(ChunkCoord::new(8, 8));
        assert_ne!(a.heights, b.heights);
    }

    #[test]
    fn neighbouring_chunks_share_their_border_exactly() {
        let g = small_world(3);
        let a = g.generate_chunk(ChunkCoord::new(7, 8));
        let b = g.generate_chunk(ChunkCoord::new(8, 8));
        let c = g.generate_chunk(ChunkCoord::new(8, 9));
        for i in 0..=CHUNK_SIZE {
            // East edge of `a` == west edge of `b`.
            assert_eq!(a.vertex_height(CHUNK_SIZE, i), b.vertex_height(0, i));
            assert_eq!(a.vertex_color(CHUNK_SIZE, i), b.vertex_color(0, i));
            // South edge of `b` == north edge of `c`.
            assert_eq!(b.vertex_height(i, CHUNK_SIZE), c.vertex_height(i, 0));
            assert_eq!(b.vertex_color(i, CHUNK_SIZE), c.vertex_color(i, 0));
            // The stored border ring matches the neighbour's interior.
            assert_eq!(a.vertex_height(CHUNK_SIZE + 1, i), b.vertex_height(1, i));
            assert_eq!(b.vertex_height(-1, i), a.vertex_height(CHUNK_SIZE - 1, i));
        }
    }

    #[test]
    fn the_world_is_bounded_by_sea() {
        for seed in [1, 2, 3, 4, 5] {
            let g = small_world(seed);
            let w = g.config().width_tiles() as f32;
            let d = g.config().depth_tiles() as f32;
            for i in 0..=64 {
                let t = i as f32 / 64.0;
                for (x, z) in [(t * w, 0.0), (t * w, d), (0.0, t * d), (w, t * d)] {
                    let s = g.shape(x, z);
                    assert!(
                        s.height < g.config().sea_level - 1.0,
                        "seed {seed}: land at the border ({x}, {z}): {}",
                        s.height
                    );
                }
            }
            // ... and there is land in the middle.
            let s = g.shape(w * 0.5, d * 0.5);
            assert!(s.height > g.config().sea_level, "seed {seed}: no land at the centre");
        }
    }

    #[test]
    fn terrain_is_continuous() {
        let g = small_world(11);
        let mut worst = 0.0f32;
        for i in 0..4000 {
            let x = 40.0 + (i % 97) as f32 * 4.3;
            let z = 40.0 + (i / 97) as f32 * 9.1;
            let d = (g.shape(x, z).height - g.shape(x + 1.0, z).height).abs();
            worst = worst.max(d);
        }
        assert!(worst < 6.0, "height jumps {worst} between adjacent vertices");
    }

    #[test]
    fn chunk_contents_are_consistent() {
        let g = small_world(5);
        let mut land_tiles = 0;
        let mut prop_count = 0;
        for cz in 5..11 {
            for cx in 5..11 {
                let c = g.generate_chunk(ChunkCoord::new(cx, cz));
                assert!(c.min_height <= c.max_height);
                for p in &c.props {
                    // Props stay inside their chunk and sit on the ground.
                    let lx = p.pos.x - (cx * CHUNK_SIZE) as f32;
                    let lz = p.pos.z - (cz * CHUNK_SIZE) as f32;
                    assert!((0.0..CHUNK_SIZE as f32).contains(&lx));
                    assert!((0.0..CHUNK_SIZE as f32).contains(&lz));
                    assert!((c.height_at_local(lx, lz) - p.pos.y).abs() < 0.2);
                    let t = c.tile(lx as i32, lz as i32);
                    assert!(!t.has(flags::WATER));
                    if p.kind.blocks_movement() {
                        assert!(t.has(flags::PROP) && !t.is_walkable());
                    }
                }
                prop_count += c.props.len();
                for t in c.tiles() {
                    if t.biome != Biome::Ocean {
                        land_tiles += 1;
                    }
                    if t.has(flags::WATER | flags::STEEP | flags::PROP) {
                        assert!(!t.is_walkable());
                    }
                }
            }
        }
        assert!(land_tiles > 5000, "only {land_tiles} land tiles in the middle of the world");
        assert!(prop_count > 200, "only {prop_count} props");
    }

    #[test]
    fn spawn_point_is_on_walkable_land() {
        for seed in [1, 9, 23] {
            let g = small_world(seed);
            let s = g.find_spawn();
            assert!(g.config().contains_tile(s.x, s.y));
            let h = g.height(s.x as f32 + 0.5, s.y as f32 + 0.5);
            assert!(h > g.config().sea_level + 1.0, "seed {seed}: spawn under water");
        }
    }
}
