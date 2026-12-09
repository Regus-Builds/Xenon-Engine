//! The overview: a coarse map of the entire world, built once at start-up.
//!
//! A finite world can be surveyed as a whole, which an endless one cannot.
//! The overview samples the terrain every few tiles and uses that survey to
//! plan features that span many chunks - rivers that run from the mountains
//! to the sea, villages on good land, roads between them - and to provide
//! the data behind the world map and the distant-terrain meshes.
//!
//! Chunk generation then consults the plan through [`Overview::modify_height`]
//! so the features come out identically no matter which chunk asks.

use super::biome::{classify, Biome};
use super::chunk::{Prop, Tile};
use super::features::{Features, Settlement, Survey};
use super::gen::WorldGen;
use super::ChunkCoord;
use crate::color::{hex, Color};
use crate::math::*;

/// Per-vertex feature bits returned by [`Overview::modify_height`].
pub mod feature {
    /// The vertex lies in a river or lake bed.
    pub const RIVERBED: u8 = 1 << 0;
    /// The vertex lies on a road.
    pub const ROAD: u8 = 1 << 1;
    /// The vertex lies inside a settlement.
    pub const SETTLEMENT: u8 = 1 << 2;
    /// The vertex lies on a paved village square.
    pub const PAVED: u8 = 1 << 3;
}

/// The result of applying planned features to the raw terrain at a point.
#[derive(Clone, Copy, Debug)]
pub struct Modified {
    /// Final terrain height.
    pub height: f32,
    /// Surface height of river / lake water over this point, if any.
    pub water: Option<f32>,
    /// [`feature`] bits.
    pub flags: u8,
}

/// Coarse survey and feature plan of a whole world.
pub struct Overview {
    /// Tiles between neighbouring samples.
    step: i32,
    /// Samples along X.
    nx: usize,
    /// Samples along Z.
    nz: usize,
    sea_level: f32,
    heights: Vec<f32>,
    biomes: Vec<u8>,
    colors: Vec<[u8; 3]>,
    features: Features,
}

impl Overview {
    /// A placeholder used while the generator is being constructed.
    pub(crate) fn empty() -> Self {
        Overview {
            step: 8,
            nx: 0,
            nz: 0,
            sea_level: 0.0,
            heights: Vec::new(),
            biomes: Vec::new(),
            colors: Vec::new(),
            features: Features::default(),
        }
    }

    /// Surveys the world. Runs on all available cores.
    pub(crate) fn build(gen: &WorldGen) -> Self {
        let cfg = gen.config();
        let w = cfg.width_tiles();
        let d = cfg.depth_tiles();
        let mut step = if w.max(d) <= 2048 { 4 } else { 8 };
        while w.max(d) / step > 1024 {
            step *= 2;
        }
        let nx = (w / step) as usize + 1;
        let nz = (d / step) as usize + 1;
        let sea = cfg.sea_level;

        let mut heights = vec![0.0f32; nx * nz];
        let mut biomes = vec![0u8; nx * nz];
        let mut colors = vec![[0u8; 3]; nx * nz];

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
        let rows_per_band = nz.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let bands = heights
                .chunks_mut(rows_per_band * nx)
                .zip(biomes.chunks_mut(rows_per_band * nx))
                .zip(colors.chunks_mut(rows_per_band * nx))
                .enumerate();
            for (band, ((hs, bs), cs)) in bands {
                scope.spawn(move || {
                    let z0 = band * rows_per_band;
                    for (row, ((hrow, brow), crow)) in hs
                        .chunks_mut(nx)
                        .zip(bs.chunks_mut(nx))
                        .zip(cs.chunks_mut(nx))
                        .enumerate()
                    {
                        let z = ((z0 + row) as i32 * step) as f32;
                        for ix in 0..nx {
                            let x = (ix as i32 * step) as f32;
                            let s = gen.shape(x, z);
                            let climate = gen.climate(x, z, s.height);
                            let biome = classify(climate, s.height - sea, s.continent);
                            hrow[ix] = s.height;
                            brow[ix] = biome as u8;
                            crow[ix] = map_color(gen, biome, x, z, s.height, sea);
                        }
                    }
                });
            }
        });

        // With the survey in hand, plan rivers, settlements and roads.
        let features = Features::plan(
            &Survey {
                step,
                nx,
                nz,
                sea,
                heights: &heights,
                biomes: &biomes,
            },
            cfg,
        );
        // Rivers show on the map and on the distant terrain.
        for &c in &features.river_cells {
            colors[c as usize] = [0x4a, 0x90, 0xbe];
        }

        Overview {
            step,
            nx,
            nz,
            sea_level: sea,
            heights,
            biomes,
            colors,
            features,
        }
    }

    /// The settlements planned for this world; the first is the largest.
    pub fn settlements(&self) -> &[Settlement] {
        self.features.settlements()
    }

    /// Number of overview cells crossed by rivers.
    pub fn river_cell_count(&self) -> usize {
        self.features.river_cells.len()
    }

    /// Tiles between neighbouring samples.
    pub fn step(&self) -> i32 {
        self.step
    }

    /// Number of samples along X and Z.
    pub fn size(&self) -> (usize, usize) {
        (self.nx, self.nz)
    }

    /// Surveyed terrain height at sample `(ix, iz)`.
    #[inline]
    pub fn height(&self, ix: usize, iz: usize) -> f32 {
        self.heights[iz * self.nx + ix]
    }

    /// Surveyed biome at sample `(ix, iz)`.
    #[inline]
    pub fn biome(&self, ix: usize, iz: usize) -> Biome {
        Biome::from_u8(self.biomes[iz * self.nx + ix])
    }

    /// Flat map colour at sample `(ix, iz)` (no relief shading).
    #[inline]
    pub fn color(&self, ix: usize, iz: usize) -> [u8; 3] {
        self.colors[iz * self.nx + ix]
    }

    /// Bilinearly interpolated surveyed height at a world position.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        if self.nx < 2 || self.nz < 2 {
            return self.sea_level;
        }
        let fx = (x / self.step as f32).clamp(0.0, self.nx as f32 - 1.001);
        let fz = (z / self.step as f32).clamp(0.0, self.nz as f32 - 1.001);
        let (ix, iz) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - ix as f32, fz - iz as f32);
        let a = lerp(self.height(ix, iz), self.height(ix + 1, iz), tx);
        let b = lerp(self.height(ix, iz + 1), self.height(ix + 1, iz + 1), tx);
        lerp(a, b, tz)
    }

    /// Renders the whole world as an RGBA image, one pixel per sample, with
    /// relief shading. Returns `(width, height, pixels)`. This is the world
    /// map; it is also a handy way to preview a seed.
    pub fn render_map(&self) -> (u32, u32, Vec<u8>) {
        let mut out = vec![0u8; self.nx * self.nz * 4];
        let light = vec3(-0.55, 0.65, -0.52).normalize();
        for iz in 0..self.nz {
            for ix in 0..self.nx {
                let c = self.color(ix, iz);
                let h = self.height(ix, iz);
                let mut shade = 1.0;
                if h > self.sea_level {
                    let xl = self.height(ix.saturating_sub(1), iz).max(self.sea_level);
                    let xr = self.height((ix + 1).min(self.nx - 1), iz).max(self.sea_level);
                    let zu = self.height(ix, iz.saturating_sub(1)).max(self.sea_level);
                    let zd = self.height(ix, (iz + 1).min(self.nz - 1)).max(self.sea_level);
                    let n = vec3(xl - xr, 2.0 * self.step as f32 * 0.45, zu - zd).normalize();
                    shade = (0.55 + 0.75 * n.dot(light).max(0.0)).min(1.35);
                }
                let o = (iz * self.nx + ix) * 4;
                for k in 0..3 {
                    out[o + k] = (c[k] as f32 * shade).clamp(0.0, 255.0) as u8;
                }
                out[o + 3] = 255;
            }
        }
        // Roads and settlements are drawn over the relief.
        let mut put = |ix: i64, iz: i64, c: [u8; 3]| {
            if ix >= 0 && iz >= 0 && (ix as usize) < self.nx && (iz as usize) < self.nz {
                let o = (iz as usize * self.nx + ix as usize) * 4;
                out[o..o + 3].copy_from_slice(&c);
            }
        };
        for &c in &self.features.road_cells {
            put((c as usize % self.nx) as i64, (c as usize / self.nx) as i64, [0xc8, 0xa8, 0x70]);
        }
        for s in self.features.settlements() {
            let (cx, cz) = ((s.center.x / self.step) as i64, (s.center.y / self.step) as i64);
            let r = ((s.radius / self.step as f32).round() as i64).clamp(1, 3);
            for dz in -r..=r {
                for dx in -r..=r {
                    let edge = dx.abs() == r || dz.abs() == r;
                    put(cx + dx, cz + dz, if edge { [0x2a, 0x1c, 0x12] } else { [0xd8, 0x5a, 0x3a] });
                }
            }
        }
        (self.nx as u32, self.nz as u32, out)
    }

    /// Applies planned features (rivers, roads, settlements) to the raw
    /// terrain height at a world position.
    #[inline]
    pub fn modify_height(&self, x: f32, z: f32, base: f32) -> Modified {
        if self.features.is_empty() {
            return Modified {
                height: base,
                water: None,
                flags: 0,
            };
        }
        let (height, water, flags) = self.features.modify(x, z, base);
        Modified { height, water, flags }
    }

    /// How strongly a tile with the given feature bits pulls the blended
    /// ground colour of the vertices around it towards its own colour.
    #[inline]
    pub(crate) fn color_weight(feature: u8) -> u32 {
        if feature & (feature::ROAD | feature::PAVED) != 0 {
            4
        } else if feature & feature::RIVERBED != 0 {
            2
        } else {
            1
        }
    }

    /// Ground colour of a tile whose corners share the given feature bits.
    pub(crate) fn tile_color(&self, feature: u8, natural: Color, tx: i32, tz: i32, seed: u32) -> Color {
        if feature == 0 {
            natural
        } else {
            self.features.tile_color(feature, natural, tx, tz, seed)
        }
    }

    /// Updates a tile according to the feature bits shared by its corners.
    pub(crate) fn apply_tile_feature(&self, feature: u8, tile: &mut Tile) {
        if feature != 0 {
            self.features.apply_to_tile(feature, tile);
        }
    }

    /// Adds settlement buildings and furniture that fall inside a chunk.
    pub(crate) fn place_structures(
        &self,
        coord: ChunkCoord,
        tiles: &mut [Tile],
        props: &mut Vec<Prop>,
        height_at: &dyn Fn(f32, f32) -> f32,
    ) {
        self.features.place_structures(coord, tiles, props, height_at);
    }

    /// A good starting tile, if the plan has one (the main village square).
    pub fn preferred_spawn(&self) -> Option<IVec2> {
        self.features.preferred_spawn()
    }
}

/// Colour of a point on the world map.
fn map_color(gen: &WorldGen, biome: Biome, x: f32, z: f32, height: f32, sea: f32) -> [u8; 3] {
    let c: Color = match biome {
        Biome::Ocean => {
            let depth = sea - height;
            hex(0x4f9fc4).lerp(hex(0x1d4f7c), smoothstep(0.0, 22.0, depth))
        }
        Biome::Forest | Biome::Jungle | Biome::Taiga | Biome::Swamp => {
            // Woods read darker than open ground.
            let f = gen.forest_density(x, z);
            biome.ground_color().scale(1.0 - 0.28 * f)
        }
        _ => biome.ground_color(),
    };
    [c.r, c.g, c.b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::WorldConfig;

    #[test]
    fn overview_matches_the_generator() {
        let mut cfg = WorldConfig::new(4, 16);
        cfg.rivers = false;
        cfg.settlements = false;
        let gen = WorldGen::new(cfg);
        let ov = gen.overview();
        let (nx, nz) = ov.size();
        assert_eq!(nx, (gen.config().width_tiles() / ov.step()) as usize + 1);
        assert_eq!(nz, nx);
        for &(ix, iz) in &[(0usize, 0usize), (10, 20), (nx - 1, nz - 1), (nx / 2, nz / 2)] {
            let x = (ix as i32 * ov.step()) as f32;
            let z = (iz as i32 * ov.step()) as f32;
            assert_eq!(ov.height(ix, iz), gen.shape(x, z).height);
        }
        // Interpolation reproduces the samples.
        let s = ov.step() as f32;
        assert!((ov.height_at(10.0 * s, 20.0 * s) - ov.height(10, 20)).abs() < 1e-3);
    }

    #[test]
    fn map_image_has_land_and_sea() {
        let gen = WorldGen::new(WorldConfig::new(8, 16));
        let (w, h, px) = gen.overview().render_map();
        assert_eq!(px.len(), (w * h * 4) as usize);
        let mut land = 0;
        let mut sea = 0;
        for iz in 0..h as usize {
            for ix in 0..w as usize {
                if gen.overview().biome(ix, iz) == Biome::Ocean {
                    sea += 1;
                } else {
                    land += 1;
                }
            }
        }
        assert!(land > 0 && sea > 0, "land {land}, sea {sea}");
        // The corner of the map is always open sea.
        assert_eq!(gen.overview().biome(0, 0), Biome::Ocean);
    }
}
