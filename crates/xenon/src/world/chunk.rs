//! CPU-side data of one generated chunk.

use super::biome::{Biome, Ground};
use super::props::PropKind;
use super::{ChunkCoord, CHUNK_SIZE};
use crate::math::*;

/// Bit flags stored per tile.
pub mod flags {
    /// The tile cannot be walked on (for any of the reasons below).
    pub const BLOCKED: u8 = 1 << 0;
    /// The tile is under water too deep to wade through.
    pub const WATER: u8 = 1 << 1;
    /// The tile is too steep to climb.
    pub const STEEP: u8 = 1 << 2;
    /// A tree, boulder, wall or similar stands on the tile.
    pub const PROP: u8 = 1 << 3;
    /// A road runs over the tile.
    pub const ROAD: u8 = 1 << 4;
    /// The tile is part of a settlement.
    pub const SETTLEMENT: u8 = 1 << 5;
    /// The tile is drawn in its own flat colour (roads, paving, river beds)
    /// instead of the smoothly blended ground colour.
    pub const OVERLAY: u8 = 1 << 6;
}

/// One tile of the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tile {
    pub biome: Biome,
    pub ground: Ground,
    pub flags: u8,
    /// The tile's own ground colour, before blending with its neighbours.
    pub color: [u8; 3],
}

impl Tile {
    #[inline]
    pub fn is_walkable(&self) -> bool {
        self.flags & flags::BLOCKED == 0
    }

    #[inline]
    pub fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }
}

/// A piece of scenery placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prop {
    pub kind: PropKind,
    /// Which of the kind's pre-built shape variants to use.
    pub variant: u8,
    /// World position of the base.
    pub pos: Vec3,
    /// Rotation about the vertical axis, in radians.
    pub yaw: f32,
    pub scale: f32,
    /// Colour multiplier (255 = unchanged) for per-instance variety.
    pub tint: [u8; 3],
}

/// Vertices along one side of the padded height grid.
pub(crate) const HEIGHT_GRID: usize = CHUNK_SIZE as usize + 3;
/// Vertices along one side of a chunk.
pub(crate) const VERTEX_GRID: usize = CHUNK_SIZE as usize + 1;

/// Everything the engine knows about one chunk: heights, tiles and scenery.
///
/// This is plain data produced by [`super::WorldGen::generate_chunk`]; it is
/// immutable once built and shared between threads behind an `Arc`.
#[derive(Clone, Debug)]
pub struct ChunkData {
    pub coord: ChunkCoord,
    /// Vertex heights with a one-vertex border, so normals can be computed
    /// without neighbouring chunks.
    pub(crate) heights: Box<[f32]>,
    /// Smoothly blended ground colour per vertex.
    pub(crate) vertex_colors: Box<[[u8; 3]]>,
    pub(crate) tiles: Box<[Tile]>,
    /// Water surface height per vertex, for rivers and lakes above sea
    /// level. `NEG_INFINITY` where there is none. Empty if the chunk has no
    /// such water.
    pub(crate) water: Box<[f32]>,
    pub props: Vec<Prop>,
    pub min_height: f32,
    pub max_height: f32,
}

impl ChunkData {
    /// Height of the vertex at local grid position `(ix, iz)`; valid for
    /// `-1..=CHUNK_SIZE + 1` on both axes.
    #[inline]
    pub fn vertex_height(&self, ix: i32, iz: i32) -> f32 {
        debug_assert!((-1..=CHUNK_SIZE + 1).contains(&ix) && (-1..=CHUNK_SIZE + 1).contains(&iz));
        self.heights[(iz + 1) as usize * HEIGHT_GRID + (ix + 1) as usize]
    }

    /// Blended ground colour of the vertex at `(ix, iz)`, `0..=CHUNK_SIZE`.
    #[inline]
    pub fn vertex_color(&self, ix: i32, iz: i32) -> [u8; 3] {
        self.vertex_colors[iz as usize * VERTEX_GRID + ix as usize]
    }

    /// The tile at local position `(ix, iz)`, `0..CHUNK_SIZE`.
    #[inline]
    pub fn tile(&self, ix: i32, iz: i32) -> &Tile {
        &self.tiles[(iz * CHUNK_SIZE + ix) as usize]
    }

    /// All tiles in row-major order (z, then x).
    pub fn tiles(&self) -> &[Tile] {
        &self.tiles
    }

    /// True if the chunk contains river or lake water above sea level.
    pub fn has_water(&self) -> bool {
        !self.water.is_empty()
    }

    /// River / lake surface height at a vertex, if any.
    #[inline]
    pub fn vertex_water(&self, ix: i32, iz: i32) -> Option<f32> {
        if self.water.is_empty() {
            return None;
        }
        let w = self.water[iz as usize * VERTEX_GRID + ix as usize];
        (w > f32::NEG_INFINITY).then_some(w)
    }

    /// The four corner heights of a tile: `[h00, h10, h01, h11]` where the
    /// first digit is the x offset and the second the z offset.
    #[inline]
    pub fn tile_corners(&self, ix: i32, iz: i32) -> [f32; 4] {
        [
            self.vertex_height(ix, iz),
            self.vertex_height(ix + 1, iz),
            self.vertex_height(ix, iz + 1),
            self.vertex_height(ix + 1, iz + 1),
        ]
    }

    /// Terrain height at a position given in tiles relative to the chunk
    /// origin. Matches the rendered triangles exactly.
    pub fn height_at_local(&self, x: f32, z: f32) -> f32 {
        let max = CHUNK_SIZE as f32 - 1e-4;
        let x = x.clamp(0.0, max);
        let z = z.clamp(0.0, max);
        let ix = x as i32;
        let iz = z as i32;
        tile_height(self.tile_corners(ix, iz), x - ix as f32, z - iz as f32)
    }

    /// Approximate memory used by this chunk's data, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.heights.len() * 4
            + self.vertex_colors.len() * 3
            + self.tiles.len() * std::mem::size_of::<Tile>()
            + self.water.len() * 4
            + self.props.len() * std::mem::size_of::<Prop>()
    }
}

/// Decides how a tile's quad is split into two triangles.
///
/// Returns true when the diagonal runs from corner `00` to corner `11`. The
/// split follows whichever diagonal has the smaller height difference, which
/// makes ridges and valleys read cleanly instead of zig-zagging.
#[inline]
pub fn split_main_diagonal(h: [f32; 4]) -> bool {
    (h[0] - h[3]).abs() <= (h[1] - h[2]).abs()
}

/// Interpolated height inside a tile given its corner heights
/// `[h00, h10, h01, h11]` and the fractional position within it.
#[inline]
pub fn tile_height(h: [f32; 4], fx: f32, fz: f32) -> f32 {
    let [h00, h10, h01, h11] = h;
    if split_main_diagonal(h) {
        if fz >= fx {
            h00 + fx * (h11 - h01) + fz * (h01 - h00)
        } else {
            h00 + fx * (h10 - h00) + fz * (h11 - h10)
        }
    } else if fx + fz <= 1.0 {
        h00 + fx * (h10 - h00) + fz * (h01 - h00)
    } else {
        h11 + (1.0 - fx) * (h01 - h11) + (1.0 - fz) * (h10 - h11)
    }
}

/// The two triangles of a tile as corner indices into `[p00, p10, p01, p11]`,
/// counter-clockwise when seen from above.
#[inline]
pub fn tile_triangles(h: [f32; 4]) -> [[usize; 3]; 2] {
    if split_main_diagonal(h) {
        [[0, 2, 3], [0, 3, 1]]
    } else {
        [[0, 2, 1], [1, 2, 3]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_height_matches_corners_and_triangles() {
        for h in [
            [0.0, 1.0, 2.0, 3.0],
            [5.0, 0.0, 0.0, 5.0],
            [0.0, 5.0, 5.0, 0.0],
            [1.0, 1.0, 1.0, 4.0],
        ] {
            assert!((tile_height(h, 0.0, 0.0) - h[0]).abs() < 1e-5);
            assert!((tile_height(h, 1.0, 0.0) - h[1]).abs() < 1e-5);
            assert!((tile_height(h, 0.0, 1.0) - h[2]).abs() < 1e-5);
            assert!((tile_height(h, 1.0, 1.0) - h[3]).abs() < 1e-5);

            // Sample points must lie on the planes of the rendered triangles.
            let p = [
                vec3(0.0, h[0], 0.0),
                vec3(1.0, h[1], 0.0),
                vec3(0.0, h[2], 1.0),
                vec3(1.0, h[3], 1.0),
            ];
            for i in 0..=10 {
                for j in 0..=10 {
                    let (fx, fz) = (i as f32 / 10.0, j as f32 / 10.0);
                    let y = tile_height(h, fx, fz);
                    let ray = Ray::new(vec3(fx, 100.0, fz), -Vec3::Y);
                    let hit = tile_triangles(h)
                        .iter()
                        .filter_map(|t| ray.intersect_triangle(p[t[0]], p[t[1]], p[t[2]]))
                        .fold(f32::MAX, f32::min);
                    assert!(hit < f32::MAX, "no triangle under ({fx}, {fz})");
                    assert!((100.0 - hit - y).abs() < 1e-3, "{h:?} at ({fx},{fz})");
                }
            }
        }
    }

    #[test]
    fn tile_triangles_face_up() {
        for h in [[0.0, 1.0, 2.0, 3.0], [0.0, 5.0, 5.0, 0.0]] {
            let p = [
                vec3(0.0, h[0], 0.0),
                vec3(1.0, h[1], 0.0),
                vec3(0.0, h[2], 1.0),
                vec3(1.0, h[3], 1.0),
            ];
            for t in tile_triangles(h) {
                let n = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                assert!(n.y > 0.0);
            }
        }
    }
}
