//! Large, finite, procedurally generated worlds.
//!
//! The world is a rectangle of square tiles (one tile = one world unit),
//! grouped into [`CHUNK_SIZE`]-tile chunks. Everything about it is a pure
//! function of the [`WorldConfig`]: there is no stored map. Chunks are
//! generated on demand, in any order, on any thread, and always come out the
//! same.
//!
//! Because the world is finite, some planning happens once up front
//! ([`overview::Overview`]): a coarse map of the whole world that drives the
//! minimap, the distant-terrain meshes, rivers and settlements.
//!
//! * [`gen::WorldGen`] - the generator: terrain shape, climate, chunks.
//! * [`chunk::ChunkData`] - CPU data for one chunk (heights, tiles, scenery).
//! * [`mesher`] - turns chunk data into renderable meshes at several LODs.
//! * [`terrain::Terrain`] - streams chunks around a focus point, uploads
//!   them to the GPU and answers height / collision / ray queries.
//! * [`nav`] - tile pathfinding.

pub mod biome;
pub mod chunk;
pub mod far;
pub mod features;
pub mod gen;
pub mod mesher;
pub mod nav;
pub mod overview;
pub mod props;
pub mod terrain;

pub use biome::{Biome, Ground};
pub use chunk::{ChunkData, Prop, Tile};
pub use gen::WorldGen;
pub use props::{PropKind, PropLibrary};
pub use terrain::{PropHit, RayHit, Terrain, TerrainConfig};

use crate::math::*;

/// Tiles along one side of a chunk.
pub const CHUNK_SIZE: i32 = 32;
/// [`CHUNK_SIZE`] as a float.
pub const CHUNK_SIZE_F: f32 = CHUNK_SIZE as f32;
/// Number of terrain levels of detail (0 = full detail).
pub const LOD_COUNT: usize = 4;

/// Integer coordinates of a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        ChunkCoord { x, z }
    }

    /// The chunk containing tile `(tx, tz)`.
    pub fn from_tile(tx: i32, tz: i32) -> Self {
        ChunkCoord {
            x: tx.div_euclid(CHUNK_SIZE),
            z: tz.div_euclid(CHUNK_SIZE),
        }
    }

    /// The chunk containing world position `(x, z)`.
    pub fn from_world(x: f32, z: f32) -> Self {
        Self::from_tile(x.floor() as i32, z.floor() as i32)
    }

    /// Tile coordinates of this chunk's north-west corner.
    pub fn origin_tile(self) -> IVec2 {
        ivec2(self.x * CHUNK_SIZE, self.z * CHUNK_SIZE)
    }

    /// World-space XZ centre of this chunk.
    pub fn center(self) -> Vec2 {
        vec2(
            (self.x as f32 + 0.5) * CHUNK_SIZE_F,
            (self.z as f32 + 0.5) * CHUNK_SIZE_F,
        )
    }
}

/// Everything that defines a world. Two generators built from equal configs
/// produce identical worlds.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldConfig {
    /// Master seed.
    pub seed: u64,
    /// World width (east-west) in chunks.
    pub width_chunks: i32,
    /// World depth (north-south) in chunks.
    pub depth_chunks: i32,
    /// Height of the sea surface.
    pub sea_level: f32,
    /// Approximate height of the tallest mountain ridges above the plains.
    pub mountain_height: f32,
    /// Approximate height of the rolling hills.
    pub hill_height: f32,
    /// Positive values grow the land mass, negative values flood it.
    /// Sensible range is about `-0.3..=0.5`.
    pub land_bias: f32,
    /// Scales how much scenery (trees, rocks, plants) is placed.
    pub prop_density: f32,
    /// Carve rivers from the mountains down to the sea.
    pub rivers: bool,
    /// Place villages and connect them with roads.
    pub settlements: bool,
}

impl WorldConfig {
    /// A square world `size_chunks` chunks on a side.
    pub fn new(seed: u64, size_chunks: i32) -> Self {
        WorldConfig {
            seed,
            width_chunks: size_chunks.max(1),
            depth_chunks: size_chunks.max(1),
            sea_level: 0.0,
            mountain_height: 120.0,
            hill_height: 24.0,
            land_bias: 0.35,
            prop_density: 1.0,
            rivers: true,
            settlements: true,
        }
    }

    /// 1,024 x 1,024 tiles: a single island. Generates instantly.
    pub fn small(seed: u64) -> Self {
        Self::new(seed, 32)
    }

    /// 4,096 x 4,096 tiles (about 16.8 million tiles).
    pub fn medium(seed: u64) -> Self {
        Self::new(seed, 128)
    }

    /// 8,192 x 8,192 tiles (about 67 million tiles).
    pub fn large(seed: u64) -> Self {
        Self::new(seed, 256)
    }

    /// 16,384 x 16,384 tiles (about 268 million tiles).
    pub fn huge(seed: u64) -> Self {
        Self::new(seed, 512)
    }

    /// World width in tiles.
    pub fn width_tiles(&self) -> i32 {
        self.width_chunks * CHUNK_SIZE
    }

    /// World depth in tiles.
    pub fn depth_tiles(&self) -> i32 {
        self.depth_chunks * CHUNK_SIZE
    }

    /// True when the chunk lies inside the world.
    pub fn contains_chunk(&self, c: ChunkCoord) -> bool {
        c.x >= 0 && c.z >= 0 && c.x < self.width_chunks && c.z < self.depth_chunks
    }

    /// True when the tile lies inside the world.
    pub fn contains_tile(&self, tx: i32, tz: i32) -> bool {
        tx >= 0 && tz >= 0 && tx < self.width_tiles() && tz < self.depth_tiles()
    }
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self::medium(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_coords_floor_towards_negative_infinity() {
        assert_eq!(ChunkCoord::from_tile(0, 0), ChunkCoord::new(0, 0));
        assert_eq!(ChunkCoord::from_tile(31, 32), ChunkCoord::new(0, 1));
        assert_eq!(ChunkCoord::from_tile(-1, -32), ChunkCoord::new(-1, -1));
        assert_eq!(ChunkCoord::from_tile(-33, 0), ChunkCoord::new(-2, 0));
        assert_eq!(ChunkCoord::from_world(-0.5, 63.9), ChunkCoord::new(-1, 1));
        assert_eq!(ChunkCoord::new(2, 3).origin_tile(), ivec2(64, 96));
        assert_eq!(ChunkCoord::new(0, 0).center(), vec2(16.0, 16.0));
    }

    #[test]
    fn config_bounds() {
        let c = WorldConfig::new(1, 4);
        assert_eq!(c.width_tiles(), 128);
        assert!(c.contains_chunk(ChunkCoord::new(3, 3)));
        assert!(!c.contains_chunk(ChunkCoord::new(4, 0)));
        assert!(!c.contains_chunk(ChunkCoord::new(-1, 0)));
        assert!(c.contains_tile(127, 127));
        assert!(!c.contains_tile(128, 0));
    }
}
