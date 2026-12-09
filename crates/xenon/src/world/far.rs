//! Distant terrain.
//!
//! Detailed chunks only exist near the player, but the world is finite and
//! already surveyed, so the *whole* of it can be drawn cheaply from the
//! overview: a grid of coarse meshes that stand in for everything beyond the
//! streaming range. Mountains on the far side of the map are visible from
//! the moment the game starts.

use super::biome::Biome;
use super::gen::WorldGen;
use crate::color::{hex, Color};
use crate::math::*;
use crate::mesh::{pack_normal, Mesh, Vertex};

/// How far below the surveyed height the distant terrain is drawn, so it
/// tucks under the edge of the detailed chunks instead of poking through.
pub const FAR_TERRAIN_SINK: f32 = 2.5;

/// One block of distant terrain.
pub struct FarRegion {
    pub mesh: Mesh,
    pub bounds: Aabb,
}

/// Builds the distant-terrain meshes for a whole world: square blocks of
/// `cells_per_region` overview cells on a side.
pub fn build_far_regions(gen: &WorldGen, cells_per_region: usize) -> Vec<FarRegion> {
    let ov = gen.overview();
    let (nx, nz) = ov.size();
    if nx < 2 || nz < 2 {
        return Vec::new();
    }
    let step = ov.step() as f32;
    let sea = gen.config().sea_level;
    let cells = cells_per_region.max(1);
    let mut regions = Vec::new();

    let height = |ix: usize, iz: usize| ov.height(ix.min(nx - 1), iz.min(nz - 1));
    let color = |ix: usize, iz: usize| -> Color {
        if ov.biome(ix, iz) == Biome::Ocean {
            // The map shows the sea as blue; the mesh needs the sea *bed*,
            // because the water surface is drawn separately.
            let depth = sea - ov.height(ix, iz);
            hex(0xb9a878).lerp(hex(0x566a5c), smoothstep(0.5, 14.0, depth))
        } else {
            Color::from(ov.color(ix, iz))
        }
    };

    let mut rz = 0;
    while rz < nz - 1 {
        let z1 = (rz + cells).min(nz - 1);
        let mut rx = 0;
        while rx < nx - 1 {
            let x1 = (rx + cells).min(nx - 1);
            let (w, d) = (x1 - rx + 1, z1 - rz + 1);
            let mut mesh = Mesh::with_capacity(w * d, (w - 1) * (d - 1) * 6);
            let mut all_deep = true;
            for iz in rz..=z1 {
                for ix in rx..=x1 {
                    let h = ov.height(ix, iz);
                    if h > sea - 20.0 {
                        all_deep = false;
                    }
                    let n = vec3(
                        height(ix.saturating_sub(1), iz) - height(ix + 1, iz),
                        2.0 * step,
                        height(ix, iz.saturating_sub(1)) - height(ix, iz + 1),
                    )
                    .normalize();
                    mesh.vertices.push(Vertex {
                        pos: [ix as f32 * step, h - FAR_TERRAIN_SINK, iz as f32 * step],
                        normal: pack_normal(n, 0.0),
                        color: color(ix, iz).to_array(),
                    });
                }
            }
            // Deep, featureless sea bed is invisible under the water.
            if !all_deep {
                for cz in 0..d - 1 {
                    for cx in 0..w - 1 {
                        let i00 = (cz * w + cx) as u32;
                        let i10 = i00 + 1;
                        let i01 = i00 + w as u32;
                        let i11 = i01 + 1;
                        let h = |i: u32| mesh.vertices[i as usize].pos[1];
                        if (h(i00) - h(i11)).abs() <= (h(i10) - h(i01)).abs() {
                            mesh.indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                        } else {
                            mesh.indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
                        }
                    }
                }
                let bounds = mesh.bounds();
                regions.push(FarRegion { mesh, bounds });
            }
            rx = x1;
        }
        rz = z1;
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::WorldConfig;

    #[test]
    fn far_regions_tile_the_world_without_gaps() {
        let mut cfg = WorldConfig::new(3, 16);
        cfg.rivers = false;
        cfg.settlements = false;
        let gen = WorldGen::new(cfg);
        let regions = build_far_regions(&gen, 32);
        assert!(!regions.is_empty());
        let size = gen.config().width_tiles() as f32;
        let mut covered = 0.0;
        for r in &regions {
            assert!(!r.mesh.is_empty());
            assert!(r.mesh.indices.iter().all(|&i| (i as usize) < r.mesh.vertices.len()));
            assert!(r.bounds.min.x >= 0.0 && r.bounds.max.x <= size);
            assert!(r.bounds.min.z >= 0.0 && r.bounds.max.z <= size);
            covered += (r.bounds.max.x - r.bounds.min.x) * (r.bounds.max.z - r.bounds.min.z);
            // Every triangle faces up.
            for tri in r.mesh.indices.chunks_exact(3) {
                let p: Vec<Vec3> = tri.iter().map(|&i| Vec3::from(r.mesh.vertices[i as usize].pos)).collect();
                assert!((p[1] - p[0]).cross(p[2] - p[0]).y > 0.0);
            }
        }
        // Regions over deep sea are skipped, but land must be covered.
        assert!(covered > size * size * 0.3, "far terrain covers only {covered}");
        assert!(covered <= size * size * 1.0001);
    }

    #[test]
    fn far_terrain_sits_just_below_the_real_surface() {
        let gen = WorldGen::new(WorldConfig::new(3, 16));
        let regions = build_far_regions(&gen, 32);
        let v = regions[regions.len() / 2].mesh.vertices[5];
        let real = gen.shape(v.pos[0], v.pos[2]).height;
        assert!((real - FAR_TERRAIN_SINK - v.pos[1]).abs() < 1e-3);
    }
}
