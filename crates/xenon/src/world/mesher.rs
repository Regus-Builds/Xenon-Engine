//! Turns [`ChunkData`] into renderable meshes.
//!
//! One chunk becomes one opaque mesh (terrain, skirts and all its scenery
//! baked together) plus, where rivers or lakes cross it, one water mesh.
//! Coarser levels of detail halve the terrain resolution each step and swap
//! scenery for cheaper versions.

use super::chunk::{flags, split_main_diagonal, tile_triangles, ChunkData};
use super::props::{prop_lod_for_chunk_lod, PropLibrary};
use super::{CHUNK_SIZE, LOD_COUNT};
use crate::color::Color;
use crate::math::*;
use crate::mesh::{pack_normal, Mesh, Vertex};

/// Options controlling how chunks are meshed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshOptions {
    /// Light each triangle with its own face normal (the faceted low-poly
    /// look). When false, normals are smoothed across tiles for the softer
    /// look of classic tile-based 3D games.
    pub flat_shading: bool,
    /// Random brightness variation applied per tile (`0.03` = +-3%).
    pub tile_jitter: f32,
    /// Bake scenery into the chunk mesh.
    pub props: bool,
}

impl Default for MeshOptions {
    fn default() -> Self {
        MeshOptions {
            flat_shading: true,
            tile_jitter: 0.03,
            props: true,
        }
    }
}

/// The meshes for one chunk at one level of detail.
#[derive(Clone, Debug, Default)]
pub struct ChunkMesh {
    /// Terrain and scenery.
    pub opaque: Mesh,
    /// River and lake surfaces (empty for most chunks).
    pub water: Mesh,
    pub bounds: Aabb,
}

/// Tiles spanned by one terrain cell at a level of detail.
#[inline]
pub fn lod_step(lod: u8) -> i32 {
    1 << (lod as usize).min(LOD_COUNT - 1)
}

/// Builds the meshes for a chunk. Pure and thread-safe.
pub fn build_chunk_mesh(data: &ChunkData, lod: u8, library: &PropLibrary, opts: &MeshOptions) -> ChunkMesh {
    let lod = (lod as usize).min(LOD_COUNT - 1) as u8;
    let step = lod_step(lod);
    let cells = CHUNK_SIZE / step;
    let origin = data.coord.origin_tile();
    let (ox, oz) = (origin.x as f32, origin.y as f32);

    let mut mesh = Mesh::with_capacity((cells * cells * 6 + cells * 16) as usize, (cells * cells * 6 + cells * 24) as usize);

    let position = |ix: i32, iz: i32| vec3(ox + ix as f32, data.vertex_height(ix, iz), oz + iz as f32);
    let smooth_normal = |ix: i32, iz: i32| {
        vec3(
            data.vertex_height(ix - 1, iz) - data.vertex_height(ix + 1, iz),
            2.0,
            data.vertex_height(ix, iz - 1) - data.vertex_height(ix, iz + 1),
        )
        .normalize()
    };

    // --- Terrain -----------------------------------------------------------
    for cz in 0..cells {
        for cx in 0..cells {
            let (x0, z0) = (cx * step, cz * step);
            let (x1, z1) = (x0 + step, z0 + step);
            let grid = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)];
            let p = grid.map(|(x, z)| position(x, z));
            let h = [p[0].y, p[1].y, p[2].y, p[3].y];

            // Roads and other overlays keep their own flat colour; everything
            // else uses the smoothly blended ground colours.
            let probe = data.tile((x0 + step / 2).min(CHUNK_SIZE - 1), (z0 + step / 2).min(CHUNK_SIZE - 1));
            let mut colors = if probe.has(flags::OVERLAY) {
                [Color::from(probe.color); 4]
            } else {
                grid.map(|(x, z)| Color::from(data.vertex_color(x, z)))
            };
            if opts.tile_jitter > 0.0 {
                let r = hash2_f32(0x7e11, origin.x + x0, origin.y + z0) * 2.0 - 1.0;
                let k = 1.0 + r * opts.tile_jitter;
                for c in &mut colors {
                    *c = c.scale(k);
                }
            }

            for tri in tile_triangles(h) {
                let tp = [p[tri[0]], p[tri[1]], p[tri[2]]];
                let tc = [colors[tri[0]], colors[tri[1]], colors[tri[2]]];
                if opts.flat_shading {
                    mesh.push_tri(tp, tc);
                } else {
                    let base = mesh.vertices.len() as u32;
                    for k in 0..3 {
                        let (gx, gz) = grid[tri[k]];
                        mesh.vertices.push(Vertex {
                            pos: tp[k].to_array(),
                            normal: pack_normal(smooth_normal(gx, gz), 0.0),
                            color: tc[k].to_array(),
                        });
                    }
                    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
                }
            }
        }
    }

    // --- Skirts ------------------------------------------------------------
    // Neighbouring chunks may be at a different level of detail, which
    // leaves hairline cracks along the shared edge. A short curtain hanging
    // from each edge hides them.
    let drop = Vec3::Y * (step as f32 * 1.75 + 0.75);
    let mut skirt = |a: (i32, i32), b: (i32, i32)| {
        let (pa, pb) = (position(a.0, a.1), position(b.0, b.1));
        let (ca, cb) = (Color::from(data.vertex_color(a.0, a.1)), Color::from(data.vertex_color(b.0, b.1)));
        let i = mesh.push_vertex(pa, Vec3::Y, ca);
        mesh.push_vertex(pb, Vec3::Y, cb);
        mesh.push_vertex(pb - drop, Vec3::Y, cb);
        mesh.push_vertex(pa - drop, Vec3::Y, ca);
        mesh.indices.extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
    };
    for c in 0..cells {
        let (a, b) = (c * step, (c + 1) * step);
        skirt((a, 0), (b, 0)); // north edge, facing -z
        skirt((b, CHUNK_SIZE), (a, CHUNK_SIZE)); // south edge, facing +z
        skirt((0, b), (0, a)); // west edge, facing -x
        skirt((CHUNK_SIZE, a), (CHUNK_SIZE, b)); // east edge, facing +x
    }

    // --- Scenery -----------------------------------------------------------
    if opts.props {
        let prop_lod = prop_lod_for_chunk_lod(lod);
        for prop in &data.props {
            if prop.kind.max_chunk_lod() < lod {
                continue;
            }
            let src = library.mesh(prop.kind, prop.variant, prop_lod);
            mesh.append_instance(src, prop.pos, prop.yaw, prop.scale, prop.tint);
        }
    }

    // --- River and lake water ------------------------------------------------
    let mut water = Mesh::new();
    if data.has_water() {
        build_water(data, step, &mut water);
    }

    let mut bounds = mesh.bounds();
    if !water.is_empty() {
        bounds = bounds.union(&water.bounds());
    }
    ChunkMesh {
        opaque: mesh,
        water,
        bounds,
    }
}

/// Builds the surface of rivers and lakes crossing the chunk: one quad per
/// cell wherever the water stands above the ground.
fn build_water(data: &ChunkData, step: i32, out: &mut Mesh) {
    let origin = data.coord.origin_tile();
    let cells = CHUNK_SIZE / step;
    let color = Color::WHITE;
    for cz in 0..cells {
        for cx in 0..cells {
            let (x0, z0) = (cx * step, cz * step);
            let grid = [(x0, z0), (x0 + step, z0), (x0, z0 + step), (x0 + step, z0 + step)];
            let levels = grid.map(|(x, z)| data.vertex_water(x, z));
            let known: Vec<f32> = levels.iter().flatten().copied().collect();
            if known.is_empty() {
                continue;
            }
            let fallback = known.iter().sum::<f32>() / known.len() as f32;
            let ground = grid.map(|(x, z)| data.vertex_height(x, z));
            let surface = [0, 1, 2, 3].map(|k| levels[k].unwrap_or(fallback));
            // Skip cells where the ground is above the water everywhere.
            if (0..4).all(|k| ground[k] >= surface[k]) {
                continue;
            }
            let p = [0, 1, 2, 3].map(|k| {
                vec3(
                    (origin.x + grid[k].0) as f32,
                    surface[k],
                    (origin.y + grid[k].1) as f32,
                )
            });
            let tris = if split_main_diagonal(surface) {
                [[0, 2, 3], [0, 3, 1]]
            } else {
                [[0, 2, 1], [1, 2, 3]]
            };
            for t in tris {
                out.push_tri([p[t[0]], p[t[1]], p[t[2]]], [color; 3]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::unpack_normal;
    use crate::world::{ChunkCoord, WorldConfig, WorldGen};

    fn test_chunk() -> (WorldGen, ChunkData) {
        let mut cfg = WorldConfig::new(5, 16);
        cfg.rivers = false;
        cfg.settlements = false;
        let gen = WorldGen::new(cfg);
        let spawn = gen.find_spawn();
        let chunk = gen.generate_chunk(ChunkCoord::from_tile(spawn.x, spawn.y));
        (gen, chunk)
    }

    #[test]
    fn terrain_triangle_counts_follow_lod() {
        let (_gen, chunk) = test_chunk();
        let lib = PropLibrary::new();
        let opts = MeshOptions {
            props: false,
            ..Default::default()
        };
        for lod in 0..LOD_COUNT as u8 {
            let m = build_chunk_mesh(&chunk, lod, &lib, &opts);
            let cells = (CHUNK_SIZE / lod_step(lod)) as usize;
            let expected = cells * cells * 2 + cells * 4 * 2;
            assert_eq!(m.opaque.triangle_count(), expected, "lod {lod}");
            assert!(m.opaque.indices.iter().all(|&i| (i as usize) < m.opaque.vertices.len()));
        }
    }

    #[test]
    fn terrain_faces_point_up_and_stay_in_bounds() {
        let (_gen, chunk) = test_chunk();
        let lib = PropLibrary::new();
        let opts = MeshOptions {
            props: false,
            ..Default::default()
        };
        let m = build_chunk_mesh(&chunk, 0, &lib, &opts);
        let terrain_tris = (CHUNK_SIZE * CHUNK_SIZE * 2) as usize;
        let o = chunk.coord.origin_tile();
        for tri in m.opaque.indices.chunks_exact(3).take(terrain_tris) {
            let p: Vec<Vec3> = tri.iter().map(|&i| Vec3::from(m.opaque.vertices[i as usize].pos)).collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            assert!(n.y > 0.0, "terrain triangle faces down");
            assert!(unpack_normal(m.opaque.vertices[tri[0] as usize].normal).y > 0.0);
            for q in p {
                assert!(q.x >= o.x as f32 && q.x <= (o.x + CHUNK_SIZE) as f32);
                assert!(q.z >= o.y as f32 && q.z <= (o.y + CHUNK_SIZE) as f32);
            }
        }
        assert!(m.bounds.max.y >= chunk.max_height - 1e-3);
    }

    #[test]
    fn skirts_face_away_from_the_chunk() {
        let (_gen, chunk) = test_chunk();
        let lib = PropLibrary::new();
        let opts = MeshOptions {
            props: false,
            ..Default::default()
        };
        let m = build_chunk_mesh(&chunk, 1, &lib, &opts);
        let cells = (CHUNK_SIZE / lod_step(1)) as usize;
        let center = chunk.coord.center();
        let skirt_tris = m.opaque.indices.chunks_exact(3).skip(cells * cells * 2);
        let mut count = 0;
        for tri in skirt_tris {
            let p: Vec<Vec3> = tri.iter().map(|&i| Vec3::from(m.opaque.vertices[i as usize].pos)).collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let mid = (p[0] + p[1] + p[2]) / 3.0;
            let outward = vec3(mid.x - center.x, 0.0, mid.z - center.y);
            assert!(n.dot(outward) > 0.0, "skirt triangle faces into the chunk");
            assert!(n.y.abs() < 1e-3, "skirts must be vertical");
            count += 1;
        }
        assert_eq!(count, cells * 4 * 2);
    }

    #[test]
    fn mesh_surface_matches_height_queries() {
        let (_gen, chunk) = test_chunk();
        let lib = PropLibrary::new();
        let opts = MeshOptions {
            props: false,
            ..Default::default()
        };
        let m = build_chunk_mesh(&chunk, 0, &lib, &opts);
        let o = chunk.coord.origin_tile();
        let terrain_tris = (CHUNK_SIZE * CHUNK_SIZE * 2) as usize;
        let mut rng = Rng::new(1);
        for _ in 0..200 {
            let lx = rng.range(0.05, CHUNK_SIZE as f32 - 0.05);
            let lz = rng.range(0.05, CHUNK_SIZE as f32 - 0.05);
            let ray = Ray::new(vec3(o.x as f32 + lx, 1000.0, o.y as f32 + lz), -Vec3::Y);
            // Only the two triangles of the tile under the point can be hit.
            let tile = (lz as usize * CHUNK_SIZE as usize + lx as usize) * 2;
            let mut hit = None;
            for t in tile..tile + 2 {
                assert!(t < terrain_tris);
                let i = &m.opaque.indices[t * 3..t * 3 + 3];
                let p = |k: usize| Vec3::from(m.opaque.vertices[i[k] as usize].pos);
                if let Some(d) = ray.intersect_triangle(p(0), p(1), p(2)) {
                    hit = Some(1000.0 - d);
                }
            }
            let y = hit.expect("ray missed the tile's triangles");
            assert!((y - chunk.height_at_local(lx, lz)).abs() < 2e-3);
        }
    }

    #[test]
    fn props_add_geometry_at_near_lods_only() {
        let (gen, _) = test_chunk();
        let lib = PropLibrary::new();
        // Find a chunk that actually has scenery.
        let mut chunk = None;
        'search: for cz in 4..12 {
            for cx in 4..12 {
                let c = gen.generate_chunk(ChunkCoord::new(cx, cz));
                if c.props.len() > 30 {
                    chunk = Some(c);
                    break 'search;
                }
            }
        }
        let chunk = chunk.expect("no chunk with scenery near the centre");
        let with = MeshOptions::default();
        let without = MeshOptions {
            props: false,
            ..Default::default()
        };
        let a = build_chunk_mesh(&chunk, 0, &lib, &with).opaque.triangle_count();
        let b = build_chunk_mesh(&chunk, 0, &lib, &without).opaque.triangle_count();
        assert!(a > b);
        let far = build_chunk_mesh(&chunk, 3, &lib, &with).opaque.triangle_count();
        assert!(far < a / 4, "far lod is not much cheaper: {far} vs {a}");
    }

    #[test]
    fn smooth_shading_produces_the_same_geometry() {
        let (_gen, chunk) = test_chunk();
        let lib = PropLibrary::new();
        let flat = build_chunk_mesh(&chunk, 0, &lib, &MeshOptions { props: false, ..Default::default() });
        let smooth = build_chunk_mesh(
            &chunk,
            0,
            &lib,
            &MeshOptions {
                props: false,
                flat_shading: false,
                ..Default::default()
            },
        );
        assert_eq!(flat.opaque.vertices.len(), smooth.opaque.vertices.len());
        for (a, b) in flat.opaque.vertices.iter().zip(&smooth.opaque.vertices) {
            assert_eq!(a.pos, b.pos);
        }
    }
}
