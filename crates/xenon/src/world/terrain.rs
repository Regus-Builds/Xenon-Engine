//! Chunk streaming: keeps the world around a focus point generated, meshed
//! and on the GPU, and answers spatial queries about it.
//!
//! Generation and meshing run on background threads; the main thread only
//! uploads finished meshes (a bounded number per frame) and decides what to
//! load, refine or drop next. Nothing here blocks the frame.

use super::chunk::{tile_triangles, ChunkData, Tile};
use super::far::{build_far_regions, FarRegion};
use super::gen::WorldGen;
use super::mesher::{build_chunk_mesh, ChunkMesh, MeshOptions};
use super::nav::{self, Path, PathOptions};
use super::props::PropLibrary;
use super::{ChunkCoord, CHUNK_SIZE, CHUNK_SIZE_F, LOD_COUNT};
use crate::math::*;
use crate::render::{Frame, MeshId, Renderer};
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Streaming settings.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainConfig {
    /// Chunks within this many tiles of the focus are kept loaded.
    pub view_distance: f32,
    /// Distances (in tiles) at which chunks drop to detail levels 1, 2
    /// and 3.
    pub lod_distances: [f32; LOD_COUNT - 1],
    /// Finished chunks uploaded to the GPU per frame, at most.
    pub max_uploads_per_frame: usize,
    /// Background threads; 0 picks one per spare CPU core.
    pub worker_threads: usize,
    /// Draw the whole world beyond the streaming range from the overview.
    pub far_terrain: bool,
    pub mesh: MeshOptions,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        TerrainConfig {
            view_distance: 400.0,
            lod_distances: [110.0, 200.0, 300.0],
            max_uploads_per_frame: 8,
            worker_threads: 0,
            far_terrain: true,
            mesh: MeshOptions::default(),
        }
    }
}

/// Extra distance a chunk may drift beyond the view distance before it is
/// unloaded, so walking back and forth across a boundary does not thrash.
const UNLOAD_MARGIN: f32 = 48.0;
/// Distance band inside which a chunk keeps its current level of detail.
const LOD_HYSTERESIS: f32 = 14.0;
/// Overview cells along one side of a distant-terrain block.
const FAR_REGION_CELLS: usize = 32;

enum Job {
    Generate {
        coord: ChunkCoord,
        lod: u8,
        opts: MeshOptions,
        epoch: u32,
    },
    Remesh {
        data: Arc<ChunkData>,
        lod: u8,
        opts: MeshOptions,
        epoch: u32,
    },
}

struct Done {
    data: Arc<ChunkData>,
    lod: u8,
    epoch: u32,
    mesh: ChunkMesh,
    millis: f32,
}

struct Loaded {
    data: Arc<ChunkData>,
    lod: u8,
    epoch: u32,
    mesh: Option<MeshId>,
    water: Option<MeshId>,
    bounds: Aabb,
    remeshing: bool,
}

/// Where a ray met the terrain.
#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub position: Vec3,
    /// The tile that was hit.
    pub tile: IVec2,
    /// Distance along the ray.
    pub distance: f32,
}

/// Streaming statistics.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerrainStats {
    /// Chunks with meshes on the GPU.
    pub loaded: usize,
    /// Jobs running or queued on worker threads.
    pub in_flight: usize,
    /// Finished chunks waiting for their upload slot.
    pub waiting_upload: usize,
    /// Chunks wanted but not started yet.
    pub missing: usize,
    /// Chunks generated since start-up.
    pub generated: u64,
    /// Average time to generate and mesh one chunk, in milliseconds.
    pub avg_chunk_ms: f32,
    /// Distant-terrain blocks on the GPU.
    pub far_regions: usize,
}

/// The streamed world around a focus point.
pub struct Terrain {
    gen: Arc<WorldGen>,
    config: TerrainConfig,
    chunks: HashMap<ChunkCoord, Loaded>,
    generating: HashSet<ChunkCoord>,
    ready: Vec<Done>,
    job_tx: Option<Sender<Job>>,
    done_rx: Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
    worker_count: usize,
    in_flight: usize,
    far_rx: Option<Receiver<Vec<FarRegion>>>,
    far: Vec<(MeshId, Aabb)>,
    focus: Vec2,
    loaded_radius: f32,
    epoch: u32,
    missing: usize,
    generated: u64,
    total_ms: f64,
}

/// Distance from a point to the nearest point of a chunk's square.
fn chunk_distance(coord: ChunkCoord, p: Vec2) -> f32 {
    let x0 = coord.x as f32 * CHUNK_SIZE_F;
    let z0 = coord.z as f32 * CHUNK_SIZE_F;
    let dx = (x0 - p.x).max(p.x - (x0 + CHUNK_SIZE_F)).max(0.0);
    let dz = (z0 - p.y).max(p.y - (z0 + CHUNK_SIZE_F)).max(0.0);
    (dx * dx + dz * dz).sqrt()
}

impl Terrain {
    /// Starts the worker threads. No chunks are loaded until the first
    /// [`Terrain::update`].
    pub fn new(gen: Arc<WorldGen>, config: TerrainConfig) -> Self {
        let library = Arc::new(PropLibrary::new());
        let worker_count = if config.worker_threads > 0 {
            config.worker_threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1))
                .unwrap_or(1)
                .clamp(1, 12)
        };
        let (job_tx, job_rx) = channel::<Job>();
        let (done_tx, done_rx) = channel::<Done>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let workers = (0..worker_count)
            .map(|i| {
                let job_rx = job_rx.clone();
                let done_tx = done_tx.clone();
                let gen = gen.clone();
                let library = library.clone();
                std::thread::Builder::new()
                    .name(format!("xenon-chunk-{i}"))
                    .spawn(move || worker(job_rx, done_tx, gen, library))
                    .expect("failed to start a chunk worker thread")
            })
            .collect();

        let far_rx = config.far_terrain.then(|| {
            let (tx, rx) = channel();
            let gen = gen.clone();
            std::thread::Builder::new()
                .name("xenon-far-terrain".into())
                .spawn(move || {
                    let _ = tx.send(build_far_regions(&gen, FAR_REGION_CELLS));
                })
                .expect("failed to start the far terrain thread");
            rx
        });

        Terrain {
            gen,
            config,
            chunks: HashMap::new(),
            generating: HashSet::new(),
            ready: Vec::new(),
            job_tx: Some(job_tx),
            done_rx,
            workers,
            worker_count,
            in_flight: 0,
            far_rx,
            far: Vec::new(),
            focus: Vec2::ZERO,
            loaded_radius: 0.0,
            epoch: 0,
            missing: 0,
            generated: 0,
            total_ms: 0.0,
        }
    }

    pub fn generator(&self) -> &Arc<WorldGen> {
        &self.gen
    }

    pub fn config(&self) -> &TerrainConfig {
        &self.config
    }

    /// Changes the view distance (and scales the detail distances with it).
    pub fn set_view_distance(&mut self, tiles: f32) {
        let tiles = tiles.clamp(64.0, 4096.0);
        let scale = tiles / self.config.view_distance;
        self.config.view_distance = tiles;
        for d in &mut self.config.lod_distances {
            *d *= scale;
        }
    }

    /// Changes how chunks are meshed; loaded chunks are rebuilt in the
    /// background.
    pub fn set_mesh_options(&mut self, opts: MeshOptions) {
        if opts != self.config.mesh {
            self.config.mesh = opts;
            self.epoch += 1;
        }
    }

    fn desired_lod(&self, dist: f32, current: Option<u8>) -> u8 {
        let at = |d: f32| self.config.lod_distances.iter().filter(|&&t| d >= t).count() as u8;
        let raw = at(dist);
        match current {
            // Only switch once clearly past the threshold.
            Some(cur) if raw != cur && (at(dist - LOD_HYSTERESIS) == cur || at(dist + LOD_HYSTERESIS) == cur) => cur,
            _ => raw,
        }
    }

    /// Advances streaming: uploads finished chunks, requests missing ones,
    /// refines or coarsens levels of detail and unloads what is out of
    /// range. Call once per frame with the position to load around.
    pub fn update(&mut self, renderer: &mut Renderer, focus: Vec3) {
        self.step(renderer, focus, self.config.max_uploads_per_frame);
    }

    fn step(&mut self, renderer: &mut Renderer, focus: Vec3, upload_budget: usize) {
        self.focus = focus.xz();
        let focus = self.focus;
        let view = self.config.view_distance;

        // Distant terrain arrives once, shortly after start-up.
        if let Some(rx) = &self.far_rx {
            if let Ok(regions) = rx.try_recv() {
                for r in regions {
                    if let Some(id) = renderer.create_mesh(&r.mesh) {
                        self.far.push((id, r.bounds));
                    }
                }
                self.far_rx = None;
            }
        }

        // 1. Collect finished jobs.
        while let Ok(done) = self.done_rx.try_recv() {
            self.in_flight -= 1;
            self.generated += 1;
            self.total_ms += done.millis as f64;
            self.ready.push(done);
        }

        // 2. Upload the nearest finished chunks first.
        self.ready.sort_by(|a, b| {
            chunk_distance(b.data.coord, focus).total_cmp(&chunk_distance(a.data.coord, focus))
        });
        let mut uploads = 0;
        while uploads < upload_budget {
            let Some(done) = self.ready.pop() else { break };
            let coord = done.data.coord;
            self.generating.remove(&coord);
            if chunk_distance(coord, focus) > view + UNLOAD_MARGIN {
                // Went out of range while it was being built.
                if let Some(c) = self.chunks.get_mut(&coord) {
                    c.remeshing = false;
                }
                continue;
            }
            let mesh = renderer.create_mesh(&done.mesh.opaque);
            let water = renderer.create_mesh(&done.mesh.water);
            let loaded = Loaded {
                data: done.data,
                lod: done.lod,
                epoch: done.epoch,
                mesh,
                water,
                bounds: done.mesh.bounds,
                remeshing: false,
            };
            if let Some(old) = self.chunks.insert(coord, loaded) {
                if let Some(id) = old.mesh {
                    renderer.destroy_mesh(id);
                }
                if let Some(id) = old.water {
                    renderer.destroy_mesh(id);
                }
            }
            uploads += 1;
        }

        // 3. Work out what is wanted, and queue the most urgent jobs.
        let cfg = self.gen.config();
        let c0 = ChunkCoord::from_world(focus.x - view, focus.y - view);
        let c1 = ChunkCoord::from_world(focus.x + view, focus.y + view);
        let mut wanted: Vec<(f32, ChunkCoord, Option<u8>)> = Vec::new();
        let mut loaded_radius = view;
        for cz in c0.z.max(0)..=c1.z.min(cfg.depth_chunks - 1) {
            for cx in c0.x.max(0)..=c1.x.min(cfg.width_chunks - 1) {
                let coord = ChunkCoord::new(cx, cz);
                let dist = chunk_distance(coord, focus);
                if dist > view {
                    continue;
                }
                match self.chunks.get(&coord) {
                    None => {
                        loaded_radius = loaded_radius.min(dist);
                        if !self.generating.contains(&coord) {
                            wanted.push((dist, coord, None));
                        }
                    }
                    Some(c) if !c.remeshing => {
                        let lod = self.desired_lod(dist, Some(c.lod));
                        if lod != c.lod || c.epoch != self.epoch {
                            // Refining detail is a little less urgent than
                            // filling holes at the same distance.
                            wanted.push((dist + 24.0, coord, Some(lod)));
                        }
                    }
                    Some(_) => {}
                }
            }
        }
        self.loaded_radius = loaded_radius;
        self.missing = wanted.iter().filter(|w| w.2.is_none()).count();
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let max_in_flight = self.worker_count * 2 + 2;
        // Do not let finished-but-unuploaded chunks pile up without bound.
        let backlog_limit = upload_budget.max(1).saturating_mul(8).max(32);
        if let Some(tx) = &self.job_tx {
            for (dist, coord, remesh) in wanted {
                if self.in_flight >= max_in_flight || self.ready.len() + self.in_flight >= backlog_limit {
                    break;
                }
                let job = match remesh {
                    None => {
                        self.generating.insert(coord);
                        Job::Generate {
                            coord,
                            lod: self.desired_lod(dist, None),
                            opts: self.config.mesh,
                            epoch: self.epoch,
                        }
                    }
                    Some(lod) => {
                        let c = self.chunks.get_mut(&coord).unwrap();
                        c.remeshing = true;
                        Job::Remesh {
                            data: c.data.clone(),
                            lod,
                            opts: self.config.mesh,
                            epoch: self.epoch,
                        }
                    }
                };
                if tx.send(job).is_ok() {
                    self.in_flight += 1;
                }
            }
        }

        // 4. Unload chunks that have fallen out of range.
        let limit = view + UNLOAD_MARGIN;
        let mut dropped = Vec::new();
        self.chunks.retain(|coord, c| {
            if chunk_distance(*coord, focus) > limit && !c.remeshing {
                dropped.extend(c.mesh.take());
                dropped.extend(c.water.take());
                false
            } else {
                true
            }
        });
        for id in dropped {
            renderer.destroy_mesh(id);
        }
    }

    /// True when everything within view is loaded at its final level of
    /// detail and no work is pending.
    pub fn is_settled(&self) -> bool {
        self.in_flight == 0 && self.ready.is_empty() && self.missing == 0 && self.far_rx.is_none() && {
            let focus = self.focus;
            self.chunks.iter().all(|(coord, c)| {
                !c.remeshing
                    && c.epoch == self.epoch
                    && self.desired_lod(chunk_distance(*coord, focus), Some(c.lod)) == c.lod
            })
        }
    }

    /// Loads everything around `focus` before returning. Useful for loading
    /// screens, screenshots and tests. Gives up after `timeout`.
    pub fn load_blocking(&mut self, renderer: &mut Renderer, focus: Vec3, timeout: std::time::Duration) -> bool {
        let start = std::time::Instant::now();
        loop {
            self.step(renderer, focus, usize::MAX);
            if self.is_settled() {
                return true;
            }
            if start.elapsed() > timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Queues everything visible for drawing: chunks inside the camera's
    /// view, shadow casters near the frame's focus, river water and the
    /// distant terrain.
    pub fn collect(&self, frame: &mut Frame) {
        let frustum = frame.camera.frustum();
        let eye = frame.camera.position.xz();
        let shadow_reach = frame.env.shadow_distance + 12.0;
        let shadow_focus = frame.focus.xz();

        let mut visible: Vec<(f32, MeshId)> = Vec::new();
        for (coord, c) in &self.chunks {
            let Some(mesh) = c.mesh else { continue };
            if frustum.intersects_aabb(&c.bounds) {
                visible.push((chunk_distance(*coord, eye), mesh));
                if let Some(w) = c.water {
                    frame.draw_water_mesh(w);
                }
            }
            if chunk_distance(*coord, shadow_focus) < shadow_reach {
                frame.draw_shadow_caster(mesh);
            }
        }
        // Front to back, so nearer terrain hides farther terrain early.
        visible.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, mesh) in visible {
            frame.draw_world_mesh(mesh);
        }

        // The distant terrain starts where the fully loaded chunks end.
        let inner = (self.loaded_radius.min(self.config.view_distance) - 20.0).max(0.0);
        frame.far_inner_radius = inner;
        for (mesh, bounds) in &self.far {
            if !frustum.intersects_aabb(bounds) {
                continue;
            }
            // Skip blocks that lie entirely inside the detailed area.
            let c = [
                vec2(bounds.min.x, bounds.min.z),
                vec2(bounds.max.x, bounds.min.z),
                vec2(bounds.min.x, bounds.max.z),
                vec2(bounds.max.x, bounds.max.z),
            ];
            if c.iter().all(|p| p.distance(shadow_focus) < inner) {
                continue;
            }
            frame.draw_far_mesh(*mesh);
        }
    }

    pub fn stats(&self) -> TerrainStats {
        TerrainStats {
            loaded: self.chunks.len(),
            in_flight: self.in_flight,
            waiting_upload: self.ready.len(),
            missing: self.missing,
            generated: self.generated,
            avg_chunk_ms: if self.generated > 0 {
                (self.total_ms / self.generated as f64) as f32
            } else {
                0.0
            },
            far_regions: self.far.len(),
        }
    }

    // --- Queries -------------------------------------------------------------

    /// Data of a loaded chunk.
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.chunks.get(&coord).map(|c| &c.data)
    }

    /// Level of detail a loaded chunk is currently drawn at.
    pub fn chunk_lod(&self, coord: ChunkCoord) -> Option<u8> {
        self.chunks.get(&coord).map(|c| c.lod)
    }

    /// Terrain height at a world position, if that chunk is loaded.
    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        let coord = ChunkCoord::from_world(x, z);
        let c = self.chunks.get(&coord)?;
        let o = coord.origin_tile();
        Some(c.data.height_at_local(x - o.x as f32, z - o.y as f32))
    }

    /// Terrain height at a world position; computes it from the generator
    /// when the chunk is not loaded (slower).
    pub fn height_at_or_generate(&self, x: f32, z: f32) -> f32 {
        self.height_at(x, z).unwrap_or_else(|| self.gen.height(x, z))
    }

    /// The tile at `(tx, tz)`, if its chunk is loaded.
    pub fn tile(&self, tx: i32, tz: i32) -> Option<&Tile> {
        let coord = ChunkCoord::from_tile(tx, tz);
        let c = self.chunks.get(&coord)?;
        Some(c.data.tile(tx.rem_euclid(CHUNK_SIZE), tz.rem_euclid(CHUNK_SIZE)))
    }

    /// Whether a character can stand on tile `(tx, tz)`. Unloaded tiles and
    /// tiles outside the world are not walkable.
    pub fn is_walkable(&self, tx: i32, tz: i32) -> bool {
        self.tile(tx, tz).is_some_and(|t| t.is_walkable())
    }

    /// World position of the centre of a tile, on the ground.
    pub fn tile_center(&self, tile: IVec2) -> Vec3 {
        let (x, z) = (tile.x as f32 + 0.5, tile.y as f32 + 0.5);
        vec3(x, self.height_at_or_generate(x, z), z)
    }

    /// Finds a walking route between two tiles through the loaded world.
    pub fn find_path(&self, start: IVec2, goal: IVec2, opts: &PathOptions) -> Option<Path> {
        nav::find_path(&|x, z| self.is_walkable(x, z), start, goal, opts)
    }

    /// Finds the walkable tile nearest to `tile` within `radius` tiles.
    pub fn nearest_walkable(&self, tile: IVec2, radius: i32) -> Option<IVec2> {
        if self.is_walkable(tile.x, tile.y) {
            return Some(tile);
        }
        let mut best: Option<(i32, IVec2)> = None;
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let d = dx * dx + dz * dz;
                if best.is_some_and(|(b, _)| d >= b) {
                    continue;
                }
                let t = tile + ivec2(dx, dz);
                if self.is_walkable(t.x, t.y) {
                    best = Some((d, t));
                }
            }
        }
        best.map(|(_, t)| t)
    }

    /// Casts a ray against the loaded terrain (the ground itself, not
    /// scenery) and returns the first hit within `max_distance`.
    pub fn raycast(&self, ray: &Ray, max_distance: f32) -> Option<RayHit> {
        let (o, d) = (ray.origin, ray.dir);
        if d == Vec3::ZERO {
            return None;
        }
        let mut tx = o.x.floor() as i32;
        let mut tz = o.z.floor() as i32;
        let step_x = if d.x > 0.0 { 1 } else { -1 };
        let step_z = if d.z > 0.0 { 1 } else { -1 };
        let inv_x = if d.x != 0.0 { 1.0 / d.x.abs() } else { f32::INFINITY };
        let inv_z = if d.z != 0.0 { 1.0 / d.z.abs() } else { f32::INFINITY };
        let mut next_x = if d.x > 0.0 {
            (tx as f32 + 1.0 - o.x) * inv_x
        } else if d.x < 0.0 {
            (o.x - tx as f32) * inv_x
        } else {
            f32::INFINITY
        };
        let mut next_z = if d.z > 0.0 {
            (tz as f32 + 1.0 - o.z) * inv_z
        } else if d.z < 0.0 {
            (o.z - tz as f32) * inv_z
        } else {
            f32::INFINITY
        };

        let mut t = 0.0f32;
        let mut cached: Option<(ChunkCoord, Option<&ChunkData>)> = None;
        loop {
            let exit = next_x.min(next_z).min(max_distance);
            let coord = ChunkCoord::from_tile(tx, tz);
            let data = match cached {
                Some((c, data)) if c == coord => data,
                _ => {
                    let data = self.chunks.get(&coord).map(|c| &*c.data);
                    cached = Some((coord, data));
                    data
                }
            };
            if let Some(data) = data {
                let h = data.tile_corners(tx.rem_euclid(CHUNK_SIZE), tz.rem_euclid(CHUNK_SIZE));
                let top = h[0].max(h[1]).max(h[2]).max(h[3]);
                let (y0, y1) = (o.y + d.y * t, o.y + d.y * exit);
                // Only bother with the triangles if the ray dips to the
                // height of this tile while crossing it.
                if y0.min(y1) <= top + 1e-3 {
                    let (fx, fz) = (tx as f32, tz as f32);
                    let p = [
                        vec3(fx, h[0], fz),
                        vec3(fx + 1.0, h[1], fz),
                        vec3(fx, h[2], fz + 1.0),
                        vec3(fx + 1.0, h[3], fz + 1.0),
                    ];
                    let mut best: Option<f32> = None;
                    for tri in tile_triangles(h) {
                        if let Some(dist) = ray.intersect_triangle(p[tri[0]], p[tri[1]], p[tri[2]]) {
                            if dist <= max_distance && best.is_none_or(|b| dist < b) {
                                best = Some(dist);
                            }
                        }
                    }
                    if let Some(distance) = best {
                        return Some(RayHit {
                            position: ray.at(distance),
                            tile: ivec2(tx, tz),
                            distance,
                        });
                    }
                }
            }
            if exit >= max_distance {
                return None;
            }
            t = exit;
            if next_x < next_z {
                tx += step_x;
                next_x += inv_x;
            } else {
                tz += step_z;
                next_z += inv_z;
            }
        }
    }

    /// Frees every GPU resource held by the terrain.
    pub fn destroy(&mut self, renderer: &mut Renderer) {
        for (_, c) in self.chunks.drain() {
            if let Some(id) = c.mesh {
                renderer.destroy_mesh(id);
            }
            if let Some(id) = c.water {
                renderer.destroy_mesh(id);
            }
        }
        for (id, _) in self.far.drain(..) {
            renderer.destroy_mesh(id);
        }
    }
}

impl Drop for Terrain {
    fn drop(&mut self) {
        // Closing the job channel makes every worker's `recv` fail, which is
        // their signal to exit.
        self.job_tx = None;
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker(jobs: Arc<Mutex<Receiver<Job>>>, done: Sender<Done>, gen: Arc<WorldGen>, library: Arc<PropLibrary>) {
    loop {
        let job = {
            let Ok(guard) = jobs.lock() else { return };
            guard.recv()
        };
        let Ok(job) = job else { return };
        let start = std::time::Instant::now();
        let (data, lod, opts, epoch) = match job {
            Job::Generate { coord, lod, opts, epoch } => (Arc::new(gen.generate_chunk(coord)), lod, opts, epoch),
            Job::Remesh { data, lod, opts, epoch } => (data, lod, opts, epoch),
        };
        let mesh = build_chunk_mesh(&data, lod, &library, &opts);
        let millis = start.elapsed().as_secs_f32() * 1000.0;
        if done
            .send(Done {
                data,
                lod,
                epoch,
                mesh,
                millis,
            })
            .is_err()
        {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_distance_is_zero_inside_and_grows_outside() {
        let c = ChunkCoord::new(2, 3);
        assert_eq!(chunk_distance(c, vec2(70.0, 100.0)), 0.0);
        assert_eq!(chunk_distance(c, vec2(64.0, 96.0)), 0.0);
        assert!((chunk_distance(c, vec2(54.0, 100.0)) - 10.0).abs() < 1e-5);
        assert!((chunk_distance(c, vec2(99.0, 132.0)) - 5.0).abs() < 1e-5);
        // Diagonal from the corner.
        assert!((chunk_distance(c, vec2(61.0, 92.0)) - 5.0).abs() < 1e-5);
    }
}
