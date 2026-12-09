//! The sandbox game: a player character, wandering villagers, grazing
//! herds and wary wildlife, and a world to walk around in.

use crate::hud::Hud;
use std::sync::Arc;
use std::time::Duration;
use xenon::actor::{Character, Gait};
use xenon::anim::Rig;
use xenon::app::{Engine, Game};
use xenon::camera::OrbitCamera;
use xenon::character::{build_humanoid, clip, humanoid_rig, Hair, HumanoidStyle};
use xenon::color::{hex, rgba, Color};
use xenon::creature::{self, build_quadruped, quadruped_gait, quadruped_rig, QuadrupedStyle};
use xenon::input::{KeyCode, MouseButton};
use xenon::math::*;
use xenon::render::{Environment, Frame, SkinnedMeshId, Ui};
use xenon::world::chunk::flags;
use xenon::world::nav::{can_step, PathOptions};
use xenon::world::{Terrain, TerrainConfig, WorldConfig, WorldGen};

/// Command-line options.
#[derive(Clone, Debug)]
pub struct Options {
    pub seed: u64,
    pub size_chunks: i32,
    pub view_distance: f32,
    pub start_hour: f32,
    pub npcs: usize,
    pub animals: usize,
    pub benchmark: Option<f32>,
    pub headless: bool,
    pub frames: u32,
    pub screenshot: Option<String>,
    pub camera: Option<(f32, f32, f32)>,
    pub start: Option<IVec2>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            seed: 1,
            size_chunks: 128,
            view_distance: 400.0,
            start_hour: 10.0,
            npcs: 24,
            animals: 40,
            benchmark: None,
            headless: false,
            frames: 90,
            screenshot: None,
            camera: None,
            start: None,
        }
    }
}

struct Npc {
    character: Character,
    name: String,
    home: IVec2,
    /// Seconds until the next stroll.
    wait: f32,
}

/// How an animal reacts to the player.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Temper {
    /// Farm animals: take no notice.
    Placid,
    /// Deer: bolt when the player comes close.
    Skittish,
    /// Wolves: roam widely and fear nothing.
    Bold,
}

/// One kind of animal: a body shared by every animal of that kind, and
/// how it behaves.
struct Species {
    mesh: SkinnedMeshId,
    rig: Arc<Rig>,
    gait: Gait,
    height: f32,
    pick_radius: f32,
    walk_speed: f32,
    run_speed: f32,
    temper: Temper,
    /// How far from home it strolls, in tiles.
    range: i32,
    /// How often it lowers its head to graze instead of strolling.
    grazes: f32,
}

struct Animal {
    character: Character,
    species: usize,
    /// The middle of the patch it wanders around.
    home: IVec2,
    /// Seconds until it next does something.
    wait: f32,
}

/// Indices into the species list built by [`Sandbox::species`].
mod kind {
    pub const SHEEP: usize = 0;
    pub const WHITE_SHEEP: usize = 1;
    pub const COW: usize = 2;
    pub const BROWN_COW: usize = 3;
    pub const PIG: usize = 4;
    pub const DOE: usize = 5;
    pub const STAG: usize = 6;
    pub const WOLF: usize = 7;
}

struct Benchmark {
    seconds: f32,
    started: std::time::Instant,
    frame_times: Vec<f32>,
    last: std::time::Instant,
}

pub struct Sandbox {
    opts: Options,
    gen: Arc<WorldGen>,
    terrain: Terrain,
    player: Character,
    npcs: Vec<Npc>,
    species: Vec<Species>,
    animals: Vec<Animal>,
    camera: OrbitCamera,
    hud: Hud,
    rng: Rng,
    /// Time of day in hours.
    clock: f32,
    clock_paused: bool,
    clock_fast: bool,
    /// Where the last click landed, and how long ago.
    marker: Option<(IVec2, f32)>,
    /// The villager being greeted, and for how much longer.
    greeting: Option<(usize, f32)>,
    show_help: bool,
    show_debug: bool,
    show_map: bool,
    show_minimap: bool,
    autopilot: bool,
    benchmark: Option<Benchmark>,
    screenshots: u32,
}

const NAME_STARTS: [&str; 12] = ["Al", "Bro", "Ced", "Dun", "El", "Fa", "Gar", "Hil", "Is", "Jor", "Kel", "Mor"];
const NAME_ENDS: [&str; 10] = ["ric", "da", "wyn", "stan", "la", "gar", "beth", "ton", "mira", "do"];

impl Sandbox {
    pub fn new(engine: &mut Engine, opts: Options) -> Self {
        let start = std::time::Instant::now();
        let config = WorldConfig::new(opts.seed, opts.size_chunks);
        let gen = Arc::new(WorldGen::new(config));
        log::info!(
            "world: seed {}, {}x{} tiles, surveyed in {:.0?}",
            opts.seed,
            gen.config().width_tiles(),
            gen.config().depth_tiles(),
            start.elapsed()
        );

        let mut terrain = Terrain::new(
            gen.clone(),
            TerrainConfig {
                view_distance: opts.view_distance,
                ..Default::default()
            },
        );
        let spawn = opts.start.unwrap_or_else(|| gen.find_spawn());
        let spawn_pos = vec3(spawn.x as f32 + 0.5, 0.0, spawn.y as f32 + 0.5);
        // Load the surroundings before the first frame so the player never
        // sees an empty world; anything still missing streams in afterwards.
        let start = std::time::Instant::now();
        let settled = terrain.load_blocking(&mut engine.renderer, spawn_pos, Duration::from_secs(if opts.headless { 120 } else { 4 }));
        log::info!(
            "terrain: {} chunks in {:.0?}{}",
            terrain.stats().loaded,
            start.elapsed(),
            if settled { "" } else { " (still streaming)" }
        );
        let spawn = terrain.nearest_walkable(spawn, 32).unwrap_or(spawn);

        let mut rng = Rng::new(opts.seed ^ 0x5a17_d00d);
        let style = HumanoidStyle {
            shirt: hex(0x2f6fd0),
            trousers: hex(0x4a3b2a),
            hair: Hair::Short,
            cape: Some(hex(0xb02a2a)),
            ..Default::default()
        };
        let player = Self::spawn_character(engine, &terrain, &style, spawn);

        let mut npcs = Vec::new();
        let mut attempts = 0;
        while npcs.len() < opts.npcs && attempts < opts.npcs * 40 {
            attempts += 1;
            let tile = spawn + ivec2(rng.int(-60, 60), rng.int(-60, 60));
            if !terrain.is_walkable(tile.x, tile.y) || (tile - spawn).abs().max_element() < 4 {
                continue;
            }
            let style = HumanoidStyle::random(&mut rng);
            let mut character = Self::spawn_character(engine, &terrain, &style, tile);
            character.mover.yaw = rng.range(0.0, std::f32::consts::TAU);
            character.mover.walk_speed = rng.range(1.5, 2.0);
            npcs.push(Npc {
                character,
                name: format!("{}{}", rng.pick(&NAME_STARTS), rng.pick(&NAME_ENDS)),
                home: tile,
                wait: rng.range(0.5, 8.0),
            });
        }

        let species = Self::species(engine);
        let animals = Self::spawn_animals(&species, &terrain, &gen, spawn, opts.animals, opts.seed);
        log::info!("population: {} villagers, {} animals", npcs.len(), animals.len());

        let mut camera = OrbitCamera::new(player.mover.position);
        camera.far = 6000.0;
        camera.max_distance = 90.0;
        let (yaw, pitch, distance) = opts.camera.unwrap_or((0.6, 0.5, 14.0));
        camera.set_orbit(yaw, pitch, distance);
        camera.snap_to(player.mover.position);

        let hud = Hud::new(&mut engine.renderer, &gen);
        let benchmark = opts.benchmark.map(|seconds| Benchmark {
            seconds,
            started: std::time::Instant::now(),
            frame_times: Vec::new(),
            last: std::time::Instant::now(),
        });

        Sandbox {
            clock: opts.start_hour,
            autopilot: opts.benchmark.is_some() || opts.headless,
            benchmark,
            opts,
            gen,
            terrain,
            player,
            npcs,
            species,
            animals,
            camera,
            hud,
            rng,
            clock_paused: false,
            clock_fast: false,
            marker: None,
            greeting: None,
            show_help: false,
            show_debug: false,
            show_map: false,
            show_minimap: true,
            screenshots: 0,
        }
    }

    fn spawn_character(engine: &mut Engine, terrain: &Terrain, style: &HumanoidStyle, tile: IVec2) -> Character {
        let mesh = engine
            .renderer
            .create_skinned_mesh(&build_humanoid(style))
            .expect("humanoid meshes are never empty");
        let rig = Arc::new(humanoid_rig(style.height));
        Character::new(mesh, rig, style.height, tile, terrain)
    }

    /// Builds one body for each kind of animal, in the order of [`kind`].
    fn species(engine: &mut Engine) -> Vec<Species> {
        let sheep = QuadrupedStyle::sheep();
        let cow = QuadrupedStyle::cow();
        let table = [
            (sheep, Temper::Placid, 1.0, 3.6, 6, 0.6),
            (
                QuadrupedStyle {
                    face: hex(0xe4dccb),
                    nose: hex(0xcfa69c),
                    legs: hex(0xe4dccb),
                    ..sheep
                },
                Temper::Placid,
                1.0,
                3.6,
                6,
                0.6,
            ),
            (cow, Temper::Placid, 0.9, 3.2, 7, 0.65),
            (
                QuadrupedStyle {
                    coat: hex(0x8a5a36),
                    belly: hex(0x7a4e2e),
                    face: hex(0x8a5a36),
                    legs: hex(0x7a4e2e),
                    patches: Some(hex(0xe9e2d2)),
                    ..cow
                },
                Temper::Placid,
                0.9,
                3.2,
                7,
                0.65,
            ),
            (QuadrupedStyle::pig(), Temper::Placid, 1.1, 3.4, 5, 0.5),
            (QuadrupedStyle::doe(), Temper::Skittish, 1.3, 6.2, 12, 0.5),
            (QuadrupedStyle::deer(), Temper::Skittish, 1.3, 6.2, 12, 0.45),
            (QuadrupedStyle::wolf(), Temper::Bold, 1.7, 5.6, 22, 0.12),
        ];
        table
            .into_iter()
            .map(|(style, temper, walk_speed, run_speed, range, grazes)| Species {
                mesh: engine
                    .renderer
                    .create_skinned_mesh(&build_quadruped(&style))
                    .expect("animal meshes are never empty"),
                rig: Arc::new(quadruped_rig(&style)),
                gait: quadruped_gait(&style),
                height: style.standing_height(),
                pick_radius: style.length * 0.4,
                walk_speed,
                run_speed,
                temper,
                range,
                grazes,
            })
            .collect()
    }

    /// Scatters herds of farm animals around the nearby settlements and
    /// deer and wolves through the country beyond.
    fn spawn_animals(species: &[Species], terrain: &Terrain, gen: &WorldGen, spawn: IVec2, count: usize, seed: u64) -> Vec<Animal> {
        // Its own random stream, so the villagers do not depend on it.
        let mut rng = Rng::new(seed ^ 0xbea5_7135);
        let villages: Vec<(IVec2, f32)> = gen
            .overview()
            .settlements()
            .iter()
            .filter(|s| (s.center - spawn).abs().max_element() < 160)
            .map(|s| (s.center, s.radius))
            .collect();
        // Open, walkable ground outside any settlement and off the roads.
        let pasture = |t: IVec2| {
            terrain.is_walkable(t.x, t.y)
                && terrain
                    .tile(t.x, t.y)
                    .is_some_and(|tile| !tile.has(flags::SETTLEMENT | flags::ROAD))
        };

        let mut animals = Vec::new();
        let mut attempts = 0;
        while animals.len() < count && attempts < count * 30 + 30 {
            attempts += 1;
            // Farm herds keep to the fields around a village; wild ones to
            // the country further out.
            let farm = !villages.is_empty() && rng.chance(0.6);
            let (center, herd): (IVec2, Vec<usize>) = if farm {
                let (village, radius) = *rng.pick(&villages);
                let angle = rng.range(0.0, std::f32::consts::TAU);
                let out = radius + rng.range(7.0, 26.0);
                let center = village + ivec2((angle.cos() * out) as i32, (angle.sin() * out) as i32);
                let roll = rng.f32();
                let size = rng.int(3, 6) as usize;
                let herd = if roll < 0.45 {
                    (0..size).map(|_| if rng.chance(0.7) { kind::SHEEP } else { kind::WHITE_SHEEP }).collect()
                } else if roll < 0.8 {
                    (0..size.min(4)).map(|_| if rng.chance(0.6) { kind::COW } else { kind::BROWN_COW }).collect()
                } else {
                    vec![kind::PIG; size.min(4)]
                };
                (center, herd)
            } else {
                let center = spawn + ivec2(rng.int(-110, 110), rng.int(-110, 110));
                if (center - spawn).abs().max_element() < 28 {
                    continue;
                }
                let herd = if rng.chance(0.72) {
                    let mut herd = vec![kind::DOE; rng.int(2, 4) as usize];
                    if rng.chance(0.7) {
                        herd.push(kind::STAG);
                    }
                    herd
                } else {
                    vec![kind::WOLF; rng.int(1, 2) as usize]
                };
                (center, herd)
            };
            if !pasture(center) {
                continue;
            }
            log::debug!("herd of {} around tile {},{}", herd.len(), center.x, center.y);
            for species_index in herd {
                if animals.len() >= count {
                    break;
                }
                // A few tries to find each member a free spot near the centre.
                let spot = (0..8)
                    .map(|_| center + ivec2(rng.int(-4, 4), rng.int(-4, 4)))
                    .find(|t| pasture(*t) && !animals.iter().any(|a: &Animal| a.character.mover.tile() == *t));
                let Some(tile) = spot else { continue };
                let s = &species[species_index];
                let mut character = Character::new(s.mesh, s.rig.clone(), s.height, tile, terrain).with_gait(s.gait);
                character.pick_radius = s.pick_radius;
                character.mover.yaw = rng.range(0.0, std::f32::consts::TAU);
                character.mover.walk_speed = s.walk_speed * rng.range(0.9, 1.1);
                character.mover.run_speed = s.run_speed * rng.range(0.92, 1.08);
                // Slightly lighter or darker coats tell a herd's members apart.
                let shade = rng.range(0.86, 1.06);
                character.tint = [shade, shade, shade, 1.0];
                animals.push(Animal {
                    character,
                    species: species_index,
                    home: center,
                    wait: rng.range(0.5, 9.0),
                });
            }
        }
        animals
    }

    fn ui_scale(engine: &Engine) -> f32 {
        engine.scale_factor().round().max(1.0)
    }

    /// One line describing where the player is, for logs and the HUD.
    pub fn status_line(&self, engine: &Engine) -> String {
        let t = self.player.mover.tile();
        let biome = self.terrain.tile(t.x, t.y).map_or("?", |t| t.biome.name());
        let s = self.terrain.stats();
        format!(
            "tile {},{}  {}  {:02}:{:02}  chunks {} (+{} pending)  {:.0} fps",
            t.x,
            t.y,
            biome,
            self.clock as u32 % 24,
            (self.clock.fract() * 60.0) as u32,
            s.loaded,
            s.in_flight + s.waiting_upload + s.missing,
            engine.time.fps
        )
    }

    /// Prints timing statistics gathered while benchmarking.
    pub fn print_report(&self, engine: &Engine) {
        let Some(b) = &self.benchmark else { return };
        if b.frame_times.is_empty() {
            return;
        }
        let mut times = b.frame_times.clone();
        times.sort_by(|a, b| a.total_cmp(b));
        let total: f32 = times.iter().sum();
        let avg = total / times.len() as f32;
        let pct = |p: f32| times[((times.len() - 1) as f32 * p) as usize];
        let terrain = self.terrain.stats();
        let render = engine.renderer.stats();
        println!("--- Xenon benchmark ---");
        println!("adapter      : {}", engine.renderer.gpu().adapter_summary());
        println!("resolution   : {}x{}", engine.renderer.size().0, engine.renderer.size().1);
        println!("frames       : {} in {:.1}s", times.len(), total);
        println!("average      : {:.2} ms ({:.0} fps)", avg * 1000.0, 1.0 / avg);
        println!("median       : {:.2} ms", pct(0.5) * 1000.0);
        println!("99th pct     : {:.2} ms", pct(0.99) * 1000.0);
        println!("worst        : {:.2} ms", pct(1.0) * 1000.0);
        println!(
            "terrain      : {} chunks loaded, {} generated, {:.2} ms per chunk (worker time)",
            terrain.loaded, terrain.generated, terrain.avg_chunk_ms
        );
        println!(
            "last frame   : {} draw calls, {} triangles, {:.1} MB of meshes",
            render.draw_calls,
            render.triangles,
            render.mesh_bytes as f64 / 1e6
        );
    }

    fn walk_player_to(&mut self, goal: IVec2, run: bool) {
        let goal = self.terrain.nearest_walkable(goal, 3).unwrap_or(goal);
        let opts = PathOptions {
            max_range: 160,
            max_expansions: 120_000,
            ..Default::default()
        };
        if self.player.mover.walk_to(&self.terrain, goal, &opts) {
            self.player.mover.running = run;
            self.marker = self.player.mover.destination().map(|d| (d, 0.0));
        }
    }

    fn handle_input(&mut self, engine: &mut Engine, dt: f32) {
        let input = &engine.input;
        let screen = engine.screen_size();
        let scale = Self::ui_scale(engine);

        if input.key_pressed(KeyCode::Escape) {
            if self.show_map {
                self.show_map = false;
            } else {
                engine.quit();
                return;
            }
        }
        if input.key_pressed(KeyCode::F1) || input.key_pressed(KeyCode::KeyH) {
            self.show_help = !self.show_help;
        }
        if input.key_pressed(KeyCode::F3) {
            self.show_debug = !self.show_debug;
        }
        if input.key_pressed(KeyCode::KeyM) {
            self.show_map = !self.show_map;
        }
        if input.key_pressed(KeyCode::KeyN) {
            self.show_minimap = !self.show_minimap;
        }
        if input.key_pressed(KeyCode::KeyP) {
            self.clock_paused = !self.clock_paused;
        }
        if input.key_pressed(KeyCode::KeyT) {
            self.clock_fast = !self.clock_fast;
        }
        if input.key_pressed(KeyCode::BracketLeft) {
            self.clock = (self.clock - 1.0).rem_euclid(24.0);
        }
        if input.key_pressed(KeyCode::BracketRight) {
            self.clock = (self.clock + 1.0).rem_euclid(24.0);
        }
        if input.key_pressed(KeyCode::KeyR) {
            self.player.mover.running = !self.player.mover.running;
        }
        if input.key_pressed(KeyCode::Space) && !self.player.mover.is_moving() {
            self.player.emote(clip::WAVE);
        }
        let wants_screenshot = input.key_pressed(KeyCode::F12);

        // Camera.
        if input.dragging(MouseButton::Right) || input.dragging(MouseButton::Middle) {
            let d = input.mouse_delta();
            self.camera.rotate(d.x * 0.006, d.y * 0.005);
        }
        self.camera.rotate(
            input.axis(KeyCode::ArrowLeft, KeyCode::ArrowRight) * 2.2 * dt,
            input.axis(KeyCode::ArrowDown, KeyCode::ArrowUp) * 1.3 * dt,
        );
        let zoom = input.scroll() + input.axis(KeyCode::PageDown, KeyCode::PageUp) * 6.0 * dt;
        if zoom != 0.0 {
            self.camera.zoom(0.88f32.powf(zoom));
        }

        // Click to move (or to greet a villager).
        let click = input.clicked(MouseButton::Left).then(|| input.mouse_position());
        let run = input.shift() || self.player.mover.running;
        let move_axes = vec2(
            input.axis(KeyCode::KeyA, KeyCode::KeyD),
            input.axis(KeyCode::KeyS, KeyCode::KeyW),
        );
        if let Some(mouse) = click {
            self.autopilot = false;
            if self.show_map {
                self.show_map = false;
            } else if let Some(tile) = self
                .show_minimap
                .then(|| self.hud.minimap_tile_at(screen, scale, mouse))
                .flatten()
            {
                self.walk_player_to(tile, run);
            } else {
                let ray = self.camera.camera(engine.renderer.aspect()).screen_ray(mouse, screen);
                let ground = self.terrain.raycast(&ray, 900.0);
                let villager = self
                    .npcs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, n)| n.character.pick(&ray).map(|d| (i, d)))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                match (villager, ground) {
                    (Some((i, d)), g) if g.is_none_or(|g| d < g.distance) => {
                        let npc = &mut self.npcs[i];
                        // The villager finishes the step under way, then
                        // turns and waves (see `update_npcs`).
                        npc.character.mover.stop();
                        npc.character.emote(clip::WAVE);
                        npc.wait = 4.0;
                        self.player.mover.face(npc.character.mover.position);
                        self.greeting = Some((i, 3.5));
                    }
                    (_, Some(hit)) => self.walk_player_to(hit.tile, run),
                    _ => {}
                }
            }
        }

        // Keyboard movement: queue one tile at a time in the direction held,
        // relative to the camera.
        if move_axes != Vec2::ZERO {
            self.autopilot = false;
            self.marker = None;
            if self.player.mover.remaining_steps() <= 1 {
                let dir = self.camera.ground_right() * move_axes.x + self.camera.ground_forward() * move_axes.y;
                let dir = dir / dir.abs().max_element().max(1e-6);
                let step = ivec2(dir.x.round() as i32, dir.y.round() as i32);
                let from = self.player.mover.final_tile();
                let terrain = &self.terrain;
                let walkable = |x: i32, z: i32| terrain.is_walkable(x, z);
                // Slide along obstacles by falling back to a single axis.
                let options = [step, ivec2(step.x, 0), ivec2(0, step.y)];
                if let Some(delta) = options
                    .into_iter()
                    .find(|d| *d != IVec2::ZERO && can_step(&walkable, from, *d))
                {
                    self.player.mover.queue_step(from + delta);
                }
            }
        }

        if wants_screenshot {
            self.screenshots += 1;
            engine.request_screenshot(format!("xenon-screenshot-{:03}.png", self.screenshots));
        }
    }

    /// Keeps the player on the move when nobody is at the controls.
    fn run_autopilot(&mut self) {
        if self.player.mover.is_moving() {
            return;
        }
        let benchmark = self.benchmark.is_some();
        let reach = if benchmark { 70 } else { 12 };
        for _ in 0..12 {
            let goal = self.player.mover.tile() + ivec2(self.rng.int(-reach, reach), self.rng.int(-reach, reach));
            if (goal - self.player.mover.tile()).abs().max_element() < reach / 2 {
                continue;
            }
            self.walk_player_to(goal, benchmark);
            if self.player.mover.is_moving() {
                break;
            }
        }
    }

    fn update_npcs(&mut self, dt: f32) {
        let terrain = &self.terrain;
        let player = self.player.mover.position;
        let greeted = self.greeting.map(|(i, _)| i);
        for (i, npc) in self.npcs.iter_mut().enumerate() {
            let c = &mut npc.character;
            // Villagers far outside the loaded world simply wait.
            let t = c.mover.tile();
            if terrain.tile(t.x, t.y).is_none() {
                continue;
            }
            if !c.mover.is_moving() {
                npc.wait -= dt;
                if npc.wait <= 0.0 {
                    npc.wait = self.rng.range(3.0, 14.0);
                    let goal = npc.home + ivec2(self.rng.int(-9, 9), self.rng.int(-9, 9));
                    let opts = PathOptions {
                        max_range: 24,
                        max_expansions: 2_000,
                        allow_partial: false,
                    };
                    c.mover.walk_to(terrain, goal, &opts);
                }
            }
            c.update(dt, terrain);
            // Whoever is being greeted turns to the player once stopped.
            if greeted == Some(i) && !c.mover.is_moving() {
                c.mover.turn_toward(player, dt);
            }
        }
    }

    fn update_animals(&mut self, dt: f32) {
        let terrain = &self.terrain;
        let player = self.player.mover.tile();
        for animal in &mut self.animals {
            let species = &self.species[animal.species];
            let c = &mut animal.character;
            let tile = c.mover.tile();
            // Animals outside the loaded world simply wait.
            if terrain.tile(tile.x, tile.y).is_none() {
                continue;
            }
            let from_player = (tile - player).as_vec2();
            let bolting = c.mover.is_moving() && c.mover.running;
            if species.temper == Temper::Skittish && from_player.length() < 7.5 && !bolting {
                // Run directly away, veering a little, and settle there.
                let away = from_player.try_normalize().unwrap_or(Vec2::X);
                let veer = vec2(-away.y, away.x) * self.rng.range(-6.0, 6.0);
                let goal = tile + (away * self.rng.range(11.0, 17.0) + veer).round().as_ivec2();
                let opts = PathOptions {
                    max_range: 30,
                    max_expansions: 1_500,
                    allow_partial: true,
                };
                c.mover.running = true;
                if c.mover.walk_to(terrain, goal, &opts) {
                    animal.home = c.mover.destination().unwrap_or(goal);
                    animal.wait = self.rng.range(2.0, 5.0);
                }
            } else if !c.mover.is_moving() {
                animal.wait -= dt;
                if animal.wait <= 0.0 && !c.is_emoting() {
                    if self.rng.chance(species.grazes) {
                        c.emote(creature::clip::GRAZE);
                        animal.wait = self.rng.range(1.0, 6.0);
                    } else {
                        let r = species.range;
                        let goal = animal.home + ivec2(self.rng.int(-r, r), self.rng.int(-r, r));
                        let opts = PathOptions {
                            max_range: r * 2 + 4,
                            max_expansions: 1_500,
                            allow_partial: false,
                        };
                        // Wolves lope now and then; everything else ambles.
                        c.mover.running = species.temper == Temper::Bold && self.rng.chance(0.25);
                        c.mover.walk_to(terrain, goal, &opts);
                        animal.wait = self.rng.range(2.0, 10.0);
                    }
                }
            }
            c.update(dt, terrain);
        }
    }

    fn draw_hud(&mut self, engine: &Engine, frame: &mut Frame) {
        let scale = Self::ui_scale(engine);
        let ui = &mut frame.ui;
        let screen = ui.screen;

        // Names above nearby villagers.
        let eye = frame.camera.position;
        for (i, npc) in self.npcs.iter().enumerate() {
            let head = npc.character.mover.position + Vec3::Y * (npc.character.height + 0.35);
            let dist = head.distance(eye);
            let greeted = self.greeting.is_some_and(|(g, _)| g == i);
            if dist > 45.0 && !greeted {
                continue;
            }
            if let Some(p) = frame.camera.world_to_screen(head, screen) {
                let label = if greeted {
                    format!("{}: Hello there!", npc.name)
                } else {
                    npc.name.clone()
                };
                let color = if greeted { hex(0xffff66) } else { hex(0xffe14a) };
                let size = Ui::measure_text(&label, scale);
                ui.text_shadowed((p.x - size.x * 0.5).round(), (p.y - size.y).round(), &label, scale, color);
            }
        }

        // The world map takes over the screen; the other overlays wait.
        let map_open = self.show_map;
        if self.show_minimap && !map_open {
            self.hud.draw_minimap(
                ui,
                scale,
                self.player.mover.position,
                self.player.mover.yaw,
                self.camera.yaw,
                self.npcs.iter().map(|n| n.character.mover.position),
                self.marker.map(|m| m.0),
            );
        }

        let mut lines = vec![self.status_line(engine)];
        if self.player.mover.running {
            lines.push("Running (R to walk)".into());
        }
        if self.show_debug && !map_open {
            let t = self.terrain.stats();
            let r = engine.renderer.stats();
            lines.push(format!("adapter: {}", engine.renderer.gpu().adapter_summary()));
            lines.push(format!(
                "frame: {:.2} ms  draws {}  tris {}",
                engine.time.delta * 1000.0,
                r.draw_calls,
                r.triangles
            ));
            lines.push(format!(
                "terrain: {} loaded, {} in flight, {} to upload, {} missing",
                t.loaded, t.in_flight, t.waiting_upload, t.missing
            ));
            lines.push(format!(
                "chunks made: {} at {:.2} ms each; far blocks {}; mesh memory {:.0} MB",
                t.generated,
                t.avg_chunk_ms,
                t.far_regions,
                r.mesh_bytes as f64 / 1e6
            ));
            lines.push(format!(
                "world: seed {} size {}x{} tiles  view {:.0}",
                self.opts.seed,
                self.gen.config().width_tiles(),
                self.gen.config().depth_tiles(),
                self.terrain.config().view_distance
            ));
        }
        let below_status = Hud::text_panel(ui, 10.0 * scale, 10.0 * scale, scale, &lines) + 8.0 * scale;

        if map_open {
            // Its own "Press M to close" is all the help needed.
        } else if self.show_help {
            let help: Vec<String> = [
                "Left click      walk to a tile (Shift: run)",
                "W A S D         walk relative to the camera",
                "R               toggle running",
                "Right drag      orbit camera (or arrow keys)",
                "Scroll          zoom (or Page Up / Page Down)",
                "Space           wave      click a villager to greet",
                "M / N           world map / minimap",
                "[ ]  T  P       change, fast-forward, pause time",
                "F3              debug statistics",
                "F12             screenshot",
                "Esc             quit",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            Hud::text_panel(ui, 10.0 * scale, below_status, scale, &help);
        } else {
            let hint = "F1 help";
            let w = Ui::measure_text(hint, scale).x;
            ui.text_shadowed(screen.x - w - 12.0 * scale, screen.y - 16.0 * scale, hint, scale, rgba(255, 255, 255, 190));
        }

        if self.show_map {
            let cfg = self.gen.config();
            let title = format!("World map - seed {}", cfg.seed);
            self.hud.draw_world_map(
                ui,
                scale,
                vec2(cfg.width_tiles() as f32, cfg.depth_tiles() as f32),
                self.player.mover.position,
                &title,
            );
        }
    }
}

impl Game for Sandbox {
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        if let Some(b) = &mut self.benchmark {
            let now = std::time::Instant::now();
            if engine.time.frame > 1 {
                b.frame_times.push((now - b.last).as_secs_f32());
            }
            b.last = now;
            if b.started.elapsed().as_secs_f32() >= b.seconds && !engine.is_headless() {
                self.print_report(engine);
                if let Some(path) = &self.opts.screenshot {
                    engine.request_screenshot(path);
                }
                engine.quit();
            }
        }

        self.handle_input(engine, dt);
        if self.autopilot {
            self.run_autopilot();
        }

        if !self.clock_paused {
            // A full day lasts twenty minutes, or forty seconds fast-forwarded.
            let hours_per_second = if self.clock_fast { 0.6 } else { 0.02 };
            self.clock = (self.clock + dt * hours_per_second).rem_euclid(24.0);
        }

        self.terrain.update(&mut engine.renderer, self.player.mover.position);
        self.player.update(dt, &self.terrain);
        self.update_npcs(dt);
        self.update_animals(dt);

        let sea = self.gen.config().sea_level;
        let terrain = &self.terrain;
        self.camera.update(dt, self.player.mover.position, |x, z| {
            terrain.height_at(x, z).unwrap_or(f32::NEG_INFINITY).max(sea)
        });

        if let Some((tile, age)) = &mut self.marker {
            *age += dt;
            if !self.player.mover.is_moving() && self.player.mover.tile() == *tile && *age > 0.3 {
                self.marker = None;
            }
        }
        if let Some((_, left)) = &mut self.greeting {
            *left -= dt;
            if *left <= 0.0 {
                self.greeting = None;
            }
        }
        self.hud
            .update_minimap(&mut engine.renderer, &self.terrain, self.player.mover.tile(), dt);
    }

    fn render(&mut self, engine: &mut Engine, frame: &mut Frame) {
        frame.camera = self.camera.camera(engine.renderer.aspect());
        frame.focus = self.player.mover.position;
        frame.reveal_radius = 0.16;

        let view = self.terrain.config().view_distance;
        let mut env = Environment::at_time(self.clock);
        env.sea_level = self.gen.config().sea_level;
        env.fog_start = view * 0.45;
        env.fog_end = view * 2.4;
        frame.env = env;

        self.terrain.collect(frame);

        let frustum = frame.camera.frustum();
        self.player.draw(frame);
        for npc in &mut self.npcs {
            let p = npc.character.mover.position;
            if frustum.intersects_sphere(p + Vec3::Y, 2.5) && p.distance(frame.camera.position) < 260.0 {
                npc.character.draw(frame);
            }
        }

        for animal in &mut self.animals {
            let p = animal.character.mover.position;
            if frustum.intersects_sphere(p + Vec3::Y, 3.0) && p.distance(frame.camera.position) < 260.0 {
                animal.character.draw(frame);
            }
        }

        // Destination marker: a pulsing ring on the ground.
        if let Some((tile, age)) = self.marker {
            let center = self.terrain.tile_center(tile) + Vec3::Y * 0.08;
            let pulse = 0.5 + 0.5 * (age * 6.0).sin();
            let grow = smoothstep(0.0, 0.18, age);
            let outer = lerp(0.2, 0.46, grow) + pulse * 0.04;
            frame.immediate.ring(center, outer - 0.1, outer, 20, Color::from_array([255, 226, 64, 235]));
            frame.immediate.disc(center, 0.09, 10, Color::from_array([255, 226, 64, 235]));
        }

        self.draw_hud(engine, frame);
    }

    fn shutdown(&mut self, engine: &mut Engine) {
        self.terrain.destroy(&mut engine.renderer);
        self.hud.destroy(&mut engine.renderer);
    }
}

/// These drive the whole sandbox through the headless runner with
/// synthetic input. They need a graphics adapter (a software one will do)
/// and skip themselves when there is none.
#[cfg(test)]
mod tests {
    use super::*;
    use xenon::app::{AppConfig, Headless};
    use xenon::render::Gpu;

    const DT: f32 = 1.0 / 30.0;

    fn start() -> Option<Headless<Sandbox>> {
        if let Err(e) = Gpu::headless() {
            if std::env::var_os("XENON_REQUIRE_GPU").is_some() {
                panic!("XENON_REQUIRE_GPU is set but no adapter is available: {e}");
            }
            eprintln!("SKIPPED: {e}");
            return None;
        }
        let config = AppConfig {
            width: 640,
            height: 360,
            ..Default::default()
        };
        let opts = Options {
            seed: 1,
            size_chunks: 64,
            view_distance: 128.0,
            npcs: 12,
            headless: true,
            ..Default::default()
        };
        let mut app = Headless::new(&config, |engine| Sandbox::new(engine, opts)).expect("start-up");
        eprintln!("using {}", app.engine.renderer.gpu().adapter_summary());
        app.game.autopilot = false;
        app.update(DT);
        Some(app)
    }

    /// Screen position of the middle of a tile.
    fn tile_on_screen(app: &Headless<Sandbox>, tile: IVec2) -> Option<Vec2> {
        let g = &app.game;
        let camera = g.camera.camera(app.engine.renderer.aspect());
        let screen = app.engine.screen_size();
        let p = camera.world_to_screen(g.terrain.tile_center(tile), screen)?;
        (p.x > 8.0 && p.y > 40.0 && p.x < screen.x - 8.0 && p.y < screen.y - 8.0).then_some(p)
    }

    #[test]
    fn the_player_starts_in_a_village_on_walkable_ground() {
        let Some(app) = start() else { return };
        let g = &app.game;
        let tile = g.player.mover.tile();
        assert!(g.terrain.is_walkable(tile.x, tile.y));
        let village = &g.gen.overview().settlements()[0];
        assert!((tile - village.center).abs().max_element() < 12, "spawned at {tile}, village at {}", village.center);
        assert_eq!(g.npcs.len(), 12);
        assert!(g.status_line(&app.engine).contains("tile"));
    }

    #[test]
    fn clicking_the_ground_walks_the_player_there() {
        let Some(mut app) = start() else { return };
        let from = app.game.player.mover.tile();
        // Find a reachable tile a few steps away that is on screen and whose
        // click really lands on it (nothing in front of it).
        let opts = PathOptions::default();
        let mut choice = None;
        'search: for r in 3..9i32 {
            for (dx, dz) in [(r, 0), (0, r), (-r, 0), (0, -r), (r, r), (-r, r), (r, -r), (-r, -r)] {
                let tile = from + ivec2(dx, dz);
                let g = &app.game;
                let reachable = g.terrain.is_walkable(tile.x, tile.y)
                    && g.terrain.find_path(from, tile, &opts).is_some_and(|p| p.reaches_goal);
                let Some(p) = tile_on_screen(&app, tile).filter(|_| reachable) else { continue };
                if Hud::minimap_rect(app.engine.screen_size(), 1.0).contains(p) {
                    continue;
                }
                let camera = g.camera.camera(app.engine.renderer.aspect());
                let ray = camera.screen_ray(p, app.engine.screen_size());
                let lands = g.terrain.raycast(&ray, 900.0).is_some_and(|h| h.tile == tile);
                let npc_in_the_way = g.npcs.iter().any(|n| n.character.pick(&ray).is_some());
                if lands && !npc_in_the_way {
                    choice = Some((tile, p));
                    break 'search;
                }
            }
        }
        let (tile, pixel) = choice.expect("some nearby tile can be clicked");

        app.engine.input.inject_click(MouseButton::Left, pixel);
        app.update(DT);
        assert_eq!(app.game.player.mover.destination(), Some(tile), "the click should set the destination");
        assert_eq!(app.game.marker.map(|m| m.0), Some(tile), "and show a marker there");
        app.run(4, DT);
        assert_eq!(app.game.player.animator.current(), clip::WALK);

        app.run(30 * 12, DT);
        assert_eq!(app.game.player.mover.tile(), tile, "the player should have arrived");
        assert!(!app.game.player.mover.is_moving());
        assert!(app.game.marker.is_none(), "the marker clears on arrival");
    }

    #[test]
    fn keyboard_walks_and_stops() {
        let Some(mut app) = start() else { return };
        let from = app.game.player.mover.position;
        // Try each direction until one is not blocked by a house.
        let mut moved = 0.0;
        for key in [KeyCode::KeyW, KeyCode::KeyD, KeyCode::KeyS, KeyCode::KeyA] {
            app.engine.input.inject_key(key, true);
            app.run(45, DT);
            app.engine.input.inject_key(key, false);
            moved = app.game.player.mover.position.distance(from);
            if moved > 1.5 {
                break;
            }
        }
        assert!(moved > 1.5, "holding a movement key moved the player only {moved} tiles");
        // Letting go stops within a couple of tiles.
        app.run(60, DT);
        assert!(!app.game.player.mover.is_moving());
        let rest = app.game.player.mover.position;
        app.run(30, DT);
        assert_eq!(app.game.player.mover.position, rest);
        assert_eq!(app.game.player.animator.current(), clip::IDLE);
    }

    #[test]
    fn minimap_clicks_set_a_destination() {
        let Some(mut app) = start() else { return };
        let screen = app.engine.screen_size();
        let rect = Hud::minimap_rect(screen, 1.0);
        let from = app.game.player.mover.tile();
        // Probe points around the middle of the minimap until one is
        // somewhere the player can go.
        let mut walked = false;
        for (dx, dz) in [(10.0, 6.0), (-12.0, 8.0), (8.0, -14.0), (-10.0, -10.0), (16.0, 0.0), (0.0, 16.0)] {
            let p = vec2(rect.x + rect.w * 0.5 + dx, rect.y + rect.h * 0.5 + dz);
            app.engine.input.inject_click(MouseButton::Left, p);
            app.update(DT);
            if let Some(dest) = app.game.player.mover.destination() {
                assert_ne!(dest, from);
                // Minimap texels are two pixels: the destination lies in
                // the direction clicked.
                let want = vec2(dx, dz) / 2.0;
                let got = (dest - from).as_vec2();
                assert!(got.distance(want) < 6.0, "clicked {want} tiles away, heading {got}");
                walked = true;
                break;
            }
        }
        assert!(walked, "no minimap click produced a route");
    }

    #[test]
    fn overlays_toggle_and_escape_closes_the_map_before_quitting() {
        let Some(mut app) = start() else { return };
        let press = |app: &mut Headless<Sandbox>, key| {
            app.engine.input.inject_key(key, true);
            app.update(DT);
            app.engine.input.inject_key(key, false);
            app.update(DT);
        };
        press(&mut app, KeyCode::KeyM);
        press(&mut app, KeyCode::F1);
        press(&mut app, KeyCode::F3);
        assert!(app.game.show_map && app.game.show_help && app.game.show_debug);
        // Everything on at once still renders.
        let pixels = app.render();
        assert_eq!(pixels.len(), 640 * 360 * 4);

        press(&mut app, KeyCode::Escape);
        assert!(!app.game.show_map, "the first Escape closes the map");
        assert!(!app.engine.quit_requested());
        press(&mut app, KeyCode::Escape);
        assert!(app.engine.quit_requested(), "the second Escape quits");
    }

    #[test]
    fn the_clock_runs_and_can_be_changed() {
        let Some(mut app) = start() else { return };
        let before = app.game.clock;
        app.run(30, DT);
        assert!(app.game.clock > before, "time passes");
        app.engine.input.inject_key(KeyCode::BracketRight, true);
        app.update(DT);
        assert!((app.game.clock - before - 1.0).abs() < 0.1, "] adds an hour");
        app.engine.input.inject_key(KeyCode::KeyP, true);
        app.update(DT);
        let paused = app.game.clock;
        app.run(30, DT);
        assert_eq!(app.game.clock, paused, "P pauses the clock");
        // Night renders too.
        app.game.clock = 1.0;
        let night = app.render();
        app.game.clock = 13.0;
        let day = app.render();
        let brightness = |px: &[u8]| px.chunks_exact(4).map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum::<u64>();
        assert!(brightness(&day) > brightness(&night) * 2, "noon should be much brighter than 1am");
    }

    #[test]
    fn herds_graze_and_wander_and_deer_bolt_from_the_player() {
        let Some(mut app) = start() else { return };
        assert!(app.game.animals.len() >= 10, "only {} animals found a place", app.game.animals.len());
        for a in &app.game.animals {
            let t = a.character.mover.tile();
            assert!(app.game.terrain.is_walkable(t.x, t.y), "an animal was put on unwalkable tile {t}");
        }

        // Left alone for a while, some stroll and some graze.
        let starts: Vec<IVec2> = app.game.animals.iter().map(|a| a.character.mover.tile()).collect();
        let mut grazed = vec![false; starts.len()];
        for _ in 0..30 * 40 {
            app.update(DT);
            for (a, g) in app.game.animals.iter().zip(&mut grazed) {
                *g |= a.character.animator.current() == creature::clip::GRAZE;
            }
        }
        let moved = app.game.animals.iter().zip(&starts).filter(|(a, s)| a.character.mover.tile() != **s).count();
        let grazing = grazed.iter().filter(|g| **g).count();
        assert!(moved >= 3, "only {moved} of {} animals went anywhere in 40 seconds", starts.len());
        assert!(grazing >= 3, "only {grazing} of {} animals grazed in 40 seconds", starts.len());
        for a in &app.game.animals {
            let reach = app.game.species[a.species].range + 6;
            let t = a.character.mover.tile();
            assert!((t - a.home).abs().max_element() <= reach, "an animal strayed to {t}, home {}", a.home);
            assert!(app.game.terrain.is_walkable(t.x, t.y));
        }

        // Put a doe a few steps from the player: she runs for it.
        let me = app.game.player.mover.tile();
        let spot = (2..6)
            .flat_map(|r| [ivec2(r, 0), ivec2(0, r), ivec2(-r, 0), ivec2(0, -r), ivec2(r, r), ivec2(-r, -r)])
            .map(|d| me + d)
            .find(|t| app.game.terrain.is_walkable(t.x, t.y))
            .expect("somewhere near the player to stand a deer");
        let doe = {
            let s = &app.game.species[kind::DOE];
            let mut character = Character::new(s.mesh, s.rig.clone(), s.height, spot, &app.game.terrain).with_gait(s.gait);
            character.mover.walk_speed = s.walk_speed;
            character.mover.run_speed = s.run_speed;
            Animal {
                character,
                species: kind::DOE,
                home: spot,
                wait: 30.0,
            }
        };
        app.game.animals.push(doe);
        let before = (spot - me).as_vec2().length();
        app.update(DT);
        let doe = app.game.animals.last().unwrap();
        assert!(doe.character.mover.is_moving() && doe.character.mover.running, "the doe should bolt at once");
        app.run(20, DT);
        assert_eq!(app.game.animals.last().unwrap().character.animator.current(), clip::RUN);
        app.run(30 * 4, DT);
        let doe = app.game.animals.last().unwrap();
        let after = (doe.character.mover.tile() - app.game.player.mover.tile()).as_vec2().length();
        assert!(after > before + 5.0, "the doe only went from {before} to {after} tiles away");
    }

    #[test]
    fn villagers_wander_and_can_be_greeted() {
        let Some(mut app) = start() else { return };
        let starts: Vec<IVec2> = app.game.npcs.iter().map(|n| n.character.mover.tile()).collect();
        app.run(30 * 25, DT);
        let moved = app
            .game
            .npcs
            .iter()
            .zip(&starts)
            .filter(|(n, s)| n.character.mover.tile() != **s)
            .count();
        assert!(moved >= 3, "only {moved} of {} villagers went anywhere in 25 seconds", starts.len());
        for n in &app.game.npcs {
            let t = n.character.mover.tile();
            assert!((t - n.home).abs().max_element() <= 12, "{} strayed from home", n.name);
        }

        // Click the first villager that is on screen and unobstructed.
        let screen = app.engine.screen_size();
        let camera = app.game.camera.camera(app.engine.renderer.aspect());
        let target = app.game.npcs.iter().enumerate().find_map(|(i, n)| {
            let chest = n.character.mover.position + Vec3::Y * 1.0;
            let p = camera.world_to_screen(chest, screen)?;
            let visible = p.x > 10.0 && p.y > 40.0 && p.x < screen.x - 10.0 && p.y < screen.y - 10.0;
            let ray = camera.screen_ray(p, screen);
            let d = n.character.pick(&ray)?;
            let clear = app.game.terrain.raycast(&ray, 900.0).is_none_or(|h| h.distance > d);
            let first = !app.game.npcs.iter().enumerate().any(|(j, o)| j != i && o.character.pick(&ray).is_some_and(|od| od < d));
            (visible && clear && first && !Hud::minimap_rect(screen, 1.0).contains(p)).then_some((i, p))
        });
        let Some((i, p)) = target else {
            eprintln!("no villager in view to greet; skipping that part");
            return;
        };
        app.engine.input.inject_click(MouseButton::Left, p);
        app.update(DT);
        assert_eq!(app.game.greeting.map(|g| g.0), Some(i));
        assert!(app.game.npcs[i].character.is_emoting());
        // A villager caught mid-stride finishes the step, then turns to the
        // player and waves.
        app.run(30, DT);
        let npc = &app.game.npcs[i].character;
        assert!(!npc.mover.is_moving());
        assert_eq!(npc.animator.current(), clip::WAVE);
        let to_player = (app.game.player.mover.position - npc.mover.position).xz().normalize_or_zero();
        let facing = vec2(npc.mover.yaw.sin(), npc.mover.yaw.cos());
        assert!(facing.dot(to_player) > 0.9, "the villager should face the player");
        app.run(30 * 5, DT);
        assert!(app.game.greeting.is_none(), "the greeting fades");
        assert!(!app.game.npcs[i].character.is_emoting());
    }
}
