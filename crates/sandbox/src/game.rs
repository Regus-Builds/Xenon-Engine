//! The sandbox game: a player character, wandering villagers and a world
//! to walk around in.

use crate::hud::Hud;
use std::sync::Arc;
use std::time::Duration;
use xenon::actor::Character;
use xenon::app::{Engine, Game};
use xenon::camera::OrbitCamera;
use xenon::character::{build_humanoid, clip, humanoid_rig, Hair, HumanoidStyle};
use xenon::color::{hex, rgba, Color};
use xenon::input::{KeyCode, MouseButton};
use xenon::math::*;
use xenon::render::{Environment, Frame, Ui};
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
                        let me = self.player.mover.position;
                        let npc = &mut self.npcs[i];
                        npc.character.mover.stop();
                        npc.character.mover.face(me);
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
        for npc in &mut self.npcs {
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

        if self.show_minimap {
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
        if self.show_debug {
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
        Hud::text_panel(ui, 10.0 * scale, 10.0 * scale, scale, &lines);

        if self.show_help {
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
            Hud::text_panel(ui, 10.0 * scale, 60.0 * scale, scale, &help);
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
