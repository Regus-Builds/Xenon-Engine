//! The smallest useful Xenon game: a world, a character you can walk
//! around with the mouse, and a third-person camera.
//!
//! ```text
//! cargo run --release -p xenon --example minimal
//! ```
//!
//! Left click walks, right-drag turns the camera, the wheel zooms.

use std::sync::Arc;
use std::time::Duration;
use xenon::actor::Character;
use xenon::app::{run, AppConfig, Engine, Game};
use xenon::camera::OrbitCamera;
use xenon::character::{build_humanoid, humanoid_rig, HumanoidStyle};
use xenon::input::{KeyCode, MouseButton};
use xenon::math::*;
use xenon::render::{Environment, Frame};
use xenon::world::nav::PathOptions;
use xenon::world::{Terrain, TerrainConfig, WorldConfig, WorldGen};

struct Minimal {
    terrain: Terrain,
    player: Character,
    camera: OrbitCamera,
}

impl Minimal {
    fn new(engine: &mut Engine) -> Self {
        // A 1,024 x 1,024 tile island; the seed decides its shape.
        let gen = Arc::new(WorldGen::new(WorldConfig::small(42)));
        let spawn = gen.find_spawn();
        let mut terrain = Terrain::new(gen, TerrainConfig::default());
        // Load the area around the spawn point before the first frame.
        let focus = vec3(spawn.x as f32, 0.0, spawn.y as f32);
        terrain.load_blocking(&mut engine.renderer, focus, Duration::from_secs(5));
        let spawn = terrain.nearest_walkable(spawn, 32).unwrap_or(spawn);

        // Characters are generated from a description - no model files.
        let style = HumanoidStyle::default();
        let mesh = engine
            .renderer
            .create_skinned_mesh(&build_humanoid(&style))
            .expect("the humanoid mesh is never empty");
        let rig = Arc::new(humanoid_rig(style.height));
        let player = Character::new(mesh, rig, style.height, spawn, &terrain);

        let mut camera = OrbitCamera::new(player.mover.position);
        camera.snap_to(player.mover.position);
        Minimal { terrain, player, camera }
    }
}

impl Game for Minimal {
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        let input = &engine.input;
        if input.key_pressed(KeyCode::Escape) {
            engine.quit();
            return;
        }
        if input.dragging(MouseButton::Right) {
            let d = input.mouse_delta();
            self.camera.rotate(d.x * 0.006, d.y * 0.005);
        }
        if input.scroll() != 0.0 {
            self.camera.zoom(0.88f32.powf(input.scroll()));
        }
        if input.clicked(MouseButton::Left) {
            // Screen position -> ray -> tile under the cursor -> path.
            let view = self.camera.camera(engine.renderer.aspect());
            let ray = view.screen_ray(input.mouse_position(), engine.screen_size());
            if let Some(hit) = self.terrain.raycast(&ray, 500.0) {
                self.player.mover.walk_to(&self.terrain, hit.tile, &PathOptions::default());
            }
        }

        // Keep the world loaded around the player, then move and animate.
        self.terrain.update(&mut engine.renderer, self.player.mover.position);
        self.player.update(dt, &self.terrain);
        let terrain = &self.terrain;
        self.camera.update(dt, self.player.mover.position, |x, z| {
            terrain.height_at(x, z).unwrap_or(f32::NEG_INFINITY)
        });
    }

    fn render(&mut self, engine: &mut Engine, frame: &mut Frame) {
        frame.camera = self.camera.camera(engine.renderer.aspect());
        frame.env = Environment::at_time(15.0);
        frame.focus = self.player.mover.position;
        frame.reveal_radius = 0.16;
        self.terrain.collect(frame);
        self.player.draw(frame);
        let fps = format!("{:.0} fps - click to walk", engine.time.fps);
        frame.ui.text_shadowed(10.0, 10.0, &fps, 2.0, xenon::color::Color::WHITE);
    }
}

fn main() {
    let config = AppConfig {
        title: "Xenon - minimal".into(),
        ..Default::default()
    };
    if let Err(e) = run(config, Minimal::new) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
