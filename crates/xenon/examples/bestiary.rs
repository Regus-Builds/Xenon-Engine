//! A line-up of every procedural body the engine can build - a person and
//! the animals of `xenon::creature` - playing their animation clips.
//!
//! ```text
//! cargo run --release -p xenon --example bestiary
//! cargo run --release -p xenon --example bestiary -- --screenshot bestiary.png
//! ```
//!
//! Space (or 1-4) changes the clip, right-drag turns the camera, the wheel
//! zooms. This uses the animation layer directly, with no world at all.

use std::sync::Arc;
use xenon::anim::Animator;
use xenon::app::{run, AppConfig, Engine, Game, Headless};
use xenon::camera::OrbitCamera;
use xenon::character::{self, build_humanoid, humanoid_rig, HumanoidStyle};
use xenon::color::{hex, Color};
use xenon::creature::{self, build_quadruped, quadruped_rig, QuadrupedStyle};
use xenon::input::{KeyCode, MouseButton};
use xenon::math::*;
use xenon::mesh::MeshBuilder;
use xenon::render::{Environment, Frame, MeshId, SkinnedMeshId};

struct Exhibit {
    name: &'static str,
    mesh: SkinnedMeshId,
    animator: Animator,
    position: Vec3,
    height: f32,
    /// The clip played in place of "wave" or "graze".
    special: &'static str,
}

struct Bestiary {
    exhibits: Vec<Exhibit>,
    ground: MeshId,
    camera: OrbitCamera,
    clip: usize,
}

const CLIPS: [&str; 4] = ["idle", "walk", "run", "special"];

impl Bestiary {
    fn new(engine: &mut Engine) -> Self {
        let renderer = &mut engine.renderer;
        let mut exhibits = Vec::new();
        let mut x = 0.0;
        let mut place = |width: f32| {
            let at = vec3(x + width * 0.5, 0.0, 0.0);
            x += width + 0.9;
            at
        };

        let person = HumanoidStyle::default();
        exhibits.push(Exhibit {
            name: "person",
            mesh: renderer.create_skinned_mesh(&build_humanoid(&person)).unwrap(),
            animator: Animator::new(Arc::new(humanoid_rig(person.height))),
            position: place(0.7),
            height: person.height,
            special: character::clip::WAVE,
        });
        for (name, style) in [
            ("sheep", QuadrupedStyle::sheep()),
            ("pig", QuadrupedStyle::pig()),
            ("wolf", QuadrupedStyle::wolf()),
            ("doe", QuadrupedStyle::doe()),
            ("stag", QuadrupedStyle::deer()),
            ("cow", QuadrupedStyle::cow()),
        ] {
            exhibits.push(Exhibit {
                name,
                mesh: renderer.create_skinned_mesh(&build_quadruped(&style)).unwrap(),
                animator: Animator::new(Arc::new(quadruped_rig(&style))),
                position: place(style.length * 0.75 + 0.3),
                height: style.standing_height(),
                special: creature::clip::GRAZE,
            });
        }
        // Centre the row on the origin.
        let middle = x * 0.5 - 0.45;
        for e in &mut exhibits {
            e.position.x -= middle;
        }

        let mut b = MeshBuilder::new();
        b.color(hex(0x6fae45)).jitter(0.04);
        for i in -10..10 {
            for j in -10..10 {
                let (x, z) = (i as f32 * 2.0, j as f32 * 2.0);
                b.quad(vec3(x, 0.0, z), vec3(x, 0.0, z + 2.0), vec3(x + 2.0, 0.0, z + 2.0), vec3(x + 2.0, 0.0, z));
            }
        }
        let ground = renderer.create_mesh(&b.build()).unwrap();

        let mut camera = OrbitCamera::new(Vec3::ZERO);
        camera.look_height = 0.7;
        camera.set_orbit(0.0, 0.22, 10.5);
        camera.snap_to(Vec3::ZERO);
        let mut this = Bestiary {
            exhibits,
            ground,
            camera,
            clip: 0,
        };
        this.set_clip(1);
        this
    }

    fn set_clip(&mut self, index: usize) {
        self.clip = index % CLIPS.len();
        for e in &mut self.exhibits {
            let name = if CLIPS[self.clip] == "special" { e.special } else { CLIPS[self.clip] };
            e.animator.play(name, 0.25);
            e.animator.restart();
        }
    }
}

impl Game for Bestiary {
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        let input = &engine.input;
        if input.key_pressed(KeyCode::Escape) {
            engine.quit();
            return;
        }
        if input.dragging(MouseButton::Right) || input.dragging(MouseButton::Left) {
            let d = input.mouse_delta();
            self.camera.rotate(d.x * 0.006, d.y * 0.005);
        }
        if input.scroll() != 0.0 {
            self.camera.zoom(0.88f32.powf(input.scroll()));
        }
        let mut choice = None;
        if input.key_pressed(KeyCode::Space) {
            choice = Some(self.clip + 1);
        }
        for (i, key) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4].into_iter().enumerate() {
            if input.key_pressed(key) {
                choice = Some(i);
            }
        }
        if let Some(c) = choice {
            self.set_clip(c);
        }

        for e in &mut self.exhibits {
            // One-shot clips start again a moment after they end.
            if e.animator.is_finished() {
                e.animator.restart();
            }
            e.animator.update(dt);
        }
        self.camera.update(dt, Vec3::ZERO, |_, _| 0.0);
    }

    fn render(&mut self, engine: &mut Engine, frame: &mut Frame) {
        frame.camera = self.camera.camera(engine.renderer.aspect());
        frame.env = Environment::at_time(15.5);
        frame.env.fog_start = 60.0;
        frame.env.fog_end = 200.0;
        frame.env.ocean = false;
        frame.focus = Vec3::ZERO;
        frame.draw_mesh(self.ground, Mat4::IDENTITY);
        let screen = engine.screen_size();
        for e in &mut self.exhibits {
            // Models face +Z, towards the camera; turn them most of the
            // way side-on.
            let world = Mat4::from_translation(e.position) * Mat4::from_rotation_y(1.05);
            frame.draw_skinned(e.mesh, e.animator.skin_matrices(world), [1.0; 4]);
            let top = e.position + Vec3::Y * (e.height + 0.25);
            if let Some(p) = frame.camera.world_to_screen(top, screen) {
                frame.ui.text_centered(p.x, p.y - 16.0, e.name, 2.0, Color::WHITE);
            }
        }
        let clip = if CLIPS[self.clip] == "special" { "wave / graze" } else { CLIPS[self.clip] };
        let line = format!("clip: {clip}   (Space or 1-4 to change)");
        frame.ui.text_shadowed(12.0, 12.0, &line, 2.0, Color::WHITE);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = AppConfig {
        title: "Xenon - bestiary".into(),
        ..Default::default()
    };
    let result = match args.iter().position(|a| a == "--screenshot") {
        // Headless: pose everything mid-stride (or mid-graze) and save a picture.
        Some(i) => {
            let path = args.get(i + 1).cloned().unwrap_or_else(|| "bestiary.png".into());
            let clip = args.iter().position(|a| a == "--clip").and_then(|i| args.get(i + 1)).and_then(|c| c.parse().ok()).unwrap_or(1usize);
            Headless::new(&config, Bestiary::new).and_then(|mut app| {
                app.game.set_clip(clip);
                app.run(72, 1.0 / 30.0);
                app.screenshot(&path)
            })
        }
        None => run(config, Bestiary::new),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
