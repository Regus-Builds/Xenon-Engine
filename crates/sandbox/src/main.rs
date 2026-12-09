use std::time::Instant;
use xenon::camera::Camera;
use xenon::math::*;
use xenon::render::{Frame, Gpu, Renderer, RendererConfig, Environment};
use xenon::world::{Terrain, TerrainConfig, WorldConfig, WorldGen};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let size: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let out = args.get(3).cloned().unwrap_or_else(|| "shot.png".into());
    let radius: i32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
    let hour: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(14.0);
    let yaw: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.6);
    let dist: f32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(28.0);
    let pitch: f32 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(0.5);

    let gen = WorldGen::new(WorldConfig::new(seed, size));
    let spawn = gen.find_spawn();
    let gpu = Gpu::headless().expect("gpu");
    println!("adapter: {}", gpu.adapter_summary());
    let (w, h) = (1280u32, 720u32);
    let mut r = Renderer::new(gpu, wgpu_format(), w, h, RendererConfig::default());
    let target = r.create_offscreen_target(w, h);
    let mut frame = Frame::default();

    let focus = vec3(spawn.x as f32 + 0.5, gen.height(spawn.x as f32 + 0.5, spawn.y as f32 + 0.5), spawn.y as f32 + 0.5);
    let gen = std::sync::Arc::new(gen);
    let mut terrain = Terrain::new(gen.clone(), TerrainConfig { view_distance: radius as f32 * 32.0, ..Default::default() });
    let t = Instant::now();
    let ok = terrain.load_blocking(&mut r, focus, std::time::Duration::from_secs(120));
    println!("terrain: {:?} settled={ok} {:?}", t.elapsed(), terrain.stats());
    let eye = focus + vec3(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()) * dist;
    frame.camera = Camera::look_at(eye, focus + Vec3::Y * 1.3, 50f32.to_radians(), w as f32 / h as f32);
    frame.env = Environment::at_time(hour);
    frame.focus = focus;
    frame.time = 1.0;
    terrain.collect(&mut frame);
    frame.ui.screen = vec2(w as f32, h as f32);
    frame.ui.text_shadowed(12.0, 12.0, &format!("Xenon  seed {seed}  spawn {},{}  {:.0}h", spawn.x, spawn.y, hour), 2.0, xenon::color::Color::WHITE);
    let t = Instant::now();
    r.render(target.view(), &frame);
    let px = r.read_target(&target);
    println!("render+readback: {:?}  stats {:?}", t.elapsed(), r.stats());
    xenon::image::save_png(&out, w, h, &px).unwrap();
}

fn wgpu_format() -> xenon::render::TargetFormat { xenon::render::TargetFormat::Rgba8UnormSrgb }
