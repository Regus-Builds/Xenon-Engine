//! End-to-end tests that need a graphics adapter.
//!
//! They run on whatever wgpu can find: a real GPU, or a software rasteriser
//! such as lavapipe (Linux: `mesa-vulkan-drivers`) or WARP (Windows). When
//! there is no adapter at all each test prints a notice and passes, so the
//! suite stays usable on bare machines. Set `XENON_REQUIRE_GPU=1` to turn a
//! missing adapter into a failure instead.

use std::sync::Arc;
use std::time::Duration;
use xenon::actor::Character;
use xenon::app::{AppConfig, Engine, Game, Headless};
use xenon::camera::Camera;
use xenon::character::{build_humanoid, clip, humanoid_rig, HumanoidStyle};
use xenon::color::hex;
use xenon::creature::{self, build_quadruped, quadruped_rig, QuadrupedStyle};
use xenon::math::*;
use xenon::mesh::MeshBuilder;
use xenon::render::{Environment, Frame, Gpu, PointLight, Renderer, RendererConfig, TargetFormat, MAX_LIGHTS};
use xenon::world::nav::PathOptions;
use xenon::world::{ChunkCoord, Terrain, TerrainConfig, WorldConfig, WorldGen};

fn gpu() -> Option<Gpu> {
    match Gpu::headless() {
        Ok(gpu) => {
            eprintln!("using {}", gpu.adapter_summary());
            Some(gpu)
        }
        Err(e) => {
            if std::env::var_os("XENON_REQUIRE_GPU").is_some() {
                panic!("XENON_REQUIRE_GPU is set but no adapter is available: {e}");
            }
            eprintln!("SKIPPED: {e}");
            None
        }
    }
}

fn renderer(width: u32, height: u32) -> Option<Renderer> {
    let config = RendererConfig {
        shadow_map_size: 512,
        ..Default::default()
    };
    Some(Renderer::new(gpu()?, TargetFormat::Rgba8UnormSrgb, width, height, config))
}

fn pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
}

fn differs(a: [u8; 4], b: [u8; 4], by: i32) -> bool {
    (0..3).any(|k| (a[k] as i32 - b[k] as i32).abs() > by)
}

/// Creating the renderer compiles every shader and builds every pipeline;
/// any WGSL or layout mistake fails here.
#[test]
fn renderer_builds_all_pipelines() {
    let Some(r) = renderer(64, 64) else { return };
    assert_eq!(r.size(), (64, 64));
    assert_eq!(r.msaa_samples(), 4);
}

#[test]
fn draws_a_mesh_over_the_sky() {
    let (w, h) = (160, 120);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);

    let mut b = MeshBuilder::new();
    b.color(hex(0xd02020));
    b.cuboid(vec3(-1.0, 0.0, -1.0), vec3(1.0, 2.0, 1.0));
    let cube = r.create_mesh(&b.build()).expect("a cube is not empty");

    let mut frame = Frame::default();
    frame.camera = Camera::look_at(vec3(0.0, 2.0, 8.0), vec3(0.0, 1.0, 0.0), 50f32.to_radians(), w as f32 / h as f32);
    frame.env = Environment::at_time(12.0);
    frame.env.ocean = false;

    // An empty frame is just sky.
    r.render(target.view(), &frame);
    let empty = r.read_target(&target);
    assert_eq!(empty.len(), (w * h * 4) as usize);
    let sky = pixel(&empty, w, w / 2, h / 2);
    assert!(sky[2] > sky[0], "the midday sky should be blue, got {sky:?}");

    frame.draw_mesh(cube, Mat4::IDENTITY);
    r.render(target.view(), &frame);
    let drawn = r.read_target(&target);
    let centre = pixel(&drawn, w, w / 2, h / 2);
    assert!(centre[0] > 90 && centre[0] > centre[1] * 2, "the cube should be red, got {centre:?}");
    // The corners are still sky.
    assert!(!differs(pixel(&drawn, w, 2, 2), pixel(&empty, w, 2, 2), 3));
    assert!(r.stats().triangles >= 12);

    // Destroyed meshes are simply skipped.
    r.destroy_mesh(cube);
    r.render(target.view(), &frame);
    let gone = r.read_target(&target);
    assert!(!differs(pixel(&gone, w, w / 2, h / 2), sky, 3));
}

/// After dark, self-lit surfaces take on the lamp colour and point lights
/// pool on whatever is near them; by day neither shows.
#[test]
fn lamps_light_the_night() {
    let (w, h) = (200, 150);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);

    let mut b = MeshBuilder::new();
    b.color(hex(0x808080));
    b.cuboid(vec3(-30.0, -1.0, -30.0), vec3(30.0, 0.0, 30.0));
    // Two identical slabs, one of them self-lit.
    b.color(hex(0x34506a));
    b.cuboid(vec3(5.0, 0.0, 3.0), vec3(8.0, 0.5, 6.0));
    b.glow(1.0).cuboid(vec3(-8.0, 0.0, 3.0), vec3(-5.0, 0.5, 6.0));
    let scene = r.create_mesh(&b.build()).unwrap();

    let mut frame = Frame::default();
    frame.camera = Camera::look_at(vec3(0.0, 24.0, 0.5), Vec3::ZERO, 50f32.to_radians(), w as f32 / h as f32);
    let viewport = vec2(w as f32, h as f32);
    let camera = frame.camera;
    let at = move |pixels: &[u8], p: Vec3| {
        let s = camera.world_to_screen(p, viewport).expect("the point is in view");
        pixel(pixels, w, s.x as u32, s.y as u32)
    };
    let (plain, glowing) = (vec3(6.5, 0.5, 4.5), vec3(-6.5, 0.5, 4.5));
    let (near, far) = (vec3(0.0, 0.0, -1.0), vec3(10.0, 0.0, -8.0));
    let mut shoot = |frame: &mut Frame, hours: f32, lights: &[PointLight]| {
        frame.clear();
        frame.env = Environment::at_time(hours);
        frame.env.ocean = false;
        frame.draw_mesh(scene, Mat4::IDENTITY);
        for l in lights {
            frame.add_light(*l);
        }
        r.render(target.view(), frame);
        r.read_target(&target)
    };

    // Midnight, no lights: only the self-lit slab stands out, and warmly.
    let dark = shoot(&mut frame, 0.0, &[]);
    let (lit_slab, dark_slab) = (at(&dark, glowing), at(&dark, plain));
    assert!(lit_slab[0] > 200 && lit_slab[0] > lit_slab[2] + 40, "lamp glass at night: {lit_slab:?}");
    assert!(dark_slab[0] < 80, "an ordinary surface at night: {dark_slab:?}");

    // A lamp above the middle lights the ground under it and nothing
    // beyond its reach.
    let lamp = PointLight { position: vec3(0.0, 2.5, 0.0), color: frame.env.lamp_color, radius: 10.0 };
    let lamplit = shoot(&mut frame, 0.0, &[lamp]);
    let (before, after) = (at(&dark, near), at(&lamplit, near));
    let gain = |k: usize| after[k] as i32 - before[k] as i32;
    assert!(gain(0) > 40, "lamplight on the ground: {before:?} -> {after:?}");
    assert!(gain(0) > gain(2) + 20, "lamplight is warm: {before:?} -> {after:?}");
    assert!(!differs(at(&lamplit, far), at(&dark, far), 3), "light must stop at its radius");
    assert!(!differs(at(&lamplit, glowing), lit_slab, 12));

    // More lights than can shine at once is fine: the nearest still do.
    let many: Vec<PointLight> = (0..MAX_LIGHTS * 3)
        .map(|i| PointLight { position: vec3(0.0, 2.5, i as f32 * 12.0), ..lamp })
        .collect();
    let crowded = shoot(&mut frame, 0.0, &many);
    assert!(!differs(at(&crowded, near), after, 6));

    // By day the two slabs are indistinguishable.
    let noon = shoot(&mut frame, 12.0, &[]);
    assert!(!differs(at(&noon, glowing), at(&noon, plain), 6), "{:?} vs {:?}", at(&noon, glowing), at(&noon, plain));
    assert!(at(&noon, plain)[2] > at(&noon, plain)[0], "window glass is blue by day");
}

/// Stars come out at night and only at night.
#[test]
fn the_night_sky_has_stars() {
    let (w, h) = (320, 200);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);
    let mut frame = Frame::default();
    // Looking north and well up, away from the sun and the moon.
    frame.camera = Camera::look_at(Vec3::ZERO, vec3(0.3, 1.0, -1.0), 50f32.to_radians(), w as f32 / h as f32);
    // Pixels that stand out from the one a few places to their left.
    let mut specks = |hours: f32, stars: Option<f32>| {
        frame.env = Environment::at_time(hours);
        frame.env.ocean = false;
        if let Some(s) = stars {
            frame.env.stars = s;
        }
        r.render(target.view(), &frame);
        let px = r.read_target(&target);
        let lum = |x: u32, y: u32| pixel(&px, w, x, y)[..3].iter().map(|&c| c as i32).sum::<i32>();
        (0..h).flat_map(|y| (4..w).map(move |x| (x, y))).filter(|&(x, y)| lum(x, y) - lum(x - 4, y) > 60).count()
    };
    let night = specks(0.0, None);
    assert!((15..2000).contains(&night), "expected a scattering of stars at midnight, counted {night} bright pixels");
    assert_eq!(specks(12.0, None), 0, "no stars at noon");
    assert_eq!(specks(0.0, Some(0.0)), 0, "an overcast night has none either");
}

#[test]
fn ocean_fills_the_lower_half_of_an_empty_world() {
    let (w, h) = (96, 96);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);
    let mut frame = Frame::default();
    frame.camera = Camera::look_at(vec3(0.0, 6.0, 0.0), vec3(0.0, 5.0, -20.0), 50f32.to_radians(), 1.0);
    frame.env = Environment::at_time(12.0);
    r.render(target.view(), &frame);
    let px = r.read_target(&target);
    let top = pixel(&px, w, w / 2, 4);
    let bottom = pixel(&px, w, w / 2, h - 4);
    assert!(differs(top, bottom, 12), "sea {bottom:?} should differ from sky {top:?}");
    assert!(bottom[2] > bottom[0], "the sea should be blue, got {bottom:?}");
}

#[test]
fn skinned_characters_render_and_animate() {
    let (w, h) = (128, 160);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);
    let style = HumanoidStyle::default();
    let mesh = r
        .create_skinned_mesh(&build_humanoid(&style))
        .expect("humanoids are not empty");
    let rig = Arc::new(humanoid_rig(style.height));
    let mut anim = xenon::anim::Animator::new(rig);

    let mut frame = Frame::default();
    frame.camera = Camera::look_at(vec3(0.0, 1.2, 4.2), vec3(0.0, 0.9, 0.0), 50f32.to_radians(), w as f32 / h as f32);
    frame.env = Environment::at_time(12.0);
    frame.env.ocean = false;
    r.render(target.view(), &frame);
    let empty = r.read_target(&target);

    let mut shot = |anim: &mut xenon::anim::Animator, r: &mut Renderer| {
        frame.clear();
        frame.draw_skinned(mesh, anim.skin_matrices(Mat4::IDENTITY), [1.0; 4]);
        r.render(target.view(), &frame);
        r.read_target(&target)
    };
    anim.play(clip::IDLE, 0.0);
    anim.update(0.0);
    let idle = shot(&mut anim, &mut r);
    let covered = (0..w * h)
        .filter(|i| differs(pixel(&idle, w, i % w, i / w), pixel(&empty, w, i % w, i / w), 8))
        .count();
    assert!(covered > 600, "the character covers only {covered} pixels");
    // The torso is where it should be, wearing the default blue shirt.
    let chest = pixel(&idle, w, w / 2, h / 2 - 8);
    assert!(chest[2] > chest[0], "expected a blue shirt at the centre, got {chest:?}");

    anim.play(clip::RUN, 0.0);
    anim.update(0.25);
    let run = shot(&mut anim, &mut r);
    let moved = (0..w * h)
        .filter(|i| differs(pixel(&idle, w, i % w, i / w), pixel(&run, w, i % w, i / w), 8))
        .count();
    assert!(moved > 150, "running changed only {moved} pixels");
}

/// The animation system is not tied to the humanoid: a four-legged body
/// with its own skeleton goes through the same skinning path.
#[test]
fn four_legged_animals_render_and_animate() {
    let (w, h) = (192, 128);
    let Some(mut r) = renderer(w, h) else { return };
    let target = r.create_offscreen_target(w, h);
    let style = QuadrupedStyle::cow();
    let mesh = r.create_skinned_mesh(&build_quadruped(&style)).expect("animals are not empty");
    let mut anim = xenon::anim::Animator::new(Arc::new(quadruped_rig(&style)));

    // Side on, so the animal fills the frame from nose (right) to tail.
    let mut frame = Frame::default();
    frame.camera = Camera::look_at(vec3(-4.6, 1.1, 0.1), vec3(0.0, 0.85, 0.1), 40f32.to_radians(), w as f32 / h as f32);
    frame.env = Environment::at_time(12.0);
    frame.env.ocean = false;
    r.render(target.view(), &frame);
    let empty = r.read_target(&target);

    let mut shot = |anim: &mut xenon::anim::Animator, r: &mut Renderer| {
        frame.clear();
        frame.draw_skinned(mesh, anim.skin_matrices(Mat4::IDENTITY), [1.0; 4]);
        r.render(target.view(), &frame);
        r.read_target(&target)
    };
    let covered = |img: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| {
        (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| (x, y)))
            .filter(|&(x, y)| differs(pixel(img, w, x, y), pixel(&empty, w, x, y), 8))
            .count()
    };
    anim.play(creature::clip::IDLE, 0.0);
    anim.update(0.0);
    let standing = shot(&mut anim, &mut r);
    let total = covered(&standing, 0, w, 0, h);
    assert!(total > 2500, "the cow covers only {total} pixels");
    // Wider than tall: a body on four legs, not a column.
    let cols = (0..w).filter(|&x| covered(&standing, x, x + 1, 0, h) > 0).count();
    let rows = (0..h).filter(|&y| covered(&standing, 0, w, y, y + 1) > 0).count();
    assert!(cols as f32 > rows as f32 * 1.2, "the cow is {cols} px wide and {rows} px tall");

    // Grazing brings the head down in front of the forelegs: more of the
    // lower right of the picture is cow, less of the upper right.
    anim.play(creature::clip::GRAZE, 0.0);
    anim.update(3.0);
    let grazing = shot(&mut anim, &mut r);
    let front = w * 13 / 20;
    let (high, low) = (|img: &[u8]| covered(img, front, w, 0, h / 2), |img: &[u8]| covered(img, front, w, h * 11 / 20, h));
    eprintln!("head high {} -> {}, low {} -> {}", high(&standing), high(&grazing), low(&standing), low(&grazing));
    assert!(low(&grazing) > low(&standing) + 60, "grazing should put the head near the ground: {} vs {}", low(&standing), low(&grazing));
    assert!(high(&grazing) + 60 < high(&standing), "grazing should take the head down from where it was: {} vs {}", high(&standing), high(&grazing));
}

#[test]
fn terrain_streams_and_answers_queries() {
    let Some(mut r) = renderer(64, 64) else { return };
    let gen = Arc::new(WorldGen::new(WorldConfig::new(7, 24)));
    let spawn = gen.find_spawn();
    let focus = vec3(spawn.x as f32 + 0.5, 0.0, spawn.y as f32 + 0.5);
    let config = TerrainConfig {
        view_distance: 96.0,
        lod_distances: [40.0, 64.0, 80.0],
        worker_threads: 2,
        ..Default::default()
    };
    let mut terrain = Terrain::new(gen.clone(), config);
    assert!(terrain.height_at(focus.x, focus.z).is_none(), "nothing is loaded yet");
    assert!(terrain.load_blocking(&mut r, focus, Duration::from_secs(120)), "loading timed out");
    let stats = terrain.stats();
    assert!(stats.loaded >= 16, "only {} chunks loaded", stats.loaded);
    assert_eq!(stats.in_flight + stats.waiting_upload + stats.missing, 0);

    // Detail falls off with distance.
    let here = ChunkCoord::from_tile(spawn.x, spawn.y);
    assert_eq!(terrain.chunk_lod(here), Some(0));
    let lods: Vec<u8> = (-4..=4).filter_map(|d| terrain.chunk_lod(ChunkCoord::new(here.x + d, here.z))).collect();
    assert!(lods.iter().any(|&l| l > 0), "no distant chunk dropped detail: {lods:?}");

    // Heights agree with the generator.
    for (dx, dz) in [(0.0, 0.0), (3.25, -7.5), (-20.0, 11.0), (30.5, 30.5)] {
        let (x, z) = (focus.x + dx, focus.z + dz);
        let loaded = terrain.height_at(x, z).expect("inside the loaded area");
        let exact = gen.height(x, z);
        assert!((loaded - exact).abs() < 0.75, "height {loaded} vs generator {exact} at {x},{z}");
    }

    // A ray straight down lands on the ground under it.
    let top = vec3(focus.x + 2.3, 500.0, focus.z - 4.1);
    let hit = terrain.raycast(&Ray::new(top, -Vec3::Y), 1000.0).expect("the ground is below");
    let ground = terrain.height_at(top.x, top.z).unwrap();
    assert!((hit.position.y - ground).abs() < 0.05, "{} vs {ground}", hit.position.y);
    assert_eq!(hit.tile, ivec2(top.x.floor() as i32, top.z.floor() as i32));
    // A ray pointing at the sky hits nothing.
    assert!(terrain.raycast(&Ray::new(top, Vec3::Y), 1000.0).is_none());

    // Scenery can be pointed at: aim at the foot of a tree's trunk from a
    // little way off and above, and the pick returns that tree (or
    // something standing in front of it), never anything behind the ground.
    let chunk = terrain.chunk(ChunkCoord::from_world(focus.x, focus.z)).expect("the spawn chunk is loaded");
    let tree = *chunk.props.iter().find(|p| p.kind.is_tree()).expect("a tree somewhere in the spawn chunk");
    let bounds = terrain.prop_bounds(&tree);
    assert!(bounds.contains(tree.pos + Vec3::Y * 0.5) && bounds.max.y > tree.pos.y + 1.0);
    let aim = tree.pos + Vec3::Y * 0.3 * tree.scale;
    let eye = aim + vec3(4.0, 2.5, 3.0);
    let ray = Ray::new(eye, (aim - eye).normalize());
    let hit = terrain.pick_prop(&ray, 200.0, |p| p.kind.is_tree()).expect("the ray runs into the trunk");
    // The hit is on the near side of the trunk's axis, or on a nearer tree.
    assert!(hit.distance <= eye.distance(aim) + 0.01);
    assert!(hit.prop == tree || hit.distance < eye.distance(aim) - 0.3, "picked {:?} instead", hit.prop.kind);
    if hit.prop == tree {
        assert!(hit.distance > eye.distance(aim) - 1.0, "a trunk is not that thick: {}", eye.distance(aim) - hit.distance);
    }
    assert!(terrain.pick_prop(&ray, 200.0, |_| false).is_none(), "the filter excludes everything");
    assert!(terrain.pick_prop(&Ray::new(eye + Vec3::Y * 300.0, Vec3::Y), 200.0, |_| true).is_none());
    // A ray passing well clear above the tree does not pick it, though it
    // crosses the square the tree stands on.
    let over = Ray::new(vec3(eye.x, bounds.max.y + 3.0, eye.z), (aim - eye).with_y(0.0).normalize());
    assert!(terrain.pick_prop(&over, 12.0, |p| *p == tree).is_none());
    let ground = terrain.raycast(&ray, 200.0).expect("the ground is beyond the tree");
    assert!(hit.distance <= ground.distance + 0.5);

    // The spawn point is somewhere a character can stand and walk from.
    let start = terrain.nearest_walkable(spawn, 16).expect("walkable ground near the spawn");
    let goal = (2..24)
        .flat_map(|d| [ivec2(d, 0), ivec2(0, d), ivec2(-d, 0), ivec2(0, -d), ivec2(d, d)])
        .map(|o| start + o)
        .find(|t| terrain.is_walkable(t.x, t.y) && terrain.find_path(start, *t, &PathOptions::default()).is_some_and(|p| p.reaches_goal))
        .expect("some nearby tile is reachable");
    let path = terrain.find_path(start, goal, &PathOptions::default()).unwrap();
    assert_eq!(*path.steps.last().unwrap(), goal);
    assert!(path.steps.iter().all(|t| terrain.is_walkable(t.x, t.y)));

    // Moving far away unloads the old area and loads the new one.
    let far = focus + vec3(240.0, 0.0, 0.0);
    assert!(terrain.load_blocking(&mut r, far, Duration::from_secs(120)));
    assert!(terrain.height_at(focus.x - 60.0, focus.z).is_none(), "old chunks should be unloaded");
    assert!(terrain.height_at(far.x, far.z).is_some());

    // Everything it drew can be collected into a frame and rendered.
    let target = r.create_offscreen_target(64, 64);
    let mut frame = Frame::default();
    let ground = terrain.height_at(far.x, far.z).unwrap();
    frame.camera = Camera::look_at(far + vec3(0.0, ground + 30.0, 40.0), far + Vec3::Y * ground, 50f32.to_radians(), 1.0);
    frame.focus = far + Vec3::Y * ground;
    terrain.collect(&mut frame);
    assert!(frame.submission_count() > 0);
    r.render(target.view(), &frame);
    assert!(r.stats().triangles > 1000);
    terrain.destroy(&mut r);
}

/// A minimal game driven through the headless runner: one character told
/// to walk somewhere must get there, animating as it goes.
struct WalkTest {
    terrain: Terrain,
    character: Character,
    goal: IVec2,
    saw_walk_clip: bool,
}

impl Game for WalkTest {
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        self.terrain.update(&mut engine.renderer, self.character.mover.position);
        self.character.update(dt, &self.terrain);
        self.saw_walk_clip |= self.character.animator.current() == clip::WALK;
    }

    fn render(&mut self, engine: &mut Engine, frame: &mut Frame) {
        let p = self.character.mover.position;
        frame.camera = Camera::look_at(p + vec3(6.0, 7.0, 9.0), p + Vec3::Y, 50f32.to_radians(), engine.renderer.aspect());
        frame.focus = p;
        self.terrain.collect(frame);
        self.character.draw(frame);
        frame.ui.text(4.0, 4.0, "walk test", 1.0, xenon::color::Color::WHITE);
    }
}

#[test]
fn headless_game_walks_a_character_to_its_goal() {
    if gpu().is_none() {
        return;
    }
    let config = AppConfig {
        width: 200,
        height: 150,
        ..Default::default()
    };
    let mut app = Headless::new(&config, |engine| {
        let gen = Arc::new(WorldGen::new(WorldConfig::new(11, 24)));
        let spawn = gen.find_spawn();
        let mut terrain = Terrain::new(
            gen,
            TerrainConfig {
                view_distance: 80.0,
                worker_threads: 2,
                ..Default::default()
            },
        );
        let focus = vec3(spawn.x as f32 + 0.5, 0.0, spawn.y as f32 + 0.5);
        assert!(terrain.load_blocking(&mut engine.renderer, focus, Duration::from_secs(120)));
        let start = terrain.nearest_walkable(spawn, 16).expect("walkable spawn");
        let style = HumanoidStyle::default();
        let mesh = engine.renderer.create_skinned_mesh(&build_humanoid(&style)).unwrap();
        let mut character = Character::new(mesh, Arc::new(humanoid_rig(style.height)), style.height, start, &terrain);
        // Pick a reachable tile a little way off.
        let opts = PathOptions::default();
        let goal = (5..20)
            .flat_map(|d| [ivec2(d, 2), ivec2(-2, d), ivec2(-d, -1), ivec2(1, -d)])
            .map(|o| start + o)
            .find(|g| terrain.find_path(start, *g, &opts).is_some_and(|p| p.reaches_goal))
            .expect("a reachable goal");
        assert!(character.mover.walk_to(&terrain, goal, &opts));
        WalkTest {
            terrain,
            character,
            goal,
            saw_walk_clip: false,
        }
    })
    .expect("headless start-up");

    let start = app.game.character.mover.position;
    app.run(30, 1.0 / 30.0);
    let mid = app.game.character.mover.position;
    assert!(mid.distance(start) > 1.0, "the character barely moved: {start} -> {mid}");
    assert!(app.game.saw_walk_clip, "walking should play the walk clip");
    let ground = app.game.terrain.height_at(mid.x, mid.z).unwrap();
    assert!((mid.y - ground).abs() < 1e-3, "characters stay on the ground");

    // Give it ample time to arrive.
    app.run(30 * 40, 1.0 / 30.0);
    let c = &app.game.character;
    assert_eq!(c.mover.tile(), app.game.goal, "the character should reach its goal");
    assert!(!c.mover.is_moving());
    assert_eq!(c.animator.current(), clip::IDLE);

    let pixels = app.render();
    assert_eq!(pixels.len(), 200 * 150 * 4);
    let first = pixel(&pixels, 200, 0, 149);
    assert!(
        (0..200 * 150).any(|i| differs(pixel(&pixels, 200, i % 200, i / 200), first, 20)),
        "the frame is a single flat colour"
    );
    let path = std::env::temp_dir().join("xenon-walk-test.png");
    app.screenshot(&path).expect("screenshot saves");
    assert!(std::fs::metadata(&path).unwrap().len() > 500);
    let _ = std::fs::remove_file(&path);
}
