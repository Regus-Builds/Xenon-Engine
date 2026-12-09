//! What gets drawn in one frame: the camera, the lighting environment and
//! lists of things to draw.

use super::immediate::Immediate3d;
use super::ui::Ui;
use super::{MeshId, SkinnedMeshId};
use crate::camera::Camera;
use crate::color::{hex, Color};
use crate::math::*;

/// Lighting, sky, fog and water settings. All colours are linear RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// Direction *towards* the sun (or moon).
    pub sun_direction: Vec3,
    /// Colour and intensity of direct light.
    pub sun_color: Vec3,
    /// Ambient light arriving from above.
    pub ambient_sky: Vec3,
    /// Ambient light bouncing up from the ground.
    pub ambient_ground: Vec3,
    /// Sky colour straight up.
    pub sky_zenith: Vec3,
    /// Sky colour at the horizon; distant terrain fades into this.
    pub sky_horizon: Vec3,
    /// Distance at which fog begins.
    pub fog_start: f32,
    /// Distance at which fog is at full strength.
    pub fog_end: f32,
    /// Fog strength at `fog_end` (`0..=1`).
    pub fog_opacity: f32,
    /// Height of the sea surface.
    pub sea_level: f32,
    /// Draw the sea.
    pub ocean: bool,
    pub water_color: Vec3,
    /// Opacity of water seen from straight above.
    pub water_opacity: f32,
    /// Colour the sea bed fades to with depth.
    pub water_deep_color: Vec3,
    /// How quickly the sea bed darkens with depth.
    pub water_depth_falloff: f32,
    /// Strength of foliage sway.
    pub wind: f32,
    /// Darkness of shadows (`0` disables them).
    pub shadow_strength: f32,
    /// Radius around the focus point that receives shadows.
    pub shadow_distance: f32,
    /// Colour self-lit surfaces (see
    /// [`MeshBuilder::glow`](crate::mesh::MeshBuilder::glow)) take on once
    /// the lamps are lit, and the colour scenery lights shine with.
    pub lamp_color: Vec3,
    /// How far the lamps are lit: 0 by day, 1 after dark.
    pub lamp_strength: f32,
    /// Brightness of the stars: 0 by day, 1 on a dark night.
    pub stars: f32,
}

fn lin(c: Color) -> Vec3 {
    let l = c.to_linear();
    vec3(l[0], l[1], l[2])
}

impl Default for Environment {
    /// A bright early afternoon.
    fn default() -> Self {
        Environment::at_time(14.0)
    }
}

impl Environment {
    /// Lighting for a time of day in hours (`0..24`; 6 is sunrise, 12 noon,
    /// 18 sunset). Wraps, so it can be driven by an ever-increasing clock.
    pub fn at_time(hours: f32) -> Self {
        let h = hours.rem_euclid(24.0);
        let angle = (h - 6.0) / 12.0 * std::f32::consts::PI;
        // The sun rises in the east (+X), passes a little south of overhead
        // and sets in the west.
        let sun = vec3(angle.cos(), angle.sin(), 0.38).normalize();
        let elevation = sun.y;

        let day = smoothstep(0.02, 0.32, elevation);
        let night = smoothstep(0.0, -0.22, elevation);
        let dusk = (1.0 - day - night).max(0.0);
        let mix3 = |d: Vec3, k: Vec3, n: Vec3| d * day + k * dusk + n * night;

        let light_dir = if elevation >= 0.0 { sun } else { vec3(-sun.x, -sun.y, sun.z).normalize() };
        // Avoid a perfectly horizontal light, which makes endless shadows.
        let light_dir = vec3(light_dir.x, light_dir.y.max(0.12), light_dir.z).normalize();

        // Direct light dims to nothing as the sun crosses the horizon, which
        // hides the hand-over from sunlight to moonlight.
        let horizon_fade = smoothstep(0.0, 0.1, elevation.abs());
        // Lamps come on as the sun nears the horizon and go out a little
        // after it has risen.
        let lamps = smoothstep(0.16, -0.04, elevation);

        Environment {
            sun_direction: light_dir,
            sun_color: mix3(
                vec3(1.0, 0.96, 0.88) * 1.05,
                vec3(1.0, 0.55, 0.26) * 0.85,
                vec3(0.34, 0.42, 0.62) * 0.3,
            ) * horizon_fade,
            ambient_sky: mix3(vec3(0.34, 0.41, 0.52), vec3(0.3, 0.25, 0.32), vec3(0.05, 0.07, 0.13)),
            ambient_ground: mix3(vec3(0.2, 0.19, 0.16), vec3(0.14, 0.11, 0.1), vec3(0.02, 0.025, 0.04)),
            sky_zenith: mix3(lin(hex(0x3f7fd0)), lin(hex(0x2a3f78)), lin(hex(0x050814))),
            sky_horizon: mix3(lin(hex(0xc3def0)), lin(hex(0xf0a868)), lin(hex(0x141c34))),
            fog_start: 160.0,
            fog_end: 620.0,
            fog_opacity: 1.0,
            sea_level: 0.0,
            ocean: true,
            water_color: mix3(lin(hex(0x2f86b8)), lin(hex(0x3a6f9c)), lin(hex(0x1a3a5c))),
            water_opacity: 0.74,
            water_deep_color: mix3(lin(hex(0x12456e)), lin(hex(0x15365c)), lin(hex(0x06122a))),
            water_depth_falloff: 0.22,
            wind: 0.09,
            shadow_strength: smoothstep(0.02, 0.2, elevation.abs()) * lerp(0.55, 0.9, day),
            shadow_distance: 110.0,
            lamp_color: vec3(1.0, 0.69, 0.3) * 1.12,
            lamp_strength: lamps,
            stars: night,
        }
    }
}

/// The most point lights that shine in one frame; see [`Frame::add_light`].
pub const MAX_LIGHTS: usize = 16;

/// A small light without shadows: a lamp, a torch, a camp fire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub position: Vec3,
    /// Linear colour; brighter than 1 is fine.
    pub color: Vec3,
    /// Distance at which the light has faded to nothing.
    pub radius: f32,
}

/// A static mesh drawn with its own transform.
#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub mesh: MeshId,
    pub transform: Mat4,
    /// Colour multiplier (linear RGB; alpha unused).
    pub tint: [f32; 4],
    pub cast_shadow: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SkinnedDraw {
    pub mesh: SkinnedMeshId,
    pub first_bone: u32,
    pub bone_count: u32,
    pub tint: [f32; 4],
}

/// Everything the renderer needs to draw one frame.
///
/// The engine clears it at the start of every frame; the game fills it in
/// during its `render` callback.
pub struct Frame {
    pub camera: Camera,
    pub env: Environment,
    /// Seconds since start, used to animate wind and water.
    pub time: f32,
    /// The point shadows are centred on - normally the player.
    pub focus: Vec3,
    /// Distant-terrain meshes are not drawn closer than this to the focus,
    /// where detailed chunks take over.
    pub far_inner_radius: f32,
    /// Radius, as a fraction of the viewport height, of a see-through
    /// window cut into scenery that stands between the camera and the
    /// focus. Zero (the default) disables it; around 0.15 suits a
    /// third-person camera.
    pub reveal_radius: f32,
    pub(crate) lights: Vec<PointLight>,
    pub(crate) world: Vec<MeshId>,
    pub(crate) shadow_world: Vec<MeshId>,
    pub(crate) far: Vec<MeshId>,
    pub(crate) water: Vec<MeshId>,
    pub(crate) instances: Vec<Instance>,
    pub(crate) skinned: Vec<SkinnedDraw>,
    pub(crate) bones: Vec<Mat4>,
    /// World-space overlay shapes.
    pub immediate: Immediate3d,
    /// The 2D overlay.
    pub ui: Ui,
}

impl Default for Frame {
    fn default() -> Self {
        Frame {
            camera: Camera::default(),
            env: Environment::default(),
            time: 0.0,
            focus: Vec3::ZERO,
            far_inner_radius: 0.0,
            reveal_radius: 0.0,
            lights: Vec::new(),
            world: Vec::new(),
            shadow_world: Vec::new(),
            far: Vec::new(),
            water: Vec::new(),
            instances: Vec::new(),
            skinned: Vec::new(),
            bones: Vec::new(),
            immediate: Immediate3d::default(),
            ui: Ui::default(),
        }
    }
}

impl Frame {
    /// Empties every draw list (keeps camera and environment).
    pub fn clear(&mut self) {
        self.lights.clear();
        self.world.clear();
        self.shadow_world.clear();
        self.far.clear();
        self.water.clear();
        self.instances.clear();
        self.skinned.clear();
        self.bones.clear();
        self.immediate.clear();
        self.ui.clear();
    }

    /// Adds a point light for this frame. Any number may be added; the
    /// [`MAX_LIGHTS`] nearest the focus shine, and one about to drop out of
    /// that set dims first, so walking through a town never makes a light
    /// pop.
    pub fn add_light(&mut self, light: PointLight) {
        if light.radius > 0.0 && light.color.max_element() > 0.0 {
            self.lights.push(light);
        }
    }

    /// Lights added so far this frame.
    pub fn lights(&self) -> &[PointLight] {
        &self.lights
    }

    /// Draws a mesh whose vertices are already in world space (terrain
    /// chunks). Cheaper than [`Frame::draw_mesh`].
    pub fn draw_world_mesh(&mut self, mesh: MeshId) {
        self.world.push(mesh);
    }

    /// Adds a world-space mesh to the shadow pass.
    pub fn draw_shadow_caster(&mut self, mesh: MeshId) {
        self.shadow_world.push(mesh);
    }

    /// Draws a world-space distant-terrain mesh (see
    /// [`Frame::far_inner_radius`]).
    pub fn draw_far_mesh(&mut self, mesh: MeshId) {
        self.far.push(mesh);
    }

    /// Draws a world-space water surface mesh (river, lake).
    pub fn draw_water_mesh(&mut self, mesh: MeshId) {
        self.water.push(mesh);
    }

    /// Draws a static mesh with a transform.
    pub fn draw_mesh(&mut self, mesh: MeshId, transform: Mat4) {
        self.instances.push(Instance {
            mesh,
            transform,
            tint: [1.0; 4],
            cast_shadow: true,
        });
    }

    /// Draws a static mesh with full control over tint and shadow casting.
    pub fn draw_instance(&mut self, instance: Instance) {
        self.instances.push(instance);
    }

    /// Draws a skinned mesh. `bones` are the final skinning matrices (world
    /// transform x animated bone x inverse bind), one per bone.
    pub fn draw_skinned(&mut self, mesh: SkinnedMeshId, bones: &[Mat4], tint: [f32; 4]) {
        let first_bone = self.bones.len() as u32;
        self.bones.extend_from_slice(bones);
        self.skinned.push(SkinnedDraw {
            mesh,
            first_bone,
            bone_count: bones.len() as u32,
            tint,
        });
    }

    /// Number of draw submissions queued so far (for statistics).
    pub fn submission_count(&self) -> usize {
        self.world.len() + self.far.len() + self.water.len() + self.instances.len() + self.skinned.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_of_day_is_continuous_and_sane() {
        let mut prev = Environment::at_time(0.0);
        let mut t = 0.0;
        while t < 24.0 {
            t += 0.05;
            let e = Environment::at_time(t);
            assert!((e.sun_direction.length() - 1.0).abs() < 1e-4);
            assert!(e.sun_direction.y > 0.0, "light must come from above at {t}h");
            assert!(e.sun_color.cmpge(Vec3::ZERO).all());
            // No colour pops between consecutive samples.
            assert!((e.sky_zenith - prev.sky_zenith).length() < 0.05, "sky pops at {t}h");
            // (The sun fades quickly at the horizon: three game minutes per sample.)
            assert!((e.sun_color - prev.sun_color).length() < 0.25, "sun pops at {t}h");
            prev = e;
        }
        let noon = Environment::at_time(12.0);
        let midnight = Environment::at_time(0.0);
        assert!(noon.sun_color.length() > midnight.sun_color.length() * 3.0);
        assert!(noon.sky_zenith.length() > midnight.sky_zenith.length() * 3.0);
        assert_eq!(Environment::at_time(36.0), noon);
    }

    #[test]
    fn lamps_are_lit_from_dusk_to_dawn() {
        for h in [8.0, 10.0, 12.0, 14.0, 16.0] {
            assert_eq!(Environment::at_time(h).lamp_strength, 0.0, "{h}h");
        }
        for h in [19.0, 22.0, 0.0, 3.0, 5.0] {
            assert_eq!(Environment::at_time(h).lamp_strength, 1.0, "{h}h");
        }
        // They come on gradually, before it is fully dark.
        let mut prev = Environment::at_time(16.0).lamp_strength;
        let mut t = 16.0;
        while t < 19.0 {
            t += 0.05;
            let e = Environment::at_time(t);
            assert!(e.lamp_strength >= prev && e.lamp_strength - prev < 0.2, "{t}h");
            prev = e.lamp_strength;
        }
        assert!(Environment::at_time(18.0).lamp_strength > 0.5);
        assert!(Environment::at_time(12.0).lamp_color.max_element() > 0.5);
        // The stars need it darker still: none until the sun has set.
        assert_eq!(Environment::at_time(12.0).stars, 0.0);
        assert_eq!(Environment::at_time(17.9).stars, 0.0);
        assert_eq!(Environment::at_time(0.0).stars, 1.0);
    }

    #[test]
    fn lights_are_collected_and_cleared() {
        let mut f = Frame::default();
        let light = PointLight { position: Vec3::Y, color: Vec3::ONE, radius: 5.0 };
        f.add_light(light);
        // Lights that cannot shine are dropped at the door.
        f.add_light(PointLight { radius: 0.0, ..light });
        f.add_light(PointLight { color: Vec3::ZERO, ..light });
        assert_eq!(f.lights(), &[light]);
        f.clear();
        assert!(f.lights().is_empty());
    }

    #[test]
    fn frame_lists_fill_and_clear() {
        let mut f = Frame::default();
        f.bones.push(Mat4::IDENTITY);
        f.immediate.tri(Vec3::ZERO, Vec3::X, Vec3::Z, Color::WHITE);
        f.ui.rect(0.0, 0.0, 1.0, 1.0, Color::WHITE);
        f.clear();
        assert_eq!(f.submission_count(), 0);
        assert!(f.bones.is_empty() && f.immediate.is_empty() && f.ui.is_empty());
    }
}
