//! Procedural low-poly humanoids: skeleton, mesh and animation clips.
//!
//! Characters are built from a handful of tapered boxes, each bound to one
//! bone, in the blocky style of early-2000s MMOs. Everything is generated
//! from a [`HumanoidStyle`], so a game can spawn a varied crowd without any
//! art assets.
//!
//! Models stand on the origin facing `+Z`, with `+X` to their left.

use crate::anim::{Clip, Rig, Skeleton};
use crate::color::{hex, Color};
use crate::math::*;
use crate::mesh::{MeshBuilder, SkinnedMesh};
use std::f32::consts::TAU;

/// Bone indices of the humanoid skeleton.
pub mod bone {
    pub const ROOT: u8 = 0;
    pub const HIPS: u8 = 1;
    pub const CHEST: u8 = 2;
    pub const HEAD: u8 = 3;
    pub const UPPER_ARM_L: u8 = 4;
    pub const LOWER_ARM_L: u8 = 5;
    pub const UPPER_ARM_R: u8 = 6;
    pub const LOWER_ARM_R: u8 = 7;
    pub const UPPER_LEG_L: u8 = 8;
    pub const LOWER_LEG_L: u8 = 9;
    pub const UPPER_LEG_R: u8 = 10;
    pub const LOWER_LEG_R: u8 = 11;
    pub const COUNT: usize = 12;
}

/// Names of the clips made by [`humanoid_clips`].
pub mod clip {
    pub const IDLE: &str = "idle";
    pub const WALK: &str = "walk";
    pub const RUN: &str = "run";
    pub const WAVE: &str = "wave";
}

/// Ground covered by one walk cycle, as a fraction of body height. Divide
/// movement speed by this (times height) to get cycles per second.
pub const WALK_STRIDE: f32 = 0.92;
/// Ground covered by one run cycle, as a fraction of body height.
pub const RUN_STRIDE: f32 = 1.45;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hair {
    Bald,
    Short,
    Long,
    Spiky,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hat {
    None,
    /// A tall pointed hat with a brim.
    Wizard,
    /// A rounded metal helmet.
    Helmet,
    /// A wide straw hat.
    Straw,
    /// A simple cloth hood.
    Hood,
}

/// Everything that distinguishes one humanoid from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanoidStyle {
    /// Height in world units (tiles); 1.75 is an average adult.
    pub height: f32,
    /// Width multiplier: below 1 is slight, above 1 is stocky.
    pub build: f32,
    pub skin: Color,
    pub hair_color: Color,
    pub hair: Hair,
    pub beard: bool,
    pub shirt: Color,
    /// Sleeves reach the wrist rather than the elbow.
    pub long_sleeves: bool,
    pub trousers: Color,
    pub boots: Color,
    pub belt: Color,
    pub hat: Hat,
    pub hat_color: Color,
    /// A cape hanging from the shoulders.
    pub cape: Option<Color>,
}

impl Default for HumanoidStyle {
    fn default() -> Self {
        HumanoidStyle {
            height: 1.75,
            build: 1.0,
            skin: hex(0xd9a47a),
            hair_color: hex(0x4a2f1b),
            hair: Hair::Short,
            beard: false,
            shirt: hex(0x3f6fb5),
            long_sleeves: false,
            trousers: hex(0x5b4a36),
            boots: hex(0x3a2a1c),
            belt: hex(0x2a1d12),
            hat: Hat::None,
            hat_color: hex(0x3b3f8f),
            cape: None,
        }
    }
}

impl HumanoidStyle {
    /// A random but plausible villager.
    pub fn random(rng: &mut Rng) -> Self {
        const SKIN: [u32; 6] = [0xf0c8a0, 0xe0ac7e, 0xd9a47a, 0xb9794c, 0x8d5a34, 0x5e3b22];
        const HAIR: [u32; 7] = [0x1c1512, 0x4a2f1b, 0x7a4a22, 0xb8862f, 0xd8c078, 0x8a2f18, 0x9a9a9a];
        const CLOTH: [u32; 12] = [
            0x3f6fb5, 0xa83a32, 0x3f8f4a, 0x8a5cb0, 0xc9a23a, 0x5a6470, 0xd0c8b8, 0x7a4a2a, 0x2f7f86, 0xb5622f,
            0x40454f, 0x9c3f6c,
        ];
        const LEGS: [u32; 6] = [0x5b4a36, 0x3a3f4a, 0x6b6250, 0x2f3b2f, 0x4a2f2a, 0x70685a];
        let hat = match rng.below(12) {
            0 => Hat::Wizard,
            1 => Hat::Helmet,
            2 | 3 => Hat::Straw,
            4 => Hat::Hood,
            _ => Hat::None,
        };
        let shirt = hex(*rng.pick(&CLOTH));
        HumanoidStyle {
            height: rng.range(1.58, 1.9),
            build: rng.range(0.88, 1.18),
            skin: hex(*rng.pick(&SKIN)),
            hair_color: hex(*rng.pick(&HAIR)),
            hair: *rng.pick(&[Hair::Short, Hair::Short, Hair::Long, Hair::Spiky, Hair::Bald]),
            beard: rng.chance(0.25),
            shirt,
            long_sleeves: rng.chance(0.5),
            trousers: hex(*rng.pick(&LEGS)),
            boots: hex(*rng.pick(&[0x3a2a1c, 0x1f1a16, 0x5a4630])),
            belt: hex(*rng.pick(&[0x2a1d12, 0x1a1a1a, 0x6a4a22])),
            hat,
            hat_color: match hat {
                Hat::Wizard => hex(*rng.pick(&[0x3b3f8f, 0x6a2f8a, 0x8a2a2a, 0x2a6a4a])),
                Hat::Helmet => hex(*rng.pick(&[0x8a9098, 0x6a5a3a, 0xa8a8b0])),
                Hat::Straw => hex(0xd2b660),
                _ => shirt.scale(0.8),
            },
            cape: rng.chance(0.15).then(|| hex(*rng.pick(&CLOTH))),
        }
    }
}

/// Builds the humanoid skeleton for a body of the given height.
pub fn humanoid_skeleton(height: f32) -> Skeleton {
    let h = height;
    let mut s = Skeleton::new();
    let root = s.add("root", None, Vec3::ZERO);
    let hips = s.add("hips", Some(root), vec3(0.0, 0.50 * h, 0.0));
    let chest = s.add("chest", Some(hips), vec3(0.0, 0.12 * h, 0.0));
    s.add("head", Some(chest), vec3(0.0, 0.24 * h, 0.0));
    let ual = s.add("upper_arm_l", Some(chest), vec3(0.2 * h, 0.2 * h, 0.0));
    s.add("lower_arm_l", Some(ual), vec3(0.0, -0.17 * h, 0.0));
    let uar = s.add("upper_arm_r", Some(chest), vec3(-0.2 * h, 0.2 * h, 0.0));
    s.add("lower_arm_r", Some(uar), vec3(0.0, -0.17 * h, 0.0));
    let ull = s.add("upper_leg_l", Some(hips), vec3(0.075 * h, -0.02 * h, 0.0));
    s.add("lower_leg_l", Some(ull), vec3(0.0, -0.23 * h, 0.0));
    let ulr = s.add("upper_leg_r", Some(hips), vec3(-0.075 * h, -0.02 * h, 0.0));
    s.add("lower_leg_r", Some(ulr), vec3(0.0, -0.23 * h, 0.0));
    debug_assert_eq!(s.len(), bone::COUNT);
    s
}

/// Builds the skinned mesh for a humanoid.
pub fn build_humanoid(style: &HumanoidStyle) -> SkinnedMesh {
    let h = style.height;
    // Widths scale with build; depths a little less so.
    let w = h * style.build;
    let d = h * (0.5 + 0.5 * style.build);
    let mut b = MeshBuilder::new();
    let v = |x: f32, z: f32| vec2(x, z);

    // --- Legs ---
    for (side, upper, lower) in [
        (1.0, bone::UPPER_LEG_L, bone::LOWER_LEG_L),
        (-1.0, bone::UPPER_LEG_R, bone::LOWER_LEG_R),
    ] {
        let x = side * 0.075 * h;
        b.bone(lower).color(style.boots);
        // Foot and boot shaft.
        b.tapered_box(0.0, v(x, 0.022 * d), v(0.046 * w, 0.078 * d), 0.065 * h, v(x, 0.016 * d), v(0.044 * w, 0.068 * d));
        b.tapered_box(0.065 * h, v(x, 0.0), v(0.043 * w, 0.048 * d), 0.15 * h, v(x, 0.0), v(0.047 * w, 0.052 * d));
        b.color(style.trousers);
        b.tapered_box(0.15 * h, v(x, 0.0), v(0.044 * w, 0.049 * d), 0.255 * h, v(x, 0.0), v(0.052 * w, 0.057 * d));
        b.bone(upper);
        b.tapered_box(0.245 * h, v(x, 0.0), v(0.053 * w, 0.058 * d), 0.5 * h, v(x, 0.0), v(0.066 * w, 0.07 * d));
    }

    // --- Pelvis and belt ---
    b.bone(bone::HIPS).color(style.trousers);
    b.tapered_box(0.44 * h, v(0.0, 0.0), v(0.13 * w, 0.074 * d), 0.6 * h, v(0.0, 0.0), v(0.125 * w, 0.072 * d));
    b.color(style.belt);
    b.tapered_box(0.595 * h, v(0.0, 0.0), v(0.131 * w, 0.078 * d), 0.63 * h, v(0.0, 0.0), v(0.131 * w, 0.078 * d));

    // --- Torso ---
    b.bone(bone::CHEST).color(style.shirt);
    b.tapered_box(0.62 * h, v(0.0, 0.0), v(0.124 * w, 0.072 * d), 0.8 * h, v(0.0, 0.0), v(0.165 * w, 0.088 * d));
    b.tapered_box(0.8 * h, v(0.0, 0.0), v(0.165 * w, 0.088 * d), 0.86 * h, v(0.0, 0.0), v(0.085 * w, 0.06 * d));
    // Neck.
    b.color(style.skin);
    b.tapered_box(0.85 * h, v(0.0, 0.0), v(0.036 * w, 0.038 * d), 0.89 * h, v(0.0, 0.0), v(0.036 * w, 0.038 * d));

    if let Some(cape) = style.cape {
        b.color(cape).two_sided(true);
        let (top, bottom) = (0.855 * h, 0.3 * h);
        let z0 = -0.092 * d;
        let z1 = -0.16 * d;
        b.quad(
            vec3(-0.13 * w, top, z0),
            vec3(0.13 * w, top, z0),
            vec3(0.17 * w, bottom, z1),
            vec3(-0.17 * w, bottom, z1),
        );
        b.two_sided(false);
    }

    // --- Arms ---
    for (side, upper, lower) in [
        (1.0, bone::UPPER_ARM_L, bone::LOWER_ARM_L),
        (-1.0, bone::UPPER_ARM_R, bone::LOWER_ARM_R),
    ] {
        let x = side * 0.2 * h;
        b.bone(upper).color(style.shirt);
        b.tapered_box(0.645 * h, v(x, 0.0), v(0.037 * w, 0.042 * d), 0.85 * h, v(x - side * 0.006 * h, 0.0), v(0.044 * w, 0.05 * d));
        b.bone(lower).color(if style.long_sleeves { style.shirt } else { style.skin });
        b.tapered_box(0.505 * h, v(x, 0.0), v(0.031 * w, 0.035 * d), 0.655 * h, v(x, 0.0), v(0.036 * w, 0.041 * d));
        // Hand.
        b.color(style.skin);
        b.tapered_box(0.44 * h, v(x, 0.004 * d), v(0.026 * w, 0.036 * d), 0.505 * h, v(x, 0.0), v(0.032 * w, 0.04 * d));
    }

    // --- Head ---
    b.bone(bone::HEAD).color(style.skin);
    let (jaw, brow, crown) = (0.885 * h, 0.94 * h, 1.0 * h);
    b.tapered_box(jaw, v(0.0, 0.004 * d), v(0.052 * w, 0.058 * d), brow, v(0.0, 0.0), v(0.066 * w, 0.07 * d));
    b.tapered_box(brow, v(0.0, 0.0), v(0.066 * w, 0.07 * d), crown, v(0.0, 0.0), v(0.06 * w, 0.064 * d));
    // Eyes: two dark flecks on the face.
    b.color(hex(0x1a1410));
    for side in [1.0, -1.0] {
        let x = side * 0.028 * w;
        let z = 0.07 * d;
        b.cuboid(vec3(x - 0.009 * w, 0.938 * h, z - 0.004 * d), vec3(x + 0.009 * w, 0.956 * h, z + 0.003 * d));
    }
    // Nose.
    b.color(style.skin.scale(0.9));
    b.tapered_box(0.912 * h, v(0.0, 0.074 * d), v(0.011 * w, 0.01 * d), 0.94 * h, v(0.0, 0.07 * d), v(0.007 * w, 0.006 * d));
    if style.beard {
        b.color(style.hair_color);
        b.tapered_box(0.865 * h, v(0.0, 0.03 * d), v(0.036 * w, 0.03 * d), 0.915 * h, v(0.0, 0.012 * d), v(0.062 * w, 0.064 * d));
    }

    let hat_covers_hair = matches!(style.hat, Hat::Helmet | Hat::Hood);
    if !hat_covers_hair {
        b.color(style.hair_color);
        match style.hair {
            Hair::Bald => {}
            Hair::Short => {
                b.tapered_box(0.965 * h, v(0.0, -0.006 * d), v(0.07 * w, 0.072 * d), 1.016 * h, v(0.0, -0.004 * d), v(0.058 * w, 0.06 * d));
                b.tapered_box(0.92 * h, v(0.0, -0.05 * d), v(0.07 * w, 0.028 * d), 0.97 * h, v(0.0, -0.05 * d), v(0.07 * w, 0.028 * d));
            }
            Hair::Long => {
                b.tapered_box(0.965 * h, v(0.0, -0.006 * d), v(0.072 * w, 0.074 * d), 1.018 * h, v(0.0, -0.004 * d), v(0.06 * w, 0.062 * d));
                b.tapered_box(0.8 * h, v(0.0, -0.062 * d), v(0.062 * w, 0.022 * d), 0.97 * h, v(0.0, -0.048 * d), v(0.074 * w, 0.032 * d));
            }
            Hair::Spiky => {
                b.tapered_box(0.965 * h, v(0.0, -0.006 * d), v(0.07 * w, 0.072 * d), 1.005 * h, v(0.0, -0.004 * d), v(0.062 * w, 0.064 * d));
                for (i, (x, z)) in [(0.0, 0.03), (-0.035, 0.0), (0.035, 0.0), (0.0, -0.035), (-0.03, -0.04), (0.03, 0.035)]
                    .into_iter()
                    .enumerate()
                {
                    let tip = vec3(x * w * 1.3, (1.05 + 0.008 * (i % 3) as f32) * h, z * d * 1.3);
                    b.pyramid(vec3(x * w, 1.0 * h, z * d), vec2(0.026 * w, 0.026 * d), tip);
                }
            }
        }
    }

    b.color(style.hat_color);
    match style.hat {
        Hat::None => {}
        Hat::Wizard => {
            let y = 0.99 * h;
            b.prism(8, vec3(0.0, y, 0.0), 0.15 * h, vec3(0.0, y + 0.012 * h, 0.0), 0.15 * h, true);
            b.prism(8, vec3(0.0, y + 0.012 * h, 0.0), 0.075 * h, vec3(0.0, y + 0.11 * h, -0.01 * h), 0.045 * h, false);
            b.cone(8, vec3(0.0, y + 0.11 * h, -0.01 * h), 0.045 * h, vec3(0.0, y + 0.24 * h, -0.05 * h));
        }
        Hat::Helmet => {
            b.tapered_box(0.955 * h, v(0.0, 0.0), v(0.074 * w, 0.078 * d), 1.005 * h, v(0.0, 0.0), v(0.07 * w, 0.074 * d));
            b.tapered_box(1.005 * h, v(0.0, 0.0), v(0.07 * w, 0.074 * d), 1.035 * h, v(0.0, 0.0), v(0.04 * w, 0.044 * d));
            // Neck guard.
            b.tapered_box(0.9 * h, v(0.0, -0.05 * d), v(0.074 * w, 0.03 * d), 0.96 * h, v(0.0, -0.05 * d), v(0.074 * w, 0.03 * d));
        }
        Hat::Straw => {
            let y = 0.985 * h;
            b.prism(10, vec3(0.0, y, 0.0), 0.19 * h, vec3(0.0, y + 0.02 * h, 0.0), 0.09 * h, true);
            b.prism(10, vec3(0.0, y + 0.02 * h, 0.0), 0.08 * h, vec3(0.0, y + 0.065 * h, 0.0), 0.05 * h, true);
        }
        Hat::Hood => {
            b.tapered_box(0.9 * h, v(0.0, -0.012 * d), v(0.076 * w, 0.074 * d), 1.0 * h, v(0.0, -0.008 * d), v(0.074 * w, 0.078 * d));
            b.tapered_box(1.0 * h, v(0.0, -0.008 * d), v(0.074 * w, 0.078 * d), 1.03 * h, v(0.0, -0.02 * d), v(0.045 * w, 0.05 * d));
        }
    }

    b.build_skinned()
}

/// Builds the standard humanoid clips: idle, walk, run and wave.
pub fn humanoid_clips(skeleton: &Skeleton, height: f32) -> Vec<Clip> {
    use bone::*;
    let h = height;

    let idle = Clip::from_fn(clip::IDLE, skeleton, 3.2, true, 8, move |p, o| {
        let a = p * TAU;
        let breath = a.sin();
        o.translate(HIPS, vec3(0.0, -0.004 * h + breath * 0.003 * h, 0.0));
        o.rotate(CHEST, 0.02 + breath * 0.012, 0.0, 0.0);
        o.rotate(HEAD, -0.01 - breath * 0.008, (a).sin() * 0.05, 0.0);
        o.rotate(UPPER_ARM_L, 0.03 + breath * 0.015, 0.0, 0.07 + breath * 0.012);
        o.rotate(UPPER_ARM_R, 0.03 + breath * 0.015, 0.0, -0.07 - breath * 0.012);
        o.rotate(LOWER_ARM_L, -0.12, 0.0, 0.0);
        o.rotate(LOWER_ARM_R, -0.12, 0.0, 0.0);
        o.rotate(UPPER_LEG_L, 0.0, 0.0, 0.025);
        o.rotate(UPPER_LEG_R, 0.0, 0.0, -0.025);
    });

    // A gait: legs swing in opposition, knees fold while a leg swings
    // forward, arms counter-swing, and the body bobs twice per cycle.
    let gait = move |name: &'static str, duration: f32, leg: f32, knee: f32, arm: f32, elbow: f32, bob: f32, lean: f32| {
        Clip::from_fn(name, skeleton, duration, true, 16, move |p, o| {
            let a = p * TAU;
            let (s, c) = a.sin_cos();
            o.translate(HIPS, vec3(0.0, (2.0 * a).cos() * bob * h - bob * h, 0.0));
            o.rotate(HIPS, lean * 0.3, -s * 0.06, 0.0);
            o.rotate(CHEST, lean * 0.7, s * 0.14, 0.0);
            o.rotate(HEAD, -lean * 0.6, -s * 0.06, 0.0);
            // Negative pitch swings a limb forward.
            o.rotate(UPPER_LEG_L, -s * leg - lean * 0.3, 0.0, 0.0);
            o.rotate(UPPER_LEG_R, s * leg - lean * 0.3, 0.0, 0.0);
            o.rotate(LOWER_LEG_L, 0.08 + c.max(0.0).powf(0.8) * knee, 0.0, 0.0);
            o.rotate(LOWER_LEG_R, 0.08 + (-c).max(0.0).powf(0.8) * knee, 0.0, 0.0);
            o.rotate(UPPER_ARM_L, s * arm, 0.0, 0.06);
            o.rotate(UPPER_ARM_R, -s * arm, 0.0, -0.06);
            o.rotate(LOWER_ARM_L, -elbow - (-s).max(0.0) * elbow * 0.6, 0.0, 0.0);
            o.rotate(LOWER_ARM_R, -elbow - s.max(0.0) * elbow * 0.6, 0.0, 0.0);
        })
    };
    let walk = gait(clip::WALK, 1.0, 0.5, 0.85, 0.42, 0.22, 0.012, 0.05);
    let run = gait(clip::RUN, 1.0, 0.85, 1.55, 0.95, 1.0, 0.028, 0.2);

    let wave = Clip::from_fn(clip::WAVE, skeleton, 1.8, false, 24, move |p, o| {
        let raise = smoothstep(0.0, 0.2, p) * (1.0 - smoothstep(0.82, 1.0, p));
        let shake = (p * TAU * 3.5).sin() * raise;
        o.rotate(CHEST, 0.02, -0.08 * raise, 0.03 * raise);
        o.rotate(HEAD, -0.03 * raise, -0.12 * raise, 0.0);
        // Raise the right arm out and up, then wave the forearm.
        o.rotate(UPPER_ARM_R, 0.03, 0.0, -0.07 - 2.2 * raise);
        o.rotate(LOWER_ARM_R, -0.12 * (1.0 - raise), 0.0, (-0.5 + shake * 0.45) * raise);
        o.rotate(UPPER_ARM_L, 0.03, 0.0, 0.07);
        o.rotate(LOWER_ARM_L, -0.12, 0.0, 0.0);
    });

    vec![idle, walk, run, wave]
}

/// Builds a complete humanoid rig (skeleton and clips) for a body height.
pub fn humanoid_rig(height: f32) -> Rig {
    let skeleton = humanoid_skeleton(height);
    let clips = humanoid_clips(&skeleton, height);
    Rig { skeleton, clips }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::Animator;
    use std::sync::Arc;

    #[test]
    fn humanoid_stands_on_the_ground_at_its_height() {
        for style in [
            HumanoidStyle::default(),
            HumanoidStyle {
                height: 1.2,
                build: 1.3,
                hat: Hat::Helmet,
                cape: Some(hex(0xaa2222)),
                beard: true,
                ..Default::default()
            },
        ] {
            let mesh = build_humanoid(&style);
            let b = mesh.bounds();
            assert!(b.min.y.abs() < 1e-4, "feet at {}", b.min.y);
            assert!(b.max.y > style.height * 0.98 && b.max.y < style.height * 1.1);
            assert!(b.max.x - b.min.x < style.height * 0.7);
            assert!(mesh.triangle_count() > 150 && mesh.triangle_count() < 900);
            assert!(mesh.vertices.iter().all(|v| (v.bone[0] as usize) < bone::COUNT));
        }
    }

    #[test]
    fn every_bone_has_geometry_except_the_root() {
        let mesh = build_humanoid(&HumanoidStyle::default());
        for b in 1..bone::COUNT as u8 {
            assert!(mesh.vertices.iter().any(|v| v.bone[0] == b), "bone {b} is unused");
        }
    }

    #[test]
    fn random_styles_differ_and_build() {
        let mut rng = Rng::new(5);
        let a = HumanoidStyle::random(&mut rng);
        let b = HumanoidStyle::random(&mut rng);
        assert_ne!(a, b);
        for _ in 0..40 {
            let s = HumanoidStyle::random(&mut rng);
            assert!(build_humanoid(&s).triangle_count() > 150);
        }
    }

    #[test]
    fn gaits_keep_feet_near_the_ground_and_alternate() {
        let rig = Arc::new(humanoid_rig(1.75));
        let skeleton = rig.skeleton.clone();
        let mut anim = Animator::new(rig);
        for name in [clip::WALK, clip::RUN] {
            assert!(anim.play(name, 0.0));
            let mut left_forward = 0;
            let mut right_forward = 0;
            for i in 0..40 {
                anim.update(if i == 0 { 0.0 } else { 1.0 / 40.0 });
                let mut g = Vec::new();
                skeleton.global_transforms(anim.pose(), &mut g);
                // Ankles: the lower-leg joint is the knee; the foot hangs
                // 0.25 heights below it.
                let foot = |b: u8| g[b as usize].transform_point3(vec3(0.0, -0.25 * 1.75, 0.0));
                let (l, r) = (foot(bone::LOWER_LEG_L), foot(bone::LOWER_LEG_R));
                assert!(l.y > -0.12 && r.y > -0.12, "{name}: foot sinks to {} / {}", l.y, r.y);
                assert!(l.y < 0.9 && r.y < 0.9);
                if l.z > r.z + 0.1 {
                    left_forward += 1;
                }
                if r.z > l.z + 0.1 {
                    right_forward += 1;
                }
            }
            assert!(left_forward > 8 && right_forward > 8, "{name}: {left_forward}/{right_forward}");
        }
    }

    #[test]
    fn wave_raises_the_right_hand_above_the_head() {
        let rig = Arc::new(humanoid_rig(1.75));
        let skeleton = rig.skeleton.clone();
        let mut anim = Animator::new(rig);
        anim.play(clip::WAVE, 0.0);
        anim.update(0.9);
        let mut g = Vec::new();
        skeleton.global_transforms(anim.pose(), &mut g);
        let hand = g[bone::LOWER_ARM_R as usize].transform_point3(vec3(0.0, -0.2 * 1.75, 0.0));
        assert!(hand.y > 1.6, "hand at {hand}");
        assert!(hand.x < -0.2, "the right hand is on the -X side: {hand}");
        anim.update(5.0);
        assert!(anim.is_finished());
    }
}
