//! Procedural low-poly four-legged animals: skeleton, mesh and clips.
//!
//! The same recipe as [`crate::character`], applied to a different body
//! plan: a [`QuadrupedStyle`] gives the proportions and coat, and from it
//! come a skeleton, a mesh of tapered boxes bound one bone each, and a set
//! of generated clips. Presets cover sheep, cows, pigs, deer and wolves.
//!
//! The clips use the same names as the humanoid ones (`idle`, `walk`,
//! `run`), so an [`crate::actor::Character`] drives either kind of body;
//! pass it the [`quadruped_gait`] so that the legs keep pace with the
//! ground.
//!
//! Models stand on the origin facing `+Z`, with `+X` to their left.

use crate::actor::Gait;
use crate::anim::{Clip, Rig, Skeleton};
use crate::color::{hex, Color};
use crate::math::*;
use crate::mesh::{MeshBuilder, SkinnedMesh};
use std::f32::consts::{FRAC_PI_2, TAU};

/// Bone indices of the quadruped skeleton.
pub mod bone {
    pub const ROOT: u8 = 0;
    pub const BODY: u8 = 1;
    pub const NECK: u8 = 2;
    pub const HEAD: u8 = 3;
    pub const TAIL: u8 = 4;
    pub const FRONT_UPPER_L: u8 = 5;
    pub const FRONT_LOWER_L: u8 = 6;
    pub const FRONT_UPPER_R: u8 = 7;
    pub const FRONT_LOWER_R: u8 = 8;
    pub const HIND_UPPER_L: u8 = 9;
    pub const HIND_LOWER_L: u8 = 10;
    pub const HIND_UPPER_R: u8 = 11;
    pub const HIND_LOWER_R: u8 = 12;
    pub const COUNT: usize = 13;
}

/// Names of the clips made by [`quadruped_clips`].
pub mod clip {
    pub use crate::character::clip::{IDLE, RUN, WALK};
    /// Lowers the head to the ground for a while, then raises it again.
    pub const GRAZE: &str = "graze";
}

/// What grows on an animal's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Horns {
    None,
    /// Short horns pointing out and up, as on cattle.
    Stubs,
    /// Branching antlers.
    Antlers,
}

/// Proportions and colouring of a four-legged animal. Lengths are in tiles
/// (a person is about 1.75 tall), angles in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadrupedStyle {
    /// Height of the back above the ground.
    pub height: f32,
    /// Length of the body from chest to rump.
    pub length: f32,
    /// Width of the body.
    pub width: f32,
    /// Depth of the body from back to belly.
    pub depth: f32,
    /// Thickness of the legs.
    pub leg: f32,
    pub neck_length: f32,
    pub neck_thickness: f32,
    /// How steeply the neck rises above horizontal.
    pub neck_angle: f32,
    pub head_length: f32,
    pub head_width: f32,
    /// How far the nose points below horizontal.
    pub head_droop: f32,
    /// Width of the muzzle as a fraction of the skull: near 1 for the boxy
    /// face of a cow, about a half for the pointed face of a wolf.
    pub muzzle: f32,
    /// Length of the ears (zero for none).
    pub ear: f32,
    /// Pricked ears stand up; otherwise they stick out sideways.
    pub ears_pricked: bool,
    pub tail_length: f32,
    pub tail_thickness: f32,
    /// How far the tail hangs below horizontal (negative curls it up).
    pub tail_angle: f32,
    /// A darker tuft on the end of the tail.
    pub tail_tuft: bool,
    pub horns: Horns,
    /// Extra bulk around the body, for fleeces and thick coats.
    pub fleece: f32,
    pub coat: Color,
    pub belly: Color,
    /// Colour of the head.
    pub face: Color,
    /// Colour of the end of the muzzle.
    pub nose: Color,
    /// Colour of the lower legs.
    pub legs: Color,
    pub hooves: Color,
    pub horn_color: Color,
    /// Blotches of a second colour over the back, as on a dairy cow.
    pub patches: Option<Color>,
}

impl QuadrupedStyle {
    pub fn sheep() -> Self {
        QuadrupedStyle {
            height: 0.74,
            length: 0.92,
            width: 0.4,
            depth: 0.38,
            leg: 0.085,
            neck_length: 0.2,
            neck_thickness: 0.17,
            neck_angle: 0.75,
            head_length: 0.27,
            head_width: 0.17,
            head_droop: 0.4,
            muzzle: 0.72,
            ear: 0.1,
            ears_pricked: false,
            tail_length: 0.13,
            tail_thickness: 0.07,
            tail_angle: 1.1,
            tail_tuft: false,
            horns: Horns::None,
            fleece: 0.075,
            coat: hex(0xece6d6),
            belly: hex(0xd9d1bd),
            face: hex(0x3b3531),
            nose: hex(0x2a2522),
            legs: hex(0x3b3531),
            hooves: hex(0x1f1c1a),
            horn_color: hex(0xcfc6ae),
            patches: None,
        }
    }

    pub fn cow() -> Self {
        QuadrupedStyle {
            height: 1.32,
            length: 1.7,
            width: 0.62,
            depth: 0.64,
            leg: 0.13,
            neck_length: 0.4,
            neck_thickness: 0.32,
            neck_angle: 0.32,
            head_length: 0.5,
            head_width: 0.27,
            head_droop: 0.55,
            muzzle: 0.86,
            ear: 0.15,
            ears_pricked: false,
            tail_length: 0.72,
            tail_thickness: 0.045,
            tail_angle: 1.42,
            tail_tuft: true,
            horns: Horns::Stubs,
            fleece: 0.0,
            coat: hex(0xf1eee6),
            belly: hex(0xe2dccf),
            face: hex(0xf1eee6),
            nose: hex(0xd7a49b),
            legs: hex(0xe9e5dc),
            hooves: hex(0x2a2623),
            horn_color: hex(0xd9d2bd),
            patches: Some(hex(0x2b2724)),
        }
    }

    pub fn pig() -> Self {
        QuadrupedStyle {
            height: 0.6,
            length: 0.98,
            width: 0.42,
            depth: 0.42,
            leg: 0.09,
            neck_length: 0.1,
            neck_thickness: 0.32,
            neck_angle: 0.1,
            head_length: 0.34,
            head_width: 0.27,
            head_droop: 0.3,
            muzzle: 0.55,
            ear: 0.1,
            ears_pricked: true,
            tail_length: 0.13,
            tail_thickness: 0.03,
            tail_angle: -0.5,
            tail_tuft: false,
            horns: Horns::None,
            fleece: 0.0,
            coat: hex(0xe6aa9d),
            belly: hex(0xdc9d90),
            face: hex(0xe6aa9d),
            nose: hex(0xcf8a80),
            legs: hex(0xdc9d90),
            hooves: hex(0x6b4a44),
            horn_color: hex(0xffffff),
            patches: None,
        }
    }

    /// A stag; see [`QuadrupedStyle::doe`] for the hind.
    pub fn deer() -> Self {
        QuadrupedStyle {
            height: 1.08,
            length: 1.22,
            width: 0.36,
            depth: 0.42,
            leg: 0.07,
            neck_length: 0.48,
            neck_thickness: 0.17,
            neck_angle: 1.05,
            head_length: 0.34,
            head_width: 0.16,
            head_droop: 0.3,
            muzzle: 0.55,
            ear: 0.15,
            ears_pricked: true,
            tail_length: 0.14,
            tail_thickness: 0.07,
            tail_angle: 0.9,
            tail_tuft: false,
            horns: Horns::Antlers,
            fleece: 0.0,
            coat: hex(0xa8733f),
            belly: hex(0xe3d3b6),
            face: hex(0xa8733f),
            nose: hex(0x2a2220),
            legs: hex(0x8b5d31),
            hooves: hex(0x241f1c),
            horn_color: hex(0xd8c9a4),
            patches: None,
        }
    }

    pub fn doe() -> Self {
        QuadrupedStyle {
            height: 0.98,
            length: 1.12,
            horns: Horns::None,
            coat: hex(0xb58250),
            face: hex(0xb58250),
            ..Self::deer()
        }
    }

    pub fn wolf() -> Self {
        QuadrupedStyle {
            height: 0.8,
            length: 1.15,
            width: 0.3,
            depth: 0.36,
            leg: 0.072,
            neck_length: 0.28,
            neck_thickness: 0.22,
            neck_angle: 0.5,
            head_length: 0.35,
            head_width: 0.19,
            head_droop: 0.2,
            muzzle: 0.45,
            ear: 0.11,
            ears_pricked: true,
            tail_length: 0.52,
            tail_thickness: 0.09,
            tail_angle: 0.85,
            tail_tuft: false,
            horns: Horns::None,
            fleece: 0.02,
            coat: hex(0x7b7d80),
            belly: hex(0xbcb9b0),
            face: hex(0x86888a),
            nose: hex(0x1c1a1a),
            legs: hex(0x6c6e71),
            hooves: hex(0x2c2b2b),
            horn_color: hex(0xffffff),
            patches: None,
        }
    }

    /// Height of the joint where the legs meet the body.
    fn hip_height(&self) -> f32 {
        (self.height - self.depth * 0.6).max(self.height * 0.25)
    }

    /// Height of the top of the head when standing, for labels and picking.
    pub fn standing_height(&self) -> f32 {
        let (s, _) = self.neck_angle.sin_cos();
        (self.height - self.depth * 0.3 + s * self.neck_length + self.head_width * 0.6).max(self.height)
    }

    fn neck_pivot(&self) -> Vec3 {
        vec3(0.0, self.height - self.depth * 0.3, self.length * 0.5 - self.neck_thickness * 0.3)
    }

    fn head_pivot(&self) -> Vec3 {
        let (s, c) = self.neck_angle.sin_cos();
        self.neck_pivot() + vec3(0.0, s, c) * self.neck_length
    }

    fn tail_pivot(&self) -> Vec3 {
        vec3(0.0, self.height - self.depth * 0.15, -self.length * 0.5 - self.fleece * 0.5)
    }

    /// Where each leg stands: `(upper bone, lower bone, x, z)`.
    fn legs(&self) -> [(u8, u8, f32, f32); 4] {
        let x = (self.width * 0.5 - self.leg * 0.55).max(self.leg * 0.5);
        let z = self.length * 0.5 - self.leg;
        [
            (bone::FRONT_UPPER_L, bone::FRONT_LOWER_L, x, z),
            (bone::FRONT_UPPER_R, bone::FRONT_LOWER_R, -x, z),
            (bone::HIND_UPPER_L, bone::HIND_LOWER_L, x, -z),
            (bone::HIND_UPPER_R, bone::HIND_LOWER_R, -x, -z),
        ]
    }
}

/// Swing of the upper legs in the walk and the run, radians either way.
const WALK_SWING: f32 = 0.36;
const RUN_SWING: f32 = 0.68;

/// How far one cycle of each gait carries an animal of this build.
pub fn quadruped_gait(style: &QuadrupedStyle) -> Gait {
    // Each foot is planted for half a cycle, during which the body passes
    // over it by the chord its leg sweeps. A gallop adds time in the air.
    let leg = style.hip_height();
    Gait {
        walk_stride: 4.0 * leg * WALK_SWING.sin(),
        run_stride: 4.0 * leg * RUN_SWING.sin() * 1.35,
    }
}

/// Builds the skeleton for an animal of the given proportions.
pub fn quadruped_skeleton(style: &QuadrupedStyle) -> Skeleton {
    let mut s = Skeleton::new();
    let root = s.add("root", None, Vec3::ZERO);
    let body_at = vec3(0.0, style.height - style.depth * 0.5, 0.0);
    let body = s.add("body", Some(root), body_at);
    let neck = s.add("neck", Some(body), style.neck_pivot() - body_at);
    s.add("head", Some(neck), style.head_pivot() - style.neck_pivot());
    s.add("tail", Some(body), style.tail_pivot() - body_at);
    let hip = style.hip_height();
    const NAMES: [(&str, &str); 4] = [
        ("front_upper_l", "front_lower_l"),
        ("front_upper_r", "front_lower_r"),
        ("hind_upper_l", "hind_lower_l"),
        ("hind_upper_r", "hind_lower_r"),
    ];
    for ((upper_name, lower_name), (_, _, x, z)) in NAMES.into_iter().zip(style.legs()) {
        let upper = s.add(upper_name, Some(body), vec3(x, hip, z) - body_at);
        s.add(lower_name, Some(upper), vec3(0.0, -hip * 0.5, 0.0));
    }
    debug_assert_eq!(s.len(), bone::COUNT);
    s
}

/// A six-sided solid between two upright rectangles: one at depth `z0`
/// centred on `c0` (x, y) with half-size `h0`, the other at `z1`.
fn zbox(b: &mut MeshBuilder, z0: f32, c0: Vec2, h0: Vec2, z1: f32, c1: Vec2, h1: Vec2) {
    // A quarter turn about X lays a vertical tapered box along +Z.
    b.with(Mat4::from_rotation_x(FRAC_PI_2), |b| {
        b.tapered_box(z0, vec2(c0.x, -c0.y), h0, z1, vec2(c1.x, -c1.y), h1);
    });
}

/// A frame at `origin` whose Y axis points forwards and up by `elevation`
/// (so a tapered box built in it runs along that direction), with X still
/// to the animal's left. Its `+Z` is the underside.
fn along(origin: Vec3, elevation: f32) -> Mat4 {
    Mat4::from_translation(origin) * Mat4::from_rotation_x(FRAC_PI_2 - elevation)
}

/// Builds the skinned mesh for an animal.
pub fn build_quadruped(style: &QuadrupedStyle) -> SkinnedMesh {
    let s = style;
    let mut b = MeshBuilder::new();
    let v = vec2;
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let f = s.fleece;
    let mid = s.height - hd;
    let half_len = s.length * 0.5;

    // --- Body: rump, barrel and chest -------------------------------------
    b.bone(bone::BODY).color(s.coat);
    if f > 0.0 {
        b.jitter(0.05);
    }
    let first = b.vertex_count();
    let rings = [
        (-half_len - f, v(0.0, mid + hd * 0.06), v(hw * 0.8 + f * 0.6, hd * 0.82 + f * 0.6)),
        (-half_len * 0.55, v(0.0, mid), v(hw + f, hd + f)),
        (half_len * 0.45, v(0.0, mid - hd * 0.04), v(hw * 0.96 + f, hd * 1.02 + f)),
        (half_len + f, v(0.0, mid + hd * 0.1), v(hw * 0.74 + f * 0.6, hd * 0.8 + f * 0.6)),
    ];
    for pair in rings.windows(2) {
        let ((z0, c0, h0), (z1, c1, h1)) = (pair[0], pair[1]);
        zbox(&mut b, z0, c0, h0, z1, c1, h1);
    }
    b.recolor_facing(first, Vec3::NEG_Y, 0.7, s.belly);
    b.jitter(0.0);

    if let Some(patch) = s.patches {
        // Slabs standing just proud of the hide, draped over the back.
        b.color(patch);
        let skin = 0.006;
        for (z0, z1, drop, side) in [(-0.92, -0.45, 0.9, 0.0), (-0.2, 0.3, 1.25, 1.0), (0.42, 0.8, 0.7, -1.0)] {
            let (z0, z1) = (z0 * half_len, z1 * half_len);
            // `side` pushes a patch down one flank; zero drapes it evenly.
            let half_w = if side == 0.0 { hw * 0.9 + skin } else { hw * 0.5 + skin };
            let x = side * (hw * 0.5);
            let top = mid + hd * 1.02 + skin;
            let h = hd * drop * 0.5;
            zbox(&mut b, z0, v(x, top - h), v(half_w, h), z1, v(x, top - h), v(half_w, h));
        }
    }

    // --- Legs ---------------------------------------------------------------
    let hip = s.hip_height();
    let knee = hip * 0.5;
    let t = s.leg;
    let hoof = (t * 0.6).min(knee * 0.5);
    for (upper, lower, x, z) in s.legs() {
        b.bone(upper).color(s.coat);
        b.tapered_box(knee - t * 0.1, v(x, z), v(t * 0.5, t * 0.56), hip + hd * 0.3, v(x, z), v(t * 0.72, t * 0.9));
        b.bone(lower).color(s.legs);
        b.tapered_box(hoof, v(x, z), v(t * 0.4, t * 0.42), knee, v(x, z), v(t * 0.5, t * 0.56));
        b.color(s.hooves);
        b.tapered_box(0.0, v(x, z + t * 0.08), v(t * 0.5, t * 0.6), hoof, v(x, z), v(t * 0.44, t * 0.5));
    }

    // --- Neck ----------------------------------------------------------------
    let nt = s.neck_thickness * 0.5;
    b.bone(bone::NECK).color(s.coat);
    b.with(along(s.neck_pivot(), s.neck_angle), |b| {
        b.tapered_box(
            -nt * 1.2,
            v(0.0, nt * 0.2),
            v((nt * 1.15 + f * 0.7).min(hw * 0.9 + f), nt * 1.25 + f * 0.7),
            s.neck_length + nt * 0.3,
            v(0.0, 0.0),
            v(nt * 0.85 + f * 0.3, nt * 0.9 + f * 0.3),
        );
    });

    // --- Head ----------------------------------------------------------------
    // In this frame +Y runs down the nose, -Z is the top of the head.
    let hl = s.head_length;
    let (kw, kh) = (s.head_width * 0.5, s.head_width * 0.52);
    b.bone(bone::HEAD);
    b.with(along(s.head_pivot(), -s.head_droop), |b| {
        b.color(s.face);
        b.tapered_box(-0.28 * hl, v(0.0, 0.0), v(kw * 0.92, kh * 0.95), 0.42 * hl, v(0.0, 0.0), v(kw, kh));
        b.tapered_box(0.42 * hl, v(0.0, kh * 0.08), v(kw * (0.5 + 0.5 * s.muzzle), kh * 0.86), 0.9 * hl, v(0.0, kh * 0.2), v(kw * s.muzzle, kh * 0.62));
        b.color(s.nose);
        b.tapered_box(0.9 * hl, v(0.0, kh * 0.2), v(kw * s.muzzle, kh * 0.62), hl, v(0.0, kh * 0.24), v(kw * s.muzzle * 0.86, kh * 0.5));
        // Eyes.
        b.color(hex(0x15110f));
        for side in [1.0, -1.0] {
            let e = kw * 0.16;
            b.cuboid(
                vec3(side * kw * 0.98 - e * 0.4, 0.2 * hl - e, -kh * 0.45 - e),
                vec3(side * kw * 0.98 + e * 0.4, 0.2 * hl + e, -kh * 0.45 + e),
            );
        }
        // Ears and horns grow from the top of the skull: stand each one up
        // along -Z of the head, then lean it out to its side.
        let upright = |x: f32, y: f32, lean_out: f32, lean_back: f32| {
            Mat4::from_translation(vec3(x, y, -kh * 0.85))
                * Mat4::from_rotation_x(-FRAC_PI_2 - lean_back)
                * Mat4::from_rotation_z(-x.signum() * lean_out)
        };
        if s.ear > 0.0 {
            b.color(s.face.scale(0.92));
            for side in [1.0, -1.0] {
                let lean = if s.ears_pricked { 0.35 } else { 1.4 };
                let x = side * kw * if s.ears_pricked { 0.62 } else { 0.9 };
                b.with(upright(x, -0.12 * hl, lean, 0.15), |b| {
                    b.tapered_box(0.0, v(0.0, 0.0), v(s.ear * 0.3, s.ear * 0.1), s.ear * 0.55, v(0.0, 0.0), v(s.ear * 0.34, s.ear * 0.1));
                    b.tapered_box(s.ear * 0.55, v(0.0, 0.0), v(s.ear * 0.34, s.ear * 0.1), s.ear, v(0.0, 0.0), v(s.ear * 0.08, s.ear * 0.06));
                });
            }
        }
        b.color(s.horn_color);
        match s.horns {
            Horns::None => {}
            Horns::Stubs => {
                for side in [1.0, -1.0] {
                    let r = kw * 0.2;
                    b.with(upright(side * kw * 0.7, -0.2 * hl, 0.95, 0.0), |b| {
                        b.tapered_box(0.0, v(0.0, 0.0), v(r, r), kw * 0.9, v(0.0, 0.0), v(r * 0.75, r * 0.75));
                    });
                    b.with(upright(side * kw * 0.7, -0.2 * hl, 0.95, 0.0) * Mat4::from_translation(vec3(0.0, kw * 0.9, 0.0)) * Mat4::from_rotation_z(side * 0.8), |b| {
                        b.tapered_box(0.0, v(0.0, 0.0), v(r * 0.75, r * 0.75), kw * 0.75, v(0.0, 0.0), v(r * 0.2, r * 0.2));
                    });
                }
            }
            Horns::Antlers => {
                for side in [1.0, -1.0] {
                    let r = kw * 0.17;
                    let beam = hl * 1.25;
                    let base = upright(side * kw * 0.55, -0.18 * hl, 0.42, 0.35);
                    b.with(base, |b| {
                        b.tapered_box(0.0, v(0.0, 0.0), v(r, r), beam, v(0.0, 0.0), v(r * 0.45, r * 0.45));
                        // Tines branch forwards off the beam (+Z here is
                        // the way the animal faces).
                        for (at, len, tilt) in [(0.22, 0.42, 1.1), (0.52, 0.5, 0.95), (0.8, 0.36, 0.8)] {
                            b.with(Mat4::from_translation(vec3(0.0, beam * at, 0.0)) * Mat4::from_rotation_x(tilt), |b| {
                                b.tapered_box(0.0, v(0.0, 0.0), v(r * 0.7, r * 0.7), beam * len, v(0.0, 0.0), v(r * 0.25, r * 0.25));
                            });
                        }
                    });
                }
            }
        }
    });

    // --- Tail ----------------------------------------------------------------
    b.bone(bone::TAIL).color(s.coat.scale(0.96));
    let tt = s.tail_thickness * 0.5;
    // Pointing backwards and down by `tail_angle`.
    let tail = Mat4::from_translation(s.tail_pivot()) * Mat4::from_rotation_x(-FRAC_PI_2 - s.tail_angle);
    b.with(tail, |b| {
        let end = if s.tail_tuft { s.tail_length * 0.8 } else { s.tail_length };
        b.tapered_box(-tt, v(0.0, 0.0), v(tt, tt), end, v(0.0, 0.0), v(tt * 0.65, tt * 0.65));
        if s.tail_tuft {
            b.color(s.patches.unwrap_or(s.coat.scale(0.5)));
            b.tapered_box(end, v(0.0, 0.0), v(tt * 1.3, tt * 1.3), s.tail_length, v(0.0, 0.0), v(tt * 0.7, tt * 0.7));
        }
    });

    b.build_skinned()
}

/// Builds the standard quadruped clips: idle, walk, run and graze.
pub fn quadruped_clips(skeleton: &Skeleton, style: &QuadrupedStyle) -> Vec<Clip> {
    use bone::*;
    let h = style.height;
    // (upper, lower) for the left-hind, left-fore, right-hind and
    // right-fore legs: the order the feet fall in at a walk.
    const LEGS: [(u8, u8); 4] = [
        (HIND_UPPER_L, HIND_LOWER_L),
        (FRONT_UPPER_L, FRONT_LOWER_L),
        (HIND_UPPER_R, HIND_LOWER_R),
        (FRONT_UPPER_R, FRONT_LOWER_R),
    ];

    let idle = Clip::from_fn(clip::IDLE, skeleton, 4.0, true, 12, move |p, o| {
        let a = p * TAU;
        let breath = a.sin();
        o.translate(BODY, vec3(0.0, breath * 0.004 * h, 0.0));
        o.rotate(NECK, breath * 0.025, a.sin() * 0.07, 0.0);
        o.rotate(HEAD, -breath * 0.02, (a + 0.7).sin() * 0.12, 0.0);
        // The tail flicks a few times, then rests.
        let flick = (3.0 * a).sin() * smoothstep(0.55, 0.7, p) * (1.0 - smoothstep(0.85, 1.0, p));
        o.rotate(TAIL, 0.0, flick * 0.5, flick * 0.2);
    });

    // A leg swings back while planted and folds as it comes forward.
    let step = |o: &mut crate::anim::PoseOffsets, (upper, lower): (u8, u8), a: f32, swing: f32, fold: f32| {
        let (s, c) = a.sin_cos();
        // Negative pitch swings a limb forward.
        o.rotate(upper, -s * swing, 0.0, 0.0);
        o.rotate(lower, c.max(0.0).powf(0.8) * fold, 0.0, 0.0);
    };

    let walk = Clip::from_fn(clip::WALK, skeleton, 1.0, true, 16, move |p, o| {
        let a = p * TAU;
        for (i, leg) in LEGS.into_iter().enumerate() {
            step(o, leg, a - i as f32 * 0.25 * TAU, WALK_SWING, 0.7);
        }
        let bob = 0.008 * h;
        o.translate(BODY, vec3(0.0, (2.0 * a).cos() * bob - bob, 0.0));
        o.rotate(BODY, 0.0, 0.0, a.sin() * 0.02);
        o.rotate(NECK, (2.0 * a).sin() * 0.035, 0.0, 0.0);
        o.rotate(HEAD, -(2.0 * a).sin() * 0.03, 0.0, 0.0);
        o.rotate(TAIL, 0.0, a.sin() * 0.18, 0.0);
    });

    let run = Clip::from_fn(clip::RUN, skeleton, 1.0, true, 16, move |p, o| {
        let a = p * TAU;
        // A bounding gallop: the forelegs land almost together, then the
        // hind legs, with the back rocking between them.
        for (leg, lead) in [(LEGS[1], 0.0), (LEGS[3], 0.09), (LEGS[0], 0.5), (LEGS[2], 0.59)] {
            step(o, leg, a - lead * TAU, RUN_SWING, 1.15);
        }
        let rock = (a + 0.6).sin();
        let bob = 0.03 * h;
        o.translate(BODY, vec3(0.0, (a + 2.0).cos() * bob, 0.0));
        o.rotate(BODY, rock * 0.09, 0.0, 0.0);
        o.rotate(NECK, 0.12 - rock * 0.08, 0.0, 0.0);
        o.rotate(HEAD, -0.08, 0.0, 0.0);
        o.rotate(TAIL, -0.5 + rock * 0.15, 0.0, 0.0);
    });

    // Grazing: hang the head, swing the neck down until the nose is in the
    // grass, nibble, and come back up. Where neck and head together are too
    // short to get there the animal also bows a little, setting one
    // forefoot ahead and one back to drop its shoulders.
    let pivot = style.neck_pivot();
    let (neck_len, head_len) = (style.neck_length.max(1e-3), style.head_length);
    // Elevation of the head while grazing (nose well down) and the
    // steepest the neck goes, which keeps the head clear of the forelegs.
    const HANG: f32 = -1.25;
    const NECK_LOWEST: f32 = -1.05;
    let target = 0.1 * h;
    let hip = style.hip_height();
    let leg_z = style.legs()[0].3;
    let short = pivot.y + neck_len * NECK_LOWEST.sin() + head_len * HANG.sin() - target;
    let bow = (short.max(0.0) / style.length.max(1e-3)).min(0.1);
    let (neck_rest, head_rest) = (style.neck_angle, -style.head_droop);
    let graze = Clip::from_fn(clip::GRAZE, skeleton, 6.0, false, 36, move |p, o| {
        let lower = smoothstep(0.0, 0.16, p) * (1.0 - smoothstep(0.86, 1.0, p));
        let nibble = (p * TAU * 7.0).sin() * lower;
        // The body tips about its middle and sinks by as much as that
        // would lift the hind hips, so only the shoulders drop.
        let tip = bow * lower;
        let rise = leg_z * tip.sin();
        o.translate(BODY, vec3(0.0, -rise, 0.0));
        o.rotate(BODY, tip, 0.0, 0.0);
        // Hind legs stay upright; the forelegs straddle, one forward and
        // one back, which takes up the drop.
        let straddle = (1.0 - 2.0 * rise / hip).clamp(0.5, 1.0).acos();
        o.rotate(FRONT_UPPER_L, -tip - straddle, 0.0, 0.0);
        o.rotate(FRONT_UPPER_R, -tip + straddle, 0.0, 0.0);
        o.rotate(HIND_UPPER_L, -tip, 0.0, 0.0);
        o.rotate(HIND_UPPER_R, -tip, 0.0, 0.0);
        // Elevation the neck needs for the nose to arrive, from wherever
        // the shoulders now are. Positive pitch lowers, so each joint
        // turns by (rest elevation - new elevation), less its parent's turn.
        let shoulder = pivot.y - (pivot.z + leg_z) * tip.sin();
        let neck_down = ((target - shoulder - head_len * HANG.sin()) / neck_len)
            .clamp(-1.0, 1.0)
            .asin()
            .max(NECK_LOWEST);
        let neck_turn = (neck_rest - neck_down) * lower;
        let head_turn = (head_rest - HANG) * lower;
        o.rotate(NECK, neck_turn - tip + nibble * 0.03, 0.0, 0.0);
        o.rotate(HEAD, head_turn - neck_turn + nibble * 0.06, 0.0, 0.0);
        o.rotate(TAIL, 0.0, (p * TAU * 2.0).sin() * 0.25 * lower, 0.0);
    });

    vec![idle, walk, run, graze]
}

/// Builds a complete rig (skeleton and clips) for an animal.
pub fn quadruped_rig(style: &QuadrupedStyle) -> Rig {
    let skeleton = quadruped_skeleton(style);
    let clips = quadruped_clips(&skeleton, style);
    Rig { skeleton, clips }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::Animator;
    use std::sync::Arc;

    fn presets() -> [(&'static str, QuadrupedStyle); 6] {
        [
            ("sheep", QuadrupedStyle::sheep()),
            ("cow", QuadrupedStyle::cow()),
            ("pig", QuadrupedStyle::pig()),
            ("deer", QuadrupedStyle::deer()),
            ("doe", QuadrupedStyle::doe()),
            ("wolf", QuadrupedStyle::wolf()),
        ]
    }

    #[test]
    fn every_preset_builds_a_sensible_animal() {
        for (name, style) in presets() {
            let mesh = build_quadruped(&style);
            let b = mesh.bounds();
            assert!(b.min.y.abs() < 1e-3, "{name}: hooves at {}", b.min.y);
            assert!(b.max.y >= style.height * 0.98, "{name}: only {} tall", b.max.y);
            assert!(b.max.y < style.height * 2.2, "{name}: {} tall", b.max.y);
            // Longer than wide, nose in front, and symmetrical.
            assert!(b.max.z > style.length * 0.5, "{name}: no head in front");
            assert!(b.max.z - b.min.z > (b.max.x - b.min.x) * 1.5, "{name}: not long");
            assert!((b.max.x + b.min.x).abs() < 1e-3, "{name}: lopsided");
            let tris = mesh.triangle_count();
            assert!((150..1200).contains(&tris), "{name}: {tris} triangles");
            assert!(mesh.vertices.iter().all(|v| (v.bone[0] as usize) < bone::COUNT));
            for bone in 1..bone::COUNT as u8 {
                assert!(mesh.vertices.iter().any(|v| v.bone[0] == bone), "{name}: bone {bone} is unused");
            }
            assert!(style.standing_height() <= b.max.y + 0.3 && style.standing_height() >= style.height);
        }
    }

    #[test]
    fn skeleton_joints_sit_inside_the_body() {
        for (name, style) in presets() {
            let skeleton = quadruped_skeleton(&style);
            assert_eq!(skeleton.len(), bone::COUNT);
            let head = skeleton.rest_position(bone::HEAD);
            assert!(head.z > style.length * 0.4 && head.y > style.height * 0.5, "{name}: head joint at {head}");
            let tail = skeleton.rest_position(bone::TAIL);
            assert!(tail.z < -style.length * 0.4, "{name}: tail joint at {tail}");
            for (upper, lower) in [
                (bone::FRONT_UPPER_L, bone::FRONT_LOWER_L),
                (bone::HIND_UPPER_R, bone::HIND_LOWER_R),
            ] {
                let (hip, knee) = (skeleton.rest_position(upper), skeleton.rest_position(lower));
                assert!(hip.y > knee.y && knee.y > 0.05, "{name}: hip {hip}, knee {knee}");
                assert!((hip.xz() - knee.xz()).length() < 1e-5);
            }
            // Left is +X.
            assert!(skeleton.rest_position(bone::FRONT_UPPER_L).x > 0.0);
            assert!(skeleton.rest_position(bone::HIND_UPPER_R).x < 0.0);
        }
    }

    /// Positions of the four feet for the animator's current pose.
    fn feet(skeleton: &Skeleton, anim: &Animator, style: &QuadrupedStyle) -> [Vec3; 4] {
        let mut g = Vec::new();
        skeleton.global_transforms(anim.pose(), &mut g);
        let shin = vec3(0.0, -style.hip_height() * 0.5, 0.0);
        [bone::FRONT_LOWER_L, bone::FRONT_LOWER_R, bone::HIND_LOWER_L, bone::HIND_LOWER_R].map(|b| g[b as usize].transform_point3(shin))
    }

    #[test]
    fn gaits_keep_feet_near_the_ground_and_move_every_leg() {
        for (name, style) in presets() {
            let rig = Arc::new(quadruped_rig(&style));
            let skeleton = rig.skeleton.clone();
            let mut anim = Animator::new(rig);
            for clip_name in [clip::WALK, clip::RUN] {
                assert!(anim.play(clip_name, 0.0));
                let mut lo = [f32::MAX; 4];
                let mut hi = [f32::MIN; 4];
                let mut lowest = f32::MAX;
                for i in 0..48 {
                    anim.update(if i == 0 { 0.0 } else { 1.0 / 48.0 });
                    let f = feet(&skeleton, &anim, &style);
                    for k in 0..4 {
                        lo[k] = lo[k].min(f[k].z);
                        hi[k] = hi[k].max(f[k].z);
                        lowest = lowest.min(f[k].y);
                        assert!(f[k].y < style.height * 0.6, "{name} {clip_name}: foot flies to {}", f[k].y);
                    }
                }
                assert!(lowest > -0.12 * style.height, "{name} {clip_name}: a foot sinks to {lowest}");
                for k in 0..4 {
                    assert!(hi[k] - lo[k] > style.height * 0.15, "{name} {clip_name}: leg {k} barely moves");
                }
            }
        }
    }

    #[test]
    fn at_a_walk_the_feet_fall_one_after_another() {
        let style = QuadrupedStyle::cow();
        let rig = Arc::new(quadruped_rig(&style));
        let skeleton = rig.skeleton.clone();
        let mut anim = Animator::new(rig);
        anim.play(clip::WALK, 0.0);
        // The moment each foot is furthest forward, as a phase of the cycle.
        let mut best = [(f32::MIN, 0.0f32); 4];
        for i in 0..64 {
            anim.update(if i == 0 { 0.0 } else { 1.0 / 64.0 });
            let f = feet(&skeleton, &anim, &style);
            let rest = [style.legs()[0].3, style.legs()[1].3, style.legs()[2].3, style.legs()[3].3];
            for k in 0..4 {
                let reach = f[k].z - rest[k];
                if reach > best[k].0 {
                    best[k] = (reach, i as f32 / 64.0);
                }
            }
        }
        let mut phases: Vec<f32> = best.iter().map(|b| b.1).collect();
        phases.sort_by(|a, b| a.total_cmp(b));
        for pair in phases.windows(2) {
            assert!(pair[1] - pair[0] > 0.15, "two feet reach forward together: {phases:?}");
        }
    }

    #[test]
    fn grazing_lowers_the_nose_to_the_grass_and_ends() {
        for (name, style) in presets() {
            let rig = Arc::new(quadruped_rig(&style));
            let skeleton = rig.skeleton.clone();
            let mut anim = Animator::new(rig);
            let nose = |anim: &Animator| {
                let mut g = Vec::new();
                skeleton.global_transforms(anim.pose(), &mut g);
                let (s, c) = (-style.head_droop).sin_cos();
                g[bone::HEAD as usize].transform_point3(vec3(0.0, s, c) * style.head_length)
            };
            anim.play(clip::IDLE, 0.0);
            anim.update(0.0);
            let up = nose(&anim);
            assert!(anim.play(clip::GRAZE, 0.0));
            anim.update(3.0);
            let down = nose(&anim);
            assert!(down.y < up.y - style.neck_length * 0.5, "{name}: nose only drops from {} to {}", up.y, down.y);
            assert!(down.y < style.height * 0.45, "{name}: nose stays at {}", down.y);
            assert!(down.y > -0.1 * style.height, "{name}: nose digs to {}", down.y);
            assert!(!anim.is_finished());
            anim.update(10.0);
            assert!(anim.is_finished());
        }
    }

    #[test]
    fn strides_grow_with_the_animal_and_the_pace() {
        let (sheep, cow) = (quadruped_gait(&QuadrupedStyle::sheep()), quadruped_gait(&QuadrupedStyle::cow()));
        assert!(sheep.walk_stride > 0.3 && sheep.walk_stride < 1.2);
        assert!(cow.walk_stride > sheep.walk_stride);
        assert!(sheep.run_stride > sheep.walk_stride * 1.5);
        assert!(cow.run_stride > cow.walk_stride * 1.5);
    }
}
