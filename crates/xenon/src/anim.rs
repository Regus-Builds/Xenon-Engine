//! Skeletal animation: skeletons, keyframe clips and a cross-fading player.
//!
//! Characters use *rigid* skinning - every vertex follows exactly one bone -
//! which is both cheap and the right look for chunky low-poly models.
//!
//! Clips store rotations (and optional offsets) *relative to the rest pose*,
//! so one walk cycle drives skeletons of any proportions.

use crate::math::*;
use std::sync::Arc;

/// Translation and rotation of a bone relative to its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneTransform {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl BoneTransform {
    pub const IDENTITY: BoneTransform = BoneTransform {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    pub fn from_translation(translation: Vec3) -> Self {
        BoneTransform {
            translation,
            rotation: Quat::IDENTITY,
        }
    }

    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.translation)
    }

    /// Blends towards `other` by `t` (0 = self, 1 = other).
    pub fn blend(self, other: BoneTransform, t: f32) -> BoneTransform {
        BoneTransform {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(other.rotation, t),
        }
    }
}

impl Default for BoneTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// One joint of a skeleton.
#[derive(Clone, Debug)]
pub struct Bone {
    pub name: &'static str,
    /// Index of the parent bone; parents always come before children.
    pub parent: Option<u8>,
    /// Position of the joint relative to its parent in the rest pose.
    pub rest: BoneTransform,
}

/// A hierarchy of bones in their rest (bind) pose.
#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    bones: Vec<Bone>,
    /// Model-space transform of each bone in the rest pose.
    rest_global: Vec<Mat4>,
    inverse_bind: Vec<Mat4>,
}

impl Skeleton {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a bone and returns its index. `offset` is the joint position
    /// relative to the parent joint.
    pub fn add(&mut self, name: &'static str, parent: Option<u8>, offset: Vec3) -> u8 {
        assert!(self.bones.len() < crate::render::MAX_BONES, "too many bones");
        if let Some(p) = parent {
            assert!((p as usize) < self.bones.len(), "parent must be added first");
        }
        let rest = BoneTransform::from_translation(offset);
        let global = match parent {
            Some(p) => self.rest_global[p as usize] * rest.to_mat4(),
            None => rest.to_mat4(),
        };
        self.bones.push(Bone { name, parent, rest });
        self.rest_global.push(global);
        self.inverse_bind.push(global.inverse());
        (self.bones.len() - 1) as u8
    }

    pub fn len(&self) -> usize {
        self.bones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }

    pub fn bones(&self) -> &[Bone] {
        &self.bones
    }

    pub fn find(&self, name: &str) -> Option<u8> {
        self.bones.iter().position(|b| b.name == name).map(|i| i as u8)
    }

    /// Model-space position of a joint in the rest pose.
    pub fn rest_position(&self, bone: u8) -> Vec3 {
        self.rest_global[bone as usize].w_axis.truncate()
    }

    /// The rest pose as local transforms.
    pub fn rest_pose(&self) -> Pose {
        Pose {
            locals: self.bones.iter().map(|b| b.rest).collect(),
        }
    }

    /// Model-space bone transforms for a pose.
    pub fn global_transforms(&self, pose: &Pose, out: &mut Vec<Mat4>) {
        out.clear();
        for (i, bone) in self.bones.iter().enumerate() {
            let local = pose.locals[i].to_mat4();
            let global = match bone.parent {
                Some(p) => out[p as usize] * local,
                None => local,
            };
            out.push(global);
        }
    }

    /// Final skinning matrices for a pose: `world x bone x inverse bind`.
    pub fn skin_matrices(&self, pose: &Pose, world: Mat4, out: &mut Vec<Mat4>) {
        self.global_transforms(pose, out);
        for (m, inv) in out.iter_mut().zip(&self.inverse_bind) {
            *m = world * *m * *inv;
        }
    }
}

/// Local transforms for every bone of a skeleton.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pose {
    pub locals: Vec<BoneTransform>,
}

impl Pose {
    /// Blends towards `other` by `t`.
    pub fn blend(&mut self, other: &Pose, t: f32) {
        for (a, b) in self.locals.iter_mut().zip(&other.locals) {
            *a = a.blend(*b, t);
        }
    }
}

/// One keyframe: an offset from the rest pose.
#[derive(Clone, Copy, Debug)]
pub struct Key {
    pub time: f32,
    pub rotation: Quat,
    pub translation: Vec3,
}

/// The keyframes of one bone.
#[derive(Clone, Debug)]
pub struct Track {
    pub bone: u8,
    pub keys: Vec<Key>,
}

/// A named animation.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: &'static str,
    pub duration: f32,
    pub looping: bool,
    pub tracks: Vec<Track>,
}

/// Offsets for one instant of a procedurally described clip.
pub struct PoseOffsets {
    rotations: Vec<Quat>,
    translations: Vec<Vec3>,
    touched: Vec<bool>,
}

impl PoseOffsets {
    /// Rotates a bone away from its rest pose by Euler angles (radians):
    /// pitch about X, then yaw about Y, then roll about Z.
    pub fn rotate(&mut self, bone: u8, pitch: f32, yaw: f32, roll: f32) {
        let i = bone as usize;
        self.rotations[i] = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);
        self.touched[i] = true;
    }

    /// Moves a bone away from its rest position.
    pub fn translate(&mut self, bone: u8, offset: Vec3) {
        let i = bone as usize;
        self.translations[i] = offset;
        self.touched[i] = true;
    }
}

impl Clip {
    /// Builds a clip by sampling a function at `samples` evenly spaced
    /// moments. The function receives the phase (`0..1`) and describes the
    /// pose at that moment.
    pub fn from_fn(
        name: &'static str,
        skeleton: &Skeleton,
        duration: f32,
        looping: bool,
        samples: usize,
        f: impl Fn(f32, &mut PoseOffsets),
    ) -> Clip {
        let n = skeleton.len();
        let samples = samples.max(2);
        let mut tracks: Vec<Track> = (0..n)
            .map(|b| Track {
                bone: b as u8,
                keys: Vec::new(),
            })
            .collect();
        let mut touched_any = vec![false; n];
        // A looping clip's last key is its first key again, one period on.
        let count = if looping { samples + 1 } else { samples };
        for s in 0..count {
            let phase = if looping {
                (s % samples) as f32 / samples as f32
            } else {
                s as f32 / (samples - 1) as f32
            };
            let time = if looping {
                s as f32 / samples as f32 * duration
            } else {
                phase * duration
            };
            let mut offsets = PoseOffsets {
                rotations: vec![Quat::IDENTITY; n],
                translations: vec![Vec3::ZERO; n],
                touched: vec![false; n],
            };
            f(phase, &mut offsets);
            for b in 0..n {
                touched_any[b] |= offsets.touched[b];
                tracks[b].keys.push(Key {
                    time,
                    rotation: offsets.rotations[b],
                    translation: offsets.translations[b],
                });
            }
        }
        let tracks = tracks
            .into_iter()
            .zip(touched_any)
            .filter_map(|(t, used)| used.then_some(t))
            .collect();
        Clip {
            name,
            duration,
            looping,
            tracks,
        }
    }

    /// Writes the pose at `time` into `pose` (which must start as the
    /// skeleton's rest pose for bones this clip does not animate).
    pub fn sample(&self, skeleton: &Skeleton, time: f32, pose: &mut Pose) {
        let t = if self.looping {
            time.rem_euclid(self.duration.max(1e-6))
        } else {
            time.clamp(0.0, self.duration)
        };
        for track in &self.tracks {
            let keys = &track.keys;
            if keys.is_empty() {
                continue;
            }
            // Keys are evenly spaced, so the bracketing pair is direct.
            let last = keys.len() - 1;
            let (a, b, f) = if last == 0 || self.duration <= 0.0 {
                (0, 0, 0.0)
            } else {
                let x = (t / self.duration * last as f32).clamp(0.0, last as f32);
                let a = (x.floor() as usize).min(last - 1);
                (a, a + 1, x - a as f32)
            };
            let rest = skeleton.bones[track.bone as usize].rest;
            let rotation = keys[a].rotation.slerp(keys[b].rotation, f);
            let translation = keys[a].translation.lerp(keys[b].translation, f);
            pose.locals[track.bone as usize] = BoneTransform {
                translation: rest.translation + translation,
                rotation: rest.rotation * rotation,
            };
        }
    }
}

/// A skeleton together with the clips that animate it. Shared between all
/// characters of the same kind.
#[derive(Clone, Debug)]
pub struct Rig {
    pub skeleton: Skeleton,
    pub clips: Vec<Clip>,
}

impl Rig {
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }
}

/// Plays clips on one character, cross-fading between them.
#[derive(Clone, Debug)]
pub struct Animator {
    rig: Arc<Rig>,
    current: usize,
    time: f32,
    /// Playback rate multiplier.
    pub speed: f32,
    previous: Option<(usize, f32)>,
    fade: f32,
    fade_duration: f32,
    pose: Pose,
    scratch: Pose,
    matrices: Vec<Mat4>,
}

impl Animator {
    /// Starts playing the rig's first clip.
    pub fn new(rig: Arc<Rig>) -> Self {
        assert!(!rig.clips.is_empty(), "a rig needs at least one clip");
        let pose = rig.skeleton.rest_pose();
        Animator {
            rig,
            current: 0,
            time: 0.0,
            speed: 1.0,
            previous: None,
            fade: 0.0,
            fade_duration: 0.0,
            scratch: pose.clone(),
            pose,
            matrices: Vec::new(),
        }
    }

    pub fn rig(&self) -> &Arc<Rig> {
        &self.rig
    }

    /// Name of the clip being played.
    pub fn current(&self) -> &'static str {
        self.rig.clips[self.current].name
    }

    /// Switches to another clip, blending over `fade` seconds. Does nothing
    /// if that clip is already playing. Returns false for unknown names.
    pub fn play(&mut self, name: &str, fade: f32) -> bool {
        let Some(index) = self.rig.clip_index(name) else {
            return false;
        };
        if index != self.current {
            self.previous = (fade > 0.0).then_some((self.current, self.time));
            self.fade = 0.0;
            self.fade_duration = fade;
            // Keep the stride in step when swapping between looping gaits.
            let (old, new) = (&self.rig.clips[self.current], &self.rig.clips[index]);
            self.time = if old.looping && new.looping && old.duration > 0.0 {
                self.time.rem_euclid(old.duration) / old.duration * new.duration
            } else {
                0.0
            };
            self.current = index;
        }
        true
    }

    /// Restarts the current clip from the beginning.
    pub fn restart(&mut self) {
        self.time = 0.0;
    }

    /// True once a non-looping clip has reached its end.
    pub fn is_finished(&self) -> bool {
        let clip = &self.rig.clips[self.current];
        !clip.looping && self.time >= clip.duration
    }

    /// Position within the current clip, `0..1`.
    pub fn phase(&self) -> f32 {
        let clip = &self.rig.clips[self.current];
        if clip.duration <= 0.0 {
            0.0
        } else if clip.looping {
            self.time.rem_euclid(clip.duration) / clip.duration
        } else {
            (self.time / clip.duration).clamp(0.0, 1.0)
        }
    }

    /// Advances playback and recomputes the pose.
    pub fn update(&mut self, dt: f32) {
        let step = dt * self.speed;
        self.time += step;
        let rig = &self.rig;
        let clip = &rig.clips[self.current];
        if clip.looping && clip.duration > 0.0 {
            self.time = self.time.rem_euclid(clip.duration);
        }
        for (dst, bone) in self.pose.locals.iter_mut().zip(rig.skeleton.bones()) {
            *dst = bone.rest;
        }
        clip.sample(&rig.skeleton, self.time, &mut self.pose);

        if let Some((prev, prev_time)) = self.previous.as_mut() {
            self.fade += dt;
            if self.fade >= self.fade_duration {
                self.previous = None;
            } else {
                *prev_time += step;
                for (dst, bone) in self.scratch.locals.iter_mut().zip(rig.skeleton.bones()) {
                    *dst = bone.rest;
                }
                rig.clips[*prev].sample(&rig.skeleton, *prev_time, &mut self.scratch);
                let t = smoothstep(0.0, 1.0, self.fade / self.fade_duration);
                // Blend from the old pose towards the new one.
                self.scratch.blend(&self.pose, t);
                std::mem::swap(&mut self.pose, &mut self.scratch);
            }
        }
    }

    /// The current pose (local bone transforms).
    pub fn pose(&self) -> &Pose {
        &self.pose
    }

    /// Skinning matrices for drawing the character with the given world
    /// transform; pass them to `Frame::draw_skinned`.
    pub fn skin_matrices(&mut self, world: Mat4) -> &[Mat4] {
        self.rig.skeleton.skin_matrices(&self.pose, world, &mut self.matrices);
        &self.matrices
    }

    /// World transform of a bone, for attaching things (weapons, hats).
    pub fn bone_world(&self, bone: u8, world: Mat4) -> Mat4 {
        let mut globals = Vec::new();
        self.rig.skeleton.global_transforms(&self.pose, &mut globals);
        world * globals[bone as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm() -> Skeleton {
        let mut s = Skeleton::new();
        let root = s.add("root", None, vec3(0.0, 1.0, 0.0));
        let upper = s.add("upper", Some(root), vec3(0.5, 0.0, 0.0));
        s.add("lower", Some(upper), vec3(0.0, -0.5, 0.0));
        s
    }

    #[test]
    fn rest_pose_skins_to_identity() {
        let s = arm();
        assert_eq!(s.rest_position(2), vec3(0.5, 0.5, 0.0));
        let mut m = Vec::new();
        s.skin_matrices(&s.rest_pose(), Mat4::IDENTITY, &mut m);
        for mat in &m {
            assert!(mat.abs_diff_eq(Mat4::IDENTITY, 1e-5));
        }
    }

    #[test]
    fn rotating_a_parent_moves_its_children() {
        let s = arm();
        let mut pose = s.rest_pose();
        // Swing the upper arm 90 degrees about X: the forearm joint, which
        // hangs 0.5 below, ends up 0.5 behind (-Z).
        pose.locals[1].rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let mut g = Vec::new();
        s.global_transforms(&pose, &mut g);
        let p = g[2].w_axis.truncate();
        assert!(p.abs_diff_eq(vec3(0.5, 1.0, -0.5), 1e-5), "{p}");
        // A vertex bound to the forearm follows it.
        let mut m = Vec::new();
        s.skin_matrices(&pose, Mat4::IDENTITY, &mut m);
        let v = m[2].transform_point3(vec3(0.5, 0.0, 0.0));
        assert!(v.abs_diff_eq(vec3(0.5, 1.0, -1.0), 1e-5), "{v}");
    }

    fn swing(s: &Skeleton, name: &'static str, looping: bool, amount: f32) -> Clip {
        Clip::from_fn(name, s, 1.0, looping, 8, |phase, p| {
            p.rotate(1, (phase * std::f32::consts::TAU).sin() * amount, 0.0, 0.0);
        })
    }

    #[test]
    fn looping_clips_wrap_seamlessly() {
        let s = arm();
        let clip = swing(&s, "swing", true, 1.0);
        assert_eq!(clip.tracks.len(), 1, "only animated bones get tracks");
        let sample = |t: f32| {
            let mut pose = s.rest_pose();
            clip.sample(&s, t, &mut pose);
            pose.locals[1].rotation
        };
        assert!(sample(0.0).abs_diff_eq(sample(1.0), 1e-4));
        assert!(sample(0.999).abs_diff_eq(sample(0.0), 0.02));
        assert!(sample(0.25).abs_diff_eq(Quat::from_rotation_x(1.0), 1e-4));
        assert!(sample(2.25).abs_diff_eq(sample(0.25), 1e-4));
    }

    #[test]
    fn animator_crossfades_and_finishes() {
        let s = arm();
        let rig = Arc::new(Rig {
            clips: vec![swing(&s, "still", true, 0.0), swing(&s, "swing", true, 1.0), swing(&s, "once", false, 0.5)],
            skeleton: s,
        });
        let mut a = Animator::new(rig);
        assert_eq!(a.current(), "still");
        assert!(!a.play("missing", 0.1));
        a.update(0.25);
        assert!(a.pose().locals[1].rotation.abs_diff_eq(Quat::IDENTITY, 1e-5));

        // Half-way through the fade the pose is between the two clips.
        assert!(a.play("swing", 0.2));
        a.update(0.1);
        let angle = a.pose().locals[1].rotation.to_axis_angle().1;
        let full = {
            let mut b = a.clone();
            b.update(0.0);
            b.previous = None;
            b.update(0.0);
            b.pose().locals[1].rotation.to_axis_angle().1
        };
        assert!(angle > 0.05 && angle < full, "{angle} vs {full}");
        a.update(0.2);
        assert!(a.previous.is_none());

        a.play("once", 0.0);
        assert!(!a.is_finished());
        a.update(2.0);
        assert!(a.is_finished());
        assert_eq!(a.phase(), 1.0);
        assert_eq!(a.skin_matrices(Mat4::IDENTITY).len(), 3);
    }
}
