//! Characters that live in the world: tile-based movement along paths and
//! the glue between movement, animation and drawing.
//!
//! Movement follows the classic MMO model: the world is a grid of tiles, a
//! character is told to walk to a tile, a path is found, and the character
//! glides smoothly from tile centre to tile centre along it.

use crate::anim::{Animator, Rig};
use crate::character::{clip, RUN_STRIDE, WALK_STRIDE};
use crate::math::*;
use crate::render::{Frame, SkinnedMeshId};
use crate::world::nav::PathOptions;
use crate::world::Terrain;
use std::collections::VecDeque;
use std::sync::Arc;

/// Moves a point across the terrain from tile to tile.
#[derive(Clone, Debug)]
pub struct Mover {
    /// World position (on the ground).
    pub position: Vec3,
    /// Facing angle in radians: 0 faces `+Z`, a quarter turn faces `+X`.
    pub yaw: f32,
    /// Walking speed in tiles per second.
    pub walk_speed: f32,
    /// Running speed in tiles per second.
    pub run_speed: f32,
    pub running: bool,
    /// Turning rate in radians per second.
    pub turn_speed: f32,
    tile: IVec2,
    path: VecDeque<IVec2>,
    current_speed: f32,
    /// Counts the movement orders given, so that anything waiting for the
    /// mover to stop can tell a fresh order from the old one finishing.
    orders: u32,
}

fn tile_center(tile: IVec2) -> Vec2 {
    vec2(tile.x as f32 + 0.5, tile.y as f32 + 0.5)
}

impl Mover {
    /// Places a mover on a tile.
    pub fn new(tile: IVec2, terrain: &Terrain) -> Self {
        let mut m = Mover {
            position: Vec3::ZERO,
            yaw: 0.0,
            walk_speed: 1.9,
            run_speed: 4.2,
            running: false,
            turn_speed: 11.0,
            tile,
            path: VecDeque::new(),
            current_speed: 0.0,
            orders: 0,
        };
        m.teleport(tile, terrain);
        m
    }

    /// The tile the mover occupies (the last tile centre it reached).
    pub fn tile(&self) -> IVec2 {
        self.tile
    }

    /// Moves instantly to a tile and forgets any path.
    pub fn teleport(&mut self, tile: IVec2, terrain: &Terrain) {
        self.tile = tile;
        self.path.clear();
        self.current_speed = 0.0;
        self.orders = self.orders.wrapping_add(1);
        self.position = terrain.tile_center(tile);
    }

    /// Follows the given tiles in order. Each must neighbour the previous.
    pub fn set_path(&mut self, steps: impl IntoIterator<Item = IVec2>) {
        self.path = steps.into_iter().collect();
        self.orders = self.orders.wrapping_add(1);
    }

    /// Finds a path to `goal` and starts following it. Returns false (and
    /// keeps the current route) when there is no way to get there.
    pub fn walk_to(&mut self, terrain: &Terrain, goal: IVec2, opts: &PathOptions) -> bool {
        // If a step is under way, finish it and continue from its end so
        // the character never cuts across a corner.
        let in_step = self.path.front().copied().filter(|_| self.is_between_tiles());
        let start = in_step.unwrap_or(self.tile);
        let Some(path) = terrain.find_path(start, goal, opts) else {
            return false;
        };
        self.path.clear();
        self.path.extend(in_step);
        self.path.extend(path.steps);
        self.orders = self.orders.wrapping_add(1);
        true
    }

    /// Appends one more tile to the end of the current path (for keyboard
    /// movement, which plans a step at a time).
    pub fn queue_step(&mut self, tile: IVec2) {
        self.path.push_back(tile);
        self.orders = self.orders.wrapping_add(1);
    }

    /// The tile the mover will be on once its queued path is finished.
    pub fn final_tile(&self) -> IVec2 {
        self.path.back().copied().unwrap_or(self.tile)
    }

    /// Number of tiles left to walk.
    pub fn remaining_steps(&self) -> usize {
        self.path.len()
    }

    fn is_between_tiles(&self) -> bool {
        self.position.xz().distance_squared(tile_center(self.tile)) > 1e-6
    }

    /// Stops at the next tile centre.
    pub fn stop(&mut self) {
        if self.is_between_tiles() {
            self.path.truncate(1);
        } else {
            self.path.clear();
        }
    }

    /// The tile at the end of the current path.
    pub fn destination(&self) -> Option<IVec2> {
        self.path.back().copied()
    }

    /// Remaining waypoints.
    pub fn path(&self) -> impl Iterator<Item = IVec2> + '_ {
        self.path.iter().copied()
    }

    pub fn is_moving(&self) -> bool {
        !self.path.is_empty()
    }

    /// Speed over the last update, in tiles per second.
    pub fn speed(&self) -> f32 {
        self.current_speed
    }

    /// Turns to face a world position.
    pub fn face(&mut self, target: Vec3) {
        let d = (target - self.position).xz();
        if d.length_squared() > 1e-8 {
            self.yaw = d.x.atan2(d.y);
        }
    }

    /// Turns towards a world position at [`Mover::turn_speed`]. Walking
    /// overrides this: a moving character faces the way it is going.
    pub fn turn_toward(&mut self, target: Vec3, dt: f32) {
        let d = (target - self.position).xz();
        if d.length_squared() > 1e-8 {
            self.yaw = approach_angle(self.yaw, d.x.atan2(d.y), self.turn_speed * dt);
        }
    }

    /// Advances along the path.
    pub fn update(&mut self, dt: f32, terrain: &Terrain) {
        let speed = if self.running { self.run_speed } else { self.walk_speed };
        let mut budget = speed * dt;
        let mut moved = 0.0;
        let mut heading: Option<Vec2> = None;
        while budget > 0.0 {
            let Some(&next) = self.path.front() else { break };
            // Refuse to walk into something that appeared since the path
            // was planned (or into tiles that have been unloaded).
            if !self.is_between_tiles() && !terrain.is_walkable(next.x, next.y) {
                self.path.clear();
                break;
            }
            let pos = self.position.xz();
            let to = tile_center(next) - pos;
            let dist = to.length();
            if dist <= budget {
                self.position.x = next.x as f32 + 0.5;
                self.position.z = next.y as f32 + 0.5;
                self.tile = next;
                self.path.pop_front();
                budget -= dist;
                moved += dist;
                if dist > 1e-5 {
                    heading = Some(to / dist);
                }
            } else {
                let dir = to / dist;
                self.position.x += dir.x * budget;
                self.position.z += dir.y * budget;
                moved += budget;
                budget = 0.0;
                heading = Some(dir);
            }
        }
        if let Some(dir) = heading {
            self.yaw = approach_angle(self.yaw, dir.x.atan2(dir.y), self.turn_speed * dt);
        }
        self.current_speed = if dt > 0.0 { moved / dt } else { 0.0 };
        self.position.y = terrain.height_at_or_generate(self.position.x, self.position.z);
    }

    /// World transform for drawing a model that faces `+Z` at yaw 0.
    pub fn transform(&self) -> Mat4 {
        Mat4::from_translation(self.position) * Mat4::from_rotation_y(self.yaw)
    }
}

/// Ground covered by one full cycle of a body's walk and run clips, in
/// tiles. [`Character`] plays those clips at the rate that matches its
/// speed, so that feet do not slide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gait {
    pub walk_stride: f32,
    pub run_stride: f32,
}

impl Gait {
    /// The gait of [`crate::character::humanoid_clips`] for a body height.
    pub fn humanoid(height: f32) -> Self {
        Gait {
            walk_stride: WALK_STRIDE * height,
            run_stride: RUN_STRIDE * height,
        }
    }
}

/// An animated body that walks the world: a person, or with
/// [`Character::with_gait`] any rig that has `idle`, `walk` and `run`
/// clips, such as the animals of [`crate::creature`].
pub struct Character {
    pub mover: Mover,
    pub animator: Animator,
    pub mesh: SkinnedMeshId,
    /// Colour multiplier (linear RGB).
    pub tint: [f32; 4],
    /// Height of the body, for picking and for placing labels above it.
    pub height: f32,
    /// Stride lengths, used to match the walk and run clips to the speed.
    pub gait: Gait,
    /// Radius of the upright box [`Character::pick`] tests against.
    pub pick_radius: f32,
    emote: Emote,
}

/// Where a one-shot clip requested with [`Character::emote`] has got to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Emote {
    None,
    /// Asked for while the character was still finishing a step: it starts
    /// when the character comes to rest, unless a new movement order (one
    /// that changes `Mover::orders`) arrives first.
    Waiting { clip: &'static str, orders: u32 },
    Playing,
}

impl Character {
    pub fn new(mesh: SkinnedMeshId, rig: Arc<Rig>, height: f32, tile: IVec2, terrain: &Terrain) -> Self {
        let mut animator = Animator::new(rig);
        animator.play(clip::IDLE, 0.0);
        animator.update(0.0);
        Character {
            mover: Mover::new(tile, terrain),
            animator,
            mesh,
            tint: [1.0; 4],
            height,
            gait: Gait::humanoid(height),
            pick_radius: height * 0.28,
            emote: Emote::None,
        }
    }

    /// Uses the stride lengths of a different body plan.
    pub fn with_gait(mut self, gait: Gait) -> Self {
        self.gait = gait;
        self
    }

    /// Plays a one-shot clip (for example [`clip::WAVE`]). A character that
    /// is still finishing a step (see [`Mover::stop`]) plays it on coming to
    /// rest; being told to walk somewhere cancels it. Returns false for
    /// clips the rig does not have.
    pub fn emote(&mut self, name: &str) -> bool {
        let rig = self.animator.rig();
        let Some(clip) = rig.clip_index(name).map(|i| rig.clips[i].name) else {
            return false;
        };
        if self.mover.is_moving() {
            self.emote = Emote::Waiting {
                clip,
                orders: self.mover.orders,
            };
        } else {
            self.start_emote(clip);
        }
        true
    }

    /// True while an emote is playing or waiting to start.
    pub fn is_emoting(&self) -> bool {
        self.emote != Emote::None
    }

    fn start_emote(&mut self, clip: &'static str) {
        self.animator.play(clip, 0.15);
        self.animator.restart();
        self.animator.speed = 1.0;
        self.emote = Emote::Playing;
    }

    /// Advances movement and animation.
    pub fn update(&mut self, dt: f32, terrain: &Terrain) {
        self.mover.update(dt, terrain);
        let speed = self.mover.speed();
        if let Emote::Waiting { clip, orders } = self.emote {
            if orders != self.mover.orders {
                self.emote = Emote::None;
            } else if !self.mover.is_moving() {
                self.start_emote(clip);
            }
        }
        if self.emote == Emote::Playing && !self.mover.is_moving() {
            // Stand and play it out.
            if self.animator.is_finished() {
                self.emote = Emote::None;
                self.animator.play(clip::IDLE, 0.22);
            }
            self.animator.speed = 1.0;
        } else if self.mover.is_moving() || speed > 0.05 {
            if self.emote == Emote::Playing {
                self.emote = Emote::None;
            }
            // Switch gait on actual speed, and pace the cycle to the ground
            // covered so feet do not slide.
            let run = speed > (self.mover.walk_speed + self.mover.run_speed) * 0.5;
            let stride = if run { self.gait.run_stride } else { self.gait.walk_stride }.max(1e-3);
            self.animator.play(if run { clip::RUN } else { clip::WALK }, 0.18);
            self.animator.speed = (speed / stride).clamp(0.4, 3.0);
        } else {
            self.animator.play(clip::IDLE, 0.22);
            self.animator.speed = 1.0;
        }
        self.animator.update(dt);
    }

    /// Queues the character for drawing.
    pub fn draw(&mut self, frame: &mut Frame) {
        let world = self.mover.transform();
        let tint = self.tint;
        let mesh = self.mesh;
        frame.draw_skinned(mesh, self.animator.skin_matrices(world), tint);
    }

    /// Distance along `ray` at which it hits this character (a rough
    /// capsule test), for clicking on characters.
    pub fn pick(&self, ray: &Ray) -> Option<f32> {
        let r = self.pick_radius;
        let b = Aabb::new(
            self.mover.position - vec3(r, 0.0, r),
            self.mover.position + vec3(r, self.height * 1.05, r),
        );
        ray.intersect_aabb(&b).map(|(near, _)| near.max(0.0))
    }
}
