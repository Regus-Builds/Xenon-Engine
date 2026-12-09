//! Cameras: the raw [`Camera`] the renderer consumes and the third-person
//! [`OrbitCamera`] that follows a character.

use crate::math::*;

/// A perspective camera.
///
/// The projection uses reversed depth with an infinite far plane, which
/// keeps depth precision usable across multi-kilometre views. `far` is only
/// used for culling.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    /// Normalised view direction.
    pub forward: Vec3,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Viewport width divided by height.
    pub aspect: f32,
    pub near: f32,
    /// Distance beyond which nothing needs to be drawn.
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            position: vec3(0.0, 10.0, 10.0),
            forward: vec3(0.0, -0.6, -0.8).normalize(),
            fov_y: 50f32.to_radians(),
            aspect: 16.0 / 9.0,
            near: 0.25,
            far: 2000.0,
        }
    }
}

impl Camera {
    /// A camera at `position` looking at `target`.
    pub fn look_at(position: Vec3, target: Vec3, fov_y: f32, aspect: f32) -> Self {
        let mut forward = (target - position).normalize_or_zero();
        if forward == Vec3::ZERO {
            forward = -Vec3::Z;
        }
        Camera {
            position,
            forward,
            fov_y,
            aspect,
            ..Default::default()
        }
    }

    /// Orthonormal `(right, up, forward)` basis.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward;
        // Looking straight up or down leaves "right" undefined; fall back to
        // world X so the camera stays usable.
        let mut right = f.cross(Vec3::Y);
        if right.length_squared() < 1e-8 {
            right = Vec3::X;
        }
        let right = right.normalize();
        let up = right.cross(f).normalize();
        (right, up, f)
    }

    pub fn view(&self) -> Mat4 {
        let (_, up, f) = self.basis();
        Mat4::look_to_rh(self.position, f, up)
    }

    /// Reversed-depth projection with an infinite far plane.
    pub fn projection(&self) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov_y, self.aspect.max(1e-3), self.near)
    }

    pub fn view_proj(&self) -> Mat4 {
        self.projection() * self.view()
    }

    /// The frustum used for culling, with a finite far plane at `far`.
    pub fn frustum(&self) -> Frustum {
        let proj = Mat4::perspective_rh(self.fov_y, self.aspect.max(1e-3), self.near, self.far.max(self.near + 1.0));
        Frustum::from_view_proj(&(proj * self.view()))
    }

    /// The world-space ray through a pixel. `(0, 0)` is the top-left corner.
    pub fn screen_ray(&self, pixel: Vec2, viewport: Vec2) -> Ray {
        let ndc = vec2(
            pixel.x / viewport.x.max(1.0) * 2.0 - 1.0,
            1.0 - pixel.y / viewport.y.max(1.0) * 2.0,
        );
        let (right, up, f) = self.basis();
        let t = (self.fov_y * 0.5).tan();
        Ray::new(self.position, f + right * (ndc.x * t * self.aspect) + up * (ndc.y * t))
    }

    /// Projects a world position to pixel coordinates. Returns `None` for
    /// points behind the camera.
    pub fn world_to_screen(&self, p: Vec3, viewport: Vec2) -> Option<Vec2> {
        let clip = self.view_proj() * p.extend(1.0);
        if clip.w <= 1e-5 {
            return None;
        }
        let ndc = clip.xy() / clip.w;
        Some(vec2(
            (ndc.x * 0.5 + 0.5) * viewport.x,
            (0.5 - ndc.y * 0.5) * viewport.y,
        ))
    }
}

/// A third-person camera that orbits a moving target.
///
/// Feed it the character's position every frame with [`OrbitCamera::update`];
/// rotate and zoom it from input with [`OrbitCamera::rotate`] and
/// [`OrbitCamera::zoom`]. All motion is smoothed.
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    /// The smoothed point the camera looks at.
    pub target: Vec3,
    /// Heading in radians. At zero the camera sits south of the target and
    /// looks north (towards -Z); positive values swing it clockwise when
    /// seen from above.
    pub yaw: f32,
    /// Elevation in radians above the horizontal.
    pub pitch: f32,
    /// Distance from the target.
    pub distance: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub min_pitch: f32,
    pub max_pitch: f32,
    pub fov_y: f32,
    /// Height above the followed position that the camera looks at.
    pub look_height: f32,
    /// How quickly the camera catches up with its target (higher = snappier).
    pub follow_sharpness: f32,
    /// How quickly rotation and zoom settle.
    pub orbit_sharpness: f32,
    /// Culling distance handed to the [`Camera`].
    pub far: f32,
    goal_yaw: f32,
    goal_pitch: f32,
    goal_distance: f32,
    /// Extra height added to keep the view clear of terrain.
    lift: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl OrbitCamera {
    pub fn new(target: Vec3) -> Self {
        let pitch = 38f32.to_radians();
        OrbitCamera {
            target,
            yaw: 0.0,
            pitch,
            distance: 16.0,
            min_distance: 4.0,
            max_distance: 70.0,
            min_pitch: 8f32.to_radians(),
            max_pitch: 85f32.to_radians(),
            fov_y: 50f32.to_radians(),
            look_height: 1.3,
            follow_sharpness: 10.0,
            orbit_sharpness: 14.0,
            far: 2000.0,
            goal_yaw: 0.0,
            goal_pitch: pitch,
            goal_distance: 16.0,
            lift: 0.0,
        }
    }

    /// Turns the camera by the given angles (radians).
    pub fn rotate(&mut self, d_yaw: f32, d_pitch: f32) {
        self.goal_yaw = wrap_angle(self.goal_yaw + d_yaw);
        self.goal_pitch = (self.goal_pitch + d_pitch).clamp(self.min_pitch, self.max_pitch);
    }

    /// Multiplies the distance by `factor` (below one zooms in).
    pub fn zoom(&mut self, factor: f32) {
        self.goal_distance = (self.goal_distance * factor).clamp(self.min_distance, self.max_distance);
    }

    /// Sets the orbit immediately, without smoothing.
    pub fn set_orbit(&mut self, yaw: f32, pitch: f32, distance: f32) {
        self.goal_yaw = wrap_angle(yaw);
        self.goal_pitch = pitch.clamp(self.min_pitch, self.max_pitch);
        self.goal_distance = distance.clamp(self.min_distance, self.max_distance);
        self.yaw = self.goal_yaw;
        self.pitch = self.goal_pitch;
        self.distance = self.goal_distance;
    }

    /// Jumps straight to a new target (use after teleporting).
    pub fn snap_to(&mut self, follow: Vec3) {
        self.target = follow + Vec3::Y * self.look_height;
        self.lift = 0.0;
    }

    /// Advances the smoothing. `follow` is the position of the character's
    /// feet. `ground_height(x, z)` is used to keep the camera out of the
    /// terrain; pass `|_, _| f32::NEG_INFINITY` to disable.
    pub fn update(&mut self, dt: f32, follow: Vec3, ground_height: impl Fn(f32, f32) -> f32) {
        let goal = follow + Vec3::Y * self.look_height;
        self.target = self.target.lerp(goal, damp_factor(self.follow_sharpness, dt));
        let k = damp_factor(self.orbit_sharpness, dt);
        self.yaw = wrap_angle(self.yaw + wrap_angle(self.goal_yaw - self.yaw) * k);
        self.pitch += (self.goal_pitch - self.pitch) * k;
        self.distance += (self.goal_distance - self.distance) * k;

        // Lift the eye until the line of sight to the target clears the
        // ground, so hills never swallow the camera.
        let eye = self.target + self.offset();
        let mut needed: f32 = 0.0;
        const SAMPLES: usize = 6;
        for i in 1..=SAMPLES {
            let t = i as f32 / SAMPLES as f32;
            let p = self.target.lerp(eye, t);
            let clearance = if i == SAMPLES { 0.8 } else { 0.35 };
            let ground = ground_height(p.x, p.z) + clearance;
            if p.y < ground {
                needed = needed.max((ground - p.y) / t);
            }
        }
        let rate = if needed > self.lift { 18.0 } else { 4.0 };
        self.lift += (needed - self.lift) * damp_factor(rate, dt);
    }

    fn offset(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        vec3(sy * cp, sp, cy * cp) * self.distance
    }

    /// World position of the camera.
    pub fn eye(&self) -> Vec3 {
        self.target + self.offset() + Vec3::Y * self.lift
    }

    /// Horizontal unit vector pointing away from the camera ("forward" for
    /// camera-relative movement).
    pub fn ground_forward(&self) -> Vec2 {
        let (sy, cy) = self.yaw.sin_cos();
        vec2(-sy, -cy)
    }

    /// Horizontal unit vector pointing to the camera's right.
    pub fn ground_right(&self) -> Vec2 {
        let (sy, cy) = self.yaw.sin_cos();
        vec2(cy, -sy)
    }

    /// The render camera for the current state.
    pub fn camera(&self, aspect: f32) -> Camera {
        let mut c = Camera::look_at(self.eye(), self.target, self.fov_y, aspect);
        c.far = self.far;
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_ray_and_projection_are_inverse() {
        let cam = Camera::look_at(vec3(3.0, 8.0, 12.0), vec3(0.0, 1.0, 0.0), 50f32.to_radians(), 1.6);
        let viewport = vec2(1280.0, 800.0);
        // Centre of the screen looks straight down the forward axis.
        let centre = cam.screen_ray(viewport * 0.5, viewport);
        assert!(centre.dir.dot(cam.forward) > 0.9999);
        for &(px, py) in &[(100.0, 50.0), (640.0, 400.0), (1200.0, 780.0), (5.0, 795.0)] {
            let ray = cam.screen_ray(vec2(px, py), viewport);
            let world = ray.at(17.0);
            let back = cam.world_to_screen(world, viewport).unwrap();
            assert!((back - vec2(px, py)).length() < 0.05, "{px},{py} -> {back}");
        }
        // Points behind the camera do not project.
        assert!(cam.world_to_screen(cam.position - cam.forward * 5.0, viewport).is_none());
    }

    #[test]
    fn basis_is_orthonormal_even_looking_straight_down() {
        for forward in [vec3(0.0, -1.0, 0.0), vec3(0.3, -0.5, 0.8).normalize(), vec3(0.0, 1.0, 0.0)] {
            let cam = Camera {
                forward,
                ..Default::default()
            };
            let (r, u, f) = cam.basis();
            assert!((r.length() - 1.0).abs() < 1e-4 && (u.length() - 1.0).abs() < 1e-4);
            assert!(r.dot(u).abs() < 1e-4 && r.dot(f).abs() < 1e-4 && u.dot(f).abs() < 1e-4);
            assert!(cam.view().is_finite());
        }
    }

    #[test]
    fn reversed_depth_maps_near_to_one() {
        let cam = Camera::default();
        let near_point = cam.position + cam.forward * cam.near;
        let clip = cam.view_proj() * near_point.extend(1.0);
        assert!((clip.z / clip.w - 1.0).abs() < 1e-4);
        let far_point = cam.position + cam.forward * 1.0e6;
        let clip = cam.view_proj() * far_point.extend(1.0);
        assert!(clip.z / clip.w < 1e-3 && clip.z / clip.w >= 0.0);
    }

    #[test]
    fn orbit_camera_follows_and_orbits() {
        let mut cam = OrbitCamera::new(Vec3::ZERO);
        cam.set_orbit(0.0, 30f32.to_radians(), 10.0);
        cam.snap_to(Vec3::ZERO);
        // At yaw 0 the camera is south (+Z) of the target, looking north.
        let eye = cam.eye();
        assert!(eye.z > 0.0 && eye.x.abs() < 1e-4 && eye.y > 0.0);
        assert!((cam.ground_forward() - vec2(0.0, -1.0)).length() < 1e-5);
        assert!((cam.ground_right() - vec2(1.0, 0.0)).length() < 1e-5);

        // It converges on a moved target.
        let goal = vec3(50.0, 3.0, -20.0);
        for _ in 0..600 {
            cam.update(1.0 / 60.0, goal, |_, _| f32::NEG_INFINITY);
        }
        assert!((cam.target - (goal + Vec3::Y * cam.look_height)).length() < 0.01);

        // Rotation and zoom respect their limits.
        cam.rotate(0.0, 10.0);
        cam.zoom(1000.0);
        for _ in 0..600 {
            cam.update(1.0 / 60.0, goal, |_, _| f32::NEG_INFINITY);
        }
        assert!((cam.pitch - cam.max_pitch).abs() < 1e-3);
        assert!((cam.distance - cam.max_distance).abs() < 1e-2);
    }

    #[test]
    fn orbit_camera_rises_above_terrain() {
        let mut cam = OrbitCamera::new(Vec3::ZERO);
        cam.set_orbit(0.0, 10f32.to_radians(), 20.0);
        cam.snap_to(Vec3::ZERO);
        // A wall of ground rises behind the character, where the camera is.
        let ground = |_x: f32, z: f32| if z > 5.0 { 12.0 } else { 0.0 };
        for _ in 0..300 {
            cam.update(1.0 / 60.0, Vec3::ZERO, ground);
        }
        let eye = cam.eye();
        assert!(eye.y > 12.0, "camera is inside the hill at y = {}", eye.y);
    }
}
