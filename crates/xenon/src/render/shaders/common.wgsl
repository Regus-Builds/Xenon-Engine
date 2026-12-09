// Shared by every pipeline: the per-frame uniform block and helpers that do
// not touch any texture.

struct Globals {
    view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    // xyz = camera position, w = time in seconds.
    camera_pos: vec4<f32>,
    // Camera basis scaled so that `forward + ndc.x * right + ndc.y * up` is
    // the view ray through a screen point.
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_forward: vec4<f32>,
    // xyz = direction towards the sun, w = shadow strength (0 disables).
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    // x = fog start, y = fog end, z = maximum fog opacity, w = sea level.
    fog: vec4<f32>,
    // rgb = water colour, a = base opacity.
    water_shallow: vec4<f32>,
    // rgb = deep water colour, a = how quickly depth darkens the sea bed.
    water_deep: vec4<f32>,
    // xyz = point the shadow map is centred on, w = shadow radius.
    focus: vec4<f32>,
    // x = wind strength, y = inner radius of the distant terrain,
    // z = viewport width, w = viewport height.
    misc: vec4<f32>,
    // x = 1 / shadow map size, y = normal offset bias, z = brightness of
    // the stars, w = number of point lights in use.
    shadow_params: vec4<f32>,
    // The see-through window that keeps the focus visible: xy = its centre
    // in pixels, z = its radius in pixels (0 disables), w = distance from
    // the camera to the focus.
    reveal: vec4<f32>,
    // rgb = colour of self-lit surfaces after dark, a = how far the lamps
    // are lit (0 by day).
    lamp: vec4<f32>,
    // xyz = position, w = radius.
    light_pos: array<vec4<f32>, 16>,
    light_color: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> G: Globals;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

// Colour of the sky in a given direction.
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y, 0.0, 1.0);
    var c = mix(G.sky_horizon.rgb, G.sky_zenith.rgb, 1.0 - pow(1.0 - t, 2.2));
    let s = max(dot(dir, G.sun_dir.xyz), 0.0);
    c += G.sun_color.rgb * (pow(s, 6.0) * 0.06 + pow(s, 48.0) * 0.12);
    return c;
}

// Fades a lit colour into the horizon with distance.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let to_point = world_pos - G.camera_pos.xyz;
    let dist = length(to_point);
    var f = clamp((dist - G.fog.x) / max(G.fog.y - G.fog.x, 0.001), 0.0, 1.0);
    f = f * f * (3.0 - 2.0 * f) * G.fog.z;
    // Fog takes the colour of the sky just above the horizon in the same
    // direction, so far terrain melts into the sky instead of into a flat
    // band of colour.
    let dir = to_point / max(dist, 0.001);
    let horizon = normalize(vec3<f32>(dir.x, 0.03, dir.z));
    return mix(color, sky_color(horizon), f);
}

// Gentle swaying for foliage. `weight` is 0 for rigid vertices.
fn wind_offset(world: vec3<f32>, weight: f32) -> vec3<f32> {
    let t = G.camera_pos.w;
    let phase = world.x * 0.35 + world.z * 0.27;
    let sway = sin(t * 1.6 + phase) * 0.6 + sin(t * 2.9 + phase * 2.3) * 0.4;
    let gust = 0.6 + 0.4 * sin(t * 0.37 + world.x * 0.05 - world.z * 0.04);
    return vec3<f32>(sway, 0.0, sway * 0.6) * (weight * G.misc.x * gust);
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}
