struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

// One triangle covering the whole screen, at the far plane.
@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    var out: SkyOut;
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    out.clip = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

// Brightness of the star, if any, in a direction. The sky is cut into
// cells on the faces of a cube around the viewer; a few cells hold a star.
fn star(dir: vec3<f32>) -> f32 {
    let a = abs(dir);
    var uv = dir.xy / a.z;
    var face = 3.0 + step(0.0, dir.z);
    if (a.y >= a.x && a.y >= a.z) {
        uv = dir.xz / a.y;
        face = 0.0;
    } else if (a.x >= a.z) {
        uv = dir.zy / a.x;
        face = 1.0 + step(0.0, dir.x);
    }
    let grid = uv * 44.0;
    let cell = floor(grid) + face * 97.0;
    let h = hash21(cell);
    if (h < 0.93) {
        return 0.0;
    }
    let centre = vec2<f32>(hash21(cell + 17.3), hash21(cell + 41.7)) * 0.6 + 0.2;
    let d = distance(fract(grid), centre);
    // Never smaller than a pixel, or stars shimmer as the camera turns.
    let pixel = min(length(fwidth(grid)), 0.2);
    let size = max(0.04 + 0.07 * fract(h * 57.0), pixel * 0.8);
    let twinkle = 0.8 + 0.2 * sin(G.camera_pos.w * (1.0 + 2.0 * fract(h * 91.0)) + h * 400.0);
    return (1.0 - smoothstep(size * 0.5, size, d)) * twinkle * (0.35 + 0.65 * fract(h * 13.0));
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let dir = normalize(G.cam_forward.xyz + in.ndc.x * G.cam_right.xyz + in.ndc.y * G.cam_up.xyz);
    var c = sky_color(dir);
    // The sun's disc.
    let s = dot(dir, G.sun_dir.xyz);
    c += G.sun_color.rgb * smoothstep(0.9993, 0.9996, s) * 1.5;
    // Stars, fading into the haze near the horizon. (Worked out for every
    // pixel, lit or not: `fwidth` needs it outside any branch.)
    let starlight = star(dir) * smoothstep(0.03, 0.3, dir.y);
    c += vec3<f32>(0.85, 0.9, 1.0) * (starlight * G.shadow_params.z);
    // Half a display step of noise, added in display space, breaks up the
    // bands a smooth gradient otherwise shows in eight bits (worst at dusk).
    let noise = (hash21(floor(in.clip.xy)) - 0.5) / 255.0;
    c = pow(max(pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)) + noise, vec3<f32>(0.0)), vec3<f32>(2.2));
    return vec4<f32>(c, 1.0);
}
