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

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let dir = normalize(G.cam_forward.xyz + in.ndc.x * G.cam_right.xyz + in.ndc.y * G.cam_up.xyz);
    var c = sky_color(dir);
    // The sun's disc.
    let s = dot(dir, G.sun_dir.xyz);
    c += G.sun_color.rgb * smoothstep(0.9993, 0.9996, s) * 1.5;
    // Half a display step of noise, added in display space, breaks up the
    // bands a smooth gradient otherwise shows in eight bits (worst at dusk).
    let noise = (hash21(floor(in.clip.xy)) - 0.5) / 255.0;
    c = pow(max(pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)) + noise, vec3<f32>(0.0)), vec3<f32>(2.2));
    return vec4<f32>(c, 1.0);
}
