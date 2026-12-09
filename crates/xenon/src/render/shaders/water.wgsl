struct WaterOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

// The sea: one huge quad that follows the camera, at sea level.
@vertex
fn vs_ocean(@location(0) pos: vec3<f32>) -> WaterOut {
    var out: WaterOut;
    let world = vec3<f32>(pos.x + G.camera_pos.x, G.fog.w, pos.z + G.camera_pos.z);
    out.clip = G.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    return out;
}

// Rivers and lakes: ordinary world-space meshes.
@vertex
fn vs_river(@location(0) pos: vec3<f32>) -> WaterOut {
    var out: WaterOut;
    out.clip = G.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    return out;
}

@fragment
fn fs_water(in: WaterOut) -> @location(0) vec4<f32> {
    let t = G.camera_pos.w;
    let to_cam = G.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let view = to_cam / max(dist, 0.001);

    // Faceted shimmer: the surface is divided into the same triangles a
    // low-poly water mesh would have, and each one catches the light on its
    // own schedule.
    let uv = in.world_pos.xz * 0.5;
    let cell = floor(uv);
    let f = fract(uv);
    let tri = step(1.0, f.x + f.y);
    let id = cell * 2.0 + vec2<f32>(tri, 0.0);
    let h0 = hash21(id);
    let h1 = hash21(id + vec2<f32>(17.3, 5.1));
    let wave = sin(t * (0.7 + h0 * 0.9) + h1 * 6.2831);
    // The pattern fades with distance, before it can alias.
    let detail = 1.0 - smoothstep(70.0, 260.0, dist);

    let n = normalize(vec3<f32>((h0 - 0.5) * 0.22 * wave * detail, 1.0, (h1 - 0.5) * 0.22 * wave * detail));
    let fresnel = pow(1.0 - max(dot(view, n), 0.0), 3.0);

    var c = G.water_shallow.rgb * (G.ambient_sky.rgb + G.sun_color.rgb * max(G.sun_dir.y, 0.0));
    c *= 1.0 + wave * 0.05 * detail;
    c = mix(c, sky_color(reflect(-view, n)), fresnel * 0.55);
    let spec = pow(max(dot(reflect(-G.sun_dir.xyz, n), view), 0.0), 120.0);
    c += G.sun_color.rgb * spec * 0.6 * detail;

    let alpha = mix(G.water_shallow.a, 0.97, fresnel);
    c = apply_fog(c, in.world_pos);
    return vec4<f32>(c, alpha);
}
