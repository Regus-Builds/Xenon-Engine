// Sun, sky and shadow lighting for opaque geometry. Not included by the
// shadow pass itself (it cannot sample the map it is rendering to).

@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

// 1 = fully lit, 0 = fully shadowed.
fn shadow_factor(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let strength = G.sun_dir.w;
    let radius = G.focus.w;
    let d = distance(world_pos.xz, G.focus.xz);
    let fade = (1.0 - smoothstep(radius * 0.8, radius * 0.97, d)) * strength;
    let p = world_pos + n * G.shadow_params.y;
    let clip = G.shadow_view_proj * vec4<f32>(p, 1.0);
    let uv = clip.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    let texel = G.shadow_params.x;
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y)) * texel;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + o, clip.z);
        }
    }
    let inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
    return mix(1.0, sum / 9.0, fade * inside);
}

// Sea bed colour seen through water: the deeper, the more it takes on the
// colour of the water.
fn underwater(albedo: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let depth = G.fog.w - world_pos.y;
    if (depth <= 0.0) {
        return albedo;
    }
    let k = 1.0 - exp(-depth * G.water_deep.a);
    return mix(albedo, G.water_deep.rgb, k * 0.9);
}

fn shade(albedo: vec3<f32>, n: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let ndl = max(dot(n, G.sun_dir.xyz), 0.0);
    let shadow = shadow_factor(world_pos, n);
    let hemi = mix(G.ambient_ground.rgb, G.ambient_sky.rgb, n.y * 0.5 + 0.5);
    return albedo * (hemi + G.sun_color.rgb * (ndl * shadow));
}
