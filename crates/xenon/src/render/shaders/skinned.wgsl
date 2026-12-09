struct SkinOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_skinned(in: SkinIn) -> SkinOut {
    var out: SkinOut;
    let m = B.mats[min(in.bone.x, 31u)];
    let world = (m * vec4<f32>(in.pos, 1.0)).xyz;
    out.clip = G.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.normal = (m * vec4<f32>(in.normal.xyz, 0.0)).xyz;
    out.color = srgb_to_linear(in.color.rgb) * B.tint.rgb;
    return out;
}

@fragment
fn fs_skinned(in: SkinOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    var c = shade(in.color, n, in.world_pos);
    c = apply_fog(c, in.world_pos);
    return vec4<f32>(c, 1.0);
}
