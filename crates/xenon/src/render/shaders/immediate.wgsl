// Unlit, alpha-blended world-space triangles: markers, highlights, debug
// shapes.

struct ImmOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_immediate(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> ImmOut {
    var out: ImmOut;
    out.clip = G.view_proj * vec4<f32>(pos, 1.0);
    out.color = vec4<f32>(srgb_to_linear(color.rgb), color.a);
    out.world_pos = pos;
    return out;
}

@fragment
fn fs_immediate(in: ImmOut) -> @location(0) vec4<f32> {
    return vec4<f32>(apply_fog(in.color.rgb, in.world_pos), in.color.a);
}
