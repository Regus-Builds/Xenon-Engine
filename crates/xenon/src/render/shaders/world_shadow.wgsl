@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    return G.shadow_view_proj * vec4<f32>(world_position(in), 1.0);
}
