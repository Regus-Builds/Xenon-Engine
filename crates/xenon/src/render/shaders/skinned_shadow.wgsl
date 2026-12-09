@vertex
fn vs_skinned_shadow(in: SkinIn) -> @builtin(position) vec4<f32> {
    let m = B.mats[min(in.bone.x, 31u)];
    return G.shadow_view_proj * (m * vec4<f32>(in.pos, 1.0));
}
