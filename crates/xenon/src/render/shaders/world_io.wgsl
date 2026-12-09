// Vertex input for static geometry: terrain, scenery and instanced models.

struct VsIn {
    @location(0) pos: vec3<f32>,
    // xyz = normal, w = wind sway weight.
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    // Per-instance model matrix and tint.
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) tint: vec4<f32>,
};

fn world_position(in: VsIn) -> vec3<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let world = (model * vec4<f32>(in.pos, 1.0)).xyz;
    return world + wind_offset(world, max(in.normal.w, 0.0));
}
