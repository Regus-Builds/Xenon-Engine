// Characters: every vertex follows exactly one bone.

struct Bones {
    mats: array<mat4x4<f32>, 32>,
    tint: vec4<f32>,
};

@group(1) @binding(0) var<uniform> B: Bones;

struct SkinIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) bone: vec4<u32>,
};
