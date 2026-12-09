// 2D overlay: textured, tinted quads in pixel coordinates.

@group(1) @binding(0) var ui_texture: texture_2d<f32>;
@group(1) @binding(1) var ui_sampler: sampler;

struct UiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_ui(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) color: vec4<f32>) -> UiOut {
    var out: UiOut;
    let ndc = vec2<f32>(pos.x / G.misc.z * 2.0 - 1.0, 1.0 - pos.y / G.misc.w * 2.0);
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    out.color = vec4<f32>(srgb_to_linear(color.rgb), color.a);
    return out;
}

@fragment
fn fs_ui(in: UiOut) -> @location(0) vec4<f32> {
    return textureSample(ui_texture, ui_sampler, in.uv) * in.color;
}
