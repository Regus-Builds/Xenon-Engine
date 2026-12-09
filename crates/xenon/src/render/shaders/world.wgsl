struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // How much of the surface is self-lit (lamp glass, windows).
    @location(3) glow: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let world = world_position(in);
    out.clip = G.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.normal = (model * vec4<f32>(in.normal.xyz, 0.0)).xyz;
    out.color = srgb_to_linear(in.color.rgb) * in.tint.rgb;
    out.glow = 1.0 - in.color.a;
    return out;
}

fn lit(in: VsOut) -> vec4<f32> {
    let n = normalize(in.normal);
    let albedo = underwater(in.color, in.world_pos);
    var c = shade(albedo, n, in.world_pos);
    // Self-lit surfaces turn the colour of lamplight as the lamps come on.
    c = mix(c, G.lamp.rgb, in.glow * G.lamp.a);
    c = apply_fog(c, in.world_pos);
    return vec4<f32>(c, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Scenery standing between the camera and the focus (normally the
    // player) is cut away inside a circle around it, with a dithered edge,
    // so a third-person character is never lost behind a tree.
    if (G.reveal.z > 0.0 && in.world_pos.y > G.focus.y + 0.7) {
        let depth = distance(in.world_pos, G.camera_pos.xyz);
        if (depth < G.reveal.w - 1.0) {
            let d = distance(in.clip.xy, G.reveal.xy) / G.reveal.z;
            if (d < 0.72 + 0.28 * hash21(floor(in.clip.xy))) {
                discard;
            }
        }
    }
    return lit(in);
}

// Distant terrain: identical, except it leaves a hole where the detailed
// chunks are, so the two never fight over the same pixels.
@fragment
fn fs_far(in: VsOut) -> @location(0) vec4<f32> {
    if (distance(in.world_pos.xz, G.focus.xz) < G.misc.y) {
        discard;
    }
    return lit(in);
}
