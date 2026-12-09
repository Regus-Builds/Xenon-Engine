//! The renderer.
//!
//! A forward renderer built on wgpu for flat-shaded, vertex-coloured
//! geometry. Each frame is drawn in three passes:
//!
//! 1. **Shadow** - depth of nearby geometry from the sun's point of view.
//! 2. **Scene** - sky, terrain and scenery, characters, distant terrain,
//!    water, then world-space overlays (multisampled).
//! 3. **UI** - the 2D overlay, straight onto the resolved image.
//!
//! The game describes a frame by filling in a [`Frame`]; the renderer owns
//! all GPU resources and hands out typed ids for them.

mod frame;
mod gpu;
mod immediate;
mod pool;
mod ui;

pub use frame::{Environment, Frame, Instance, PointLight, MAX_LIGHTS};
pub use gpu::{Gpu, GpuError};
pub use immediate::Immediate3d;
pub use ui::{Ui, GLYPH_SIZE};
/// Pixel format of a colour target (re-exported from wgpu).
pub use wgpu::TextureFormat as TargetFormat;

use crate::math::*;
use crate::mesh::{Mesh, SkinVertex, SkinnedMesh, Vertex};
use bytemuck::{Pod, Zeroable};
use immediate::ImmediateVertex;
use pool::{Handle, Pool};
use ui::UiVertex;
use wgpu::util::DeviceExt;

/// Maximum number of bones in one skinned mesh.
pub const MAX_BONES: usize = 32;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Handle to a static mesh on the GPU.
pub type MeshId = Handle<GpuMesh>;
/// Handle to a skinned mesh on the GPU.
pub type SkinnedMeshId = Handle<GpuSkinnedMesh>;
/// Handle to a 2D texture usable by the UI.
pub type TextureId = Handle<GpuTexture>;

#[doc(hidden)]
pub struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    bytes: u64,
}

#[doc(hidden)]
pub struct GpuSkinnedMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

#[doc(hidden)]
pub struct GpuTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// How a UI texture is sampled when scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFilter {
    /// Crisp pixels.
    Nearest,
    /// Smooth interpolation.
    Linear,
}

/// Renderer quality settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RendererConfig {
    /// Multisample anti-aliasing: 1 (off) or 4.
    pub msaa_samples: u32,
    /// Shadow map resolution in texels; 0 disables shadows.
    pub shadow_map_size: u32,
}

impl Default for RendererConfig {
    fn default() -> Self {
        RendererConfig {
            msaa_samples: 4,
            shadow_map_size: 2048,
        }
    }
}

/// Counters for the most recently rendered frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub triangles: u64,
    /// Static meshes currently alive on the GPU.
    pub meshes: usize,
    /// Bytes of vertex and index data held by static meshes.
    pub mesh_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    shadow_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_forward: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    fog: [f32; 4],
    water_shallow: [f32; 4],
    water_deep: [f32; 4],
    focus: [f32; 4],
    misc: [f32; 4],
    shadow_params: [f32; 4],
    reveal: [f32; 4],
    lamp: [f32; 4],
    light_pos: [[f32; 4]; MAX_LIGHTS],
    light_color: [[f32; 4]; MAX_LIGHTS],
}

/// A light that is about to drop out of the nearest [`MAX_LIGHTS`] dims
/// over this distance first.
const LIGHT_HANDOVER: f32 = 10.0;

/// Chooses the lights that shine this frame: those nearest `focus`, the
/// ones closest to being left out dimmed so the set can change unnoticed.
fn select_lights(lights: &[PointLight], focus: Vec3) -> Vec<PointLight> {
    let mut ranked: Vec<(f32, &PointLight)> = lights
        .iter()
        .map(|l| ((l.position - focus).length() - l.radius, l))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cutoff = ranked.get(MAX_LIGHTS).map(|l| l.0);
    ranked
        .iter()
        .take(MAX_LIGHTS)
        .map(|&(d, l)| {
            let keep = cutoff.map_or(1.0, |c| ((c - d) / LIGHT_HANDOVER).clamp(0.0, 1.0));
            PointLight { color: l.color * keep, ..*l }
        })
        .filter(|l| l.color.max_element() > 0.0)
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    tint: [f32; 4],
}

/// Bytes of one skinned draw's uniform block: the bone palette and a tint.
const BONE_BLOCK_SIZE: u64 = (MAX_BONES * 64 + 16) as u64;

/// A GPU buffer that is rewritten every frame and grows when needed.
struct DynBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl DynBuffer {
    fn new(device: &wgpu::Device, label: &'static str, usage: wgpu::BufferUsages, capacity: u64) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        DynBuffer {
            buffer,
            capacity,
            usage,
            label,
        }
    }

    /// Uploads `data`, growing the buffer if required. Returns true when the
    /// buffer was reallocated (bind groups referring to it must be rebuilt).
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> bool {
        let mut grew = false;
        if data.len() as u64 > self.capacity {
            self.capacity = (data.len() as u64).next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: self.capacity,
                usage: self.usage,
                mapped_at_creation: false,
            });
            grew = true;
        }
        if !data.is_empty() {
            queue.write_buffer(&self.buffer, 0, data);
        }
        grew
    }
}

/// An off-screen colour target, for screenshots and tests.
pub struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl OffscreenTarget {
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

struct Pipelines {
    sky: wgpu::RenderPipeline,
    world: wgpu::RenderPipeline,
    far: wgpu::RenderPipeline,
    skinned: wgpu::RenderPipeline,
    ocean: wgpu::RenderPipeline,
    river: wgpu::RenderPipeline,
    immediate: wgpu::RenderPipeline,
    ui: wgpu::RenderPipeline,
    world_shadow: wgpu::RenderPipeline,
    skinned_shadow: wgpu::RenderPipeline,
}

/// Owns the GPU device, every pipeline and every uploaded resource.
pub struct Renderer {
    gpu: Gpu,
    config: RendererConfig,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    samples: u32,
    depth_view: wgpu::TextureView,
    msaa_view: Option<wgpu::TextureView>,
    shadow_view: wgpu::TextureView,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    shadow_globals_bind_group: wgpu::BindGroup,
    bones_layout: wgpu::BindGroupLayout,
    bones_bind_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    sampler_nearest: wgpu::Sampler,
    sampler_linear: wgpu::Sampler,
    pipelines: Pipelines,
    meshes: Pool<GpuMesh>,
    skinned_meshes: Pool<GpuSkinnedMesh>,
    textures: Pool<GpuTexture>,
    mesh_bytes: u64,
    font_texture: TextureId,
    ocean_mesh: MeshId,
    identity_instance: wgpu::Buffer,
    instance_buffer: DynBuffer,
    bone_buffer: DynBuffer,
    bone_stride: u64,
    immediate_buffer: DynBuffer,
    ui_buffer: DynBuffer,
    // Scratch storage reused between frames.
    scratch_instances: Vec<InstanceRaw>,
    scratch_bones: Vec<u8>,
    scratch_order: Vec<u32>,
    stats: RenderStats,
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Unorm8x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 5] =
        wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceRaw>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    }
}

fn skin_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Unorm8x4, 3 => Uint8x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn immediate_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<ImmediateVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn ui_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<UiVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

const COMMON: &str = include_str!("shaders/common.wgsl");
const LIGHTING: &str = include_str!("shaders/lighting.wgsl");
const SKY: &str = include_str!("shaders/sky.wgsl");
const WORLD_IO: &str = include_str!("shaders/world_io.wgsl");
const WORLD: &str = include_str!("shaders/world.wgsl");
const WORLD_SHADOW: &str = include_str!("shaders/world_shadow.wgsl");
const SKINNED_IO: &str = include_str!("shaders/skinned_io.wgsl");
const SKINNED: &str = include_str!("shaders/skinned.wgsl");
const SKINNED_SHADOW: &str = include_str!("shaders/skinned_shadow.wgsl");
const WATER: &str = include_str!("shaders/water.wgsl");
const IMMEDIATE: &str = include_str!("shaders/immediate.wgsl");
const UI: &str = include_str!("shaders/ui.wgsl");

/// Every shader the renderer compiles, as `(name, full WGSL source)`.
/// Exposed so the sources can be validated without a GPU.
pub fn shader_sources() -> Vec<(&'static str, String)> {
    vec![
        ("sky", [COMMON, SKY].concat()),
        ("world", [COMMON, LIGHTING, WORLD_IO, WORLD].concat()),
        ("world_shadow", [COMMON, WORLD_IO, WORLD_SHADOW].concat()),
        ("skinned", [COMMON, LIGHTING, SKINNED_IO, SKINNED].concat()),
        ("skinned_shadow", [COMMON, SKINNED_IO, SKINNED_SHADOW].concat()),
        ("water", [COMMON, WATER].concat()),
        ("immediate", [COMMON, IMMEDIATE].concat()),
        ("ui", [COMMON, UI].concat()),
    ]
}

struct PipelineDesc<'a> {
    label: &'a str,
    layout: &'a wgpu::PipelineLayout,
    module: &'a wgpu::ShaderModule,
    vs: &'a str,
    fs: Option<&'a str>,
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    format: Option<wgpu::TextureFormat>,
    blend: Option<wgpu::BlendState>,
    depth: Option<wgpu::DepthStencilState>,
    cull: Option<wgpu::Face>,
    samples: u32,
}

fn create_pipeline(device: &wgpu::Device, d: PipelineDesc<'_>) -> wgpu::RenderPipeline {
    let targets = [d.format.map(|format| wgpu::ColorTargetState {
        format,
        blend: d.blend,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(d.label),
        layout: Some(d.layout),
        vertex: wgpu::VertexState {
            module: d.module,
            entry_point: Some(d.vs),
            compilation_options: Default::default(),
            buffers: d.buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: d.cull,
            ..Default::default()
        },
        depth_stencil: d.depth,
        multisample: wgpu::MultisampleState {
            count: d.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: d.fs.map(|fs| wgpu::FragmentState {
            module: d.module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn scene_depth(write: bool, compare: wgpu::CompareFunction) -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: Default::default(),
        bias: Default::default(),
    })
}

impl Renderer {
    /// Creates a renderer drawing to targets of the given format and size.
    pub fn new(gpu: Gpu, format: wgpu::TextureFormat, width: u32, height: u32, config: RendererConfig) -> Self {
        let device = &gpu.device;
        let width = width.max(1);
        let height = height.max(1);

        // Fall back to no anti-aliasing where 4x is not available.
        let mut samples = if config.msaa_samples >= 4 { 4 } else { 1 };
        if samples > 1 {
            let color_ok = gpu.adapter.get_texture_format_features(format).flags.sample_count_supported(samples);
            let depth_ok = gpu
                .adapter
                .get_texture_format_features(DEPTH_FORMAT)
                .flags
                .sample_count_supported(samples);
            if !(color_ok && depth_ok) {
                log::warn!("{samples}x MSAA is not supported for {format:?}; anti-aliasing disabled");
                samples = 1;
            }
        }

        // --- Uniforms and bind group layouts ---------------------------------
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_entry = |binding: u32, dynamic: bool, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let globals_size = std::mem::size_of::<Globals>() as u64;
        let main_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals + shadow map"),
            entries: &[
                uniform_entry(0, false, globals_size),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[uniform_entry(0, false, globals_size)],
        });
        let bones_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bones"),
            entries: &[uniform_entry(0, true, BONE_BLOCK_SIZE)],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // --- Shadow map --------------------------------------------------------
        let shadow_size = config.shadow_map_size.clamp(1, 8192);
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow map"),
            size: wgpu::Extent3d {
                width: shadow_size,
                height: shadow_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_view = shadow_texture.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals + shadow map"),
            layout: &main_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });
        let shadow_globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &shadow_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buffer.as_entire_binding(),
            }],
        });

        // --- Pipelines -------------------------------------------------------
        let module = |name: &str| {
            let (label, source) = shader_sources().into_iter().find(|(n, _)| *n == name).unwrap();
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let layout = |label: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let main_pl = layout("scene", &[Some(&main_layout)]);
        let skinned_pl = layout("scene skinned", &[Some(&main_layout), Some(&bones_layout)]);
        let ui_pl = layout("ui", &[Some(&main_layout), Some(&texture_layout)]);
        let shadow_pl = layout("shadow", &[Some(&shadow_layout)]);
        let skinned_shadow_pl = layout("shadow skinned", &[Some(&shadow_layout), Some(&bones_layout)]);

        let sky_m = module("sky");
        let world_m = module("world");
        let world_shadow_m = module("world_shadow");
        let skinned_m = module("skinned");
        let skinned_shadow_m = module("skinned_shadow");
        let water_m = module("water");
        let immediate_m = module("immediate");
        let ui_m = module("ui");

        use wgpu::CompareFunction as Cmp;
        let world_buffers = [Some(vertex_layout()), Some(instance_layout())];
        let mesh_only = [Some(vertex_layout())];
        let skin_buffers = [Some(skin_vertex_layout())];
        let shadow_depth = Some(wgpu::DepthStencilState {
            format: SHADOW_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(Cmp::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.5,
                clamp: 0.0,
            },
        });
        let alpha = Some(wgpu::BlendState::ALPHA_BLENDING);

        let pipelines = Pipelines {
            sky: create_pipeline(
                device,
                PipelineDesc {
                    label: "sky",
                    layout: &main_pl,
                    module: &sky_m,
                    vs: "vs_sky",
                    fs: Some("fs_sky"),
                    buffers: &[],
                    format: Some(format),
                    blend: None,
                    depth: scene_depth(false, Cmp::Always),
                    cull: None,
                    samples,
                },
            ),
            world: create_pipeline(
                device,
                PipelineDesc {
                    label: "world",
                    layout: &main_pl,
                    module: &world_m,
                    vs: "vs_main",
                    fs: Some("fs_main"),
                    buffers: &world_buffers,
                    format: Some(format),
                    blend: None,
                    depth: scene_depth(true, Cmp::Greater),
                    cull: Some(wgpu::Face::Back),
                    samples,
                },
            ),
            far: create_pipeline(
                device,
                PipelineDesc {
                    label: "far terrain",
                    layout: &main_pl,
                    module: &world_m,
                    vs: "vs_main",
                    fs: Some("fs_far"),
                    buffers: &world_buffers,
                    format: Some(format),
                    blend: None,
                    depth: scene_depth(true, Cmp::Greater),
                    cull: Some(wgpu::Face::Back),
                    samples,
                },
            ),
            skinned: create_pipeline(
                device,
                PipelineDesc {
                    label: "skinned",
                    layout: &skinned_pl,
                    module: &skinned_m,
                    vs: "vs_skinned",
                    fs: Some("fs_skinned"),
                    buffers: &skin_buffers,
                    format: Some(format),
                    blend: None,
                    depth: scene_depth(true, Cmp::Greater),
                    cull: Some(wgpu::Face::Back),
                    samples,
                },
            ),
            ocean: create_pipeline(
                device,
                PipelineDesc {
                    label: "ocean",
                    layout: &main_pl,
                    module: &water_m,
                    vs: "vs_ocean",
                    fs: Some("fs_water"),
                    buffers: &mesh_only,
                    format: Some(format),
                    blend: alpha,
                    depth: scene_depth(false, Cmp::GreaterEqual),
                    cull: None,
                    samples,
                },
            ),
            river: create_pipeline(
                device,
                PipelineDesc {
                    label: "river",
                    layout: &main_pl,
                    module: &water_m,
                    vs: "vs_river",
                    fs: Some("fs_water"),
                    buffers: &mesh_only,
                    format: Some(format),
                    blend: alpha,
                    depth: scene_depth(false, Cmp::GreaterEqual),
                    cull: None,
                    samples,
                },
            ),
            immediate: create_pipeline(
                device,
                PipelineDesc {
                    label: "immediate",
                    layout: &main_pl,
                    module: &immediate_m,
                    vs: "vs_immediate",
                    fs: Some("fs_immediate"),
                    buffers: &[Some(immediate_layout())],
                    format: Some(format),
                    blend: alpha,
                    depth: scene_depth(false, Cmp::GreaterEqual),
                    cull: None,
                    samples,
                },
            ),
            ui: create_pipeline(
                device,
                PipelineDesc {
                    label: "ui",
                    layout: &ui_pl,
                    module: &ui_m,
                    vs: "vs_ui",
                    fs: Some("fs_ui"),
                    buffers: &[Some(ui_layout())],
                    format: Some(format),
                    blend: alpha,
                    depth: None,
                    cull: None,
                    samples: 1,
                },
            ),
            world_shadow: create_pipeline(
                device,
                PipelineDesc {
                    label: "world shadow",
                    layout: &shadow_pl,
                    module: &world_shadow_m,
                    vs: "vs_shadow",
                    fs: None,
                    buffers: &world_buffers,
                    format: None,
                    blend: None,
                    depth: shadow_depth.clone(),
                    cull: Some(wgpu::Face::Back),
                    samples: 1,
                },
            ),
            skinned_shadow: create_pipeline(
                device,
                PipelineDesc {
                    label: "skinned shadow",
                    layout: &skinned_shadow_pl,
                    module: &skinned_shadow_m,
                    vs: "vs_skinned_shadow",
                    fs: None,
                    buffers: &skin_buffers,
                    format: None,
                    blend: None,
                    depth: shadow_depth,
                    cull: Some(wgpu::Face::Back),
                    samples: 1,
                },
            ),
        };

        // --- Per-frame buffers -------------------------------------------------
        let identity_instance = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("identity instance"),
            contents: bytemuck::bytes_of(&InstanceRaw {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                tint: [1.0; 4],
            }),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let instance_buffer = DynBuffer::new(device, "instances", wgpu::BufferUsages::VERTEX, 64 * 1024);
        let align = device.limits().min_uniform_buffer_offset_alignment.max(1) as u64;
        let bone_stride = BONE_BLOCK_SIZE.div_ceil(align) * align;
        let bone_buffer = DynBuffer::new(device, "bones", wgpu::BufferUsages::UNIFORM, bone_stride * 64);
        let bones_bind_group = Self::make_bones_bind_group(device, &bones_layout, &bone_buffer.buffer);
        let immediate_buffer = DynBuffer::new(device, "immediate", wgpu::BufferUsages::VERTEX, 64 * 1024);
        let ui_buffer = DynBuffer::new(device, "ui", wgpu::BufferUsages::VERTEX, 256 * 1024);

        let (depth_view, msaa_view) = Self::create_targets(device, format, width, height, samples);

        let mut renderer = Renderer {
            config,
            format,
            width,
            height,
            samples,
            depth_view,
            msaa_view,
            shadow_view,
            globals_buffer,
            globals_bind_group,
            shadow_globals_bind_group,
            bones_layout,
            bones_bind_group,
            texture_layout,
            sampler_nearest,
            sampler_linear,
            pipelines,
            meshes: Pool::default(),
            skinned_meshes: Pool::default(),
            textures: Pool::default(),
            mesh_bytes: 0,
            // Placeholders, replaced just below once `self` exists.
            font_texture: Handle::null(),
            ocean_mesh: Handle::null(),
            identity_instance,
            instance_buffer,
            bone_buffer,
            bone_stride,
            immediate_buffer,
            ui_buffer,
            scratch_instances: Vec::new(),
            scratch_bones: Vec::new(),
            scratch_order: Vec::new(),
            stats: RenderStats::default(),
            gpu,
        };

        renderer.font_texture =
            renderer.create_texture(ui::ATLAS_W, ui::ATLAS_H, &ui::build_font_atlas(), TextureFilter::Nearest);

        // The sea: a single quad big enough to reach the horizon from any
        // altitude. It follows the camera in the vertex shader.
        let mut ocean = Mesh::new();
        let e = 60_000.0;
        let c = crate::color::Color::WHITE;
        let i = ocean.push_vertex(vec3(-e, 0.0, -e), Vec3::Y, c);
        ocean.push_vertex(vec3(-e, 0.0, e), Vec3::Y, c);
        ocean.push_vertex(vec3(e, 0.0, e), Vec3::Y, c);
        ocean.push_vertex(vec3(e, 0.0, -e), Vec3::Y, c);
        ocean.indices.extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
        renderer.ocean_mesh = renderer.create_mesh(&ocean).expect("ocean mesh");
        renderer
    }

    fn make_bones_bind_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bones"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(BONE_BLOCK_SIZE),
                }),
            }],
        })
    }

    fn create_targets(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        samples: u32,
    ) -> (wgpu::TextureView, Option<wgpu::TextureView>) {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size,
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let msaa = (samples > 1).then(|| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("msaa colour"),
                    size,
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        });
        (depth.create_view(&Default::default()), msaa)
    }

    /// The GPU context.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Format of the colour targets this renderer draws to.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Current target size in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Width divided by height of the current target.
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    /// Multisample count actually in use.
    pub fn msaa_samples(&self) -> u32 {
        self.samples
    }

    pub fn config(&self) -> &RendererConfig {
        &self.config
    }

    /// Counters for the last rendered frame.
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// Resizes the internal depth and multisample targets. Call when the
    /// window (or off-screen target) changes size.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) == (self.width, self.height) {
            return;
        }
        self.width = width;
        self.height = height;
        let (depth, msaa) = Self::create_targets(&self.gpu.device, self.format, width, height, self.samples);
        self.depth_view = depth;
        self.msaa_view = msaa;
    }

    // --- Resources -----------------------------------------------------------

    /// Uploads a static mesh. Returns `None` for an empty mesh.
    pub fn create_mesh(&mut self, mesh: &Mesh) -> Option<MeshId> {
        if mesh.indices.is_empty() || mesh.vertices.is_empty() {
            return None;
        }
        let device = &self.gpu.device;
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh vertices"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh indices"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let bytes = (mesh.vertices.len() * std::mem::size_of::<Vertex>() + mesh.indices.len() * 4) as u64;
        self.mesh_bytes += bytes;
        Some(self.meshes.insert(GpuMesh {
            vertices,
            indices,
            index_count: mesh.indices.len() as u32,
            bytes,
        }))
    }

    /// Frees a static mesh. Stale or already freed ids are ignored.
    pub fn destroy_mesh(&mut self, id: MeshId) {
        if let Some(m) = self.meshes.remove(id) {
            self.mesh_bytes -= m.bytes;
        }
    }

    /// Uploads a skinned mesh. Returns `None` for an empty mesh.
    pub fn create_skinned_mesh(&mut self, mesh: &SkinnedMesh) -> Option<SkinnedMeshId> {
        if mesh.indices.is_empty() || mesh.vertices.is_empty() {
            return None;
        }
        let device = &self.gpu.device;
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned vertices"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned indices"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Some(self.skinned_meshes.insert(GpuSkinnedMesh {
            vertices,
            indices,
            index_count: mesh.indices.len() as u32,
        }))
    }

    pub fn destroy_skinned_mesh(&mut self, id: SkinnedMeshId) {
        self.skinned_meshes.remove(id);
    }

    /// Creates a texture for the UI from tightly packed sRGB RGBA pixels.
    pub fn create_texture(&mut self, width: u32, height: u32, rgba: &[u8], filter: TextureFilter) -> TextureId {
        assert_eq!(rgba.len(), (width * height * 4) as usize, "pixel buffer size mismatch");
        let device = &self.gpu.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let sampler = match filter {
            TextureFilter::Nearest => &self.sampler_nearest,
            TextureFilter::Linear => &self.sampler_linear,
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui texture"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        let id = self.textures.insert(GpuTexture {
            texture,
            bind_group,
            width,
            height,
        });
        self.update_texture(id, rgba);
        id
    }

    /// Replaces the pixels of a texture. The size must match.
    pub fn update_texture(&mut self, id: TextureId, rgba: &[u8]) {
        let Some(t) = self.textures.get(id) else { return };
        assert_eq!(rgba.len(), (t.width * t.height * 4) as usize, "pixel buffer size mismatch");
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &t.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(t.width * 4),
                rows_per_image: Some(t.height),
            },
            wgpu::Extent3d {
                width: t.width,
                height: t.height,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn destroy_texture(&mut self, id: TextureId) {
        self.textures.remove(id);
    }

    /// Size of a texture in pixels.
    pub fn texture_size(&self, id: TextureId) -> Option<(u32, u32)> {
        self.textures.get(id).map(|t| (t.width, t.height))
    }

    // --- Off-screen rendering --------------------------------------------------

    /// Creates an off-screen colour target matching this renderer's format.
    /// Resize the renderer to the same size before drawing into it.
    pub fn create_offscreen_target(&self, width: u32, height: u32) -> OffscreenTarget {
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        OffscreenTarget {
            texture,
            view,
            width,
            height,
        }
    }

    /// Reads an off-screen target back as tightly packed RGBA bytes
    /// (top row first). Blocks until the GPU has finished.
    pub fn read_target(&self, target: &OffscreenTarget) -> Vec<u8> {
        let (w, h) = (target.width, target.height);
        let row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let device = &self.gpu.device;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll failed");
        rx.recv().expect("readback callback dropped").expect("readback mapping failed");
        let data = slice.get_mapped_range().expect("readback range");
        let bgra = matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as usize {
            let start = y * row as usize;
            let line = &data[start..start + (w * 4) as usize];
            if bgra {
                for px in line.chunks_exact(4) {
                    out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            } else {
                out.extend_from_slice(line);
            }
        }
        drop(data);
        buffer.unmap();
        out
    }

    // --- Drawing -------------------------------------------------------------

    fn build_globals(&self, frame: &Frame) -> Globals {
        let cam = &frame.camera;
        let env = &frame.env;
        let (right, up, forward) = cam.basis();
        let t = (cam.fov_y * 0.5).tan();
        let shadows_on = self.config.shadow_map_size > 0 && env.shadow_strength > 0.0;
        let shadow_size = self.config.shadow_map_size.max(1) as f32;
        let radius = env.shadow_distance.max(1.0);

        // Orthographic view from the sun, centred on the focus point and
        // snapped to whole shadow texels so shadows do not shimmer as the
        // focus moves.
        let sun = env.sun_direction.normalize_or_zero();
        let sun = if sun == Vec3::ZERO { Vec3::Y } else { sun };
        let light_up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let depth_range = radius * 6.0;
        let light_view = Mat4::look_at_rh(frame.focus + sun * depth_range * 0.5, frame.focus, light_up);
        let texel = 2.0 * radius / shadow_size;
        let mut centre = light_view.transform_point3(frame.focus);
        centre.x = (centre.x / texel).round() * texel - centre.x;
        centre.y = (centre.y / texel).round() * texel - centre.y;
        let snap = Mat4::from_translation(vec3(centre.x, centre.y, 0.0));
        let light_proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.1, depth_range);
        let shadow_view_proj = light_proj * snap * light_view;

        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let mut light_pos = [[0.0; 4]; MAX_LIGHTS];
        let mut light_color = [[0.0; 4]; MAX_LIGHTS];
        let lights = select_lights(&frame.lights, frame.focus);
        for (i, l) in lights.iter().enumerate() {
            light_pos[i] = v4(l.position, l.radius);
            light_color[i] = v4(l.color, 0.0);
        }
        // The see-through window is centred on the focus's chest height.
        let viewport = vec2(self.width as f32, self.height as f32);
        let reveal_at = frame.focus + Vec3::Y;
        let reveal = match cam.world_to_screen(reveal_at, viewport) {
            Some(p) if frame.reveal_radius > 0.0 => [
                p.x,
                p.y,
                frame.reveal_radius * viewport.y,
                cam.position.distance(reveal_at),
            ],
            _ => [0.0; 4],
        };
        Globals {
            view_proj: cam.view_proj().to_cols_array_2d(),
            shadow_view_proj: shadow_view_proj.to_cols_array_2d(),
            camera_pos: v4(cam.position, frame.time),
            cam_right: v4(right * (t * cam.aspect), 0.0),
            cam_up: v4(up * t, 0.0),
            cam_forward: v4(forward, 0.0),
            sun_dir: v4(sun, if shadows_on { env.shadow_strength.clamp(0.0, 1.0) } else { 0.0 }),
            sun_color: v4(env.sun_color, 0.0),
            ambient_sky: v4(env.ambient_sky, 0.0),
            ambient_ground: v4(env.ambient_ground, 0.0),
            sky_zenith: v4(env.sky_zenith, 0.0),
            sky_horizon: v4(env.sky_horizon, 0.0),
            fog: [env.fog_start, env.fog_end.max(env.fog_start + 1.0), env.fog_opacity, env.sea_level],
            water_shallow: v4(env.water_color, env.water_opacity),
            water_deep: v4(env.water_deep_color, env.water_depth_falloff),
            focus: v4(frame.focus, radius),
            misc: [env.wind, frame.far_inner_radius, self.width as f32, self.height as f32],
            shadow_params: [
                1.0 / shadow_size,
                texel * 1.6,
                env.stars.clamp(0.0, 1.0),
                lights.len() as f32,
            ],
            reveal,
            lamp: v4(env.lamp_color, env.lamp_strength.clamp(0.0, 1.0)),
            light_pos,
            light_color,
        }
    }

    /// Draws a frame into `target`, which must match the renderer's format
    /// and current size.
    pub fn render(&mut self, target: &wgpu::TextureView, frame: &Frame) {
        let mut stats = RenderStats {
            meshes: self.meshes.len(),
            mesh_bytes: self.mesh_bytes,
            ..Default::default()
        };

        // --- Upload per-frame data ---------------------------------------------
        let globals = self.build_globals(frame);
        let shadows_on = globals.sun_dir[3] > 0.0;
        self.gpu.queue.write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));

        // Instances, grouped by mesh so each mesh is one draw call.
        self.scratch_order.clear();
        self.scratch_order.extend(0..frame.instances.len() as u32);
        self.scratch_order.sort_by_key(|&i| frame.instances[i as usize].mesh.index());
        self.scratch_instances.clear();
        let mut batches: Vec<(MeshId, std::ops::Range<u32>, bool)> = Vec::new();
        for &i in &self.scratch_order {
            let inst = &frame.instances[i as usize];
            let n = self.scratch_instances.len() as u32;
            self.scratch_instances.push(InstanceRaw {
                model: inst.transform.to_cols_array_2d(),
                tint: inst.tint,
            });
            match batches.last_mut() {
                Some((mesh, range, shadow)) if *mesh == inst.mesh && *shadow == inst.cast_shadow => range.end = n + 1,
                _ => batches.push((inst.mesh, n..n + 1, inst.cast_shadow)),
            }
        }
        self.instance_buffer.upload(
            &self.gpu.device,
            &self.gpu.queue,
            bytemuck::cast_slice(&self.scratch_instances),
        );

        // Bone palettes: one aligned uniform block per skinned draw.
        let stride = self.bone_stride as usize;
        self.scratch_bones.clear();
        self.scratch_bones.resize(frame.skinned.len() * stride, 0);
        for (i, draw) in frame.skinned.iter().enumerate() {
            let block = &mut self.scratch_bones[i * stride..i * stride + BONE_BLOCK_SIZE as usize];
            let count = (draw.bone_count as usize).min(MAX_BONES);
            let first = draw.first_bone as usize;
            let mats = &frame.bones[first..first + count];
            block[..count * 64].copy_from_slice(bytemuck::cast_slice(mats));
            block[MAX_BONES * 64..].copy_from_slice(bytemuck::cast_slice(&draw.tint));
        }
        if self
            .bone_buffer
            .upload(&self.gpu.device, &self.gpu.queue, &self.scratch_bones)
        {
            self.bones_bind_group =
                Self::make_bones_bind_group(&self.gpu.device, &self.bones_layout, &self.bone_buffer.buffer);
        }

        self.immediate_buffer.upload(
            &self.gpu.device,
            &self.gpu.queue,
            bytemuck::cast_slice(&frame.immediate.vertices),
        );
        self.ui_buffer
            .upload(&self.gpu.device, &self.gpu.queue, bytemuck::cast_slice(&frame.ui.vertices));

        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame"),
        });

        // --- Pass 1: shadows -----------------------------------------------------
        if shadows_on {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.shadow_globals_bind_group, &[]);
            pass.set_pipeline(&self.pipelines.world_shadow);
            pass.set_vertex_buffer(1, self.identity_instance.slice(..));
            for id in &frame.shadow_world {
                if let Some(m) = self.meshes.get(*id) {
                    pass.set_vertex_buffer(0, m.vertices.slice(..));
                    pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..m.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                }
            }
            if !batches.is_empty() {
                pass.set_vertex_buffer(1, self.instance_buffer.buffer.slice(..));
                for (mesh, range, shadow) in &batches {
                    if !*shadow {
                        continue;
                    }
                    if let Some(m) = self.meshes.get(*mesh) {
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, range.clone());
                        stats.draw_calls += 1;
                    }
                }
            }
            if !frame.skinned.is_empty() {
                pass.set_pipeline(&self.pipelines.skinned_shadow);
                for (i, draw) in frame.skinned.iter().enumerate() {
                    if let Some(m) = self.skinned_meshes.get(draw.mesh) {
                        pass.set_bind_group(1, &self.bones_bind_group, &[(i as u64 * self.bone_stride) as u32]);
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                    }
                }
            }
        }

        // --- Pass 2: the scene -----------------------------------------------------
        {
            let (view, resolve, store) = match &self.msaa_view {
                Some(msaa) => (msaa, Some(target), wgpu::StoreOp::Discard),
                None => (target, None, wgpu::StoreOp::Store),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    // Reversed depth: 0 is infinitely far away.
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.globals_bind_group, &[]);

            pass.set_pipeline(&self.pipelines.sky);
            pass.draw(0..3, 0..1);
            stats.draw_calls += 1;

            // Terrain chunks and anything else already in world space.
            pass.set_pipeline(&self.pipelines.world);
            pass.set_vertex_buffer(1, self.identity_instance.slice(..));
            for id in &frame.world {
                if let Some(m) = self.meshes.get(*id) {
                    pass.set_vertex_buffer(0, m.vertices.slice(..));
                    pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..m.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                    stats.triangles += (m.index_count / 3) as u64;
                }
            }
            // Instanced models.
            if !batches.is_empty() {
                pass.set_vertex_buffer(1, self.instance_buffer.buffer.slice(..));
                for (mesh, range, _) in &batches {
                    if let Some(m) = self.meshes.get(*mesh) {
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, range.clone());
                        stats.draw_calls += 1;
                        stats.triangles += (m.index_count / 3) as u64 * (range.end - range.start) as u64;
                    }
                }
            }
            // Characters.
            if !frame.skinned.is_empty() {
                pass.set_pipeline(&self.pipelines.skinned);
                for (i, draw) in frame.skinned.iter().enumerate() {
                    if let Some(m) = self.skinned_meshes.get(draw.mesh) {
                        pass.set_bind_group(1, &self.bones_bind_group, &[(i as u64 * self.bone_stride) as u32]);
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                        stats.triangles += (m.index_count / 3) as u64;
                    }
                }
            }
            // Distant terrain.
            if !frame.far.is_empty() {
                pass.set_pipeline(&self.pipelines.far);
                pass.set_vertex_buffer(1, self.identity_instance.slice(..));
                for id in &frame.far {
                    if let Some(m) = self.meshes.get(*id) {
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                        stats.triangles += (m.index_count / 3) as u64;
                    }
                }
            }
            // Water goes last among the lit geometry: it blends over
            // everything beneath it.
            if !frame.water.is_empty() {
                pass.set_pipeline(&self.pipelines.river);
                for id in &frame.water {
                    if let Some(m) = self.meshes.get(*id) {
                        pass.set_vertex_buffer(0, m.vertices.slice(..));
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                        stats.triangles += (m.index_count / 3) as u64;
                    }
                }
            }
            if frame.env.ocean {
                if let Some(m) = self.meshes.get(self.ocean_mesh) {
                    pass.set_pipeline(&self.pipelines.ocean);
                    pass.set_vertex_buffer(0, m.vertices.slice(..));
                    pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..m.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                    stats.triangles += 2;
                }
            }
            if !frame.immediate.vertices.is_empty() {
                pass.set_pipeline(&self.pipelines.immediate);
                pass.set_vertex_buffer(0, self.immediate_buffer.buffer.slice(..));
                pass.draw(0..frame.immediate.vertices.len() as u32, 0..1);
                stats.draw_calls += 1;
            }
        }

        // --- Pass 3: UI ------------------------------------------------------------
        if !frame.ui.vertices.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines.ui);
            pass.set_bind_group(0, &self.globals_bind_group, &[]);
            pass.set_vertex_buffer(0, self.ui_buffer.buffer.slice(..));
            for (texture, range) in &frame.ui.commands {
                if range.is_empty() {
                    continue;
                }
                let id = texture.unwrap_or(self.font_texture);
                if let Some(t) = self.textures.get(id) {
                    pass.set_bind_group(1, &t.bind_group, &[]);
                    pass.draw(range.clone(), 0..1);
                    stats.draw_calls += 1;
                }
            }
        }

        self.gpu.queue.submit([encoder.finish()]);
        self.stats = stats;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(x: f32) -> PointLight {
        PointLight { position: vec3(x, 2.0, 0.0), color: Vec3::ONE, radius: 8.0 }
    }

    #[test]
    fn globals_match_the_shader_layout() {
        // 2 matrices, 18 vectors and two arrays of MAX_LIGHTS vectors, as
        // declared in common.wgsl.
        assert_eq!(std::mem::size_of::<Globals>(), 2 * 64 + 18 * 16 + 2 * MAX_LIGHTS * 16);
        assert!(COMMON.contains(&format!("light_pos: array<vec4<f32>, {MAX_LIGHTS}>")));
        assert!(COMMON.contains(&format!("light_color: array<vec4<f32>, {MAX_LIGHTS}>")));
        assert!(LIGHTING.contains(&format!("min(i32(G.shadow_params.w), {MAX_LIGHTS})")));
    }

    #[test]
    fn a_few_lights_all_shine_at_full_strength() {
        let lights: Vec<PointLight> = (0..MAX_LIGHTS).map(|i| light(i as f32 * 30.0)).collect();
        let chosen = select_lights(&lights, Vec3::ZERO);
        assert_eq!(chosen.len(), MAX_LIGHTS);
        assert!(chosen.iter().all(|l| l.color == Vec3::ONE));
        assert!(select_lights(&[], Vec3::ZERO).is_empty());
    }

    #[test]
    fn the_nearest_lights_win_and_hand_over_without_popping() {
        // A long street of lamps, one every 4 units.
        let street: Vec<PointLight> = (0..200).map(|i| light(i as f32 * 4.0)).collect();
        let brightness_at = |focus_x: f32, lamp_x: f32| {
            select_lights(&street, vec3(focus_x, 0.0, 0.0))
                .iter()
                .find(|l| l.position.x == lamp_x)
                .map_or(0.0, |l| l.color.x)
        };
        let chosen = select_lights(&street, vec3(400.0, 0.0, 0.0));
        assert!(chosen.len() <= MAX_LIGHTS && chosen.len() >= MAX_LIGHTS / 2);
        // The ones kept are the ones around the focus...
        assert!(chosen.iter().all(|l| (l.position.x - 400.0).abs() <= 4.0 * MAX_LIGHTS as f32 / 2.0 + 4.0));
        // ...the nearest at full strength.
        assert_eq!(brightness_at(400.0, 400.0), 1.0);
        // Walking down the street, no lamp ever changes brightness abruptly.
        for lamp in [360.0, 400.0, 440.0] {
            let mut prev = brightness_at(300.0, lamp);
            let mut x = 300.0;
            while x < 500.0 {
                x += 0.25;
                let now = brightness_at(x, lamp);
                assert!((now - prev).abs() < 0.06, "lamp {lamp} pops at {x}: {prev} -> {now}");
                prev = now;
            }
        }
    }
}
