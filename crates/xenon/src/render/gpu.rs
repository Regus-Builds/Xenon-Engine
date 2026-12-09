//! GPU device setup.

use std::fmt;

/// Why the GPU could not be initialised.
#[derive(Debug)]
pub enum GpuError {
    /// No graphics adapter (hardware or software) is available.
    NoAdapter(String),
    /// The adapter refused to create a device.
    Device(String),
    /// The window surface could not be created or configured.
    Surface(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no usable graphics adapter: {e}"),
            GpuError::Device(e) => write!(f, "could not create a graphics device: {e}"),
            GpuError::Surface(e) => write!(f, "could not set up the window surface: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// The wgpu objects everything else is built on.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    /// Creates a device with no window attached, for off-screen rendering
    /// (screenshots, tests, servers). Works with software rasterisers such
    /// as lavapipe when no GPU is present.
    pub fn headless() -> Result<Gpu, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        pollster::block_on(Self::from_instance(instance, None))
    }

    /// Picks an adapter (preferring a discrete GPU, compatible with
    /// `surface` if given) and opens a device on it.
    pub async fn from_instance(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Gpu, GpuError> {
        let mut adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
                ..Default::default()
            })
            .await;
        if adapter.is_err() {
            // Fall back to a software adapter rather than giving up.
            adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::None,
                    force_fallback_adapter: true,
                    compatible_surface: surface,
                    ..Default::default()
                })
                .await;
        }
        let adapter = adapter.map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        log::info!(
            "graphics adapter: {} ({:?}, {:?})",
            info.name,
            info.device_type,
            info.backend
        );

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("xenon device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;

        Ok(Gpu {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Human-readable description of the adapter in use.
    pub fn adapter_summary(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}
