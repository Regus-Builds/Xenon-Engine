//! The application loop: a window, a renderer, input and timing, driving a
//! [`Game`].
//!
//! ```no_run
//! use xenon::app::{run, AppConfig, Engine, Game};
//! use xenon::render::Frame;
//!
//! struct MyGame;
//!
//! impl Game for MyGame {
//!     fn update(&mut self, _engine: &mut Engine, _dt: f32) {}
//!     fn render(&mut self, _engine: &mut Engine, _frame: &mut Frame) {}
//! }
//!
//! run(AppConfig::default(), |_engine| MyGame).unwrap();
//! ```
//!
//! The same game can be driven without a window through [`Headless`], which
//! renders off-screen - useful for automated tests, screenshots and
//! servers.

use crate::input::{Input, MouseButton};
use crate::math::*;
use crate::render::{Frame, Gpu, GpuError, OffscreenTarget, Renderer, RendererConfig, TargetFormat};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{Fullscreen, Window, WindowId};

/// Window and renderer settings.
#[derive(Clone, Debug)]
pub struct AppConfig {
    pub title: String,
    /// Initial window size in logical pixels (or the exact off-screen size
    /// when running headless).
    pub width: u32,
    pub height: u32,
    /// Synchronise presentation with the display refresh.
    pub vsync: bool,
    pub resizable: bool,
    /// Start borderless and filling the screen instead of in a window.
    pub fullscreen: bool,
    pub renderer: RendererConfig,
    /// Longest time step passed to `update`, in seconds. Longer frames
    /// (after a stall or a breakpoint) are clamped to this.
    pub max_delta: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        AppConfig {
            title: "Xenon".into(),
            width: 1280,
            height: 720,
            vsync: true,
            resizable: true,
            fullscreen: false,
            renderer: RendererConfig::default(),
            max_delta: 0.1,
        }
    }
}

/// Why the application could not start or continue.
#[derive(Debug)]
pub enum AppError {
    Gpu(GpuError),
    Window(String),
    Io(std::io::Error),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Gpu(e) => write!(f, "{e}"),
            AppError::Window(e) => write!(f, "window error: {e}"),
            AppError::Io(e) => write!(f, "i/o error: {e}"),
        }
    }
}

impl std::error::Error for AppError {}

impl From<GpuError> for AppError {
    fn from(e: GpuError) -> Self {
        AppError::Gpu(e)
    }
}

impl From<std::io::Error> for AppError {
    fn from(e: std::io::Error) -> Self {
        AppError::Io(e)
    }
}

/// Frame timing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Time {
    /// Seconds since the previous update (clamped to `max_delta`).
    pub delta: f32,
    /// Seconds of game time since start.
    pub elapsed: f32,
    /// Number of updates so far.
    pub frame: u64,
    /// Smoothed frames per second.
    pub fps: f32,
    smoothed_delta: f32,
}

impl Time {
    fn advance(&mut self, dt: f32, raw_dt: f32) {
        self.delta = dt;
        self.elapsed += dt;
        self.frame += 1;
        // The first frame's time is start-up noise; smooth frame *time*
        // from the second onwards (averaging rates would favour spikes).
        if self.frame >= 2 && raw_dt > 0.0 {
            self.smoothed_delta = if self.smoothed_delta == 0.0 {
                raw_dt
            } else {
                lerp(self.smoothed_delta, raw_dt, 0.1)
            };
            self.fps = 1.0 / self.smoothed_delta;
        }
    }
}

/// Everything the engine provides to a game.
pub struct Engine {
    pub renderer: Renderer,
    pub input: Input,
    pub time: Time,
    window: Option<Arc<Window>>,
    quit: bool,
    screenshot: Option<PathBuf>,
}

impl Engine {
    /// Asks the application to close after this frame.
    pub fn quit(&mut self) {
        self.quit = true;
    }

    pub fn quit_requested(&self) -> bool {
        self.quit
    }

    /// The window, or `None` when running headless.
    pub fn window(&self) -> Option<&Window> {
        self.window.as_deref()
    }

    pub fn is_headless(&self) -> bool {
        self.window.is_none()
    }

    /// Size of the drawing area in pixels.
    pub fn screen_size(&self) -> Vec2 {
        let (w, h) = self.renderer.size();
        vec2(w as f32, h as f32)
    }

    /// Physical pixels per logical pixel (1.0 on ordinary displays, 2.0 on
    /// high-density ones). Multiply UI sizes by this to keep them readable.
    pub fn scale_factor(&self) -> f32 {
        self.window.as_ref().map_or(1.0, |w| w.scale_factor() as f32)
    }

    /// Switches between a window and borderless full screen on the
    /// monitor the window is on. Does nothing when headless.
    pub fn set_fullscreen(&self, on: bool) {
        if let Some(w) = &self.window {
            w.set_fullscreen(on.then_some(Fullscreen::Borderless(None)));
        }
    }

    pub fn is_fullscreen(&self) -> bool {
        self.window.as_ref().is_some_and(|w| w.fullscreen().is_some())
    }

    pub fn set_title(&self, title: &str) {
        if let Some(w) = &self.window {
            w.set_title(title);
        }
    }

    /// Saves the next rendered frame as a PNG.
    pub fn request_screenshot(&mut self, path: impl Into<PathBuf>) {
        self.screenshot = Some(path.into());
    }
}

/// A game driven by the engine.
pub trait Game: 'static {
    /// Advances the simulation by `dt` seconds.
    fn update(&mut self, engine: &mut Engine, dt: f32);

    /// Fills in the frame to draw. Called once per displayed frame, after
    /// `update`.
    fn render(&mut self, engine: &mut Engine, frame: &mut Frame);

    /// Called once when the window is closing.
    fn shutdown(&mut self, _engine: &mut Engine) {}
}

fn save_frame(renderer: &mut Renderer, frame: &Frame, path: &Path) -> std::io::Result<()> {
    let (w, h) = renderer.size();
    let target = renderer.create_offscreen_target(w, h);
    renderer.render(target.view(), frame);
    let pixels = renderer.read_target(&target);
    crate::image::save_png(path, w, h, &pixels)
}

// --- Windowed -----------------------------------------------------------------

struct Running<G> {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    view_format: wgpu::TextureFormat,
    engine: Engine,
    game: G,
    frame: Frame,
    last: Instant,
}

struct WindowApp<G, F> {
    config: AppConfig,
    init: Option<F>,
    running: Option<Running<G>>,
    error: Option<AppError>,
}

impl<G: Game, F: FnOnce(&mut Engine) -> G> WindowApp<G, F> {
    fn start(&mut self, event_loop: &ActiveEventLoop) -> Result<Running<G>, AppError> {
        let config = &self.config;
        let attributes = Window::default_attributes()
            .with_title(&config.title)
            .with_inner_size(LogicalSize::new(config.width, config.height))
            .with_resizable(config.resizable)
            .with_fullscreen(config.fullscreen.then_some(Fullscreen::Borderless(None)));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|e| AppError::Window(e.to_string()))?,
        );

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            event_loop.owned_display_handle(),
        )));
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| GpuError::Surface(e.to_string()))?;
        let gpu = pollster::block_on(Gpu::from_instance(instance, Some(&surface)))?;

        let size = window.inner_size();
        let (width, height) = (size.width.max(1), size.height.max(1));
        let caps = surface.get_capabilities(&gpu.adapter);
        if caps.formats.is_empty() {
            return Err(GpuError::Surface("the adapter cannot present to this window".into()).into());
        }
        // Shading happens in linear light, so the image must be encoded to
        // sRGB on its way to the screen: prefer an sRGB surface, otherwise
        // view a linear one through an sRGB view.
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.remove_srgb_suffix() != *f)
            .unwrap_or(caps.formats[0]);
        let view_format = surface_format.add_srgb_suffix();
        let present_mode = if config.vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let mut surface_config = surface
            .get_default_config(&gpu.adapter, width, height)
            .ok_or_else(|| GpuError::Surface("the adapter cannot present to this window".into()))?;
        surface_config.format = surface_format;
        surface_config.present_mode = present_mode;
        surface_config.view_formats = if view_format != surface_format {
            vec![view_format]
        } else {
            vec![]
        };
        surface.configure(&gpu.device, &surface_config);
        log::info!(
            "window {width}x{height}, surface {surface_format:?} viewed as {view_format:?}, {present_mode:?}"
        );

        let renderer = Renderer::new(gpu, view_format, width, height, config.renderer);
        let mut engine = Engine {
            renderer,
            input: Input::default(),
            time: Time::default(),
            window: Some(window.clone()),
            quit: false,
            screenshot: None,
        };
        let init = self.init.take().expect("the game is only created once");
        let game = init(&mut engine);
        Ok(Running {
            window,
            surface,
            surface_config,
            view_format,
            engine,
            game,
            frame: Frame::default(),
            last: Instant::now(),
        })
    }
}

impl<G> Running<G> {
    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimised
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface
            .configure(&self.engine.renderer.gpu().device, &self.surface_config);
        self.engine.renderer.resize(width, height);
    }
}

impl<G: Game> Running<G> {
    fn redraw(&mut self, max_delta: f32) {
        let now = Instant::now();
        let raw_dt = (now - self.last).as_secs_f32();
        self.last = now;
        let dt = raw_dt.min(max_delta);
        self.engine.time.advance(dt, raw_dt);

        self.game.update(&mut self.engine, dt);

        self.frame.clear();
        self.frame.time = self.engine.time.elapsed;
        self.frame.ui.screen = self.engine.screen_size();
        self.game.render(&mut self.engine, &mut self.frame);
        self.engine.input.end_frame();

        let (texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => (t, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => (t, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                let size = self.window.inner_size();
                self.resize(size.width, size.height);
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("could not acquire a frame to draw into");
                return;
            }
        };
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.view_format),
            ..Default::default()
        });
        self.engine.renderer.render(&view, &self.frame);
        self.window.pre_present_notify();
        self.engine.renderer.gpu().queue.present(texture);

        if let Some(path) = self.engine.screenshot.take() {
            match save_frame(&mut self.engine.renderer, &self.frame, &path) {
                Ok(()) => log::info!("saved screenshot to {}", path.display()),
                Err(e) => log::error!("could not save screenshot to {}: {e}", path.display()),
            }
        }
        if suboptimal {
            let size = self.window.inner_size();
            self.resize(size.width, size.height);
        }
    }
}

impl<G: Game, F: FnOnce(&mut Engine) -> G> ApplicationHandler for WindowApp<G, F> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() || self.init.is_none() {
            return;
        }
        match self.start(event_loop) {
            Ok(running) => {
                running.window.request_redraw();
                self.running = Some(running);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(app) = self.running.as_mut() else { return };
        let input = &mut app.engine.input;
        match event {
            WindowEvent::CloseRequested => {
                app.game.shutdown(&mut app.engine);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => app.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                app.redraw(self.config.max_delta);
                if app.engine.quit {
                    app.game.shutdown(&mut app.engine);
                    event_loop.exit();
                }
            }
            WindowEvent::Focused(false) => input.release_all(),
            WindowEvent::KeyboardInput { event, .. } => {
                let down = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    input.inject_key(code, down);
                }
                if down {
                    if let Some(text) = &event.text {
                        input.inject_text(text);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                input.inject_mouse_move(vec2(position.x as f32, position.y as f32));
            }
            WindowEvent::CursorLeft { .. } => input.inject_mouse_left(),
            WindowEvent::MouseInput { state, button, .. } => {
                let button = match button {
                    winit::event::MouseButton::Left => Some(MouseButton::Left),
                    winit::event::MouseButton::Right => Some(MouseButton::Right),
                    winit::event::MouseButton::Middle => Some(MouseButton::Middle),
                    _ => None,
                };
                if let Some(button) = button {
                    input.inject_button(button, state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                input.inject_scroll(match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                });
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Draw continuously.
        if let Some(app) = &self.running {
            app.window.request_redraw();
        }
    }
}

/// Opens a window and runs a game in it until it is closed.
///
/// `init` builds the game once the renderer exists, so it can create
/// meshes and textures. Must be called from the main thread.
pub fn run<G: Game>(config: AppConfig, init: impl FnOnce(&mut Engine) -> G) -> Result<(), AppError> {
    let event_loop = EventLoop::new().map_err(|e| AppError::Window(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = WindowApp {
        config,
        init: Some(init),
        running: None,
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| AppError::Window(e.to_string()))?;
    match app.error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

// --- Headless -----------------------------------------------------------------

/// Runs a game without a window, rendering off-screen on demand.
pub struct Headless<G: Game> {
    pub engine: Engine,
    pub game: G,
    frame: Frame,
    target: OffscreenTarget,
}

impl<G: Game> Headless<G> {
    /// Creates the renderer (falling back to a software rasteriser when
    /// there is no GPU) and builds the game.
    pub fn new(config: &AppConfig, init: impl FnOnce(&mut Engine) -> G) -> Result<Self, AppError> {
        let gpu = Gpu::headless()?;
        log::info!("headless on {}", gpu.adapter_summary());
        let (width, height) = (config.width.max(1), config.height.max(1));
        let renderer = Renderer::new(gpu, TargetFormat::Rgba8UnormSrgb, width, height, config.renderer);
        let target = renderer.create_offscreen_target(width, height);
        let mut engine = Engine {
            renderer,
            input: Input::default(),
            time: Time::default(),
            window: None,
            quit: false,
            screenshot: None,
        };
        let game = init(&mut engine);
        Ok(Headless {
            engine,
            game,
            frame: Frame::default(),
            target,
        })
    }

    /// Advances the game by one update of `dt` seconds (without drawing).
    pub fn update(&mut self, dt: f32) {
        self.engine.time.advance(dt, dt);
        self.game.update(&mut self.engine, dt);
        self.engine.input.end_frame();
    }

    /// Advances the game by `frames` updates of `dt` seconds each.
    pub fn run(&mut self, frames: u32, dt: f32) {
        for _ in 0..frames {
            self.update(dt);
        }
    }

    /// Draws the current state and returns it as RGBA pixels (top row
    /// first), `width * height * 4` bytes.
    pub fn render(&mut self) -> Vec<u8> {
        self.frame.clear();
        self.frame.time = self.engine.time.elapsed;
        self.frame.ui.screen = self.engine.screen_size();
        self.game.render(&mut self.engine, &mut self.frame);
        self.engine.renderer.render(self.target.view(), &self.frame);
        self.engine.renderer.read_target(&self.target)
    }

    /// Draws the current state and saves it as a PNG.
    pub fn screenshot(&mut self, path: impl AsRef<Path>) -> Result<(), AppError> {
        let pixels = self.render();
        let (w, h) = self.engine.renderer.size();
        crate::image::save_png(path.as_ref(), w, h, &pixels)?;
        Ok(())
    }

    /// The frame most recently filled in by [`Headless::render`].
    pub fn last_frame(&self) -> &Frame {
        &self.frame
    }
}
