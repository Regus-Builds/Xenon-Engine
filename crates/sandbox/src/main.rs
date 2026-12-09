//! Xenon sandbox: walk a low-poly character around a procedurally
//! generated world.
//!
//! Run `sandbox --help` for the options.

mod game;
mod hud;
mod interact;

use game::{Options, Sandbox};
use xenon::app::{run, AppConfig, Headless};

const HELP: &str = "\
Xenon sandbox

USAGE:
    sandbox [OPTIONS]

WORLD:
    --seed <N>            World seed (default 1)
    --size <SIZE>         small | medium | large | huge, or a number of
                          chunks per side (a chunk is 32 tiles; default medium)
    --view <TILES>        View distance in tiles (default 400)
    --time <HOURS>        Starting time of day, 0-24 (default 10)
    --npcs <N>            Number of wandering villagers (default 24)
    --animals <N>         Number of farm and wild animals (default 40)
    --start <X,Z>         Start at this tile instead of the main village

WINDOW:
    --width <PX>          Window width (default 1280)
    --height <PX>         Window height (default 720)
    --fullscreen          Fill the screen instead of opening a window
    --no-vsync            Do not wait for the display refresh
    --msaa <1|4>          Anti-aliasing samples (default 4)

AUTOMATION:
    --benchmark <SECS>    Run around on autopilot for a while, print timing
                          statistics and exit
    --headless            Do not open a window; simulate, write a screenshot
                          and exit (works without a GPU via software rendering)
    --frames <N>          Frames to simulate when headless (default 90)
    --screenshot <PATH>   Where the headless screenshot goes (default
                          xenon-sandbox.png); with --benchmark in a window,
                          also saves the final frame there
    --camera <YAW,PITCH,DIST>
                          Starting camera orbit, angles in degrees

CONTROLS:
    Left click            Walk to a tile (hold Shift to run there)
    W A S D               Walk relative to the camera
    R                     Toggle running
    Right/middle drag     Orbit the camera        Arrow keys also orbit
    Scroll wheel          Zoom                    Page Up/Down also zoom
    Space                 Wave
    M                     World map               N  Toggle minimap
    [ and ]               Turn the clock back / forward an hour
    T                     Fast-forward time       P  Pause time
    F1                    Help                    F3 Debug statistics
    F11                   Full screen             F12 Save a screenshot
    Esc                   Quit
";

fn parse_args() -> Result<(Options, AppConfig), String> {
    let mut opts = Options::default();
    let mut app = AppConfig {
        title: "Xenon sandbox".into(),
        ..Default::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("{name}: '{v}' is not a valid number"))
        }
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--seed" => opts.seed = num("--seed", value("--seed")?)?,
            "--size" => {
                let v = value("--size")?;
                opts.size_chunks = match v.as_str() {
                    "small" => 32,
                    "medium" => 128,
                    "large" => 256,
                    "huge" => 512,
                    _ => num::<i32>("--size", v)?.clamp(4, 1024),
                };
            }
            "--view" => opts.view_distance = num::<f32>("--view", value("--view")?)?.clamp(64.0, 2048.0),
            "--time" => opts.start_hour = num("--time", value("--time")?)?,
            "--npcs" => opts.npcs = num("--npcs", value("--npcs")?)?,
            "--animals" => opts.animals = num("--animals", value("--animals")?)?,
            "--width" => app.width = num("--width", value("--width")?)?,
            "--height" => app.height = num("--height", value("--height")?)?,
            "--fullscreen" => app.fullscreen = true,
            "--no-vsync" => app.vsync = false,
            "--msaa" => app.renderer.msaa_samples = num("--msaa", value("--msaa")?)?,
            "--benchmark" => {
                opts.benchmark = Some(num("--benchmark", value("--benchmark")?)?);
                app.vsync = false;
            }
            "--headless" => opts.headless = true,
            "--frames" => opts.frames = num("--frames", value("--frames")?)?,
            "--screenshot" => opts.screenshot = Some(value("--screenshot")?),
            "--camera" => {
                let v = value("--camera")?;
                let parts: Vec<f32> = v
                    .split(',')
                    .map(|p| p.trim().parse::<f32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("--camera: '{v}' is not YAW,PITCH,DIST"))?;
                if parts.len() != 3 {
                    return Err(format!("--camera: '{v}' is not YAW,PITCH,DIST"));
                }
                opts.camera = Some((parts[0].to_radians(), parts[1].to_radians(), parts[2]));
            }
            "--start" => {
                let v = value("--start")?;
                let parts: Vec<i32> = v
                    .split(',')
                    .map(|p| p.trim().parse::<i32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("--start: '{v}' is not X,Z"))?;
                if parts.len() != 2 {
                    return Err(format!("--start: '{v}' is not X,Z"));
                }
                opts.start = Some(xenon::math::ivec2(parts[0], parts[1]));
            }
            other => return Err(format!("unknown option '{other}' (try --help)")),
        }
    }
    Ok((opts, app))
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let (opts, app) = match parse_args() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let result = if opts.headless {
        run_headless(opts, app)
    } else {
        run(app, move |engine| Sandbox::new(engine, opts))
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run_headless(opts: Options, app: AppConfig) -> Result<(), xenon::app::AppError> {
    let frames = opts.frames;
    let path = opts.screenshot.clone().unwrap_or_else(|| "xenon-sandbox.png".into());
    let benchmark = opts.benchmark;
    let start = std::time::Instant::now();
    let mut headless = Headless::new(&app, move |engine| Sandbox::new(engine, opts))?;
    println!("start-up: {:.2?}", start.elapsed());

    let dt = 1.0 / 30.0;
    if let Some(seconds) = benchmark {
        // Draw every frame, as a window would.
        let mut frames_drawn = 0u32;
        let begin = std::time::Instant::now();
        while begin.elapsed().as_secs_f32() < seconds && !headless.engine.quit_requested() {
            headless.update(dt);
            headless.render();
            frames_drawn += 1;
        }
        let secs = begin.elapsed().as_secs_f32();
        println!(
            "headless benchmark: {frames_drawn} frames in {secs:.1}s = {:.1} fps",
            frames_drawn as f32 / secs
        );
        headless.game.print_report(&headless.engine);
    } else {
        let begin = std::time::Instant::now();
        headless.run(frames, dt);
        println!("simulated {frames} frames in {:.2?}", begin.elapsed());
    }
    let begin = std::time::Instant::now();
    headless.screenshot(&path)?;
    println!("rendered {path} in {:.2?}", begin.elapsed());
    println!("{}", headless.game.status_line(&headless.engine));
    Ok(())
}
