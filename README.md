# Xenon Engine

A 3D game engine for low-poly, old-school-MMO-style games: flat-shaded
terrain on a tile grid, chunky third-person characters, click-to-move, and
large **finite** worlds that are generated procedurally from a seed.

Written in Rust on [wgpu](https://wgpu.rs) (Vulkan, Metal, DirectX 12 or
OpenGL), with no art assets at all - every tree, house, rock, person and
animal is built from code.

![A village](docs/images/village.png)

| | |
|---|---|
| ![Characters in the village square](docs/images/characters.png) | ![A river and a ford](docs/images/river.png) |
| ![Dusk in a 16,384-tile world](docs/images/dusk.png) | ![World map of seed 1](docs/images/worldmap.png) |
| ![Cattle and sheep at the edge of a village](docs/images/herd.png) | ![The procedural bodies](docs/images/animals.png) |

![Right-click options and the chat box](docs/images/menu.png)

![The village at night](docs/images/night.png)

## Quick start

You need [Rust](https://rustup.rs) 1.87 or newer and a working graphics
driver.

```sh
cargo run --release --bin sandbox
```

This opens the sandbox: you start in the square of the largest village.
Villagers stroll about, sheep, cattle and pigs graze in the fields around
it, and further out there are deer (which run from you) and wolves.

| Input | Action |
|---|---|
| Left click | Walk to a tile (hold Shift to run) - also works on the minimap |
| Right click | List everything you can do with what is under the pointer: walk, greet, examine |
| W A S D | Walk relative to the camera |
| R | Toggle running |
| Right or middle drag, arrow keys | Orbit the camera |
| Scroll wheel, Page Up / Page Down | Zoom |
| Click a villager | Say hello |
| Space | Wave |
| M / N | World map / minimap |
| `[` `]` / T / P | Change the hour / fast-forward / pause the clock |
| F1 / F3 | Help / debug statistics |
| F11 / F12 | Full screen / screenshot |
| Esc | Quit |

Useful options (`sandbox --help` lists them all):

```sh
cargo run --release --bin sandbox -- --seed 7 --size huge      # a 16,384 x 16,384 tile world
cargo run --release --bin sandbox -- --view 700                # see further
cargo run --release --bin sandbox -- --benchmark 30            # autopilot + timing report
cargo run --release --bin sandbox -- --headless --screenshot shot.png   # no window needed
cargo run --release -p xenon --example worldmap -- 7 256 map.png        # preview a seed's map
cargo run --release -p xenon --example minimal                 # the ~100-line example game
cargo run --release -p xenon --example bestiary                # every body and its animations
```

**Testing:** see [docs/TESTING.md](docs/TESTING.md) for the full checklist.
The short version is `cargo test --workspace`. There is deliberately no CI
configuration in this repository; everything runs locally.

## What is in the box

**Worlds**

- Finite worlds from 1,024 to 16,384+ tiles across, generated
  deterministically from a seed; the same seed always gives the same world.
- The sea always surrounds the land, so the edge of the world is never a
  wall.
- Continents, hills and mountain ranges; fourteen biomes chosen by climate
  (temperature falls towards the north and with altitude).
- **Rivers** found by a drainage analysis of the whole map, so they always
  run downhill to the sea, with shallow fords.
- **Villages** on flat temperate land, with houses, a well, market stalls
  and clutter, joined by **roads** that pick gentle routes.
- Thirty-one kinds of procedurally modelled scenery.
- Chunks stream in around the player on background threads at four levels
  of detail; beyond them the whole world is always visible as distant
  terrain.

**Rendering**

- Flat-shaded low-poly look with soft blended ground colours.
- Sun shadows, distance fog, an animated ocean and rivers, wind-swayed
  foliage, a day/night cycle, 4x MSAA.
- After dark the stars come out, lamp posts and cottage windows glow and
  lamps cast pools of light: up to 16 point lights a frame, plus self-lit
  surfaces.
- A see-through window that stops trees and roofs hiding the player.
- A 2D layer for HUDs (text, rectangles, images) and a 3D immediate layer
  for markers.
- Off-screen rendering for screenshots and automated tests.

**Characters and gameplay**

- Procedural humanoids (body shape, clothes, hair, hats, capes) with rigid
  skeletal animation: idle, walk, run and wave, cross-faded.
- Procedural four-legged animals from one adjustable body plan - sheep,
  cows, pigs, deer and wolves are presets - that walk, gallop and graze.
- Tile-based movement with A* pathfinding and click-to-move.
- Exact mouse picking of the ground, characters and scenery, which the
  sandbox uses for old-MMO-style right-click menus, hover text and a chat
  box.
- A smoothed third-person orbit camera that stays out of the terrain.

## World sizes

| `--size` | Chunks | Tiles | Planning time* |
|---|---|---|---|
| `small` | 32 x 32 | 1,024 x 1,024 | 0.05 s |
| `medium` (default) | 128 x 128 | 4,096 x 4,096 | 0.2 s |
| `large` | 256 x 256 | 8,192 x 8,192 | 1 s |
| `huge` | 512 x 512 | 16,384 x 16,384 | 1 s |

\* Release build on a 4-core cloud VM. Planning (surveying the world,
rivers, villages, roads) happens once at start-up; after that only the
chunks near the player exist in memory, so the cost of playing does not
depend on world size. A chunk takes about 1.5 ms of one worker thread to
generate and mesh.

## Using the engine

Add the `xenon` crate as a path dependency and implement `Game`:

```rust
use xenon::app::{run, AppConfig, Engine, Game};
use xenon::render::Frame;

struct MyGame { /* terrain, characters, camera ... */ }

impl Game for MyGame {
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        // read engine.input, move things, stream terrain
    }
    fn render(&mut self, engine: &mut Engine, frame: &mut Frame) {
        // set frame.camera and frame.env, queue meshes, draw the HUD
    }
}

fn main() {
    run(AppConfig::default(), |engine| MyGame { /* ... */ }).unwrap();
}
```

[`crates/xenon/examples/minimal.rs`](crates/xenon/examples/minimal.rs) is a
complete game in about a hundred lines: a world, a walking character and a
camera. [`crates/sandbox`](crates/sandbox) builds on the same pieces to add
villagers, animals, right-click menus, a minimap, a world map and a HUD.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the engine is put
together, and `cargo doc -p xenon --open` gives the API reference.

## Platform notes

- **Windows / macOS**: nothing extra to install.
- **Linux**: needs Vulkan (or OpenGL) drivers and the usual X11/Wayland
  libraries, which desktop installations already have. On a machine without
  a GPU, Mesa's software renderer works too
  (`sudo apt install mesa-vulkan-drivers`), just slowly.
- Set `WGPU_BACKEND=vulkan|metal|dx12|gl` to force a backend, and
  `RUST_LOG=debug` for more logging.

## Repository layout

```
crates/xenon/          the engine (library)
  src/render/          renderer and WGSL shaders
  src/world/           generation, streaming, pathfinding
  examples/            minimal game, world map previewer, bestiary
  tests/               integration tests (world features, GPU smoke tests)
crates/sandbox/        the demo game (binary: sandbox)
docs/                  architecture notes, testing guide, screenshots
```
