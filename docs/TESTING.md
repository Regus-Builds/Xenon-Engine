# Testing Xenon on your own hardware

Nothing in this repository runs in CI - there are no workflow files, by
design. Everything below runs locally. The whole checklist takes about ten
minutes, most of it the first compile.

## 0. Prerequisites

- Rust 1.87 or newer: `rustup update stable` (check with `rustc --version`).
- A graphics driver wgpu can use: Vulkan, Metal or DirectX 12 (OpenGL works
  as a fallback).
- Linux only: if the build or the window fails for want of system
  libraries, install the usual desktop set, for example on Debian/Ubuntu
  `sudo apt install libxkbcommon-x11-0 libwayland-client0 libvulkan1`.

## 1. Automated tests

```sh
cargo test --workspace
```

Expected: every suite reports `ok` with zero failures. At the time of
writing that is:

| Suite | Tests | Needs a GPU? |
|---|---|---|
| `xenon` unit tests | 100 | no |
| `tests/world_features.rs` | 5 | no |
| `tests/gpu_smoke.rs` | 9 | yes (see below) |
| `sandbox` tests | 14 | 10 of them (see below) |
| doc tests | 2 | no |

The GPU smoke tests render off-screen and check the pixels: pipelines
build, a mesh appears over the sky, lamps and self-lit surfaces light the
night (and not the day), stars come out only at night, the ocean renders, a skinned character and a
four-legged animal render and animate, terrain streams and answers
queries, and a headless game walks a character to a goal.

Ten of the sandbox tests start the whole demo without a window and play it
with synthetic mouse and keyboard input: the player spawns in a village, a click
on the ground walks there, WASD walks and stops, a minimap click sets a
route, the overlays toggle and Escape closes the map before quitting, the
clock runs and can be changed (noon is brighter than night, and the
village lamps are lit only after dark),
villagers wander and wave back when clicked, herds graze and wander while
a deer bolts from the player, a right click lists the options for the
ground, scenery, villagers and animals, and choosing one walks, greets or
describes the thing in the chat box.

If no graphics adapter can be found those nineteen tests print `SKIPPED`
and pass, so that the suite stays usable on bare machines. To make sure
they really ran on your GPU, turn a missing adapter into a failure and show
their output:

```sh
XENON_REQUIRE_GPU=1 cargo test --workspace -- --nocapture
```

Each test prints the adapter it used, e.g. `using NVIDIA GeForce RTX 3070
(Vulkan)`. If it names `llvmpipe`, `lavapipe`, `SwiftShader` or `Microsoft
Basic Render Driver` you are on a software renderer and the real GPU driver
is not being picked up.

Optional extras:

```sh
cargo test --workspace --release     # same tests, optimised build
cargo clippy --workspace --all-targets   # should print no warnings
cargo doc -p xenon --no-deps             # API docs build cleanly
```

## 2. Run the sandbox

```sh
cargo run --release --bin sandbox
```

Use a release build for judging performance; debug builds are several
times slower. What you should see and can try:

- [ ] A window opens within a few seconds, in a village square: houses, a
      well, lamp posts, villagers with names over their heads, a minimap
      top-right, a status line top-left.
- [ ] **Left click** on the ground: a yellow ring marks the tile and the
      character walks there, around obstacles, with a walking animation.
      Shift-click (or `R`) runs.
- [ ] Click somewhere unreachable (deep water, a cliff): the character goes
      as near as it can.
- [ ] **W A S D** walks relative to the camera.
- [ ] **Right-drag** orbits, the **wheel** zooms; the camera does not dip
      under hills.
- [ ] Walk behind a tree or a house: a dithered window opens so you can
      still see the character.
- [ ] Click a villager: they turn, wave and greet you.
- [ ] Rest the pointer on things: the line under the status bar says what
      a click would do ("Walk here", "Greet Fabeth") and how many more
      options a right click has.
- [ ] **Right click** the well, a house, a tree, a villager, an animal,
      the ground: a "Choose Option" menu opens under the pointer with
      "Walk here", "Examine ..." (and "Greet ..." for villagers). Choosing
      "Examine" prints a line in the chat box bottom-left - and it names
      the thing you pointed at, not something behind or beside it. Escape,
      "Cancel", or moving the pointer away closes the menu.
- [ ] Walk out of the village: sheep, cattle and pigs stand in small herds
      in the fields around it, strolling a few steps or lowering their
      heads to graze. Their legs keep pace with the ground (no sliding).
- [ ] Further out (try the woods a minute's run away) there are deer and
      the odd wolf. Walk up to a deer: within about seven tiles it gallops
      off. Wolves ignore you.
- [ ] Click on the **minimap**: the character walks there.
- [ ] **M** shows the world map with rivers, roads, villages and "You".
- [ ] Follow the dirt road out of the village; it leads to the next one,
      fording any river it meets (the ford is shallow enough to wade,
      deeper water blocks you).
- [ ] **T** fast-forwards the clock through sunset, night and sunrise;
      shadows swing round and fade out at night.
- [ ] Press **]** until the clock reads about 21:00. The sky is full of
      steady (not shimmering) stars, most cottage windows glow, and the
      lamp posts in the square are lit and throw warm pools of light on
      the cobbles, the well and anyone standing near them. The glow comes
      on gradually at dusk and nothing flickers or pops as you walk away
      from the square and back.
- [ ] **F3** shows statistics. While running across country, "missing"
      chunks should stay near zero and there should be no visible holes;
      distant mountains remain visible beyond the detailed area.
- [ ] **F12** writes `xenon-screenshot-001.png` to the current directory.
- [ ] **F11** switches to borderless full screen and back; the picture
      fills the screen without stretching, and on a 1440p or 4K display
      the HUD text grows to stay readable. (`--fullscreen` starts that
      way.)
- [ ] Resize, minimise and restore the window: no crash, no stretching.
- [ ] **Esc** quits cleanly.

Try other worlds:

```sh
cargo run --release --bin sandbox -- --seed 7
cargo run --release --bin sandbox -- --size small --seed 3
cargo run --release --bin sandbox -- --size huge --seed 3 --view 600
```

`huge` is 16,384 x 16,384 tiles; start-up should still take only a second
or two, and memory use should stay flat as you travel.

## 3. Benchmark

```sh
cargo run --release --bin sandbox -- --benchmark 30
cargo run --release --bin sandbox -- --benchmark 30 --size huge --view 700 --width 1920 --height 1080
```

The character runs around on autopilot for thirty seconds with vsync off,
then the program prints a report and exits:

```
--- Xenon benchmark ---
adapter      : ...
resolution   : 1280x720
frames       : ...
average      : ... ms (... fps)
median       : ... ms
99th pct     : ... ms
worst        : ... ms
terrain      : ... chunks loaded, ... generated, ... ms per chunk (worker time)
last frame   : ... draw calls, ... triangles, ... MB of meshes
```

Things worth noting down: the adapter line (is it your real GPU?), average
and 99th-percentile frame time, and the worst frame (initial loading and
the very first frame are not counted).

For reference, the only machine this has run on so far is a 4-core cloud
VM with **no GPU**, using Mesa's software rasteriser: about 5 fps at
640x360. Any real GPU should be far beyond that; the numbers from your
hardware are the first real ones.

## 4. Headless mode

Renders without opening a window - handy over SSH:

```sh
cargo run --release --bin sandbox -- --headless --screenshot shot.png
cargo run --release --bin sandbox -- --headless --start 2672,2160 --camera 20,40,55 --screenshot river.png
cargo run --release -p xenon --example worldmap -- 1 128 map.png
cargo run --release -p xenon --example bestiary -- --screenshot bestiary.png
```

The first two write a 1280x720 PNG; the third writes the world map of seed
1 and lists its villages without touching the GPU at all; the fourth
writes a line-up of the person and the animals in mid-stride. Without
`--screenshot` the bestiary opens a window: Space steps through idle,
walk, run and wave/graze for every body at once.

## 5. If something goes wrong

| Symptom | Things to try |
|---|---|
| `no usable graphics adapter` | Update the GPU driver. On Linux install Vulkan drivers (`mesa-vulkan-drivers` or the vendor's). Try `WGPU_BACKEND=gl`. |
| Window opens but is black, or crashes at start-up | Run with `RUST_LOG=debug` and keep the log. Try another backend: `WGPU_BACKEND=vulkan`, `dx12`, `metal` or `gl`. |
| Very low frame rate on a real GPU | Check the adapter line (F3 or the log): a software adapter means the driver is not being used. Try `--msaa 1` and a smaller `--view`. |
| Stutter while travelling | Note the F3 numbers ("in flight", "to upload", "missing") - they say whether generation or upload is the bottleneck. |
| A test fails | `cargo test -p xenon <test name> -- --nocapture` prints the detail. |

Logs go to stderr; `RUST_LOG=info` is the default for the sandbox.

## Known limitations

These are not bugs to report - they are simply not built yet:

- No sound, no networking, no save games, no inventory/combat/UI widgets.
  This is an engine and a walking-around demo, not a game.
- Buildings are solid; there are no interiors or doors that open.
- Rivers are crossed at fords; there are no bridges.
- Animals only wander, graze and (deer) flee: there is no herding,
  hunting or combat, and animals and people walk through one another.
- Level-of-detail changes pop rather than fade, and cliffs can show small
  seams where chunks of different detail meet.
- Lamps cast no shadows, do not light the water, and only the sixteen
  nearest the player light their surroundings (the rest still glow).
- Everything has only been run on a software renderer so far (see above),
  so real-GPU behaviour - driver quirks, high-DPI scaling, vsync pacing -
  is untested until you run it. The window itself has been exercised on a
  virtual X11 display with real key, click, drag and scroll events (walking,
  the overlays, the camera, screenshots, resizing, full screen and quitting
  all responded), but never on Wayland, Windows or macOS.
