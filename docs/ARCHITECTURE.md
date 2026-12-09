# How Xenon is put together

This is a map of the engine for someone about to read or change the code.
`cargo doc -p xenon --open` has the API detail.

## Conventions

- Right-handed coordinates, **Y up**. One world unit is one **tile**; tile
  `(x, z)` covers `[x, x+1] x [z, z+1]`. North is `-Z`, east is `+X`, so
  maps line up with image coordinates.
- Models face `+Z`. Yaw 0 faces `+Z`; positive yaw turns towards `+X`.
- Colours are 8-bit sRGB in data and vertex buffers; shading is done in
  linear light and written to an sRGB target.
- The world is a rectangle of **chunks** of 32 x 32 tiles.

## Layers

```
app        window loop / headless runner, drives a Game
input      keyboard + mouse state per frame
actor      Mover (tile path following), Character (mover + animator + mesh)
character  procedural humanoid: skeleton, mesh, clips
creature   procedural four-legged animals: skeleton, mesh, clips
anim       Skeleton, Clip, Animator (cross-fading)
camera     Camera, OrbitCamera (third person)
world      WorldGen, Overview, Features, ChunkData, mesher, Terrain, nav
render     Renderer, Frame, Ui, Immediate3d, shaders
mesh       Mesh, SkinnedMesh, MeshBuilder
math/color/noise/image
```

Each layer only uses the ones below it. Nothing is global: a game owns its
`Terrain`, characters and camera, and hands the renderer a `Frame`.

## A frame

1. The app loop gathers input events and calls `Game::update(engine, dt)`.
2. The game moves things and calls `Terrain::update(renderer, focus)`,
   which uploads finished chunks and queues new work.
3. The app clears the `Frame` and calls `Game::render(engine, frame)`. The
   game sets the camera and environment, calls `Terrain::collect(frame)`,
   draws characters and fills in the UI.
4. `Renderer::render(target, frame)` draws it in three passes:
   - **shadow**: terrain near the focus and characters into a 2048^2 depth
     map from the sun (orthographic, snapped to texels so it does not
     shimmer);
   - **scene** (4x MSAA): sky, terrain chunks, instanced meshes, skinned
     meshes, distant terrain, water, 3D overlay;
   - **UI**: 2D overlay, straight onto the resolved image.

The depth buffer is reversed-Z with an infinite far plane, which keeps
precision even with a horizon kilometres away.

## Rendering details

- **Vertices** are 20 bytes: position, a packed normal whose fourth byte is
  a wind-sway weight, and an sRGB colour whose alpha says how self-lit the
  surface is. There are no textures on world
  geometry - the look comes from vertex colours and flat shading (faces own
  their vertices, so each has a single normal).
- **Chunks are single draw calls.** Scenery is baked into the chunk's
  vertex buffer by the mesher, so a forest costs the same number of draws
  as a meadow.
- **Skinning** is rigid (one bone per vertex) with a per-draw palette of up
  to 32 matrices in a dynamic uniform buffer.
- **Water**: the sea is one big quad that follows the camera; rivers are
  per-chunk meshes. Both use the same shader, which fakes facets and
  shimmer procedurally and fades the sea bed with depth.
- **Fog** blends towards the horizon colour of the sky, so distant terrain
  melts into it.
- **Night lights** come in two parts. Faces built with
  `MeshBuilder::glow` (lamp glass, window panes) fade from their daytime
  colour to `Environment::lamp_color` as `lamp_strength` rises at dusk;
  that costs nothing, so every lit window to the horizon shows.
  `Frame::add_light` adds shadowless point lights that fall off to nothing
  at their radius; the `MAX_LIGHTS` (16) nearest the focus are sent to the
  shader, and one about to drop out of that set is dimmed first, so lights
  never pop as you walk. `Terrain::collect` adds one for every lamp post
  within reach once the lamps are lit (`PropKind::light`).
- **Stars** are drawn by the sky shader from a hash of the view direction
  (`Environment::stars`); each is at least a pixel wide so they do not
  shimmer when the camera turns.
- **Reveal window**: world geometry between the camera and the focus is
  discarded inside a dithered circle (`Frame::reveal_radius`), so the
  player is never hidden.
- Shader sources live in `render/shaders/*.wgsl` and are concatenated at
  start-up (`common` + `lighting` + the pipeline's own file).

## The world

World generation is a **pure function of the seed**: any chunk can be
generated at any time, on any thread, in any order, and always comes out
the same. That is what makes streaming and huge worlds cheap.

### Shape (`world/gen.rs`)

`WorldGen::shape(x, z)` sums several layers of simplex noise: a
domain-warped continent mask, rolling hills, and ridged mountains that only
rise where a mountain mask allows. A bias that falls off towards the edge
of the map guarantees the border is open sea. Climate (temperature from
latitude and altitude, moisture from noise) picks one of fourteen biomes.

### The overview (`world/overview.rs`, `world/features.rs`)

Because the world is finite, it is surveyed once at start-up on a coarse
grid (every 4 to 16 tiles). That survey feeds:

- the **world map** and the **distant terrain** meshes;
- **rivers**: depressions are filled with the priority-flood algorithm so
  every cell drains to the sea; flow accumulation marks the rivers; each
  river's water level only ever descends, cutting a gorge where it must;
- **settlements**: scored candidate sites (flat, dry, temperate, near but
  not on a river), spaced apart;
- **roads**: least-cost paths between neighbouring settlements that avoid
  steep ground and make rivers shallow where they cross.

The plan is stored as smoothed polylines in a spatial hash. Chunk
generation calls `Overview::modify_height(x, z, raw_height)` for every
vertex, which carves river channels, levels settlements and cuts roads -
so features come out identical whichever chunk asks, and cross chunk
borders seamlessly.

### Chunks (`world/chunk.rs`, `world/mesher.rs`)

A `ChunkData` holds heights (with a one-vertex border), blended vertex
colours, 32 x 32 `Tile`s (biome, ground type, flags such as `BLOCKED`,
`WATER`, `ROAD`), river levels and a list of props. Ground colour at each
vertex is the average of the surrounding 4 x 4 tiles - the soft "underlay"
blending of classic tile-based games - with roads weighted more heavily so
that a narrow path keeps its colour; paved tiles are drawn flat in their
own colour instead.

The mesher turns a chunk into a vertex buffer at one of four levels of
detail (1, 2, 4 or 8 tiles per quad), with skirts hiding the cracks between
levels, and bakes in the props at a matching prop detail level.

### Streaming (`world/terrain.rs`)

`Terrain` owns worker threads fed through a channel. Every frame it:

1. collects finished chunks and uploads the nearest few (bounded per frame);
2. works out which chunks are wanted and at what detail, nearest first,
   with hysteresis so borders do not flicker;
3. unloads chunks that have fallen out of range.

It also answers gameplay queries on the loaded world: `height_at`, `tile`,
`is_walkable`, `raycast` (a grid walk with exact triangle tests),
`pick_prop` (the nearest piece of scenery a ray strikes before the ground:
bounding boxes first, then the triangles of the prop's shape) and
`find_path` (A*, eight directions, no corner cutting).

Beyond the streamed area, `world/far.rs` builds low-detail meshes of the
entire world from the overview; a shader discard keeps them from
overlapping the detailed chunks.

## Characters

`character::build_humanoid(style)` assembles a body from tapered boxes,
each bound to one of twelve bones. `anim::Clip`s store rotations relative
to the rest pose and are generated from small functions of the cycle
phase, so one walk cycle fits any body proportions. `anim::Animator`
cross-fades between clips.

`creature::build_quadruped(style)` does the same for a four-legged body
plan with thirteen bones. One `QuadrupedStyle` (leg, body, neck and head
proportions, ears, horns, tail, fleece, coat colours) covers sheep, cows,
pigs, deer and wolves; its clips are a four-beat walk, a bounding gallop
and a graze that works out from the proportions how far the neck must
swing - and how far the animal must bow - for the nose to reach the grass.

`actor::Mover` glides from tile centre to tile centre along a path;
`actor::Character` ties a mover to an animator, picks idle/walk/run from
the actual speed and scales the cycle to the ground covered so feet do not
slide. It works with any rig that has clips of those names: each body
plan supplies its stride lengths as an `actor::Gait`. One-shot clips
(`Character::emote`) wait for the character to come to rest and are
cancelled by the next order to move.

## Adding things

- **A new prop**: add a variant to `PropKind` (and `ALL`, `COUNT`, `name`),
  write a builder function in `world/props.rs`, and list it in a biome's
  prop table in `world/biome.rs`.
- **A new biome**: extend `Biome`, its colour/ground/prop tables and
  `classify`.
- **A new animation**: add a `Clip::from_fn` in
  `character::humanoid_clips` and play it with `Character::emote` or
  `Animator::play`.
- **A new animal**: start from a `QuadrupedStyle` preset and change its
  proportions and colours (`examples/bestiary.rs` shows them all side by
  side).
- **A new kind of creature**: build a `Skeleton`, a skinned mesh with
  `MeshBuilder::bone`, and clips, as `creature.rs` does; `Animator` and
  `Frame::draw_skinned` work with any rig of up to 32 bones, and
  `Character` with any that has `idle`, `walk` and `run` clips.
- **Game objects**: create meshes with `Renderer::create_mesh` and draw
  them with `Frame::draw_mesh(mesh, transform)`.
