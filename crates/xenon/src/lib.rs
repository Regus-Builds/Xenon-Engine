//! Xenon: a low-poly 3D game engine for third-person games set in large,
//! finite, procedurally generated worlds.
//!
//! The pieces, from the bottom up:
//!
//! * [`math`], [`color`], [`noise`] - vectors (via `glam`), colours and
//!   seeded noise.
//! * [`mesh`] - CPU meshes and [`mesh::MeshBuilder`], which assembles
//!   flat-shaded low-poly shapes from primitives.
//! * [`render`] - the wgpu renderer: you fill in a [`render::Frame`]
//!   (camera, lighting, things to draw, 2D overlay) and it draws it.
//! * [`world`] - the world generator, chunk streaming, tile queries and
//!   pathfinding.
//! * [`anim`], [`character`], [`creature`], [`actor`] - skeletons and
//!   clips, procedural people and four-legged animals, and characters that
//!   walk the tile grid.
//! * [`camera`] - the third-person orbit camera.
//! * [`input`], [`app`] - keyboard and mouse state and the window loop
//!   (or a headless one) that drives a [`app::Game`].
//!
//! See `examples/minimal.rs` for a complete small game, and the `sandbox`
//! crate for a larger one.
//!
//! # Conventions
//!
//! Right-handed, Y up. One world unit is one tile. North is `-Z`, east is
//! `+X`. Models face `+Z`; a yaw of zero faces `+Z` and positive yaw turns
//! towards `+X`. Colours are 8-bit sRGB; lighting is computed in linear
//! space.

// Geometry code indexes several parallel arrays at once, and drawing
// helpers take a rectangle plus styling.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod actor;
pub mod anim;
pub mod app;
pub mod camera;
pub mod character;
pub mod color;
pub mod creature;
pub mod image;
pub mod input;
pub mod math;
pub mod mesh;
pub mod noise;
pub mod render;
pub mod world;
