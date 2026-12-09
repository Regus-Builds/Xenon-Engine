//! Whole-world features - rivers, settlements, roads - checked through the
//! public generator API. No GPU needed.

use std::cell::RefCell;
use std::collections::HashMap;
use xenon::math::*;
use xenon::world::chunk::flags;
use xenon::world::nav::{find_path, PathOptions};
use xenon::world::{ChunkCoord, ChunkData, PropKind, WorldConfig, WorldGen, CHUNK_SIZE};

fn world() -> WorldGen {
    WorldGen::new(WorldConfig::new(1, 64))
}

/// Chunks generated on demand, for walking around without a renderer.
struct Chunks<'a> {
    gen: &'a WorldGen,
    loaded: RefCell<HashMap<ChunkCoord, ChunkData>>,
}

impl<'a> Chunks<'a> {
    fn new(gen: &'a WorldGen) -> Self {
        Chunks {
            gen,
            loaded: RefCell::new(HashMap::new()),
        }
    }

    fn with<T>(&self, coord: ChunkCoord, f: impl FnOnce(&ChunkData) -> T) -> Option<T> {
        if !self.gen.config().contains_chunk(coord) {
            return None;
        }
        let mut loaded = self.loaded.borrow_mut();
        let chunk = loaded.entry(coord).or_insert_with(|| self.gen.generate_chunk(coord));
        Some(f(chunk))
    }

    fn walkable(&self, tx: i32, tz: i32) -> bool {
        self.with(ChunkCoord::from_tile(tx, tz), |c| {
            c.tile(tx.rem_euclid(CHUNK_SIZE), tz.rem_euclid(CHUNK_SIZE)).is_walkable()
        })
        .unwrap_or(false)
    }
}

#[test]
fn planning_is_deterministic() {
    let (a, b) = (world(), world());
    let (sa, sb) = (a.overview().settlements(), b.overview().settlements());
    assert!(!sa.is_empty(), "the world should have settlements");
    assert_eq!(sa.len(), sb.len());
    for (x, y) in sa.iter().zip(sb) {
        assert_eq!((x.center, x.name.as_str(), x.house_count()), (y.center, y.name.as_str(), y.house_count()));
    }
    assert!(a.overview().river_cell_count() > 20, "the world should have rivers");
    assert_eq!(a.overview().river_cell_count(), b.overview().river_cell_count());
    let coord = ChunkCoord::from_tile(sa[0].center.x, sa[0].center.y);
    let (ca, cb) = (a.generate_chunk(coord), b.generate_chunk(coord));
    assert_eq!(ca.tiles(), cb.tiles());
    assert_eq!(ca.props, cb.props);
}

#[test]
fn features_can_be_switched_off() {
    let mut cfg = WorldConfig::new(1, 64);
    cfg.rivers = false;
    cfg.settlements = false;
    let gen = WorldGen::new(cfg);
    assert!(gen.overview().settlements().is_empty());
    assert_eq!(gen.overview().river_cell_count(), 0);
    // Without features the final height is the raw shape.
    for (x, z) in [(700.5, 900.25), (1024.0, 1024.0), (333.0, 1500.5)] {
        assert_eq!(gen.height(x, z), gen.shape(x, z).height);
    }
}

#[test]
fn settlements_stand_on_level_ground_with_houses() {
    let gen = world();
    let s = &gen.overview().settlements()[0];
    assert!(s.house_count() >= 4, "{} has only {} houses", s.name, s.house_count());
    // The built-up area is flat.
    for (dx, dz) in [(0.0, 0.0), (5.5, -7.0), (-12.0, 9.25), (0.0, s.radius * 0.8), (-s.radius * 0.8, 0.0)] {
        let h = gen.height(s.center.x as f32 + 0.5 + dx, s.center.y as f32 + 0.5 + dz);
        assert!((h - s.height).abs() < 0.02, "{} is not level at {dx},{dz}: {h} vs {}", s.name, s.height);
    }

    // Collect every chunk the settlement touches.
    let chunks = Chunks::new(&gen);
    let r = s.radius as i32 + 2;
    let mut houses = 0;
    let mut wells = 0;
    let mut blocked_by_props = 0;
    let lo = ChunkCoord::from_tile(s.center.x - r, s.center.y - r);
    let hi = ChunkCoord::from_tile(s.center.x + r, s.center.y + r);
    for cz in lo.z..=hi.z {
        for cx in lo.x..=hi.x {
            chunks.with(ChunkCoord::new(cx, cz), |c| {
                houses += c.props.iter().filter(|p| p.kind == PropKind::House).count();
                wells += c.props.iter().filter(|p| p.kind == PropKind::Well).count();
                blocked_by_props += c
                    .tiles()
                    .iter()
                    .filter(|t| t.has(flags::SETTLEMENT) && t.has(flags::PROP) && !t.is_walkable())
                    .count();
                // Buildings stand on the levelled ground.
                for p in c.props.iter().filter(|p| p.kind == PropKind::House) {
                    assert!((p.pos.y - s.height).abs() < 0.05);
                }
            });
        }
    }
    assert_eq!(houses, s.house_count(), "every house appears in exactly one chunk");
    assert_eq!(wells, 1);
    // Each house blocks at least its 4x4 footprint.
    assert!(blocked_by_props >= houses * 16, "{blocked_by_props} blocked tiles for {houses} houses");

    // The spawn point is in the square, on walkable ground.
    let spawn = gen.find_spawn();
    assert!((spawn - s.center).abs().max_element() <= 6);
    assert!(chunks.walkable(spawn.x, spawn.y));
}

#[test]
fn rivers_hold_water_and_join_up_across_chunks() {
    let gen = world();
    let chunks = Chunks::new(&gen);
    // Search outwards from the middle of the world for river chunks.
    let cfg = gen.config();
    let mut river_chunks = Vec::new();
    for cz in 2..cfg.depth_chunks - 2 {
        for cx in 2..cfg.width_chunks - 2 {
            if river_chunks.len() >= 6 {
                break;
            }
            let coord = ChunkCoord::new(cx, cz);
            // Cheap pre-check on the corners before generating the chunk.
            let o = coord.origin_tile();
            let wet = (0..=4).any(|i| {
                (0..=4).any(|j| {
                    let (x, z) = ((o.x + i * 8) as f32, (o.y + j * 8) as f32);
                    gen.overview().modify_height(x, z, gen.shape(x, z).height).water.is_some()
                })
            });
            if wet && chunks.with(coord, |c| c.has_water()).unwrap() {
                river_chunks.push(coord);
            }
        }
    }
    assert!(river_chunks.len() >= 3, "found only {} river chunks", river_chunks.len());

    let sea = cfg.sea_level;
    for &coord in &river_chunks {
        let (mut wet_tiles, mut deep_tiles) = (0, 0);
        chunks.with(coord, |c| {
            for tz in 0..CHUNK_SIZE {
                for tx in 0..CHUNK_SIZE {
                    let corners = c.tile_corners(tx, tz);
                    let ground = corners.iter().sum::<f32>() / 4.0;
                    let level = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .iter()
                        .filter_map(|&(dx, dz)| c.vertex_water(tx + dx, tz + dz))
                        .fold(f32::NEG_INFINITY, f32::max);
                    if level > ground {
                        wet_tiles += 1;
                        assert!(level > sea, "river water lies above the sea");
                        if level - ground > 0.35 {
                            deep_tiles += 1;
                            assert!(c.tile(tx, tz).has(flags::WATER), "deep water must be flagged");
                            assert!(!c.tile(tx, tz).is_walkable(), "deep water blocks walking");
                        }
                    }
                }
            }
        });
        assert!(wet_tiles > 0, "chunk {coord:?} claims water but no tile is under it");
        let _ = deep_tiles;

        // The east neighbour agrees on ground and water along the shared edge.
        let east = ChunkCoord::new(coord.x + 1, coord.z);
        for vz in 0..=CHUNK_SIZE {
            let here = chunks.with(coord, |c| (c.vertex_height(CHUNK_SIZE, vz), c.vertex_water(CHUNK_SIZE, vz))).unwrap();
            let there = chunks.with(east, |c| (c.vertex_height(0, vz), c.vertex_water(0, vz))).unwrap();
            assert_eq!(here, there, "seam mismatch between {coord:?} and its east neighbour at row {vz}");
        }
    }
}

#[test]
fn a_traveller_can_walk_the_road_between_two_settlements() {
    let gen = world();
    let settlements = gen.overview().settlements();
    assert!(settlements.len() >= 2);
    let chunks = Chunks::new(&gen);
    let walkable = |x: i32, z: i32| chunks.walkable(x, z);
    let opts = PathOptions {
        max_range: 1200,
        max_expansions: 3_000_000,
        allow_partial: false,
    };
    // Villages are linked to their nearest neighbours; at least one of the
    // links from the first village must be walkable end to end, fords and
    // all.
    let a = &settlements[0];
    let mut others: Vec<_> = settlements[1..].iter().collect();
    others.sort_by_key(|s| (s.center - a.center).as_vec2().length() as i32);
    let start = a.center + ivec2(2, 3);
    assert!(walkable(start.x, start.y), "the square of {} is not walkable", a.name);
    let reached = others.iter().take(3).any(|b| {
        let goal = b.center + ivec2(2, 3);
        walkable(goal.x, goal.y)
            && find_path(&walkable, start, goal, &opts).is_some_and(|p| {
                eprintln!("{} -> {}: {} steps", a.name, b.name, p.steps.len());
                p.reaches_goal
            })
    });
    assert!(reached, "no neighbouring settlement of {} can be reached on foot", a.name);
}
