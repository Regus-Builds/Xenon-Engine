//! Renders the map of a whole world to a PNG without opening a window or
//! touching the GPU - a quick way to preview seeds.
//!
//! ```text
//! cargo run --release -p xenon --example worldmap -- [seed] [size_chunks] [out.png]
//! ```

use std::time::Instant;
use xenon::world::{Biome, WorldConfig, WorldGen};

fn main() {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let size: i32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(128);
    let out = args.next().unwrap_or_else(|| format!("worldmap-{seed}.png"));

    let start = Instant::now();
    let gen = WorldGen::new(WorldConfig::new(seed, size));
    let planned = start.elapsed();
    let overview = gen.overview();
    let (w, h, pixels) = overview.render_map();
    xenon::image::save_png(&out, w, h, &pixels).expect("could not write the map");

    let (nx, nz) = overview.size();
    let mut counts = [0usize; Biome::COUNT];
    for iz in 0..nz {
        for ix in 0..nx {
            counts[overview.biome(ix, iz) as usize] += 1;
        }
    }
    let cfg = gen.config();
    println!(
        "seed {seed}: {} x {} tiles, planned in {planned:.0?}, map {w}x{h} -> {out}",
        cfg.width_tiles(),
        cfg.depth_tiles()
    );
    let total = (nx * nz) as f32;
    for (i, n) in counts.iter().enumerate() {
        if *n > 0 {
            println!("  {:<10} {:5.1}%", Biome::from_u8(i as u8).name(), *n as f32 / total * 100.0);
        }
    }
    println!("  rivers cross {} map cells", overview.river_cell_count());
    println!("  {} settlements:", overview.settlements().len());
    for s in overview.settlements() {
        println!(
            "    {:<12} at {:>5},{:<5} radius {:>2.0}  {} houses",
            s.name,
            s.center.x,
            s.center.y,
            s.radius,
            s.house_count()
        );
    }
    let spawn = gen.find_spawn();
    println!("  spawn at {},{}", spawn.x, spawn.y);
}
