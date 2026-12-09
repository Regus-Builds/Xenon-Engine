//! Tile pathfinding.
//!
//! Characters move from tile to tile in eight directions. A diagonal step is
//! only allowed when both tiles it squeezes between are free, so nobody
//! clips through the corner of a wall or tree.

use crate::math::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Limits for a path search.
#[derive(Clone, Copy, Debug)]
pub struct PathOptions {
    /// The search never looks further than this many tiles from the start
    /// (in either axis).
    pub max_range: i32,
    /// Maximum number of tiles expanded before giving up.
    pub max_expansions: usize,
    /// When the goal cannot be reached, return a path to the reachable tile
    /// closest to it instead of nothing.
    pub allow_partial: bool,
}

impl Default for PathOptions {
    fn default() -> Self {
        PathOptions {
            max_range: 96,
            max_expansions: 40_000,
            allow_partial: true,
        }
    }
}

/// A found path.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// Tiles to step through in order, excluding the start tile. Empty when
    /// the start is already the best reachable tile.
    pub steps: Vec<IVec2>,
    /// True when the path ends on the requested goal tile.
    pub reaches_goal: bool,
}

const STRAIGHT: u32 = 10;
const DIAGONAL: u32 = 14;

/// The eight neighbour offsets; the first four are the straight moves.
pub const NEIGHBOURS: [IVec2; 8] = [
    IVec2::new(1, 0),
    IVec2::new(-1, 0),
    IVec2::new(0, 1),
    IVec2::new(0, -1),
    IVec2::new(1, 1),
    IVec2::new(1, -1),
    IVec2::new(-1, 1),
    IVec2::new(-1, -1),
];

#[inline]
fn octile(a: IVec2, b: IVec2) -> u32 {
    let d = (a - b).abs();
    let (lo, hi) = (d.x.min(d.y) as u32, d.x.max(d.y) as u32);
    DIAGONAL * lo + STRAIGHT * (hi - lo)
}

/// Whether a single step from `from` by `delta` (one of [`NEIGHBOURS`]) is
/// allowed.
#[inline]
pub fn can_step(walkable: &impl Fn(i32, i32) -> bool, from: IVec2, delta: IVec2) -> bool {
    let to = from + delta;
    if !walkable(to.x, to.y) {
        return false;
    }
    if delta.x != 0 && delta.y != 0 {
        // No cutting corners.
        return walkable(from.x + delta.x, from.y) && walkable(from.x, from.y + delta.y);
    }
    true
}

/// Finds the shortest path from `start` to `goal` with A*.
///
/// `walkable(x, z)` reports whether a tile can be stood on. The start tile is
/// never tested, so a character that somehow ends up inside an obstacle can
/// still walk out. Returns `None` when no path exists and partial paths are
/// disabled (or nothing at all is reachable).
pub fn find_path(
    walkable: &impl Fn(i32, i32) -> bool,
    start: IVec2,
    goal: IVec2,
    opts: &PathOptions,
) -> Option<Path> {
    if start == goal {
        return Some(Path {
            steps: Vec::new(),
            reaches_goal: true,
        });
    }
    let range = opts.max_range.max(1);
    let side = (range * 2 + 1) as usize;
    let index = |p: IVec2| -> Option<usize> {
        let l = p - start + IVec2::splat(range);
        (l.x >= 0 && l.y >= 0 && (l.x as usize) < side && (l.y as usize) < side)
            .then(|| l.y as usize * side + l.x as usize)
    };

    const UNSEEN: u32 = u32::MAX;
    let mut cost = vec![UNSEEN; side * side];
    // Direction (index into NEIGHBOURS) used to arrive at each tile.
    let mut came = vec![u8::MAX; side * side];
    let mut closed = vec![false; side * side];
    let mut open: BinaryHeap<Reverse<(u32, u32, i32, i32)>> = BinaryHeap::new();

    let start_i = index(start).unwrap();
    cost[start_i] = 0;
    open.push(Reverse((octile(start, goal), 0, start.x, start.y)));

    let mut best = start;
    let mut best_h = octile(start, goal);
    let mut expansions = 0usize;
    let mut found = false;

    while let Some(Reverse((_, g, x, z))) = open.pop() {
        let p = ivec2(x, z);
        let pi = index(p).unwrap();
        if closed[pi] || g > cost[pi] {
            continue;
        }
        closed[pi] = true;
        if p == goal {
            found = true;
            break;
        }
        let h = octile(p, goal);
        // Prefer the tile nearest the goal; break ties by the cheaper route.
        if h < best_h {
            best_h = h;
            best = p;
        }
        expansions += 1;
        if expansions > opts.max_expansions {
            break;
        }
        for (dir, delta) in NEIGHBOURS.iter().enumerate() {
            let q = p + *delta;
            let Some(qi) = index(q) else { continue };
            if closed[qi] || !can_step(walkable, p, *delta) {
                continue;
            }
            let ng = g + if dir < 4 { STRAIGHT } else { DIAGONAL };
            if ng < cost[qi] {
                cost[qi] = ng;
                came[qi] = dir as u8;
                open.push(Reverse((ng + octile(q, goal), ng, q.x, q.y)));
            }
        }
    }

    let end = if found {
        goal
    } else if opts.allow_partial && best != start {
        best
    } else if opts.allow_partial {
        return Some(Path {
            steps: Vec::new(),
            reaches_goal: false,
        });
    } else {
        return None;
    };

    let mut steps = Vec::new();
    let mut p = end;
    while p != start {
        steps.push(p);
        let dir = came[index(p).unwrap()];
        debug_assert!(dir != u8::MAX);
        p -= NEIGHBOURS[dir as usize];
    }
    steps.reverse();
    Some(Path {
        steps,
        reaches_goal: found,
    })
}

/// Length of a path in tiles, counting diagonal steps as sqrt(2).
pub fn path_length(start: IVec2, steps: &[IVec2]) -> f32 {
    let mut prev = start;
    let mut len = 0.0;
    for s in steps {
        len += (*s - prev).as_vec2().length();
        prev = *s;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses a map where `#` is blocked, `S` the start and `G` the goal.
    fn parse(map: &[&str]) -> (Vec<Vec<bool>>, IVec2, IVec2) {
        let mut start = IVec2::ZERO;
        let mut goal = IVec2::ZERO;
        let grid = map
            .iter()
            .enumerate()
            .map(|(z, row)| {
                row.chars()
                    .enumerate()
                    .map(|(x, ch)| {
                        if ch == 'S' {
                            start = ivec2(x as i32, z as i32);
                        }
                        if ch == 'G' {
                            goal = ivec2(x as i32, z as i32);
                        }
                        ch != '#'
                    })
                    .collect()
            })
            .collect();
        (grid, start, goal)
    }

    fn walk(grid: &[Vec<bool>]) -> impl Fn(i32, i32) -> bool + '_ {
        move |x, z| {
            z >= 0
                && x >= 0
                && (z as usize) < grid.len()
                && (x as usize) < grid[z as usize].len()
                && grid[z as usize][x as usize]
        }
    }

    fn assert_valid(grid: &[Vec<bool>], start: IVec2, path: &Path) {
        let w = walk(grid);
        let mut prev = start;
        for s in &path.steps {
            let d = *s - prev;
            assert!(d.x.abs() <= 1 && d.y.abs() <= 1 && d != IVec2::ZERO, "bad step {d}");
            assert!(can_step(&w, prev, d), "illegal step {prev} -> {s}");
            prev = *s;
        }
    }

    #[test]
    fn straight_line_in_the_open() {
        let (grid, s, g) = parse(&["S.....G"]);
        let p = find_path(&walk(&grid), s, g, &PathOptions::default()).unwrap();
        assert!(p.reaches_goal);
        assert_eq!(p.steps.len(), 6);
        assert_eq!(*p.steps.last().unwrap(), g);
    }

    #[test]
    fn diagonal_moves_are_used() {
        let (grid, s, g) = parse(&["S....", ".....", ".....", ".....", "....G"]);
        let p = find_path(&walk(&grid), s, g, &PathOptions::default()).unwrap();
        assert_eq!(p.steps.len(), 4);
        assert_valid(&grid, s, &p);
    }

    #[test]
    fn walks_around_walls_without_cutting_corners() {
        let (grid, s, g) = parse(&[
            "..........",
            ".S..#.....",
            "....#.....",
            "....#..G..",
            "....#.....",
            "..........",
        ]);
        let p = find_path(&walk(&grid), s, g, &PathOptions::default()).unwrap();
        assert!(p.reaches_goal);
        assert_valid(&grid, s, &p);
        assert!(p.steps.iter().all(|t| grid[t.y as usize][t.x as usize]));
    }

    #[test]
    fn corner_cutting_is_refused() {
        // The only way through would be squeezing diagonally between walls.
        let (grid, s, g) = parse(&["S#", "#G"]);
        let p = find_path(&walk(&grid), s, g, &PathOptions::default()).unwrap();
        assert!(!p.reaches_goal);
        assert!(p.steps.is_empty());
    }

    #[test]
    fn unreachable_goal_gives_closest_tile() {
        let (grid, s, g) = parse(&[
            "S.....#...",
            "......#...",
            "......#.G.",
            "......#...",
            "......#...",
        ]);
        let p = find_path(&walk(&grid), s, g, &PathOptions::default()).unwrap();
        assert!(!p.reaches_goal);
        assert_valid(&grid, s, &p);
        // Ends right against the wall, level with the goal.
        assert_eq!(*p.steps.last().unwrap(), ivec2(5, 2));

        let strict = PathOptions {
            allow_partial: false,
            ..Default::default()
        };
        assert!(find_path(&walk(&grid), s, g, &strict).is_none());
    }

    #[test]
    fn paths_are_optimal() {
        // A deterministic random maze, compared against brute-force Dijkstra.
        let mut rng = Rng::new(3);
        let n = 24usize;
        let mut grid: Vec<Vec<bool>> = (0..n).map(|_| (0..n).map(|_| !rng.chance(0.22)).collect()).collect();
        // Keep the start corner open so the maze is not sealed off at once.
        for row in grid.iter_mut().take(3) {
            for cell in row.iter_mut().take(3) {
                *cell = true;
            }
        }
        let w = walk(&grid);
        let start = ivec2(0, 0);
        let mut dist = vec![vec![u32::MAX; n]; n];
        dist[0][0] = 0;
        // Bellman-Ford style relaxation: slow but obviously correct.
        let mut changed = true;
        while changed {
            changed = false;
            for z in 0..n as i32 {
                for x in 0..n as i32 {
                    let d = dist[z as usize][x as usize];
                    if d == u32::MAX {
                        continue;
                    }
                    for (dir, delta) in NEIGHBOURS.iter().enumerate() {
                        let q = ivec2(x, z) + *delta;
                        if !can_step(&w, ivec2(x, z), *delta) {
                            continue;
                        }
                        let nd = d + if dir < 4 { STRAIGHT } else { DIAGONAL };
                        if nd < dist[q.y as usize][q.x as usize] {
                            dist[q.y as usize][q.x as usize] = nd;
                            changed = true;
                        }
                    }
                }
            }
        }
        let mut checked = 0;
        for z in (0..n).step_by(3) {
            for x in (0..n).step_by(3) {
                let goal = ivec2(x as i32, z as i32);
                if !grid[z][x] || goal == start {
                    continue;
                }
                let p = find_path(&w, start, goal, &PathOptions::default()).unwrap();
                if dist[z][x] == u32::MAX {
                    assert!(!p.reaches_goal);
                    continue;
                }
                assert!(p.reaches_goal);
                assert_valid(&grid, start, &p);
                let mut prev = start;
                let mut total = 0;
                for s in &p.steps {
                    let d = *s - prev;
                    total += if d.x != 0 && d.y != 0 { DIAGONAL } else { STRAIGHT };
                    prev = *s;
                }
                assert_eq!(total, dist[z][x], "suboptimal path to {goal}");
                checked += 1;
            }
        }
        assert!(checked > 10);
    }

    #[test]
    fn search_respects_its_range_limit() {
        let open = |_x: i32, _z: i32| true;
        let opts = PathOptions {
            max_range: 8,
            ..Default::default()
        };
        let p = find_path(&open, ivec2(0, 0), ivec2(100, 0), &opts).unwrap();
        assert!(!p.reaches_goal);
        assert_eq!(*p.steps.last().unwrap(), ivec2(8, 0));
    }

    #[test]
    fn path_length_counts_diagonals() {
        let len = path_length(ivec2(0, 0), &[ivec2(1, 1), ivec2(2, 1)]);
        assert!((len - (2f32.sqrt() + 1.0)).abs() < 1e-5);
    }
}
