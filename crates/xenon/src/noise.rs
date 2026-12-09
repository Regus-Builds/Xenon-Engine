//! Seeded, stateless gradient noise.
//!
//! All functions are pure: the same `(seed, x, y)` always produces the same
//! value on every platform, which is what lets chunks be generated in any
//! order, on any thread, and still line up seamlessly.

use crate::math::hash2;

const F2: f32 = 0.366_025_42; // (sqrt(3) - 1) / 2
const G2: f32 = 0.211_324_87; // (3 - sqrt(3)) / 6

/// Sixteen evenly spaced unit gradients.
const GRADS: [(f32, f32); 16] = [
    (1.0, 0.0),
    (0.923_879_5, 0.382_683_43),
    (0.707_106_77, 0.707_106_77),
    (0.382_683_43, 0.923_879_5),
    (0.0, 1.0),
    (-0.382_683_43, 0.923_879_5),
    (-0.707_106_77, 0.707_106_77),
    (-0.923_879_5, 0.382_683_43),
    (-1.0, 0.0),
    (-0.923_879_5, -0.382_683_43),
    (-0.707_106_77, -0.707_106_77),
    (-0.382_683_43, -0.923_879_5),
    (0.0, -1.0),
    (0.382_683_43, -0.923_879_5),
    (0.707_106_77, -0.707_106_77),
    (0.923_879_5, -0.382_683_43),
];

#[inline]
fn corner(seed: u32, i: i32, j: i32, x: f32, y: f32) -> f32 {
    let t = 0.5 - x * x - y * y;
    if t <= 0.0 {
        return 0.0;
    }
    let (gx, gy) = GRADS[(hash2(seed, i, j) >> 28) as usize];
    let t2 = t * t;
    t2 * t2 * (gx * x + gy * y)
}

/// 2D simplex noise in roughly `[-1, 1]`.
pub fn simplex2(seed: u32, x: f32, y: f32) -> f32 {
    let s = (x + y) * F2;
    let fi = (x + s).floor();
    let fj = (y + s).floor();
    let t = (fi + fj) * G2;
    let x0 = x - (fi - t);
    let y0 = y - (fj - t);
    let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
    let x1 = x0 - i1 as f32 + G2;
    let y1 = y0 - j1 as f32 + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;
    let i = fi as i32;
    let j = fj as i32;
    let n = corner(seed, i, j, x0, y0)
        + corner(seed, i + i1, j + j1, x1, y1)
        + corner(seed, i + 1, j + 1, x2, y2);
    // Normalisation for unit-length gradients.
    99.2 * n
}

/// Fractal Brownian motion: `octaves` layers of simplex noise, each
/// `lacunarity` times finer and `gain` times weaker. Output is normalised to
/// roughly `[-1, 1]`.
pub fn fbm2(seed: u32, x: f32, y: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let s = seed.wrapping_add(o.wrapping_mul(0x9e37_79b9));
        sum += amp * simplex2(s, x * freq, y * freq);
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

/// Ridged multifractal noise in `[0, 1]`: sharp crests, broad valleys. Used
/// for mountain ranges.
pub fn ridged2(seed: u32, x: f32, y: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut weight = 1.0;
    for o in 0..octaves {
        let s = seed.wrapping_add(o.wrapping_mul(0x9e37_79b9));
        let mut n = 1.0 - simplex2(s, x * freq, y * freq).abs();
        n *= n;
        sum += n * amp * weight;
        norm += amp;
        // Successive octaves are damped in the valleys so only ridges get
        // fine detail.
        weight = (n * 1.6).clamp(0.0, 1.0);
        amp *= gain;
        freq *= lacunarity;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Offsets a point by two independent noise fields; feeding the result into
/// another noise function breaks up its grid-like regularity.
pub fn warp2(seed: u32, x: f32, y: f32, frequency: f32, strength: f32, octaves: u32) -> (f32, f32) {
    let wx = fbm2(seed, x * frequency, y * frequency, octaves, 2.0, 0.5);
    let wy = fbm2(
        seed ^ 0x68bc_21eb,
        x * frequency + 31.7,
        y * frequency - 17.3,
        octaves,
        2.0,
        0.5,
    );
    (x + wx * strength, y + wy * strength)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_is_deterministic_and_bounded() {
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        let mut sum = 0.0f64;
        let mut count = 0u32;
        for i in 0..400 {
            for j in 0..400 {
                let x = i as f32 * 0.173 - 20.0;
                let y = j as f32 * 0.191 + 300.0;
                let v = simplex2(1234, x, y);
                assert_eq!(v, simplex2(1234, x, y));
                min = min.min(v);
                max = max.max(v);
                sum += v as f64;
                count += 1;
            }
        }
        assert!(min >= -1.05 && max <= 1.05, "range was [{min}, {max}]");
        // The range should actually be used, and the mean should sit near 0.
        assert!(min < -0.8 && max > 0.8, "range was only [{min}, {max}]");
        assert!((sum / count as f64).abs() < 0.02);
    }

    #[test]
    fn simplex_is_continuous() {
        // Neighbouring samples must not jump: the terrain is built from this.
        let step = 1e-3;
        for i in 0..2000 {
            let x = i as f32 * 0.37 - 100.0;
            let y = i as f32 * 0.11 + 50.0;
            let a = simplex2(9, x, y);
            let b = simplex2(9, x + step, y + step);
            assert!((a - b).abs() < 0.02, "jump of {} at ({x}, {y})", (a - b).abs());
        }
    }

    #[test]
    fn seeds_decorrelate_channels() {
        let mut same = 0;
        for i in 0..200 {
            let x = i as f32 * 0.71;
            if (simplex2(1, x, 3.3) - simplex2(2, x, 3.3)).abs() < 1e-3 {
                same += 1;
            }
        }
        assert!(same < 10);
    }

    #[test]
    fn fbm_and_ridged_stay_in_range() {
        for i in 0..5000 {
            let x = i as f32 * 0.137;
            let y = i as f32 * -0.211;
            let f = fbm2(5, x, y, 5, 2.0, 0.5);
            assert!((-1.05..=1.05).contains(&f));
            let r = ridged2(5, x, y, 5, 2.0, 0.5);
            assert!((0.0..=1.0).contains(&r));
        }
    }

    #[test]
    fn noise_is_stable_far_from_the_origin() {
        // Large worlds sample noise tens of thousands of tiles out.
        let v = simplex2(3, 32_000.25 * 0.01, 31_999.75 * 0.01);
        assert!(v.is_finite() && v.abs() <= 1.05);
    }
}
