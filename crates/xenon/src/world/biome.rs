//! Biomes, ground types and their palettes.

use super::props::PropKind;
use crate::color::{hex, Color};

/// Large-scale region type, chosen from climate and elevation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Biome {
    Ocean = 0,
    Beach,
    Grassland,
    Plains,
    Forest,
    Jungle,
    Savanna,
    Desert,
    Taiga,
    Tundra,
    Snow,
    Swamp,
    Mountain,
    SnowPeak,
}

impl Biome {
    pub const COUNT: usize = 14;

    pub const ALL: [Biome; Biome::COUNT] = [
        Biome::Ocean,
        Biome::Beach,
        Biome::Grassland,
        Biome::Plains,
        Biome::Forest,
        Biome::Jungle,
        Biome::Savanna,
        Biome::Desert,
        Biome::Taiga,
        Biome::Tundra,
        Biome::Snow,
        Biome::Swamp,
        Biome::Mountain,
        Biome::SnowPeak,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Biome::Ocean => "Ocean",
            Biome::Beach => "Beach",
            Biome::Grassland => "Grassland",
            Biome::Plains => "Plains",
            Biome::Forest => "Forest",
            Biome::Jungle => "Jungle",
            Biome::Savanna => "Savanna",
            Biome::Desert => "Desert",
            Biome::Taiga => "Taiga",
            Biome::Tundra => "Tundra",
            Biome::Snow => "Snowfield",
            Biome::Swamp => "Swamp",
            Biome::Mountain => "Mountain",
            Biome::SnowPeak => "Snowy peak",
        }
    }

    /// Base colour of the ground in this biome.
    pub fn ground_color(self) -> Color {
        match self {
            Biome::Ocean => hex(0xb9a878),
            Biome::Beach => hex(0xe3d196),
            Biome::Grassland => hex(0x5f9e3a),
            Biome::Plains => hex(0x93a648),
            Biome::Forest => hex(0x437f33),
            Biome::Jungle => hex(0x2f8a3c),
            Biome::Savanna => hex(0xb7a551),
            Biome::Desert => hex(0xe0c47c),
            Biome::Taiga => hex(0x4d7c55),
            Biome::Tundra => hex(0x8c9474),
            Biome::Snow => hex(0xe9eff4),
            Biome::Swamp => hex(0x586b3c),
            Biome::Mountain => hex(0x8b867a),
            Biome::SnowPeak => hex(0xf3f6f9),
        }
    }

    /// What the ground is made of (for gameplay: footsteps, digging, ...).
    pub fn ground(self) -> Ground {
        match self {
            Biome::Ocean | Biome::Beach | Biome::Desert => Ground::Sand,
            Biome::Snow | Biome::SnowPeak => Ground::Snow,
            Biome::Mountain => Ground::Rock,
            Biome::Swamp => Ground::Mud,
            _ => Ground::Grass,
        }
    }

    /// Scenery that grows here: `(kind, chance per tile)`. Entries flagged as
    /// trees are additionally scaled by the local forest-clump noise so they
    /// gather into woods and clearings.
    pub fn props(self) -> &'static [(PropKind, f32)] {
        use PropKind::*;
        match self {
            Biome::Ocean => &[],
            Biome::Beach => &[(Palm, 0.012), (Rock, 0.006), (Reeds, 0.004), (Driftwood, 0.002)],
            Biome::Grassland => &[
                (Oak, 0.022),
                (Birch, 0.006),
                (Bush, 0.012),
                (Flowers, 0.035),
                (GrassTuft, 0.09),
                (Rock, 0.004),
                (Stump, 0.001),
            ],
            Biome::Plains => &[
                (Oak, 0.004),
                (Bush, 0.006),
                (GrassTuft, 0.12),
                (Flowers, 0.012),
                (Rock, 0.005),
                (Boulder, 0.0008),
            ],
            Biome::Forest => &[
                (Oak, 0.11),
                (Birch, 0.035),
                (Bush, 0.03),
                (Fern, 0.05),
                (Mushroom, 0.008),
                (Rock, 0.005),
                (Stump, 0.004),
                (GrassTuft, 0.03),
            ],
            Biome::Jungle => &[
                (JungleTree, 0.10),
                (Palm, 0.02),
                (Fern, 0.10),
                (Bush, 0.04),
                (Flowers, 0.01),
                (Rock, 0.003),
            ],
            Biome::Savanna => &[
                (Acacia, 0.012),
                (DryBush, 0.012),
                (GrassTuft, 0.07),
                (Rock, 0.005),
                (Boulder, 0.001),
            ],
            Biome::Desert => &[
                (Cactus, 0.007),
                (DryBush, 0.008),
                (Rock, 0.006),
                (Boulder, 0.0015),
                (DeadTree, 0.0008),
            ],
            Biome::Taiga => &[
                (Pine, 0.10),
                (Bush, 0.008),
                (Fern, 0.015),
                (Rock, 0.007),
                (Stump, 0.003),
                (Mushroom, 0.004),
            ],
            Biome::Tundra => &[
                (Pine, 0.006),
                (DryBush, 0.01),
                (Rock, 0.012),
                (Boulder, 0.002),
                (GrassTuft, 0.03),
            ],
            Biome::Snow => &[(SnowPine, 0.03), (SnowRock, 0.008), (DeadTree, 0.001)],
            Biome::Swamp => &[
                (SwampTree, 0.04),
                (DeadTree, 0.008),
                (Reeds, 0.10),
                (Mushroom, 0.012),
                (Fern, 0.02),
            ],
            Biome::Mountain => &[(Boulder, 0.01), (Rock, 0.02), (Pine, 0.004), (DryBush, 0.004)],
            Biome::SnowPeak => &[(SnowRock, 0.012)],
        }
    }

    pub fn from_u8(v: u8) -> Biome {
        Biome::ALL[(v as usize).min(Biome::COUNT - 1)]
    }
}

/// Surface material of a tile.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ground {
    Grass = 0,
    Sand,
    Snow,
    Rock,
    Dirt,
    Mud,
    /// A road or village path.
    Path,
    /// Floor boards / paving inside settlements.
    Paving,
}

impl Ground {
    pub fn name(self) -> &'static str {
        match self {
            Ground::Grass => "Grass",
            Ground::Sand => "Sand",
            Ground::Snow => "Snow",
            Ground::Rock => "Rock",
            Ground::Dirt => "Dirt",
            Ground::Mud => "Mud",
            Ground::Path => "Path",
            Ground::Paving => "Paving",
        }
    }
}

/// Colour of exposed rock on steep slopes.
pub const ROCK_COLOR: Color = hex(0x7d786e);
/// Colour of dirt roads.
pub const PATH_COLOR: Color = hex(0xa98a5e);
/// Colour of paved village squares.
pub const PAVING_COLOR: Color = hex(0x9a968c);
/// Colour of a river or lake bed.
pub const RIVERBED_COLOR: Color = hex(0x8f8a6a);

/// Climate inputs used to pick a biome.
#[derive(Clone, Copy, Debug)]
pub struct Climate {
    /// 0 = polar, 1 = tropical.
    pub temperature: f32,
    /// 0 = arid, 1 = soaked.
    pub moisture: f32,
}

/// Picks the biome for a point.
///
/// * `height` - terrain height above sea level.
/// * `continent` - the generator's continentalness (0 at the shoreline,
///   growing inland).
pub fn classify(climate: Climate, height: f32, continent: f32) -> Biome {
    let t = climate.temperature;
    let m = climate.moisture;
    if height < -0.15 {
        return Biome::Ocean;
    }
    if height < 1.3 && continent < 0.06 {
        return if t < 0.2 { Biome::Snow } else { Biome::Beach };
    }
    // Alpine zones: the snow line drops as it gets colder.
    let snow_line = 42.0 + 95.0 * t;
    if height > snow_line {
        return Biome::SnowPeak;
    }
    if height > snow_line - 22.0 {
        return Biome::Mountain;
    }
    if t < 0.2 {
        Biome::Snow
    } else if t < 0.36 {
        if m < 0.42 {
            Biome::Tundra
        } else {
            Biome::Taiga
        }
    } else if t < 0.68 {
        if m < 0.3 {
            Biome::Plains
        } else if m < 0.56 {
            Biome::Grassland
        } else if m > 0.78 && height < 7.0 {
            Biome::Swamp
        } else {
            Biome::Forest
        }
    } else if m < 0.34 {
        Biome::Desert
    } else if m < 0.6 {
        Biome::Savanna
    } else {
        Biome::Jungle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_covers_the_expected_biomes() {
        let c = |t, m| Climate {
            temperature: t,
            moisture: m,
        };
        assert_eq!(classify(c(0.5, 0.5), -5.0, -0.2), Biome::Ocean);
        assert_eq!(classify(c(0.5, 0.5), 0.5, 0.01), Biome::Beach);
        assert_eq!(classify(c(0.5, 0.4), 10.0, 0.3), Biome::Grassland);
        assert_eq!(classify(c(0.5, 0.7), 10.0, 0.3), Biome::Forest);
        assert_eq!(classify(c(0.5, 0.9), 3.0, 0.3), Biome::Swamp);
        assert_eq!(classify(c(0.9, 0.1), 10.0, 0.3), Biome::Desert);
        assert_eq!(classify(c(0.9, 0.9), 10.0, 0.3), Biome::Jungle);
        assert_eq!(classify(c(0.1, 0.5), 10.0, 0.3), Biome::Snow);
        assert_eq!(classify(c(0.3, 0.7), 10.0, 0.3), Biome::Taiga);
        assert_eq!(classify(c(0.5, 0.5), 150.0, 0.5), Biome::SnowPeak);
    }

    #[test]
    fn every_biome_round_trips_and_has_sane_props() {
        for (i, b) in Biome::ALL.iter().enumerate() {
            assert_eq!(*b as usize, i);
            assert_eq!(Biome::from_u8(i as u8), *b);
            let total: f32 = b.props().iter().map(|p| p.1).sum();
            assert!(total < 0.6, "{} is overcrowded ({total})", b.name());
        }
    }
}
