use std::path::PathBuf;

use serde::{Deserialize, Deserializer, Serialize};
use shuai_net::Shape;

use super::Settings;
use crate::networks::BASELINE;

/// What a run may choose. The aliases read the launches from before 2027, which had the names of
/// environment variables.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// How PPO learns.
    #[serde(alias = "SHUAI_PPO", deserialize_with = "read_settings")]
    pub ppo: Settings,
    /// The size of a network that starts from random weights.
    #[serde(with = "SavedShape")]
    pub shape: Shape,
    /// The layers that a first network without any gets to imagine with.
    pub dynamics: usize,
    /// The updates between two samples of the gradients, or 0 for none.
    pub gradient_interval: usize,
    /// A folder of frozen networks that play against the policy.
    #[serde(alias = "SHUAI_LEAGUE")]
    pub league: Option<PathBuf>,
    /// Positions from replays that games can restart from.
    #[serde(alias = "SHUAI_POSITIONS")]
    pub positions: Option<PathBuf>,
    /// Maps from replays for the starts. Without them, the generator makes maps.
    #[serde(alias = "SHUAI_TRAIN_MAPS")]
    pub maps: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ppo: Settings::default(),
            shape: BASELINE,
            dynamics: 0,
            gradient_interval: 64,
            league: None,
            positions: None,
            maps: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Shape")]
struct SavedShape {
    width: usize,
    layers: usize,
    heads: usize,
    hidden: usize,
    dynamics: usize,
    spatial: bool,
}

/// Reads all settings, or the text that changed the defaults in the launches from before 2027.
fn read_settings<'de, D: Deserializer<'de>>(source: D) -> Result<Settings, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Saved {
        Text(String),
        Settings(Settings),
    }
    match Saved::deserialize(source)? {
        Saved::Text(text) => Settings::parse(&text).map_err(serde::de::Error::custom),
        Saved::Settings(settings) => Ok(settings),
    }
}
