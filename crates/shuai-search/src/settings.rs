//! How a side searches.

use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

/// How one side decides, such as `games=64,depth=16`.
///
/// The defaults are the strongest settings of the [experiments], without a clock.
///
/// [experiments]: https://github.com/Stanley5249/shuai/blob/main/docs/experiments/README.md
///
/// Without games to play forward, a side takes its first candidate. That is the policy's
/// favorite, or the move of the hand-written strategy with `takes_advice`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each setting changes one thing"
)]
pub struct Settings {
    /// Games to play per decision at least, over all candidates. A [`Backend`](crate::Backend) that
    /// always answers whole batches plays more.
    pub games: usize,
    /// Moves to compare at most.
    pub candidates: usize,
    /// Equal shares of the games, one after the other. Only the finalists play after the first.
    pub phases: usize,
    /// Moves that stay after the first phase.
    pub finalists: usize,
    /// Ticks that each game plays.
    pub depth: usize,
    /// How much win estimate outweighs one nat of the policy.
    pub temperature: f32,
    /// Candidates need this share of the policy's favorite.
    pub least: f32,
    /// Whether to also try the move of the hand-written strategy, with the weight of the
    /// policy's favorite.
    pub takes_advice: bool,
    /// Whether games that try the strategy's move also follow the strategy afterwards.
    pub follows_advice: bool,
    /// The `Style` of the strategy.
    pub patience: f32,
    pub strike: f32,
    pub watch: f32,
    /// How much growth in land, army and cities counts next to a win. The network's win
    /// estimate notices small differences poorly.
    pub growth: f32,
    /// The weight of a proposed plan next to the policy's favorite, or 0 for no plans. The
    /// rest of a plan that the side already follows weighs as much as the favorite.
    pub plans: f32,
    /// Whether to start from the true position, which bounds what a better belief can win.
    pub knows_all: bool,
    /// Whether every candidate also meets the same luck in the same world.
    pub shares_luck: bool,
    /// Milliseconds to spend on a decision. More phases follow while another one fits.
    pub budget: u32,
    /// Milliseconds after which running games stop early, or 0 to always finish them.
    pub deadline: u32,
    /// Number of D4-dihedral root viewpoints evaluated in one batch for prior & belief super-resolution.
    #[serde(default = "one_view")]
    pub views: usize,
    /// Whether to retain and belief-filter surviving candidate worlds across consecutive turns.
    #[serde(default)]
    pub reuse: bool,
}

const fn one_view() -> usize {
    1
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            games: 64,
            candidates: 4,
            phases: 1,
            finalists: 3,
            depth: 16,
            temperature: 0.03,
            least: 0.03,
            takes_advice: false,
            follows_advice: false,
            patience: 1.0,
            strike: 0.0,
            watch: 0.0,
            growth: 0.0,
            plans: 0.0,
            knows_all: false,
            shares_luck: true,
            budget: 0,
            deadline: 0,
            views: 1,
            reuse: false,
        }
    }
}

impl Settings {
    /// Returns the defaults for a game with a clock. A turn takes 500 ms, and a move to
    /// generals.io can spend half of that on the way.
    #[must_use]
    pub fn live() -> Self {
        Self {
            budget: 150,
            deadline: 240,
            ..Self::default()
        }
    }

    /// Changes the defaults by a list of `key=value`.
    ///
    /// # Errors
    /// Returns an error for an unknown key or a value of another type.
    pub fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        Self::default().with(text)
    }

    /// Changes these settings by a list of `key=value`.
    ///
    /// # Errors
    /// Returns an error for an unknown key or a value of another type.
    pub fn with(self, text: &str) -> Result<Self, Box<dyn Error>> {
        let mut settings = serde_json::to_value(self)?;
        for item in text.split(',').filter(|item| !item.is_empty()) {
            let (key, value) = item.split_once('=').ok_or("settings need key=value")?;
            *(settings.get_mut(key)).ok_or_else(|| format!("unknown setting {key}"))? =
                serde_json::from_str(value)?;
        }
        let parsed: Self = serde_json::from_value(settings)?;
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(self) -> Result<(), Box<dyn Error>> {
        if self.phases == 0 {
            return Err("phases must be at least 1".into());
        }
        if self.candidates == 0 {
            return Err("candidates must be at least 1".into());
        }
        if self.finalists == 0 {
            return Err("finalists must be at least 1".into());
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err("temperature must be positive and finite".into());
        }
        if !self.least.is_finite() || self.least < 0.0 {
            return Err("least must be non-negative and finite".into());
        }
        if self.deadline > 0 && self.budget > 0 && self.deadline < self.budget {
            return Err("deadline must be >= budget when both are set".into());
        }
        if !(1..=8).contains(&self.views) {
            return Err("views must be in 1..=8".into());
        }
        Ok(())
    }
}

/// Writes every setting so that [`Settings::parse`] reads it.
impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Going through a value would write an `f32` with the digits of an `f64`.
        let settings = serde_json::to_string(self).map_err(|_| fmt::Error)?;
        let settings = settings.trim_matches(['{', '}']).replace('"', "");
        f.write_str(&settings.replace(':', "="))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_read_what_they_write() {
        let settings = Settings::live().with("games=32,temperature=0.02").unwrap();
        assert_eq!((settings.games, settings.budget), (32, 150));
        assert_eq!(Settings::parse(&settings.to_string()).unwrap(), settings);
        for text in [
            "games",
            "game=3",
            "games=many",
            "phases=0",
            "candidates=0",
            "finalists=0",
            "temperature=0",
            "temperature=-0.1",
            "least=-0.1",
            "budget=200,deadline=100",
        ] {
            Settings::parse(text).unwrap_err();
        }
    }
}
