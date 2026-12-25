use std::fmt;

use super::Bot;

type Create = Box<dyn Fn() -> Box<dyn Bot> + Send + Sync>;

/// The bots that a program offers, by name.
///
/// ```
/// use shuai_sim::prelude::*;
///
/// let mut roster = Roster::default();
/// roster.add("lazy", || Box::new(|_: &View| None));
/// roster.add("still", || Box::new(|_: &View| None));
/// let mut bots = ["lazy", "still"].map(|name| roster.create(name).unwrap());
/// let game = play(&random_map(&[1, 2], 7), &mut bots, 10)?;
/// assert_eq!(game.turn(), 10);
/// # Ok::<(), SetupError>(())
/// ```
#[derive(Default)]
pub struct Roster {
    bots: Vec<(String, Create)>,
}

impl Roster {
    /// Adds a bot, or replaces the one that has this name.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        create: impl Fn() -> Box<dyn Bot> + Send + Sync + 'static,
    ) {
        let name = name.into();
        self.bots.retain(|(other, _)| *other != name);
        self.bots.push((name, Box::new(create)));
    }

    /// Iterates over the names, oldest first.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.bots.iter().map(|(name, _)| name.as_str())
    }

    /// Returns a new bot by name, ready for one game.
    #[must_use]
    pub fn create(&self, name: &str) -> Option<Box<dyn Bot>> {
        let (_, create) = self.bots.iter().find(|(other, _)| other == name)?;
        Some(create())
    }
}

impl fmt::Debug for Roster {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.names()).finish()
    }
}
