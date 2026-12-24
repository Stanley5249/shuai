//! Which waves fit into a round.
//!
//! A wave is an army that leaves the general at once. It enters a tree of tiles around
//! the general, where it captures some and passes others that earlier waves captured.

/// What the waves chosen so far do, which are the last ones of the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Later {
    pub(super) captures: usize,
    pub(super) passes: usize,
}

/// Entered and captured tiles.
pub(super) type Size = (usize, usize);

impl Later {
    /// Adds the wave before these.
    pub(super) fn after(self, (entered, captures): Size) -> Self {
        Self {
            captures: self.captures + captures,
            passes: self.passes + entered - captures,
        }
    }
}

/// How many tiles a plan captures, and in how many turns.
#[derive(Debug, Clone, Copy)]
pub(super) struct Target {
    pub(super) captures: usize,
    pub(super) round: usize,
}

impl Target {
    /// Returns the most tiles that the wave before `later` can enter.
    ///
    /// The general needs two turns for each army, so the wave leaves after two turns for
    /// each capture up to its own. From then on, every tile that is entered takes a turn.
    /// It also passes only tiles that waves before it captured.
    pub(super) fn most_entered(self, later: Later) -> usize {
        let turns = self.round + later.captures;
        let in_time = turns.saturating_sub(2 * self.captures + later.passes);
        in_time.min(self.captures - later.captures)
    }

    /// Returns the most tiles that any wave enters.
    pub(super) fn largest_wave(self) -> usize {
        self.captures.min((self.round - self.captures) / 2)
    }
}
