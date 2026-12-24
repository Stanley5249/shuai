//! Which waves fit into a round.
//!
//! A wave is an army that leaves the general at once. It enters a tree of tiles around
//! the general, where it captures some and passes others that earlier waves captured.

#[cfg(verus_only)]
use {super::proof, vstd::prelude::*};

/// What the waves chosen so far do, which are the last ones of the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(verus_only, verus_verify)]
pub(super) struct Later {
    pub(super) captures: usize,
    pub(super) passes: usize,
}

/// Entered and captured tiles.
pub(super) type Size = (usize, usize);

#[cfg_attr(verus_only, verus_verify)]
impl Later {
    /// Adds the wave before these.
    #[cfg_attr(verus_only, verus_spec(all =>
        requires
            captures <= entered,
            self.captures + captures <= usize::MAX,
            self.passes + entered <= usize::MAX,
        ensures
            all.captures == self.captures + captures,
            all.passes == self.passes + (entered - captures),
    ))]
    pub(super) fn after(self, (entered, captures): Size) -> Self {
        Self {
            captures: self.captures + captures,
            passes: self.passes + entered - captures,
        }
    }
}

/// How many tiles a plan captures, and in how many turns.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(verus_only, verus_verify)]
pub(super) struct Target {
    pub(super) captures: usize,
    pub(super) round: usize,
}

#[cfg_attr(verus_only, verus_verify)]
impl Target {
    /// Returns the most tiles that the wave before `later` can enter.
    ///
    /// The general needs two turns for each army, so the wave leaves after two turns for
    /// each capture up to its own. From then on, every tile that is entered takes a turn.
    /// It also passes only tiles that waves before it captured.
    #[cfg_attr(verus_only, verus_spec(most =>
        requires
            later.captures <= self.captures,
            self.round + later.captures <= usize::MAX,
            2 * self.captures + later.passes <= usize::MAX,
        ensures
            most == proof::most_entered(
                self.captures as int, self.round as int, later.captures as int, later.passes as int),
    ))]
    pub(super) fn most_entered(self, later: Later) -> usize {
        let turns = self.round + later.captures;
        let in_time = turns.saturating_sub(2 * self.captures + later.passes);
        in_time.min(self.captures - later.captures)
    }

    /// Returns the most tiles that any wave enters.
    #[cfg_attr(verus_only, verus_spec(most =>
        requires
            self.captures <= self.round,
        ensures
            forall|captures: int, passes: int| 0 <= captures <= self.captures && 0 <= passes
                ==> #[trigger] proof::most_entered(
                    self.captures as int, self.round as int, captures, passes) <= most,
            most <= self.captures,
            2 * most <= self.round - self.captures,
    ))]
    pub(super) fn largest_wave(self) -> usize {
        self.captures.min((self.round - self.captures) / 2)
    }
}
