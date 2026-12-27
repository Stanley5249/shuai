//! What a search needs from the hardware.

use std::error::Error;
use std::time::{Duration, Instant};

use crate::{Branch, Seat, Team};

/// Runs the network for a search, and lends it the threads that simulate the games.
pub trait Backend {
    /// A number in the answers of the network.
    type Output: Copy + Into<f32> + Send + Sync;

    fn team(&mut self) -> &mut Team;

    /// Returns how many games a batch always has room for, which cost nothing to add.
    fn room(&self) -> usize {
        0
    }

    /// Returns how long the host had nothing to do so far but wait for answers.
    fn waited(&self) -> Duration;

    /// Returns the answer for each seat.
    ///
    /// # Errors
    /// Returns an error if the hardware no longer answers.
    fn answer(&mut self, seats: &[&Seat]) -> Result<Vec<Vec<Self::Output>>, Box<dyn Error>>;

    /// Calls `step` with the answers for both seats of each branch, for every tick up to `depth`.
    ///
    /// The last call has the answers for the final positions, and `depth` as the tick even if
    /// `deadline` came first.
    ///
    /// # Errors
    /// Returns an error if the hardware no longer answers.
    fn play(
        &mut self,
        branches: &mut [Branch],
        depth: usize,
        deadline: Option<Instant>,
        step: impl Fn(&mut Branch, &[Self::Output], usize) + Sync,
    ) -> Result<(), Box<dyn Error>>;
}
