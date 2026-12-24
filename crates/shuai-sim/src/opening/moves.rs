//! Turns waves into the moves of the real game, which moves all or half of an army.

use std::collections::HashSet;

#[cfg(verus_only)]
use {super::divide::proof::amount, vstd::prelude::*};

use super::OpeningMove;
use super::land::{HOME, Land};

/// The tiles one wave enters, and whether it captures each.
pub(super) type Tree = Vec<(usize, bool)>;

/// Finds the moves that play `waves` in order, or returns `None` if it knows no way.
///
/// It tries every legal move that keeps to the waves, until no `tries` are left.
pub(super) fn play(
    land: &Land,
    round: usize,
    waves: &[Tree],
    tries: &mut usize,
) -> Option<Vec<OpeningMove>> {
    let tiles = land.tiles.len();
    let mut needed = vec![0];
    for wave in waves {
        let captures = wave.iter().filter(|(_, captures)| *captures).count();
        needed.push(needed[needed.len() - 1] + captures);
    }
    let mut player = Player {
        land,
        round,
        waves,
        armies: vec![0; tiles],
        owners: vec![0; tiles],
        entered: vec![vec![false; tiles]; waves.len()],
        starts: vec![],
        needed,
        left: waves.iter().map(Vec::len).sum(),
        failed: HashSet::new(),
        moves: vec![],
        tries: *tries,
    };
    let is_found = player.play(0, 1);
    *tries = player.tries;
    is_found.then_some(player.moves)
}

struct Player<'a> {
    land: &'a Land,
    round: usize,
    waves: &'a [Tree],
    /// The armies on each tile but the general.
    armies: Vec<usize>,
    /// The turn after the one on which the last army on a tile left the general, or 0.
    owners: Vec<usize>,
    /// Which tiles each wave has been to.
    entered: Vec<Vec<bool>>,
    /// The turn after the one on which each wave left the general.
    starts: Vec<usize>,
    /// How many tiles the first waves capture, by the number of waves.
    needed: Vec<usize>,
    /// How many tiles the waves still have to enter.
    left: usize,
    /// What did not work out.
    failed: HashSet<Vec<usize>>,
    moves: Vec<OpeningMove>,
    tries: usize,
}

impl Player<'_> {
    /// Plays from a turn on, with some armies at the general.
    fn play(&mut self, turn: usize, home: usize) -> bool {
        if self.left == 0 {
            return true;
        }
        if turn + self.left > self.round || self.tries == 0 {
            return false;
        }
        self.tries -= 1;
        let state = self.state(turn, home);
        if self.failed.contains(&state) {
            return false;
        }
        // A wave goes on before the next one leaves if it can. Then that one can wait on the
        // server behind it, and a late update delays neither.
        for tile in 1..self.armies.len() {
            if self.armies[tile] > 1 && self.leave(turn, home, tile, self.owners[tile]) {
                return true;
            }
        }
        // A wave can only leave as the next one, or as one that no plan needs.
        let is_next = self.starts.len() < self.waves.len();
        if is_next {
            self.starts.push(turn + 1);
            if self.leave(turn, home, HOME, turn + 1) {
                return true;
            }
            self.starts.pop();
        }
        if turn + self.left < self.round
            && (self.play(turn + 1, home + turn % 2) || self.leave(turn, home, HOME, turn + 1))
        {
            return true;
        }
        self.failed.insert(state);
        false
    }

    fn state(&self, turn: usize, home: usize) -> Vec<usize> {
        let mut state = vec![turn, home];
        state.extend(&self.starts);
        for (tile, &armies) in self.armies.iter().enumerate() {
            if armies > 0 {
                let waves = self
                    .entered
                    .iter()
                    .fold(0, |waves, entered| waves * 2 + usize::from(entered[tile]));
                state.extend([tile, armies, self.owners[tile], waves]);
            }
        }
        state
    }

    /// Moves an army of the wave `owner` out of a tile in every way.
    fn leave(&mut self, turn: usize, home: usize, start: usize, owner: usize) -> bool {
        let there = if start == HOME {
            home
        } else {
            self.armies[start]
        };
        for half in [false, true] {
            let moved = moved(there, half);
            if moved == 0 || half && moved + 1 == there {
                continue;
            }
            let home = if start == HOME { home - moved } else { home };
            // Every capture up to this wave needs an army outside the general.
            if start == HOME && 1 + turn / 2 - home < self.needed[self.starts.len()] {
                continue;
            }
            self.armies[start] = there - moved;
            for end in self.ends(start) {
                self.moves.push(OpeningMove {
                    turn,
                    start,
                    end,
                    half,
                });
                if self.arrive(turn, home, end, moved, owner) {
                    return true;
                }
                self.moves.pop();
            }
            self.armies[start] = if start == HOME { 0 } else { there };
        }
        false
    }

    fn ends(&self, start: usize) -> Vec<usize> {
        let mut ends: Vec<usize> = (self.land.sides[start].iter())
            .map(|side| side.tile)
            .collect();
        if start != HOME && self.land.distances[start] == 1 {
            ends.push(HOME);
        }
        ends
    }

    fn arrive(
        &mut self,
        turn: usize,
        mut home: usize,
        end: usize,
        moved: usize,
        owner: usize,
    ) -> bool {
        home += turn % 2;
        let can_wait = turn + self.left < self.round;
        if end == HOME {
            return can_wait && self.play(turn + 1, home + moved);
        }
        let (armies, before) = (self.armies[end], self.owners[end]);
        // Where armies meet, they belong to the later wave.
        let joins = before > owner;
        let wave = self.starts.iter().position(|&start| start == owner);
        let enters = wave.filter(|&wave| !joins && !self.entered[wave][end]);
        let is_planned = match enters {
            Some(wave) => (self.waves[wave].iter())
                .any(|&(tile, captures)| tile == end && captures == (armies == 0)),
            None => can_wait && armies > 0,
        };
        if !is_planned {
            return false;
        }
        self.armies[end] += moved;
        self.owners[end] = before.max(owner);
        if let Some(wave) = enters {
            self.entered[wave][end] = true;
            self.left -= 1;
        }
        if self.play(turn + 1, home) {
            return true;
        }
        if let Some(wave) = enters {
            self.entered[wave][end] = false;
            self.left += 1;
        }
        (self.armies[end], self.owners[end]) = (armies, before);
        false
    }
}

/// Returns how many of a tile's armies move. One always stays.
#[cfg_attr(verus_only, verus_verify)]
#[cfg_attr(verus_only, verus_spec(armies =>
    ensures
        armies == amount(army as int, half),
))]
pub(super) fn moved(army: usize, half: bool) -> usize {
    if half {
        army / 2
    } else {
        army.saturating_sub(1)
    }
}
