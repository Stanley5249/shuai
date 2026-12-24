//! Turns waves into the moves of the real game, which moves all or half of an army.

use std::collections::HashSet;

#[cfg(verus_only)]
use vstd::prelude::*;

use super::OpeningMove;
use super::land::{HOME, Land};

/// The tiles one wave enters, and whether it captures each.
pub(super) type Tree = Vec<(usize, bool)>;

/// Moves into tiles that the wave has been to before a tree counts as unplayable.
const MOST_DETOURS: usize = 6;
/// Moves to try before a plan counts as unplayable.
const MOST_TRIES: usize = 20_000;

/// Finds the moves that play `waves` in order, or returns `None` if it knows no way.
pub(super) fn play(land: &Land, round: usize, waves: &[Tree]) -> Option<Vec<OpeningMove>> {
    let mut left: Vec<usize> = waves.iter().map(Vec::len).collect();
    for wave in (1..left.len()).rev() {
        left[wave - 1] += left[wave];
    }
    let mut player = Player {
        land,
        round,
        waves,
        left,
        failed: HashSet::new(),
        moves: vec![],
        tries: 0,
    };
    player.play(0, 0, 0).then_some(player.moves)
}

struct Player<'a> {
    land: &'a Land,
    round: usize,
    waves: &'a [Tree],
    /// Tiles to enter from each wave on.
    left: Vec<usize>,
    /// By wave, turn and armies gone: what did not work out.
    failed: HashSet<(usize, usize, usize)>,
    moves: Vec<OpeningMove>,
    tries: usize,
}

impl Player<'_> {
    /// Plays the waves from `wave` on, after `gone` armies left the general.
    fn play(&mut self, wave: usize, turn: usize, gone: usize) -> bool {
        let Some(tree) = self.waves.get(wave) else {
            return true;
        };
        if self.left[wave] > self.round || !self.failed.insert((wave, turn, gone)) {
            return false;
        }
        let captures = tree.iter().filter(|(_, captured)| *captured).count();
        let last_start = self.round - self.left[wave];
        for start in turn..=last_start {
            let army = 1 + start / 2 - gone;
            for half in [false, true] {
                let moved = moved(army, half);
                if moved < captures {
                    continue;
                }
                let detours = (0..=MOST_DETOURS.min(last_start - start))
                    .find(|&detours| self.leave(wave, start, half, moved, detours));
                if let Some(detours) = detours {
                    let mark = self.moves.len() - tree.len() - detours;
                    if self.play(wave + 1, start + tree.len() + detours, gone + moved) {
                        return true;
                    }
                    self.moves.truncate(mark);
                }
            }
        }
        false
    }

    fn leave(
        &mut self,
        wave: usize,
        turn: usize,
        half: bool,
        moved: usize,
        detours: usize,
    ) -> bool {
        let tree = &self.waves[wave];
        for (first, &(tile, _)) in tree.iter().enumerate() {
            if self.land.distances[tile] != 1 {
                continue;
            }
            let mut armies: Vec<usize> = tree
                .iter()
                .map(|&(_, captured)| usize::from(!captured))
                .collect();
            armies[first] += moved;
            self.moves.push(OpeningMove {
                turn,
                start: HOME,
                end: tile,
                half,
            });
            if self.spread(tree, &mut armies, 1 << first, detours) {
                return true;
            }
            self.moves.pop();
        }
        false
    }

    /// Enters the rest of a tree, with exactly `detours` moves into tiles it `entered`.
    fn spread(
        &mut self,
        tree: &[(usize, bool)],
        armies: &mut [usize],
        entered: u32,
        detours: usize,
    ) -> bool {
        self.tries += 1;
        if entered.count_ones() as usize == tree.len() {
            return detours == 0;
        }
        if self.tries > MOST_TRIES {
            return false;
        }
        for start in 0..tree.len() {
            for half in [false, true] {
                let moved = moved(armies[start], half);
                if moved == 0 || (half && armies[start] < 3) {
                    continue;
                }
                for end in 0..tree.len() {
                    let again = entered >> end & 1 == 1;
                    let near = (self.land.sides[tree[start].0].iter())
                        .any(|side| side.tile == tree[end].0);
                    if !near || (again && detours == 0) {
                        continue;
                    }
                    armies[start] -= moved;
                    armies[end] += moved;
                    let turn = self.moves[self.moves.len() - 1].turn + 1;
                    self.moves.push(OpeningMove {
                        turn,
                        start: tree[start].0,
                        end: tree[end].0,
                        half,
                    });
                    if self.spread(
                        tree,
                        armies,
                        entered | 1 << end,
                        detours - usize::from(again),
                    ) {
                        return true;
                    }
                    self.moves.pop();
                    armies[start] += moved;
                    armies[end] -= moved;
                }
            }
        }
        false
    }
}

/// Returns how many of a tile's armies move. One always stays.
#[cfg_attr(verus_only, verus_verify)]
#[cfg_attr(verus_only, verus_spec(armies =>
    ensures
        army >= 2 ==> 0 < armies < army,
        army < 2 ==> armies == 0,
))]
pub(super) fn moved(army: usize, half: bool) -> usize {
    if half {
        army / 2
    } else {
        army.saturating_sub(1)
    }
}
