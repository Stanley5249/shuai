//! The order in which the server executes the moves of one turn.

use std::cmp::Reverse;

use crate::game::Move;

/// What a move's rank depends on, read from the map before any move executes.
#[derive(Debug, Clone, Copy)]
pub struct Rank {
    /// The target belongs to the mover's team.
    pub defensive: bool,
    /// The target is a general.
    pub attacks_general: bool,
    /// The army on the source tile.
    pub army: i32,
}

/// Sorts moves by rank, then lets each move wait for moves entering its source.
///
/// Defensive moves rank before attacks, and ordinary targets before generals within each
/// group. Within a group, larger source armies rank first, and equal ranks keep the order
/// they came in. Two armies that swap tiles do not wait for each other. When moves form a
/// longer cycle, the highest rank goes.
pub fn execution_order(mut moves: Vec<(Rank, Move)>) -> Vec<Move> {
    moves.sort_by_key(|(rank, _)| (!rank.defensive, rank.attacks_general, Reverse(rank.army)));
    let mut remaining: Vec<Move> = moves.into_iter().map(|(_, step)| step).collect();
    let mut ordered = Vec::with_capacity(remaining.len());
    while !remaining.is_empty() {
        let next = remaining
            .iter()
            .position(|step| {
                !remaining
                    .iter()
                    .any(|other| other.end == step.start && other.start != step.end)
            })
            .unwrap_or(0);
        ordered.push(remaining.remove(next));
    }
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(moves: &[(usize, usize, usize, Rank)]) -> Vec<usize> {
        let moves = moves
            .iter()
            .map(|&(player, start, end, rank)| {
                let step = Move {
                    player,
                    start,
                    end,
                    half: false,
                    turn: 0,
                };
                (rank, step)
            })
            .collect();
        execution_order(moves)
            .iter()
            .map(|step| step.player)
            .collect()
    }

    const fn rank(defensive: bool, attacks_general: bool, army: i32) -> Rank {
        Rank {
            defensive,
            attacks_general,
            army,
        }
    }

    #[test]
    fn ranks_defense_then_army_then_generals() {
        let moves = [
            (0, 0, 1, rank(false, true, 90)),
            (1, 10, 11, rank(false, false, 5)),
            (2, 20, 21, rank(false, false, 8)),
            (3, 30, 31, rank(true, false, 2)),
            (4, 40, 41, rank(false, false, 8)),
        ];
        assert_eq!(order(&moves), [3, 2, 4, 1, 0]);
    }

    #[test]
    fn waits_for_moves_entering_the_source() {
        let chain = [
            (0, 1, 2, rank(false, false, 9)),
            (1, 0, 1, rank(false, false, 3)),
        ];
        assert_eq!(order(&chain), [1, 0]);
        let swap = [
            (0, 1, 2, rank(false, false, 3)),
            (1, 2, 1, rank(false, false, 9)),
        ];
        assert_eq!(order(&swap), [1, 0]);
        let cycle = [
            (0, 0, 1, rank(false, false, 3)),
            (1, 1, 5, rank(false, false, 9)),
            (2, 5, 4, rank(false, false, 5)),
            (3, 4, 0, rank(false, false, 4)),
        ];
        assert_eq!(order(&cycle), [1, 2, 3, 0]);
    }
}
