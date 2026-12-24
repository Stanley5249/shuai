//! Decides attacks from server observations, without any I/O.
//!
//! The rules and their evidence are in `docs/protocol/attack-queue.md`.

use std::collections::HashMap;

use shuai_sim::opening::{OpeningMove, ROUND};

/// How many ticks the index may stay behind a submitted move. One tick is normal, and
/// the rest tolerates missed ticks.
const STALL_TICKS: i64 = 4;

/// What the latest update shows about one tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tile {
    /// Whether the local player owns the tile.
    pub(super) owned: bool,
    /// The visible army count, which is zero for an unseen tile.
    pub(super) army: i64,
}

/// The server-observed values one decision needs.
pub(super) struct Progress<T> {
    /// The turn the update reports.
    pub(super) turn: i64,
    /// The server attack index, which may be absent or `-1`.
    pub(super) attack_index: Option<i64>,
    /// Reads a tile from the reconstructed map.
    pub(super) tile: T,
}

/// One attack to submit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlannedAttack {
    /// The source tile.
    pub(super) from: usize,
    /// The destination tile.
    pub(super) to: usize,
    /// Whether half of the army stays, instead of one.
    pub(super) half: bool,
    /// The client index, unique within the match.
    pub(super) attack_index: i32,
}

/// Why a plan can no longer be proved complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Deviation {
    /// The server took the move from its queue, but the destination gained nothing.
    MoveFailed,
    /// The index has not reached the move within the stall bound.
    IndexStalled,
    /// The server index is beyond anything submitted, so its meaning is unknown.
    UnexplainedIndex,
    /// The next move's source is not owned.
    SourceLost,
    /// A wave ran out of armies with captures still ahead, and only a general
    /// generates more before the opening ends.
    TooFewArmies,
}

/// What a plan is waiting for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitReason {
    /// The next wave's start turn has not arrived.
    Schedule,
    /// The index has not yet reached the submitted move.
    IndexAdvance,
    /// The general does not yet have the armies that the next wave needs.
    Armies,
}

/// What to do after one observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// Nothing can be decided yet.
    Wait(WaitReason),
    /// Submit this attack. It will not be returned again.
    Attack(PlannedAttack),
    /// Every planned move is proved by server observations, or was skipped because it
    /// only crossed owned land without the armies to move.
    Complete,
    /// Stop the plan. A deviated move is never replayed.
    Deviated(Deviation),
}

#[derive(Debug)]
struct PlannedMove {
    from: usize,
    to: usize,
    half: bool,
    earliest_turn: i64,
    planned_turn: i64,
    starts_wave: bool,
    /// The moves of the wave from this one on.
    ahead: Vec<OpeningMove>,
}

#[derive(Debug)]
struct InFlight {
    submitted_turn: i64,
    destination_army: i64,
}

/// Tracks one match's plan, with at most one move in flight.
#[derive(Debug)]
pub(super) struct Execution {
    moves: Vec<PlannedMove>,
    next_move: usize,
    in_flight: Option<InFlight>,
}

impl Execution {
    /// Splits the moves into waves from the general, and holds each wave until its turn.
    #[must_use]
    pub(super) fn new(moves: &[OpeningMove]) -> Self {
        let general = moves.first().map(|first| first.start);
        let turn = |planned: &OpeningMove| i64::try_from(planned.turn).expect("a round is short");
        let waves = moves.chunk_by(|_, next| Some(next.start) != general);
        let moves = waves
            .flat_map(|wave| {
                wave.iter()
                    .enumerate()
                    .map(|(position, planned)| PlannedMove {
                        from: planned.start,
                        to: planned.end,
                        half: planned.half,
                        earliest_turn: turn(&wave[0]),
                        planned_turn: turn(planned),
                        starts_wave: position == 0,
                        ahead: wave[position..].to_vec(),
                    })
            })
            .collect();
        Self {
            moves,
            next_move: 0,
            in_flight: None,
        }
    }

    /// Returns the turn the plan gives the move now in flight, or next.
    #[must_use]
    pub(super) fn planned_turn(&self) -> Option<i64> {
        self.moves
            .get(self.next_move)
            .map(|planned| planned.planned_turn)
    }

    /// Names the move in flight or next, for a report of what went wrong.
    #[must_use]
    pub(super) fn current_move(&self) -> String {
        let number = self.next_move + 1;
        let total = self.moves.len();
        match self.moves.get(self.next_move) {
            Some(planned) => format!(
                "move {number} of {total}, from {} to {}",
                planned.from, planned.to
            ),
            None => format!("the end of {total} moves"),
        }
    }

    /// Applies one observation. Repeated turns are safe, so heartbeats need no filtering.
    pub(super) fn observe(&mut self, progress: &Progress<impl Fn(usize) -> Tile>) -> Step {
        if let Some(in_flight) = &self.in_flight {
            let attack_index = i64::try_from(self.next_move + 1).expect("move count fits i64");
            let observed = progress.attack_index.unwrap_or(-1);
            if observed > attack_index {
                return Step::Deviated(Deviation::UnexplainedIndex);
            }
            if observed < attack_index {
                return if progress.turn - in_flight.submitted_turn > STALL_TICKS {
                    Step::Deviated(Deviation::IndexStalled)
                } else {
                    Step::Wait(WaitReason::IndexAdvance)
                };
            }
            let destination = (progress.tile)(self.moves[self.next_move].to);
            if !destination.owned || destination.army <= in_flight.destination_army {
                return Step::Deviated(Deviation::MoveFailed);
            }
            self.next_move += 1;
            self.in_flight = None;
        }
        loop {
            let Some(planned) = self.moves.get(self.next_move) else {
                return Step::Complete;
            };
            if progress.turn < planned.earliest_turn {
                return Step::Wait(WaitReason::Schedule);
            }
            let source = (progress.tile)(planned.from);
            if !source.owned {
                return Step::Deviated(Deviation::SourceLost);
            }
            let is_owned = |tile| (progress.tile)(tile).owned;
            if planned.starts_wave {
                // A late departure leaves fewer armies for the next wave, so a wave
                // waits for its general. The plan's own schedule never waits here.
                if source.army < armies_for(&planned.ahead, is_owned) {
                    return Step::Wait(WaitReason::Armies);
                }
            } else if source.army < 2 {
                if planned.ahead.iter().any(|ahead| !is_owned(ahead.end)) {
                    return Step::Deviated(Deviation::TooFewArmies);
                }
                // The rest of this wave only crosses owned land. The move cannot run
                // and would gain nothing, so nothing is left to prove.
                self.next_move += 1;
                continue;
            }
            self.in_flight = Some(InFlight {
                submitted_turn: progress.turn,
                destination_army: (progress.tile)(planned.to).army,
            });
            return Step::Attack(PlannedAttack {
                from: planned.from,
                to: planned.to,
                half: planned.half,
                attack_index: i32::try_from(self.next_move + 1).expect("move count fits i32"),
            });
        }
    }
}

/// Returns the fewest armies on the general with which a wave captures all of its tiles.
///
/// More armies never hurt, because every stack of the wave is then at least as large.
fn armies_for(wave: &[OpeningMove], is_owned: impl Fn(usize) -> bool) -> i64 {
    let is_enough = |&armies: &i64| {
        let mut stacks = HashMap::from([(wave[0].start, armies)]);
        wave.iter().all(|planned| {
            let start = stacks.get(&planned.start).copied().unwrap_or(0);
            let moved = if planned.half { start / 2 } else { start - 1 };
            let end = (stacks.get(&planned.end).copied())
                .unwrap_or_else(|| i64::from(is_owned(planned.end)));
            stacks.insert(planned.start, start - moved);
            stacks.insert(planned.end, end + moved);
            // A move over owned land may fail, because nothing depends on it.
            moved > 0 || end > 0
        })
    };
    let most = i64::try_from(ROUND).expect("a round is short");
    (2..most).find(is_enough).unwrap_or(most)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::Value;

    use super::*;

    #[derive(Deserialize)]
    struct PlannedPath {
        start_turn: usize,
        vertices: Vec<usize>,
    }

    #[derive(Deserialize)]
    struct Header {
        evidence: String,
        plan: Vec<PlannedPath>,
    }

    #[derive(Deserialize)]
    struct Observation {
        turn: i64,
        attack_index: Option<i64>,
        /// Owned tiles and their armies. Every other tile is unowned with no army.
        owned: HashMap<usize, i64>,
        expect: Value,
    }

    fn expected_step(expect: &Value) -> Step {
        match expect {
            Value::String(step) => match step.as_str() {
                "wait_schedule" => Step::Wait(WaitReason::Schedule),
                "wait_index_advance" => Step::Wait(WaitReason::IndexAdvance),
                "wait_armies" => Step::Wait(WaitReason::Armies),
                "complete" => Step::Complete,
                "move_failed" => Step::Deviated(Deviation::MoveFailed),
                "index_stalled" => Step::Deviated(Deviation::IndexStalled),
                "unexplained_index" => Step::Deviated(Deviation::UnexplainedIndex),
                "source_lost" => Step::Deviated(Deviation::SourceLost),
                "too_few_armies" => Step::Deviated(Deviation::TooFewArmies),
                other => panic!("unknown expected step {other}"),
            },
            Value::Array(attack) => Step::Attack(PlannedAttack {
                from: usize::try_from(attack[0].as_u64().unwrap()).unwrap(),
                to: usize::try_from(attack[1].as_u64().unwrap()).unwrap(),
                half: false,
                attack_index: i32::try_from(attack[2].as_i64().unwrap()).unwrap(),
            }),
            other => panic!("unknown expected step {other}"),
        }
    }

    fn path_moves(start_turn: usize, vertices: &[usize]) -> Vec<OpeningMove> {
        (vertices.windows(2).enumerate())
            .map(|(position, pair)| OpeningMove {
                turn: start_turn + position,
                start: pair[0],
                end: pair[1],
                half: false,
            })
            .collect()
    }

    fn replay(name: &str, fixture: &str) {
        let mut lines = fixture.lines();
        let header: Header = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert!(
            ["L", "O"].contains(&header.evidence.as_str()),
            "{name} needs an evidence level"
        );
        let moves: Vec<OpeningMove> = (header.plan.iter())
            .flat_map(|path| path_moves(path.start_turn, &path.vertices))
            .collect();
        let mut execution = Execution::new(&moves);
        for (number, line) in lines.enumerate() {
            let observation: Observation = serde_json::from_str(line).unwrap();
            let progress = Progress {
                turn: observation.turn,
                attack_index: observation.attack_index,
                tile: |tile| Tile {
                    owned: observation.owned.contains_key(&tile),
                    army: observation.owned.get(&tile).copied().unwrap_or(0),
                },
            };
            assert_eq!(
                execution.observe(&progress),
                expected_step(&observation.expect),
                "{name}, observation {number}"
            );
        }
    }

    macro_rules! fixture_tests {
        ($($name:ident,)*) => {
            $(#[test]
            fn $name() {
                replay(
                    stringify!($name),
                    include_str!(concat!("fixtures/", stringify!($name), ".jsonl")),
                );
            })*
        };
    }

    fixture_tests! {
        attack_order_and_index_progression,
        live_moves_prove_in_the_next_update,
        heartbeat_same_turn_updates,
        missing_and_repeated_indices,
        unexplained_index_stops_the_plan,
        discarded_move_advances_the_index,
        discarded_move_onto_owned_land_is_not_proved,
        cleared_move_stalls_the_index,
        last_move_unobserved_never_completes,
        missed_tick_is_survivable,
        revisit_of_owned_tile,
        late_departure_waits_for_armies,
        path_short_of_armies_stops_the_plan,
        path_tail_over_owned_land_is_skipped,
        lost_source_stops_the_plan,
    }

    #[test]
    fn planned_turn_follows_the_schedule_through_each_path() {
        let moves = [path_moves(4, &[0, 1, 2]), path_moves(8, &[0, 3])].concat();
        let mut execution = Execution::new(&moves);
        let planned: Vec<i64> = execution.moves.iter().map(|m| m.planned_turn).collect();
        assert_eq!(planned, [4, 5, 8]);
        assert_eq!(execution.planned_turn(), Some(4));
        execution.next_move = 3;
        assert_eq!(execution.planned_turn(), None);
    }

    #[test]
    fn a_plan_without_moves_is_complete() {
        let step = Execution::new(&[]).observe(&Progress {
            turn: 0,
            attack_index: None,
            tile: |_| Tile {
                owned: false,
                army: 0,
            },
        });
        assert_eq!(step, Step::Complete);
    }
}
