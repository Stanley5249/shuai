//! Decides attacks from server observations, without any I/O.
//!
//! The rules and their evidence are in `docs/protocol/attack-queue.md`.

use std::collections::{HashMap, VecDeque};

use shuai_sim::opening::{OpeningMove, ROUND};

/// How many moves may wait on the server: one for the next tick, and one behind it, which
/// still runs in time if the next update is late.
const MOST_IN_FLIGHT: usize = 2;
/// How many ticks the index may stay behind the oldest move in flight. A connection that
/// recovers delivers old updates in one burst, so a few ticks prove nothing.
const STALL_TICKS: i64 = 20;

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
    /// The armies for a capture are missing, and only a general generates more before the
    /// opening ends.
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
    /// How many waves had left the general when these armies did.
    wave: usize,
}

/// A submitted move that no update has proved yet.
#[derive(Debug)]
struct InFlight {
    /// Its position in the plan.
    position: usize,
    /// The army of its destination in the latest update.
    destination_army: i64,
}

/// Tracks one match's plan, with at most [`MOST_IN_FLIGHT`] moves in flight.
#[derive(Debug)]
pub(super) struct Execution {
    moves: Vec<PlannedMove>,
    /// The first move that was neither submitted nor skipped.
    next_move: usize,
    /// The submitted moves, oldest first.
    in_flight: VecDeque<InFlight>,
    /// The index of the latest submitted move.
    submitted_index: i64,
    /// The turn since when the server could have run the oldest move in flight.
    waiting_since: i64,
    last_turn: i64,
}

impl Execution {
    /// Tells which wave from the general makes each move, and holds each wave until its
    /// turn. A wave may leave while the one before it still goes on.
    #[must_use]
    pub(super) fn new(moves: &[OpeningMove]) -> Self {
        let mut latest_wave = 0;
        let mut earliest_turn = 0;
        let mut waves = HashMap::new();
        let moves: Vec<PlannedMove> = (moves.iter())
            .map(|planned| {
                let planned_turn = i64::try_from(planned.turn).expect("a round is short");
                let starts_wave = planned.start == moves[0].start;
                if starts_wave {
                    latest_wave += 1;
                    earliest_turn = planned_turn;
                    waves.insert(planned.start, latest_wave);
                }
                let wave = waves.get(&planned.start).copied().unwrap_or(latest_wave);
                // Where armies meet, they belong to the later wave.
                let end = waves.entry(planned.end).or_insert(wave);
                *end = wave.max(*end);
                PlannedMove {
                    from: planned.start,
                    to: planned.end,
                    half: planned.half,
                    earliest_turn,
                    planned_turn,
                    starts_wave,
                    wave,
                }
            })
            .collect();
        Self {
            moves,
            next_move: 0,
            in_flight: VecDeque::new(),
            submitted_index: 0,
            waiting_since: 0,
            last_turn: 0,
        }
    }

    /// Names the oldest move in flight, or the next one, for a report of what went wrong.
    #[must_use]
    pub(super) fn current_move(&self) -> String {
        let position = (self.in_flight.front()).map_or(self.next_move, |oldest| oldest.position);
        let number = position + 1;
        let total = self.moves.len();
        match self.moves.get(position) {
            Some(planned) => format!(
                "move {number} of {total}, from {} to {}",
                planned.from, planned.to
            ),
            None => format!("the end of {total} moves"),
        }
    }

    /// Settles the moves in flight that an update shows as run. Every update has to come
    /// here once, in order. Repeated turns are safe, so heartbeats need no filtering.
    ///
    /// Returns how many ticks after its planned turn the latest of them ran, if any did.
    ///
    /// # Errors
    /// Returns why the plan cannot go on.
    pub(super) fn observe(
        &mut self,
        progress: &Progress<impl Fn(usize) -> Tile>,
    ) -> Result<Option<i64>, Deviation> {
        let index = progress.attack_index.unwrap_or(-1);
        if index > self.submitted_index {
            return Err(Deviation::UnexplainedIndex);
        }
        let ticks = progress.turn - self.last_turn;
        self.last_turn = progress.turn;
        let taken = (self.in_flight.iter())
            .take_while(|sent| attack_index(sent.position) <= index)
            .count();
        // One valid move runs per tick, so the server discarded a move if it took more.
        if i64::try_from(taken).expect("few moves are in flight") > ticks.max(1) {
            return Err(Deviation::MoveFailed);
        }
        let mut ticks_late = None;
        for left in (0..taken).rev() {
            let sent = &self.in_flight[0];
            let planned = &self.moves[sent.position];
            let destination = (progress.tile)(planned.to);
            // A later move may have taken the armies away again.
            let has_grown = left > 0 || destination.army > sent.destination_army;
            if !destination.owned || !has_grown {
                return Err(Deviation::MoveFailed);
            }
            ticks_late = Some(progress.turn - 1 - planned.planned_turn);
            self.waiting_since = progress.turn;
            self.in_flight.pop_front();
        }
        if !self.in_flight.is_empty() && progress.turn - self.waiting_since > STALL_TICKS {
            return Err(Deviation::IndexStalled);
        }
        for sent in &mut self.in_flight {
            sent.destination_army = (progress.tile)(self.moves[sent.position].to).army;
        }
        Ok(ticks_late)
    }

    /// Decides what to do after the update that [`Self::observe`] saw last. After an
    /// attack, it can be asked again for another one.
    pub(super) fn next_step(&mut self, progress: &Progress<impl Fn(usize) -> Tile>) -> Step {
        let ahead = self.in_flight.back().map(|sent| &self.moves[sent.position]);
        let is_ahead_valid = ahead.is_none_or(|ahead| {
            let source = (progress.tile)(ahead.from);
            source.owned && source.army > 1
        });
        if self.in_flight.len() == MOST_IN_FLIGHT || !is_ahead_valid {
            return Step::Wait(WaitReason::IndexAdvance);
        }
        // The next move cannot run before the one in flight, so it is judged by what that
        // one leaves behind.
        let turn = progress.turn + i64::from(ahead.is_some());
        let tile = |tile: usize| match ahead {
            Some(ahead) => self.predict(progress, ahead, tile),
            None => (progress.tile)(tile),
        };
        let mut next_move = self.next_move;
        let step = loop {
            let Some(planned) = self.moves.get(next_move) else {
                break Step::Complete;
            };
            if turn < planned.earliest_turn {
                break Step::Wait(WaitReason::Schedule);
            }
            let source = tile(planned.from);
            if !source.owned {
                break Step::Deviated(Deviation::SourceLost);
            }
            if planned.starts_wave {
                // A late departure leaves fewer armies for the next wave, so a wave
                // waits for its general. The plan's own schedule never waits here.
                if source.army < armies_for(&self.moves[next_move..], tile) {
                    break Step::Wait(WaitReason::Armies);
                }
            } else if source.army < 2 {
                if !tile(planned.to).owned {
                    break Step::Deviated(Deviation::TooFewArmies);
                }
                // The move cannot run, and it would only cross owned land.
                next_move += 1;
                continue;
            }
            // If the move in flight runs late, it takes along what this one would move.
            if ahead.is_some_and(|ahead| ahead.from == planned.from) {
                break Step::Wait(WaitReason::IndexAdvance);
            }
            break Step::Attack(PlannedAttack {
                from: planned.from,
                to: planned.to,
                half: planned.half,
                attack_index: i32::try_from(next_move + 1).expect("move count fits i32"),
            });
        };
        match step {
            Step::Attack(attack) => {
                if self.in_flight.is_empty() {
                    self.waiting_since = progress.turn;
                }
                self.submitted_index = i64::from(attack.attack_index);
                self.in_flight.push_back(InFlight {
                    position: next_move,
                    destination_army: (progress.tile)(attack.to).army,
                });
                self.next_move = next_move + 1;
            }
            // Only an update can end the plan, so wait for the one after the move in flight.
            Step::Complete | Step::Deviated(_) if !self.in_flight.is_empty() => {
                return Step::Wait(WaitReason::IndexAdvance);
            }
            _ => {}
        }
        step
    }

    /// Returns what a tile holds after the next tick, if that runs the move `ahead`.
    fn predict(
        &self,
        progress: &Progress<impl Fn(usize) -> Tile>,
        ahead: &PlannedMove,
        tile: usize,
    ) -> Tile {
        let moved = moved((progress.tile)(ahead.from).army, ahead.half);
        let Tile {
            mut owned,
            mut army,
        } = (progress.tile)(tile);
        if tile == ahead.from {
            army -= moved;
        } else if tile == ahead.to && owned {
            army += moved;
        } else if tile == ahead.to {
            owned = moved > army;
            army = (moved - army).abs();
        }
        if tile == self.moves[0].from && (progress.turn + 1) % 2 == 0 {
            army += 1;
        }
        Tile { owned, army }
    }
}

/// Returns the index of the move at `position` of a plan. Indices start at 1.
fn attack_index(position: usize) -> i64 {
    i64::try_from(position + 1).expect("move count fits i64")
}

/// Returns how many armies leave a tile. One always stays.
fn moved(army: i64, half: bool) -> i64 {
    if half { army / 2 } else { (army - 1).max(0) }
}

/// Returns the fewest armies on the general with which the wave of the first move captures
/// all of its tiles.
///
/// More armies never hurt, because every stack of the wave is then at least as large.
fn armies_for(plan: &[PlannedMove], tile: impl Fn(usize) -> Tile) -> i64 {
    let first = &plan[0];
    let is_enough = |&armies: &i64| {
        let mut stacks = HashMap::from([(first.from, armies)]);
        let mut without_later = plan.iter().filter(|planned| planned.wave <= first.wave);
        without_later.all(|planned| {
            let army = |at| {
                stacks.get(&at).copied().unwrap_or_else(|| {
                    let Tile { owned, army } = tile(at);
                    if owned { army } else { 0 }
                })
            };
            let (start, end) = (army(planned.from), army(planned.to));
            let moved = moved(start, planned.half);
            stacks.insert(planned.from, start - moved);
            stacks.insert(planned.to, end + moved);
            // A move over owned land may fail, because nothing depends on it. No army here
            // helps a wave that left before.
            moved > 0 || end > 0 || planned.wave < first.wave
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

    fn expected_steps(expect: &Value) -> Vec<Step> {
        match expect {
            Value::Array(attacks) if attacks[0].is_array() => {
                attacks.iter().map(expected_step).collect()
            }
            expect => vec![expected_step(expect)],
        }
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

    /// Returns every attack that an update leads to, or what the plan does without one.
    fn steps(execution: &mut Execution, progress: &Progress<impl Fn(usize) -> Tile>) -> Vec<Step> {
        if let Err(deviation) = execution.observe(progress) {
            return vec![Step::Deviated(deviation)];
        }
        let mut steps = vec![execution.next_step(progress)];
        while let Some(Step::Attack(_)) = steps.last() {
            steps.push(execution.next_step(progress));
        }
        if steps.len() > 1 {
            steps.pop();
        }
        steps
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
                steps(&mut execution, &progress),
                expected_steps(&observation.expect),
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
        next_move_after_a_failure_runs_early,
        one_update_shows_two_ticks,
        revisit_of_owned_tile,
        late_departure_waits_for_armies,
        wave_that_goes_on_after_the_next_leaves,
        path_short_of_armies_stops_the_plan,
        path_tail_over_owned_land_is_skipped,
        lost_source_stops_the_plan,
    }

    #[test]
    fn planned_turn_follows_the_schedule_through_each_path() {
        let moves = [path_moves(4, &[0, 1, 2]), path_moves(8, &[0, 3])].concat();
        let execution = Execution::new(&moves);
        let planned: Vec<i64> = execution.moves.iter().map(|m| m.planned_turn).collect();
        assert_eq!(planned, [4, 5, 8]);
    }

    /// Returns an update of a map whose own tiles are `owned`, with their armies.
    fn update(turn: i64, index: i64, owned: &[(usize, i64)]) -> Progress<impl Fn(usize) -> Tile> {
        Progress {
            turn,
            attack_index: Some(index),
            tile: |tile| {
                let army = owned.iter().find(|(at, _)| *at == tile);
                Tile {
                    owned: army.is_some(),
                    army: army.map_or(0, |(_, army)| *army),
                }
            },
        }
    }

    #[test]
    fn at_most_two_moves_wait_on_the_server() {
        let moves = [[0, 1], [2, 3], [4, 5]].map(|path| path_moves(1, &path));
        let mut execution = Execution::new(&moves.concat());
        let attacks = steps(&mut execution, &update(1, 0, &[(0, 3), (2, 3), (4, 3)]));
        assert_eq!(attacks.len(), 2);
        assert_eq!(execution.current_move(), "move 1 of 3, from 0 to 1");
    }

    #[test]
    fn a_move_that_missed_ticks_is_reported_late() {
        let mut execution = Execution::new(&path_moves(1, &[0, 1]));
        steps(&mut execution, &update(1, 0, &[(0, 3)]));
        assert_eq!(execution.observe(&update(2, 0, &[(0, 3)])), Ok(None));
        let ran = update(4, 1, &[(0, 1), (1, 2)]);
        assert_eq!(execution.observe(&ran), Ok(Some(2)));
    }

    /// Land that was owned before does not tell whether a move ran, but the turns do.
    #[test]
    fn two_moves_need_two_ticks() {
        for (turn, owned, expected) in [
            (3, [(0, 2), (1, 1), (2, 3)], Ok(Some(0))),
            (2, [(0, 3), (1, 1), (2, 1)], Err(Deviation::MoveFailed)),
        ] {
            let mut execution = Execution::new(&path_moves(1, &[0, 1, 2]));
            let sent = steps(&mut execution, &update(1, 0, &[(0, 3), (1, 2)]));
            assert_eq!(sent.len(), 2);
            assert_eq!(execution.observe(&update(turn, 2, &owned)), expected);
        }
    }

    #[test]
    fn an_index_before_any_attack_is_unexplained() {
        let observed = Execution::new(&path_moves(1, &[0, 1])).observe(&update(1, 1, &[(0, 3)]));
        assert_eq!(observed, Err(Deviation::UnexplainedIndex));
    }

    #[test]
    fn armies_that_came_back_leave_as_a_new_wave() {
        let execution = Execution::new(&path_moves(1, &[0, 1, 0, 2]));
        let waves: Vec<usize> = execution.moves.iter().map(|planned| planned.wave).collect();
        assert_eq!(waves, [1, 1, 2]);
    }

    #[test]
    fn a_wave_waits_for_what_each_of_its_stacks_needs() {
        assert_eq!(
            [moved(6, true), moved(6, false), moved(0, false)],
            [3, 5, 0]
        );
        let armies = |moves: &[OpeningMove], foreign| {
            armies_for(&Execution::new(moves).moves, |tile| Tile {
                owned: tile == 0,
                army: if tile == 1 { foreign } else { 1 },
            })
        };
        let mut moves = path_moves(1, &[0, 1, 2]);
        assert_eq!(armies(&moves, 0), 3);
        // Armies on a tile of someone else do not join the wave.
        assert_eq!(armies(&moves, 5), 3);
        // Half of the stack goes to one side, and the other half has to move too.
        moves[1].half = true;
        moves.extend(path_moves(3, &[1, 3]));
        assert_eq!(armies(&moves, 0), 4);
        // The wave before has too few armies for its last move, and no army here helps it.
        let paths = [
            path_moves(1, &[0, 4, 5]),
            path_moves(3, &[0, 6]),
            path_moves(4, &[5, 7]),
        ];
        let moves = Execution::new(&paths.concat()).moves;
        let left = |tile| Tile {
            owned: tile != 6 && tile != 7,
            army: i64::from(tile != 6 && tile != 7),
        };
        assert_eq!(armies_for(&moves[2..], left), 2);
    }

    #[test]
    fn a_plan_without_moves_is_complete() {
        let step = Execution::new(&[]).next_step(&Progress {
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
