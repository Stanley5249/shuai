//! Plays the games of a round, while the card answers for them.

use std::error::Error;
use std::time::{Duration, Instant};

use fastrand::Rng;
use shuai_net::{Answer, HORIZONS, PASS, RESOURCES, resources};
use shuai_search::{Team, mean_output, sigmoid, tick_with_moves};
use shuai_sim::prelude::{Attack, Game};

use super::batches::Coverage;
use super::decision::{Decision, Source};
use super::grade::log_softmax_into;
use super::settings::Settings;
use super::starts::{StartSource, TableOrigin};
use crate::bf16::Bf16;
use crate::curriculum::Tier;
use crate::device::{BOARD_OUTPUTS, BOARDS, CHIPS, HALF, HALVES, Stream};
use crate::loss::Economy;
use crate::positions::Holdings;
use crate::recording::{GameLog, GameRecord};
use crate::seat::Labels;
use crate::sparse::{Place, Sheet};
use crate::starts::Start;

const HALF_TABLES: usize = HALF / 2;
/// Turns at which a round reports the policy's land.
pub(super) const GROWTH: [u32; 3] = [100, 150, 200];
const _: () = assert!(PASS <= u16::MAX as usize);

pub(super) struct Table {
    pub(super) origin: TableOrigin,
    pub(super) now: Start,
    pub(super) moves: [Vec<Option<Attack>>; 2],
    pub(super) rng: Rng,
    pub(super) potential: f32,
    /// Land of both seats at the turns of [`GROWTH`], and how many seats that sums.
    pub(super) growth: [[f32; 2]; GROWTH.len()],
    /// Whether the rival answers for the last seat at this table, and whether it plays this game.
    pub(super) has_rival: bool,
    pub(super) meets_rival: bool,
}

impl Table {
    pub(super) fn new(
        starts: &StartSource,
        settings: Settings,
        has_rival: bool,
        mut rng: Rng,
    ) -> Self {
        let (now, origin) = starts.next(&mut rng);
        let meets_rival = has_rival && rng.f32() < settings.league;
        Self {
            origin,
            has_rival,
            meets_rival,
            potential: now.potential(),
            growth: Default::default(),
            moves: [Vec::new(), Vec::new()],
            now,
            rng,
        }
    }

    /// Writes what both seats see before their next moves. `table` counts within the half.
    fn show(&self, table: usize, sheet: &Sheet<'_>) -> [Place; 2] {
        [0, 1].map(|seat| sheet.add(2 * table + seat, &self.now.seats[seat].observer))
    }

    fn restart(&mut self, starts: &StartSource, settings: Settings) {
        let (now, origin) = starts.next(&mut self.rng);
        self.origin = origin;
        self.now = now;
        self.moves[0].clear();
        self.moves[1].clear();
        self.potential = self.now.potential();
        self.growth = Default::default();
        self.meets_rival = self.has_rival && self.rng.f32() < settings.league;
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Tally {
    pub(super) decided: usize,
    pub(super) open: usize,
    pub(super) ticks: u64,
}

#[derive(Default)]
pub(super) struct Rollout {
    pub(super) growth: [[f32; 2]; GROWTH.len()],
    pub(super) tally: [Tally; 3],
    /// Games against earlier snapshots, and how many of them the policy won.
    pub(super) league: [usize; 2],
    pub(super) games: Vec<GameRecord>,
    pub(super) recording: bool,
    pub(super) timing: Option<PlayTiming>,
}

#[derive(Default)]
pub(super) struct PlayTiming {
    pub(super) answer: Duration,
    pub(super) simulate: Duration,
}

impl Rollout {
    fn finish(&mut self, finish: Finish) {
        if let Some(game) = finish.record {
            self.games.push(*game);
        }
        for (sum, add) in self.growth.iter_mut().zip(finish.growth) {
            sum[0] += add[0];
            sum[1] += add[1];
        }
        if let Some(is_won) = finish.beat_past {
            self.league[0] += 1;
            self.league[1] += usize::from(is_won);
        }
        let one = &mut self.tally[finish.tier as usize];
        if finish.is_decided {
            one.decided += 1;
            one.ticks += u64::from(finish.ticks);
        } else {
            one.open += 1;
        }
    }
}

pub(super) struct Finish {
    growth: [[f32; 2]; GROWTH.len()],
    /// Whether the policy beat an earlier snapshot, if it played one.
    beat_past: Option<bool>,
    record: Option<Box<GameRecord>>,
    tier: Tier,
    is_decided: bool,
    ticks: u32,
}

/// Takes one item of each chip in turn. The first half of the items belongs to the first chip.
pub(super) fn alternate<T>(mut items: Vec<T>) -> impl Iterator<Item = T> {
    let second = items.split_off(items.len().div_ceil(CHIPS));
    items.into_iter().zip(second).flat_map(|(a, b)| [a, b])
}

/// Undoes [`alternate`].
pub(super) fn restore<T>(items: Vec<T>) -> Vec<T> {
    let mut second = Vec::with_capacity(items.len() / CHIPS);
    let mut first = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        if index % CHIPS == 0 {
            first.push(item);
        } else {
            second.push(item);
        }
    }
    first.append(&mut second);
    first
}

pub(super) type Played = (
    Vec<Vec<Decision>>,
    Vec<([f32; 2], [f32; RESOURCES], Economy)>,
);

/// Plays `ticks` ticks of all games.
///
/// Returns the decisions of each tick, and the critic's estimates + resources for the positions
/// after them. While the card answers one half of the games, the host moves the other half.
pub(super) fn play(
    stream: &mut Stream,
    team: &mut Team,
    tables: &mut [Table],
    starts: &StartSource,
    settings: Settings,
    ticks: usize,
    rollout: &mut Rollout,
) -> Result<Played, Box<dyn Error>> {
    let slot = |tick: usize| {
        // The ticks before the first round only need a place to run from.
        if tick == ticks {
            settings.ticks
        } else {
            tick % settings.ticks
        }
    };
    for (half, tables) in tables
        .as_chunks_mut::<HALF_TABLES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (_, sheet) = stream.turn(half);
        let places = team.map(tables.iter_mut().enumerate(), |(index, table)| {
            table.show(index, &sheet)
        });
        stream.play(slot(0), half, places.as_flattened())?;
    }
    let mut rounds = Vec::with_capacity(ticks);
    for tick in 0..ticks {
        let mut decisions = Vec::with_capacity(BOARDS);
        let (halves, _) = tables.as_chunks_mut::<HALF_TABLES>();
        for (half, tables) in halves.iter_mut().enumerate() {
            let start = Instant::now();
            stream.wait()?;
            if settings.league > 0.0 {
                // Every second table has a seat for the rival.
                let seats = tables.iter().skip(1).step_by(2);
                stream.take_rival(half, seats.map(|table| table.meets_rival));
            }
            let answered = Instant::now();
            let (outputs, sheet) = stream.turn_to(slot(tick + 1), half);
            let outputs = outputs.as_chunks::<{ 2 * BOARD_OUTPUTS }>().0;
            let games = tables.iter_mut().zip(outputs).enumerate().collect();
            let played = team.map(alternate(games), |(index, (table, outputs))| {
                let (pair, finish) =
                    play_table(table, outputs, starts, settings, rollout.recording);
                (pair, finish, table.show(index, &sheet))
            });
            let played = restore(played);
            let places: Vec<[Place; 2]> = played.iter().map(|&(_, _, places)| places).collect();
            stream.play(slot(tick + 1), half, places.as_flattened())?;
            for (pair, finish, _) in played {
                decisions.extend(pair);
                if let Some(finish) = finish {
                    rollout.finish(finish);
                }
            }
            if let Some(timing) = &mut rollout.timing {
                timing.answer += answered - start;
                timing.simulate += answered.elapsed();
            }
        }
        rounds.push(decisions);
    }
    let mut last = Vec::with_capacity(BOARDS);
    for half in 0..HALVES {
        stream.wait()?;
        let tables = &tables[half * HALF_TABLES..][..HALF_TABLES];
        let present = tables.iter().flat_map(|table| {
            let (lands, armies) = count_resources(&table.now.game);
            [0, 1].map(|player| {
                resources(
                    [lands[player], lands[1 - player]],
                    [armies[player], armies[1 - player]],
                )
            })
        });
        last.extend(
            stream
                .turn(half)
                .0
                .as_chunks::<BOARD_OUTPUTS>()
                .0
                .iter()
                .zip(present)
                .map(|(outputs, economy)| {
                    (
                        [
                            mean_output(outputs, Answer::value_outputs()),
                            2.0 * sigmoid(mean_output(outputs, Answer::win_outputs())) - 1.0,
                        ],
                        economy,
                        read_economy(outputs, &economy),
                    )
                }),
        );
    }
    Ok((rounds, last))
}

#[expect(clippy::too_many_lines, reason = "one tick reads best in order")]
pub(super) fn play_table(
    table: &mut Table,
    outputs: &[Bf16],
    starts: &StartSource,
    settings: Settings,
    recording: bool,
) -> ([Decision; 2], Option<Finish>) {
    let now = &mut table.now;
    if recording && now.log.is_none() {
        now.log = Some(GameLog::new(
            now.tier,
            now.seed,
            now.position,
            now.game.turn(),
        ));
    }
    let mut chosen = [None; 2];
    let (lands, armies) = count_resources(&now.game);
    let holdings = Holdings::of(&now.game);
    let mut decisions = [0, 1].map(|player| {
        let seat = &now.seats[player];
        let outputs = &outputs[player * BOARD_OUTPUTS..][..BOARD_OUTPUTS];
        let actions = seat.actions();
        let (chances, log_probs) = action_distribution(outputs, &actions, settings.sharpness);
        let mut rest = table.rng.f32();
        let choice = chances
            .iter()
            .position(|&chance| {
                rest -= chance;
                rest < 0.0
            })
            .unwrap_or(actions.len() - 1);
        chosen[player] = seat.observer.frame().attack(actions[choice].into());
        let source = if table.meets_rival && player == 1 {
            Source::Rival
        } else {
            Source::Policy
        };
        if let Some(log) = &mut now.log {
            log.choose(now.game.turn(), player, chosen[player], actions.len());
        }
        let economy = resources(
            [lands[player], lands[1 - player]],
            [armies[player], armies[1 - player]],
        );
        let old_log_prob = log_probs[choice];
        Decision {
            chances,
            old_log_prob,
            choice,
            truth: seat.truth(&now.game, now.homes[1 - player]),
            turn: now.game.turn(),
            own_action: PASS,
            other_action: None,
            board: if settings.dreams > 0 {
                seat.board(&now.game)
            } else {
                Vec::new()
            },
            economy,
            expected: read_economy(outputs, &economy),
            economy_target: Economy::default(),
            value: mean_output(outputs, Answer::value_outputs()),
            win: 2.0 * sigmoid(mean_output(outputs, Answer::win_outputs())) - 1.0,
            rewards: [0.0; 2],
            is_terminated: false,
            is_truncated: false,
            source,
            situation: Coverage::code(now.position.is_some(), holdings.state(player)),
            advantage: 0.0,
            value_target: 0.0,
            win_target: 0.0,
            actions,
        }
    });
    for (player, decision) in decisions.iter_mut().enumerate() {
        let frame = now.seats[player].observer.frame();
        let code = |attack: Option<Attack>| attack.map_or(Some(PASS), |one| frame.action(one));
        decision.own_action = code(chosen[player]).unwrap_or(PASS);
        decision.other_action = code(chosen[1 - player]);
        table.moves[player].push(chosen[player]);
    }
    let executed = tick_with_moves(&mut now.game, chosen);
    for (seat, attack) in now.seats.iter_mut().zip(executed) {
        seat.observer.moved(attack);
    }
    let winner = now.game.winning_team().map(|team| usize::from(team - 1));
    let ticks = now.game.turn();
    let is_terminated = winner.is_some();
    let is_truncated = !is_terminated && ticks >= now.limit;
    let is_last = is_terminated || is_truncated;
    if let Some(place) = GROWTH.iter().position(|&turn| turn == ticks) {
        let (lands, _) = count_resources(&now.game);
        table.growth[place] = [(lands[0] + lands[1]) as f32, 2.0];
    }
    let result = match winner {
        Some(0) => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    let collapse_potential = is_terminated || (is_truncated && settings.truncate_as_terminal);
    let potential = if collapse_potential {
        0.0
    } else {
        now.potential()
    };
    let shaped = result + settings.shape(table.potential, potential);
    table.potential = potential;
    for (decision, sign) in decisions.iter_mut().zip([1.0, -1.0]) {
        decision.rewards = [sign * shaped, sign * result];
        decision.is_terminated = is_terminated;
        decision.is_truncated = is_truncated;
    }
    if is_terminated {
        // The winner takes everything, which is where the economy ends.
        let (lands, armies) = count_resources(&now.game);
        for (player, decision) in decisions.iter_mut().enumerate() {
            let (all_land, all_army) = (lands[0] + lands[1], armies[0] + armies[1]);
            let (land, army) = match winner {
                Some(one) if one == player => ([all_land, 0], [all_army, 0]),
                _ => ([0, all_land], [0, all_army]),
            };
            decision.economy_target = [resources(land, army); HORIZONS.len()];
        }
    } else if is_truncated {
        for decision in &mut decisions {
            decision.economy_target = decision.expected;
        }
    }
    let finish = is_last.then(|| Finish {
        growth: table.growth,
        beat_past: table.meets_rival.then_some(winner == Some(0)),
        record: now
            .log
            .take()
            .map(|log| Box::new(log.finish(&now.setup, &now.game, &now.seats))),
        tier: now.tier,
        is_decided: is_terminated,
        ticks,
    });
    if is_last {
        table.restart(starts, settings);
    } else {
        for seat in &mut now.seats {
            seat.update(&now.game);
        }
    }
    (decisions, finish)
}

/// Computes exact `(probs, log_probs)` for `actions` from BF16 outputs.
pub(super) fn action_distribution(
    outputs: &[Bf16],
    actions: &[u16],
    sharpness: f32,
) -> (Vec<f32>, Vec<f32>) {
    let scaled: Vec<f32> = actions
        .iter()
        .map(|&action| {
            let raw = if usize::from(action) == PASS {
                mean_output(outputs, Answer::pass_outputs())
            } else {
                f32::from(outputs[Answer::action_output(action.into())])
            };
            raw * sharpness
        })
        .collect();
    let (mut probs, mut logs) = (
        Vec::with_capacity(actions.len()),
        Vec::with_capacity(actions.len()),
    );
    log_softmax_into(&scaled, &mut probs, &mut logs);
    (probs, logs)
}

/// Returns the land and army of both players.
fn count_resources(game: &Game) -> ([u32; 2], [i64; 2]) {
    let (mut lands, mut armies) = ([0; 2], [0; 2]);
    for score in game.scores() {
        lands[score.player] = score.land;
        armies[score.player] = score.army;
    }
    (lands, armies)
}

/// Returns the economy that the network expects, given the present one.
pub(super) fn read_economy(outputs: &[Bf16], now: &[f32; RESOURCES]) -> Economy {
    std::array::from_fn(|horizon| {
        std::array::from_fn(|resource| {
            let sum: f32 = Answer::economy_outputs(horizon, resource)
                .map(|output| f32::from(outputs[output]))
                .sum();
            now[resource] + sum * Answer::ECONOMY_SHARE
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use shuai_search::softmax;

    #[test]
    fn sparse_reads_match_a_full_answer() {
        let mut rng = Rng::with_seed(47);
        let outputs: Vec<Bf16> = (0..BOARD_OUTPUTS)
            .map(|_| Bf16::from(rng.f32() - 0.5))
            .collect();
        let numbers: Vec<f32> = outputs.iter().copied().map(f32::from).collect();
        let answer = Answer::new(&numbers);
        let actions: Vec<u16> = (0..=u16::try_from(PASS).unwrap()).collect();
        let settings = Settings::default();
        let sharp: Vec<f32> = (actions.iter())
            .map(|&action| answer.action(action.into()) * settings.sharpness)
            .collect();
        let (probs, logs) = action_distribution(&outputs, &actions, settings.sharpness);
        let expected = softmax(&sharp);
        assert_eq!(probs.len(), expected.len());
        for ((&p, &lp), &exp_p) in probs.iter().zip(&logs).zip(&expected) {
            assert!((p - exp_p).abs() < 1e-6, "p={p} exp={exp_p}");
            assert!((lp.exp() - p).abs() < 1e-7, "lp={lp} p={p}");
        }
        assert_eq!(
            mean_output(&outputs, Answer::value_outputs()).to_bits(),
            answer.value().to_bits()
        );
        assert_eq!(
            mean_output(&outputs, Answer::win_outputs()).to_bits(),
            answer.win().to_bits()
        );
    }
}
