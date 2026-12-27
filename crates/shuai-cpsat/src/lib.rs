//! The rules of the opening planner as a CP-SAT model, to check the planner.
//!
//! Nothing here comes from the planner in `shuai-sim`. The README
//! explains each rule and why it holds for every opening of the real game.

#![cfg(feature = "solver")]

use std::collections::VecDeque;

use cpsat::prelude::*;
use cpsat::proto::{CpSolverStatus, SatParameters};

/// A map with one player who has a general and as many turns as `round`.
#[derive(Debug, Clone, Copy)]
pub struct Board<'a> {
    /// How many tiles a row has.
    pub width: usize,
    /// Whether each tile is free land, row by row.
    pub passable: &'a [bool],
    /// The tile of the general.
    pub general: usize,
    /// How many turns the opening has.
    pub round: usize,
}

/// The armies that leave the general at once in an opening.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Wave {
    /// Every tile the wave enters.
    pub entered: Vec<usize>,
    /// The entered tiles that nobody owned before.
    pub captured: Vec<usize>,
}

/// Tells whether an opening can capture at least as many tiles as `captures`, or returns
/// `None` if that takes more than the `effort`. A unit of effort is about a second.
///
/// The model lets an army divide in any way, so a "yes" can be wrong for the real game.
/// A "no" also holds there.
///
/// # Errors
/// Returns an error if CP-SAT fails.
pub fn can_capture(board: Board, captures: usize, effort: f64) -> cpsat::Result<Option<bool>> {
    let mut rules = Rules::new(board);
    let total: LinearExpr = rules.captures.iter().sum();
    rules.model.add(total.ge(to_i64(captures)));
    // One worker and a limit on work instead of time give the same answer again. Without
    // probing, CP-SAT answers more than twice as many hard questions.
    let parameters = SatParameters::default()
        .with_num_workers(1)
        .with_cp_model_probing_level(0)
        .with_max_deterministic_time(effort);
    rules.solve(&parameters)
}

/// Tells whether the rules allow a plan, whose waves are in the order they leave in.
///
/// Leave out a wave that captures nothing. No plan needs one, so the rules forbid it.
///
/// # Errors
/// Returns an error if CP-SAT fails.
pub fn allows(board: Board, plan: &[Wave]) -> cpsat::Result<bool> {
    let mut rules = Rules::new(board);
    let Some(unused) = rules.waves.len().checked_sub(plan.len()) else {
        return Ok(false);
    };
    let waves = rules.waves.iter().skip(unused).zip(plan);
    for (variables, wave) in waves {
        for (index, tile) in rules.tiles.iter().enumerate() {
            for (variable, tiles) in [
                (variables.entered[index], &wave.entered),
                (variables.captured[index], &wave.captured),
            ] {
                let is_in = i64::from(tiles.contains(tile));
                rules.model.add(LinearExpr::from(variable).eq(is_in));
            }
        }
    }
    let answer = rules.solve(&SatParameters::default().with_num_workers(1))?;
    Ok(answer == Some(true))
}

struct Rules {
    model: CpModel,
    /// Where the tiles of the model are on the map.
    tiles: Vec<usize>,
    waves: Vec<WaveVariables>,
    /// How many tiles each wave captures.
    captures: Vec<IntVar>,
}

struct WaveVariables {
    entered: Vec<BoolVar>,
    captured: Vec<BoolVar>,
}

impl Rules {
    fn new(board: Board) -> Self {
        // The general makes an army in two turns, and the first one has to stay.
        let most = board.round.saturating_sub(1) / 2;
        let distances = distances(board);
        // Every tile on the way has to be captured, so nothing farther is in reach.
        let tiles: Vec<usize> = (0..distances.len())
            .filter(|&tile| distances[tile].is_some_and(|distance| (1..=most).contains(&distance)))
            .collect();
        let mut model = CpModel::new();
        let mut waves: Vec<WaveVariables> = vec![];
        let mut owned: Option<Vec<BoolVar>> = None;
        for _ in 0..most {
            let mut tile_set =
                || -> Vec<BoolVar> { tiles.iter().map(|_| model.new_var(Bool)).collect() };
            let wave = WaveVariables {
                entered: tile_set(),
                captured: tile_set(),
            };
            let now_owned = tile_set();
            for index in 0..tiles.len() {
                let (entered, captured) = (wave.entered[index], wave.captured[index]);
                model.add(Constraint::implication(captured, entered));
                model.add(Constraint::implication(entered, now_owned[index]));
                if let Some(owned) = &owned {
                    model.add(Constraint::implication(owned[index], now_owned[index]));
                    model.add(Constraint::implication(owned[index], !captured));
                    model.add(Constraint::bool_or([
                        !now_owned[index],
                        owned[index],
                        captured,
                    ]));
                } else {
                    model.add(Constraint::implication(now_owned[index], captured));
                }
            }
            add_ways(&mut model, board, &distances, &tiles, &wave, most);
            owned = Some(now_owned);
            waves.push(wave);
        }
        let captures = add_turns(&mut model, &waves, board.round);
        Self {
            model,
            tiles,
            waves,
            captures,
        }
    }

    fn solve(&self, parameters: &SatParameters) -> cpsat::Result<Option<bool>> {
        self.model.validate()?;
        let response = CpSolver::new(parameters).solve(&self.model)?;
        Ok(match response.status() {
            CpSolverStatus::OPTIMAL | CpSolverStatus::FEASIBLE => Some(true),
            CpSolverStatus::INFEASIBLE => Some(false),
            CpSolverStatus::UNKNOWN | CpSolverStatus::MODEL_INVALID => None,
        })
    }
}

/// Requires that a wave comes to each of its tiles from the general, over its other tiles.
fn add_ways(
    model: &mut CpModel,
    board: Board,
    distances: &[Option<usize>],
    tiles: &[usize],
    wave: &WaveVariables,
    most: usize,
) {
    let steps: Vec<IntVar> = (tiles.iter())
        .map(|_| model.new_var(1..=to_i64(most)))
        .collect();
    let mut departures = vec![];
    for (index, &tile) in tiles.iter().enumerate() {
        let entered = wave.entered[index];
        let mut ways = vec![!entered];
        for before in neighbors(board, tile) {
            let way = model.new_var(Bool);
            if before == board.general {
                model.add(steps[index].eq(1).only_enforce_if(way));
                departures.push(way);
            } else if let Ok(before) = tiles.binary_search(&before) {
                model.add(Constraint::implication(way, wave.entered[before]));
                model.add((steps[index] - steps[before]).eq(1).only_enforce_if(way));
            } else {
                continue;
            }
            ways.push(way);
        }
        model.add(Constraint::exactly_one(ways));
        let distance = distances[tile].expect("the tile is in reach");
        model.add(steps[index].ge(to_i64(distance)).only_enforce_if(entered));
        model.add(steps[index].eq(1).only_enforce_if(!entered));
    }
    model.add(Constraint::at_most_one(departures));

    // This follows from the rules above, but CP-SAT needs the hint: a wave that gets to
    // some distance was at every shorter one.
    let mut farther: Option<BoolVar> = None;
    for distance in (1..=most).rev() {
        let there: Vec<BoolVar> = (tiles.iter().zip(&wave.entered))
            .filter(|&(&tile, _)| distances[tile] == Some(distance))
            .map(|(_, &entered)| entered)
            .collect();
        let is_there = model.new_var(Bool);
        for &entered in &there {
            model.add(Constraint::implication(entered, is_there));
        }
        model.add(Constraint::bool_or(there.into_iter().chain([!is_there])));
        if let Some(farther) = farther {
            model.add(Constraint::implication(farther, is_there));
        }
        farther = Some(is_there);
    }
}

/// Requires that the armies and the turns are enough for all waves.
/// Returns how many tiles each wave captures.
fn add_turns(model: &mut CpModel, waves: &[WaveVariables], round: usize) -> Vec<IntVar> {
    let round = to_i64(round);
    let [captured, entered] = [
        |wave: &WaveVariables| -> LinearExpr { wave.captured.iter().sum() },
        |wave: &WaveVariables| -> LinearExpr { wave.entered.iter().sum() },
    ]
    .map(|count| -> Vec<IntVar> {
        (waves.iter())
            .map(|wave| {
                let total = model.new_var(0..=round);
                model.add(count(wave).eq(total));
                total
            })
            .collect()
    });
    let mut was_used = None;
    for wave in 0..waves.len() {
        // A wave leaves on some turn. Before it, the general made an army in two turns for
        // each capture so far. After it, each tile that this or a later wave enters takes
        // a turn.
        let armies: LinearExpr = captured[..=wave].iter().sum();
        let turns: LinearExpr = entered[wave..].iter().sum();
        model.add((2 * armies + turns).le(round));
        // A wave that captures nothing is no use, so those that stay unused come first.
        let is_used = model.new_var(Bool);
        model.add(captured[wave].ge(1).only_enforce_if(is_used));
        model.add(entered[wave].eq(0).only_enforce_if(!is_used));
        if let Some(was_used) = was_used {
            model.add(Constraint::implication(was_used, is_used));
        }
        was_used = Some(is_used);
    }
    captured
}

/// Counts the moves from the general to each tile in reach.
fn distances(board: Board) -> Vec<Option<usize>> {
    let mut distances = vec![None; board.passable.len()];
    distances[board.general] = Some(0);
    let mut queue = VecDeque::from([(board.general, 0)]);
    while let Some((tile, distance)) = queue.pop_front() {
        for next in neighbors(board, tile) {
            if board.passable[next] && distances[next].is_none() {
                distances[next] = Some(distance + 1);
                queue.push_back((next, distance + 1));
            }
        }
    }
    distances
}

fn neighbors(board: Board, tile: usize) -> impl Iterator<Item = usize> {
    let (width, size) = (board.width, board.passable.len());
    let column = tile % width;
    let sides = [
        (tile >= width).then(|| tile - width),
        (tile + width < size).then(|| tile + width),
        (column > 0).then(|| tile - 1),
        (column + 1 < width).then(|| tile + 1),
    ];
    sides.into_iter().flatten()
}

fn to_i64(count: usize) -> i64 {
    i64::try_from(count).expect("a map is small")
}

#[cfg(test)]
mod tests;
