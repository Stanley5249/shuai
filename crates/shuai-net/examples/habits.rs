//! Counts the habits of the players in recorded games: waiting, going back, loops and how much
//! of the army one tile holds.
//!
//! ```text
//! habits <name of a player> <folder of replays>...
//! ```
//!
//! Prints one CSV row for each folder, phase and side. `us` is the player with that name, or the
//! first executable of a duel.

#![expect(clippy::cast_precision_loss, reason = "counts fit f64")]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use shuai_sim::prelude::*;

/// Ticks that a loop may take, and the ticks where phases start.
const LOOP: usize = 8;
const PHASES: [(u32, &str); 4] = [
    (0, "opening"),
    (50, "early"),
    (150, "middle"),
    (300, "late"),
];

#[derive(Default, Clone, Copy)]
struct Habits {
    ticks: f64,
    waits: f64,
    /// Waits although some tile could have moved onto land that is not its own.
    idle: f64,
    moves: f64,
    reversals: f64,
    /// Moves onto an own tile that the same player's moves left within the last [`LOOP`] ticks.
    loops: f64,
    captures: f64,
    halves: f64,
    land: f64,
    army: f64,
    largest: f64,
    cities: f64,
}

fn replays(folder: &Path, found: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        if path.is_dir() {
            replays(&path, found)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "gior")
        {
            found.push(path);
        }
    }
    Ok(())
}

/// Returns the seat of the first executable of a duel, whose replays do not name it.
fn seat(replay: &Path) -> Option<usize> {
    let id = replay.file_stem()?.to_str()?;
    let games = fs::read_to_string(replay.with_file_name("games.jsonl")).ok()?;
    let game = games
        .lines()
        .find(|line| line.contains(id) && !line.contains("invalid"))?;
    game.split_once("\"seat\":")?.1[..1].parse().ok()
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [name, folders @ ..] = arguments.as_slice() else {
        return Err("habits <name of a player> <folder of replays>...".into());
    };
    println!(
        "folder,phase,side,games,won,ticks,wait,idle,reversal,loop,capture,half,land,army,largest_share,cities"
    );
    for folder in folders {
        let mut paths = Vec::new();
        replays(Path::new(folder), &mut paths)?;
        let mut sums = [[Habits::default(); 2]; PHASES.len()];
        let (mut games, mut won) = (0, 0);
        for path in paths {
            let replay = Replay::decode(&fs::read(&path)?)?;
            let names = &replay.usernames;
            let named = names.iter().position(|one| one.contains(name.as_str()));
            let Some(us) = named.or_else(|| seat(&path)) else {
                eprintln!("{} has {names:?}", path.display());
                continue;
            };
            games += 1;
            won += usize::from(count(&replay, us, &mut sums));
        }
        for ((_, phase), sides) in PHASES.iter().zip(&sums) {
            for (side, one) in ["us", "them"].iter().zip(sides) {
                let (tick, step) = (one.ticks.max(1.0), one.moves.max(1.0));
                println!(
                    "{folder},{phase},{side},{games},{won},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.1},{:.1},{:.3},{:.2}",
                    one.ticks,
                    one.waits / tick,
                    one.idle / tick,
                    one.reversals / step,
                    one.loops / step,
                    one.captures / step,
                    one.halves / step,
                    one.land / tick,
                    one.army / tick,
                    one.largest / one.army.max(1.0),
                    one.cities / tick,
                );
            }
        }
    }
    Ok(())
}

/// Adds up the habits of `us` and the opponent, and returns whether `us` won.
fn count(replay: &Replay, us: usize, sums: &mut [[Habits; 2]; PHASES.len()]) -> bool {
    let mut playback = replay.play();
    let mut left = [[0_usize; LOOP]; 2].map(|tiles| tiles.map(|_| usize::MAX));
    let mut last: [Option<Move>; 2] = [None, None];
    while !playback.is_finished() {
        let game = playback.game();
        let turn = game.turn();
        let view = game.view(0, true);
        let phase = PHASES
            .iter()
            .rposition(|&(start, _)| start <= turn)
            .unwrap_or(0);
        for side in 0..2 {
            let player = if side == 0 { us } else { 1 - us };
            let own = Terrain::Player(u8::try_from(player).expect("two players"));
            let habits = &mut sums[phase][side];
            habits.ticks += 1.0;
            for tile in 0..view.grid.size() {
                if view.terrain[tile] == own {
                    habits.land += 1.0;
                    habits.army += f64::from(view.armies[tile]);
                    habits.cities += f64::from(u8::from(view.cities.contains(&tile)));
                }
            }
            let largest = (0..view.grid.size())
                .filter(|&tile| view.terrain[tile] == own)
                .map(|tile| view.armies[tile])
                .max();
            habits.largest += f64::from(largest.unwrap_or(0));
            let place = replay.moves.partition_point(|step| step.turn < turn);
            let step = (replay.moves[place..].iter())
                .take_while(|step| step.turn == turn)
                .filter(|step| step.player == player)
                .find(|step| view.terrain[step.start] == own && view.armies[step.start] > 1);
            let Some(step) = step else {
                habits.waits += 1.0;
                let could_grow = (0..view.grid.size()).any(|tile| {
                    view.terrain[tile] == own
                        && view.grid.neighbors(tile).any(|next| {
                            view.terrain[next] == Terrain::Empty
                                && view.armies[tile] > view.armies[next] + 1
                        })
                });
                habits.idle += f64::from(u8::from(could_grow));
                left[side].rotate_right(1);
                left[side][0] = usize::MAX;
                continue;
            };
            habits.moves += 1.0;
            habits.halves += f64::from(u8::from(step.half));
            let is_back = last[side]
                .as_ref()
                .is_some_and(|last| last.start == step.end && last.end == step.start);
            habits.reversals += f64::from(u8::from(is_back));
            let is_own = view.terrain[step.end] == own;
            habits.captures += f64::from(u8::from(!is_own));
            habits.loops += f64::from(u8::from(is_own && left[side].contains(&step.end)));
            left[side].rotate_right(1);
            left[side][0] = step.start;
            last[side] = Some(step.clone());
        }
        playback.tick();
    }
    !playback.game().is_dead(us)
}
