use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use fastrand::Rng;
use rayon::prelude::*;
use shuai_net::{ObservationSchema, PASS, SIDE};
use shuai_sim::prelude::*;

use crate::loss::Truth;
use crate::seat::{Labels, Seat};

/// The turn by which every player who takes part has moved.
const STARTED: u32 = 30;

/// A recorded game for two that ends with a taken general.
pub struct Record {
    replay: Replay,
    winner: usize,
    turns: u32,
}

/// Reads all `.gior` files, and `.jsonl` files with the JSON text of a replay per line.
///
/// Leaves out games that the simulator does not repeat to the end, because the players
/// made moves that would not have been possible.
pub fn read(folder: &Path) -> Result<Vec<Arc<Record>>, Box<dyn Error>> {
    let mut paths: Vec<_> = (fs::read_dir(folder)?)
        .map(|entry| Ok(entry?.path()))
        .collect::<Result<_, std::io::Error>>()?;
    paths.sort();
    let mut replays = Vec::new();
    let (mut files, mut lines) = (0, 0);
    for path in &paths {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("gior") => {
                files += 1;
                // Older rules only differ in the order of moves, and `check` finds the games
                // where that matters.
                if let Ok(text) = Replay::decompress(&fs::read(path)?) {
                    let text = text.replacen("[14,", "[15,", 1);
                    replays.extend(Replay::parse(&text).ok());
                }
            }
            Some("jsonl") => {
                let text = fs::read_to_string(path)?;
                lines += text.lines().count();
                let lines: Vec<&str> = text.lines().collect();
                replays.par_extend(lines.par_iter().filter_map(|line| Replay::parse(line).ok()));
            }
            _ => {}
        }
    }
    let records: Vec<_> = replays
        .into_par_iter()
        .filter_map(check)
        .map(Arc::new)
        .collect();
    println!("{} of {} games can be used", records.len(), files + lines);
    Ok(records)
}

fn check(replay: Replay) -> Option<Record> {
    let grid = replay.setup.grid;
    if replay.setup.generals.len() != 2 || grid.width.max(grid.height) > SIDE {
        return None;
    }
    // Someone who never came would teach the network to wait as well.
    let has_come =
        |player| (replay.moves.iter()).any(|step| step.player == player && step.turn <= STARTED);
    if !has_come(0) || !has_come(1) {
        return None;
    }
    let game = replay.finish();
    let winner = (0..2).find(|&player| game.is_dead(1 - player))?;
    // Surrenders also decide a game, but a game that broke off early teaches nothing.
    let lost = replay.moves.len().saturating_sub(game.moves().len());
    (game.turn() >= 60 && lost * 100 <= replay.moves.len()).then(|| Record {
        turns: game.turn(),
        winner,
        replay,
    })
}

/// A recorded game that a table plays again.
pub struct Script {
    record: Arc<Record>,
    next: usize,
}

impl Script {
    pub fn at(library: &[Arc<Record>], index: usize) -> Self {
        Self {
            record: Arc::clone(&library[index]),
            next: 0,
        }
    }

    pub fn advance_to(&mut self, turn: u32) {
        let moves = &self.record.replay.moves;
        while let Some(step) = moves.get(self.next)
            && step.turn < turn
        {
            self.next += 1;
        }
    }

    pub fn setup(&self) -> &Setup {
        &self.record.replay.setup
    }

    pub fn turns(&self) -> u32 {
        self.record.turns
    }

    pub fn winner(&self) -> usize {
        self.record.winner
    }

    /// Returns what both players do on this turn. A half of two is the same as a full move.
    pub fn moves(&mut self, game: &Game) -> [Option<Attack>; 2] {
        let mut chosen = [None; 2];
        let moves = &self.record.replay.moves;
        while let Some(step) = moves.get(self.next)
            && step.turn <= game.turn()
        {
            if step.turn == game.turn() && step.player < 2 {
                chosen[step.player] = Some(Attack {
                    start: step.start,
                    end: step.end,
                    half: step.half && game.army(step.start) > 2,
                });
            }
            self.next += 1;
        }
        chosen
    }

    /// Whether a wait on this turn is a choice. Later, people also wait to think or give up.
    pub fn waits(game: &Game) -> bool {
        game.turn() <= STARTED
    }
}

/// What a recorded player did in one position.
pub struct Example {
    pub actions: Vec<u16>,
    /// Which of the actions the player took.
    pub choice: usize,
    pub won: bool,
    pub truth: Truth,
}

/// One seat of a recorded game that plays on turn by turn.
pub struct Reader {
    record: Arc<Record>,
    playback: Playback,
    seat: Seat,
    schema: ObservationSchema,
    next_move: usize,
    rng: Rng,
}

impl Reader {
    /// Starts at a random turn of a random game.
    pub fn new(library: &[Arc<Record>], schema: ObservationSchema, mut rng: Rng) -> Self {
        let mut reader = Self::open(library, schema, &mut rng);
        for _ in 0..reader.rng.u32(..reader.record.turns) {
            reader.advance(library);
        }
        reader
    }

    fn open(library: &[Arc<Record>], schema: ObservationSchema, rng: &mut Rng) -> Self {
        let record = Arc::clone(&library[rng.usize(..library.len())]);
        let playback = record.replay.play();
        let seat = Seat::new(playback.game(), rng.usize(..2), rng).with_schema(schema);
        Self {
            record,
            playback,
            seat,
            schema,
            next_move: 0,
            rng: rng.fork(),
        }
    }

    pub fn seat(&self) -> &Seat {
        &self.seat
    }

    /// Returns what the player did on this turn, or `None` if it is no example.
    ///
    /// People stop when they give up or think, so only the first passes are deliberate.
    pub fn example(&mut self) -> Option<Example> {
        let action = match self.attack() {
            Some(attack) => self.seat.observer.frame().action(attack)?,
            None if self.playback.game().turn() <= STARTED => PASS,
            None => return None,
        };
        let actions = self.seat.actions();
        let choice = actions
            .iter()
            .position(|&other| usize::from(other) == action)?;
        let (game, player) = (self.playback.game(), self.seat.player);
        let home = game.view(1 - player, true).generals[1 - player]
            .unwrap_or(self.record.replay.setup.generals[1 - player]);
        Some(Example {
            actions,
            choice,
            won: self.record.winner == player,
            truth: self.seat.truth(game, home),
        })
    }

    /// Returns the player's move on this turn. A half of two is the same as a full move.
    fn attack(&mut self) -> Option<Attack> {
        let game = self.playback.game();
        let moves = &self.record.replay.moves;
        while (moves.get(self.next_move)).is_some_and(|step| step.turn < game.turn()) {
            self.next_move += 1;
        }
        let step = (moves[self.next_move..].iter())
            .take_while(|step| step.turn == game.turn())
            .find(|step| step.player == self.seat.player)?;
        Some(Attack {
            start: step.start,
            end: step.end,
            half: step.half && game.army(step.start) > 2,
        })
    }

    /// Goes on by 1 to `most` turns.
    pub fn skip(&mut self, most: u32, library: &[Arc<Record>]) {
        for _ in 0..self.rng.u32(1..=most) {
            self.advance(library);
        }
    }

    /// Plays one turn, and opens another game at the end of this one.
    fn advance(&mut self, library: &[Arc<Record>]) {
        let before = self.playback.game().moves().len();
        self.playback.tick();
        if self.playback.is_finished() || self.playback.game().winning_team().is_some() {
            let mut rng = self.rng.fork();
            *self = Self::open(library, self.schema, &mut rng);
            return;
        }
        let executed = self.playback.game().moves()[before..]
            .iter()
            .find(|step| step.player == self.seat.player)
            .map(|step| Attack {
                start: step.start,
                end: step.end,
                half: step.half,
            });
        self.seat.observer.moved(executed);
        self.seat.update(self.playback.game());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two players who stand next to each other and take each other's general on turn 20.
    fn swapped() -> Arc<Record> {
        let setup = Setup {
            grid: Grid {
                width: 6,
                height: 1,
            },
            generals: vec![2, 3],
            teams: vec![1, 2],
            mountains: Vec::new(),
            cities: Vec::new(),
            neutrals: Vec::new(),
            speed: 1.0,
        };
        let mut game = Game::new(&setup).unwrap();
        let mut attack = |turn: u32, player, start, end| {
            while game.turn() < turn {
                game.tick();
            }
            let half = false;
            game.push_attack(player, Attack { start, end, half }, i64::from(turn));
        };
        attack(10, 1, 3, 4);
        attack(20, 0, 2, 3);
        attack(20, 1, 3, 2);
        // The reader opens another game after the last move.
        attack(40, 0, 3, 4);
        for _ in 0..4 {
            game.tick();
        }
        let names = vec!["a".to_owned(), "b".to_owned()];
        Arc::new(Record {
            replay: Replay::record("swap".to_owned(), names, setup, &game),
            winner: 0,
            turns: game.turn(),
        })
    }

    #[test]
    fn an_example_after_a_swap_names_the_general_where_it_stands_now() {
        let library = [swapped()];
        let schema = ObservationSchema::SeatTiePriority;
        let mut reader = Reader::open(&library, schema, &mut Rng::with_seed(1));
        let label = |reader: &mut Reader| {
            let player = reader.seat.player;
            let home = |tile| reader.seat.truth(reader.playback.game(), tile).general;
            let expected = [home(3), home(2)];
            let other = usize::from(player == 0);
            (
                reader.example().expect("an example").truth.general,
                expected,
                other,
            )
        };
        let (general, homes, other) = label(&mut reader);
        assert_eq!(general, homes[1 - other]);
        while reader.playback.game().turn() < 21 {
            reader.advance(&library);
        }
        assert_eq!(
            reader.playback.game().view(0, true).generals,
            [3, 2].map(Some)
        );
        let (general, homes, other) = label(&mut reader);
        assert_eq!(general, homes[other]);
    }
}
