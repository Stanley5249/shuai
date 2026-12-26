//! A game that can go back to any past turn and continue differently from there.

use std::sync::Arc;

use thiserror::Error;

use crate::arena;
use crate::bot::{Bot, Roster};
use crate::game::{Attack, Defeat, Game};
use crate::replay::{Playback, Replay, ReplayError};
use crate::setup::{Setup, SetupError};

/// Something a sandbox cannot do.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SandboxError {
    /// The map or the players cannot start a game.
    #[error(transparent)]
    Setup(#[from] SetupError),
    /// Each player needs one name and one choice of who plays it.
    #[error("the map has {generals} generals for {players} players")]
    Players {
        /// The number of generals on the map.
        generals: usize,
        /// The number of players given.
        players: usize,
    },
    /// The game has no player with this number.
    #[error("there is no player {0}")]
    NoPlayer(usize),
    /// No bot has this name.
    #[error("there is no bot named {0}")]
    NoBot(String),
    /// A command came while the sandbox shows a turn that already has a next one.
    #[error("turn {0} is in the past, so branch from it first")]
    Past(u32),
}

/// Where the shown turn is in the game played so far.
enum Timeline {
    /// At its end, where bots and commands decide the next turn.
    Live {
        game: Box<Game>,
        bots: Vec<Option<Box<dyn Bot>>>,
    },
    /// At a turn of the recording, which has `end` turns.
    Past { playback: Box<Playback>, end: u32 },
}

/// One game with everything it takes to repeat it.
///
/// Bots decide from what they see alone, so replaying their views restores their memory.
/// That makes a branch continue exactly as the original did until someone acts otherwise.
pub struct Sandbox {
    /// The game before its first turn, without moves.
    start: Replay,
    /// The name of the bot that plays each player, or `None` if commands do.
    players: Vec<Option<String>>,
    roster: Arc<Roster>,
    timeline: Timeline,
}

impl Sandbox {
    /// Starts a game with bots from a roster. A player without a bot moves by commands.
    ///
    /// # Errors
    /// Returns an error if the setup cannot start a game, or does not fit the players.
    pub fn new(
        id: String,
        setup: Setup,
        usernames: Vec<String>,
        players: Vec<Option<String>>,
        roster: Arc<Roster>,
    ) -> Result<Self, SandboxError> {
        let generals = setup.generals.len();
        for players in [usernames.len(), players.len()] {
            if players != generals {
                return Err(SandboxError::Players { generals, players });
            }
        }
        let game = Box::new(Game::new(&setup)?);
        let bots = (players.iter())
            .map(|name| create_bot(&roster, name.as_deref()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            start: Replay::record(id, usernames, setup, &game),
            players,
            roster,
            timeline: Timeline::Live { game, bots },
        })
    }

    /// Opens a recorded game at turn 0. Commands play every player after a branch.
    #[must_use]
    pub fn open(replay: &Replay, roster: Arc<Roster>) -> Self {
        Self::past(replay, roster, replay.finish().turn())
    }

    /// Opens a self-play JSON export with its recorded end tick.
    ///
    /// # Errors
    /// Returns an error for an inconsistent recording.
    pub fn open_self_play(bytes: &[u8], roster: Arc<Roster>) -> Result<Self, ReplayError> {
        let (replay, end) = Replay::from_self_play(bytes)?;
        Ok(Self::past(&replay, roster, end))
    }

    fn past(replay: &Replay, roster: Arc<Roster>, end: u32) -> Self {
        Self {
            start: Replay {
                moves: Vec::new(),
                exits: Vec::new(),
                ..replay.clone()
            },
            players: vec![None; replay.setup.generals.len()],
            roster,
            timeline: Timeline::Past {
                end,
                playback: Box::new(replay.play()),
            },
        }
    }

    /// Returns the game before its first turn: its map and players, without moves.
    #[must_use]
    pub fn start(&self) -> &Replay {
        &self.start
    }

    /// Returns the bot that plays each player, or `None` for one that commands play.
    #[must_use]
    pub fn players(&self) -> &[Option<String>] {
        &self.players
    }

    /// Returns the game at the shown turn.
    #[must_use]
    pub fn game(&self) -> &Game {
        match &self.timeline {
            Timeline::Live { game, .. } => game,
            Timeline::Past { playback, .. } => playback.game(),
        }
    }

    /// Returns how many turns the game has been played for.
    #[must_use]
    pub fn end(&self) -> u32 {
        match &self.timeline {
            Timeline::Live { game, .. } => game.turn(),
            Timeline::Past { end, .. } => *end,
        }
    }

    /// Returns the whole game played so far.
    #[must_use]
    pub fn record(&self) -> Replay {
        match &self.timeline {
            Timeline::Live { game, .. } => Replay {
                moves: game.moves().to_vec(),
                exits: game.exits().to_vec(),
                ..self.start.clone()
            },
            Timeline::Past { playback, .. } => playback.replay().clone(),
        }
    }

    /// Plays one turn, recorded or new. Returns who lost.
    pub fn tick(&mut self) -> Vec<Defeat> {
        if let Timeline::Past { playback, end } = &mut self.timeline
            && playback.game().turn() < *end
        {
            let defeats = playback.tick();
            Self::finish_turn(playback, *end);
            return defeats;
        }
        let (game, bots) = self.live();
        let bots = bots.iter_mut().enumerate();
        arena::take_turn(
            game,
            bots.filter_map(|(player, bot)| Some((player, bot.as_mut()?))),
        )
    }

    /// Shows a turn that was played before, or the last one if `turn` is later.
    pub fn seek(&mut self, turn: u32) {
        let (mut playback, end) = match &self.timeline {
            Timeline::Past { playback, end } if playback.game().turn() <= turn => {
                (playback.clone(), *end)
            }
            Timeline::Past { playback, end } => (Box::new(playback.replay().play()), *end),
            Timeline::Live { game, .. } => (Box::new(self.record().play()), game.turn()),
        };
        while playback.game().turn() < turn.min(end) {
            playback.tick();
        }
        Self::finish_turn(&mut playback, end);
        self.timeline = Timeline::Past { playback, end };
    }

    /// Forgets the turns after the shown one, so that the game continues from here.
    pub fn branch(&mut self) {
        if let Timeline::Past { playback, end } = &mut self.timeline {
            *end = playback.game().turn();
        }
        self.live();
    }

    /// Lets a bot play a player from the shown turn on, or commands if `bot` is `None`.
    ///
    /// # Errors
    /// Returns an error for an unknown player or bot.
    pub fn assign(&mut self, player: usize, bot: Option<String>) -> Result<(), SandboxError> {
        create_bot(&self.roster, bot.as_deref())?;
        *(self.players.get_mut(player)).ok_or(SandboxError::NoPlayer(player))? = bot;
        // Going live again builds the bots, with the memory of the turns so far.
        if let Timeline::Live { .. } = self.timeline {
            self.seek(u32::MAX);
        }
        Ok(())
    }

    /// Returns the game to give it a player's command.
    ///
    /// # Errors
    /// Returns an error for an unknown player, and while later turns exist.
    pub fn command(&mut self, player: usize) -> Result<&mut Game, SandboxError> {
        if player >= self.players.len() {
            return Err(SandboxError::NoPlayer(player));
        }
        let turn = self.game().turn();
        if turn < self.end() {
            return Err(SandboxError::Past(turn));
        }
        Ok(self.live().0)
    }

    /// Applies the surrender that ended a recording, which has no turn after it.
    fn finish_turn(playback: &mut Playback, end: u32) {
        if playback.game().turn() == end {
            while playback.surrender() {}
        }
    }

    /// Makes the shown turn the last one, and returns the game with its bots.
    fn live(&mut self) -> (&mut Game, &mut [Option<Box<dyn Bot>>]) {
        if let Timeline::Past { playback, .. } = &self.timeline {
            let game = Box::new(playback.game().clone());
            let bots = self.remember(playback.replay(), game.turn());
            self.timeline = Timeline::Live { game, bots };
        }
        match &mut self.timeline {
            Timeline::Live { game, bots } => (game, bots),
            Timeline::Past { .. } => unreachable!("the timeline was just made live"),
        }
    }

    /// Shows a bot what a player saw and did on every turn before the shown one.
    ///
    /// The bot can then judge the shown turn as if it had played until there.
    pub fn show(&self, player: usize, bot: &mut dyn Bot) {
        let turn = self.game().turn();
        match &self.timeline {
            Timeline::Past { playback, .. } => show(playback.replay(), turn, player, bot),
            Timeline::Live { .. } => show(&self.record(), turn, player, bot),
        }
    }

    /// Returns the bots with the memory of every turn before `turn`.
    fn remember(&self, replay: &Replay, turn: u32) -> Vec<Option<Box<dyn Bot>>> {
        (self.players.iter().enumerate())
            .map(|(player, name)| {
                let mut bot = create_bot(&self.roster, name.as_deref())
                    .expect("the names were checked when they came in")?;
                show(replay, turn, player, &mut *bot);
                Some(bot)
            })
            .collect()
    }
}

fn show(replay: &Replay, end: u32, player: usize, bot: &mut dyn Bot) {
    let mut playback = replay.play();
    let mut moves = (replay.moves.iter())
        .filter(|step| step.player == player)
        .peekable();
    while playback.game().turn() < end && !playback.game().is_dead(player) {
        let turn = playback.game().turn();
        let attack = moves.next_if(|step| step.turn == turn).map(|step| Attack {
            start: step.start,
            end: step.end,
            half: step.half,
        });
        bot.replay(&playback.game().view(player, false), attack);
        playback.tick();
    }
}

fn create_bot(roster: &Roster, name: Option<&str>) -> Result<Option<Box<dyn Bot>>, SandboxError> {
    name.map(|name| (roster.create(name)).ok_or_else(|| SandboxError::NoBot(name.to_owned())))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::random_map;
    use crate::view::{Terrain, View};

    /// Stateful test bot whose next move depends on how many turns it has watched.
    struct StatefulMover {
        seen: usize,
    }

    impl Bot for StatefulMover {
        fn decide(&mut self, view: &View) -> Option<Attack> {
            let step = self.seen;
            self.seen += 1;
            let me = Terrain::Player(u8::try_from(view.player).unwrap());
            let mut candidates = Vec::new();
            for start in 0..view.grid.size() {
                if view.terrain[start] != me || view.armies[start] < 2 {
                    continue;
                }
                for end in view.grid.neighbors(start) {
                    if !matches!(
                        view.terrain[end],
                        Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
                    ) {
                        candidates.push(Attack {
                            start,
                            end,
                            half: false,
                        });
                    }
                }
            }
            (!candidates.is_empty()).then(|| candidates[step % candidates.len()])
        }

        fn watch(&mut self, _view: &View, _played: Option<Attack>) {
            self.seen += 1;
        }
    }

    fn test_roster() -> Arc<Roster> {
        let mut roster = Roster::default();
        roster.add("idle", || Box::new(|_: &View| None));
        roster.add("mover", || Box::new(StatefulMover { seen: 0 }));
        Arc::new(roster)
    }

    fn sandbox(players: [Option<&str>; 2]) -> Sandbox {
        let players = players.map(|bot| bot.map(str::to_owned));
        let names = vec!["A".to_owned(), "B".to_owned()];
        Sandbox::new(
            "test".to_owned(),
            random_map(&[1, 2], 0),
            names,
            players.to_vec(),
            test_roster(),
        )
        .unwrap()
    }

    fn board(sandbox: &Sandbox) -> View {
        View {
            // A recording numbers attacks by itself.
            attack_index: 0,
            ..sandbox.game().view(0, true)
        }
    }

    fn play_until(sandbox: &mut Sandbox, turn: u32) -> Vec<View> {
        let mut boards = Vec::new();
        while sandbox.game().turn() < turn {
            assert_eq!(sandbox.game().winning_team(), None, "the game is over");
            sandbox.tick();
            boards.push(board(sandbox));
        }
        boards
    }

    #[test]
    fn a_branch_repeats_the_game_until_someone_acts_otherwise() {
        let players = [Some("mover"), Some("mover")];
        let whole = play_until(&mut self::sandbox(players), 130);
        let mut sandbox = sandbox(players);
        let boards = play_until(&mut sandbox, 120);
        for turn in [119, 70, 71, 1] {
            sandbox.seek(turn);
            assert_eq!(board(&sandbox), boards[turn as usize - 1], "turn {turn}");
            assert_eq!(sandbox.end(), 120);
        }
        sandbox.seek(70);
        sandbox.branch();
        assert_eq!(sandbox.end(), 70);
        assert_eq!(play_until(&mut sandbox, 120), boards[70..]);
        // The game goes on after its last turn, also without a branch.
        sandbox.seek(110);
        assert_eq!(play_until(&mut sandbox, 130), whole[110..]);

        sandbox.seek(70);
        sandbox.branch();
        let unknown = SandboxError::NoBot("?".to_owned());
        assert_eq!(sandbox.assign(0, Some("?".to_owned())), Err(unknown));
        assert_eq!(sandbox.assign(2, None), Err(SandboxError::NoPlayer(2)));
        sandbox.assign(0, Some("idle".to_owned())).unwrap();
        assert_ne!(play_until(&mut sandbox, 120), boards[70..]);
    }

    #[test]
    fn a_bot_keeps_its_memory_when_a_person_plays_against_it() {
        let players = [Some("mover"), None];
        let whole = play_until(&mut sandbox(players), 160);
        let mut sandbox = sandbox(players);
        play_until(&mut sandbox, 100);
        sandbox.seek(80);
        sandbox.branch();
        assert_eq!(play_until(&mut sandbox, 160), whole[80..]);
    }

    #[test]
    fn commands_need_the_last_turn() {
        let mut sandbox = sandbox([None, Some("mover")]);
        play_until(&mut sandbox, 40);
        sandbox.seek(20);
        assert_eq!(sandbox.command(0).err(), Some(SandboxError::Past(20)));
        assert_eq!(sandbox.command(2).err(), Some(SandboxError::NoPlayer(2)));
        sandbox.seek(40);
        let setup = &sandbox.start().setup;
        let start = setup.generals[0];
        let end = (setup.grid.neighbors(start))
            .find(|tile| !setup.mountains.contains(tile))
            .unwrap();
        let attack = Attack {
            start,
            end,
            half: false,
        };
        sandbox.command(0).unwrap().push_attack(0, attack, 1);
        sandbox.tick();
        assert_eq!(sandbox.game().owner(end), Some(0));
    }

    #[test]
    fn a_surrender_stays_the_last_thing_in_a_recording() {
        let mut sandbox = sandbox([None, Some("mover")]);
        play_until(&mut sandbox, 40);
        sandbox.command(0).unwrap().surrender(0);
        let mut opened = Sandbox::open(&sandbox.record(), test_roster());
        assert_eq!(opened.end(), 40);
        for sandbox in [&mut sandbox, &mut opened] {
            sandbox.seek(39);
            assert_eq!(sandbox.game().winning_team(), None);
            sandbox.tick();
            assert_eq!(sandbox.game().winning_team(), Some(2));
            sandbox.seek(10);
            sandbox.seek(40);
            assert_eq!(sandbox.game().winning_team(), Some(2));
            sandbox.seek(10);
            sandbox.branch();
            sandbox.tick();
            assert!(!sandbox.game().is_dead(0));
        }
    }

    #[test]
    fn players_must_fit_the_map() {
        let start = |players: Vec<Option<String>>| {
            let names = vec!["A".to_owned(), "B".to_owned()];
            let map = random_map(&[1, 2], 3);
            Sandbox::new(String::new(), map, names, players, test_roster()).err()
        };
        let mismatch = SandboxError::Players {
            generals: 2,
            players: 1,
        };
        assert_eq!(start(vec![None]), Some(mismatch));
        let unknown = SandboxError::NoBot("?".to_owned());
        assert_eq!(start(vec![None, Some("?".to_owned())]), Some(unknown));
    }
}
