use std::collections::VecDeque;

use serde::Serialize;

use crate::grid::Grid;
use crate::setup::{Setup, SetupError};
use crate::view::Terrain;

/// How many turns a surrendered player's land stays, at speed 1.
const SURRENDER_TURNS: f64 = 50.0;

/// A move a player asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct Attack {
    /// The tile the army leaves.
    pub start: usize,
    /// The tile the army enters.
    pub end: usize,
    /// Whether only half of the army moves.
    pub half: bool,
}

/// A move the game executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Move {
    /// Who moved.
    pub player: usize,
    /// The tile the army left.
    pub start: usize,
    /// The tile the army entered.
    pub end: usize,
    /// Whether only half of the army moved.
    pub half: bool,
    /// The turn it was made on, before the turn counter advanced.
    pub turn: u32,
}

/// A player who lost during a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Defeat {
    /// Who lost.
    pub player: usize,
    /// Who took the general, or `None` if the game ran too long or stood still.
    pub killer: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct Player {
    pub(crate) general: Option<usize>,
    /// Where the general started. Fog hides that it fell until `home_seen`.
    pub(crate) home: usize,
    /// The players who have seen the tile of a fallen general, as a bit set.
    pub(crate) home_seen: u32,
    pub(crate) team: u8,
    /// This player and its allies, as a bit set.
    pub(crate) allies: u32,
    pub(crate) dead: bool,
    pub(crate) has_kill: bool,
    pub(crate) attack_index: i64,
    /// The turns this player surrendered on and will lose its land on.
    pub(crate) surrender: Option<(u32, u32)>,
    pub(crate) queue: VecDeque<(Attack, i64)>,
    /// The army this player destroyed, by opponent.
    pub(crate) destroyed: Vec<i64>,
}

/// Everything a game for two needs to go on from any turn.
#[derive(Debug, Clone)]
pub struct Position {
    /// The map's dimensions.
    pub grid: Grid,
    /// How many turns have passed.
    pub turn: u32,
    /// What each tile holds, without fog.
    pub terrain: Vec<Terrain>,
    /// The army on each tile.
    pub armies: Vec<i32>,
    /// The tiles with a city.
    pub cities: Vec<usize>,
    /// The general of each player.
    pub generals: [usize; 2],
}

/// One running game.
#[derive(Debug, Clone)]
pub struct Game {
    pub(crate) grid: Grid,
    pub(crate) terrain: Vec<Terrain>,
    pub(crate) armies: Vec<i32>,
    pub(crate) cities: Vec<usize>,
    pub(crate) players: Vec<Player>,
    /// Players in the order they died.
    pub(crate) deaths: Vec<usize>,
    /// The players who see each tile, as bit sets.
    pub(crate) visible: Vec<u32>,
    pub(crate) turn: u32,
    pub(crate) winning_team: Option<u8>,
    pub(crate) speed: f64,
    pub(crate) idle_turns: u32,
    pub(crate) moves: Vec<Move>,
    pub(crate) exits: Vec<(usize, u32)>,
}

impl Game {
    /// Starts a game at turn 0.
    ///
    /// # Errors
    /// Returns an error if the setup has no tiles, an unsupported player list, or two
    /// pieces on one tile.
    pub fn new(setup: &Setup) -> Result<Self, SetupError> {
        setup.validate()?;
        let size = setup.grid.size();
        let mut terrain = vec![Terrain::Empty; size];
        let mut armies = vec![0; size];
        for &tile in &setup.mountains {
            terrain[tile] = Terrain::Mountain;
        }
        for city in setup.cities.iter().chain(&setup.neutrals) {
            armies[city.tile] = city.army;
        }
        for (player, &tile) in (0..).zip(&setup.generals) {
            terrain[tile] = Terrain::Player(player);
            armies[tile] = 1;
        }
        let players = (setup.generals.iter().zip(&setup.teams))
            .map(|(&home, &team)| Player {
                general: Some(home),
                home,
                home_seen: 0,
                team,
                allies: (setup.teams.iter().enumerate())
                    .filter(|&(_, &other)| other == team)
                    .fold(0, |allies, (player, _)| allies | 1 << player),
                dead: false,
                has_kill: false,
                attack_index: 0,
                surrender: None,
                queue: VecDeque::new(),
                destroyed: vec![0; setup.generals.len()],
            })
            .collect();
        let mut game = Self {
            grid: setup.grid,
            terrain,
            armies,
            cities: setup.cities.iter().map(|city| city.tile).collect(),
            players,
            deaths: Vec::new(),
            visible: vec![0; size],
            turn: 0,
            winning_team: None,
            speed: setup.speed,
            idle_turns: 0,
            moves: Vec::new(),
            exits: Vec::new(),
        };
        game.refresh_visibility();
        Ok(game)
    }

    /// Continues a game for two at speed 1, without its past moves.
    ///
    /// # Panics
    /// Panics if a player does not own its own general, if an array does not fit the map,
    /// if terrain contains fog or unknown player IDs, or if a city is invalid or duplicated.
    #[must_use]
    pub fn resume(position: Position) -> Self {
        let Position {
            grid,
            turn,
            terrain,
            armies,
            cities,
            generals,
        } = position;
        assert!(terrain.len() == grid.size() && armies.len() == grid.size());
        assert!(terrain.iter().all(|t| matches!(
            t,
            Terrain::Empty | Terrain::Mountain | Terrain::Player(0 | 1)
        )));
        assert!(armies.iter().all(|&a| a >= 0));
        let mut seen_city = vec![false; grid.size()];
        for &city in &cities {
            assert!(
                city < grid.size()
                    && !seen_city[city]
                    && terrain[city] != Terrain::Mountain
                    && !generals.contains(&city),
                "invalid or duplicate city at tile {city}"
            );
            seen_city[city] = true;
        }
        let players = (0..2)
            .map(|player| {
                assert_eq!(terrain[generals[player]], as_owner(player));
                Player {
                    general: Some(generals[player]),
                    home: generals[player],
                    home_seen: 0,
                    team: if player == 0 { 1 } else { 2 },
                    allies: 1 << player,
                    dead: false,
                    has_kill: false,
                    attack_index: 0,
                    surrender: None,
                    queue: VecDeque::new(),
                    destroyed: vec![0; 2],
                }
            })
            .collect();
        let mut game = Self {
            grid,
            visible: vec![0; terrain.len()],
            terrain,
            armies,
            cities,
            players,
            deaths: Vec::new(),
            turn,
            winning_team: None,
            speed: 1.0,
            idle_turns: 0,
            moves: Vec::new(),
            exits: Vec::new(),
        };
        game.refresh_visibility();
        game
    }

    /// Returns the map's dimensions.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Returns how many turns have passed.
    #[must_use]
    pub fn turn(&self) -> u32 {
        self.turn
    }

    /// Returns how many players started the game.
    #[must_use]
    pub fn player_count(&self) -> usize {
        self.players.len()
    }

    /// Returns whether a player has surrendered or lost its general.
    ///
    /// # Panics
    /// Panics if there is no such player.
    #[must_use]
    pub fn is_dead(&self, player: usize) -> bool {
        self.players[player].dead
    }

    /// Returns the winning team once the game is over.
    #[must_use]
    pub fn winning_team(&self) -> Option<u8> {
        self.winning_team
    }

    /// Returns every executed move, oldest first.
    #[must_use]
    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    /// Returns who gave up and when, oldest first.
    ///
    /// A player appears a second time when its land is given away.
    #[must_use]
    pub fn exits(&self) -> &[(usize, u32)] {
        &self.exits
    }

    /// Appends an attack to a player's queue. The queues of dead players stay empty.
    ///
    /// The player's views report the highest `index` taken from the queue so far.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn push_attack(&mut self, player: usize, attack: Attack, index: i64) {
        let player = &mut self.players[player];
        if !player.dead {
            player.queue.push_back((attack, index));
        }
    }

    /// Returns the attacks a player has queued, next one first.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn queue(&self, player: usize) -> impl Iterator<Item = Attack> {
        self.players[player].queue.iter().map(|&(attack, _)| attack)
    }

    /// Removes the newest attack from a player's queue.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn undo_attack(&mut self, player: usize) {
        self.players[player].queue.pop_back();
    }

    /// Empties a player's queue.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn clear_attacks(&mut self, player: usize) {
        self.players[player].queue.clear();
    }

    /// Takes a living player out of the game, leaving its land for some turns.
    ///
    /// The game ends at once if one team remains.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn surrender(&mut self, player: usize) {
        self.leave(player);
        self.settle();
    }

    /// Acts like [`Self::surrender`], but the game plays one more turn before it ends.
    ///
    /// The server does this when a player leaves or disconnects.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn leave(&mut self, player: usize) {
        if self.players[player].dead || self.winning_team.is_some() {
            return;
        }
        let land_expires = self
            .turn
            .saturating_add(self.scaled(SURRENDER_TURNS).max(1));
        self.players[player].surrender = Some((self.turn, land_expires));
        self.exits.push((player, self.turn));
        self.kill(player);
    }

    /// Gives a dead player's land to an ally, or back to nobody.
    ///
    /// The game does this by itself after a surrender. A second call, or a call on a living
    /// player, does nothing.
    ///
    /// # Panics
    /// Panics if there is no such player.
    pub fn release_land(&mut self, player: usize) {
        if !self.players[player].dead {
            return;
        }
        let Some(general) = self.players[player].general.take() else {
            return;
        };
        let heir = self.living_players(|other| other.team == self.players[player].team);
        let owner = heir.first().map_or(Terrain::Empty, |&heir| as_owner(heir));
        for terrain in &mut self.terrain {
            if *terrain == as_owner(player) {
                *terrain = owner;
            }
        }
        self.cities.push(general);
        self.exits.push((player, self.turn));
        if heir.is_empty() {
            let mut most = 0;
            let mut killer = None;
            for other in self.living_players(|_| true) {
                let destroyed = self.players[other].destroyed[player];
                if destroyed > most {
                    most = destroyed;
                    killer = Some(other);
                }
            }
            if let Some(killer) = killer {
                self.players[killer].has_kill = true;
            }
        }
        self.refresh_visibility();
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "turn counts are small and positive"
    )]
    pub(crate) fn scaled(&self, turns: f64) -> u32 {
        (turns * self.speed) as u32
    }

    pub(crate) fn living_players(&self, matches: impl Fn(&Player) -> bool) -> Vec<usize> {
        (self.players.iter().enumerate())
            .filter(|&(_, player)| !player.dead && matches(player))
            .map(|(index, _)| index)
            .collect()
    }

    /// Returns who owns a tile.
    #[must_use]
    pub fn owner(&self, tile: usize) -> Option<usize> {
        match self.terrain.get(tile)? {
            Terrain::Player(player) => Some(usize::from(*player)),
            _ => None,
        }
    }

    /// Iterates over the owners of the cities, which include taken generals.
    pub fn city_owners(&self) -> impl Iterator<Item = Option<usize>> {
        self.cities.iter().map(|&city| self.owner(city))
    }

    /// Returns the army on a tile.
    ///
    /// # Panics
    /// Panics if there is no such tile.
    #[must_use]
    pub fn army(&self, tile: usize) -> i32 {
        self.armies[tile]
    }

    pub(crate) fn is_general(&self, tile: usize) -> bool {
        (self.owner(tile)).is_some_and(|owner| self.players[owner].general == Some(tile))
    }

    pub(crate) fn are_allies(&self, first: usize, second: usize) -> bool {
        self.players[first].team == self.players[second].team
    }

    /// Returns each player's army and land.
    pub(crate) fn totals(&self) -> Vec<(i64, u32)> {
        let mut totals = vec![(0, 0); self.players.len()];
        for (terrain, &army) in self.terrain.iter().zip(&self.armies) {
            if let Terrain::Player(player) = *terrain {
                let total = &mut totals[usize::from(player)];
                total.0 += i64::from(army);
                total.1 += 1;
            }
        }
        totals
    }

    /// Ends the game if the living players are all on one team.
    pub(crate) fn settle(&mut self) {
        let mut living = self.players.iter().filter(|player| !player.dead);
        if let Some(first) = living.next()
            && living.all(|player| player.team == first.team)
        {
            self.winning_team = Some(first.team);
        }
    }

    pub(crate) fn kill(&mut self, player: usize) {
        self.players[player].dead = true;
        self.players[player].queue.clear();
        self.deaths.push(player);
    }

    pub(crate) fn refresh_visibility(&mut self) {
        self.visible.fill(0);
        for (tile, terrain) in self.terrain.iter().enumerate() {
            if let Terrain::Player(player) = *terrain {
                let allies = self.players[usize::from(player)].allies;
                for near in self.grid.surroundings(tile) {
                    self.visible[near] |= allies;
                }
            }
        }
        for player in &mut self.players {
            if player.general.is_none() {
                player.home_seen |= self.visible[player.home];
            }
        }
    }
}

pub(crate) fn as_owner(player: usize) -> Terrain {
    Terrain::Player(u8::try_from(player).expect("a game has at most 16 players"))
}
