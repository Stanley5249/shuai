use std::collections::VecDeque;

use shuai_sim::prelude::{Attack, Game, Position, Terrain, View};

use crate::Frame;

mod encode;
#[cfg(test)]
mod tests;

/// Generals start at least this many steps apart in a game for two.
const HOME_DISTANCE: usize = 9;
const MAX_LAG: usize = 25;

/// Semantic version of encoded board observations.
///
/// Checkpoints record this tag in safetensors metadata (`"obs"`) so legacy weights cannot
/// silently run under incompatible input features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ObservationSchema {
    /// Legacy `v2` checkpoints (`V4800`, `V2000`, `r1400`): `globals[5]` holds `ln(1 + turn) / 8`.
    LegacyTurnLog,
    /// Current `v3` checkpoints: `globals[5]` holds equal-rank tie priority (`1.0` or `0.0`).
    #[default]
    SeatTiePriority,
}

impl ObservationSchema {
    /// Returns the safetensors metadata string for this observation schema.
    #[must_use]
    pub const fn as_metadata_str(self) -> &'static str {
        match self {
            Self::LegacyTurnLog => "v2",
            Self::SeatTiePriority => "v3",
        }
    }

    /// Parses the safetensors `"obs"` metadata field.
    ///
    /// Absent `"obs"` metadata maps to [`Self::LegacyTurnLog`] so pre-versioned checkpoints
    /// retain their original `globals[5]` semantics. Unknown values return `None`.
    #[must_use]
    pub fn from_metadata(value: Option<&str>) -> Option<Self> {
        match value {
            None | Some("v2") => Some(Self::LegacyTurnLog),
            Some("v3") => Some(Self::SeatTiePriority),
            Some(_) => None,
        }
    }
}

/// One player's game for two, as far as that player can know it.
///
/// It only reads the player's own [`View`]s and moves. Hidden enemy state is never read;
/// fog priors and enemy city counts are inferred strictly from legal observations and public
/// score deltas.
#[derive(Debug, Clone)]
pub struct Observer {
    frame: Frame,
    schema: ObservationSchema,
    min_general_distance: Option<usize>,
    player: usize,
    turn: u32,
    /// The last known terrain. Tiles never seen stay `Fog` or `FogObstacle`.
    terrain: Vec<Terrain>,
    /// The last known armies, with legal growth since last seen.
    armies: Vec<i32>,
    is_city: Vec<bool>,
    is_visible: Vec<bool>,
    is_seen: Vec<bool>,
    /// The turn on which each tile was last in sight.
    seen_at: Vec<u32>,
    /// The tiles that the opponent's known land has had in sight.
    is_exposed: Vec<bool>,
    /// How each visible tile's army changed since the last turn.
    changes: Vec<i32>,
    home: usize,
    enemy_home: Option<usize>,
    /// The last moves, newest first.
    moves: [Option<Attack>; 2],
    /// Whether the player explicitly chose pass on the previous turn (`turn > 0`).
    last_was_pass: bool,
    /// Own army and land on past turns, newest first.
    my_scores: VecDeque<(i64, u32)>,
    /// Opponent's army and land on past turns, newest first.
    enemy_scores: VecDeque<(i64, u32)>,
    /// Legally inferred opponent city count from public even-turn army increments.
    inferred_enemy_cities: f32,
}

impl Observer {
    /// Starts from the first view of a game for two.
    ///
    /// Returns `None` if there are more players, or if the own general has fallen.
    #[must_use]
    pub fn new(view: &View, frame: Frame) -> Option<Self> {
        if view.generals.len() != 2 {
            return None;
        }
        let size = view.grid.size();
        let mut observer = Self {
            frame,
            schema: ObservationSchema::default(),
            min_general_distance: None,
            player: view.player,
            turn: view.turn,
            terrain: vec![Terrain::Fog; size],
            armies: vec![0; size],
            is_city: vec![false; size],
            is_visible: vec![false; size],
            is_seen: vec![false; size],
            seen_at: vec![view.turn; size],
            is_exposed: vec![false; size],
            changes: vec![0; size],
            home: view.generals[view.player]?,
            enemy_home: None,
            moves: [None; 2],
            last_was_pass: false,
            my_scores: VecDeque::with_capacity(MAX_LAG + 1),
            enemy_scores: VecDeque::with_capacity(MAX_LAG + 1),
            inferred_enemy_cities: 0.0,
        };
        observer.update(view);
        observer.changes.fill(0);
        Some(observer)
    }

    /// Sets which [`ObservationSchema`] this observer encodes into `globals[5]`.
    #[must_use]
    pub const fn with_schema(mut self, schema: ObservationSchema) -> Self {
        self.schema = schema;
        self
    }

    /// Returns the [`ObservationSchema`] used by this observer.
    #[must_use]
    pub const fn schema(&self) -> ObservationSchema {
        self.schema
    }

    /// Overrides the minimum general Manhattan distance assumed in fog masks.
    ///
    /// Use `Some(1)` on custom or curriculum boards where generals can spawn closer than `9`
    /// tiles apart on `15x15+` grids.
    #[must_use]
    pub const fn with_min_general_distance(mut self, distance: Option<usize>) -> Self {
        self.min_general_distance = distance;
        self
    }

    /// Returns whether this seat wins equal-rank tie-breaks on the current tick.
    #[must_use]
    pub const fn has_tie_priority(&self) -> bool {
        self.turn.is_multiple_of(2) == (self.player == 0)
    }

    /// Takes in the view of a later turn.
    #[expect(clippy::cast_precision_loss, reason = "city counts are small")]
    pub fn update(&mut self, view: &View) {
        if view.turn < self.turn {
            return;
        }
        let prev_turn = self.turn;
        let is_initial = self.my_scores.is_empty();
        let count = |every: u32| (view.turn / every - self.turn / every).cast_signed();
        let (recruited, farmed) = (count(2), count(50));
        self.turn = view.turn;
        let enemy = Terrain::Player(u8::from(view.player == 0));
        for (tile, &terrain) in view.terrain.iter().enumerate() {
            let is_visible = !matches!(terrain, Terrain::Fog | Terrain::FogObstacle);
            self.changes[tile] = 0;
            if is_visible {
                if self.is_visible[tile] {
                    self.changes[tile] = view.armies[tile] - self.armies[tile];
                }
                self.terrain[tile] = terrain;
                self.armies[tile] = view.armies[tile];
                self.is_city[tile] = false;
                self.is_seen[tile] = true;
                self.seen_at[tile] = view.turn;
            } else if matches!(self.terrain[tile], Terrain::Player(_)) {
                // Our own land is never hidden, so the opponent took what is.
                // Reset stale own-army count on freshly-lost tiles instead of carrying our old stack.
                let was_mine = self.is_mine(tile);
                self.terrain[tile] = enemy;
                let recruits = self.is_city[tile] || self.enemy_home == Some(tile);
                let growth = farmed + if recruits { recruited } else { 0 };
                if was_mine {
                    self.armies[tile] = 1 + growth;
                } else {
                    self.armies[tile] += growth;
                }
            } else if !self.is_seen[tile] {
                self.terrain[tile] = terrain;
            }
            self.is_visible[tile] = is_visible;
            if terrain == enemy {
                for near in view.grid.surroundings(tile) {
                    self.is_exposed[near] = true;
                }
            }
        }
        for &city in &view.cities {
            self.is_city[city] = true;
        }
        let general = |player: usize| view.generals.get(player).copied().flatten();
        // Players who take each other's general on the same turn swap homes.
        if let Some(home) = general(self.player)
            && home != self.home
        {
            self.enemy_home = Some(std::mem::replace(&mut self.home, home));
        }
        if let Some(home) = general(1 - self.player) {
            self.enemy_home = Some(home);
        }

        let prev_enemy = self.enemy_scores.front().copied();
        if is_initial || view.turn > prev_turn {
            for score in &view.scores {
                if score.player == self.player {
                    self.my_scores.truncate(MAX_LAG);
                    self.my_scores.push_front((score.army, score.land));
                } else {
                    self.enemy_scores.truncate(MAX_LAG);
                    self.enemy_scores.push_front((score.army, score.land));
                    // On a clean 1-tick even turn without farm or land drop, opponent army grows by
                    // `1 + opponent_cities` unless combat occurred. Use asymmetric smoothing so combat
                    // dips on even turns do not systematically bias the estimate downward.
                    if view.turn == prev_turn + 1
                        && view.turn > 0
                        && view.turn.is_multiple_of(2)
                        && !view.turn.is_multiple_of(50)
                        && let Some((prev_army, prev_land)) = prev_enemy
                    {
                        let delta = score.army - prev_army;
                        let land_delta = i64::from(score.land) - i64::from(prev_land);
                        if (0..=1).contains(&land_delta) && (1..=32).contains(&delta) {
                            let observed = (delta - 1) as f32;
                            let alpha = if observed >= self.inferred_enemy_cities {
                                0.50
                            } else {
                                0.12
                            };
                            self.inferred_enemy_cities =
                                (1.0 - alpha) * self.inferred_enemy_cities + alpha * observed;
                        }
                    }
                }
            }
        }
        // Lower-bound by cities we can directly see or remember under opponent control.
        let visible_enemy_cities = (0..self.armies.len())
            .filter(|&tile| self.is_city[tile] && self.is_enemy(tile))
            .count() as f32;
        if visible_enemy_cities > self.inferred_enemy_cities {
            self.inferred_enemy_cities = visible_enemy_cities;
        }
    }

    /// Remembers the move that the player made, or that it made none.
    pub fn moved(&mut self, attack: Option<Attack>) {
        self.last_was_pass = attack.is_none();
        self.moves = [attack, self.moves[0]];
    }

    /// Returns how the map lies on the board.
    #[must_use]
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Returns the turn of the latest observation.
    #[must_use]
    pub const fn turn(&self) -> u32 {
        self.turn
    }

    /// Clones this observer with a different coordinate [`Frame`] on the same grid.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame.grid()`.
    #[must_use]
    pub fn with_frame(&self, frame: Frame) -> Self {
        assert_eq!(frame.grid(), self.frame.grid());
        let mut copy = self.clone();
        copy.frame = frame;
        copy
    }

    /// Returns the tile of the own general.
    #[must_use]
    pub fn home(&self) -> usize {
        self.home
    }

    /// Returns the opponent's general tile once seen.
    #[must_use]
    pub fn enemy_home(&self) -> Option<usize> {
        self.enemy_home
    }

    /// Returns whether a player holds the other's general.
    ///
    /// A live game still sends the view after its last turn.
    #[must_use]
    pub fn is_decided(&self) -> bool {
        !self.is_mine(self.home) || self.enemy_home.is_some_and(|home| self.is_mine(home))
    }

    /// Returns the legally inferred opponent city count from public score increments.
    #[must_use]
    pub fn inferred_enemy_cities(&self) -> f32 {
        self.inferred_enemy_cities
    }

    /// Returns the most recent move made by this player.
    #[must_use]
    pub fn last_move(&self) -> Option<Attack> {
        self.moves[0]
    }

    /// Returns whether `tile` was ever revealed to this player.
    #[must_use]
    pub fn is_seen(&self, tile: usize) -> bool {
        self.is_seen.get(tile).copied().unwrap_or(false)
    }

    /// Returns the last-known terrain at `tile` (remembered across fog).
    #[must_use]
    pub fn remembered_terrain(&self, tile: usize) -> Terrain {
        self.terrain.get(tile).copied().unwrap_or(Terrain::Fog)
    }

    /// Returns the estimated army at `tile` (remembered across fog with growth).
    #[must_use]
    pub fn remembered_army(&self, tile: usize) -> i32 {
        self.armies.get(tile).copied().unwrap_or(0)
    }

    /// Returns whether `tile` is known to be a city from legal observations.
    #[must_use]
    pub fn is_known_city(&self, tile: usize) -> bool {
        self.is_city.get(tile).copied().unwrap_or(false)
    }

    /// Returns whether `tile` is in sight now.
    #[must_use]
    pub fn is_visible(&self, tile: usize) -> bool {
        self.is_visible[tile]
    }

    /// Returns the opponent's number.
    pub(crate) fn enemy(&self) -> u8 {
        u8::from(self.player == 0)
    }

    /// Returns the opponent's army and land on the leaderboard.
    pub(crate) fn enemy_score(&self) -> (i64, u32) {
        *(self.enemy_scores.front()).expect("every view has the leaderboard")
    }

    /// Returns which tiles a way without obstacles may join to the own general.
    pub(crate) fn joined_land(&self) -> Vec<bool> {
        let mut is_joined = vec![false; self.terrain.len()];
        is_joined[self.home] = true;
        let mut open = vec![self.home];
        while let Some(tile) = open.pop() {
            for next in self.frame.grid().neighbors(tile) {
                let is_blocked =
                    matches!(self.terrain[next], Terrain::Mountain | Terrain::FogObstacle)
                        || (self.is_city[next] && self.terrain[next] == Terrain::Empty);
                if !is_blocked && !is_joined[next] {
                    is_joined[next] = true;
                    open.push(next);
                }
            }
        }
        is_joined
    }

    /// Builds a full position from what is known. `fill` adds the opponent's hidden land.
    ///
    /// Obstacles in the fog are mountains unless `fill` makes them cities.
    pub(crate) fn complete(
        &self,
        enemy_home: usize,
        fill: impl FnOnce(&mut [Terrain], &mut [i32], &mut Vec<usize>),
    ) -> Position {
        let mut terrain: Vec<Terrain> = (self.terrain.iter().zip(&self.is_visible))
            .map(|(&terrain, &is_visible)| match terrain {
                Terrain::Fog => Terrain::Empty,
                Terrain::FogObstacle => Terrain::Mountain,
                Terrain::Player(_) if !is_visible => Terrain::Empty,
                known => known,
            })
            .collect();
        let mut armies: Vec<i32> = (0..terrain.len())
            .map(|tile| match self.terrain[tile] {
                Terrain::Fog | Terrain::FogObstacle => 0,
                Terrain::Player(_) if !self.is_visible[tile] => 0,
                _ => self.armies[tile],
            })
            .collect();
        let mut cities: Vec<usize> = (0..terrain.len())
            .filter(|&tile| self.is_city[tile])
            .collect();
        fill(&mut terrain, &mut armies, &mut cities);
        let mut generals = [self.home; 2];
        generals[usize::from(self.enemy())] = enemy_home;
        Position {
            grid: self.frame.grid(),
            turn: self.turn,
            terrain,
            armies,
            cities,
            generals,
        }
    }

    /// Returns what the opponent knows if `game` is the true position.
    ///
    /// The opponent remembers what its land known to this player had in sight.
    #[expect(clippy::cast_precision_loss, reason = "city counts are small")]
    pub(crate) fn opponent(&self, game: &Game) -> Self {
        let player = usize::from(self.enemy());
        let mut opponent = Self::new(&game.view(player, false), self.frame.clone())
            .expect("the opponent has a general")
            .with_schema(self.schema)
            .with_min_general_distance(self.min_general_distance);
        let truth = game.view(player, true);
        for (tile, _) in self
            .is_exposed
            .iter()
            .enumerate()
            .filter(|&(_, &seen)| seen)
        {
            if !opponent.is_seen[tile] {
                opponent.is_seen[tile] = true;
                opponent.terrain[tile] = truth.terrain[tile];
                opponent.armies[tile] = truth.armies[tile];
                opponent.is_city[tile] = truth.cities.contains(&tile);
            }
        }
        if self.is_exposed[self.home] {
            opponent.enemy_home = Some(self.home);
        }
        opponent.is_exposed.clone_from(&self.is_seen);
        opponent.my_scores.clone_from(&self.enemy_scores);
        opponent.enemy_scores.clone_from(&self.my_scores);
        opponent.inferred_enemy_cities = (0..self.is_city.len())
            .filter(|&tile| self.is_city[tile] && self.is_mine(tile))
            .count() as f32;
        opponent
    }

    /// Returns the actions that the rules allow now, without the pass.
    ///
    /// # Panics
    /// Panics if an action does not fit its type, which [`Frame::new`] rules out.
    #[must_use]
    pub fn actions(&self) -> Vec<u16> {
        let mut actions = Vec::with_capacity(512);
        for tile in 0..self.armies.len() {
            let army = self.armies[tile];
            if !self.is_mine(tile) || army <= 1 {
                continue;
            }
            // Every action of the tile is written, and the next one replaces what is not legal.
            let first = u16::try_from(self.frame.slot(tile) * 8).expect("actions are few");
            let (mut legal, mut count) = ([0; 9], 0);
            for (side, next) in (0..).zip(self.frame.around(tile)) {
                let is_open = next.is_some_and(|next| self.terrain[next] != Terrain::Mountain);
                legal[count] = first + 2 * side;
                count += usize::from(is_open);
                // Half of two is one army, and so is all that can leave.
                legal[count] = first + 2 * side + 1;
                count += usize::from(is_open && army > 2);
            }
            actions.extend_from_slice(&legal[..count]);
        }
        actions
    }

    fn is_mine(&self, tile: usize) -> bool {
        self.terrain[tile] == Terrain::Player(u8::from(self.player == 1))
    }

    fn is_enemy(&self, tile: usize) -> bool {
        self.terrain[tile] == Terrain::Player(u8::from(self.player == 0))
    }

    fn effective_min_general_distance(&self) -> usize {
        if let Some(dist) = self.min_general_distance {
            return dist;
        }
        let grid = self.frame.grid();
        if grid.width.min(grid.height) >= 15 {
            HOME_DISTANCE
        } else {
            1
        }
    }

    /// Returns whether the opponent's general may be on a tile.
    #[must_use]
    pub fn may_hide_general(&self, tile: usize) -> bool {
        if let Some(home) = self.enemy_home {
            return home == tile;
        }
        let grid = self.frame.grid();
        let min_dist = self.effective_min_general_distance();
        !self.is_seen[tile]
            && self.terrain[tile] == Terrain::Fog
            && grid.distance(tile, self.home) >= min_dist
    }
}
