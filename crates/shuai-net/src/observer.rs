use std::cell::RefCell;
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::hint::select_unpredictable as select;
use std::sync::OnceLock;

use shuai_sim::prelude::{Attack, Game, Position, Terrain, View};

use crate::{CELLS, CHANNELS, Frame, GLOBALS, INPUTS};

/// Generals start at least this many steps apart in a game for two.
const HOME_DISTANCE: usize = 9;
/// Score-history lags shared by both players (`5 * 4 = 20` global features).
const LAGS: [usize; 5] = [1, 2, 5, 10, 25];
const MAX_LAG: usize = 25;
const FAR: u16 = u16::MAX;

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

    fn fill_distances(
        frame: &Frame,
        blocked: &[bool],
        from: impl Iterator<Item = usize>,
        distances: &mut Vec<u16>,
        queue: &mut Vec<u16>,
    ) {
        distances.clear();
        distances.resize(blocked.len(), FAR);
        if frame.grid().width <= 32 && frame.grid().height < ROWS - 1 {
            return fill_rows(frame.grid().width, blocked, from, distances);
        }
        queue.clear();
        for tile in from {
            distances[tile] = 0;
            queue.push(u16::try_from(tile).expect("tile fits in u16"));
        }
        let mut position = 0;
        while let Some(&tile) = queue.get(position) {
            position += 1;
            let next_dist = distances[usize::from(tile)] + 1;
            for next in frame.around_raw(usize::from(tile)) {
                if next == u16::MAX {
                    continue;
                }
                let next_idx = usize::from(next);
                if distances[next_idx] == FAR && !blocked[next_idx] {
                    distances[next_idx] = next_dist;
                    queue.push(next);
                }
            }
        }
    }

    /// Writes what the network reads: [`INPUTS`] numbers for each token of [`Self::frame`].
    ///
    /// # Panics
    /// Panics if `inputs.len() != self.frame().tokens() * INPUTS`.
    pub fn encode(&self, inputs: &mut [f32]) {
        self.encode_for(&self.frame, inputs);
    }

    /// Writes what the network reads using an alternate [`Frame`] over the same board grid.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame().grid()` or `inputs.len() != frame.tokens() * INPUTS`.
    pub fn encode_for(&self, frame: &Frame, inputs: &mut [f32]) {
        assert_eq!(inputs.len(), frame.tokens() * INPUTS);
        inputs.fill(0.0);
        let globals = self.encode_each(
            frame,
            |value| value,
            |start, cell| inputs[start..][..CHANNELS].copy_from_slice(cell),
        );
        for token in inputs.as_chunks_mut::<INPUTS>().0 {
            token[CELLS * CHANNELS..].copy_from_slice(&globals);
        }
    }

    /// Passes the numbers of each cell to `put`, with the index of the first one in the inputs, and
    /// returns the numbers that end every token. Cells outside of the map are zero and do not come.
    ///
    /// Most numbers are computed for every tile and set to zero where they do not apply, because
    /// the games of a batch differ so much that a processor cannot predict the branches.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame().grid()`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "armies and turns fit f32, and one pass over the tiles writes all channels"
    )]
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "the processor often guesses these branches wrong"
    )]
    pub fn encode_each<T: Copy>(
        &self,
        frame: &Frame,
        map: impl Fn(f32) -> T,
        mut put: impl FnMut(usize, &[T; CHANNELS]),
    ) -> [f32; GLOBALS] {
        thread_local! {
            static SCRATCH: RefCell<Scratch> = RefCell::default();
        }

        assert_eq!(frame.grid(), self.frame.grid());
        let size = self.armies.len();
        let least_distance = self.effective_min_general_distance();
        let my_total_army = self
            .my_scores
            .front()
            .map_or(1.0, |&(army, _)| (army as f32).max(1.0));
        let (enemy_total_army, enemy_total_land) = self
            .enemy_scores
            .front()
            .map_or((1.0, 1.0), |&(army, land)| {
                ((army as f32).max(1.0), (land as f32).max(1.0))
            });
        let [zero, one, threat, own_edge, still_edge] = [0.0, 1.0, -1.0, 0.5, 0.25].map(&map);
        let flag = |is_set: bool| select(is_set, one, zero);
        let near = |distance: u16| {
            // The longest listed distance stands for one that does not exist.
            let listed = NEAR[usize::from(distance).min(NEAR.len() - 1)];
            let is_listed = usize::from(distance) < NEAR.len() - 1 || distance == FAR;
            map(if is_listed {
                listed
            } else {
                nearness(distance)
            })
        };

        SCRATCH.with_borrow_mut(|scratch| {
            let has_seen_enemy = self.fill_sides(scratch);
            Self::fill_distances(
                frame,
                &scratch.blocked,
                std::iter::once(self.home),
                &mut scratch.from_home,
                &mut scratch.queue,
            );
            if has_seen_enemy {
                Self::fill_distances(
                    frame,
                    &scratch.blocked,
                    (0..size).filter(|&tile| self.is_enemy(tile)),
                    &mut scratch.from_enemy,
                    &mut scratch.queue,
                );
            } else {
                scratch.from_enemy.clear();
                scratch.from_enemy.resize(size, FAR);
            }
            let (goal, unseen_fog) = self.guess_general(frame, least_distance, scratch);
            Self::fill_distances(
                frame,
                &scratch.blocked,
                goal.into_iter(),
                &mut scratch.from_goal,
                &mut scratch.queue,
            );

            let enemy_radius = enemy_total_land.sqrt().max(2.0);
            let unseen_density = (enemy_total_land / unseen_fog.max(1) as f32).clamp(0.0, 1.0);
            let (mut nearest_enemy, mut furthest) = (FAR, 0);
            for tile in 0..size {
                let is_enemy = self.is_enemy(tile);
                nearest_enemy = nearest_enemy.min(select(is_enemy, scratch.from_home[tile], FAR));
                let distance = scratch.from_enemy[tile];
                furthest = furthest.max(select(distance == FAR, 0, distance));
            }
            let is_pressed = nearest_enemy <= 7;
            scratch.enemy_reach.clear();
            (scratch.enemy_reach)
                .extend((0..=furthest).map(|steps| (-f32::from(steps) / enemy_radius).exp()));

            // What makes a tile worth a move to it, by the bits of [`Side::kind`].
            let worth: [T; 16] = std::array::from_fn(|kind| {
                let has = |bit: u8| kind & usize::from(bit) != 0;
                map(match (has(MINE), has(ENEMY), has(CITY), has(VISIBLE)) {
                    (true, ..) => 0.0,
                    (_, true, true, _) => 0.8,
                    (_, true, _, true) => 0.55,
                    (_, true, ..) => 0.35,
                    (_, _, true, _) => 0.3,
                    _ => 0.15,
                })
            });
            let (pressed_home, beside_home) = (map(0.6), map(-0.5));
            let sides = &scratch.sides[..=size];

            for tile in 0..size {
                let mut cell = [zero; CHANNELS];
                let mut set = |channel: usize, value: T| cell[channel] = value;
                let terrain = self.terrain[tile];
                let is_visible = self.is_visible[tile];
                let is_seen = self.is_seen[tile];
                let army_i = self.armies[tile];
                let army = army_i as f32;
                let mine = self.is_mine(tile);
                let enemy = self.is_enemy(tile);
                let is_fog = terrain == Terrain::Fog;

                // 0..12: Spatial & Terrain
                set(0, one);
                set(1, flag(mine));
                set(2, flag(enemy & is_visible));
                set(3, flag(is_visible & (terrain == Terrain::Empty)));
                set(4, flag(!is_visible));
                set(5, flag(!is_seen));
                set(6, flag(terrain == Terrain::Mountain));
                set(7, flag(terrain == Terrain::FogObstacle));
                set(8, flag(self.is_city[tile]));
                set(9, flag(tile == self.home));
                set(10, flag(self.enemy_home == Some(tile)));
                set(11, flag(enemy & !is_visible));

                // 12..23: Multi-scale unclamped army features (distinguishes > 2000 & > 10000)
                if mine {
                    set(12, map(logarithm_i32(army_i) / 10.0));
                    set(13, map(army / (army + 50.0)));
                    set(14, map(army / (army + 1000.0)));
                    set(15, map((army / my_total_army).clamp(0.0, 1.0)));
                    set(16, flag(army_i > 1));
                    set(17, flag(army_i > 2));
                } else if enemy && is_visible {
                    set(18, map(logarithm_i32(army_i) / 10.0));
                    set(19, map(army / (army + 1000.0)));
                    set(20, map((army / enemy_total_army).clamp(0.0, 1.0)));
                } else if enemy {
                    set(21, map(logarithm_i32(army_i) / 10.0));
                } else if army_i != 0 {
                    set(22, map(logarithm_i32(army_i) / 6.0));
                }

                // 23..36: Memory, Fog Priors, Distances, History & Border Geometry
                let age = select(is_seen, self.turn - self.seen_at[tile], 0);
                set(23, map(logarithm_u32(age) / 7.0));
                let home_distance = frame.distance(tile, self.home);
                let may_hide = !is_seen & is_fog & (home_distance >= least_distance);
                let is_guess = self.enemy_home.map_or(may_hide, |home| home == tile);
                set(24, flag(is_guess));
                set(25, map((scratch.prior[tile] * 20.0).min(1.0)));
                let from_enemy = scratch.from_enemy[tile];
                let reach = scratch.enemy_reach[usize::from(from_enemy.min(furthest))];
                let unseen = select(home_distance >= 6, unseen_density, 0.2 * unseen_density);
                let hidden = select(from_enemy == FAR, unseen, reach);
                let known = select(is_visible, 1.0, 0.85);
                set(26, map(select(enemy, known, select(is_fog, hidden, 0.0))));
                set(27, flag(self.is_exposed[tile]));
                set(28, near(scratch.from_home[tile]));
                set(29, near(from_enemy));
                set(30, near(scratch.from_goal[tile]));
                let [last, before] = self.moves;
                set(31, flag(last.is_some_and(|step| step.start == tile)));
                set(32, flag(last.is_some_and(|step| step.end == tile)));
                set(33, flag(before.is_some_and(|step| step.end == tile)));
                set(34, map(logarithm_i32(self.changes[tile]) / 8.0));
                set(35, map(frame.border_norm(tile)));

                // 36..52: Frame-aligned Directional Edges & Full/Half Action Outcomes (4 * 4)
                let around = frame.around_raw(tile);
                let can_move = mine && army_i > 1;
                for (base, neighbor) in (36..).step_by(4).zip(around) {
                    // The last side stands for the outside, which is as closed as a mountain.
                    let next = usize::from(neighbor).min(size);
                    let beside = sides[next];
                    let open = |value: T| select(beside.is_open, value, zero);
                    let next_mine = beside.kind & MINE != 0;
                    let quiet = select(can_move, select(next_mine, own_edge, one), still_edge);
                    // An adjacent lethal threat shows on movable own tiles too.
                    set(base, open(select(beside.threat > army_i, threat, quiet)));
                    if can_move {
                        // The log scale handles armies above 2000 without a limit.
                        let outcome = |moved: i32| map(logarithm_i32(moved + beside.change) / 10.0);
                        set(base + 1, open(outcome(army_i - 1)));
                        set(
                            base + 2,
                            open(select(army_i > 2, outcome(army_i / 2), zero)),
                        );
                    }
                    let value = worth[usize::from(beside.kind)];
                    let is_guarded = is_pressed & next_mine;
                    let value = select(is_guarded & (next == self.home), pressed_home, value);
                    let value = select(is_guarded & (tile == self.home), beside_home, value);
                    let value = select(self.enemy_home == Some(next), one, value);
                    set(base + 3, open(value));
                }
                put(frame.cell_offset(tile), &cell);
            }
        });
        self.globals()
    }

    /// Notes what each tile is to its neighbors, and returns whether the opponent has known land.
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "the processor often guesses these branches wrong"
    )]
    fn fill_sides(&self, scratch: &mut Scratch) -> bool {
        let mut has_seen_enemy = false;
        scratch.blocked.clear();
        scratch.sides.clear();
        for tile in 0..self.armies.len() {
            let terrain = self.terrain[tile];
            let (mine, enemy) = (self.is_mine(tile), self.is_enemy(tile));
            let (is_city, is_visible) = (self.is_city[tile], self.is_visible[tile]);
            let is_open = !matches!(terrain, Terrain::Mountain | Terrain::FogObstacle);
            (scratch.blocked).push(!is_open | (is_city & (terrain == Terrain::Empty)));
            has_seen_enemy |= enemy;
            let army = self.armies[tile];
            let defense = select(is_visible | enemy | is_city, army.max(0), 0);
            scratch.sides.push(Side {
                kind: (u8::from(mine) * MINE)
                    | (u8::from(enemy) * ENEMY)
                    | (u8::from(is_city) * CITY)
                    | (u8::from(is_visible) * VISIBLE),
                is_open,
                change: select(mine, army, -defense),
                threat: select(enemy & is_visible, army - 1, i32::MIN),
            });
        }
        scratch.sides.push(Side {
            kind: 0,
            is_open: false,
            change: 0,
            threat: i32::MIN,
        });
        has_seen_enemy
    }

    /// Fills in the chance of each tile to hide the opponent's general, and returns the best one
    /// and the number of tiles that were never in sight.
    #[expect(clippy::cast_precision_loss, reason = "neighbors are few")]
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "the processor often guesses these branches wrong"
    )]
    fn guess_general(
        &self,
        frame: &Frame,
        least_distance: usize,
        scratch: &mut Scratch,
    ) -> (Option<usize>, usize) {
        let size = self.armies.len();
        scratch.prior.clear();
        if let Some(home) = self.enemy_home {
            scratch.prior.resize(size, 0.0);
            scratch.prior[home] = 1.0;
            return (Some(home), 0);
        }
        let (mut unseen, mut sum) = (0, 0.0);
        let (mut best, mut most) = (None, 0.0);
        for tile in 0..size {
            let is_unseen = !self.is_seen[tile] & (self.terrain[tile] == Terrain::Fog);
            unseen += usize::from(is_unseen);
            let from_home = f32::from(scratch.from_home[tile].min(64));
            let open: u32 = (frame.around_raw(tile).into_iter())
                .map(|next| u32::from(scratch.sides[usize::from(next).min(size)].is_open))
                .sum();
            let from_enemy = scratch.from_enemy[tile];
            let pull = 1.0 + 3.0 / (1.0 + f32::from(from_enemy) / 4.0);
            let weight = (0.5 + 0.25 * open as f32)
                * (1.0 + from_home / 16.0)
                * select(from_enemy == FAR, 1.0, pull);
            let may_hide = is_unseen & (frame.distance(tile, self.home) >= least_distance);
            let weight = select(may_hide, weight, 0.0);
            scratch.prior.push(weight);
            sum += weight;
            if weight > most {
                (best, most) = (Some(tile), weight);
            }
        }
        if sum > 0.0 {
            for chance in &mut scratch.prior {
                *chance /= sum;
            }
        }
        (best, unseen)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "armies and turns fit cleanly in f32"
    )]
    fn globals(&self) -> [f32; GLOBALS] {
        let phase = (self.turn % 50) as f32 / 50.0;
        let past = |history: &VecDeque<(i64, u32)>, lag: usize| {
            let index = lag.min(history.len().saturating_sub(1));
            let (army, land) = history.get(index).copied().unwrap_or((1, 1));
            (army as f32, land as f32)
        };
        let (my_army, my_land) = past(&self.my_scores, 0);
        let (enemy_army, enemy_land) = past(&self.enemy_scores, 0);
        let my_cities = (0..self.armies.len())
            .filter(|&tile| self.is_city[tile] && self.is_mine(tile))
            .count() as f32;
        let known_enemy = (0..self.armies.len())
            .filter(|&tile| self.is_enemy(tile))
            .count() as f32;
        let grid = self.frame.grid();
        let last_half = self.moves[0].is_some_and(|step| step.half);

        let mut globals = [0.0; GLOBALS];
        globals[..24].copy_from_slice(&[
            (self.turn as f32 / 500.0).min(4.0),
            phase,
            (self.turn % 2) as f32,
            (TAU * phase).sin(),
            (TAU * phase).cos(),
            match self.schema {
                ObservationSchema::LegacyTurnLog => logarithm(self.turn as f32) / 8.0,
                ObservationSchema::SeatTiePriority => f32::from(u8::from(self.has_tie_priority())),
            },
            logarithm(my_army) / 10.0,
            logarithm(enemy_army) / 10.0,
            my_army / (my_army + 2000.0),
            enemy_army / (enemy_army + 2000.0),
            logarithm(my_land) / 7.0,
            logarithm(enemy_land) / 7.0,
            logarithm(my_army) - logarithm(enemy_army),
            logarithm(my_land) - logarithm(enemy_land),
            logarithm(my_army - enemy_army) / 10.0,
            logarithm(my_land - enemy_land) / 6.0,
            (my_cities / 10.0).min(3.0),
            (self.inferred_enemy_cities / 10.0).min(3.0),
            (known_enemy / enemy_land.max(1.0)).clamp(0.0, 1.0),
            f32::from(u8::from(self.enemy_home.is_some())),
            f32::from(u8::from(self.last_was_pass)),
            f32::from(u8::from(last_half)),
            grid.width.min(grid.height) as f32 / 24.0,
            grid.width.max(grid.height) as f32 / 24.0,
        ]);
        for (index, lag) in LAGS.into_iter().enumerate() {
            let (past_enemy_army, past_enemy_land) = past(&self.enemy_scores, lag);
            let (past_my_army, past_my_land) = past(&self.my_scores, lag);
            let base = 24 + index * 4;
            globals[base] = logarithm(enemy_army - past_enemy_army) / 8.0;
            globals[base + 1] = logarithm(enemy_land - past_enemy_land) / 5.0;
            globals[base + 2] = logarithm(my_army - past_my_army) / 8.0;
            globals[base + 3] = logarithm(my_land - past_my_land) / 5.0;
        }
        globals
    }
}

/// The bits of [`Side::kind`].
const MINE: u8 = 1;
const ENEMY: u8 = 2;
const CITY: u8 = 4;
const VISIBLE: u8 = 8;

/// What a tile is to the tiles next to it.
#[derive(Debug, Clone, Copy)]
struct Side {
    kind: u8,
    /// Whether the tile is no known or likely mountain.
    is_open: bool,
    /// What arriving armies gain or lose there.
    change: i32,
    /// The army that could leave it to attack, if the opponent holds it in sight.
    threat: i32,
}

/// Buffers of [`Observer::encode_each`], one value for each tile.
#[derive(Debug, Default)]
struct Scratch {
    blocked: Vec<bool>,
    /// One more side than tiles, for what is outside of the map.
    sides: Vec<Side>,
    from_home: Vec<u16>,
    from_enemy: Vec<u16>,
    from_goal: Vec<u16>,
    prior: Vec<f32>,
    queue: Vec<u16>,
    /// How likely the opponent holds a hidden tile, by the steps from its known land.
    enemy_reach: Vec<f32>,
}

/// Turns a distance into a number that is large nearby.
const fn nearness(distance: u16) -> f32 {
    1.0 / (1.0 + distance as f32 / 4.0)
}

/// The [`nearness`] of the distances on usual maps, and then 0.
static NEAR: [f32; 256] = {
    let mut near = [0.0; 256];
    let mut distance = 0;
    while distance < 255 {
        near[distance as usize] = nearness(distance);
        distance += 1;
    }
    near
};

/// Rows of the highest board that [`fill_rows`] takes, with an empty one on each side.
const ROWS: usize = 64;

/// For each byte of a row, no bits for the tiles that it has, and all bits for the others.
static ABSENT: [[u16; 8]; 256] = {
    let mut absent = [[FAR; 8]; 256];
    let mut tile = 0;
    while tile < 8 * 256 {
        if ((tile / 8) >> (tile % 8)) & 1 == 1 {
            absent[tile / 8][tile % 8] = 0;
        }
        tile += 1;
    }
    absent
};

/// Fills in the steps to the nearest source, for boards whose rows fit in 32 bits.
///
/// Each round moves the tiles that it just reached by one step, a whole row at a time.
fn fill_rows(
    width: usize,
    blocked: &[bool],
    from: impl Iterator<Item = usize>,
    distances: &mut [u16],
) {
    let height = blocked.len() / width;
    let (mut free, mut reached, mut next) = ([0_u32; ROWS], [0_u32; ROWS], [0_u32; ROWS]);
    let mut steps = [[[FAR; 8]; 4]; ROWS];
    for (row, tiles) in free[1..].iter_mut().zip(blocked.chunks_exact(width)) {
        for (column, &is_blocked) in tiles.iter().enumerate() {
            *row |= u32::from(!is_blocked) << column;
        }
    }
    for tile in from {
        let (row, bit) = (1 + tile / width, 1 << (tile % width));
        reached[row] |= bit;
        free[row] &= !bit;
    }
    let bytes = width.div_ceil(8);
    for distance in 0.. {
        let mut any = 0;
        for row in 1..=height {
            let here = reached[row];
            any |= here;
            for (steps, byte) in steps[row][..bytes].iter_mut().zip(here.to_le_bytes()) {
                for (step, absent) in steps.iter_mut().zip(ABSENT[usize::from(byte)]) {
                    *step &= absent | distance;
                }
            }
            let around = here << 1 | here >> 1 | reached[row - 1] | reached[row + 1];
            next[row] = free[row] & around;
            free[row] ^= next[row];
        }
        if any == 0 {
            break;
        }
        std::mem::swap(&mut reached, &mut next);
    }
    for (row, steps) in distances.chunks_exact_mut(width).zip(&steps[1..]) {
        row.copy_from_slice(&steps.as_flattened()[..width]);
    }
}

/// Shrinks large numbers smoothly without clamping, preserving sign.
fn logarithm(number: f32) -> f32 {
    number.abs().ln_1p().copysign(number)
}

const LOG_LUT_LEN: usize = 4096;

#[inline]
#[expect(clippy::cast_precision_loss, reason = "LUT indices are at most 4095")]
fn ln1p_lut() -> &'static [f32; LOG_LUT_LEN] {
    static LUT: OnceLock<Box<[f32; LOG_LUT_LEN]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = Box::new([0.0_f32; LOG_LUT_LEN]);
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = (i as f32).ln_1p();
        }
        table
    })
}

#[inline]
#[expect(clippy::cast_precision_loss, reason = "armies fit cleanly in f32")]
fn logarithm_i32(number: i32) -> f32 {
    let size = number.unsigned_abs() as usize;
    if size < LOG_LUT_LEN {
        let value = ln1p_lut()[size];
        select(number < 0, -value, value)
    } else {
        logarithm(number as f32)
    }
}

#[inline]
#[expect(clippy::cast_precision_loss, reason = "turns fit cleanly in f32")]
fn logarithm_u32(number: u32) -> f32 {
    let mag = number as usize;
    if mag < LOG_LUT_LEN {
        ln1p_lut()[mag]
    } else {
        (number as f32).ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::*;

    use super::*;
    use crate::TOKENS;

    /// What a player reads must not depend on anything that the fog hides.
    #[test]
    fn rows_of_bits_give_the_same_distances_as_a_queue() {
        let mut rng = fastrand::Rng::with_seed(5);
        let mut below = |limit: usize| rng.u32(..u32::try_from(limit).unwrap()) as usize;
        for case in 0..200 {
            let (width, height) = (1 + below(32), 1 + below(40));
            let grid = Grid { width, height };
            let blocked: Vec<bool> = (0..grid.size()).map(|_| below(10) < 3).collect();
            let sources: Vec<usize> = (0..case % 4).map(|_| below(grid.size())).collect();
            let mut expected = vec![FAR; grid.size()];
            let mut queue = VecDeque::from(sources.clone());
            for &tile in &sources {
                expected[tile] = 0;
            }
            while let Some(tile) = queue.pop_front() {
                for next in 0..grid.size() {
                    if grid.distance(tile, next) == 1 && !blocked[next] && expected[next] == FAR {
                        expected[next] = expected[tile] + 1;
                        queue.push_back(next);
                    }
                }
            }
            let mut actual = vec![FAR; grid.size()];
            fill_rows(width, &blocked, sources.into_iter(), &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn players_who_take_each_others_general_swap_homes() {
        let setup = random_map(&[1, 2], 3);
        let mut view = Game::new(&setup).unwrap().view(0, false);
        let mut observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        view.turn += 1;
        view.generals = vec![Some(setup.generals[1]), None];
        observer.update(&view);
        assert_eq!(observer.home, setup.generals[1]);
        assert_eq!(observer.enemy_home(), Some(setup.generals[0]));
    }

    #[test]
    fn a_taken_general_decides_the_game() {
        let setup = random_map(&[1, 2], 3);
        let mut view = Game::new(&setup).unwrap().view(0, false);
        let mut observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        assert!(!observer.is_decided());
        for (owner, decided) in [(1, false), (0, true)] {
            view.turn += 1;
            view.generals[1] = Some(setup.generals[1]);
            view.terrain[setup.generals[1]] = Terrain::Player(owner);
            observer.update(&view);
            assert_eq!(observer.is_decided(), decided);
        }
        view.terrain[setup.generals[1]] = Terrain::Player(1);
        view.terrain[setup.generals[0]] = Terrain::Player(1);
        observer.update(&view);
        assert!(observer.is_decided());
    }

    #[test]
    fn hidden_armies_do_not_change_what_a_player_reads() {
        let setup = random_map(&[1, 2], 3);
        let mut other = setup.clone();
        other.cities[0].army += 5;
        let read = |setup: &Setup| {
            let game = Game::new(setup).unwrap();
            assert!(!game.view(0, false).cities.contains(&setup.cities[0].tile));
            let view = game.view(0, false);
            let mut inputs = vec![0.0; TOKENS * INPUTS];
            let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
            observer.encode(&mut inputs);
            inputs
        };
        assert_eq!(read(&setup), read(&other));
    }

    #[test]
    fn public_scores_and_tile_armies_distinguish_above_2000() {
        let setup = random_map(&[1, 2], 3);
        let game = Game::new(&setup).unwrap();
        let home = setup.generals[0];
        let encode = |tile_army: i32, enemy_army: i64, enemy_land: u32| {
            let mut view = game.view(0, false);
            view.armies[home] = tile_army;
            let enemy = view.scores.iter_mut().find(|s| s.player == 1).unwrap();
            enemy.army = enemy_army;
            enemy.land = enemy_land;
            let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
            let mut inputs = vec![0.0; TOKENS * INPUTS];
            observer.encode(&mut inputs);
            assert!(inputs.iter().all(|x| x.is_finite()));
            inputs
        };
        let by_score = [50, 1_000, 2_000, 2_500, 4_000, 10_000].map(|a| encode(10, a, 20));
        for pair in by_score.windows(2) {
            assert_ne!(pair[0], pair[1]);
        }
        let by_tile = [500, 2_000, 2_500, 5_000, 12_000].map(|a| encode(a, 500, 20));
        for pair in by_tile.windows(2) {
            assert_ne!(pair[0], pair[1]);
        }
        assert_ne!(encode(10, 4_000, 21), by_score[4]);
    }

    #[test]
    fn directional_edges_encode_full_and_half_outcomes() {
        let setup: Setup = "A . B".parse().unwrap();
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..20 {
            game.tick();
        }
        let mut view = game.view(0, false);
        view.armies[0] = 10;
        view.armies[1] = 6;
        view.terrain[1] = Terrain::Player(1);
        let frame = Frame::new(view.grid).unwrap();
        let observer = Observer::new(&view, frame.clone()).unwrap();
        let mut inputs = vec![0.0; frame.tokens() * INPUTS];
        observer.encode(&mut inputs);

        let slot = frame.slot(0);
        let start = slot / CELLS * INPUTS + slot % CELLS * CHANNELS;
        let cell = &inputs[start..start + CHANNELS];
        // Direction 3 is right (tile 0 -> tile 1): full move (9 vs 6 -> +3), half move (5 vs 6 -> -1).
        let right = 36 + 3 * 4;
        assert!(cell[right] > 0.5);
        assert!(cell[right + 1] > 0.0, "full move captures");
        assert!(cell[right + 2] < 0.0, "half move does not capture");
        // Direction 2 is left (off board): all zeros.
        let left = 36 + 2 * 4;
        assert_eq!(&cell[left..left + 4], &[0.0; 4]);
    }

    #[test]
    fn observer_infers_enemy_city_count_from_even_turn_score_growth() {
        let setup: Setup = "A . . . . . . . . . B".parse().unwrap();
        let game = Game::new(&setup).unwrap();
        let mut view = game.view(0, false);
        let frame = Frame::new(view.grid).unwrap();
        let mut observer = Observer::new(&view, frame).unwrap();
        for turn in 1..=20 {
            view.turn = turn;
            if turn % 2 == 0 {
                // Simulate opponent owning general + 2 hidden cities (+3 army/even turn).
                for score in &mut view.scores {
                    if score.player == 1 {
                        score.army += 3;
                    }
                }
            }
            observer.update(&view);
        }
        assert!(
            observer.inferred_enemy_cities() > 1.8 && observer.inferred_enemy_cities() < 2.2,
            "inferred={}",
            observer.inferred_enemy_cities()
        );
    }

    #[test]
    fn observer_encodes_32x32_and_50x50_maps() {
        for side in [32, 50] {
            let grid = Grid {
                width: side,
                height: side,
            };
            let setup = Setup {
                grid,
                generals: vec![0, grid.size() - 1],
                teams: vec![1, 2],
                mountains: vec![side + 2],
                cities: vec![],
                neutrals: vec![],
                speed: 1.0,
            };
            let game = Game::new(&setup).unwrap();
            let view = game.view(0, false);
            let frame = Frame::new(grid).unwrap();
            let observer = Observer::new(&view, frame.clone()).unwrap();
            let mut inputs = vec![0.0; frame.tokens() * INPUTS];
            observer.encode(&mut inputs);
            assert!(inputs.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn the_actions_are_the_moves_that_the_game_accepts() {
        let setup = random_map(&[1, 2], 5);
        let mut game = Game::new(&setup).unwrap();
        let mut rng = fastrand::Rng::with_seed(5);
        let frame = Frame::random(setup.grid, &mut rng);
        let mut observer = Observer::new(&game.view(0, false), frame).unwrap();
        let mut moved = 0;
        for _ in 0..300 {
            let actions = observer.actions();
            let action = actions.get(usize::from(rng.u16(..)) % actions.len().max(1));
            let attack = action.map(|&action| observer.frame().attack(action.into()).unwrap());
            if let Some(attack) = attack {
                game.push_attack(0, attack, 1);
                moved += 1;
            }
            game.tick();
            observer.moved(attack);
            observer.update(&game.view(0, false));
        }
        assert_eq!(game.moves().len(), moved);
        assert!(moved > 200);
    }

    #[test]
    fn small_board_may_hide_general_does_not_mask_close_generals() {
        let setup: Setup = "A . . . .\n. . . . .\n. . . . B".parse().unwrap();
        let game = Game::new(&setup).unwrap();
        let view = game.view(0, false);
        let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
        assert!(observer.may_hide_general(setup.generals[1]));
    }

    #[test]
    fn directional_edge_preserves_threat_on_movable_own_tile_and_fogged_city_defense() {
        let setup: Setup = "A . B . .".parse().unwrap();
        let game = Game::new(&setup).unwrap();
        let mut view = game.view(0, false);
        view.armies[0] = 5;
        view.terrain[1] = Terrain::Player(1);
        view.armies[1] = 20;
        let frame = Frame::new(view.grid).unwrap();
        let observer = Observer::new(&view, frame.clone()).unwrap();
        let mut inputs = vec![0.0; frame.tokens() * INPUTS];
        observer.encode(&mut inputs);
        let slot = frame.slot(0);
        let cell = &inputs[slot / CELLS * INPUTS + slot % CELLS * CHANNELS..];
        let right = 36 + 3 * 4;
        assert!(
            cell[right] < 0.0,
            "movable tile facing stronger enemy must keep -1.0 threat signal"
        );
    }

    #[test]
    fn observation_schema_controls_globals_5_and_propagates_to_opponent() {
        let setup = random_map(&[1, 2], 7);
        let mut game = Game::new(&setup).unwrap();
        let frame = Frame::new(setup.grid).unwrap();
        let mut v2 = Observer::new(&game.view(0, false), frame.clone())
            .unwrap()
            .with_schema(ObservationSchema::LegacyTurnLog);
        let mut v3 = Observer::new(&game.view(0, false), frame.clone())
            .unwrap()
            .with_schema(ObservationSchema::SeatTiePriority);
        let mut v3_seat1 = Observer::new(&game.view(1, false), frame)
            .unwrap()
            .with_schema(ObservationSchema::SeatTiePriority);

        for turn in 0_u16..=4 {
            if turn > 0 {
                game.tick();
                v2.update(&game.view(0, false));
                v3.update(&game.view(0, false));
                v3_seat1.update(&game.view(1, false));
            }
            let (mut in_v2, mut in_v3, mut in_v3_1) = (
                vec![0.0; TOKENS * INPUTS],
                vec![0.0; TOKENS * INPUTS],
                vec![0.0; TOKENS * INPUTS],
            );
            v2.encode(&mut in_v2);
            v3.encode(&mut in_v3);
            v3_seat1.encode(&mut in_v3_1);

            let g5_v2 = in_v2[CELLS * CHANNELS + 5];
            let g5_v3 = in_v3[CELLS * CHANNELS + 5];
            let g5_v3_1 = in_v3_1[CELLS * CHANNELS + 5];
            let expected_turn_log = f32::from(turn).ln_1p() / 8.0;
            assert!((g5_v2 - expected_turn_log).abs() < 1e-6);
            assert_eq!(g5_v3, if turn % 2 == 0 { 1.0 } else { 0.0 });
            assert_eq!(g5_v3_1, if turn % 2 == 1 { 1.0 } else { 0.0 });
        }

        let opp = v2.with_min_general_distance(Some(2)).opponent(&game);
        assert_eq!(opp.schema(), ObservationSchema::LegacyTurnLog);
        assert_eq!(opp.min_general_distance, Some(2));
    }

    #[test]
    fn duplicate_same_turn_update_does_not_corrupt_history() {
        let setup = random_map(&[1, 2], 11);
        let mut game = Game::new(&setup).unwrap();
        let frame = Frame::new(setup.grid).unwrap();
        let mut clean = Observer::new(&game.view(0, false), frame.clone()).unwrap();
        let mut dup = Observer::new(&game.view(0, false), frame).unwrap();
        // Simulate Rollout::new calling Seat::from_view(turn 0) followed by watch(turn 0).
        dup.update(&game.view(0, false));
        game.tick();
        clean.update(&game.view(0, false));
        dup.update(&game.view(0, false));
        let (mut a, mut b) = (vec![0.0; TOKENS * INPUTS], vec![0.0; TOKENS * INPUTS]);
        clean.encode(&mut a);
        dup.encode(&mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn joined_land_allows_owned_city_and_blocks_neutral_city() {
        let setup: Setup = "A 50 . . . . . . . . B".parse().unwrap();
        let game = Game::new(&setup).unwrap();
        let mut view = game.view(0, false);
        let frame = Frame::new(view.grid).unwrap();
        let neutral_obs = Observer::new(&view, frame.clone()).unwrap();
        let neutral_joined = neutral_obs.joined_land();
        assert!(
            !neutral_joined[2],
            "neutral city must block enemy land reachability"
        );

        // Now mark tile 1 as an owned enemy city.
        view.terrain[1] = Terrain::Player(1);
        view.armies[1] = 10;
        let owned_obs = Observer::new(&view, frame).unwrap();
        let owned_joined = owned_obs.joined_land();
        assert!(
            owned_joined[2],
            "owned city must not block land reachability"
        );
    }

    #[test]
    fn min_general_distance_override_unmasks_close_curriculum_generals() {
        let grid = Grid {
            width: 17,
            height: 17,
        };
        let setup = Setup {
            grid,
            generals: vec![0, 3],
            teams: vec![1, 2],
            mountains: vec![],
            cities: vec![],
            neutrals: vec![],
            speed: 1.0,
        };
        let game = Game::new(&setup).unwrap();
        let view = game.view(0, false);
        let frame = Frame::new(view.grid).unwrap();
        let default_obs = Observer::new(&view, frame.clone()).unwrap();
        assert!(
            !default_obs.may_hide_general(setup.generals[1]),
            "default 17x17 board masks distance-3 general"
        );
        let close_obs = Observer::new(&view, frame)
            .unwrap()
            .with_min_general_distance(Some(2));
        assert!(
            close_obs.may_hide_general(setup.generals[1]),
            "explicit min_general_distance=2 must keep distance-3 general eligible"
        );
    }
}
