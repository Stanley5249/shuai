use std::cell::RefCell;
use std::collections::VecDeque;
use std::f32::consts::TAU;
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

    /// Iterates over the actions that the rules allow now, without the pass.
    pub fn actions(&self) -> impl Iterator<Item = usize> {
        (0..self.armies.len())
            .filter(|&tile| self.is_mine(tile) && self.armies[tile] > 1)
            .flat_map(move |tile| {
                let slot = self.frame.slot(tile);
                let open = move |next: Option<usize>| {
                    next.is_some_and(|next| self.terrain[next] != Terrain::Mountain)
                };
                (self.frame.around(tile).into_iter().enumerate())
                    .filter(move |&(_, next)| open(next))
                    .flat_map(move |(direction, _)| {
                        let action = slot * 8 + direction * 2;
                        // Half of two is one army, and so is all that can leave.
                        let halves = if self.armies[tile] > 2 { 2 } else { 1 };
                        action..action + halves
                    })
            })
    }

    /// Returns whether the rules allow a move now, as far as this player knows.
    #[must_use]
    pub fn can_play(&self, attack: Attack) -> bool {
        self.is_mine(attack.start)
            && self.armies[attack.start] > 1
            && self.terrain[attack.end] != Terrain::Mountain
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
        self.encode_mapped(frame, inputs, 0.0, |value| value);
    }

    /// Writes what the network reads, converting each written value through `map`.
    ///
    /// Unwritten slots stay `zero`, avoiding an intermediate `f32` buffer when targeting narrower
    /// device formats such as BF16.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame().grid()` or `inputs.len() != frame.tokens() * INPUTS`.
    pub fn encode_mapped<T: Copy>(
        &self,
        frame: &Frame,
        inputs: &mut [T],
        zero: T,
        map: impl Fn(f32) -> T,
    ) {
        assert_eq!(inputs.len(), frame.tokens() * INPUTS);
        inputs.fill(zero);
        let globals = self.encode_each(frame, &map, |index, value| inputs[index] = value);
        let globals = globals.map(map);
        for token in inputs.as_chunks_mut::<INPUTS>().0 {
            token[CELLS * CHANNELS..].copy_from_slice(&globals);
        }
    }

    /// Passes each number that a cell has to `put`, with its index in the inputs, and returns the
    /// numbers that end every token.
    ///
    /// No index comes twice, and what does not come is zero. This lets sparse formats skip the
    /// zeros, which are most of the inputs.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame().grid()`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "armies and turns fit f32; single pass over tiles avoids extra scratch reads"
    )]
    pub fn encode_each<T: Copy>(
        &self,
        frame: &Frame,
        map: impl Fn(f32) -> T,
        mut put: impl FnMut(usize, T),
    ) -> [f32; GLOBALS] {
        #[derive(Default)]
        struct EncodeScratch {
            blocked: Vec<bool>,
            from_home: Vec<u16>,
            from_enemy: Vec<u16>,
            from_goal: Vec<u16>,
            fog_gen_prior: Vec<f32>,
            queue: Vec<u16>,
            exp_lut: Vec<f32>,
        }
        thread_local! {
            static SCRATCH: RefCell<EncodeScratch> = RefCell::new(EncodeScratch::default());
        }

        assert_eq!(frame.grid(), self.frame.grid());
        let size = self.armies.len();
        let min_gen_dist = self.effective_min_general_distance();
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
        let zero = map(0.0);
        let one = map(1.0);
        let neg_one = map(-1.0);
        let half = map(0.5);
        let quarter = map(0.25);

        SCRATCH.with_borrow_mut(|scratch| {
            scratch.blocked.clear();
            scratch.blocked.reserve(size);
            let mut has_seen_enemy = false;
            for tile in 0..size {
                let terrain = self.terrain[tile];
                let is_blocked = matches!(terrain, Terrain::Mountain | Terrain::FogObstacle)
                    || (self.is_city[tile] && terrain == Terrain::Empty);
                scratch.blocked.push(is_blocked);
                if self.is_enemy(tile) {
                    has_seen_enemy = true;
                }
            }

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

            // Legal fog-general prior over candidate tiles.
            scratch.fog_gen_prior.clear();
            scratch.fog_gen_prior.resize(size, 0.0);
            let mut unseen_fog = 0_usize;
            let mut best_prior_tile = None;
            let mut best_prior_val = 0.0_f32;
            if let Some(eh) = self.enemy_home {
                scratch.fog_gen_prior[eh] = 1.0;
                best_prior_tile = Some(eh);
            } else {
                let mut gen_sum = 0.0_f32;
                for tile in 0..size {
                    if self.is_seen[tile] || self.terrain[tile] != Terrain::Fog {
                        continue;
                    }
                    unseen_fog += 1;
                    if frame.distance(tile, self.home) < min_gen_dist {
                        continue;
                    }
                    let d_home = f32::from(scratch.from_home[tile].min(64));
                    let mut open_neighbors = 0_u32;
                    for n in frame.around_raw(tile) {
                        if n != u16::MAX
                            && !matches!(
                                self.terrain[usize::from(n)],
                                Terrain::Mountain | Terrain::FogObstacle
                            )
                        {
                            open_neighbors += 1;
                        }
                    }
                    let mut w = (0.5 + 0.25 * open_neighbors as f32) * (1.0 + d_home / 16.0);
                    if has_seen_enemy {
                        let d_enemy = scratch.from_enemy[tile];
                        if d_enemy < FAR {
                            w *= 1.0 + 3.0 / (1.0 + f32::from(d_enemy) / 4.0);
                        }
                    }
                    scratch.fog_gen_prior[tile] = w;
                    gen_sum += w;
                    if w > best_prior_val {
                        best_prior_val = w;
                        best_prior_tile = Some(tile);
                    }
                }
                if gen_sum > 0.0 {
                    for val in &mut scratch.fog_gen_prior {
                        *val /= gen_sum;
                    }
                }
            }

            let goal_source = self.enemy_home.or(best_prior_tile);
            if goal_source.is_some() {
                Self::fill_distances(
                    frame,
                    &scratch.blocked,
                    goal_source.into_iter(),
                    &mut scratch.from_goal,
                    &mut scratch.queue,
                );
            } else {
                scratch.from_goal.clear();
                scratch.from_goal.resize(size, FAR);
            }

            let from_home = &scratch.from_home;
            let from_enemy = &scratch.from_enemy;
            let from_goal = &scratch.from_goal;
            let fog_gen_prior = &scratch.fog_gen_prior;
            let enemy_radius = enemy_total_land.sqrt().max(2.0);
            let unseen_density = (enemy_total_land / unseen_fog.max(1) as f32).clamp(0.0, 1.0);
            let nearest_enemy_home = if has_seen_enemy {
                (0..size)
                    .filter(|&t| self.is_enemy(t) && from_home[t] < FAR)
                    .map(|t| from_home[t])
                    .min()
                    .unwrap_or(FAR)
            } else {
                FAR
            };
            let home_under_pressure = nearest_enemy_home <= 7;

            // Precompute exact exp(-d / enemy_radius) only for distances that appear.
            scratch.exp_lut.clear();
            if has_seen_enemy {
                let mut max_fog_dist = 0_usize;
                for tile in 0..size {
                    if self.terrain[tile] == Terrain::Fog {
                        let d_e = from_enemy[tile];
                        if d_e < FAR {
                            max_fog_dist = max_fog_dist.max(usize::from(d_e));
                        }
                    }
                }
                if max_fog_dist > 0 {
                    scratch.exp_lut.reserve(max_fog_dist + 1);
                    for d in 0..=max_fog_dist {
                        scratch.exp_lut.push(
                            (-f32::from(u16::try_from(d).unwrap_or(FAR)) / enemy_radius).exp(),
                        );
                    }
                }
            }
            let exp_lut = &scratch.exp_lut;

            let near = |distance: u16| {
                if distance == FAR {
                    zero
                } else {
                    map(1.0 / (1.0 + f32::from(distance) / 4.0))
                }
            };
            let is_end = |attack: Option<Attack>, tile| attack.is_some_and(|step| step.end == tile);

            for tile in 0..size {
                let start = frame.cell_offset(tile);
                let mut set = |channel: usize, value: T| put(start + channel, value);
                let terrain = self.terrain[tile];
                let is_visible = self.is_visible[tile];
                let army_i = self.armies[tile];
                let army = army_i as f32;
                let mine = self.is_mine(tile);
                let enemy = self.is_enemy(tile);

                // 0..12: Spatial & Terrain
                set(0, one);
                if mine {
                    set(1, one);
                }
                if enemy && is_visible {
                    set(2, one);
                }
                if is_visible && terrain == Terrain::Empty {
                    set(3, one);
                }
                if !is_visible {
                    set(4, one);
                }
                if !self.is_seen[tile] {
                    set(5, one);
                }
                if terrain == Terrain::Mountain {
                    set(6, one);
                }
                if terrain == Terrain::FogObstacle {
                    set(7, one);
                }
                if self.is_city[tile] {
                    set(8, one);
                }
                if self.home == tile {
                    set(9, one);
                }
                if self.enemy_home == Some(tile) {
                    set(10, one);
                }
                if enemy && !is_visible {
                    set(11, one);
                }

                // 12..23: Multi-scale unclamped army features (distinguishes > 2000 & > 10000)
                if mine {
                    set(12, map(logarithm_i32(army_i) / 10.0));
                    set(13, map(army / (army + 50.0)));
                    set(14, map(army / (army + 1000.0)));
                    set(15, map((army / my_total_army).clamp(0.0, 1.0)));
                    if army_i > 1 {
                        set(16, one);
                    }
                    if army_i > 2 {
                        set(17, one);
                    }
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
                if self.is_seen[tile] {
                    let age = self.turn - self.seen_at[tile];
                    if age != 0 {
                        set(23, map(logarithm_u32(age) / 7.0));
                    }
                }
                let may_hide = if let Some(eh) = self.enemy_home {
                    eh == tile
                } else {
                    !self.is_seen[tile]
                        && terrain == Terrain::Fog
                        && frame.distance(tile, self.home) >= min_gen_dist
                };
                if may_hide {
                    set(24, one);
                }
                let prior = fog_gen_prior[tile];
                if prior != 0.0 {
                    set(25, map((prior * 20.0).min(1.0)));
                }
                if enemy && is_visible {
                    set(26, one);
                } else if enemy {
                    set(26, map(0.85));
                } else if terrain == Terrain::Fog {
                    let d_e = from_enemy[tile];
                    if d_e < FAR {
                        let v = exp_lut
                            .get(usize::from(d_e))
                            .copied()
                            .unwrap_or_else(|| (-f32::from(d_e) / enemy_radius).exp());
                        set(26, map(v));
                    } else if frame.distance(tile, self.home) >= 6 {
                        set(26, map(unseen_density));
                    } else {
                        set(26, map(0.2 * unseen_density));
                    }
                }
                if self.is_exposed[tile] {
                    set(27, one);
                }
                set(28, near(from_home[tile]));
                if has_seen_enemy {
                    set(29, near(from_enemy[tile]));
                }
                set(30, near(from_goal[tile]));
                if self.moves[0].is_some_and(|step| step.start == tile) {
                    set(31, one);
                }
                if is_end(self.moves[0], tile) {
                    set(32, one);
                }
                if is_end(self.moves[1], tile) {
                    set(33, one);
                }
                let change = self.changes[tile];
                if change != 0 {
                    set(34, map(logarithm_i32(change) / 8.0));
                }
                set(35, map(frame.border_norm(tile)));

                // 36..52: Frame-aligned Directional Edges & Full/Half Action Outcomes (4 * 4)
                let around = frame.around_raw(tile);
                for (dir, neighbor) in around.into_iter().enumerate() {
                    if neighbor == u16::MAX {
                        continue;
                    }
                    let next = usize::from(neighbor);
                    let next_terrain = self.terrain[next];
                    if matches!(next_terrain, Terrain::Mountain | Terrain::FogObstacle) {
                        continue;
                    }
                    let base = 36 + dir * 4;
                    let next_mine = self.is_mine(next);
                    let next_enemy = self.is_enemy(next);
                    let next_vis = self.is_visible[next];
                    let est_def = if next_mine {
                        0
                    } else if next_vis || next_enemy || self.is_city[next] {
                        self.armies[next].max(0)
                    } else {
                        0
                    };

                    // Edge type / threat: preserve adjacent lethal threat signal (-1.0) on movable
                    // own tiles too instead of masking it behind the positive move-availability flag.
                    let threatened = next_enemy && next_vis && self.armies[next] - 1 > army_i;
                    if mine && army_i > 1 {
                        set(
                            base,
                            if threatened {
                                neg_one
                            } else if next_mine {
                                half
                            } else {
                                one
                            },
                        );
                        // Full-move outcome (unclamped log-scale handles > 2000)
                        let full_move = army_i - 1;
                        set(
                            base + 1,
                            if next_mine {
                                map(logarithm_i32(full_move + self.armies[next]) / 10.0)
                            } else {
                                map(logarithm_i32(full_move - est_def) / 10.0)
                            },
                        );
                        // Half-move outcome
                        if army_i > 2 {
                            let half_move = army_i / 2;
                            set(
                                base + 2,
                                if next_mine {
                                    map(logarithm_i32(half_move + self.armies[next]) / 10.0)
                                } else {
                                    map(logarithm_i32(half_move - est_def) / 10.0)
                                },
                            );
                        }
                    } else if threatened {
                        set(base, neg_one);
                    } else {
                        set(base, quarter);
                    }

                    // Target priority / home risk along this direction
                    set(
                        base + 3,
                        if self.enemy_home == Some(next) {
                            one
                        } else if next_enemy && self.is_city[next] {
                            map(0.8)
                        } else if next_enemy && next_vis {
                            map(0.55)
                        } else if next_enemy {
                            map(0.35)
                        } else if self.is_city[next] && !next_mine {
                            map(0.3)
                        } else if !next_mine {
                            map(0.15)
                        } else if tile == self.home && home_under_pressure {
                            map(-0.5)
                        } else if next == self.home && home_under_pressure {
                            map(0.6)
                        } else {
                            zero
                        },
                    );
                }
            }
        });

        self.globals()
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

/// Rows of the highest board that [`fill_rows`] takes, with an empty one on each side.
const ROWS: usize = 64;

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
    for (row, tiles) in free[1..].iter_mut().zip(blocked.chunks_exact(width)) {
        for (column, &is_blocked) in tiles.iter().enumerate() {
            *row |= u32::from(!is_blocked) << column;
        }
    }
    for tile in from {
        distances[tile] = 0;
        let (row, bit) = (1 + tile / width, 1 << (tile % width));
        reached[row] |= bit;
        free[row] &= !bit;
    }
    for distance in 1.. {
        let mut any = 0;
        for row in 1..=height {
            let here = reached[row];
            let around = here << 1 | here >> 1 | reached[row - 1] | reached[row + 1];
            let mut new = free[row] & around;
            next[row] = new;
            free[row] ^= new;
            any |= new;
            while new != 0 {
                distances[(row - 1) * width + new.trailing_zeros() as usize] = distance;
                new &= new - 1;
            }
        }
        if any == 0 {
            return;
        }
        std::mem::swap(&mut reached, &mut next);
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
    let mag = number.unsigned_abs() as usize;
    if mag < LOG_LUT_LEN {
        let val = ln1p_lut()[mag];
        if number < 0 { -val } else { val }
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
            let actions: Vec<usize> = observer.actions().collect();
            let action = actions.get(usize::from(rng.u16(..)) % actions.len().max(1));
            let attack = action.map(|&action| observer.frame().attack(action).unwrap());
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
