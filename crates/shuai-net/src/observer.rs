use std::cell::RefCell;
use std::collections::VecDeque;
use std::f32::consts::TAU;

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{CELLS, CHANNELS, Frame, GLOBALS, INPUTS};

/// Generals start at least this many steps apart in a game for two.
const HOME_DISTANCE: usize = 9;
/// Score-history lags shared by both players (`5 * 4 = 20` global features).
const LAGS: [usize; 5] = [1, 2, 5, 10, 25];
const MAX_LAG: usize = 25;
const FAR: u16 = u16::MAX;

/// One player's game for two, as far as that player can know it.
///
/// It only reads the player's own [`View`]s and moves. Hidden enemy state is never read;
/// fog priors and enemy city counts are inferred strictly from legal observations and public
/// score deltas.
#[derive(Debug, Clone)]
pub struct Observer {
    frame: Frame,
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

    /// Takes in the view of a later turn.
    #[expect(clippy::cast_precision_loss, reason = "city counts are small")]
    pub fn update(&mut self, view: &View) {
        let prev_turn = self.turn;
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
        if let Some(home) = general(1 - self.player) {
            self.enemy_home = Some(home);
        }

        let prev_enemy = self.enemy_scores.front().copied();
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

    /// Returns the opponent's general tile once seen.
    #[must_use]
    pub fn enemy_home(&self) -> Option<usize> {
        self.enemy_home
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

    fn is_mine(&self, tile: usize) -> bool {
        self.terrain[tile] == Terrain::Player(u8::from(self.player == 1))
    }

    fn is_enemy(&self, tile: usize) -> bool {
        self.terrain[tile] == Terrain::Player(u8::from(self.player == 0))
    }

    /// Returns whether the opponent's general may be on a tile.
    #[must_use]
    pub fn may_hide_general(&self, tile: usize) -> bool {
        if let Some(home) = self.enemy_home {
            return home == tile;
        }
        let grid = self.frame.grid();
        // Full-size 1v1 maps separate generals by >= 9; smaller boards can spawn closer.
        let min_dist = if grid.width.min(grid.height) >= 15 {
            HOME_DISTANCE
        } else {
            1
        };
        !self.is_seen[tile]
            && self.terrain[tile] == Terrain::Fog
            && grid.distance(tile, self.home) >= min_dist
    }

    fn fill_distances(
        &self,
        from: impl Iterator<Item = usize>,
        distances: &mut Vec<u16>,
        queue: &mut Vec<usize>,
    ) {
        distances.clear();
        distances.resize(self.armies.len(), FAR);
        queue.clear();
        queue.extend(from);
        for &tile in queue.iter() {
            distances[tile] = 0;
        }
        let mut position = 0;
        while let Some(&tile) = queue.get(position) {
            position += 1;
            let next_dist = distances[tile] + 1;
            for next in self.frame.grid().neighbors(tile) {
                let blocked =
                    matches!(self.terrain[next], Terrain::Mountain | Terrain::FogObstacle)
                        || self.is_city[next] && self.terrain[next] == Terrain::Empty;
                if distances[next] == FAR && !blocked {
                    distances[next] = next_dist;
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
    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "armies and turns fit f32; single pass over tiles avoids extra scratch reads"
    )]
    pub fn encode_for(&self, frame: &Frame, inputs: &mut [f32]) {
        #[derive(Default)]
        struct EncodeScratch {
            from_home: Vec<u16>,
            from_enemy: Vec<u16>,
            from_goal: Vec<u16>,
            fog_gen_prior: Vec<f32>,
            queue: Vec<usize>,
        }
        thread_local! {
            static SCRATCH: RefCell<EncodeScratch> = RefCell::new(EncodeScratch::default());
        }

        assert_eq!(frame.grid(), self.frame.grid());
        let expected = frame.tokens() * INPUTS;
        assert_eq!(inputs.len(), expected);
        inputs.fill(0.0);
        let size = self.armies.len();
        let grid = frame.grid();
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

        SCRATCH.with_borrow_mut(|scratch| {
            self.fill_distances(
                std::iter::once(self.home),
                &mut scratch.from_home,
                &mut scratch.queue,
            );
            self.fill_distances(
                (0..size).filter(|&tile| self.is_enemy(tile)),
                &mut scratch.from_enemy,
                &mut scratch.queue,
            );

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
                let has_seen_enemy = (0..size).any(|t| self.is_enemy(t));
                for tile in 0..size {
                    if !self.is_seen[tile] && self.terrain[tile] == Terrain::Fog {
                        unseen_fog += 1;
                    }
                    if !self.may_hide_general(tile) {
                        continue;
                    }
                    let d_home = f32::from(scratch.from_home[tile].min(64));
                    let open_neighbors = grid
                        .neighbors(tile)
                        .filter(|&n| {
                            !matches!(self.terrain[n], Terrain::Mountain | Terrain::FogObstacle)
                        })
                        .count() as f32;
                    let mut w = (0.5 + 0.25 * open_neighbors) * (1.0 + d_home / 16.0);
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
            self.fill_distances(
                goal_source.into_iter(),
                &mut scratch.from_goal,
                &mut scratch.queue,
            );

            let from_home = &scratch.from_home;
            let from_enemy = &scratch.from_enemy;
            let from_goal = &scratch.from_goal;
            let fog_gen_prior = &scratch.fog_gen_prior;
            let enemy_radius = enemy_total_land.sqrt().max(2.0);
            let unseen_density = (enemy_total_land / unseen_fog.max(1) as f32).clamp(0.0, 1.0);
            let nearest_enemy_home = (0..size)
                .filter(|&t| self.is_enemy(t) && from_home[t] < FAR)
                .map(|t| from_home[t])
                .min()
                .unwrap_or(FAR);
            let home_under_pressure = nearest_enemy_home <= 7;

            let near = |distance: u16| {
                if distance == FAR {
                    0.0
                } else {
                    1.0 / (1.0 + f32::from(distance) / 4.0)
                }
            };
            let flag = |condition: bool| f32::from(u8::from(condition));
            let is_end = |attack: Option<Attack>, tile| attack.is_some_and(|step| step.end == tile);

            for tile in 0..size {
                let slot = frame.slot(tile);
                let start = slot / CELLS * INPUTS + slot % CELLS * CHANNELS;
                let cell = &mut inputs[start..start + CHANNELS];
                let terrain = self.terrain[tile];
                let is_visible = self.is_visible[tile];
                let army_i = self.armies[tile];
                let army = army_i as f32;
                let mine = self.is_mine(tile);
                let enemy = self.is_enemy(tile);

                // 0..12: Spatial & Terrain
                cell[0] = 1.0;
                cell[1] = flag(mine);
                cell[2] = flag(enemy && is_visible);
                cell[3] = flag(is_visible && terrain == Terrain::Empty);
                cell[4] = flag(!is_visible);
                cell[5] = flag(!self.is_seen[tile]);
                cell[6] = flag(terrain == Terrain::Mountain);
                cell[7] = flag(terrain == Terrain::FogObstacle);
                cell[8] = flag(self.is_city[tile]);
                cell[9] = flag(self.home == tile);
                cell[10] = flag(self.enemy_home == Some(tile));
                cell[11] = flag(enemy && !is_visible);

                // 12..23: Multi-scale unclamped army features (distinguishes > 2000 & > 10000)
                if mine {
                    cell[12] = logarithm(army) / 10.0;
                    cell[13] = army / (army + 50.0);
                    cell[14] = army / (army + 1000.0);
                    cell[15] = (army / my_total_army).clamp(0.0, 1.0);
                    cell[16] = flag(army_i > 1);
                    cell[17] = flag(army_i > 2);
                } else if enemy && is_visible {
                    cell[18] = logarithm(army) / 10.0;
                    cell[19] = army / (army + 1000.0);
                    cell[20] = (army / enemy_total_army).clamp(0.0, 1.0);
                } else if enemy {
                    cell[21] = logarithm(army) / 10.0;
                } else {
                    cell[22] = logarithm(army) / 6.0;
                }

                // 23..36: Memory, Fog Priors, Distances, History & Border Geometry
                if self.is_seen[tile] {
                    cell[23] = logarithm((self.turn - self.seen_at[tile]) as f32) / 7.0;
                }
                cell[24] = flag(self.may_hide_general(tile));
                cell[25] = (fog_gen_prior[tile] * 20.0).min(1.0);
                cell[26] = if enemy && is_visible {
                    1.0
                } else if enemy {
                    0.85
                } else if terrain == Terrain::Fog {
                    let d_e = from_enemy[tile];
                    if d_e < FAR {
                        (-f32::from(d_e) / enemy_radius).exp()
                    } else if grid.distance(tile, self.home) >= 6 {
                        unseen_density
                    } else {
                        0.2 * unseen_density
                    }
                } else {
                    0.0
                };
                cell[27] = flag(self.is_exposed[tile]);
                cell[28] = near(from_home[tile]);
                cell[29] = near(from_enemy[tile]);
                cell[30] = near(from_goal[tile]);
                cell[31] = flag(self.moves[0].is_some_and(|step| step.start == tile));
                cell[32] = flag(is_end(self.moves[0], tile));
                cell[33] = flag(is_end(self.moves[1], tile));
                cell[34] = logarithm(self.changes[tile] as f32) / 8.0;
                let (r, c) = grid.position(tile);
                let border_dist = r.min(grid.height - 1 - r).min(c).min(grid.width - 1 - c);
                cell[35] = (border_dist as f32 / 12.0).min(1.0);

                // 36..52: Frame-aligned Directional Edges & Full/Half Action Outcomes (4 * 4)
                let around = frame.around(tile);
                for (dir, neighbor) in around.into_iter().enumerate() {
                    let base = 36 + dir * 4;
                    let Some(next) = neighbor else {
                        continue;
                    };
                    let next_terrain = self.terrain[next];
                    if matches!(next_terrain, Terrain::Mountain | Terrain::FogObstacle) {
                        continue;
                    }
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
                        cell[base] = if threatened {
                            -1.0
                        } else if next_mine {
                            0.5
                        } else {
                            1.0
                        };
                        // Full-move outcome (unclamped log-scale handles > 2000)
                        let full_move = army_i - 1;
                        cell[base + 1] = if next_mine {
                            logarithm((full_move + self.armies[next]) as f32) / 10.0
                        } else {
                            logarithm((full_move - est_def) as f32) / 10.0
                        };
                        // Half-move outcome
                        if army_i > 2 {
                            let half_move = army_i / 2;
                            cell[base + 2] = if next_mine {
                                logarithm((half_move + self.armies[next]) as f32) / 10.0
                            } else {
                                logarithm((half_move - est_def) as f32) / 10.0
                            };
                        }
                    } else if threatened {
                        cell[base] = -1.0;
                    } else {
                        cell[base] = 0.25;
                    }

                    // Target priority / home risk along this direction
                    cell[base + 3] = if self.enemy_home == Some(next) {
                        1.0
                    } else if next_enemy && self.is_city[next] {
                        0.8
                    } else if next_enemy && next_vis {
                        0.55
                    } else if next_enemy {
                        0.35
                    } else if self.is_city[next] && !next_mine {
                        0.3
                    } else if !next_mine {
                        0.15
                    } else if tile == self.home && home_under_pressure {
                        -0.5
                    } else if next == self.home && home_under_pressure {
                        0.6
                    } else {
                        0.0
                    };
                }
            }
        });

        let globals = self.globals();
        for token in inputs.as_chunks_mut::<INPUTS>().0 {
            token[CELLS * CHANNELS..].copy_from_slice(&globals);
        }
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
            logarithm(self.turn as f32) / 8.0,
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

/// Shrinks large numbers smoothly without clamping, preserving sign.
fn logarithm(number: f32) -> f32 {
    number.abs().ln_1p().copysign(number)
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::*;

    use super::*;
    use crate::TOKENS;

    /// What a player reads must not depend on anything that the fog hides.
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
}
