use std::cell::RefCell;
use std::collections::VecDeque;
use std::f32::consts::TAU;

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::{CELLS, CHANNELS, Frame, GLOBALS, INPUTS, TOKENS};

/// Generals start at least this many steps apart in a game for two.
const HOME_DISTANCE: usize = 9;
/// How long ago the scores that the network compares with today's were.
const LAGS: [usize; 7] = [1, 2, 5, 10, 25, 50, 100];
const FAR: u16 = u16::MAX;

/// One player's game for two, as far as that player can know it.
///
/// It only reads the player's own [`View`]s and moves.
#[derive(Debug, Clone)]
pub struct Observer {
    frame: Frame,
    player: usize,
    turn: u32,
    /// The last known terrain. Tiles never seen stay `Fog` or `FogObstacle`.
    terrain: Vec<Terrain>,
    /// The last known armies, with the growth since then.
    armies: Vec<i32>,
    is_city: Vec<bool>,
    is_visible: Vec<bool>,
    is_seen: Vec<bool>,
    /// The turn on which each tile was last in sight.
    seen_at: Vec<u32>,
    /// The tiles that the opponent's known land has had in sight.
    is_exposed: Vec<bool>,
    /// How each army in sight changed since the last turn.
    changes: Vec<i32>,
    home: usize,
    enemy_home: Option<usize>,
    /// The last moves, newest first.
    moves: [Option<Attack>; 2],
    /// The opponent's army and land on past turns, newest first.
    enemy_scores: VecDeque<(i64, u32)>,
    score: (i64, u32),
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
            enemy_scores: VecDeque::with_capacity(LAGS[LAGS.len() - 1] + 1),
            score: (0, 0),
        };
        observer.update(view);
        observer.changes.fill(0);
        Some(observer)
    }

    /// Takes in the view of a later turn.
    pub fn update(&mut self, view: &View) {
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
                self.terrain[tile] = enemy;
                let recruits = self.is_city[tile] || self.enemy_home == Some(tile);
                self.armies[tile] += farmed + if recruits { recruited } else { 0 };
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
        for score in &view.scores {
            if score.player == self.player {
                self.score = (score.army, score.land);
            } else {
                self.enemy_scores.truncate(LAGS[LAGS.len() - 1]);
                self.enemy_scores.push_front((score.army, score.land));
            }
        }
    }

    /// Remembers the move that the player made, or that it made none.
    pub fn moved(&mut self, attack: Option<Attack>) {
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
        match self.enemy_home {
            Some(home) => home == tile,
            None => {
                !self.is_seen[tile]
                    && self.terrain[tile] == Terrain::Fog
                    && self.frame.grid().distance(tile, self.home) >= HOME_DISTANCE
            }
        }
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

    /// Writes what the network reads: [`INPUTS`] numbers for each token.
    ///
    /// # Panics
    /// Panics if `inputs` has another length.
    #[expect(
        clippy::cast_precision_loss,
        reason = "armies and turns are small enough for f32"
    )]
    pub fn encode(&self, inputs: &mut [f32]) {
        #[derive(Default)]
        struct EncodeScratch {
            from_home: Vec<u16>,
            from_enemy: Vec<u16>,
            from_goal: Vec<u16>,
            queue: Vec<usize>,
        }
        thread_local! {
            static SCRATCH: RefCell<EncodeScratch> = RefCell::new(EncodeScratch::default());
        }

        assert_eq!(inputs.len(), TOKENS * INPUTS);
        inputs.fill(0.0);
        let size = self.armies.len();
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
            self.fill_distances(
                self.enemy_home.into_iter(),
                &mut scratch.from_goal,
                &mut scratch.queue,
            );
            let from_home = &scratch.from_home;
            let from_enemy = &scratch.from_enemy;
            let from_goal = &scratch.from_goal;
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
                let slot = self.frame.slot(tile);
                let start = slot / CELLS * INPUTS + slot % CELLS * CHANNELS;
                let cell = &mut inputs[start..start + CHANNELS];
                let terrain = self.terrain[tile];
                let is_visible = self.is_visible[tile];
                let army = self.armies[tile] as f32;
                cell[0] = 1.0;
                cell[3] = flag(is_visible && terrain == Terrain::Empty);
                cell[4] = flag(!is_visible);
                cell[5] = flag(!self.is_seen[tile]);
                cell[6] = flag(terrain == Terrain::Mountain);
                cell[7] = flag(terrain == Terrain::FogObstacle);
                cell[8] = flag(self.is_city[tile]);
                cell[9] = flag(self.home == tile);
                cell[10] = flag(self.enemy_home == Some(tile));
                if self.is_mine(tile) {
                    cell[1] = 1.0;
                    cell[11] = logarithm(army) / 5.0;
                    cell[12] = (army / 50.0).min(10.0);
                    cell[13] = flag(army > 1.0);
                    cell[14] = (army / 8.0).min(1.0);
                } else if self.is_enemy(tile) && is_visible {
                    cell[2] = 1.0;
                    cell[15] = logarithm(army) / 5.0;
                    cell[16] = (army / 50.0).min(10.0);
                    cell[17] = (army / 8.0).min(1.0);
                } else if self.is_enemy(tile) {
                    cell[19] = 1.0;
                    cell[20] = logarithm(army) / 5.0;
                } else {
                    cell[18] = army / 50.0;
                }
                if self.is_seen[tile] {
                    cell[21] = logarithm((self.turn - self.seen_at[tile]) as f32) / 6.0;
                }
                cell[22] = flag(self.may_hide_general(tile));
                cell[23] = flag(self.is_exposed[tile]);
                cell[24] = near(from_home[tile]);
                cell[25] = near(from_enemy[tile]);
                cell[26] = near(from_goal[tile]);
                cell[27] = flag(self.moves[0].is_some_and(|step| step.start == tile));
                cell[28] = flag(is_end(self.moves[0], tile));
                cell[29] = flag(is_end(self.moves[1], tile));
                let change = logarithm(self.changes[tile] as f32) / 5.0;
                cell[if self.is_mine(tile) { 31 } else { 30 }] = change;
            }
        });
        let globals = self.globals();
        for token in inputs.as_chunks_mut::<INPUTS>().0 {
            token[CELLS * CHANNELS..].copy_from_slice(&globals);
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "armies and turns are small enough for f32"
    )]
    fn globals(&self) -> [f32; GLOBALS] {
        let phase = (self.turn % 50) as f32 / 50.0;
        let (army, land) = (self.score.0 as f32, self.score.1 as f32);
        let past = |lag: usize| {
            let index = lag.min(self.enemy_scores.len().saturating_sub(1));
            let (army, land) = self.enemy_scores.get(index).copied().unwrap_or((1, 1));
            (army as f32, land as f32)
        };
        let (enemy_army, enemy_land) = past(0);
        let known = (0..self.armies.len()).filter(|&tile| self.is_enemy(tile));
        let grid = self.frame.grid();
        let mut globals = [0.0; GLOBALS];
        globals[..17].copy_from_slice(&[
            (self.turn as f32 / 500.0).min(4.0),
            phase,
            (self.turn % 2) as f32,
            (TAU * phase).sin(),
            (TAU * phase).cos(),
            logarithm(self.turn as f32) / 7.0,
            logarithm(army) / 7.0,
            logarithm(enemy_army) / 7.0,
            land / 200.0,
            enemy_land / 200.0,
            logarithm(army) - logarithm(enemy_army),
            logarithm(land) - logarithm(enemy_land),
            ((army - enemy_army) / 200.0).clamp(-5.0, 5.0),
            (land - enemy_land) / 50.0,
            grid.width.min(grid.height) as f32 / 24.0,
            grid.width.max(grid.height) as f32 / 24.0,
            f32::from(u8::from(self.enemy_home.is_some())),
        ]);
        for (index, lag) in LAGS.into_iter().enumerate() {
            let (past_army, past_land) = past(lag);
            globals[17 + index] = ((enemy_army - past_army) / 50.0).clamp(-10.0, 10.0);
            globals[24 + index] = (enemy_land - past_land) / 25.0;
        }
        globals[31] = known.count() as f32 / enemy_land.max(1.0);
        globals
    }
}

/// Shrinks large numbers and keeps their sign.
fn logarithm(number: f32) -> f32 {
    number.abs().ln_1p().copysign(number)
}

#[cfg(test)]
mod tests {
    use shuai_sim::prelude::*;

    use super::*;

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
    fn public_scores_distinguish_large_armies_and_land_under_fog() {
        let setup = random_map(&[1, 2], 3);
        let game = Game::new(&setup).unwrap();
        let encode = |army, land| {
            let mut view = game.view(0, false);
            let enemy = view.scores.iter_mut().find(|s| s.player == 1).unwrap();
            enemy.army = army;
            enemy.land = land;
            let observer = Observer::new(&view, Frame::new(setup.grid).unwrap()).unwrap();
            let mut inputs = vec![0.0; TOKENS * INPUTS];
            observer.encode(&mut inputs);
            assert!(inputs.iter().all(|x| x.is_finite()));
            inputs
        };
        let scores = [50, 1_000, 2_000, 4_000].map(|army| encode(army, 20));
        for pair in scores.windows(2) {
            assert_ne!(pair[0], pair[1]);
        }
        assert_ne!(encode(4_000, 21), scores[3]);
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
}
