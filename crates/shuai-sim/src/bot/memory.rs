use std::collections::VecDeque;

use crate::grid::Grid;
use crate::view::{Terrain, View};

/// Generals start at least this many steps apart in a game for two.
const HOME_DISTANCE: usize = 9;

/// What one player has seen so far of a game for two, with the fog filled in from
/// earlier turns.
#[derive(Debug, Clone)]
pub struct Memory {
    /// The turn of the last view.
    turn: u32,
    grid: Grid,
    /// The last known terrain. Tiles never seen stay `Fog` or `FogObstacle`.
    pub terrain: Vec<Terrain>,
    /// The last known armies, with the growth since then.
    pub armies: Vec<i32>,
    is_city: Vec<bool>,
    /// The viewer's general.
    pub home: usize,
    /// An opponent's general, once it was seen.
    enemy_home: Option<usize>,
}

impl Memory {
    /// Starts from the first view, or returns `None` if it does not show the general.
    pub fn new(view: &View) -> Option<Self> {
        Some(Self {
            turn: view.turn,
            grid: view.grid,
            terrain: view.terrain.clone(),
            armies: view.armies.clone(),
            is_city: vec![false; view.grid.size()],
            home: view.generals[view.player]?,
            enemy_home: None,
        })
    }

    pub fn update(&mut self, view: &View) {
        let count = |every: u32| (view.turn / every - self.turn / every).cast_signed();
        let (recruited, farmed) = (count(2), count(50));
        self.turn = view.turn;
        for (tile, &terrain) in view.terrain.iter().enumerate() {
            if !matches!(terrain, Terrain::Fog | Terrain::FogObstacle) {
                self.terrain[tile] = terrain;
                self.armies[tile] = view.armies[tile];
                self.is_city[tile] = false;
            } else if matches!(self.terrain[tile], Terrain::Player(_)) {
                // Our own land is never hidden, so the opponent took what is.
                self.terrain[tile] = Terrain::Player(u8::from(view.player == 0));
                let recruits = self.is_city[tile] || self.enemy_home == Some(tile);
                self.armies[tile] += farmed + if recruits { recruited } else { 0 };
            }
        }
        for &city in &view.cities {
            self.is_city[city] = true;
        }
        let seen = view
            .generals
            .iter()
            .enumerate()
            .find_map(|(player, home)| home.filter(|_| player != view.player));
        if seen.is_some() {
            self.enemy_home = seen;
        } else if let Some(home) = self.enemy_home
            && view.is_mine(home)
        {
            self.enemy_home = None;
        }
    }

    fn is_mine(&self, tile: usize, player: usize) -> bool {
        self.terrain[tile] == Terrain::Player(u8::try_from(player).unwrap_or(u8::MAX))
    }

    pub fn is_enemy(&self, tile: usize, player: usize) -> bool {
        matches!(self.terrain[tile], Terrain::Player(_)) && !self.is_mine(tile, player)
    }

    /// Whether an army can walk here without paying for a neutral city.
    pub fn is_open(&self, tile: usize) -> bool {
        match self.terrain[tile] {
            Terrain::Mountain | Terrain::FogObstacle => false,
            Terrain::Empty => !self.is_city[tile],
            Terrain::Fog | Terrain::Player(_) => true,
        }
    }

    /// Returns the steps from the nearest of some tiles to every tile, or `usize::MAX`.
    pub fn distances(&self, from: impl IntoIterator<Item = usize>) -> Vec<usize> {
        let mut distances = vec![usize::MAX; self.grid.size()];
        let mut queue: VecDeque<usize> = from.into_iter().collect();
        for &tile in &queue {
            distances[tile] = 0;
        }
        while let Some(tile) = queue.pop_front() {
            for next in self.grid.neighbors(tile) {
                if distances[next] == usize::MAX && self.is_open(next) {
                    distances[next] = distances[tile] + 1;
                    queue.push_back(next);
                }
            }
        }
        distances
    }

    /// Returns where the opponent's general is, or probably is.
    ///
    /// It can only be on a tile never seen. The likely ones are close to the opponent's
    /// known land and far from the viewer's general.
    pub fn likely_enemy_home(&self, player: usize) -> Option<usize> {
        if self.enemy_home.is_some() {
            return self.enemy_home;
        }
        let from_home = self.distances([self.home]);
        let enemy: Vec<usize> = (0..self.grid.size())
            .filter(|&tile| self.is_enemy(tile, player))
            .collect();
        let from_enemy = self.distances(enemy.iter().copied());
        (0..self.grid.size())
            .filter(|&tile| {
                self.terrain[tile] == Terrain::Fog
                    && from_home[tile] != usize::MAX
                    && self.grid.distance(tile, self.home) >= HOME_DISTANCE
            })
            .max_by_key(|&tile| {
                let from_all = enemy.iter().map(|&land| self.grid.distance(land, tile));
                let mean = from_all.sum::<usize>().checked_div(enemy.len());
                let nearest = from_enemy[tile].min(self.grid.size());
                from_home[tile].cast_signed()
                    - mean.map_or(0, |mean| (mean + 10 * nearest).cast_signed())
            })
    }
}
