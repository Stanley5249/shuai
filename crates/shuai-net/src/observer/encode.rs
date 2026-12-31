use std::cell::RefCell;
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::hint::select_unpredictable as select;
use std::sync::OnceLock;

use shuai_sim::prelude::Terrain;

use super::{ObservationSchema, Observer};
use crate::{CELLS, CHANNELS, Frame, GLOBALS, INPUTS, TOKENS};

/// Score-history lags shared by both players (`5 * 4 = 20` global features).
const LAGS: [usize; 5] = [1, 2, 5, 10, 25];
const FAR: u16 = u16::MAX;

impl Observer {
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
    /// Panics if `inputs` has another length.
    pub fn encode(&self, inputs: &mut [f32]) {
        self.encode_for(&self.frame, inputs);
    }

    /// Writes what the network reads using an alternate [`Frame`] over the same board grid.
    ///
    /// # Panics
    /// Panics if `frame.grid() != self.frame().grid()` or `inputs` has another length.
    pub fn encode_for(&self, frame: &Frame, inputs: &mut [f32]) {
        assert_eq!(inputs.len(), TOKENS * INPUTS);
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
    use super::*;
    use shuai_sim::prelude::Grid;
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
}
