//! Follows guesses of the hidden position from tick to tick.
//!
//! [`Belief`](shuai_net::Belief) draws every position from the present view alone. A particle is
//! such a position that also has a past. The policy moves the opponent in it, what the player then
//! sees tells how well the particle explains the game, and small errors are repaired. Nothing here
//! reads the true position.

use fastrand::Rng;
use shuai_net::Belief;
use shuai_sim::prelude::*;

use super::{SHARPNESS, World};
use crate::bf16::Bf16;
use crate::ppo::move_chances;
use crate::practice::tick_with_moves;
use crate::seat::Seat;

/// Moves of the opponent to try in each particle, likeliest first, and as many again in sight.
const TRIED: usize = 12;
/// What an error of one army in sight costs, in nats.
const ARMY_COST: f32 = 0.5;
/// What a tile with the wrong owner costs, in armies.
const OWNER_COST: f32 = 4.0;
/// The most that one tile can cost, in armies.
const TILE_LIMIT: f32 = 8.0;

pub struct Particle {
    pub game: Game,
    pub opponent: Seat,
    /// The log of its weight.
    weight: f32,
    /// The log of the network's last chance of its general.
    home: f32,
}

/// Draws a new guess that agrees with the present view.
fn guess(belief: &Belief<'_>, seat: &Seat, weight: f32, rng: &mut Rng) -> Particle {
    let (game, opponent) = belief.sample(rng);
    let home = home_chance(belief, &game, 1 - seat.player);
    Particle {
        game,
        opponent: seat.opposite(opponent),
        weight,
        home,
    }
}

pub fn start(belief: &Belief<'_>, seat: &Seat, count: usize, rng: &mut Rng) -> Vec<Particle> {
    (0..count).map(|_| guess(belief, seat, 0.0, rng)).collect()
}

fn home_chance(belief: &Belief<'_>, game: &Game, enemy: usize) -> f32 {
    let home = game.view(enemy, false).generals[enemy];
    (home.map_or(0.0, |home| belief.home_chance(home)))
        .max(1e-6)
        .ln()
}

/// Weighs the particles by what the network learned about the general since the last tick.
pub fn weigh_homes(particles: &mut [Particle], belief: &Belief<'_>) {
    for one in particles {
        let home = home_chance(belief, &one.game, one.opponent.player);
        one.weight += home - one.home;
        one.home = home;
    }
}

/// Returns how far the view in a particle is from the real one, in armies.
#[expect(clippy::cast_precision_loss, reason = "armies are small")]
fn error(guess: &View, real: &View) -> f32 {
    let mut error = 0.0;
    for tile in 0..real.terrain.len() {
        if matches!(real.terrain[tile], Terrain::Fog | Terrain::FogObstacle) {
            continue;
        }
        let owner = f32::from(u8::from(guess.terrain[tile] != real.terrain[tile]));
        let army = guess.armies[tile].abs_diff(real.armies[tile]) as f32;
        error += (OWNER_COST * owner + army).min(TILE_LIMIT);
    }
    let score = |view: &View| {
        let one = view.scores.iter().find(|one| one.player != real.player);
        one.map_or((0, 0), |one| (one.army, i64::from(one.land)))
    };
    let ((army, land), (real_army, real_land)) = (score(guess), score(real));
    error
        + OWNER_COST * (land - real_land).unsigned_abs().min(4) as f32
        + (army - real_army).unsigned_abs().min(8) as f32
}

impl Particle {
    /// Plays the tick that led to the `real` view, in which the player made the move `own`.
    ///
    /// Returns `false` if nothing can explain the view.
    pub fn follow(
        &mut self,
        own: Option<Attack>,
        outputs: &[Bf16],
        real: &View,
        rng: &mut Rng,
    ) -> bool {
        let enemy = self.opponent.player;
        let actions = self.opponent.actions();
        let chances = move_chances(outputs, &actions, SHARPNESS);
        let frame = self.opponent.observer.frame();
        let mut moves: Vec<(Option<Attack>, f32)> = (actions.iter().zip(chances))
            .map(|(&action, chance)| (frame.attack(action.into()), chance))
            .collect();
        moves.sort_by(|a, b| b.1.total_cmp(&a.1));
        let is_seen = |tile: usize| {
            !matches!(
                real.terrain[tile],
                Terrain::Fog | Terrain::FogObstacle | Terrain::Mountain
            )
        };
        let rest = moves.split_off(TRIED.min(moves.len()));
        moves.extend(
            (rest.into_iter())
                .filter(|(attack, _)| {
                    attack.is_some_and(|one| is_seen(one.start) || is_seen(one.end))
                })
                .take(TRIED),
        );
        // The sum of the weights of all moves is what this particle expected of the view.
        let mut sum = 0.0;
        let mut best: Option<(Game, Option<Attack>, f32)> = None;
        for (attack, chance) in moves {
            let mut game = self.game.clone();
            let mut both = [own; 2];
            both[enemy] = attack;
            let executed = tick_with_moves(&mut game, both)[enemy];
            if game.winning_team().is_some() {
                continue;
            }
            let error = error(&game.view(real.player, false), real);
            // A floor on the chance allows for an opponent with other habits.
            let weight = (chance + 1e-3) * (-ARMY_COST * error).max(-60.0).exp();
            sum += weight;
            if rng.f32() * sum < weight {
                best = Some((game, executed, error));
            }
        }
        let Some((game, executed, error)) = best else {
            return false;
        };
        self.weight += sum.max(1e-30).ln();
        self.game = game;
        if error > 0.0 && !self.repair(real, rng) {
            return false;
        }
        self.opponent.observer.moved(executed);
        self.opponent.update(&self.game);
        true
    }

    /// Changes the position until it agrees with the view and the leaderboard.
    fn repair(&mut self, real: &View, rng: &mut Rng) -> bool {
        let enemy = self.opponent.player;
        let owner = |player: usize| Terrain::Player(u8::from(player == 1));
        let full = self.game.view(enemy, true);
        let (Some(home), Some(own_home)) = (full.generals[enemy], real.generals[real.player])
        else {
            return false;
        };
        if real.generals[enemy].is_some_and(|seen| seen != home) {
            return false;
        }
        let is_hidden =
            |tile: usize| matches!(real.terrain[tile], Terrain::Fog | Terrain::FogObstacle);
        if !is_hidden(home) && real.terrain[home] != owner(enemy) {
            return false;
        }
        let (mut terrain, mut armies, mut cities) = (full.terrain, full.armies, full.cities);
        for tile in 0..terrain.len() {
            if !is_hidden(tile) {
                terrain[tile] = real.terrain[tile];
                armies[tile] = real.armies[tile];
            } else if terrain[tile] == owner(real.player) {
                // Our own land is never hidden.
                terrain[tile] = Terrain::Empty;
                armies[tile] = 0;
            }
        }
        cities.retain(|&city| is_hidden(city) || real.cities.contains(&city));
        for &city in &real.cities {
            if !cities.contains(&city) {
                cities.push(city);
            }
        }
        let Some(score) = real.scores.iter().find(|one| one.player == enemy) else {
            return false;
        };
        let count =
            |terrain: &[Terrain]| terrain.iter().filter(|&&one| one == owner(enemy)).count();
        // Land first: weak tiles go, and neighbors of the opponent's land come.
        let mut land = count(&terrain);
        while land > score.land as usize {
            let weakest = (0..terrain.len())
                .filter(|&tile| is_hidden(tile) && tile != home && terrain[tile] == owner(enemy))
                .min_by_key(|&tile| (armies[tile], rng.u32(..)));
            let Some(tile) = weakest else { return false };
            terrain[tile] = Terrain::Empty;
            armies[tile] = 0;
            land -= 1;
        }
        while land < score.land as usize {
            let next = (0..terrain.len())
                .filter(|&tile| {
                    is_hidden(tile)
                        && terrain[tile] == Terrain::Empty
                        && !cities.contains(&tile)
                        && (real.grid.neighbors(tile)).any(|near| terrain[near] == owner(enemy))
                })
                .min_by_key(|_| rng.u32(..));
            let Some(tile) = next else { return false };
            terrain[tile] = owner(enemy);
            armies[tile] = 1;
            land += 1;
        }
        // Then the army, on the tiles that hold most of what is hidden.
        let mut hidden: Vec<usize> = (0..terrain.len())
            .filter(|&tile| is_hidden(tile) && terrain[tile] == owner(enemy))
            .collect();
        hidden.sort_by_key(|&tile| -armies[tile]);
        let total: i64 = (0..terrain.len())
            .filter(|&tile| terrain[tile] == owner(enemy))
            .map(|tile| i64::from(armies[tile]))
            .sum();
        let mut missing = i32::try_from(score.army - total).unwrap_or(0);
        for &tile in &hidden {
            if missing >= 0 {
                break;
            }
            let taken = (armies[tile] - 1).clamp(0, -missing);
            armies[tile] -= taken;
            missing += taken;
        }
        match hidden.first() {
            Some(&largest) => armies[largest] += missing.max(0),
            None if missing != 0 => return false,
            None => {}
        }
        let mut generals = [own_home; 2];
        generals[enemy] = home;
        self.game = Game::resume(Position {
            grid: real.grid,
            turn: real.turn,
            terrain,
            armies,
            cities,
            generals,
        });
        true
    }
}

/// Draws the particles again by their weights.
///
/// New guesses take the places of a `renewal` share on average, which keeps rare threats possible.
/// They fill all places if no particle is left.
pub fn renew(
    particles: &[Particle],
    count: usize,
    renewal: f32,
    belief: &Belief<'_>,
    seat: &Seat,
    rng: &mut Rng,
) -> Vec<Particle> {
    let fresh = (0..count).filter(|_| rng.f32() < renewal).count();
    let mut kept = Vec::with_capacity(count);
    if !particles.is_empty() {
        let picks = draw(particles, count - fresh, rng);
        kept.extend(picks.into_iter().map(|index| Particle {
            game: particles[index].game.clone(),
            opponent: particles[index].opponent.clone(),
            weight: 0.0,
            home: particles[index].home,
        }));
    }
    while kept.len() < count {
        kept.push(guess(belief, seat, 0.0, rng));
    }
    kept
}

/// Returns `count` indices in proportion to the weights, with as few repeats as possible.
fn draw(particles: &[Particle], count: usize, rng: &mut Rng) -> Vec<usize> {
    let most = (particles.iter().map(|one| one.weight)).fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = (particles.iter())
        .map(|one| (one.weight - most).exp())
        .collect();
    let step = weights.iter().sum::<f32>() / count.max(1) as f32;
    let mut at = rng.f32() * step;
    let (mut index, mut sum) = (0, weights[0]);
    (0..count)
        .map(|_| {
            while sum < at && index + 1 < weights.len() {
                index += 1;
                sum += weights[index];
            }
            at += step;
            index
        })
        .collect()
}

/// Returns worlds from the particles for a search by the player in `seat`.
pub fn worlds(particles: &[Particle], seat: &Seat, count: usize, rng: &mut Rng) -> Vec<World> {
    // A few worlds should not all come from the first particles.
    let mut picks = draw(particles, count, rng);
    rng.shuffle(&mut picks);
    (picks.into_iter())
        .map(|index| {
            let one = &particles[index];
            let mut seats = [seat.clone(), one.opponent.clone()];
            if seat.player == 1 {
                seats.reverse();
            }
            World {
                game: one.game.clone(),
                seats,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::BOARD_OUTPUTS;
    use crate::ppo::Start;

    /// Plays random moves and checks that particles never disagree with what the player sees.
    #[test]
    fn particles_agree_with_the_view_and_the_leaderboard() {
        let outputs = vec![Bf16::default(); BOARD_OUTPUTS];
        let numbers = vec![0.0; BOARD_OUTPUTS];
        for seed in 0..6 {
            let mut rng = Rng::with_seed(seed);
            let Start {
                mut game,
                mut seats,
                ..
            } = Start::new(seed, 1.0, 0.0);
            let player = usize::try_from(seed % 2).unwrap();
            let belief = Belief::new(&seats[player].observer, &numbers).unwrap();
            let mut particles = start(&belief, &seats[player], 8, &mut rng);
            for _ in 0..60 {
                let moves = [0, 1].map(|one: usize| {
                    let actions = seats[one].actions();
                    let action = actions[rng.usize(..actions.len())];
                    seats[one].observer.frame().attack(action.into())
                });
                let executed = tick_with_moves(&mut game, moves);
                if game.winning_team().is_some() {
                    break;
                }
                for (seat, attack) in seats.iter_mut().zip(executed) {
                    seat.observer.moved(attack);
                    seat.update(&game);
                }
                let real = game.view(player, false);
                particles.retain_mut(|one| one.follow(moves[player], &outputs, &real, &mut rng));
                for one in &particles {
                    let guess = one.game.view(player, false);
                    assert!(error(&guess, &real) < 0.5, "seed {seed} turn {}", real.turn);
                }
                let belief = Belief::new(&seats[player].observer, &numbers).unwrap();
                particles = renew(&particles, 8, 0.1, &belief, &seats[player], &mut rng);
                assert_eq!(particles.len(), 8);
            }
        }
    }
}
