//! What happens during one turn.

use crate::game::{Event, Game, Move, as_owner};
use crate::order::{Rank, execution_order};
use crate::view::Terrain;

/// Generals and owned cities grow every this many turns.
const RECRUIT_TURNS: u32 = 2;
/// Every owned tile grows every this many turns.
const FARM_TURNS: u32 = 50;
/// How many turns a game can last, at speed 1.
const MAX_TURNS: f64 = 50_000.0;
/// How many turns can pass without a move, at speed 1.
const MAX_IDLE_TURNS: f64 = 2_000.0;

impl Game {
    /// Plays one turn: at most one move per player, then growth.
    ///
    /// A finished game stays as it is.
    pub fn tick(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if self.winning_team.is_some() {
            return events;
        }
        let moves = self.take_moves();
        if moves.is_empty() {
            self.idle_turns += 1;
        } else {
            self.idle_turns = 0;
            self.execute(&moves, &mut events);
        }
        if self.turn > self.scaled(MAX_TURNS) || self.idle_turns > self.scaled(MAX_IDLE_TURNS) {
            self.time_out(&mut events);
        }
        self.turn += 1;
        self.grow();
        for player in 0..self.players.len() {
            if (self.players[player].surrender).is_some_and(|(_, expires)| expires == self.turn) {
                self.release_land(player);
            }
        }
        self.refresh_visibility();
        self.settle();
        events
    }

    /// Takes each player's first valid attack, dropping the invalid ones before it.
    fn take_moves(&mut self) -> Vec<Move> {
        let mut ranked = Vec::new();
        for offset in 0..self.players.len() {
            let player = if self.turn.is_multiple_of(2) {
                offset
            } else {
                self.players.len() - 1 - offset
            };
            while let Some((attack, index)) = self.players[player].queue.pop_front() {
                let attack_index = &mut self.players[player].attack_index;
                *attack_index = index.max(*attack_index);
                let step = Move {
                    player,
                    start: attack.start,
                    end: attack.end,
                    half: attack.half,
                    turn: self.turn,
                };
                if self.is_valid(step) {
                    let target = self.owner(step.end);
                    let rank = Rank {
                        defensive: target.is_some_and(|owner| self.are_allies(player, owner)),
                        attacks_general: self.is_general(step.end),
                        army: self.armies[step.start],
                    };
                    ranked.push((rank, step));
                    break;
                }
            }
        }
        execution_order(ranked)
    }

    fn execute(&mut self, moves: &[Move], events: &mut Vec<Event>) {
        let mut swapped = None;
        for (position, &step) in moves.iter().enumerate() {
            if swapped == Some(position) || self.owner(step.start) != Some(step.player) {
                continue;
            }
            self.moves.push(step);
            let answer = (moves.iter().enumerate().skip(position + 1))
                .find(|&(_, &answer)| self.captures_both_generals(step, answer));
            if let Some((position, &answer)) = answer {
                swapped = Some(position);
                self.moves.push(answer);
                self.swap_land(step, answer);
            } else {
                self.attack(step, events);
            }
        }
    }

    /// Returns the army a move takes from its source.
    fn moving_army(&self, step: Move) -> i32 {
        self.armies[step.start] - self.reserve(step)
    }

    /// Returns the army a move leaves behind.
    fn reserve(&self, step: Move) -> i32 {
        if step.half {
            (self.armies[step.start] + 1) / 2
        } else {
            1
        }
    }

    fn is_valid(&self, step: Move) -> bool {
        !self.players[step.player].dead
            && self.owner(step.start) == Some(step.player)
            && (self.terrain.get(step.end)).is_some_and(|&target| target != Terrain::Mountain)
            && self.grid.distance(step.start, step.end) == 1
            && match self.owner(step.end) {
                // One army can hand its tile to an ally, although nothing moves.
                Some(owner) if owner != step.player && self.are_allies(step.player, owner) => {
                    self.armies[step.start] > 0
                }
                _ => self.armies[step.start] > 1 && self.moving_army(step) > 0,
            }
    }

    fn attack(&mut self, step: Move, events: &mut Vec<Event>) {
        // Earlier moves of this turn may have taken the army this one relied on.
        let moving = self.moving_army(step).max(0);
        let target = self.owner(step.end);
        if let Some(owner) = target
            && self.are_allies(step.player, owner)
        {
            self.armies[step.start] -= moving;
            self.armies[step.end] += moving;
            if !self.is_general(step.end) && self.armies[step.start] > 0 {
                self.terrain[step.end] = as_owner(step.player);
            }
            return;
        }
        if moving == 0 {
            return;
        }
        let defending = self.armies[step.end];
        self.armies[step.start] -= moving;
        self.armies[step.end] = (defending - moving).abs();
        if let Some(owner) = target {
            self.players[step.player].destroyed[owner] += i64::from(moving.min(defending));
        }
        if moving > defending {
            let general_fell = self.is_general(step.end);
            self.terrain[step.end] = as_owner(step.player);
            if let Some(victim) = target.filter(|_| general_fell) {
                self.capture(victim, step.player);
                events.push(Event::Captured {
                    victim,
                    killer: step.player,
                });
            }
        }
    }

    /// Gives the victim's land to the killer at half its army.
    fn capture(&mut self, victim: usize, killer: usize) {
        for (terrain, army) in self.terrain.iter_mut().zip(&mut self.armies) {
            if *terrain == as_owner(victim) {
                *terrain = as_owner(killer);
                *army = halved(*army);
            }
        }
        self.cities.extend(self.players[victim].general.take());
        self.players[killer].has_kill = true;
        if !self.players[victim].dead {
            self.kill(victim);
        }
    }

    /// Returns whether two moves would each take the other player's general.
    fn captures_both_generals(&self, step: Move, answer: Move) -> bool {
        let captures = |step: Move, answer: Move| {
            let defending = if answer.start == step.end {
                self.reserve(answer)
            } else {
                self.armies[step.end]
            };
            self.is_valid(step)
                && self.is_general(step.end)
                && self.owner(step.end) == Some(answer.player)
                && !self.are_allies(step.player, answer.player)
                && self.moving_army(step) > defending
        };
        captures(step, answer) && captures(answer, step)
    }

    /// Swaps the land of two players who take each other's general on the same turn.
    fn swap_land(&mut self, step: Move, answer: Move) {
        let survivors = |step: Move, answer: Move| {
            let defending = if answer.start == step.end {
                self.reserve(answer)
            } else {
                self.armies[step.end]
            };
            self.moving_army(step) - defending
        };
        let (first_army, second_army) = (survivors(step, answer), survivors(answer, step));
        for step in [step, answer] {
            self.armies[step.start] = self.reserve(step);
        }
        for (terrain, army) in self.terrain.iter_mut().zip(&mut self.armies) {
            let new_owner = match *terrain {
                owner if owner == as_owner(step.player) => answer.player,
                owner if owner == as_owner(answer.player) => step.player,
                _ => continue,
            };
            *terrain = as_owner(new_owner);
            *army = halved(*army);
        }
        for (step, army) in [(step, first_army), (answer, second_army)] {
            self.armies[step.end] = army;
            self.players[step.player].general = Some(step.end);
        }
    }

    /// Leaves only the largest player alive.
    fn time_out(&mut self, events: &mut Vec<Event>) {
        let mut living = self.living_players(|_| true);
        let totals = self.totals();
        living.sort_by_key(|&player| (totals[player], player));
        living.pop();
        for player in living {
            self.exits.push((player, self.turn));
            self.kill(player);
            events.push(Event::TimedOut { player });
        }
    }

    fn grow(&mut self) {
        if self.turn.is_multiple_of(RECRUIT_TURNS) {
            for general in self.players.iter().filter_map(|player| player.general) {
                self.armies[general] += 1;
            }
            for &city in &self.cities {
                if let Terrain::Player(_) = self.terrain[city] {
                    self.armies[city] += 1;
                }
            }
        }
        if self.turn.is_multiple_of(FARM_TURNS) {
            for (terrain, army) in self.terrain.iter().zip(&mut self.armies) {
                if let Terrain::Player(_) = terrain {
                    *army += 1;
                }
            }
        }
    }
}

fn halved(army: i32) -> i32 {
    (army + 1) / 2
}
