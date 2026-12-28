//! One side of a game: what it knows, and the moves that it compares.

use fastrand::Rng;
use serde::Serialize;
use shuai_net::{
    Belief, Frame, OpeningPlan, OpeningStep, PASS, Plan, Strategy, Style, Thoughts, plans,
    tactical_move,
};
use shuai_sim::prelude::*;

use crate::SHARPNESS;
use crate::branch::{Branch, Guide, World, floats, lead};
use crate::odds::{move_chances, softmax_in_place};
use crate::seat::Seat;
use crate::settings::Settings;

/// A move to compare.
#[derive(Clone)]
pub struct Choice {
    pub attack: Option<Attack>,
    pub guide: Guide,
    pub chance: f32,
    /// The win estimates of its games: how many, their sum, and the sum of their squares.
    pub games: f32,
    pub sum: f32,
    pub squares: f32,
}

impl Choice {
    pub(crate) fn new(attack: Option<Attack>, chance: f32) -> Self {
        Self {
            attack,
            guide: Guide::Policy,
            chance,
            games: 0.0,
            sum: 0.0,
            squares: 0.0,
        }
    }

    pub(crate) fn mean(&self) -> f32 {
        self.sum / self.games.max(1.0)
    }

    pub(crate) fn error(&self) -> f32 {
        let games = self.games.max(1.0);
        ((self.squares / games - self.mean().powi(2)).max(0.0) / games).sqrt()
    }

    pub(crate) fn worth(&self, temperature: f32) -> f32 {
        self.chance.max(1e-9).ln() + self.mean() / temperature
    }
}

/// One side of a running game.
pub struct Side {
    pub seat: Seat,
    pub(crate) settings: Settings,
    pub(crate) strategy: Strategy,
    pub(crate) opening: Option<OpeningPlan>,
    /// What is left of the plan that the last move belongs to.
    pub(crate) plan: Option<Plan>,
    pub(crate) rng: Rng,
    pub report: Report,
    /// Whether to keep the insight of each decision, which takes time.
    pub(crate) explains: bool,
    pub(crate) insight: Option<Insight>,
    /// Surviving rollout worlds from the winning move of the previous turn (when `reuse=true`).
    pub(crate) cached_worlds: Vec<World>,
}

/// Why a side made its last move.
#[derive(Debug, Clone, Serialize)]
pub struct Insight {
    /// The chance to win after the move.
    pub win: f32,
    /// How likely each tile is to hold the opponent's general.
    pub general: Vec<f32>,
    /// The moves that it compared, best first.
    pub moves: Vec<Weighed>,
}

/// A move, as its search saw it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Weighed {
    pub attack: Option<Attack>,
    /// How strongly the side prefers the move after the search.
    pub chance: f32,
    /// How much the network alone likes the move.
    pub prior: f32,
    /// The chance to win over the short games, if any tried the move.
    pub win: Option<f32>,
}

/// What the search did over a game.
#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Report {
    pub decisions: usize,
    /// Decisions that differ from the first candidate.
    pub changed: usize,
    /// Games played forward, over the candidates that stayed to the end.
    pub games: f32,
    /// Decisions that follow a plan.
    pub planned: usize,
    /// The sum of the win estimates gained over the first candidate.
    pub gain: f32,
    /// The sum of the standard errors of the first candidate.
    pub error: f32,
    /// Guessed positions, and those with the right general.
    pub worlds: usize,
    pub homes_found: usize,
    /// Turns that a live game reached before it took the last move.
    pub late: usize,
    /// Decisions whose elapsed wall-clock time exceeded the configured `deadline`.
    pub deadline_misses: usize,
    /// Rollout phases stopped early to respect the decision `deadline`.
    pub early_stops: usize,
}

/// A side that has to move, and the true position for a side that may read it.
pub struct Turn<'a> {
    pub side: &'a mut Side,
    pub view: View,
    pub truth: Option<&'a World>,
}

impl Side {
    /// Starts to decide for `seat`. The opening goes on until it is over or a threat comes.
    #[must_use]
    pub fn new(seat: Seat, settings: Settings, opening: Option<OpeningPlan>, rng: Rng) -> Self {
        Self {
            seat,
            settings,
            strategy: Strategy::new(Style {
                patience: settings.patience,
                strike: settings.strike,
                watch: settings.watch,
                ..Style::default()
            }),
            opening,
            plan: None,
            rng,
            report: Report::default(),
            explains: false,
            insight: None,
            cached_worlds: Vec::new(),
        }
    }

    /// Returns the move if the opening or a direct threat decides it.
    pub fn quick_choice(&mut self, view: &View) -> Option<Choice> {
        if let Some(attack) = tactical_move(view) {
            self.opening = None;
            return Some(Choice::new(Some(attack), 1.0));
        }
        match self.opening.as_mut()?.step(view) {
            OpeningStep::Move(attack) => Some(Choice::new(Some(attack), 1.0)),
            OpeningStep::Wait => Some(Choice::new(None, 1.0)),
            OpeningStep::Done => {
                self.opening = None;
                None
            }
        }
    }

    /// Returns the moves to compare, best first.
    pub fn choices<N: Copy + Into<f32>>(&mut self, view: &View, outputs: &[N]) -> Vec<Choice> {
        let settings = self.settings;
        let actions = self.seat.actions();
        let chances = move_chances(outputs, &actions, SHARPNESS);
        let mut choices: Vec<Choice> = (actions.iter().zip(chances))
            .map(|(&action, chance)| {
                let attack = if usize::from(action) == PASS {
                    None
                } else {
                    self.seat.observer.frame().attack(action.into())
                };
                Choice::new(attack, chance)
            })
            .collect();
        choices.sort_by(|a, b| b.chance.total_cmp(&a.chance));
        let most = choices[0].chance;
        // No position to play forward agrees with a game that is over.
        let is_decided = self.seat.observer.is_decided();
        choices.truncate(if is_decided { 1 } else { settings.candidates });
        choices.retain(|choice| choice.chance >= most * settings.least);
        if !settings.takes_advice && settings.plans == 0.0 {
            return choices;
        }
        let observer = &self.seat.observer;
        let thoughts = Thoughts::read(observer, &floats(outputs));
        if settings.takes_advice {
            let attack = self.strategy.choose(view, observer, &thoughts);
            let mut advice = Choice::new(attack, 1.001 * most);
            if settings.follows_advice {
                advice.guide = Guide::Strategy(self.strategy.clone());
            } else {
                choices.retain(|choice| choice.attack != attack);
            }
            choices.insert(0, advice);
        }
        if settings.plans > 0.0 {
            let current = (self.plan.take()).map(|plan| (plan, most));
            let new = (plans(view, observer, &thoughts).into_iter())
                .map(|plan| (plan, settings.plans * most));
            for (mut plan, chance) in current.into_iter().chain(new) {
                if let Some(attack) = plan.step(observer) {
                    let mut choice = Choice::new(Some(attack), chance);
                    choice.guide = Guide::Plan(plan);
                    choices.push(choice);
                }
            }
        }
        choices
    }

    /// Returns the moves to compare, best first, averaging probabilities across multiple viewpoints.
    ///
    /// # Panics
    /// Panics if `view_outputs` is empty or an action code exceeds `u16::MAX`.
    pub fn choices_multi<N: Copy + Into<f32>>(
        &mut self,
        view: &View,
        frames: &[Frame],
        view_outputs: &[&[N]],
    ) -> Vec<Choice> {
        if frames.len() <= 1 || view_outputs.len() <= 1 {
            return self.choices(view, view_outputs[0]);
        }
        let settings = self.settings;
        let base_actions = self.seat.actions();
        let attacks: Vec<Option<Attack>> = base_actions
            .iter()
            .map(|&action| {
                if usize::from(action) == PASS {
                    None
                } else {
                    self.seat.observer.frame().attack(action.into())
                }
            })
            .collect();
        let mut avg_chances = vec![0.0_f32; attacks.len()];
        let inv = 1.0 / view_outputs.len() as f32;
        for (frame, outputs) in frames.iter().zip(view_outputs) {
            let mapped: Vec<u16> = attacks
                .iter()
                .map(|attack| {
                    let code = attack.map_or(PASS, |a| frame.action(a).unwrap_or(PASS));
                    u16::try_from(code).expect("action code fits u16")
                })
                .collect();
            let chances = move_chances(outputs, &mapped, SHARPNESS);
            for (sum, p) in avg_chances.iter_mut().zip(chances) {
                *sum += p * inv;
            }
        }
        let mut choices: Vec<Choice> = attacks
            .into_iter()
            .zip(avg_chances)
            .map(|(attack, chance)| Choice::new(attack, chance))
            .collect();
        choices.sort_by(|a, b| b.chance.total_cmp(&a.chance));
        let most = choices[0].chance;
        let is_decided = self.seat.observer.is_decided();
        choices.truncate(if is_decided { 1 } else { settings.candidates });
        choices.retain(|choice| choice.chance >= most * settings.least);
        if !settings.takes_advice && settings.plans == 0.0 {
            return choices;
        }
        let observer = &self.seat.observer;
        let thoughts = Thoughts::read(observer, &floats(view_outputs[0]));
        if settings.takes_advice {
            let attack = self.strategy.choose(view, observer, &thoughts);
            let mut advice = Choice::new(attack, 1.001 * most);
            if settings.follows_advice {
                advice.guide = Guide::Strategy(self.strategy.clone());
            } else {
                choices.retain(|choice| choice.attack != attack);
            }
            choices.insert(0, advice);
        }
        if settings.plans > 0.0 {
            let current = (self.plan.take()).map(|plan| (plan, most));
            let new = (plans(view, observer, &thoughts).into_iter())
                .map(|plan| (plan, settings.plans * most));
            for (mut plan, chance) in current.into_iter().chain(new) {
                if let Some(attack) = plan.step(observer) {
                    let mut choice = Choice::new(Some(attack), chance);
                    choice.guide = Guide::Plan(plan);
                    choices.push(choice);
                }
            }
        }
        choices
    }

    /// Draws positions that this side cannot tell from the true one, optionally using multi-view
    /// belief super-resolution and belief-filtered reuse of surviving worlds from the previous turn.
    pub fn worlds_multi<N: Copy + Into<f32>>(
        &mut self,
        frames: &[Frame],
        view_outputs: &[&[N]],
        count: usize,
        truth: Option<&World>,
    ) -> Vec<World> {
        let mut worlds = Vec::with_capacity(count);
        if self.settings.reuse && !self.settings.knows_all && !self.cached_worlds.is_empty() {
            let observer = &self.seat.observer;
            let enemy = 1 - self.seat.player;
            // Filter cached continuation worlds against the latest real observation.
            let max_reuse = count / 2;
            for world in std::mem::take(&mut self.cached_worlds) {
                if worlds.len() >= max_reuse {
                    break;
                }
                let enemy_home = world.game.view(enemy, false).generals[enemy];
                let consistent_home = enemy_home.is_some_and(|h| observer.may_hide_general(h));
                if !consistent_home {
                    continue;
                }
                let seen = world.game.view(self.seat.player, false);
                let mut ok = world.game.turn() == observer.turn();
                if ok {
                    for tile in 0..seen.terrain.len() {
                        if observer.is_visible(tile)
                            && (seen.terrain[tile] != observer.remembered_terrain(tile)
                                || seen.armies[tile] != observer.remembered_army(tile))
                        {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let mut rebuilt = world;
                    rebuilt.seats[self.seat.player] = self.seat.clone();
                    worlds.push(rebuilt);
                }
            }
        }
        let need = count.saturating_sub(worlds.len());
        if need == 0 {
            return worlds;
        }
        let buffers: Vec<Vec<f32>> = view_outputs.iter().map(|out| floats(out)).collect();
        let slices: Vec<&[f32]> = buffers.iter().map(Vec::as_slice).collect();
        let belief = if self.settings.knows_all {
            None
        } else if frames.len() > 1 && slices.len() > 1 {
            Belief::from_multi_view(&self.seat.observer, frames, &slices)
        } else {
            Belief::new(&self.seat.observer, slices[0])
        };
        for _ in 0..need {
            let world = if let Some(belief) = &belief {
                let (game, opponent) = belief.sample(&mut self.rng);
                let mut seats = [self.seat.clone(), self.seat.opposite(opponent)];
                if self.seat.player == 1 {
                    seats.reverse();
                }
                World { game, seats }
            } else if let Some(truth) = truth.filter(|_| self.settings.knows_all) {
                World {
                    game: truth.game.clone(),
                    seats: truth.seats.clone(),
                }
            } else {
                break;
            };
            worlds.push(world);
        }
        worlds
    }

    /// Draws positions that this side cannot tell from the true one.
    pub fn worlds<N: Copy + Into<f32>>(
        &mut self,
        outputs: &[N],
        count: usize,
        truth: Option<&World>,
    ) -> Vec<World> {
        let frame = self.seat.observer.frame().clone();
        self.worlds_multi(&[frame], &[outputs], count, truth)
    }

    /// Keeps what the network and the search think of a position.
    pub(crate) fn explain<N: Copy + Into<f32>>(&mut self, outputs: &[N], choices: &[Choice]) {
        let thoughts = Thoughts::read(&self.seat.observer, &floats(outputs));
        let mut chances: Vec<f32> = (choices.iter())
            .map(|choice| choice.worth(self.settings.temperature))
            .collect();
        softmax_in_place(&mut chances);
        let mut moves: Vec<Weighed> = (choices.iter().zip(chances))
            .map(|(choice, chance)| Weighed {
                attack: choice.attack,
                chance,
                prior: choice.chance,
                win: (choice.games > 0.0).then(|| f32::midpoint(choice.mean(), 1.0)),
            })
            .collect();
        moves.sort_by(|one, other| other.chance.total_cmp(&one.chance));
        self.insight = Some(Insight {
            win: moves[0].win.unwrap_or(thoughts.win),
            general: thoughts.general,
            moves,
        });
    }

    /// Starts a game for each choice in each world, choice by choice.
    pub fn branches(&mut self, worlds: &[World], choices: &[Choice]) -> Vec<Branch> {
        let player = self.seat.player;
        let shared: Vec<[u64; 2]> = (worlds.iter())
            .map(|_| [0, 1].map(|_| self.rng.u64(..)))
            .collect();
        let mut branches = Vec::with_capacity(worlds.len() * choices.len());
        for choice in choices {
            for (world, &shared) in worlds.iter().zip(&shared) {
                let seeds = if self.settings.shares_luck {
                    shared
                } else {
                    [0, 1].map(|_| self.rng.u64(..))
                };
                branches.push(Branch {
                    game: world.game.clone(),
                    seats: world.seats.clone(),
                    forced: Some((player, choice.attack)),
                    guide: (player, choice.guide.clone()),
                    luck: seeds.map(Rng::with_seed),
                    growth: (self.settings.growth, lead(&world.game)),
                    value: 0.0,
                    trail: Vec::new(),
                    tick1: None,
                });
            }
        }
        branches
    }
}
