//! One side of a game: what it knows, and the moves that it compares.

use fastrand::Rng;
use serde::Serialize;
use shuai_net::{Belief, Frame, OpeningPlan, PASS, Plan, Thoughts, plan_move};
use shuai_sim::prelude::*;

use crate::SHARPNESS;
use crate::branch::{Branch, World, floats, lead};
use crate::odds::{move_chances, softmax_in_place};
use crate::purchase::purchase;
use crate::seat::Seat;
use crate::settings::Settings;

/// A move to compare.
#[derive(Clone)]
pub struct Choice {
    pub attack: Option<Attack>,
    pub chance: f32,
    /// The tiles that the stack visits after the move, last one first.
    pub route: Vec<usize>,
    /// The win estimates of its games: how many, their sum, and the sum of their squares.
    pub games: f32,
    pub sum: f32,
    pub squares: f32,
}

impl Choice {
    pub(crate) fn new(attack: Option<Attack>, chance: f32) -> Self {
        Self {
            attack,
            chance,
            route: Vec::new(),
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
    pub(crate) opening: Option<OpeningPlan>,
    pub(crate) rng: Rng,
    pub report: Report,
    /// Whether to keep the insight of each decision, which takes time.
    pub(crate) explains: bool,
    pub(crate) insight: Option<Insight>,
}

/// Why a side made its last move.
#[derive(Debug, Clone, Serialize)]
pub struct Insight {
    /// The chance to win after the move, unless a plan decided it.
    pub win: Option<f32>,
    /// How likely each tile is to hold the opponent's general. A plan does not guess it.
    pub general: Vec<f32>,
    /// The moves that it compared, best first. A plan has one.
    pub moves: Vec<Weighed>,
    /// The tiles that the army of a plan visits, from the one that it leaves first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub path: Vec<usize>,
}

impl From<Plan> for Insight {
    fn from(Plan { attack, path }: Plan) -> Self {
        Self {
            win: None,
            general: Vec::new(),
            moves: vec![Weighed {
                attack,
                chance: 1.0,
                prior: None,
                win: None,
            }],
            path,
        }
    }
}

/// A move, as its search saw it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Weighed {
    pub attack: Option<Attack>,
    /// How strongly the side prefers the move after the search.
    pub chance: f32,
    /// How much the network alone likes the move, if it was asked.
    pub prior: Option<f32>,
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
            opening,
            rng,
            report: Report::default(),
            explains: false,
            insight: None,
        }
    }

    /// Returns the move if the opening or a direct threat decides it.
    pub fn quick_choice(&mut self, view: &View) -> Option<Choice> {
        let plan = plan_move(&mut self.opening, view)?;
        let choice = Choice::new(plan.attack, 1.0);
        if self.explains {
            self.insight = Some(plan.into());
        }
        Some(choice)
    }

    /// Returns the moves to compare, best first.
    pub fn choices<N: Copy + Into<f32>>(&self, outputs: &[N]) -> Vec<Choice> {
        let frame = self.seat.observer.frame().clone();
        self.choices_multi(&[frame], &[outputs])
    }

    /// Returns the moves to compare, best first, averaging probabilities across multiple viewpoints.
    ///
    /// # Panics
    /// Panics if `view_outputs` is empty or an action code exceeds `u16::MAX`.
    pub fn choices_multi<N: Copy + Into<f32>>(
        &self,
        frames: &[Frame],
        view_outputs: &[&[N]],
    ) -> Vec<Choice> {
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
        // No position to play forward agrees with a game that is over.
        let is_decided = self.seat.observer.is_decided();
        choices.truncate(if is_decided { 1 } else { settings.candidates });
        choices.retain(|choice| choice.chance >= most * settings.least);
        if settings.purchases
            && !is_decided
            && let Some(mut route) = purchase(&self.seat)
        {
            route.reverse();
            let (start, end) = (route.pop(), route.pop());
            if let (Some(start), Some(end)) = (start, end) {
                let attack = Attack {
                    start,
                    end,
                    half: false,
                };
                // The policy hardly knows this move, so it starts with the least share.
                let mut choice = Choice::new(Some(attack), most * settings.least);
                choice.route = route;
                choices.push(choice);
            }
        }
        choices
    }

    /// Draws positions that this side cannot tell from the true one, with a belief
    /// that averages the given views.
    pub fn worlds_multi<N: Copy + Into<f32>>(
        &mut self,
        frames: &[Frame],
        view_outputs: &[&[N]],
        count: usize,
        truth: Option<&World>,
    ) -> Vec<World> {
        let mut worlds = Vec::with_capacity(count);
        let buffers: Vec<Vec<f32>> = view_outputs.iter().map(|out| floats(out)).collect();
        let slices: Vec<&[f32]> = buffers.iter().map(Vec::as_slice).collect();
        let belief = if self.settings.knows_all {
            None
        } else if frames.len() > 1 && slices.len() > 1 {
            Belief::from_multi_view(&self.seat.observer, frames, &slices)
        } else {
            Belief::new(&self.seat.observer, slices[0])
        };
        for _ in 0..count {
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
                prior: Some(choice.chance),
                win: (choice.games > 0.0).then(|| f32::midpoint(choice.mean(), 1.0)),
            })
            .collect();
        moves.sort_by(|one, other| other.chance.total_cmp(&one.chance));
        self.insight = Some(Insight {
            win: moves[0].win.or(Some(thoughts.win)),
            general: thoughts.general,
            moves,
            path: Vec::new(),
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
                    route: choice.route.clone(),
                    luck: seeds.map(Rng::with_seed),
                    growth: (self.settings.growth, lead(&world.game)),
                    value: 0.0,
                    trail: Vec::new(),
                });
            }
        }
        branches
    }
}
