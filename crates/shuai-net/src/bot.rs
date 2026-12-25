use std::sync::Arc;

use shuai_sim::prelude::{Attack, Bot, Roster, View};

use crate::{
    Answer, Evaluator, Frame, INPUTS, Network, Observer, OpeningPlan, OpeningStep, PASS, TOKENS,
    is_safe_move, strategy, tactical_move,
};

/// Plays a whole game for two with a network, backed by the proven opening planner and
/// exact tactical kill/defense checks.
///
/// It makes no move in a game that is too large for the network or has more players.
#[derive(Debug, Clone)]
pub struct Shuai {
    network: Arc<Network>,
    evaluator: Option<Arc<dyn Evaluator>>,
    observer: Option<Observer>,
    opening: Option<OpeningPlan>,
    planned_opening: bool,
    strategy: strategy::Strategy,
    mode: Mode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Standard,
    Raw,
    Search,
    Hybrid,
}

/// What a network thinks of a player's position.
#[derive(Debug, Clone, PartialEq)]
pub struct Thoughts {
    /// The chance that the player wins.
    pub win: f32,
    /// How likely each tile is to hold the opponent's general.
    pub general: Vec<f32>,
    /// The moves the player can make and how likely each one is, best first. `None` is to
    /// make no move.
    pub moves: Vec<(Option<Attack>, f32)>,
}

impl Shuai {
    /// Starts Shuai for one game (proven optimal opening + exact tactics + neural network).
    #[must_use]
    pub fn new(network: Arc<Network>) -> Self {
        Self {
            network,
            evaluator: None,
            observer: None,
            opening: None,
            planned_opening: false,
            strategy: strategy::Strategy::default(),
            mode: Mode::Standard,
        }
    }

    /// Replaces the forward-pass evaluator (for example, a Tenstorrent inference backend)
    /// while keeping the CPU [`Network`] as the reference weights and metadata source.
    #[must_use]
    pub fn with_evaluator(mut self, evaluator: Arc<dyn Evaluator>) -> Self {
        self.evaluator = Some(evaluator);
        self
    }

    /// Starts a pure-network instance without the opening planner or tactical overrides.
    #[must_use]
    pub fn raw(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Raw,
            ..Self::new(network)
        }
    }

    /// Ranks legal moves with belief- and value-guided multi-step search over the network.
    #[must_use]
    pub fn search(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Search,
            ..Self::new(network)
        }
    }

    /// Combines the Verus-proved optimal opening with belief- and value-guided multi-step search.
    #[must_use]
    pub fn hybrid(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Hybrid,
            ..Self::new(network)
        }
    }

    /// Offers a network as the bot `shuai`.
    pub fn join(roster: &mut Roster, network: Arc<Network>) {
        roster.add("shuai", move || Box::new(Self::new(Arc::clone(&network))));
    }

    /// Returns what the network thinks after it sees another turn.
    ///
    /// Returns `None` in a game that it cannot play. [`Bot::watch`] must follow with the
    /// move that the player made, unless the game ends here.
    pub fn think(&mut self, view: &View) -> Option<Thoughts> {
        self.observe(view);
        self.evaluate(view).map(|(_, thoughts)| thoughts)
    }

    fn evaluator(&self) -> &dyn Evaluator {
        self.evaluator
            .as_deref()
            .unwrap_or_else(|| self.network.as_ref())
    }

    fn evaluate(&self, view: &View) -> Option<(Vec<f32>, Thoughts)> {
        let observer = self.observer.as_ref()?;
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        let outputs = self.evaluator().forward(&inputs);
        let answer = Answer::new(&outputs);

        let actions: Vec<usize> = observer.actions().chain([PASS]).collect();
        let chances = softmax(
            actions
                .iter()
                .map(|&action| answer.action(action))
                .collect(),
        );
        let mut moves: Vec<_> = (actions.iter().zip(chances))
            .map(|(&action, chance)| (observer.frame().attack(action), chance))
            .collect();
        moves.sort_by(|(_, one), (_, other)| other.total_cmp(one));

        let logits = (0..view.grid.size()).map(|tile| {
            if observer.may_hide_general(tile) {
                answer.general(observer.frame().slot(tile))
            } else {
                f32::NEG_INFINITY
            }
        });
        let thoughts = Thoughts {
            win: 1.0 / (1.0 + (-answer.win()).exp()),
            general: softmax(logits.collect()),
            moves,
        };
        Some((outputs, thoughts))
    }

    fn observe(&mut self, view: &View) {
        if let Some(observer) = &mut self.observer {
            observer.update(view);
        } else {
            self.observer = Frame::new(view.grid).and_then(|frame| Observer::new(view, frame));
        }
    }

    fn moved(&mut self, attack: Option<Attack>) {
        if let Some(observer) = &mut self.observer {
            observer.moved(attack);
        }
    }

    fn choose(&mut self, view: &View) -> Option<Attack> {
        self.observe(view);
        let observer = self.observer.as_ref()?;
        if matches!(self.mode, Mode::Standard | Mode::Hybrid) {
            if let Some(attack) = tactical_move(view) {
                self.opening = None;
                return Some(attack);
            }
            if !self.planned_opening {
                self.planned_opening = true;
                self.opening = OpeningPlan::start(view);
            }
            if let Some(plan) = &mut self.opening {
                match plan.step(view) {
                    OpeningStep::Move(attack) => {
                        return Some(attack);
                    }
                    OpeningStep::Wait => {
                        return None;
                    }
                    OpeningStep::Done => {
                        self.opening = None;
                    }
                }
            }
        }
        let (outputs, thoughts) = self.evaluate(view)?;
        if matches!(self.mode, Mode::Search | Mode::Hybrid) {
            return crate::search::choose(
                view,
                observer,
                &self.network,
                self.evaluator(),
                &outputs,
                &thoughts,
            );
        }
        if self.mode == Mode::Standard {
            self.strategy
                .decide(view, observer, Some(&thoughts))
                .or_else(|| {
                    thoughts
                        .moves
                        .iter()
                        .find(|&&(candidate, _)| is_safe_move(view, candidate))
                        .or_else(|| thoughts.moves.first())
                        .map(|&(candidate, _)| candidate)?
                })
        } else {
            thoughts.moves.first()?.0
        }
    }
}

impl Bot for Shuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let attack = self.choose(view);
        self.moved(attack);
        attack
    }

    fn replay(&mut self, view: &View, played: Option<Attack>) {
        if !matches!(self.mode, Mode::Standard | Mode::Hybrid) {
            self.watch(view, played);
            return;
        }
        if self.choose(view) != played {
            self.opening = None;
            self.strategy.reset();
        }
        self.moved(played);
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.observe(view);
        self.moved(played);
        self.opening = None;
        self.planned_opening = true;
        self.strategy.reset();
    }
}

fn softmax(mut logits: Vec<f32>) -> Vec<f32> {
    let most = logits.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for logit in &mut logits {
        *logit = (*logit - most).exp();
        sum += *logit;
    }
    for chance in &mut logits {
        *chance /= sum;
    }
    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use shuai_sim::prelude::{Sandbox, random_map};

    #[test]
    fn branching_preserves_opening_and_later_moves() {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
        };
        let network = Network::random(shape, &mut fastrand::Rng::with_seed(0));
        let mut roster = Roster::default();
        Shuai::join(&mut roster, Arc::new(network));
        let mut lab = Sandbox::new(
            "branch".into(),
            random_map(&[1, 2], 7),
            vec!["Shuai".into(), "Idle".into()],
            vec![Some("shuai".into()), None],
            Arc::new(roster),
        )
        .unwrap();
        for _ in 0..80 {
            lab.tick();
        }
        let original = lab.record();
        for turn in [10, 65] {
            lab.seek(turn);
            lab.branch();
            for _ in turn..80 {
                lab.tick();
            }
            assert_eq!(lab.record().moves, original.moves, "branch at {turn}");
        }
    }
}
