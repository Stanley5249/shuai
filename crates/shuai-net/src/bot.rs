use std::sync::Arc;

use shuai_sim::prelude::{Attack, Bot, Roster, View};

use crate::{
    Answer, Evaluator, Frame, INPUTS, Network, Observer, OpeningPlan, OpeningStep, SearchConfig,
    is_safe_move, strategy, tactical_move,
};

/// Plays a whole game for two with a network, backed by optional opening planning, exact
/// tactical checks, and NN-guided tunable tree search.
///
/// Supports `24x24` fast-path maps as well as larger grids (`32x32`, `50x50+`) for 1v1 games.
#[derive(Clone)]
pub struct Shuai {
    network: Arc<Network>,
    evaluator: Option<Arc<dyn Evaluator>>,
    observer: Option<Observer>,
    opening: Option<OpeningPlan>,
    planned_opening: bool,
    strategy: strategy::Strategy,
    search_config: SearchConfig,
    mode: Mode,
}

impl std::fmt::Debug for Shuai {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shuai")
            .field("mode", &self.mode)
            .field("search_config", &self.search_config)
            .finish_non_exhaustive()
    }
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
    /// Starts Shuai for one game (proven optimal opening + exact tactics + legacy strategy).
    #[must_use]
    pub fn new(network: Arc<Network>) -> Self {
        Self {
            network,
            evaluator: None,
            observer: None,
            opening: None,
            planned_opening: false,
            strategy: strategy::Strategy::default(),
            search_config: SearchConfig::default(),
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

    /// Sets the tunable search configuration (simulation count, batch size, PUCT params).
    #[must_use]
    pub fn with_search_config(mut self, config: SearchConfig) -> Self {
        self.search_config = config;
        self
    }

    /// Returns the active search configuration.
    #[must_use]
    pub fn search_config(&self) -> SearchConfig {
        self.search_config
    }

    /// Starts a pure-network instance without the opening planner or tactical overrides.
    #[must_use]
    pub fn raw(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Raw,
            ..Self::new(network)
        }
    }

    /// Ranks legal moves with NN-guided tunable PUCT tree search over legal observations.
    #[must_use]
    pub fn search(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Search,
            ..Self::new(network)
        }
    }

    /// Combines the Verus-proved optimal opening and exact tactical checks with NN-guided search.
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

    /// Decides a move with an optional caller-supplied deadline check (`true` stops search early).
    ///
    /// Keeps `shuai-net` clock-free for WebAssembly while allowing live Socket.IO clients to
    /// enforce strict per-tick deadlines inside the 500 ms server tick.
    pub fn decide_with_deadline(
        &mut self,
        view: &View,
        should_stop: &dyn Fn() -> bool,
    ) -> Option<Attack> {
        let attack = self.choose(view, should_stop);
        self.moved(attack);
        attack
    }

    fn evaluator(&self) -> &dyn Evaluator {
        self.evaluator
            .as_deref()
            .unwrap_or_else(|| self.network.as_ref())
    }

    fn evaluate(&self, view: &View) -> Option<(Vec<f32>, Thoughts)> {
        let observer = self.observer.as_ref()?;
        let frame = observer.frame();
        let (token_rows, token_cols) = frame.token_grid();
        let mut inputs = vec![0.0; frame.tokens() * INPUTS];
        observer.encode(&mut inputs);
        let outputs = self
            .evaluator()
            .forward_grid_batch(&inputs, 1, token_rows, token_cols);
        let answer = Answer::new(&outputs);

        let pass_action = frame.pass_action();
        let actions: Vec<usize> = observer.actions().chain([pass_action]).collect();
        let chances = softmax(
            actions
                .iter()
                .map(|&action| answer.action(action))
                .collect(),
        );
        let mut moves: Vec<_> = (actions.iter().zip(chances))
            .map(|(&action, chance)| (frame.attack(action), chance))
            .collect();
        moves.sort_by(|(_, one), (_, other)| other.total_cmp(one));

        let logits = (0..view.grid.size()).map(|tile| {
            if observer.may_hide_general(tile) {
                answer.general(frame.slot(tile))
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

    fn choose(&mut self, view: &View, should_stop: &dyn Fn() -> bool) -> Option<Attack> {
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
                self.search_config,
                should_stop,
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
        self.decide_with_deadline(view, &|| false)
    }

    fn replay(&mut self, view: &View, played: Option<Attack>) {
        if !matches!(self.mode, Mode::Standard | Mode::Hybrid) {
            self.watch(view, played);
            return;
        }
        if self.choose(view, &|| false) != played {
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
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !most.is_finite() {
        logits.fill(0.0);
        return logits;
    }
    let mut sum = 0.0;
    for logit in &mut logits {
        *logit = (*logit - most).exp();
        sum += *logit;
    }
    if sum > 0.0 {
        for chance in &mut logits {
            *chance /= sum;
        }
    }
    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use shuai_sim::prelude::{Game, Grid, Sandbox, Setup, random_map};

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

    #[test]
    fn search_and_raw_play_32x32_and_50x50_maps() {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 2,
            hidden: 64,
        };
        let network = Arc::new(Network::random(shape, &mut fastrand::Rng::with_seed(4)));
        for side in [32, 50] {
            let grid = Grid {
                width: side,
                height: side,
            };
            let setup = Setup {
                grid,
                generals: vec![0, grid.size() - 1],
                teams: vec![1, 2],
                mountains: vec![side + 3, 2 * side + 5],
                cities: vec![],
                neutrals: vec![],
                speed: 1.0,
            };
            let mut game = Game::new(&setup).unwrap();
            for _ in 0..10 {
                game.tick();
            }
            let mut bot = Shuai::search(Arc::clone(&network)).with_search_config(SearchConfig {
                simulations: 8,
                batch_size: 4,
                ..SearchConfig::default()
            });
            let mut raw = Shuai::raw(Arc::clone(&network));
            let view0 = game.view(0, false);
            let view1 = game.view(1, false);
            let m0 = bot.decide(&view0);
            let m1 = raw.decide(&view1);
            // Both policies must run without panicking and produce valid legal moves or pass.
            if let Some(a) = m0 {
                assert!(view0.grid.neighbors(a.start).any(|n| n == a.end));
            }
            if let Some(a) = m1 {
                assert!(view1.grid.neighbors(a.start).any(|n| n == a.end));
            }
        }
    }
}
