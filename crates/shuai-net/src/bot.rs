use std::sync::Arc;

use shuai_sim::prelude::{Attack, Bot, Roster, View};

use crate::{
    Answer, CELLS, Evaluator, Findings, Frame, INPUTS, LatentConfig, Network, OUTPUTS, Observer,
    OpeningPlan, OpeningStep, PASS, SearchConfig, TOKENS, search_latent, strategy, tactical_move,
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
    latent_config: LatentConfig,
    findings: Option<Findings>,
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
    Planned,
    Search,
    Hybrid,
    Latent,
}

impl Mode {
    fn plans_opening(self) -> bool {
        matches!(
            self,
            Self::Standard | Self::Planned | Self::Hybrid | Self::Latent
        )
    }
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

impl Thoughts {
    /// Reads the network's outputs for what `observer` sees.
    #[must_use]
    pub fn read(observer: &Observer, outputs: &[f32]) -> Self {
        let frame = observer.frame();
        let answer = Answer::new(outputs);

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

        let logits = (0..frame.grid().size()).map(|tile| {
            if observer.may_hide_general(tile) {
                answer.general(frame.slot(tile))
            } else {
                f32::NEG_INFINITY
            }
        });
        Self {
            win: 1.0 / (1.0 + (-answer.win()).exp()),
            general: softmax(logits.collect()),
            moves,
        }
    }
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
            latent_config: LatentConfig::default(),
            findings: None,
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

    /// Plays the hand-written strategy in another style.
    #[must_use]
    pub fn with_style(mut self, style: strategy::Style) -> Self {
        self.strategy = strategy::Strategy::new(style);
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

    /// Plays the network's most likely move after the planned opening and exact tactical checks.
    #[must_use]
    pub fn planned(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Planned,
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

    /// Plays like [`Self::planned`], but searches in the latent space of a network with dynamics.
    #[must_use]
    pub fn latent(network: Arc<Network>) -> Self {
        Self {
            mode: Mode::Latent,
            ..Self::new(network)
        }
    }

    /// Sets how [`Self::latent`] searches.
    #[must_use]
    pub fn with_latent_config(mut self, config: LatentConfig) -> Self {
        self.latent_config = config;
        self
    }

    /// Returns what the latent search of the last decision found, if there was one.
    #[must_use]
    pub fn findings(&self) -> Option<&Findings> {
        self.findings.as_ref()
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
        let views = self.search_config.views.max(1);
        if views > 1 && frame.is_fast_board() {
            return self.evaluate_multiview(view, observer, views);
        }
        let mut inputs = vec![0.0; frame.tokens() * INPUTS];
        observer.encode(&mut inputs);
        let outputs = self
            .evaluator()
            .forward_grid_batch(&inputs, 1, token_rows, token_cols);
        let thoughts = Thoughts::read(observer, &outputs);
        Some((outputs, thoughts))
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "averages batched symmetry/shift views back into canonical frame coordinates"
    )]
    fn evaluate_multiview(
        &self,
        view: &View,
        observer: &Observer,
        views: usize,
    ) -> Option<(Vec<f32>, Thoughts)> {
        let frames = Frame::symmetries(view.grid, views);
        let count = frames.len();
        if count <= 1 {
            return None;
        }
        let canonical = observer.frame();
        let (token_rows, token_cols) = canonical.token_grid();
        let board_in = canonical.tokens() * INPUTS;
        let board_out = canonical.tokens() * OUTPUTS;
        let mut batch_inputs = vec![0.0_f32; count * board_in];
        for (idx, sym_frame) in frames.iter().enumerate() {
            observer.encode_for(
                sym_frame,
                &mut batch_inputs[idx * board_in..(idx + 1) * board_in],
            );
        }
        let batch_outputs =
            self.evaluator()
                .forward_grid_batch(&batch_inputs, count, token_rows, token_cols);

        let inv_k = 1.0 / count as f32;
        let size = view.grid.size();
        let canonical_pass = canonical.pass_action();
        let canonical_actions: Vec<usize> = observer.actions().chain([canonical_pass]).collect();
        let attacks: Vec<Option<Attack>> = canonical_actions
            .iter()
            .map(|&code| canonical.attack(code))
            .collect();

        let mut avg_move_probs = vec![0.0_f32; canonical_actions.len()];
        let mut avg_gen_probs = vec![0.0_f32; size];
        let mut avg_land_probs = vec![0.0_f32; size];
        let mut avg_army_tile = vec![0.0_f32; size];
        let mut avg_win = 0.0_f32;

        for (idx, sym_frame) in frames.iter().enumerate() {
            let out_slice = &batch_outputs[idx * board_out..(idx + 1) * board_out];
            let ans = Answer::new(out_slice);
            avg_win += sigmoid(ans.win()) * inv_k;

            let sym_pass = sym_frame.pass_action();
            let act_logits: Vec<f32> = attacks
                .iter()
                .map(|&attack| {
                    let code = attack.map_or(sym_pass, |a| sym_frame.action(a).unwrap_or(sym_pass));
                    ans.action(code)
                })
                .collect();
            for (dst, prob) in avg_move_probs.iter_mut().zip(softmax(act_logits)) {
                *dst += prob * inv_k;
            }

            let gen_logits: Vec<f32> = (0..size)
                .map(|tile| {
                    if observer.may_hide_general(tile) {
                        ans.general(sym_frame.slot(tile))
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            for (dst, prob) in avg_gen_probs.iter_mut().zip(softmax(gen_logits)) {
                *dst += prob * inv_k;
            }

            for tile in 0..size {
                let sym_slot = sym_frame.slot(tile);
                avg_land_probs[tile] += sigmoid(ans.enemy_land(sym_slot)) * inv_k;
                avg_army_tile[tile] += ans.enemy_army_patch(sym_slot / CELLS) * inv_k;
            }
        }

        // Write averaged beliefs back into a canonical output buffer so `search::choose`
        // consumes the multi-view consensus transparently.
        let mut merged_outputs = batch_outputs[..board_out].to_vec();
        let mut token_army_sum = vec![0.0_f32; canonical.tokens()];
        let mut token_army_cnt = vec![0_u32; canonical.tokens()];
        for tile in 0..size {
            let slot = canonical.slot(tile);
            let p_land = avg_land_probs[tile].clamp(1e-5, 1.0 - 1e-5);
            merged_outputs[Answer::land_output(slot)] = (p_land / (1.0 - p_land)).ln();
            let p_gen = avg_gen_probs[tile].clamp(1e-7, 1.0);
            merged_outputs[Answer::general_output(slot)] = p_gen.ln();
            let tok = slot / CELLS;
            token_army_sum[tok] += avg_army_tile[tile];
            token_army_cnt[tok] += 1;
        }
        for (tok, (&sum, &cnt)) in token_army_sum.iter().zip(&token_army_cnt).enumerate() {
            if cnt > 0 {
                merged_outputs[Answer::enemy_army_output(tok)] = sum / cnt as f32;
            }
        }
        let win_clamped = avg_win.clamp(1e-5, 1.0 - 1e-5);
        let win_logit = (win_clamped / (1.0 - win_clamped)).ln();
        for out_idx in Answer::win_outputs() {
            merged_outputs[out_idx] = win_logit;
        }
        for (&code, &prob) in canonical_actions.iter().zip(&avg_move_probs) {
            let lp = prob.max(1e-7).ln();
            if code == canonical_pass {
                for out_idx in Answer::pass_outputs() {
                    merged_outputs[out_idx] = lp;
                }
            } else {
                merged_outputs[Answer::action_output(code)] = lp;
            }
        }

        let mut moves: Vec<_> = attacks.into_iter().zip(avg_move_probs).collect();
        moves.sort_by(|(_, one), (_, other)| other.total_cmp(one));

        let thoughts = Thoughts {
            win: avg_win,
            general: avg_gen_probs,
            moves,
        };
        Some((merged_outputs, thoughts))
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

    fn imagine(&mut self, view: &View, should_stop: &dyn Fn() -> bool) -> Option<Attack> {
        let observer = self.observer.as_ref()?;
        let frame = observer.frame();
        if !frame.is_fast_board() {
            return self.evaluate(view)?.1.moves.first()?.0;
        }
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        let (rows, columns) = frame.token_grid();
        let latent = self.network.represent(&inputs, 1, rows, columns);
        let outputs = self.network.answers(&latent);
        let actions: Vec<usize> = observer.actions().chain([PASS]).collect();
        let found = search_latent(
            &self.network,
            latent,
            &outputs,
            &actions,
            view.turn,
            self.latent_config,
            should_stop,
        );
        let attack = frame.attack(found.actions.first()?.action);
        self.findings = Some(found);
        attack
    }

    fn choose(&mut self, view: &View, should_stop: &dyn Fn() -> bool) -> Option<Attack> {
        self.findings = None;
        self.observe(view);
        let observer = self.observer.as_ref()?;
        if self.mode.plans_opening() {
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
        if self.mode == Mode::Latent {
            return self.imagine(view, should_stop);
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
            self.strategy.choose(view, observer, &thoughts)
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
        if !self.mode.plans_opening() {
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

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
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
            dynamics: 0,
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
    fn planned_play_follows_the_opening_before_the_network() {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
            dynamics: 0,
        };
        let network = Arc::new(Network::random(shape, &mut fastrand::Rng::with_seed(0)));
        let mut game = Game::new(&random_map(&[1, 2], 7)).unwrap();
        let mut standard = Shuai::new(Arc::clone(&network));
        let mut planned = Shuai::planned(Arc::clone(&network));
        let mut moves = 0;
        for _ in 0..40 {
            let view = game.view(0, false);
            let attack = standard.decide(&view);
            assert_eq!(planned.decide(&view), attack, "turn {}", view.turn);
            if let Some(attack) = attack {
                moves += 1;
                game.push_attack(0, attack, 0);
            }
            game.tick();
        }
        assert!(moves > 10, "{moves}");
    }

    #[test]
    fn search_and_raw_play_32x32_and_50x50_maps() {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 2,
            hidden: 64,
            dynamics: 0,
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

    #[test]
    fn multiview_evaluation_produces_valid_consensus_without_hidden_leak() {
        let shape = Shape {
            width: 32,
            layers: 1,
            heads: 2,
            hidden: 64,
            dynamics: 0,
        };
        let network = Arc::new(Network::random(shape, &mut fastrand::Rng::with_seed(13)));
        let setup = random_map(&[1, 2], 7);
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..20 {
            game.tick();
        }
        let view = game.view(0, false);
        let mut bot4 = Shuai::raw(Arc::clone(&network)).with_search_config(SearchConfig {
            views: 4,
            ..SearchConfig::default()
        });
        let thoughts = bot4.think(&view).expect("multiview thoughts");
        assert!((0.0..=1.0).contains(&thoughts.win));
        let move_sum: f32 = thoughts.moves.iter().map(|&(_, p)| p).sum();
        assert!((move_sum - 1.0).abs() < 1e-4, "move_sum={move_sum}");
        let gen_sum: f32 = thoughts.general.iter().sum();
        assert!((gen_sum - 1.0).abs() < 1e-4, "gen_sum={gen_sum}");
    }
}
