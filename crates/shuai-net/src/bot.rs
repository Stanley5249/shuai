use std::sync::Arc;

use fastrand::Rng;
use shuai_sim::prelude::{Attack, Bot, Terrain, View};

use crate::{
    Answer, CELLS, Evaluator, Frame, INPUTS, OUTPUTS, ObservationSchema, Observer, OpeningPlan,
    PASS, Plan, TOKENS, plan_move,
};

/// Plays a whole game for two with a network, backed by optional opening planning and exact
/// tactical checks.
///
/// It makes no move on a map that does not fit on the board of [`Frame`].
#[derive(Clone)]
pub struct Shuai {
    evaluator: Arc<dyn Evaluator>,
    schema: ObservationSchema,
    observer: Option<Observer>,
    opening: Option<OpeningPlan>,
    planned_opening: bool,
    views: usize,
    /// Draws moves with the policy's logits times this, or plays the favorite without it.
    sharpness: Option<f32>,
    rng: Option<Rng>,
    thoughts: Option<Thoughts>,
    plan: Option<Plan>,
    mode: Mode,
}

impl std::fmt::Debug for Shuai {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shuai")
            .field("mode", &self.mode)
            .field("views", &self.views)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Raw,
    Planned,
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

        let actions: Vec<usize> = (observer.actions().into_iter().map(usize::from))
            .chain([PASS])
            .collect();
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
    fn new(evaluator: Arc<dyn Evaluator>, schema: ObservationSchema, mode: Mode) -> Self {
        Self {
            evaluator,
            schema,
            observer: None,
            opening: None,
            planned_opening: false,
            views: 1,
            sharpness: None,
            rng: None,
            thoughts: None,
            plan: None,
            mode,
        }
    }

    /// Averages the answers for this many turned and shifted views of the board.
    #[must_use]
    pub fn with_views(mut self, views: usize) -> Self {
        self.views = views;
        self
    }

    /// Draws each move from the policy, with its logits times `sharpness`, as in training.
    ///
    /// The first position that the network decides seeds the draws, so a game can be repeated.
    #[must_use]
    pub fn with_sharpness(mut self, sharpness: Option<f32>) -> Self {
        self.sharpness = sharpness;
        self
    }

    /// Starts a pure-network instance without the opening planner or tactical overrides.
    #[must_use]
    pub fn raw(evaluator: Arc<dyn Evaluator>, schema: ObservationSchema) -> Self {
        Self::new(evaluator, schema, Mode::Raw)
    }

    /// Plays the network's most likely move after the planned opening and exact tactical checks.
    #[must_use]
    pub fn planned(evaluator: Arc<dyn Evaluator>, schema: ObservationSchema) -> Self {
        Self::new(evaluator, schema, Mode::Planned)
    }

    /// Returns what the network thought at the last decision, unless a planned opening or an
    /// exact tactical check decided without it.
    #[must_use]
    pub fn thoughts(&self) -> Option<&Thoughts> {
        self.thoughts.as_ref()
    }

    /// Returns the plan of the last decision, if it needed no network.
    #[must_use]
    pub fn plan(&self) -> Option<&Plan> {
        self.plan.as_ref()
    }

    /// Returns what the network thinks after it sees another turn.
    ///
    /// Returns `None` in a game that it cannot play. [`Bot::watch`] must follow with the
    /// move that the player made, unless the game ends here.
    pub fn think(&mut self, view: &View) -> Option<Thoughts> {
        self.observe(view);
        self.evaluate(view).map(|(_, thoughts)| thoughts)
    }

    fn evaluate(&self, view: &View) -> Option<(Vec<f32>, Thoughts)> {
        let observer = self.observer.as_ref()?;
        let views = self.views.max(1);
        if views > 1
            && let Some(result) = self.evaluate_multiview(view, observer, views)
        {
            return Some(result);
        }
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        let outputs = self.evaluator.forward_batch(&inputs, 1);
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
        let board_in = TOKENS * INPUTS;
        let board_out = TOKENS * OUTPUTS;
        let mut batch_inputs = vec![0.0_f32; count * board_in];
        for (idx, sym_frame) in frames.iter().enumerate() {
            observer.encode_for(
                sym_frame,
                &mut batch_inputs[idx * board_in..(idx + 1) * board_in],
            );
        }
        let batch_outputs = self.evaluator.forward_batch(&batch_inputs, count);

        let inv_k = 1.0 / count as f32;
        let size = view.grid.size();
        let canonical_actions: Vec<usize> = (observer.actions().into_iter().map(usize::from))
            .chain([PASS])
            .collect();
        let attacks: Vec<Option<Attack>> = canonical_actions
            .iter()
            .map(|&code| canonical.attack(code))
            .collect();

        let mut avg_move_probs = vec![0.0_f32; canonical_actions.len()];
        let mut avg_gen_probs = vec![0.0_f32; size];
        let mut avg_land_logits = vec![0.0_f32; size];
        let mut avg_army_tile = vec![0.0_f32; size];
        let mut avg_win = 0.0_f32;
        let mut avg_value = 0.0_f32;

        for (idx, sym_frame) in frames.iter().enumerate() {
            let out_slice = &batch_outputs[idx * board_out..(idx + 1) * board_out];
            let ans = Answer::new(out_slice);
            avg_win += sigmoid(ans.win()) * inv_k;
            avg_value += ans.value() * inv_k;

            let act_logits: Vec<f32> = attacks
                .iter()
                .map(|&attack| {
                    let code = attack.map_or(PASS, |a| sym_frame.action(a).unwrap_or(PASS));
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
                avg_land_logits[tile] += ans.enemy_land(sym_slot) * inv_k;
                let patch_army = (8.0 * ans.enemy_army_patch(sym_slot / CELLS))
                    .clamp(0.0, 9.0)
                    .exp_m1();
                avg_army_tile[tile] += patch_army * inv_k;
            }
        }

        // Build clean canonical outputs without leaking unaveraged illegal view-0 logits.
        let mut merged_outputs = vec![0.0_f32; board_out];
        for token in merged_outputs.as_chunks_mut::<OUTPUTS>().0 {
            token[..8 * CELLS].fill(-1e9);
        }
        let mut token_army_sum = vec![0.0_f32; TOKENS];
        let mut token_army_cnt = vec![0_u32; TOKENS];
        for tile in 0..size {
            let slot = canonical.slot(tile);
            merged_outputs[Answer::land_output(slot)] = avg_land_logits[tile];
            let p_gen = avg_gen_probs[tile].clamp(1e-7, 1.0);
            merged_outputs[Answer::general_output(slot)] = p_gen.ln();
            let tok = slot / CELLS;
            token_army_sum[tok] += avg_army_tile[tile];
            token_army_cnt[tok] += 1;
        }
        for (tok, (&sum, &cnt)) in token_army_sum.iter().zip(&token_army_cnt).enumerate() {
            if cnt > 0 {
                merged_outputs[Answer::enemy_army_output(tok)] = (sum / cnt as f32).ln_1p() / 8.0;
            }
        }
        let win_clamped = avg_win.clamp(1e-5, 1.0 - 1e-5);
        let win_logit = (win_clamped / (1.0 - win_clamped)).ln();
        for out_idx in Answer::win_outputs() {
            merged_outputs[out_idx] = win_logit;
        }
        for out_idx in Answer::value_outputs() {
            merged_outputs[out_idx] = avg_value;
        }
        for (&code, &prob) in canonical_actions.iter().zip(&avg_move_probs) {
            let lp = prob.max(1e-7).ln();
            if code == PASS {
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
            self.observer = Frame::new(view.grid)
                .and_then(|frame| Observer::new(view, frame))
                .map(|obs| obs.with_schema(self.schema));
        }
    }

    fn moved(&mut self, attack: Option<Attack>) {
        if let Some(observer) = &mut self.observer {
            observer.moved(attack);
        }
    }

    fn choose(&mut self, view: &View) -> Option<Attack> {
        self.thoughts = None;
        self.plan = None;
        self.observe(view);
        self.observer.as_ref()?;
        if self.mode == Mode::Planned {
            if !self.planned_opening {
                self.planned_opening = true;
                self.opening = OpeningPlan::start(view);
            }
            self.plan = plan_move(&mut self.opening, view);
            if let Some(plan) = &self.plan {
                return plan.attack;
            }
        }
        let (_, thoughts) = self.evaluate(view)?;
        let attack = if let Some(sharpness) = self.sharpness {
            let rng = self.rng.get_or_insert_with(|| Rng::with_seed(seed(view)));
            draw(&thoughts.moves, sharpness, rng)
        } else {
            thoughts.moves.first()?.0
        };
        self.thoughts = Some(thoughts);
        attack
    }
}

impl Bot for Shuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let attack = self.choose(view);
        self.moved(attack);
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.observe(view);
        self.moved(played);
        if played.is_some() {
            self.opening = None;
            self.planned_opening = true;
        }
    }
}

/// Returns a number that differs between maps and seats.
fn seed(view: &View) -> u64 {
    let home = view.generals.iter().flatten().next().copied();
    let mountains = (view.terrain.iter().enumerate())
        .filter(|(_, terrain)| **terrain != Terrain::Empty)
        .fold(0_u64, |hash, (tile, _)| {
            hash.wrapping_mul(31).wrapping_add(tile as u64)
        });
    mountains
        .wrapping_mul(1021)
        .wrapping_add(home.unwrap_or(0) as u64)
}

/// Draws a move, where `moves` holds the chances at a sharpness of one, best first.
fn draw(moves: &[(Option<Attack>, f32)], sharpness: f32, rng: &mut Rng) -> Option<Attack> {
    let most = moves[0].1;
    let weights: Vec<f32> = moves
        .iter()
        .map(|(_, chance)| (chance / most).powf(sharpness))
        .collect();
    let mut left = rng.f32() * weights.iter().sum::<f32>();
    for ((attack, _), weight) in moves.iter().zip(weights) {
        left -= weight;
        if left < 0.0 {
            return *attack;
        }
    }
    moves[0].0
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
    use crate::{Network, Shape};
    use shuai_sim::prelude::{Game, Grid, Setup, random_map};

    #[test]
    fn planned_play_opens_without_the_network() {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
            dynamics: 0,
            spatial: false,
        };
        let network = Arc::new(Network::random(shape, &mut Rng::with_seed(0)));
        let mut game = Game::new(&random_map(&[1, 2], 7)).unwrap();
        let mut planned = Shuai::planned(network, ObservationSchema::default());
        let mut moves = 0;
        for _ in 0..40 {
            let view = game.view(0, false);
            let attack = planned.decide(&view);
            assert_eq!(planned.thoughts(), None, "turn {}", view.turn);
            let plan = planned.plan().expect("the opening decides");
            assert_eq!(plan.attack, attack);
            if let Some(attack) = attack {
                assert_eq!(plan.path[..2], [attack.start, attack.end]);
            }
            if let Some(attack) = attack {
                moves += 1;
                game.push_attack(0, attack, 0);
            }
            game.tick();
        }
        assert!(moves > 10, "{moves}");
    }

    #[test]
    fn drawn_moves_follow_the_sharpened_chances() {
        let attack = |start| {
            Some(Attack {
                start,
                end: 0,
                half: false,
            })
        };
        let moves = [(attack(1), 0.6), (None, 0.3), (attack(2), 0.1)];
        let mut rng = Rng::with_seed(5);
        let mut count = |sharpness| {
            let draws = (0..10_000).map(|_| draw(&moves, sharpness, &mut rng));
            draws.filter(Option::is_none).count()
        };
        // The chance to pass is 0.3, and with squared chances 0.09 of 0.46.
        assert!((2_850..3_150).contains(&count(1.0)));
        assert!((1_800..2_120).contains(&count(2.0)));
        assert_eq!(count(200.0), 0);
    }

    #[test]
    fn a_map_that_does_not_fit_gets_no_move() {
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
            dynamics: 0,
            spatial: false,
        };
        let network = Arc::new(Network::random(shape, &mut Rng::with_seed(4)));
        let grid = Grid {
            width: 25,
            height: 20,
        };
        let setup = Setup {
            grid,
            generals: vec![0, grid.size() - 1],
            teams: vec![1, 2],
            mountains: vec![],
            cities: vec![],
            neutrals: vec![],
            speed: 1.0,
        };
        let schema = ObservationSchema::default();
        for mut bot in [
            Shuai::raw(network.clone(), schema),
            Shuai::planned(network, schema),
        ] {
            let mut game = Game::new(&setup).unwrap();
            for _ in 0..60 {
                assert_eq!(bot.decide(&game.view(0, false)), None);
                game.tick();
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
            spatial: false,
        };
        let network = Arc::new(Network::random(shape, &mut Rng::with_seed(13)));
        let setup = random_map(&[1, 2], 7);
        let mut game = Game::new(&setup).unwrap();
        for _ in 0..20 {
            game.tick();
        }
        let view = game.view(0, false);
        let mut bot4 = Shuai::raw(network, ObservationSchema::default()).with_views(4);
        let thoughts = bot4.think(&view).expect("multiview thoughts");
        assert!((0.0..=1.0).contains(&thoughts.win));
        let move_sum: f32 = thoughts.moves.iter().map(|&(_, p)| p).sum();
        assert!((move_sum - 1.0).abs() < 1e-4, "move_sum={move_sum}");
        let gen_sum: f32 = thoughts.general.iter().sum();
        assert!((gen_sum - 1.0).abs() < 1e-4, "gen_sum={gen_sum}");
    }
}
