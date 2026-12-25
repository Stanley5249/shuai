use std::sync::Arc;

use shuai_sim::prelude::{Attack, Bot, Roster, View};

use crate::{Answer, Frame, INPUTS, Network, Observer, PASS, TOKENS};

/// Plays a whole game for two with a network.
///
/// It makes no move in a game that is too large for the network or has more players.
#[derive(Debug, Clone)]
pub struct Shuai {
    network: Arc<Network>,
    observer: Option<Observer>,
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
    /// Starts a bot for one game.
    #[must_use]
    pub fn new(network: Arc<Network>) -> Self {
        Self {
            network,
            observer: None,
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
        let observer = self.observer.as_ref()?;
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        let outputs = self.network.forward(&inputs);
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
        Some(Thoughts {
            win: 1.0 / (1.0 + (-answer.win()).exp()),
            general: softmax(logits.collect()),
            moves,
        })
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
}

impl Bot for Shuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let (attack, _) = *self.think(view)?.moves.first()?;
        self.moved(attack);
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        self.observe(view);
        self.moved(played);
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
