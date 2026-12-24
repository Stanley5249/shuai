use std::sync::Arc;

use shuai_sim::prelude::{Attack, Bot, View};

use crate::{Answer, Frame, INPUTS, Network, Observer, PASS, TOKENS};

/// Plays a whole game for two with a network.
///
/// It makes no move in a game that is too large for the network or has more players.
#[derive(Debug, Clone)]
pub struct Shuai {
    network: Arc<Network>,
    observer: Option<Observer>,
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

    fn observe(&mut self, view: &View) -> Option<&mut Observer> {
        if let Some(observer) = &mut self.observer {
            observer.update(view);
        } else {
            self.observer = Observer::new(view, Frame::new(view.grid)?);
        }
        self.observer.as_mut()
    }
}

impl Bot for Shuai {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let network = Arc::clone(&self.network);
        let observer = self.observe(view)?;
        let mut inputs = vec![0.0; TOKENS * INPUTS];
        observer.encode(&mut inputs);
        let outputs = network.forward(&inputs);
        let answer = Answer::new(&outputs);
        let action = (observer.actions().chain([PASS]))
            .max_by(|&a, &b| answer.action(a).total_cmp(&answer.action(b)))?;
        let attack = observer.frame().attack(action);
        observer.moved(attack);
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        if let Some(observer) = self.observe(view) {
            observer.moved(played);
        }
    }
}
