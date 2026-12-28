//! Lets games on other threads share one searcher.

use std::error::Error;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use fastrand::Rng;
use shuai_net::{ObservationSchema, OpeningPlan};
use shuai_sim::prelude::*;

use crate::{Backend, Insight, Report, Searcher, Seat, Settings, Side, Turn};

/// A side that has to move, and where to send its answer.
pub struct Request {
    side: Side,
    view: View,
    answer: Sender<(Side, Option<Attack>)>,
}

/// Asks the [`Searcher`] that reads the other end of [`requests`].
#[derive(Clone)]
pub struct Client(Sender<Request>);

/// Returns a client, and the requests for [`Searcher::serve`].
#[must_use]
pub fn requests() -> (Client, Receiver<Request>) {
    let (sender, receiver) = channel();
    (Client(sender), receiver)
}

impl<B: Backend> Searcher<B> {
    /// Answers until every client is gone. Games that ask at the same time share a search.
    ///
    /// # Errors
    /// Returns the error of a backend that no longer answers, which also ends all clients.
    ///
    /// # Panics
    /// Panics if a thread of the team panics.
    pub fn serve(&mut self, requests: &Receiver<Request>) -> Result<(), Box<dyn Error>> {
        while let Ok(first) = requests.recv() {
            let clock = Instant::now();
            let mut asked = vec![first];
            asked.extend(requests.try_iter());
            let mut turns: Vec<Turn<'_>> = (asked.iter_mut())
                .map(|request| Turn {
                    view: request.view.clone(),
                    side: &mut request.side,
                    truth: None,
                })
                .collect();
            let moves = self.decide(&mut turns)?;
            drop(turns);
            let count = asked.len();
            for (request, attack) in asked.into_iter().zip(moves) {
                // The client may have left since.
                let _ = request.answer.send((request.side, attack));
            }
            tracing::debug!(games = count, elapsed = ?clock.elapsed(), "decided");
        }
        Ok(())
    }
}

/// Plays one game with the moves of a shared [`Searcher`].
pub struct Rollout {
    client: Client,
    /// The searcher holds it during a decision.
    side: Option<Side>,
}

impl Rollout {
    /// Takes a seat from its first view, which [`Bot::decide`] or [`Bot::watch`] then also gets.
    ///
    /// Returns `None` if the game is not for two on a board of at most 24x24 tiles.
    #[must_use]
    pub fn new(
        client: Client,
        view: &View,
        settings: Settings,
        schema: ObservationSchema,
    ) -> Option<Self> {
        let mut rng = Rng::new();
        let seat = Seat::from_view(view, &mut rng)?.with_schema(schema);
        let mut side = Side::new(seat, settings, OpeningPlan::start(view), rng);
        side.explains = true;
        Some(Self {
            client,
            side: Some(side),
        })
    }

    /// Takes why the last move was made, unless the opening or a direct threat decided it.
    pub fn take_insight(&mut self) -> Option<Insight> {
        self.side_mut().insight.take()
    }

    /// Returns what the search did so far.
    ///
    /// # Panics
    /// Panics if an earlier decision did.
    #[must_use]
    pub fn report(&self) -> Report {
        self.side.as_ref().expect(RETURNED).report
    }

    fn side_mut(&mut self) -> &mut Side {
        self.side.as_mut().expect(RETURNED)
    }
}

const RETURNED: &str = "the side comes back from each decision";

/// Without answers the bot would only wait, and its losses would look like real ones.
const GONE: &str = "the searcher answers";

impl Bot for Rollout {
    fn decide(&mut self, view: &View) -> Option<Attack> {
        let mut side = self.side.take().expect(RETURNED);
        side.seat.watch(view);
        side.insight = None;
        let (answer, answered) = channel();
        let request = Request {
            side,
            view: view.clone(),
            answer,
        };
        assert!(self.client.0.send(request).is_ok(), "{GONE}");
        let (mut side, attack) = answered.recv().expect(GONE);
        side.seat.observer.moved(attack);
        self.side = Some(side);
        attack
    }

    fn watch(&mut self, view: &View, played: Option<Attack>) {
        let side = self.side_mut();
        side.seat.watch(view);
        if played.is_some() {
            side.seat.observer.moved(played);
            side.opening = None;
        }
        side.report.late += 1;
    }
}
