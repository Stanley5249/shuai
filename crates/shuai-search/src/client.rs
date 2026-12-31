//! Lets games on other threads share one searcher.

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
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

/// How much shorter than the setting a decision has to be so that its move arrives in time.
///
/// The way to the server and other work on the computer take time that nobody knows in advance. A
/// move that arrives late costs a whole turn, but thinking a little less costs almost nothing.
#[derive(Debug, Default)]
struct Pace {
    /// Microseconds to take off the deadline.
    cut: AtomicU32,
}

impl Pace {
    /// One late move in 200 keeps the cut where it is.
    const LATE: u32 = 20_000;
    const IN_TIME: u32 = 100;
    /// The search needs some time to be of use, in milliseconds.
    const LEAST: u32 = 80;

    fn note(&self, is_late: bool, deadline: u32) {
        let most = deadline.saturating_sub(Self::LEAST) * 1000;
        let change = |cut: u32| {
            Some(if is_late {
                (cut + Self::LATE).min(most)
            } else {
                cut.saturating_sub(Self::IN_TIME)
            })
        };
        // The closure always returns a value.
        let _ = (self.cut).try_update(Ordering::Relaxed, Ordering::Relaxed, change);
    }

    fn adjust(&self, settings: Settings) -> Settings {
        if settings.deadline == 0 {
            return settings;
        }
        let deadline = (settings.deadline)
            .saturating_sub(self.cut.load(Ordering::Relaxed) / 1000)
            .max(Self::LEAST.min(settings.deadline));
        Settings {
            deadline,
            budget: settings.budget.min(deadline),
            ..settings
        }
    }
}

/// Asks the [`Searcher`] that reads the other end of [`requests`].
///
/// All clones share how much time a decision may take.
#[derive(Clone)]
pub struct Client {
    requests: Sender<Request>,
    pace: Arc<Pace>,
}

/// Returns a client, and the requests for [`Searcher::serve`].
#[must_use]
pub fn requests() -> (Client, Receiver<Request>) {
    let (sender, receiver) = channel();
    let client = Client {
        requests: sender,
        pace: Arc::default(),
    };
    (client, receiver)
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
    settings: Settings,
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
            settings,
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
        side.settings = self.client.pace.adjust(self.settings);
        let (answer, answered) = channel();
        let request = Request {
            side,
            view: view.clone(),
            answer,
        };
        assert!(self.client.requests.send(request).is_ok(), "{GONE}");
        let (mut side, attack) = answered.recv().expect(GONE);
        side.seat.observer.moved(attack);
        self.side = Some(side);
        self.client.pace.note(false, self.settings.deadline);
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
        if played.is_none() {
            self.client.pace.note(true, self.settings.deadline);
            tracing::debug!(
                deadline = self.client.pace.adjust(self.settings).deadline,
                "the last move is late"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_moves_shorten_the_next_decisions() {
        let settings = Settings::live();
        let pace = Pace::default();
        assert_eq!(pace.adjust(settings), settings);
        for _ in 0..3 {
            pace.note(true, settings.deadline);
        }
        assert_eq!(pace.adjust(settings).deadline, settings.deadline - 60);
        for _ in 0..200 {
            pace.note(false, settings.deadline);
        }
        assert_eq!(pace.adjust(settings).deadline, settings.deadline - 40);
        // It never leaves too little time to search, and the budget follows the deadline.
        for _ in 0..100 {
            pace.note(true, settings.deadline);
        }
        let shortest = pace.adjust(settings);
        assert_eq!(
            (shortest.deadline, shortest.budget),
            (Pace::LEAST, Pace::LEAST)
        );
        // Games without a clock keep their settings.
        assert_eq!(pace.adjust(Settings::default()), Settings::default());
    }
}
