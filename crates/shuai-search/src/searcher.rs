//! Decides for many games at once.

use std::error::Error;
use std::time::{Duration, Instant};

use shuai_net::Frame;
use shuai_sim::prelude::*;

use crate::SHARPNESS;
use crate::backend::Backend;
use crate::branch::{Branch, Guide, World};
use crate::seat::Seat;
use crate::side::{Choice, Turn};

/// How much longer than the slowest phase so far the next one may take.
const PHASE_MARGIN: f32 = 1.25;

/// A turn to search, with its multi-view frames, network outputs, and moves to compare.
type Job<'a, 'b, N> = (&'a mut Turn<'b>, &'a [Frame], &'a [&'a [N]], &'a mut Vec<Choice>);

/// Decides for many games at once on one [`Backend`].
pub struct Searcher<B> {
    pub backend: B,
}

impl<B: Backend> Searcher<B> {
    /// Returns the moves for all turns.
    ///
    /// # Errors
    /// Returns the error of a backend that no longer answers.
    ///
    /// # Panics
    /// Panics if a thread of the team panics.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps batched search phases and deadline accounting together"
    )]
    pub fn decide(
        &mut self,
        turns: &mut [Turn<'_>],
    ) -> Result<Vec<Option<Attack>>, Box<dyn Error>> {
        let clock = Instant::now();
        let waited = self.backend.waited();
        let mut moves: Vec<Option<Choice>> = (turns.iter_mut())
            .map(|turn| turn.side.quick_choice(&turn.view))
            .collect();
        let open: Vec<usize> = (0..turns.len()).filter(|&i| moves[i].is_none()).collect();
        let mut root_frames: Vec<Vec<Frame>> = Vec::with_capacity(open.len());
        let mut owned_seats: Vec<Seat> = Vec::new();
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(open.len());
        for &idx in &open {
            let side = &turns[idx].side;
            let count = side.settings.views.max(1);
            let start = owned_seats.len();
            if count <= 1 {
                root_frames.push(vec![side.seat.observer.frame().clone()]);
                owned_seats.push(side.seat.clone());
            } else {
                let grid = side.seat.observer.frame().grid();
                let mut frames = Frame::symmetries(grid, count);
                if frames.is_empty() {
                    frames.push(side.seat.observer.frame().clone());
                } else {
                    frames[0] = side.seat.observer.frame().clone();
                }
                for frame in &frames {
                    owned_seats.push(side.seat.reframed(frame.clone()));
                }
                root_frames.push(frames);
            }
            ranges.push(start..owned_seats.len());
        }
        let seat_refs: Vec<&Seat> = owned_seats.iter().collect();
        let flat_answers = self.backend.answer(&seat_refs)?;
        let answers: Vec<Vec<&[B::Output]>> = ranges
            .iter()
            .map(|r| flat_answers[r.clone()].iter().map(Vec::as_slice).collect())
            .collect();
        let mut searches: Vec<(usize, Vec<Choice>)> = Vec::new();
        let asked: Vec<&mut Turn<'_>> = (turns.iter_mut().enumerate())
            .filter(|(i, _)| moves[*i].is_none())
            .map(|(_, turn)| turn)
            .collect();
        let choices = self.backend.team().map(
            asked
                .into_iter()
                .zip(root_frames.iter().zip(&answers)),
            |(turn, (frames, view_outs))| turn.side.choices_multi(&turn.view, frames, view_outs),
        );
        for ((index, choices), place) in open.iter().zip(choices).zip(0..) {
            if turns[*index].side.settings.games == 0 || choices.len() < 2 {
                let side = &mut *turns[*index].side;
                if side.explains {
                    side.explain(answers[place][0], &choices);
                }
                moves[*index] = choices.into_iter().next();
            } else {
                searches.push((place, choices));
            }
        }
        let settings = || (searches.iter()).map(|(place, _)| turns[open[*place]].side.settings);
        let phases = settings().map(|one| one.phases).max().unwrap_or(0);
        let budget = settings().map(|one| one.budget).min().unwrap_or(0);
        let budget = Duration::from_millis(budget.into());
        let deadline = (settings().map(|one| one.deadline))
            .filter(|&deadline| deadline > 0)
            .min()
            .map(|deadline| clock + Duration::from_millis(deadline.into()));
        let mut slowest = Duration::ZERO;
        let asked = clock.elapsed();
        let mut played = 0;
        let mut stopped_early = false;
        let mut next_turn_worlds: Vec<Vec<(Option<Attack>, Vec<World>)>> =
            vec![Vec::new(); searches.len()];
        if !searches.is_empty() {
            for phase in 0.. {
                if let Some(limit) = deadline {
                    let now = Instant::now();
                    if now >= limit {
                        stopped_early = true;
                        break;
                    }
                    if phase >= 1 && now + slowest.mul_f32(PHASE_MARGIN) >= limit {
                        stopped_early = true;
                        break;
                    }
                }
                let next = clock.elapsed() + slowest.mul_f32(PHASE_MARGIN);
                if phase >= phases && next >= budget {
                    break;
                }
                let start = Instant::now();
                self.compare(
                    turns,
                    &open,
                    &root_frames,
                    &answers,
                    &mut searches,
                    phase,
                    deadline,
                    &mut next_turn_worlds,
                )?;
                slowest = slowest.max(start.elapsed());
                played += 1;
                if deadline.is_some_and(|limit| Instant::now() >= limit) {
                    stopped_early = true;
                    break;
                }
            }
        }
        let missed_deadline = deadline.is_some_and(|limit| Instant::now() > limit);
        tracing::debug!(
            turns = turns.len(),
            searches = searches.len(),
            phases = played,
            stopped_early,
            missed_deadline,
            asked_us = asked.as_micros(),
            slowest_us = slowest.as_micros(),
            waited_us = self.backend.waited().saturating_sub(waited).as_micros(),
            total_us = clock.elapsed().as_micros(),
            "decided"
        );
        for ((place, choices), saved_worlds) in searches.into_iter().zip(next_turn_worlds) {
            let index = open[place];
            let side = &mut *turns[index].side;
            if side.explains {
                side.explain(answers[place][0], &choices);
            }
            let worth = |choice: &Choice| choice.worth(side.settings.temperature);
            let best = (choices.iter())
                .max_by(|a, b| worth(a).total_cmp(&worth(b)))
                .expect("there are choices")
                .clone();
            // Cache post-1-tick continuation worlds for the winning move when `reuse=true`.
            side.cached_worlds.clear();
            if side.settings.reuse {
                for (attack, worlds) in saved_worlds {
                    if attack == best.attack {
                        side.cached_worlds = worlds;
                        break;
                    }
                }
            }
            // The first candidate may have left before the final, so compare what is left.
            let first =
                (choices.iter().max_by(|a, b| a.chance.total_cmp(&b.chance))).expect("same");
            side.report.decisions += 1;
            side.report.games += choices.iter().map(|choice| choice.games).sum::<f32>();
            side.report.changed += usize::from(best.attack != first.attack);
            side.report.gain += best.mean() - first.mean();
            side.report.error += first.error();
            side.report.early_stops += usize::from(stopped_early);
            side.report.deadline_misses += usize::from(missed_deadline);
            side.plan = match &best.guide {
                Guide::Plan(plan) => Some(plan.clone()),
                _ => None,
            };
            side.report.planned += usize::from(side.plan.is_some());
            moves[index] = Some(best);
        }
        Ok(moves
            .into_iter()
            .map(|choice| choice.expect("all are decided").attack)
            .collect())
    }

    /// Plays one phase of the games of each search.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal search phase helper sharing root multi-view buffers and 1-tick reuse"
    )]
    fn compare(
        &mut self,
        turns: &mut [Turn<'_>],
        open: &[usize],
        root_frames: &[Vec<Frame>],
        answers: &[Vec<&[B::Output]>],
        searches: &mut [(usize, Vec<Choice>)],
        phase: usize,
        deadline: Option<Instant>,
        next_turn_worlds: &mut [Vec<(Option<Attack>, Vec<World>)>],
    ) -> Result<(), Box<dyn Error>> {
        let mut jobs: Vec<Job<'_, '_, B::Output>> = Vec::new();
        let mut waiting = searches.iter_mut().peekable();
        for (index, turn) in turns.iter_mut().enumerate() {
            if let Some((place, choices)) = waiting.next_if(|(place, _)| open[*place] == index) {
                jobs.push((turn, &root_frames[*place], &answers[*place], choices));
            }
        }
        let depth = (jobs.iter())
            .map(|(turn, ..)| turn.side.settings.depth)
            .max()
            .unwrap_or(0);
        let share = self.backend.room() / jobs.len().max(1);
        let started = self
            .backend
            .team()
            .map(jobs, |(turn, frames, view_outs, choices)| {
                let settings = turn.side.settings;
                if phase >= settings.phases && settings.budget == 0 {
                    return Vec::new();
                }
                if phase == 1 {
                    let worth = |choice: &Choice| choice.worth(settings.temperature);
                    choices.sort_by(|a, b| worth(b).total_cmp(&worth(a)));
                    choices.truncate(settings.finalists);
                }
                let games = (settings.games / settings.phases).max(share);
                let each = games / choices.len();
                let worlds = turn.side.worlds_multi(frames, view_outs, each, turn.truth);
                if let Some(truth) = turn.truth {
                    let enemy = 1 - turn.side.seat.player;
                    let home = |game: &Game| game.view(enemy, false).generals[enemy];
                    turn.side.report.worlds += worlds.len();
                    turn.side.report.homes_found += (worlds.iter())
                        .filter(|world| home(&world.game) == home(&truth.game))
                        .count();
                }
                // Every choice meets the same worlds, so that their luck cancels out.
                turn.side.branches(&worlds, choices)
            });
        let sizes: Vec<usize> = started.iter().map(Vec::len).collect();
        let capture_tick1 = phase == 0
            && depth >= 1
            && searches
                .iter()
                .any(|(place, _)| turns[open[*place]].side.settings.reuse);
        let mut branches: Vec<Branch> = started.into_iter().flatten().collect();
        self.backend
            .play(&mut branches, depth, deadline, |branch, outputs, tick| {
                if tick == depth {
                    branch.finish(outputs);
                } else {
                    branch.advance(outputs, SHARPNESS);
                    if capture_tick1 && tick == 0 && branch.game.winning_team().is_none() {
                        branch.tick1 = Some(World {
                            game: branch.game.clone(),
                            seats: branch.seats.clone(),
                        });
                    }
                }
            })?;
        let mut rest = branches.as_slice();
        for (((place, choices), size), saved) in searches
            .iter_mut()
            .zip(sizes)
            .zip(next_turn_worlds.iter_mut())
        {
            let (own, others) = rest.split_at(size);
            rest = others;
            let sign = if turns[open[*place]].side.seat.player == 0 {
                1.0
            } else {
                -1.0
            };
            let each = size / choices.len();
            if phase == 0 && turns[open[*place]].side.settings.reuse {
                saved.clear();
                for (choice, group) in choices.iter().zip(own.chunks(each.max(1))) {
                    let worlds: Vec<World> = group
                        .iter()
                        .filter_map(|branch| branch.tick1.clone())
                        .take(32)
                        .collect();
                    saved.push((choice.attack, worlds));
                }
            }
            for (choice, games) in choices.iter_mut().zip(own.chunks(each.max(1))) {
                choice.games += games.len() as f32;
                choice.sum += games.iter().map(|game| sign * game.value).sum::<f32>();
                choice.squares += games
                    .iter()
                    .map(|game| game.value * game.value)
                    .sum::<f32>();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use fastrand::Rng;
    use shuai_net::{Network, ObservationSchema, Shape};
    use shuai_sim::prelude::*;

    use crate::{Local, Searcher, Seat, Settings, Side, Turn, tick_with_moves};

    #[test]
    fn multiview_and_belief_filtered_reuse_work_across_consecutive_turns() {
        let setup = random_map(&[1, 2], 7);
        let mut game = Game::new(&setup).expect("valid setup");
        let shape = Shape {
            width: 16,
            layers: 1,
            heads: 2,
            hidden: 32,
            dynamics: 0,
            spatial: false,
        };
        let mut net_rng = Rng::with_seed(13);
        let net: Arc<dyn shuai_net::Evaluator> = Arc::new(Network::random(shape, &mut net_rng));
        let mut searcher = Searcher {
            backend: Local::new(&[net], 2),
        };
        let settings = Settings {
            games: 16,
            depth: 4,
            phases: 1,
            candidates: 4,
            finalists: 2,
            views: 4,
            reuse: true,
            ..Settings::default()
        };
        let mut rng = Rng::with_seed(101);
        let seat = Seat::new(&game, 0, &mut rng).with_schema(ObservationSchema::SeatTiePriority);
        let mut side = Side::new(seat, settings, None, rng);
        // Advance to turn 2 so player 0 has a movable tile and multiple legal actions.
        for _ in 0..2 {
            game.tick();
            side.seat.update(&game);
        }
        let view0 = game.view(0, false);
        let first_move = searcher
            .decide(&mut [Turn {
                side: &mut side,
                view: view0,
                truth: None,
            }])
            .expect("first search succeeds")[0];
        assert!(
            !side.cached_worlds.is_empty(),
            "reuse=true should cache 1-tick continuation worlds after deciding"
        );
        let executed = tick_with_moves(&mut game, [first_move, None]);
        side.seat.observer.moved(executed[0]);
        side.seat.update(&game);
        let view1 = game.view(0, false);
        let second_move = searcher
            .decide(&mut [Turn {
                side: &mut side,
                view: view1,
                truth: None,
            }])
            .expect("second search with reused belief succeeds")[0];
        if let Some(attack) = second_move {
            let legal: Vec<Attack> = side
                .seat
                .actions()
                .into_iter()
                .filter_map(|code| side.seat.observer.frame().attack(code.into()))
                .collect();
            assert!(
                legal
                    .iter()
                    .any(|m| m.start == attack.start && m.end == attack.end),
                "reused search must return a legal move"
            );
        }
    }
}
