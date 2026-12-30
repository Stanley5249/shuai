//! Finds the city that a player can afford, because a policy that never buys one never tries it.

use std::cmp::Reverse;
use std::collections::VecDeque;

use shuai_sim::prelude::*;

use crate::seat::Seat;

/// The most steps to a city. A short game must still show what the city changes.
const FARTHEST: usize = 8;
/// The smallest army worth sending.
const SMALLEST: i32 = 30;

/// Returns the tiles from the largest stack to the nearest neutral city, if it can take that city.
///
/// It does not look past a nearest city that costs too much.
/// It reads only what the player saw. The way crosses own and neutral land.
#[must_use]
pub fn purchase(seat: &Seat) -> Option<Vec<usize>> {
    let observer = &seat.observer;
    let grid = observer.frame().grid();
    let me = Terrain::Player(u8::try_from(seat.player).ok()?);
    let is_mine = |tile| observer.remembered_terrain(tile) == me;
    let is_free = |tile| observer.remembered_terrain(tile) == Terrain::Empty;
    let is_city = |tile| is_free(tile) && observer.is_known_city(tile) && observer.is_seen(tile);
    let stack = (0..grid.size())
        .filter(|&tile| tile != observer.home() && is_mine(tile))
        .max_by_key(|&tile| (observer.remembered_army(tile), Reverse(tile)))?;
    if observer.remembered_army(stack) < SMALLEST {
        return None;
    }
    // Where the way to each tile came from.
    let mut before = vec![None; grid.size()];
    before[stack] = Some(stack);
    let mut queue = VecDeque::from([(stack, 0)]);
    while let Some((tile, steps)) = queue.pop_front() {
        for near in grid.neighbors(tile) {
            if before[near].is_some() || steps == FARTHEST {
                continue;
            }
            if is_city(near) {
                let mut route = vec![near, tile];
                while route[route.len() - 1] != stack {
                    route.push(before[route[route.len() - 1]]?);
                }
                route.reverse();
                // Every step leaves one army behind, and own land adds what stands there.
                let joined: i32 = (route[1..route.len() - 1].iter())
                    .map(|&tile| if is_mine(tile) { observer.remembered_army(tile) } else { 0 } - 1)
                    .sum();
                let army = observer.remembered_army(stack) + joined;
                return (army >= observer.remembered_army(near) + 2).then_some(route);
            }
            if is_mine(near) || is_free(near) {
                before[near] = Some(tile);
                queue.push_back((near, steps + 1));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use fastrand::Rng;

    use super::*;
    use crate::{Branch, tick_with_moves};

    /// Lets the general grow to `army`, moves it one step and returns the game and its seat.
    fn stack_beside_home(price: i32, army: i32) -> (Game, Seat) {
        let mut setup = random_map(&[1, 2], 5);
        let size = setup.grid.size();
        let width = setup.grid.width;
        setup.mountains.clear();
        setup.neutrals.clear();
        setup.generals = vec![0, size - 1];
        setup.cities = vec![City {
            tile: 2 + width,
            army: price,
        }];
        let mut game = Game::new(&setup).unwrap();
        let mut seat = Seat::new(&game, 0, &mut Rng::with_seed(1));
        while game.army(0) < army {
            game.tick();
            seat.update(&game);
        }
        let step = Attack {
            start: 0,
            end: 1,
            half: false,
        };
        let executed = tick_with_moves(&mut game, [Some(step), None]);
        seat.observer.moved(executed[0]);
        seat.update(&game);
        (game, seat)
    }

    #[test]
    fn only_an_affordable_city_is_offered_and_a_branch_takes_it() {
        assert!(purchase(&stack_beside_home(48, 40).1).is_none());
        let (game, seat) = stack_beside_home(40, 60);
        let route = purchase(&seat).unwrap();
        let city = *route.last().unwrap();
        assert_eq!((route[0], route.len()), (1, 3));
        let mut rest: Vec<usize> = route.iter().rev().copied().collect();
        let (start, end) = (rest.pop().unwrap(), rest.pop().unwrap());
        let enemy = Seat::new(&game, 1, &mut Rng::with_seed(2));
        let attack = Attack {
            start,
            end,
            half: false,
        };
        let mut branch = Branch {
            game,
            seats: [seat, enemy],
            forced: Some((0, Some(attack))),
            route: rest,
            luck: [Rng::with_seed(3), Rng::with_seed(4)],
            growth: (0.0, 0.0),
            value: 0.0,
            trail: Vec::new(),
        };
        let outputs = vec![0.0_f32; 2 * crate::BOARD_OUTPUTS];
        for _ in 0..2 {
            branch.advance(&outputs, 1.0);
        }
        assert_eq!(branch.game.owner(city), Some(0));
        assert!(branch.forced.is_none());
    }
}
