//! Ranks short expansion paths by the policy probability of their first move.

use shuai_sim::prelude::{Attack, Terrain, View};

use crate::Thoughts;

/// Counts captures by one stack over at most three moves. The opponent and growth
/// stay still, so the estimate only ranks moves. Replan after every update.
fn captures(view: &View, path: &mut Vec<usize>, moving: i32) -> u8 {
    let tile = *path.last().expect("a path starts with an attack");
    let mine = view.is_mine(tile);
    let army = if mine {
        moving + view.armies[tile]
    } else {
        moving - view.armies[tile]
    };
    if army <= 0 {
        return 0;
    }
    let gain = u8::from(!mine);
    if path.len() == 4 || army == 1 {
        return gain;
    }
    let mut best = 0;
    for next in view.grid.neighbors(tile) {
        if path.contains(&next)
            || matches!(view.terrain[next], Terrain::Mountain | Terrain::FogObstacle)
        {
            continue;
        }
        path.push(next);
        best = best.max(captures(view, path, army - 1));
        path.pop();
    }
    gain + best
}

pub(super) fn choose(view: &View, thoughts: &Thoughts) -> Option<Attack> {
    let mut best = None;
    let mut score = -1.0;
    for &(candidate, chance) in &thoughts.moves {
        // Moves are sorted by probability. No continuation can gain over three tiles.
        if chance * 4.0 <= score {
            break;
        }
        let gain = candidate.map_or(0, |attack| {
            let army = view.armies[attack.start];
            let moving = if attack.half { army / 2 } else { army - 1 };
            captures(view, &mut vec![attack.start, attack.end], moving)
        });
        let value = chance * (1.0 + f32::from(gain));
        if value > score {
            score = value;
            best = candidate;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use shuai_sim::prelude::{Game, Setup};

    #[test]
    fn a_route_can_outweigh_a_more_likely_pass() {
        let setup = "A . . . B".parse::<Setup>().unwrap();
        let mut view = Game::new(&setup).unwrap().view(0, false);
        view.armies[0] = 4;
        let attack = Attack {
            start: 0,
            end: 1,
            half: false,
        };
        let thoughts = Thoughts {
            win: 0.5,
            general: vec![],
            moves: vec![(None, 0.7), (Some(attack), 0.3)],
        };
        assert_eq!(choose(&view, &thoughts), Some(attack));
        view.terrain[2] = Terrain::FogObstacle;
        assert_eq!(choose(&view, &thoughts), None);
    }
}
