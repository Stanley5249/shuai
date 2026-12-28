//! Games between bots, without a server or a clock.

use crate::bot::Bot;
use crate::game::{Defeat, Game};
use crate::setup::{Setup, SetupError};

/// Plays a game between bots, one per player, until a team wins or `max_turns` pass.
///
/// # Errors
/// Returns an error if the setup cannot start a game or `bots.len() != setup.generals.len()`.
pub fn play(
    setup: &Setup,
    bots: &mut [Box<dyn Bot + '_>],
    max_turns: u32,
) -> Result<Game, SetupError> {
    if bots.len() != setup.generals.len() {
        return Err(SetupError::Players {
            players: setup.generals.len(),
            teams: bots.len(),
        });
    }
    let mut game = Game::new(setup)?;
    while game.winning_team().is_none() && game.turn() < max_turns {
        take_turn(&mut game, bots.iter_mut().enumerate());
    }
    Ok(game)
}

/// Lets each living player's bot decide, then plays the turn. Returns who lost.
pub fn take_turn<'a, 'b: 'a>(
    game: &mut Game,
    bots: impl Iterator<Item = (usize, &'a mut Box<dyn Bot + 'b>)>,
) -> Vec<Defeat> {
    for (player, bot) in bots {
        if !game.is_dead(player)
            && let Some(attack) = bot.decide(&game.view(player, false))
        {
            game.push_attack(player, attack, game.turn().into());
        }
    }
    game.tick()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Attack;
    use crate::generate::random_map;
    use crate::replay::Replay;
    use crate::view::{Terrain, View};

    /// Tiny test mover that marches its largest army toward the nearest unowned tile.
    fn mover(view: &View) -> Option<Attack> {
        let me = Terrain::Player(u8::try_from(view.player).unwrap());
        let start = (0..view.grid.size())
            .filter(|&tile| view.terrain[tile] == me && view.armies[tile] > 1)
            .max_by_key(|&tile| view.armies[tile])?;
        let army = view.armies[start];
        let mut first_step = vec![None; view.grid.size()];
        let mut queue = std::collections::VecDeque::new();
        for next in view.grid.neighbors(start) {
            if matches!(
                view.terrain[next],
                Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
            ) {
                continue;
            }
            first_step[next] = Some(next);
            queue.push_back(next);
        }
        while let Some(tile) = queue.pop_front() {
            let terrain = view.terrain[tile];
            let can_take = terrain != me && army > view.armies[tile] + 1;
            if can_take && (!view.cities.contains(&tile) || army > view.armies[tile] + 10) {
                return Some(Attack {
                    start,
                    end: first_step[tile]?,
                    half: false,
                });
            }
            for next in view.grid.neighbors(tile) {
                if first_step[next].is_some()
                    || next == start
                    || matches!(
                        view.terrain[next],
                        Terrain::Mountain | Terrain::Fog | Terrain::FogObstacle
                    )
                {
                    continue;
                }
                first_step[next] = first_step[tile];
                queue.push_back(next);
            }
        }
        None
    }

    #[test]
    fn a_mover_beats_an_idle_player_and_its_replay_repeats_the_game() {
        let setup = random_map(&[0, 1], 7);
        let mut bots: [Box<dyn Bot>; 2] = [Box::new(mover), Box::new(|_: &View| None)];
        let game = play(&setup, &mut bots, 2000).unwrap();
        assert_eq!(game.winning_team(), Some(0));

        let names = vec!["mover".to_owned(), "idle".to_owned()];
        let file = Replay::record("test".to_owned(), names, setup, &game).encode();
        let replay = Replay::decode(&file).unwrap();
        let replayed = replay.finish().view(0, true);
        let expected = View {
            // The replay numbers attacks by itself.
            attack_index: replayed.attack_index,
            ..game.view(0, true)
        };
        assert_eq!(replayed, expected);

        let mut idle: [Box<dyn Bot>; 2] = [Box::new(|_: &View| None), Box::new(|_: &View| None)];
        assert_eq!(play(&replay.setup, &mut idle, 5).unwrap().turn(), 5);
    }
}
