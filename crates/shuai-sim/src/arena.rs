//! Games between bots, without a server or a clock.

use crate::bot::Bot;
use crate::game::{Defeat, Game};
use crate::setup::{Setup, SetupError};

/// Plays a game between bots, one per player, until a team wins or `max_turns` pass.
///
/// # Errors
/// Returns an error if the setup cannot start a game.
pub fn play(
    setup: &Setup,
    bots: &mut [Box<dyn Bot + '_>],
    max_turns: u32,
) -> Result<Game, SetupError> {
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
    use crate::bot::expander;
    use crate::generate::random_map;
    use crate::replay::Replay;
    use crate::view::View;

    #[test]
    fn an_expander_beats_an_idle_player_and_its_replay_repeats_the_game() {
        let setup = random_map(&[0, 1], 7);
        let mut bots: [Box<dyn Bot>; 2] = [Box::new(expander), Box::new(|_: &View| None)];
        let game = play(&setup, &mut bots, 2000).unwrap();
        assert_eq!(game.winning_team(), Some(0));

        let names = vec!["expander".to_owned(), "idle".to_owned()];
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
