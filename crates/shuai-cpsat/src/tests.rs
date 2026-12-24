use super::*;

/// The general is at the left end of the first row, with a mountain below it.
const ROOM: [bool; 10] = [
    false, true, true, true, true, //
    false, false, false, true, true,
];

fn room(round: usize) -> Board<'static> {
    Board {
        width: 5,
        passable: &ROOM,
        general: 0,
        round,
    }
}

fn wave(entered: &[usize], captured: &[usize]) -> Wave {
    Wave {
        entered: entered.to_vec(),
        captured: captured.to_vec(),
    }
}

fn is_allowed(round: usize, plan: &[Wave]) -> bool {
    allows(room(round), plan).unwrap()
}

#[test]
fn the_shortest_round_for_each_count_is_known() {
    // One wave captures two tiles in 2 * 2 turns of waiting and 2 moves. A third tile is
    // cheaper in the same wave than in one more, which passes both.
    for (captures, round) in [(1, 3), (2, 6), (3, 9), (4, 12)] {
        let ask = |round| can_capture(room(round), captures, 10.0).unwrap();
        assert_eq!(ask(round), Some(true), "{captures} captures");
        assert_eq!(ask(round - 1), Some(false), "{captures} captures");
    }
    let everything = can_capture(room(50), 6, 10.0).unwrap();
    assert_eq!(everything, Some(true));
    let too_much = can_capture(room(50), 7, 10.0).unwrap();
    assert_eq!(too_much, Some(false));
}

#[test]
fn a_plan_needs_its_armies_and_turns() {
    let plan = [wave(&[1, 2], &[1, 2]), wave(&[1, 2, 3], &[3])];
    assert!(is_allowed(9, &plan));
    assert!(!is_allowed(8, &plan));
    // The second wave has no army for its capture until turn 6.
    let late = [wave(&[1], &[1]), wave(&[1, 2, 3], &[2, 3])];
    assert!(is_allowed(9, &late));
    assert!(!is_allowed(8, &late));
}

#[test]
fn a_plan_cannot_break_the_rules() {
    let start = wave(&[1, 2], &[1, 2]);
    for (reason, next) in [
        ("it captures an owned tile", wave(&[1, 2], &[2])),
        (
            "it captures a tile that it does not enter",
            wave(&[1, 2], &[3]),
        ),
        (
            "it passes a tile that nobody owns",
            wave(&[1, 2, 3, 4], &[4]),
        ),
        ("it jumps over a tile", wave(&[1, 3], &[3])),
        ("it has a loop away from its way", wave(&[1, 4, 9], &[4, 9])),
        ("it captures nothing", wave(&[1, 2], &[])),
    ] {
        assert!(!is_allowed(50, &[start.clone(), next]), "{reason}");
    }
    let too_many = vec![start; 25];
    assert!(!is_allowed(50, &too_many));
}

#[test]
fn a_wave_leaves_on_one_side() {
    let board = Board {
        width: 3,
        passable: &[true, false, true],
        general: 1,
        round: 50,
    };
    assert!(!allows(board, &[wave(&[0, 2], &[0, 2])]).unwrap());
    assert!(allows(board, &[wave(&[0], &[0]), wave(&[2], &[2])]).unwrap());
}
