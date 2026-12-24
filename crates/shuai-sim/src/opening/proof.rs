//! Why the planner's rules for waves miss no opening. Only `just prove` reads this.
//!
//! The rules here let an army divide in any way, so they allow every move of the real
//! game. Every army carries the number of the wave that it left the general with. Where
//! armies meet, the later wave takes them all. So the wave on a tile never gets earlier,
//! and a wave can only pass a tile that an earlier one captured.
//!
//! - [`waves_fit`] shows that `Target::most_entered` is a limit for every play.

use vstd::prelude::*;

verus! {

/// An army that moves to a neighbor. At least one stays behind.
pub(crate) struct Move {
    pub start: int,
    pub end: int,
    pub armies: nat,
}

/// A map whose tile 0 is the general.
pub(crate) struct Map {
    pub tiles: nat,
    pub near: spec_fn(int, int) -> bool,
}

/// What a player owns, and which waves got it. A wave is named by the turn after it left.
pub(crate) struct State {
    pub armies: spec_fn(int) -> nat,
    /// The last wave that brought armies to a tile, or 0 before any did.
    pub wave: spec_fn(int) -> int,
    /// The wave that captured a tile, or 0.
    pub captor: spec_fn(int) -> int,
    /// Whether a wave was ever on a tile.
    pub entered: spec_fn(int, int) -> bool,
}

pub(crate) type Play = Seq<Option<Move>>;

pub(crate) open spec fn start() -> State {
    State {
        armies: |x: int| if x == 0 { 1 } else { 0 },
        wave: |x: int| 0,
        captor: |x: int| 0,
        entered: |x: int, w: int| false,
    }
}

pub(crate) open spec fn is_legal(map: Map, s: State, m: Move) -> bool {
    &&& 0 <= m.start < map.tiles && 0 <= m.end < map.tiles
    &&& m.start != m.end && (map.near)(m.start, m.end)
    &&& 0 < m.armies < (s.armies)(m.start)
}

/// The wave that a moving army belongs to.
pub(crate) open spec fn mover(s: State, m: Move, turn: nat) -> int {
    if m.start == 0 { turn as int + 1 } else { (s.wave)(m.start) }
}

pub(crate) open spec fn play_move(s: State, m: Move, turn: nat) -> State {
    let mover = mover(s, m, turn);
    let armies = |x: int|
        if x == m.start {
            ((s.armies)(x) - m.armies) as nat
        } else if x == m.end {
            (s.armies)(x) + m.armies
        } else {
            (s.armies)(x)
        };
    if m.end == 0 {
        State { armies, ..s }
    } else {
        let joins = mover < (s.wave)(m.end);
        State {
            armies,
            wave: |x: int| if x == m.end && !joins { mover } else { (s.wave)(x) },
            captor: |x: int| if x == m.end && (s.captor)(x) == 0 { mover } else { (s.captor)(x) },
            entered: |x: int, w: int| (s.entered)(x, w) || x == m.end && w == mover && !joins,
        }
    }
}

/// Plays one turn. The general makes an army on every other one.
pub(crate) open spec fn next(s: State, m: Option<Move>, turn: nat) -> State {
    let s = match m { Some(m) => play_move(s, m, turn), None => s };
    State {
        armies: |x: int| if x == 0 && turn % 2 == 1 { (s.armies)(x) + 1 } else { (s.armies)(x) },
        ..s
    }
}

pub(crate) open spec fn state(play: Play, turn: nat) -> State
    decreases turn,
{
    if turn == 0 {
        start()
    } else {
        let last = (turn - 1) as nat;
        next(state(play, last), play[last as int], last)
    }
}

pub(crate) open spec fn is_play(map: Map, play: Play) -> bool {
    &&& map.tiles > 0
    &&& forall|t: int| 0 <= t < play.len() && (#[trigger] play[t]).is_some()
            ==> is_legal(map, state(play, t as nat), play[t].unwrap())
}

/// Whether every move takes all armies but one, or half of them.
pub(crate) open spec fn is_real(play: Play) -> bool {
    forall|t: int| 0 <= t < play.len() && (#[trigger] play[t]).is_some()
        ==> takes_all_or_half(state(play, t as nat), play[t].unwrap())
}

pub(crate) open spec fn takes_all_or_half(s: State, m: Move) -> bool {
    let army = (s.armies)(m.start);
    m.armies == army - 1 || m.armies == army / 2
}

/// The sum of `f` over the numbers below `n`.
pub(crate) open spec fn total(f: spec_fn(int) -> int, n: nat) -> int
    decreases n,
{
    if n == 0 { 0 } else { total(f, (n - 1) as nat) + f(n - 1) }
}

/// How many tiles the waves up to `last` captured.
pub(crate) open spec fn captures(map: Map, s: State, last: int) -> int {
    total(captured(s, last), map.tiles)
}

pub(crate) open spec fn captured(s: State, last: int) -> spec_fn(int) -> int {
    |x: int| if 0 < (s.captor)(x) <= last { 1int } else { 0 }
}

/// How many tiles a wave entered.
pub(crate) open spec fn size(map: Map, entered: spec_fn(int, int) -> bool, wave: int) -> int {
    total(tiles_of(entered, wave), map.tiles)
}

pub(crate) open spec fn tiles_of(entered: spec_fn(int, int) -> bool, wave: int) -> spec_fn(int) -> int {
    |x: int| if entered(x, wave) { 1int } else { 0 }
}

/// The sizes of the waves from `first` on, before `end`.
pub(crate) open spec fn sizes(map: Map, entered: spec_fn(int, int) -> bool, first: int, end: nat) -> int {
    total(sizes_from(map, entered, first), end)
}

pub(crate) open spec fn sizes_from(map: Map, entered: spec_fn(int, int) -> bool, first: int) -> spec_fn(int) -> int {
    |w: int| if w >= first { size(map, entered, w) } else { 0 }
}

/// What [`Target::most_entered`](super::wave::Target::most_entered) returns.
pub(crate) open spec fn most_entered(captures: int, round: int, later_captures: int, later_passes: int) -> int {
    let in_time = round + later_captures - 2 * captures - later_passes;
    let earlier = captures - later_captures;
    if in_time < 0 { 0 } else if in_time < earlier { in_time } else { earlier }
}

/// No wave of any play enters more tiles than the planner allows.
///
/// The planner drops tiles that a wave passes for nothing, so this holds for every part
/// `kept` of the tiles that the waves entered.
pub(crate) proof fn waves_fit(map: Map, play: Play, kept: spec_fn(int, int) -> bool, wave: nat)
    requires
        is_play(map, play),
        0 < wave <= play.len(),
        forall|x: int, w: int| #[trigger] kept(x, w) ==> (state(play, play.len()).entered)(x, w),
    ensures
        ({
            let round = play.len();
            let s = state(play, round);
            let all = captures(map, s, round as int);
            let later = all - captures(map, s, wave as int);
            let later_passes = sizes(map, kept, wave as int + 1, round + 1) - later;
            size(map, kept, wave as int) <= most_entered(all as int, round as int, later, later_passes)
        }),
{
    let round = play.len();
    let end = round + 1;
    let s = state(play, round);
    captures_take_time(map, play, round, wave);
    entries_take_time(map, play, round, wave, end);
    invariants(map, play, round);

    let (all, some) = (sizes_from(map, s.entered, wave as int), sizes_from(map, kept, wave as int));
    assert forall|w: int| #![trigger all(w)] 0 <= w < end implies some(w) <= all(w) by {
        smaller(tiles_of(kept, w), tiles_of(s.entered, w), map.tiles);
    }
    smaller(some, all, end);
    change(some, sizes_from(map, kept, wave as int + 1), end, wave as int);
    smaller(tiles_of(kept, wave as int), captured(s, wave as int), map.tiles);
}

/// The rules do allow plays, so the theorems are about something.
proof fn a_play_captures_a_tile()
    ensures
        ({
            let map = Map { tiles: 2, near: |a: int, b: int| true };
            let play: Play = seq![None, None, Some(Move { start: 0, end: 1, armies: 1 })];
            is_play(map, play) && captures(map, state(play, 3), 3) == 1
        }),
{
    let map = Map { tiles: 2, near: |a: int, b: int| true };
    let play: Play = seq![None, None, Some(Move { start: 0, end: 1, armies: 1 })];
    reveal_with_fuel(state, 4);
    reveal_with_fuel(total, 3);
    assert forall|t: int| 0 <= t < play.len() && (#[trigger] play[t]).is_some()
        implies is_legal(map, state(play, t as nat), play[t].unwrap()) by {
        assert(t == 2);
    }
}

// The rest are the steps of these proofs.

/// Armies that the waves up to `last` brought, as far as tiles still have them.
pub(crate) open spec fn brought(map: Map, s: State, last: int) -> int {
    total(share(s, last), map.tiles)
}

pub(crate) open spec fn share(s: State, last: int) -> spec_fn(int) -> int {
    |x: int|
        if x == 0 {
            0
        } else if 0 < (s.wave)(x) <= last {
            (s.armies)(x) as int
        } else if 0 < (s.captor)(x) <= last {
            1
        } else {
            0
        }
}

pub(crate) open spec fn owned(s: State) -> spec_fn(int) -> int {
    |x: int| (s.armies)(x) as int
}

pub(crate) open spec fn holds(map: Map, s: State, turn: nat) -> bool {
    &&& (s.wave)(0) == 0 && (s.captor)(0) == 0 && (s.armies)(0) >= 1
    &&& total(owned(s), map.tiles) == 1 + turn / 2
    &&& forall|x: int| #![trigger (s.wave)(x)] #![trigger (s.captor)(x)]
            0 < x < map.tiles ==> is_consistent(s, x, turn)
    // A wave passes a tile only after an earlier one captured it.
    &&& forall|x: int, w: int| #[trigger] (s.entered)(x, w)
            ==> 0 < x < map.tiles && 0 < (s.captor)(x) <= w <= (s.wave)(x)
}

pub(crate) open spec fn is_consistent(s: State, x: int, turn: nat) -> bool {
    let (wave, captor) = ((s.wave)(x), (s.captor)(x));
    &&& ((s.armies)(x) > 0) == (wave > 0) && (captor > 0) == (wave > 0)
    &&& 0 <= captor <= wave <= turn
    &&& wave > 0 ==> (s.entered)(x, wave) && (s.entered)(x, captor)
}

pub(crate) proof fn invariants(map: Map, play: Play, turn: nat)
    requires
        is_play(map, play),
        turn <= play.len(),
    ensures
        holds(map, state(play, turn), turn),
    decreases turn,
{
    if turn == 0 {
        let none = |x: int| 0int;
        nothing(none, map.tiles);
        change(none, owned(start()), map.tiles, 0);
    } else {
        let before = (turn - 1) as nat;
        invariants(map, play, before);
        assert(play[before as int].is_some() ==> is_legal(map, state(play, before), play[before as int].unwrap()));
        one_turn(map, state(play, before), play[before as int], before);
    }
}

proof fn one_turn(map: Map, s: State, m: Option<Move>, turn: nat)
    requires
        map.tiles > 0,
        holds(map, s, turn),
        m.is_some() ==> is_legal(map, s, m.unwrap()),
    ensures
        holds(map, next(s, m, turn), turn + 1),
{
    let after = next(s, m, turn);
    let moved = match m { Some(m) => play_move(s, m, turn), None => s };
    if let Some(m) = m {
        let left = |x: int| (s.armies)(x) - if x == m.start { m.armies as int } else { 0 };
        change(owned(s), left, map.tiles, m.start);
        change(left, owned(moved), map.tiles, m.end);
        assert(m.start != 0 ==> (s.wave)(m.start) > 0);
        assert(m.end != 0 ==> (s.wave)(m.end) >= 0);
    }
    change(owned(moved), owned(after), map.tiles, 0);
    assert forall|x: int| #![trigger (after.wave)(x)] #![trigger (after.captor)(x)]
            0 < x < map.tiles implies is_consistent(after, x, turn + 1) by {
        assert(is_consistent(s, x, turn));
    }
}

/// Waves bring nothing new once they have left, and lose the armies that later ones take.
pub(crate) proof fn nothing_more_comes(map: Map, play: Play, turn: nat, last: nat)
    requires
        is_play(map, play),
        last <= turn < play.len(),
    ensures
        ({
            let (s, m) = (state(play, turn), play[turn as int]);
            brought(map, state(play, turn + 1), last as int) <= brought(map, s, last as int)
                - if m.is_some() && takes_over(s, m.unwrap(), turn, last as int) { (s.armies)(m.unwrap().end) - 1 } else { 0 }
        }),
{
    a_turn_is_legal(map, play, turn);
    let s = state(play, turn);
    let (old, new) = (share(s, last as int), share(state(play, turn + 1), last as int));
    if let Some(m) = play[turn as int] {
        assert(m.start != 0 ==> is_consistent(s, m.start, turn));
        assert(m.end != 0 ==> is_consistent(s, m.end, turn));
        let left = |x: int| if x == m.start { new(x) } else { old(x) };
        change(old, left, map.tiles, m.start);
        change(left, new, map.tiles, m.end);
    } else {
        same(old, new, map.tiles);
    }
}

/// Whether a wave after `last` takes the armies of one up to `last`.
pub(crate) open spec fn takes_over(s: State, m: Move, turn: nat, last: int) -> bool {
    m.end != 0 && last < mover(s, m, turn) && 0 < (s.wave)(m.end) <= last
}

/// The general needs two turns for every tile that the waves up to `last` capture.
pub(crate) proof fn captures_take_time(map: Map, play: Play, turn: nat, last: nat)
    requires
        is_play(map, play),
        0 < last <= turn <= play.len(),
    ensures
        2 * captures(map, state(play, turn), last as int) <= last - 1,
        2 * brought(map, state(play, turn), last as int) <= last - 1,
    decreases turn,
{
    let s = state(play, turn);
    let before = (turn - 1) as nat;
    invariants(map, play, turn);
    invariants(map, play, before);
    let m = play[before as int];
    assert(m.is_some() ==> is_legal(map, state(play, before), m.unwrap()));
    if turn > last {
        captures_take_time(map, play, before, last);
        nothing_more_comes(map, play, before, last);
    } else {
        // One army is always at the general, and one more if it was just made.
        let outside = |x: int| if x == 0 { 0int } else { (s.armies)(x) as int };
        smaller(share(s, last as int), outside, map.tiles);
        change(owned(s), outside, map.tiles, 0);
        assert(before % 2 == 1 ==> (s.armies)(0) >= 2);
    }
    smaller(captured(s, last as int), share(s, last as int), map.tiles);
}

/// Whether a move takes a wave from `first` on into a tile that it was not on yet.
pub(crate) open spec fn is_entry(s: State, m: Option<Move>, turn: nat, first: int) -> bool {
    m.is_some() && {
        let (m, mover) = (m.unwrap(), mover(s, m.unwrap(), turn));
        m.end != 0 && first <= mover && (s.wave)(m.end) <= mover && !(s.entered)(m.end, mover)
    }
}

/// One turn adds at most one tile to the waves from `first` on.
pub(crate) proof fn one_entry(map: Map, s: State, m: Option<Move>, turn: nat, first: nat, end: nat)
    requires
        map.tiles > 0,
        holds(map, s, turn),
        m.is_some() ==> is_legal(map, s, m.unwrap()),
        0 < first,
        turn + 1 < end,
    ensures
        sizes(map, next(s, m, turn).entered, first as int, end)
            == sizes(map, s.entered, first as int, end) + if is_entry(s, m, turn, first as int) { 1int } else { 0 },
{
    let after = next(s, m, turn);
    let (old, new) = (sizes_from(map, s.entered, first as int), sizes_from(map, after.entered, first as int));
    let who = if m.is_some() { mover(s, m.unwrap(), turn) } else { 0 };
    let at = if m.is_some() { m.unwrap().end } else { 0 };
    assert(m.is_some() && m.unwrap().start != 0 ==> is_consistent(s, m.unwrap().start, turn));
    assert forall|w: int| #![trigger old(w)] #![trigger new(w)] 0 <= w < end && w != who implies old(w) == new(w) by {
        same(tiles_of(s.entered, w), tiles_of(after.entered, w), map.tiles);
    }
    change(old, new, end, who);
    change(tiles_of(s.entered, who), tiles_of(after.entered, who), map.tiles, at);
}

/// Every tile that a wave enters takes a turn after the wave left.
pub(crate) proof fn entries_take_time(map: Map, play: Play, turn: nat, first: nat, end: nat)
    requires
        is_play(map, play),
        0 < first,
        turn <= play.len(),
        turn < end,
    ensures
        sizes(map, state(play, turn).entered, first as int, end) <= if turn + 1 >= first { turn + 1 - first } else { 0 },
    decreases turn,
{
    let s = state(play, turn);
    if turn + 1 <= first {
        let all = sizes_from(map, s.entered, first as int);
        invariants(map, play, turn);
        assert forall|w: int| 0 <= w < end implies #[trigger] all(w) == 0 by {
            if w >= first {
                nothing(tiles_of(s.entered, w), map.tiles);
            }
        }
        nothing(all, end);
    } else {
        let before = (turn - 1) as nat;
        entries_take_time(map, play, before, first, end);
        a_turn_is_legal(map, play, before);
        one_entry(map, state(play, before), play[before as int], before, first, end);
    }
}

pub(crate) proof fn a_turn_is_legal(map: Map, play: Play, turn: nat)
    requires
        is_play(map, play),
        turn < play.len(),
    ensures
        holds(map, state(play, turn), turn),
        play[turn as int].is_some() ==> is_legal(map, state(play, turn), play[turn as int].unwrap()),
        state(play, turn + 1) == next(state(play, turn), play[turn as int], turn),
{
    invariants(map, play, turn);
    assert(play[turn as int].is_some() ==> is_legal(map, state(play, turn), play[turn as int].unwrap()));
}

pub(crate) proof fn change(f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: nat, at: int)
    requires
        0 <= at < n,
        forall|x: int| #![trigger f(x)] #![trigger g(x)] 0 <= x < n && x != at ==> f(x) == g(x),
    ensures
        total(g, n) + f(at) == total(f, n) + g(at),
    decreases n,
{
    if at == n - 1 {
        same(f, g, (n - 1) as nat);
    } else {
        change(f, g, (n - 1) as nat, at);
    }
}

pub(crate) proof fn same(f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: nat)
    requires
        forall|x: int| #![trigger f(x)] #![trigger g(x)] 0 <= x < n ==> f(x) == g(x),
    ensures
        total(f, n) == total(g, n),
    decreases n,
{
    if n > 0 {
        same(f, g, (n - 1) as nat);
    }
}

pub(crate) proof fn smaller(f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: nat)
    requires
        forall|x: int| #![trigger f(x)] #![trigger g(x)] 0 <= x < n ==> f(x) <= g(x),
    ensures
        total(f, n) <= total(g, n),
    decreases n,
{
    if n > 0 {
        smaller(f, g, (n - 1) as nat);
    }
}

pub(crate) proof fn added(f: spec_fn(int) -> int, g: spec_fn(int) -> int, sum: spec_fn(int) -> int, n: nat)
    requires
        forall|x: int| #![trigger sum(x)] 0 <= x < n ==> sum(x) == f(x) + g(x),
    ensures
        total(sum, n) == total(f, n) + total(g, n),
    decreases n,
{
    if n > 0 {
        added(f, g, sum, (n - 1) as nat);
    }
}

pub(crate) proof fn nothing(f: spec_fn(int) -> int, n: nat)
    requires
        forall|x: int| 0 <= x < n ==> #[trigger] f(x) == 0,
    ensures
        total(f, n) == 0,
    decreases n,
{
    if n > 0 {
        nothing(f, (n - 1) as nat);
    }
}

} // verus!
