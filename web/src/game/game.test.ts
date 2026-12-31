import { expect, test } from "bun:test";
import { EMPTY, FOG, FOG_OBSTACLE, MOUNTAIN } from "./board.ts";
import { click, move, step } from "./cursor.ts";
import { advance, nextPov, seenBy } from "./frame.ts";
import type { GameUpdate } from "./frame.ts";
import { indexThoughts, ReplayFrames } from "./history.ts";
import { numberSize } from "./theme.ts";
import { formatTurn, parseTurn } from "./turn.ts";
import { readRoute } from "../route.ts";

/** Four columns and two rows. Player 0 owns the first two tiles, and player 1 the last. */
const FIRST: GameUpdate = {
  turn: 9,
  attackIndex: 0,
  generals: [0, 7],
  map_diff: [0, 18, 4, 2, 5, 3, 0, 40, 0, 0, 0, 3, 0, 0, EMPTY, EMPTY, EMPTY, MOUNTAIN, EMPTY, 1],
  cities_diff: [0, 1, 3],
  scores: [],
  rawVisible: [1, 1, 1, 2, 1, 1, 2, 2],
};
const FRAME = advance(undefined, FIRST);
const at = (tile: number, half = false) => ({ tile, half });

test.each([
  { name: "an own tile", from: undefined, tile: 0, owns: true, action: { cursor: at(0) } },
  { name: "a foreign tile", from: undefined, tile: 7, owns: false, action: { cursor: undefined } },
  { name: "the selected tile", from: at(0), tile: 0, owns: true, action: { cursor: at(0, true) } },
  {
    name: "it a third time",
    from: at(0, true),
    tile: 0,
    owns: true,
    action: { cursor: undefined },
  },
  {
    name: "a neighbor of half an army",
    from: at(0, true),
    tile: 4,
    owns: false,
    action: { cursor: at(4), attack: { start: 0, end: 4, half: true } },
  },
])("clicks $name", ({ from, tile, owns, action }) => {
  expect(click(FRAME, from, tile, owns)).toEqual(action);
});

test.each([
  { name: "a mountain", from: 1, end: 5 },
  { name: "a tile that is not adjacent", from: 0, end: 2 },
  { name: "the next row past the edge", from: 3, end: 4 },
])("does not move into $name", ({ from, end }) => {
  expect(move(FRAME, at(from), end)).toEqual({ cursor: at(from) });
  expect(step(FRAME, at(from), end)).toEqual(at(from));
});

test("an update changes only what it names", () => {
  const next = advance(FRAME, {
    ...FIRST,
    turn: 10,
    // Two armies of the first tile go to the second one.
    map_diff: [2, 2, 1, 7, 14],
    cities_diff: [1],
  });
  expect(next.armies).toEqual([1, 7, 0, 40, 0, 0, 0, 3]);
  expect(next.terrain).toEqual(FRAME.terrain);
  expect(next.cities).toEqual([3]);
});

test("fog hides what a player does not see", () => {
  const { armies, terrain, cities, generals } = seenBy(FRAME, [0]);
  expect(armies).toEqual([5, 3, 0, 0, 0, 0, 0, 0]);
  expect(terrain).toEqual([0, 0, EMPTY, FOG_OBSTACLE, EMPTY, MOUNTAIN, FOG, FOG]);
  expect(cities).toEqual([]);
  expect(generals).toEqual([0, -1]);
});

test("a dot marks the second half of a turn", () => {
  expect([84, 85].map(formatTurn)).toEqual(["42", "42."]);
  expect(["42", " 42. ", "", "x", "4.5"].map(parseTurn)).toEqual([
    84,
    85,
    undefined,
    undefined,
    undefined,
  ]);
});

test("null or omitted attackIndex preserves the previous acked index", () => {
  const after = advance(
    { ...FRAME, attackIndex: 7 },
    { ...FIRST, turn: 10, attackIndex: null, map_diff: [18], cities_diff: [1] },
  );
  expect(after.attackIndex).toBe(7);
  const omitted = advance(
    { ...FRAME, attackIndex: 9 },
    { ...FIRST, turn: 11, attackIndex: undefined, map_diff: [18], cities_diff: [1] },
  );
  expect(omitted.attackIndex).toBe(9);
});

test("readRoute handles malformed percent-encoding without throwing", () => {
  const route = readRoute({ pathname: "/replays/bad%2", searchParams: new URLSearchParams() });
  expect(route).toEqual({ name: "replay", id: "bad%2" });
});

test("a defeated player sees the revealed map even when their visibility mask is empty", () => {
  const scores = [0, 1, 2].map((i) => ({ i, dead: i === 1, total: 0, tiles: 0 }));
  const frame = { ...FRAME, scores, visible: FIRST.rawVisible?.map((mask) => mask & ~2) };
  expect(seenBy(frame, [1])).toBe(frame);
  expect(seenBy(frame, [0]).generals).toEqual([0, -1]);
  const won = { ...frame, scores: scores.slice(0, 2) };
  expect(seenBy(won, [0])).toBe(won);
});

test("switching POV never masks the next player's source frame", () => {
  const first = seenBy(FRAME, [0]);
  expect(seenBy(FRAME, [1]).generals).toEqual([-1, 7]);
  expect(seenBy(FRAME, []).generals).toEqual([0, 7]);
  expect(seenBy(FRAME, [0])).toEqual(first);
});

test("every choice of players shows the tiles that any of them sees", () => {
  // Three players on eight tiles. Nobody sees the last one.
  const visible = [1, 2, 4, 3, 5, 6, 7, 0];
  const scores = [0, 1, 2].map((i) => ({ i, dead: false, total: 0, tiles: 0 }));
  const terrain = Array<number>(8).fill(EMPTY);
  const frame = { ...FRAME, scores, visible, terrain, cities: [] };
  const seen = (players: number[]) =>
    seenBy(frame, players).terrain.flatMap((each, tile) => (each === FOG ? [] : [tile]));
  for (let mask = 1; mask < 8; mask++) {
    const players = [0, 1, 2].filter((player) => mask & (1 << player));
    const any = new Set(players.flatMap((player) => seen([player])));
    expect(seen(players)).toEqual([...any].toSorted());
    expect(seen(players.toReversed())).toEqual(seen(players));
  }
  expect(seen([0, 1, 2])).not.toContain(7);
  expect(seen([])).toContain(7);
  // A defeated player adds nothing to the others.
  frame.scores = scores.map((score) => ({ ...score, dead: score.i === 2 }));
  expect(seen([0, 1, 2])).toEqual(seen([0, 1]));
});

test("P goes through each player, all of them and the whole map", () => {
  expect(nextPov([], 3)).toEqual([0]);
  expect(nextPov([0], 3)).toEqual([1]);
  expect(nextPov([2], 3)).toEqual([0, 1, 2]);
  expect(nextPov([0, 2], 3)).toEqual([]);
  expect(nextPov([0], 1)).toEqual([]);
});

test("fog only marks a fallen general as a city after seeing the city", () => {
  const fall = {
    ...FIRST,
    generals: [0, -1],
    cities_diff: [1, 1, 7],
    map_diff: [18],
  };
  const hidden = advance(FRAME, fall);
  const discovered = advance(hidden, {
    ...fall,
    cities_diff: [2],
    rawVisible: Array<number>(8).fill(3),
  });
  const later = advance(discovered, { ...fall, cities_diff: [2] });
  expect(seenBy(later, [0]).terrain[7]).toBe(FOG_OBSTACLE);
  expect(seenBy(hidden, [0]).terrain[7]).toBe(FOG);
});

test("bot reports keep the last decision for each turn and player", () => {
  const first = { turn: 9, win: 0.4, general: [], moves: [] };
  const revised = { ...first, win: 0.6 };
  const next = { ...first, turn: 10 };
  const reports = indexThoughts([
    [0, first],
    [1, first],
    [0, revised],
    [0, next],
  ]);
  expect(reports.get(9)?.get(0)).toBe(revised);
  expect(reports.get(9)?.get(1)).toBe(first);
  expect(reports.get(10)?.get(0)).toBe(next);
  expect(reports.get(10)?.has(1)).toBe(false);
});

test("seeking across checkpoints restores fog and map changes in either direction", () => {
  const updates = [FIRST];
  const frames = [FRAME];
  for (let i = 1; i < 100; i++) {
    const update = {
      ...FIRST,
      turn: FIRST.turn + i,
      map_diff: [2, 1, i, 15],
      generals: i < 30 ? [0, 7] : [0, -1],
      cities_diff: i === 30 ? [1, 1, 7] : [i < 30 ? 1 : 2],
      rawVisible: Array<number>(8).fill(i === 62 ? 3 : 2),
    };
    updates.push(update);
    frames.push(advance(frames.at(-1), update));
  }
  const history = new ReplayFrames(updates);
  for (const i of [0, 1, 65, 64, 63, 32, 31, 0, 77, 99, 62, 61, 99]) {
    expect(frames[i]).toEqual(history.at(i));
  }
});

test("army counts grow with the tile only between 8px and 18px", () => {
  for (const ratio of [1, 2]) {
    const sizes = [12, 32, 40, 48, 80].map((cell) => (numberSize(cell * ratio, ratio) * cell) / 32);
    expect(sizes).toEqual([8, 12, 15, 18, 18]);
  }
});
