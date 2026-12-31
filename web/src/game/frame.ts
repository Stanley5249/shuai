import { FOG, FOG_OBSTACLE, MOUNTAIN } from "./board.ts";

export type Score = {
  i: number;
  total: number;
  tiles: number;
  dead: boolean;
};

/** What the server sends each turn. Lists named `diff` hold the change since the last one. */
export type GameUpdate = {
  turn: number;
  attackIndex?: number | null | undefined;
  generals: number[];
  map_diff: number[];
  cities_diff: number[];
  scores: Score[];
  /** For each tile, one bit for each player who sees it. Only a whole map has it. */
  rawVisible?: number[];
};

/** The board of one turn. Live games, watching and replays all show frames. */
export type Frame = {
  turn: number;
  attackIndex: number;
  width: number;
  height: number;
  armies: number[];
  terrain: number[];
  cities: number[];
  generals: number[];
  scores: Score[];
  visible: number[] | undefined;
  /** For each fallen general, the players who have seen its replacement city. */
  fallen: ReadonlyMap<number, number>;
  /** The numbers that the next `map_diff` changes. */
  map: number[];
};

/** Applies a list that alternates how many numbers stay with how many new ones follow. */
export function patch(old: number[], diff: number[]): number[] {
  const next: number[] = [];
  for (let at = 0; at < diff.length;) {
    const same = diff[at++] ?? 0;
    for (let count = 0; count < same; count++) next.push(old[next.length] ?? 0);
    const changed = diff[at++] ?? 0;
    for (let count = 0; count < changed; count++) next.push(diff[at++] ?? 0);
  }
  return next;
}

export function advance(previous: Frame | undefined, update: GameUpdate): Frame {
  const map = patch(previous?.map ?? [], update.map_diff);
  const [width = 0, height = 0] = map;
  const size = width * height;
  const fallen = new Map(previous?.fallen);
  if (update.rawVisible) {
    previous?.generals.forEach((home, i) => {
      if (home >= 0 && update.generals[i] === -1) fallen.set(home, 0);
    });
    for (const [home, mask] of fallen) {
      fallen.set(home, mask | (update.rawVisible[home] ?? 0));
    }
  }
  return {
    turn: update.turn,
    attackIndex:
      typeof update.attackIndex === "number" ? update.attackIndex : (previous?.attackIndex ?? 0),
    width,
    height,
    armies: map.slice(2, 2 + size),
    terrain: map.slice(2 + size, 2 + 2 * size),
    cities: patch(previous?.cities ?? [], update.cities_diff),
    generals: update.generals,
    scores: update.scores,
    visible: update.rawVisible,
    fallen,
    map,
  };
}

/**
 * Covers a whole map with the fog that some players share. Together they see what any of them sees.
 * No players means nobody's fog, so it shows the whole map.
 */
export function seenBy(frame: Frame, players: readonly number[]): Frame {
  const { visible, cities, scores } = frame;
  if (!players.length || !visible) return frame;
  const isDead = (player: number) => scores.some(({ i, dead }) => i === player && dead);
  // The game reveals the map to a defeated player, but that view adds nothing to those who play on.
  const watching = players.filter((player) => !isDead(player));
  if (!watching.length) return frame;
  if (scores.length > 1 && scores.filter(({ dead }) => !dead).length < 2) return frame;
  const eyes = watching.reduce((mask, player) => mask | (1 << player), 0);
  const sees = (tile: number) => ((visible[tile] ?? 0) & eyes) !== 0;
  const hidden = new Set(
    cities.filter((tile) => {
      const known = frame.fallen.get(tile);
      return known === undefined || (known & eyes) !== 0;
    }),
  );
  const fog = (tile: number) =>
    frame.terrain[tile] === MOUNTAIN || hidden.has(tile) ? FOG_OBSTACLE : FOG;
  return {
    ...frame,
    armies: frame.armies.map((army, tile) => (sees(tile) ? army : 0)),
    terrain: frame.terrain.map((terrain, tile) => (sees(tile) ? terrain : fog(tile))),
    cities: cities.filter(sees),
    generals: frame.generals.map((tile) => (sees(tile) ? tile : -1)),
  };
}

/** The next choice of eyes: each player alone, then all of them together, then the whole map. */
export function nextPov(pov: readonly number[], players: number): number[] {
  const [first = -1] = pov;
  if (pov.length > 1) return [];
  if (first + 1 < players) return [first + 1];
  return players > 1 ? Array.from({ length: players }, (_, player) => player) : [];
}
