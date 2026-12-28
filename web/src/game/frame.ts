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
    map,
  };
}

/** Covers a whole map with the fog of one player. */
export function seenBy(frame: Frame, player: number | undefined): Frame {
  const { visible, cities } = frame;
  if (player === undefined || !visible) return frame;
  const sees = (tile: number) => ((visible[tile] ?? 0) & (1 << player)) !== 0;
  const hidden = new Set(cities);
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
