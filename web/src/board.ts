import type { GameUpdate } from "./protocol.ts";

export const EMPTY = -1;
export const MOUNTAIN = -2;
export const FOG = -3;
export const FOG_OBSTACLE = -4;

/** What the viewer sees after one turn. A terrain value of 0 or more is the owner. */
export type Board = {
  width: number;
  height: number;
  armies: number[];
  terrain: number[];
  cities: Set<number>;
  /** Each player's general, or -1 while it is hidden. */
  generals: number[];
};

/** Applies a list of `unchanged count, changed count, ...values` runs. */
export function applyDiff(old: number[], diff: number[]): number[] {
  const next: number[] = [];
  let position = 0;
  while (position < diff.length) {
    const same = diff[position] ?? 0;
    const changed = diff[position + 1] ?? 0;
    next.push(...old.slice(next.length, next.length + same));
    next.push(...diff.slice(position + 2, position + 2 + changed));
    position += 2 + changed;
  }
  return next;
}

/** Rebuilds boards from updates, which each hold only the difference to the last one. */
export class BoardReader {
  #map: number[] = [];
  #cities: number[] = [];

  read(update: GameUpdate): Board {
    this.#map = applyDiff(this.#map, update.map_diff);
    this.#cities = applyDiff(this.#cities, update.cities_diff);
    const [width = 0, height = 0] = this.#map;
    const size = width * height;
    return {
      width,
      height,
      armies: this.#map.slice(2, 2 + size),
      terrain: this.#map.slice(2 + size, 2 + 2 * size),
      cities: new Set(this.#cities),
      generals: update.generals,
    };
  }
}

/** The tiles one step away in the four move directions. */
export function neighbors(board: Board, tile: number): number[] {
  const column = tile % board.width;
  return [
    ...(column > 0 ? [tile - 1] : []),
    ...(column < board.width - 1 ? [tile + 1] : []),
    ...(tile >= board.width ? [tile - board.width] : []),
    ...(tile < board.width * (board.height - 1) ? [tile + board.width] : []),
  ];
}

/** Hides what a team does not see on a fully visible board. */
export function hideFrom(board: Board, team: number, teams: number[]): Board {
  const { width, height } = board;
  const visible = new Set<number>();
  for (const [tile, owner] of board.terrain.entries()) {
    if (owner < 0 || teams[owner] !== team) continue;
    for (const row of [-width, 0, width]) {
      for (const column of [-1, 0, 1]) {
        const x = (tile % width) + column;
        if (x >= 0 && x < width) visible.add(tile + row + column);
      }
    }
  }
  return {
    width,
    height,
    armies: board.armies.map((army, tile) => (visible.has(tile) ? army : 0)),
    terrain: board.terrain.map((terrain, tile) => {
      if (visible.has(tile)) return terrain;
      return terrain === MOUNTAIN || board.cities.has(tile) ? FOG_OBSTACLE : FOG;
    }),
    cities: new Set([...board.cities].filter((city) => visible.has(city))),
    generals: board.generals.map((general) => (visible.has(general) ? general : -1)),
  };
}
