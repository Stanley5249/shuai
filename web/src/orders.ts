import { MOUNTAIN, neighbors } from "./board.ts";
import type { Board } from "./board.ts";

export type Order = { start: number; end: number; half: boolean; index: number };

/** The player's cursor, and the moves the server has not taken yet. */
export type Orders = {
  queue: Order[];
  /** The tile the next move starts from. */
  selected: number | undefined;
  /** Whether the next move takes half of the army. */
  half: boolean;
  nextIndex: number;
};

export const NO_ORDERS: Orders = { queue: [], selected: undefined, half: false, nextIndex: 1 };

export function select(orders: Orders, tile: number | undefined): Orders {
  return { ...orders, selected: tile, half: false };
}

export function toggleHalf(orders: Orders): Orders {
  return { ...orders, half: orders.selected !== undefined && !orders.half };
}

/** Queues a move from the selected tile and moves the selection along. */
export function move(orders: Orders, board: Board, end: number): Orders {
  const { queue, selected, half, nextIndex } = orders;
  if (selected === undefined || !neighbors(board, selected).includes(end)) return orders;
  if (board.terrain[end] === MOUNTAIN) return orders;
  return {
    queue: [...queue, { start: selected, end, half, index: nextIndex }],
    selected: end,
    half: false,
    nextIndex: nextIndex + 1,
  };
}

/** Drops the newest move and returns the selection to its start. */
export function undo(orders: Orders): Orders {
  const last = orders.queue.at(-1);
  if (!last) return orders;
  return { ...select(orders, last.start), queue: orders.queue.slice(0, -1) };
}

/** Drops every move and returns the selection to where they started. */
export function clear(orders: Orders): Orders {
  const first = orders.queue[0];
  return first ? { ...select(orders, first.start), queue: [] } : orders;
}

/** Drops the moves that the server took from its queue, whether they worked or not. */
export function confirm(orders: Orders, attackIndex: number): Orders {
  return { ...orders, queue: orders.queue.filter(({ index }) => index > attackIndex) };
}
