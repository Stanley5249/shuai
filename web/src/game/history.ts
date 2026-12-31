import type { Thoughts } from "./draw.ts";
import { advance } from "./frame.ts";
import type { Frame, GameUpdate } from "./frame.ts";

/** Keeps the last report for each player at each update. */
export function indexThoughts(reports: [number, Thoughts][]) {
  const byTurn = new Map<number, Map<number, Thoughts>>();
  for (const [player, report] of reports) {
    const entries = byTurn.get(report.turn) ?? new Map<number, Thoughts>();
    entries.set(player, report);
    byTurn.set(report.turn, entries);
  }
  return byTurn;
}

const INTERVAL = 32;

/** Decodes on demand and keeps every 32nd frame for rewinding. */
export class ReplayFrames {
  readonly #updates: GameUpdate[];
  readonly #checkpoints: Frame[] = [];
  #index = -1;
  #frame: Frame | undefined;

  constructor(updates: GameUpdate[]) {
    this.#updates = updates;
  }

  at(index: number): Frame {
    const checkpoint = Math.min(Math.floor(index / INTERVAL), this.#checkpoints.length - 1);
    if (index < this.#index || checkpoint * INTERVAL > this.#index) {
      this.#index = checkpoint * INTERVAL;
      this.#frame = this.#checkpoints[checkpoint];
    }
    while (this.#index < index) {
      const update = this.#updates[this.#index + 1];
      if (!update) throw new Error("Missing replay update.");
      this.#frame = advance(this.#frame, update);
      this.#index++;
      if (this.#index % INTERVAL === 0) this.#checkpoints.push(this.#frame);
    }
    if (!this.#frame) throw new Error("The replay is empty.");
    return this.#frame;
  }
}
