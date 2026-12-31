import { indexThoughts, ReplayFrames } from "./history.ts";
import { nextPov } from "./frame.ts";
import type { GameUpdate } from "./frame.ts";
import type { Thoughts } from "./draw.ts";

export type Replay = {
  id: string;
  usernames: string[];
  colors: number[];
  teams: number[];
  updates: GameUpdate[];
  /** What bots on this computer thought in the game, by player. */
  thoughts: [player: number, thoughts: Thoughts][];
};

/** How many times faster than a game a replay can play. */
export const SPEEDS = [1, 5, 10, 25];
/** The updates between two rounds, in which every tile gains an army. */
const ROUND = 50;

/** A replay and the place in it. */
export class Playback {
  readonly replay: Replay;
  readonly #history: ReplayFrames;
  index = $state(0);
  isPlaying = $state(false);
  speed = $state(1);
  /** The players whose sight is on the board, or none for the whole map. */
  pov = $state.raw<readonly number[]>([]);
  readonly #byTurn;
  readonly frame = $derived.by(() => this.#history.at(this.index));

  /** What the bots thought when they saw this frame (latest entry per player). */
  readonly thoughts = $derived.by(() => [...(this.#byTurn.get(this.frame.turn) ?? [])]);

  constructor(replay: Replay) {
    this.replay = replay;
    this.#byTurn = indexThoughts(replay.thoughts);
    this.#history = new ReplayFrames(replay.updates);
  }

  get last(): number {
    return this.replay.updates.length - 1;
  }

  seek(index: number) {
    this.index = Math.min(Math.max(index, 0), this.last);
  }

  jump(turn: number) {
    const index = this.replay.updates.findIndex((update) => update.turn >= turn);
    this.isPlaying = false;
    this.seek(index < 0 ? this.last : index);
  }

  step(by: 1 | -1) {
    this.isPlaying = false;
    this.seek(this.index + by);
  }

  /** Goes to where the next round begins, or to the last beginning before this frame. */
  stepRound(by: 1 | -1) {
    const from =
      by > 0 ? this.frame.turn + ROUND : (this.replay.updates[this.index - 1]?.turn ?? 0);
    this.jump(Math.floor(from / ROUND) * ROUND);
  }

  /** Takes the next speed, up to the last one. */
  changeSpeed(by: 1 | -1) {
    this.speed = SPEEDS[SPEEDS.indexOf(this.speed) + by] ?? this.speed;
  }

  cyclePov() {
    if (this.frame.visible) this.pov = nextPov(this.pov, this.replay.usernames.length);
  }

  toggle() {
    if (this.index === this.last) this.index = 0;
    this.isPlaying = !this.isPlaying;
  }

  /** Shows the next frame of the auto play, which stops at the end. */
  tick() {
    this.seek(this.index + 1);
    if (this.index === this.last) this.isPlaying = false;
  }
}
