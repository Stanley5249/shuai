import { advance } from "./frame.ts";
import type { Frame, GameUpdate } from "./frame.ts";

export type Replay = {
  id: string;
  usernames: string[];
  colors: number[];
  teams: number[];
  updates: GameUpdate[];
};

/** A replay and the place in it. It holds every frame, so a jump costs nothing. */
export class Playback {
  readonly replay: Replay;
  readonly frames: Frame[] = [];
  index = $state(0);
  isPlaying = $state(false);
  speed = $state(1);
  readonly frame: Frame = $derived.by(() => {
    const frame = this.frames[this.index];
    if (!frame) throw new Error("The replay is empty.");
    return frame;
  });

  constructor(replay: Replay) {
    this.replay = replay;
    let frame: Frame | undefined;
    for (const update of replay.updates) {
      frame = advance(frame, update);
      this.frames.push(frame);
    }
  }

  get last(): number {
    return this.frames.length - 1;
  }

  seek(index: number) {
    this.index = Math.min(Math.max(index, 0), this.last);
  }

  step(count: number) {
    this.isPlaying = false;
    this.seek(this.index + count);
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
