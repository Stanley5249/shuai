/** Keeps one seek in flight and skips intermediate slider positions. */
export class ReplayCursor {
  #target = 0;
  #pending: Promise<void> | undefined;

  get pending() {
    return this.#pending;
  }

  position(turn: number) {
    return this.#pending ? this.#target : turn;
  }

  seek(turn: number, show: (turn: number) => Promise<void>) {
    this.#target = turn;
    return (this.#pending ??= this.#drain(show));
  }

  async #drain(show: (turn: number) => Promise<void>) {
    try {
      for (;;) {
        const turn = this.#target;
        await show(turn);
        if (this.#target === turn) return;
      }
    } finally {
      this.#pending = undefined;
    }
  }
}
