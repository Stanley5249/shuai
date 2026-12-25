import type { Attack, NewGame, Start, Thoughts, View } from "./sim.ts";
import type { WorkerCall, WorkerResponse } from "./worker.ts";

type Pending = {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
};

/** Typed RPC wrapper over the simulator Web Worker. */
export class SimWorker {
  readonly #worker: Worker;
  readonly #pending = new Map<number, Pending>();
  #nextId = 1;
  #failure?: Error;

  constructor() {
    this.#worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.#worker.onerror = (event) => {
      event.preventDefault();
      this.#stop(new Error(event.message || "The simulator stopped."));
    };
    this.#worker.onmessageerror = () =>
      this.#stop(new Error("Cannot read the simulator response."));
    this.#worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const { id, ok, error } = event.data;
      const entry = this.#pending.get(id);
      if (!entry) return;
      this.#pending.delete(id);
      if (error !== undefined) entry.reject(new Error(error));
      else entry.resolve(ok);
    };
  }

  bots(): Promise<string[]> {
    return this.#call({ type: "bots" }) as Promise<string[]>;
  }

  create(game: NewGame, viewer?: number): Promise<{ start: Start; view: View; bots: string[] }> {
    return this.#call({ type: "create", game, viewer }) as Promise<{
      start: Start;
      view: View;
      bots: string[];
    }>;
  }

  open(file: Uint8Array, viewer?: number): Promise<{ start: Start; view: View; bots: string[] }> {
    return this.#call({ type: "open", file, viewer }) as Promise<{
      start: Start;
      view: View;
      bots: string[];
    }>;
  }

  tick(viewer?: number): Promise<View> {
    return this.#call({ type: "tick", viewer }) as Promise<View>;
  }

  seek(turn: number, viewer?: number): Promise<View> {
    return this.#call({ type: "seek", turn, viewer }) as Promise<View>;
  }

  branch(viewer?: number): Promise<View> {
    return this.#call({ type: "branch", viewer }) as Promise<View>;
  }

  assign(player: number, bot: string | null, viewer?: number): Promise<View> {
    return this.#call({ type: "assign", player, bot, viewer }) as Promise<View>;
  }

  attack(player: number, attack: Attack, viewer?: number): Promise<View> {
    return this.#call({ type: "attack", player, attack, viewer }) as Promise<View>;
  }

  command(command: "undo" | "clear" | "surrender", player: number, viewer?: number): Promise<View> {
    return this.#call({ type: "command", command, player, viewer }) as Promise<View>;
  }

  view(viewer?: number): Promise<View> {
    return this.#call({ type: "view", viewer }) as Promise<View>;
  }

  think(player: number): Promise<Thoughts | null> {
    return this.#call({ type: "think", player }) as Promise<Thoughts | null>;
  }

  record(): Promise<Uint8Array<ArrayBuffer>> {
    return this.#call({ type: "record" }) as Promise<Uint8Array<ArrayBuffer>>;
  }

  #stop(error: Error) {
    this.#failure = error;
    for (const entry of this.#pending.values()) {
      entry.reject(error);
    }
    this.#pending.clear();
    this.#worker.terminate();
  }

  #call(call: WorkerCall): Promise<unknown> {
    if (this.#failure) return Promise.reject(this.#failure);
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#worker.postMessage({ id, call });
      this.#pending.set(id, { resolve, reject });
    });
  }
}
