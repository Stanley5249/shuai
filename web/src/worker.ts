/** Runs the simulator and network off the UI thread. */
import moduleUrl from "../../target/wasm32-unknown-unknown/release/shuai_sim_wasm.wasm?url";
import { Sim } from "./sim.ts";
import type { Attack, NewGame } from "./sim.ts";

export type WorkerCall =
  | { type: "bots" }
  | { type: "create"; game: NewGame; viewer: number | undefined }
  | { type: "open"; file: Uint8Array; viewer: number | undefined }
  | { type: "tick"; viewer: number | undefined }
  | { type: "seek"; turn: number; viewer: number | undefined }
  | { type: "branch"; viewer: number | undefined }
  | { type: "assign"; player: number; bot: string | null; viewer: number | undefined }
  | { type: "attack"; player: number; attack: Attack; viewer: number | undefined }
  | {
      type: "command";
      command: "undo" | "clear" | "surrender";
      player: number;
      viewer: number | undefined;
    }
  | { type: "view"; viewer: number | undefined }
  | { type: "think"; player: number }
  | { type: "record" };

export type WorkerRequest = { id: number; call: WorkerCall };
export type WorkerResponse = { id: number; ok?: unknown; error?: string };

type WorkerScope = {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: WorkerResponse, transfer?: Transferable[]) => void;
};

const scope = globalThis as unknown as WorkerScope;

const compiled = WebAssembly.compileStreaming(fetch(moduleUrl));
const network = fetch("/network").then((response) => (response.ok ? response.bytes() : undefined));

const sim = Promise.all([compiled, network]).then(([module, weights]) => new Sim(module, weights));

async function handle(call: WorkerCall): Promise<unknown> {
  const instance = await sim;
  switch (call.type) {
    case "bots":
      return instance.bots();
    case "create": {
      const start = instance.create(call.game);
      return { start, view: instance.view(call.viewer), bots: instance.bots() };
    }
    case "open": {
      const start = instance.open(call.file);
      return { start, view: instance.view(call.viewer), bots: instance.bots() };
    }
    case "tick":
      instance.tick();
      return instance.view(call.viewer);
    case "seek":
      instance.seek(call.turn);
      return instance.view(call.viewer);
    case "branch":
      instance.branch();
      return instance.view(call.viewer);
    case "assign":
      instance.assign(call.player, call.bot);
      return instance.view(call.viewer);
    case "attack":
      instance.attack(call.player, call.attack);
      return instance.view(call.viewer);
    case "command":
      instance.command(call.command, call.player);
      return instance.view(call.viewer);
    case "view":
      return instance.view(call.viewer);
    case "think":
      return instance.think(call.player);
    case "record":
      return instance.record();
  }
}

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { id, call } = event.data;
  void handle(call).then(
    (ok) => {
      if (ok instanceof Uint8Array) {
        scope.postMessage({ id, ok }, [ok.buffer]);
      } else {
        scope.postMessage({ id, ok });
      }
    },
    (reason: unknown) => {
      const error = reason instanceof Error ? reason.message : String(reason);
      scope.postMessage({ id, error });
    },
  );
};
