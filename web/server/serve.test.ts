import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { io } from "socket.io-client";
import type { Socket } from "socket.io-client";
import type { Result } from "./match.ts";
import type { ClientEvents, ServerEvents } from "./protocol.ts";
import { serve } from "./serve.ts";

let server: Awaited<ReturnType<typeof serve>>;
let workDir: string;

/** Builds a minimal valid safetensors file for Shuai (width=4, layers=1, heads=1, hidden=4). */
function tinyNetwork(): Uint8Array {
  const [width, layers, heads, hidden] = [4, 1, 1, 4];
  const [tokens, inputs, outputs] = [64, 320, 96];
  const matrices: [string, [number, number]][] = [
    ["embed", [inputs, width]],
    ["place", [tokens, width]],
    ["0.attend", [width, 3 * width]],
    ["0.join", [width, width]],
    ["0.widen", [width, hidden]],
    ["0.narrow", [hidden, width]],
    ["answer", [width, outputs]],
  ];
  const header: Record<string, unknown> = {
    __metadata__: {
      width: String(width),
      layers: String(layers),
      heads: String(heads),
      hidden: String(hidden),
    },
  };
  let offset = 0;
  for (const [name, shape] of matrices) {
    const bytes = shape[0] * shape[1] * 4;
    header[name] = { dtype: "F32", shape, data_offsets: [offset, offset + bytes] };
    offset += bytes;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const file = new Uint8Array(8 + headerBytes.length + offset);
  new DataView(file.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  file.set(headerBytes, 8);
  return file;
}

beforeAll(async () => {
  workDir = await mkdtemp(join(tmpdir(), "shuai-replays-"));
  const network = join(workDir, "tiny.safetensors");
  await writeFile(network, tinyNetwork());
  server = await serve({
    port: 0,
    replays: join(workDir, "replays"),
    network,
    timing: { preGame: 5, turn: 5 },
  });
});

afterAll(async () => {
  await server.stop();
  await rm(workDir, { recursive: true });
});

/** A client that records what it receives, so a test can wait for any of it. */
class Player {
  readonly socket: Socket<ServerEvents, ClientEvents>;
  readonly #name: string;
  readonly #received: { event: string; data: unknown[] }[] = [];
  #wake = Promise.withResolvers<undefined>();

  constructor(name: string, url = server.url) {
    this.#name = name;
    this.socket = io(url.href, { transports: ["websocket"], forceNew: true });
    this.socket.onAny((event: string, ...data: unknown[]) => {
      this.#received.push({ event, data });
      this.#wake.resolve(undefined);
      this.#wake = Promise.withResolvers();
    });
    this.socket.emit("set_username", `id of ${name}`, name);
  }

  /** Takes the next event of a name, skipping what came before it. */
  async next<Event extends keyof ServerEvents>(
    event: Event,
    matches: (...data: Parameters<ServerEvents[Event]>) => boolean = () => true,
  ): Promise<Parameters<ServerEvents[Event]>> {
    for (;;) {
      const next = this.#received.shift();
      if (!next) {
        await this.#wake.promise;
        continue;
      }
      const data = next.data as Parameters<ServerEvents[Event]>;
      if (next.event === event && matches(...data)) return data;
    }
  }

  /** Joins a room, and votes to start it once `players` are there. */
  async join(room: string, players: number) {
    this.socket.emit("join_private", room, `id of ${this.#name}`);
    await this.next("queue_update", ({ numPlayers }) => numPlayers === players);
    this.socket.emit("set_force_start", room, true);
  }
}

test("two clients play, and the server keeps the replay", async () => {
  const [first, second] = [new Player("first"), new Player("second")];
  await Promise.all([first.join("duel", 2), second.join("duel", 2)]);
  await first.next("pre_game_start");
  const [start] = await first.next("game_start");
  expect(start.usernames.toSorted()).toEqual(["first", "second"]);
  expect(start.usernames[start.playerIndex]).toBe("first");

  // The queue advances past an impossible attack and reports its index.
  first.socket.emit("attack", 0, 0, false, 7);
  await first.next("game_update", ({ attackIndex }) => attackIndex === 7);

  second.socket.emit("surrender");
  expect(await second.next("game_lost")).toEqual([{ surrender: true }]);
  await second.next("game_over");
  await first.next("game_update", ({ rawVisible }) => rawVisible !== undefined);
  await first.next("game_won");
  await first.next("game_over");

  const listed = (await (await fetch(`${server.url.href}replays`)).json()) as { id: string }[];
  expect(listed.map(({ id }) => id)).toContain(start.replay_id);
  const file = await fetch(`${server.url.href}replays/${start.replay_id}`);
  expect((await file.bytes()).length).toBeGreaterThan(0);
});

test("a room named after shuai needs one client, and can be joined again", async () => {
  const player = new Player("alone");
  for (let match = 0; match < 2; match++) {
    await player.join("shuai", 1);
    const [start] = await player.next("game_start");
    expect(start.usernames).toEqual(["alone", "shuai"]);
    await player.next("game_update", ({ turn }) => turn >= 4);
    player.socket.emit("leave_game");
    const username = await new Promise((resolve) => {
      player.socket.emit("get_username", "id of alone", resolve);
    });
    expect(username).toBe("alone");
  }
});

test("a client that disconnects loses on the next turn", async () => {
  const [first, second] = [new Player("leaver"), new Player("stayer")];
  await Promise.all([first.join("deserted", 2), second.join("deserted", 2)]);
  await second.next("game_update");
  first.socket.disconnect();
  await second.next("game_won");
});

async function playDuel(reverse: boolean, disconnect: boolean) {
  const result = Promise.withResolvers<Result>();
  const local = await serve({
    port: 0,
    replays: workDir,
    timing: { preGame: 5, turn: 10 },
    duel: {
      room: "private",
      map: { text: "A . # . B\n. . . . ." },
      players: ["id of left", "id of right"],
      finish: result.resolve,
      abort: result.reject,
    },
  });
  const left = new Player("left", local.url);
  const right = new Player("right", local.url);
  try {
    expect((await fetch(new URL("/replays", local.url))).status).toBe(404);
    const [first, second]: [Player, Player] = reverse ? [right, left] : [left, right];
    first.socket.emit("join_private", "private", reverse ? "id of right" : "id of left");
    await first.next("queue_update");
    await second.join("private", 2);
    first.socket.emit("set_force_start", "private", true);
    const [start] = await left.next("game_start");
    expect(start.playerIndex).toBe(0);
    expect(start.usernames).toEqual(["Player 1", "Player 2"]);
    expect((await right.next("game_start"))[0].playerIndex).toBe(1);
    const [update] = await left.next("game_update");
    if (disconnect) left.socket.disconnect();
    else left.socket.emit("surrender");
    const record = await result.promise;
    expect(record.winner).toBe(1);
    expect(await right.next("game_won")).toEqual([null, null]);
    return update.map_diff;
  } finally {
    left.socket.disconnect();
    right.socket.disconnect();
    await local.stop();
  }
}

test("a duel keeps its seats and map when clients arrive in reverse order", async () => {
  const map = await playDuel(false, false);
  expect(map.slice(2, 4)).toEqual([5, 2]);
  expect(await playDuel(true, false)).toEqual(map);
});

test("a disconnect invalidates a duel", async () => {
  await expect(playDuel(false, true)).rejects.toThrow("Client left");
});
