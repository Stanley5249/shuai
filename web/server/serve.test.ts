import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { io } from "socket.io-client";
import type { Socket } from "socket.io-client";
import type { ClientEvents, ServerEvents } from "./protocol.ts";
import { serve } from "./serve.ts";

let server: Awaited<ReturnType<typeof serve>>;
let replays: string;

beforeAll(async () => {
  replays = await mkdtemp(join(tmpdir(), "shuai-replays-"));
  server = await serve({ port: 0, replays, timing: { preGame: 5, turn: 5 } });
});

afterAll(async () => {
  await server.stop();
  await rm(replays, { recursive: true });
});

/** A client that records what it receives, so a test can wait for any of it. */
class Player {
  readonly socket: Socket<ServerEvents, ClientEvents>;
  readonly #name: string;
  readonly #received: { event: string; data: unknown[] }[] = [];
  #wake = Promise.withResolvers<undefined>();

  constructor(name: string) {
    this.#name = name;
    this.socket = io(server.url.href, { transports: ["websocket"], forceNew: true });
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

test("a room named after a bot needs one client, and can be joined again", async () => {
  const player = new Player("alone");
  for (let match = 0; match < 2; match++) {
    await player.join("expander", 1);
    const [start] = await player.next("game_start");
    expect(start.usernames).toEqual(["alone", "expander"]);
    await player.next("game_update", ({ scores }) => scores.some(({ tiles }) => tiles > 1));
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
