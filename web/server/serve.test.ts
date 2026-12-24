import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { io } from "socket.io-client";
import type { Socket } from "socket.io-client";
import type {
  ClientEvents,
  GameStart,
  GameUpdate,
  QueueUpdate,
  ReplayGame,
  ReplaySummary,
  ServerEvents,
} from "../src/protocol.ts";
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
  readonly #received: { event: string; data: unknown[] }[] = [];
  #wake = Promise.withResolvers<undefined>();

  constructor() {
    this.socket = io(server.url.href, { transports: ["websocket"], forceNew: true });
    this.socket.onAny((event: string, ...data: unknown[]) => {
      this.#received.push({ event, data });
      this.#wake.resolve(undefined);
      this.#wake = Promise.withResolvers();
    });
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

  async start(): Promise<GameStart> {
    return (await this.next("game_start"))[0];
  }
}

async function players(...names: string[]) {
  return await Promise.all(
    names.map(async (name) => {
      const player = new Player();
      player.socket.emit("set_username", `id of ${name}`, name);
      expect(await player.next("error_set_username")).toEqual([""]);
      return player;
    }),
  );
}

const count = (total: number) => (update: QueueUpdate) => update.numPlayers === total;

test("two clients play a private game, whose replay the server lists", async () => {
  const [first, second] = await players("first", "second");
  const room = "duel";
  first!.socket.emit("join_private", room, "id of first");
  await first!.next("queue_update", count(1));
  second!.socket.emit("join_private", room, "id of second");
  await first!.next("queue_update", count(2));
  first!.socket.emit("set_force_start", room, true);
  await second!.next("queue_update", ({ numForce }) => numForce.length === 1);
  second!.socket.emit("set_force_start", room, true);
  await first!.next("pre_game_start");

  const start = await first!.start();
  expect(start).toMatchObject({ playerIndex: 0, usernames: ["first", "second"], teams: [1, 2] });
  expect((await second!.start()).playerIndex).toBe(1);

  // The queue advances past an impossible attack and reports its index.
  const [opening] = await first!.next("game_update");
  expect(opening.turn).toBe(1);
  first!.socket.emit("attack", 0, 0, false, 7);
  await first!.next("game_update", ({ attackIndex }) => attackIndex === 7);

  second!.socket.emit("surrender");
  expect(await second!.next("game_lost")).toEqual([{ surrender: true }]);
  await second!.next("game_over");
  const [last] = await first!.next("game_update", ({ rawVisible }) => rawVisible !== undefined);
  await first!.next("game_won");
  await first!.next("game_over");

  const listed = (await (await fetch(`${server.url.href}api/replays`)).json()) as ReplaySummary[];
  expect(listed[0]).toMatchObject({ file: start.replay_id, ranking: ["first", "second"] });
  const replay = (await (
    await fetch(`${server.url.href}api/replays/${start.replay_id}`)
  ).json()) as ReplayGame;
  expect(replay.updates.at(-1)?.turn).toBe(last.turn);
});

test("a spectator watches bots, and the game stops when nobody watches", async () => {
  const [viewer] = await players("viewer");
  const room = "bots";
  viewer!.socket.emit("join_private", room, "id of viewer");
  viewer!.socket.emit("set_custom_team", room, 17);
  viewer!.socket.emit("shuai_add_bot", room, "expander");
  viewer!.socket.emit("shuai_add_bot", room, "expander");
  await viewer!.next("queue_update", count(3));
  viewer!.socket.emit("set_force_start", room, true);
  const start = await viewer!.start();
  expect(start).toMatchObject({ playerIndex: -100, usernames: ["expander 1", "expander 2"] });
  const grown = ({ scores, rawVisible }: GameUpdate) =>
    rawVisible !== undefined && scores.every(({ tiles }) => tiles > 1);
  await viewer!.next("game_update", grown);
  viewer!.socket.emit("leave_game");

  const username = await new Promise((resolve) => {
    viewer!.socket.emit("get_username", "id of viewer", resolve);
  });
  expect(username).toBe("viewer");
  viewer!.socket.emit("join_private", "elsewhere", "id of viewer");
  await viewer!.next("queue_update", count(1));
  expect(await Bun.file(join(replays, `${start.replay_id}.gior`)).exists()).toBe(true);
});

test("duelists rematch, and one who disconnects loses on the next turn", async () => {
  const [first, second] = await players("one", "two");
  first!.socket.emit("join_1v1", "id of one");
  second!.socket.emit("join_1v1", "id of two");
  const { replay_id } = await first!.start();
  first!.socket.emit("surrender");
  await first!.next("game_over");
  await second!.next("game_over");

  first!.socket.emit("rematch", true);
  expect(await second!.next("rematch_update")).toEqual([1, false]);
  second!.socket.emit("rematch", true);
  const rematch = await second!.start();
  expect(rematch.replay_id).not.toBe(replay_id);
  await second!.next("game_update");
  first!.socket.disconnect();
  await second!.next("disable_rematch");
  await second!.next("game_won");
});

test("a game ends without a winner when its last players leave together", async () => {
  const [first, second, viewer] = await players("leaver", "follower", "witness");
  const room = "deserted";
  for (const [index, name] of ["leaver", "follower", "witness"].entries()) {
    [first, second, viewer][index]!.socket.emit("join_private", room, `id of ${name}`);
    await first!.next("queue_update", count(index + 1));
  }
  viewer!.socket.emit("set_custom_team", room, 17);
  await first!.next("queue_update", ({ teams }) => teams.includes(17));
  first!.socket.emit("set_force_start", room, true);
  second!.socket.emit("set_force_start", room, true);
  await viewer!.next("pre_game_start");
  first!.socket.emit("leave_game");
  second!.socket.emit("leave_game");
  await viewer!.next("game_over");
});
