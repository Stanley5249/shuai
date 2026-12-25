import type { Socket } from "socket.io";
import type { Attack, Sim } from "../src/sim.ts";
import type { ClientEvents, ServerEvents } from "./protocol.ts";
import type { ReplayStore } from "./replays.ts";

export type SocketData = { username: string; seat?: number };

export const DUEL_TURNS = 2_000;
export type Result = { replay: string; winner: number | null; turns: number; attacks: number[] };
export type Duel = {
  room: string;
  players: [string, string];
  map: { seed: number } | { text: string };
  finish: (result: Result) => void;
  abort: (error: Error) => void;
};
export type Client = Socket<ClientEvents, ServerEvents, object, SocketData>;

/** Who plays: a connected client, or a bot of the simulator. */
export type Seat = { username: string } & ({ client: Client } | { bot: string });

/** Milliseconds before the first turn and between turns. */
export type Timing = { preGame: number; turn: number };
export const LIVE_TIMING: Timing = { preGame: 1500, turn: 500 };

/** One game on the simulator, from `pre_game_start` until it is over or deserted. */
export class Match {
  readonly #sim: Sim;
  readonly #duel: Duel | undefined;
  readonly #attacks = [0, 0];
  readonly #replays: ReplayStore;
  readonly #id = crypto.randomUUID().slice(0, 8);
  /** The clients still here, by player. */
  readonly #clients = new Map<Client, number>();
  #state: "starting" | "playing" | "over" = "starting";
  #timer: Timer;

  constructor(sim: Sim, replays: ReplayStore, timing: Timing, seats: Seat[], duel?: Duel) {
    this.#duel = duel;
    this.#replays = replays;
    this.#sim = sim;
    this.#sim.create({
      id: this.#id,
      map: duel?.map ?? { seed: crypto.getRandomValues(new Uint32Array(1))[0] ?? 0 },
      players: seats.map((seat, player) => ({
        name: seat.username,
        team: player + 1,
        bot: "bot" in seat ? seat.bot : null,
      })),
    });
    for (const [player, seat] of seats.entries()) {
      if ("client" in seat) this.#clients.set(seat.client, player);
    }
    for (const client of this.#clients.keys()) client.emit("pre_game_start");
    this.#timer = setTimeout(() => this.#start(seats, timing.turn), timing.preGame);
  }

  attack(client: Client, attack: Attack & { index: number }) {
    const { start, end, index } = attack;
    if (![start, end, index].every((value) => Number.isSafeInteger(value) && value >= 0)) return;
    this.#commanded(client, (player) => {
      if (this.#duel) this.#attacks[player] = (this.#attacks[player] ?? 0) + 1;
      this.#sim.attack(player, attack);
    });
  }

  command(type: "undo" | "clear", client: Client) {
    this.#commanded(client, (player) => this.#sim.command(type, player));
  }

  surrender(client: Client) {
    this.#commanded(client, (player) => {
      this.#sim.command("surrender", player);
      client.emit("game_lost", { surrender: true });
      this.#send();
    });
  }

  /** Removes a client that left or disconnected, which gives up a running game. */
  leave(client: Client) {
    const player = this.#clients.get(client);
    this.#clients.delete(client);
    if (player === undefined || this.#state === "over") return;
    if (this.#duel) {
      this.#duel.abort(new Error("Client left before the result"));
      this.#finish();
      return;
    }
    this.#sim.command("leave", player);
    if (this.#clients.size === 0) this.#finish();
  }

  #start(seats: Seat[], turnTime: number) {
    const players = [...seats.keys()];
    for (const [client, player] of this.#clients) {
      client.emit("game_start", {
        playerIndex: player,
        playerColors: players,
        replay_id: this.#id,
        chat_room: `game_${this.#id}`,
        usernames: seats.map(({ username }) => username),
        teams: players.map((other) => other + 1),
        game_type: "custom",
        options: {},
      });
    }
    this.#state = "playing";
    this.#timer = setInterval(() => this.#tick(), turnTime);
    this.#tick();
  }

  #tick() {
    for (const { player, killer } of this.#sim.tick()) {
      for (const [client, other] of this.#clients) {
        if (other === player) client.emit("game_lost", killer === null ? {} : { killer });
      }
    }
    this.#send();
  }

  /** Sends everyone the current state, and ends the game if one team is left. */
  #send() {
    const { updates, winning_team } = this.#sim.updates();
    for (const [client, player] of this.#clients) {
      const update = updates[player];
      if (update) client.emit("game_update", update);
      if (winning_team === player + 1) client.emit("game_won", null, null);
    }
    const turns = updates[0]?.turn ?? 0;
    if (winning_team !== null || (this.#duel && turns >= DUEL_TURNS)) {
      this.#finish();
      this.#duel?.finish({
        replay: this.#id,
        winner: winning_team === null ? null : winning_team - 1,
        turns,
        attacks: this.#attacks,
      });
    }
  }

  #finish() {
    clearInterval(this.#timer);
    if (this.#state === "playing") this.#replays.save(this.#id, this.#sim.record());
    this.#state = "over";
    for (const client of this.#clients.keys()) client.emit("game_over");
  }

  #commanded(client: Client, act: (player: number) => void) {
    const player = this.#clients.get(client);
    if (this.#state === "playing" && player !== undefined) act(player);
  }
}
