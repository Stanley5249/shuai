import type { Socket } from "socket.io";
import { SPECTATOR_INDEX } from "../src/protocol.ts";
import type { ChatMessage, ClientEvents, Options, ServerEvents } from "../src/protocol.ts";
import type { ReplayStore } from "./replays.ts";
import type { Sim } from "./sim.ts";

export type Client = Socket<ClientEvents, ServerEvents>;

/** Who plays a color: a connected client or a bot. */
type Seat = {
  username: string;
  color: number;
  team: number;
  player: { client: Client } | { bot: string };
};

export type Timing = { preGame: number; turn: number };
export const LIVE_TIMING: Timing = { preGame: 1500, turn: 500 };

export type MatchSetup = {
  seats: Seat[];
  spectators: Client[];
  options: Options;
  type: "custom" | "1v1";
};

/** One game on the simulator, from `pre_game_start` until every client left. */
export class Match {
  readonly #sim: Sim;
  readonly #replays: ReplayStore;
  readonly #timing: Timing;
  readonly #setup: MatchSetup;
  /** The clients still here, by player. Spectators share the last entry. */
  readonly #clients: Set<Client>[];
  readonly #rematchVotes = new Set<Client>();
  #chatRoom = "";
  #replayId = "";
  #turn = 0;
  #state: { name: "starting" | "over" } | { name: "playing"; game: number } = { name: "starting" };
  #timer: Timer | undefined;

  constructor(sim: Sim, replays: ReplayStore, timing: Timing, setup: MatchSetup) {
    this.#sim = sim;
    this.#replays = replays;
    this.#timing = timing;
    this.#setup = setup;
    this.#clients = setup.seats.map(
      ({ player }) => new Set("client" in player ? [player.client] : []),
    );
    this.#clients.push(new Set(setup.spectators));
    this.#prepare();
  }

  attack(client: Client, start: number, end: number, half: boolean, index: number) {
    if (![start, end, index].every((value) => Number.isSafeInteger(value) && value >= 0)) return;
    this.#command(client, (game, player) =>
      this.#sim.attack(game, player, { start, end, half, index }),
    );
  }

  undo(client: Client) {
    this.#command(client, (game, player) => this.#sim.command("undo", game, player));
  }

  clear(client: Client) {
    this.#command(client, (game, player) => this.#sim.command("clear", game, player));
  }

  surrender(client: Client) {
    this.#command(client, (game, player) => {
      this.#sim.command("surrender", game, player);
      this.#say({ ...this.#speaker(player), text: `${this.#name(player)} surrendered.` });
      client.emit("game_lost", { surrender: true });
      this.#send(game);
    });
  }

  /** Removes a client that left or disconnected, which gives up a running game. */
  leave(client: Client) {
    const player = this.#clients.findIndex((clients) => clients.delete(client));
    this.#rematchVotes.delete(client);
    if (player < 0) return;
    if (player < this.#setup.seats.length) {
      if (this.#state.name === "playing") this.#sim.command("leave", this.#state.game, player);
      this.#emit("disable_rematch");
      this.#say({ ...this.#speaker(player), text: `${this.#name(player)} left.` });
    }
    // With nobody left to play or watch, even a game between bots ends.
    if (this.#clients.every((clients) => clients.size === 0)) this.#finish();
  }

  chat(client: Client, text: string) {
    const player = this.#clients.findIndex((clients) => clients.has(client));
    const username = this.#setup.seats[player]?.username ?? "Spectator";
    this.#say({ ...this.#speaker(player), username, text });
  }

  rematch(client: Client, wanted: boolean) {
    if (this.#state.name !== "over" || this.#setup.type !== "1v1") return;
    if (wanted) this.#rematchVotes.add(client);
    else this.#rematchVotes.delete(client);
    const everyone = [...this.#everyone()];
    for (const other of everyone) {
      other.emit("rematch_update", this.#rematchVotes.size, this.#rematchVotes.has(other));
    }
    if (this.#rematchVotes.size === this.#setup.seats.length) this.#prepare();
  }

  #prepare() {
    this.#state = { name: "starting" };
    this.#rematchVotes.clear();
    this.#turn = 0;
    this.#replayId = crypto.randomUUID().slice(0, 8);
    this.#chatRoom = `game_${this.#replayId}`;
    this.#emit("pre_game_start");
    this.#timer = setTimeout(() => this.#start(), this.#timing.preGame);
  }

  #start() {
    const { seats, options, type } = this.#setup;
    const speed = options.game_speed ?? 1;
    const game = this.#sim.create(
      seats.map((seat) => seat.team),
      seats.map(({ player }) => ("bot" in player ? player.bot : null)),
      speed,
    );
    for (const [player, clients] of this.#clients.entries()) {
      // Someone who left during the countdown loses like anyone who leaves a game.
      const seat = seats[player];
      if (seat && "client" in seat.player && clients.size === 0) {
        this.#sim.command("leave", game, player);
      }
      for (const client of clients) {
        client.emit("game_start", {
          playerIndex: seat ? player : SPECTATOR_INDEX,
          playerColors: seats.map(({ color }) => color),
          replay_id: this.#replayId,
          chat_room: this.#chatRoom,
          usernames: seats.map(({ username }) => username),
          teams: type === "1v1" ? null : seats.map(({ team }) => team),
          game_type: type,
          options,
        });
      }
    }
    this.#state = { name: "playing", game };
    this.#timer = setInterval(() => this.#tick(game), this.#timing.turn / speed);
    this.#tick(game);
  }

  #tick(game: number) {
    for (const { player, killer } of this.#sim.tick(game)) {
      this.#emitTo(player, "game_lost", killer === null ? {} : { killer });
      if (killer !== null) {
        this.#say({ text: `${this.#name(killer)} captured ${this.#name(player)}.` });
      }
    }
    this.#send(game);
  }

  /** Sends everyone the current state, and ends the game if at most one team is left. */
  #send(game: number) {
    const { seats } = this.#setup;
    const { updates, winning_team } = this.#sim.updates(game);
    // Nobody wins when the last players leave on the same turn.
    const isDeserted = updates[0]?.scores.every(({ dead }) => dead) ?? true;
    for (const [viewer, update] of updates.entries()) {
      this.#turn = update.turn;
      const scores = update.scores.map((score) => ({
        ...score,
        color: seats[score.i]?.color ?? score.i,
      }));
      this.#emitTo(viewer, "game_update", { ...update, scores });
    }
    if (winning_team === null && !isDeserted) return;
    const winners = seats.keys().filter((player) => seats[player]?.team === winning_team);
    for (const player of winners) this.#emitTo(player, "game_won");
    this.#finish();
  }

  #finish() {
    clearInterval(this.#timer);
    if (this.#state.name !== "playing") {
      this.#state = { name: "over" };
      return;
    }
    const { game } = this.#state;
    this.#state = { name: "over" };
    const usernames = this.#setup.seats.map(({ username }) => username);
    this.#replays.save(this.#replayId, this.#sim.record(game, this.#replayId, usernames));
    this.#sim.drop(game);
    this.#emit("game_over");
  }

  #command(client: Client, act: (game: number, player: number) => void) {
    const player = this.#clients.findIndex((clients) => clients.has(client));
    if (this.#state.name === "playing" && player < this.#setup.seats.length && player >= 0) {
      act(this.#state.game, player);
    }
  }

  #everyone() {
    return this.#clients.values().flatMap((clients) => clients.values());
  }

  #emit<Event extends keyof ServerEvents>(event: Event, ...data: Parameters<ServerEvents[Event]>) {
    for (const viewer of this.#clients.keys()) this.#emitTo(viewer, event, ...data);
  }

  #emitTo<Event extends keyof ServerEvents>(
    viewer: number,
    event: Event,
    ...data: Parameters<ServerEvents[Event]>
  ) {
    for (const client of this.#clients[viewer] ?? []) client.emit(event, ...data);
  }

  #say(message: ChatMessage) {
    this.#emit("chat_message", this.#chatRoom, { ...message, turn: this.#turn });
  }

  #speaker(player: number): { playerColor?: number } {
    const color = this.#setup.seats[player]?.color;
    return color === undefined ? {} : { playerColor: color };
  }

  #name(player: number): string {
    return this.#setup.seats[player]?.username ?? "Spectator";
  }
}
