import { io } from "socket.io-client";
import type { Socket } from "socket.io-client";
import { settings } from "../settings.svelte.ts";
import type { Thoughts } from "./draw.ts";
import type { GameUpdate } from "./frame.ts";
import { Live } from "./live.svelte.ts";
import type { GameStart } from "./live.svelte.ts";

export type Lobby = {
  usernames: string[];
  playerColors: number[];
  /** The players who want to start. */
  numForce: number[];
  isForcing: boolean;
};

type Defeat = { killer?: number; surrender?: boolean };

/**
 * Where a client is in the life of a room. Only the events of the server move it on:
 *
 *   connecting -> lobby -> playing -> defeated -> over
 *       ^           ^         |                    |
 *       |           |         +-----> over         |
 *       |           +------- join() ---------------+
 *       +-- a lost connection, from any stage but over
 */
export type Stage =
  | { name: "connecting" }
  | { name: "lobby"; lobby: Lobby | undefined; isStarting: boolean }
  | { name: "playing"; live: Live }
  | { name: "defeated"; live: Live; reason: string }
  | { name: "over"; live: Live; title: string; reason: string };

/** One client in one room, for as many games as it stays. */
export class Room {
  readonly name: string;
  readonly isSpectator: boolean;
  stage = $state.raw<Stage>({ name: "connecting" });
  #socket: Socket;

  constructor(name: string, isSpectator: boolean) {
    this.name = name;
    this.isSpectator = isSpectator;
    this.#socket = io({ transports: ["websocket"] });
    this.#socket
      .on("connect", () => {
        if (this.stage.name === "connecting") this.join();
      })
      .on("disconnect", () => {
        if (this.stage.name !== "over") this.stage = { name: "connecting" };
      })
      .on("queue_update", (lobby: Lobby) => {
        this.stage = { name: "lobby", lobby, isStarting: false };
      })
      .on("pre_game_start", () => {
        const lobby = this.stage.name === "lobby" ? this.stage.lobby : undefined;
        this.stage = { name: "lobby", lobby, isStarting: true };
      })
      .on("game_start", (start: GameStart) => {
        this.stage = { name: "playing", live: new Live(this.#socket, start) };
        this.showThoughts(settings.showsThoughts);
      })
      .on("game_update", (update: GameUpdate) => this.#live?.update(update))
      .on("bot_thoughts", (player: number, thoughts: Thoughts) =>
        this.#live?.thoughts.set(player, thoughts),
      )
      .on("game_lost", (defeat: Defeat) => {
        if (this.stage.name !== "playing") return;
        const { live } = this.stage;
        const killer = live.start.usernames[defeat.killer ?? -1];
        const reason = killer ? `You were defeated by ${killer}.` : "You surrendered.";
        this.stage = { name: "defeated", live, reason };
      })
      .on("game_over", () => this.#finish());
  }

  get #live(): Live | undefined {
    return "live" in this.stage ? this.stage.live : undefined;
  }

  /** Enters the lobby, again after a game. */
  join() {
    this.stage = { name: "connecting" };
    if (this.isSpectator) {
      this.#socket.emit("watch_private", this.name);
      return;
    }
    if (settings.username) this.#socket.emit("set_username", settings.userId, settings.username);
    this.#socket.emit("join_private", this.name, settings.userId);
  }

  forceStart(wanted: boolean) {
    this.#socket.emit("set_force_start", this.name, wanted);
  }

  showThoughts(wanted: boolean) {
    settings.showsThoughts = wanted;
    this.#socket.emit("show_thoughts", wanted);
  }

  close() {
    this.#socket.close();
  }

  #finish() {
    const live = this.#live;
    if (!live) return;
    const winners = (live.frame?.scores ?? []).filter(({ dead }) => !dead).map(({ i }) => i);
    const names = winners.map((player) => live.start.usernames[player]).join(" and ");
    const hasWon = live.player !== undefined && winners.includes(live.player);
    this.stage = {
      name: "over",
      live,
      title: hasWon ? "You Win!" : "Game Over",
      reason: this.stage.name === "defeated" ? this.stage.reason : hasWon ? "" : `${names} won.`,
    };
  }
}
