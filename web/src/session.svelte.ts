import { io } from "socket.io-client";
import type { Socket } from "socket.io-client";
import { BoardReader } from "./board.ts";
import type { Board } from "./board.ts";
import { confirm, NO_ORDERS } from "./orders.ts";
import type { Orders } from "./orders.ts";
import type {
  ChatMessage,
  ClientEvents,
  GameLost,
  GameStart,
  GameUpdate,
  QueueUpdate,
  Score,
  ServerEvents,
} from "./protocol.ts";

type Phase =
  | { name: "connecting" | "waiting" | "starting" }
  | { name: "lobby"; lobby: QueueUpdate }
  | { name: "game"; game: Game };

/** What the server told us about one game. */
export class Game {
  readonly start: GameStart;
  readonly teams: number[];
  board = $state.raw<Board>();
  scores = $state.raw<Score[]>([]);
  turn = $state(0);
  orders = $state.raw<Orders>(NO_ORDERS);
  lost = $state.raw<GameLost>();
  won = $state(false);
  over = $state(false);
  /** Votes for a rematch, or `undefined` once the opponent left. */
  rematch = $state.raw<{ votes: number; voted: boolean } | undefined>({ votes: 0, voted: false });
  readonly #reader = new BoardReader();

  constructor(start: GameStart) {
    this.start = start;
    this.teams = start.teams ?? [...start.usernames.keys()];
  }

  /** Whether this client can still move. */
  get isPlaying(): boolean {
    return this.start.playerIndex >= 0 && !this.lost && !this.won && !this.over;
  }

  update(update: GameUpdate) {
    this.board = this.#reader.read(update);
    this.scores = update.scores;
    this.turn = update.turn;
    this.orders = confirm(this.orders, update.attackIndex);
  }
}

/** One connection, from joining a queue until its page closes. */
export class Session {
  /** The custom lobby, or `undefined` for the 1v1 queue. */
  readonly room: string | undefined;
  phase = $state.raw<Phase>({ name: "connecting" });
  messages = $state.raw<ChatMessage[]>([]);
  error = $state<string>();
  readonly #socket: Socket<ServerEvents, ClientEvents>;

  constructor(room: string | undefined, username: string) {
    this.room = room;
    const socket: Socket<ServerEvents, ClientEvents> = io({ transports: ["websocket"] });
    this.#socket = socket;
    // Every page is its own player, so two tabs can play each other.
    const userId = crypto.randomUUID();
    socket.on("connect", () => {
      if (username) socket.emit("set_username", userId, username);
      this.#join(userId);
    });
    socket.on("disconnect", () => (this.phase = { name: "connecting" }));
    socket.on("gio_error", (message) => (this.error = message));
    socket.on("error_set_username", (message) => {
      if (message) this.error = message;
    });
    socket.on("queue_update", (lobby) => (this.phase = { name: "lobby", lobby }));
    socket.on("pre_game_start", () => (this.phase = { name: "starting" }));
    socket.on("chat_message", (_room, message) => (this.messages = [...this.messages, message]));
    socket.on("game_start", (start) => {
      this.messages = [];
      this.phase = { name: "game", game: new Game(start) };
    });
    this.#inGame("game_update", (game, update) => game.update(update));
    this.#inGame("game_lost", (game, reason) => (game.lost = reason));
    this.#inGame("game_won", (game) => (game.won = true));
    this.#inGame("game_over", (game) => (game.over = true));
    this.#inGame("disable_rematch", (game) => (game.rematch = undefined));
    this.#inGame("rematch_update", (game, votes, voted) => (game.rematch = { votes, voted }));
    this.playAgain = () => {
      socket.emit("leave_game");
      this.#join(userId);
    };
  }

  /** Leaves the finished game for the queue or lobby it came from. */
  readonly playAgain: () => void;

  /** Sends one command. */
  emit<Event extends keyof ClientEvents>(event: Event, ...data: Parameters<ClientEvents[Event]>) {
    this.#socket.emit(event, ...data);
  }

  close() {
    this.#socket.disconnect();
  }

  #join(userId: string) {
    this.messages = [];
    if (this.room === undefined) {
      this.phase = { name: "waiting" };
      this.#socket.emit("join_1v1", userId);
    } else {
      this.#socket.emit("join_private", this.room, userId);
    }
  }

  #inGame<Event extends keyof ServerEvents>(
    event: Event,
    act: (game: Game, ...data: Parameters<ServerEvents[Event]>) => void,
  ) {
    const listener = (...data: Parameters<ServerEvents[Event]>) => {
      if (this.phase.name === "game") act(this.phase.game, ...data);
    };
    this.#socket.on(event, listener as never);
  }
}
