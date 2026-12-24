import type { Server } from "socket.io";
import type { ClientEvents, ServerEvents } from "../src/protocol.ts";
import { Match } from "./match.ts";
import type { Client, MatchSetup, Timing } from "./match.ts";
import type { ReplayStore } from "./replays.ts";
import { Room } from "./rooms.ts";
import type { Sim } from "./sim.ts";

const MAX_USERNAME = 18;
const MAX_MESSAGE = 200;

/** Where a client is. It can be in one place at a time. */
type Place =
  | { name: "menu" }
  | { name: "duel queue" }
  | { name: "room"; room: Room; id: string }
  | { name: "match"; match: Match };

/** Moves every client between the menu, the queues and their games. */
export class Lobby {
  readonly #sim: Sim;
  readonly #replays: ReplayStore;
  readonly #timing: Timing;
  readonly #places = new Map<Client, Place>();
  readonly #rooms = new Map<string, Room>();
  /** Names by user ID. They last as long as the server. */
  readonly #usernames = new Map<string, string>();

  constructor(sim: Sim, replays: ReplayStore, timing: Timing) {
    this.#sim = sim;
    this.#replays = replays;
    this.#timing = timing;
  }

  listen(io: Server<ClientEvents, ServerEvents>) {
    io.on("connection", (client) => this.#connect(client));
  }

  #connect(client: Client) {
    this.#places.set(client, { name: "menu" });
    client.on("disconnect", () => {
      this.#leave(client);
      this.#places.delete(client);
    });

    client.on("get_username", (userId, reply) => reply(this.#username(userId)));
    client.on("set_username", (userId, username) => {
      const name = username.trim();
      const valid = name.length > 0 && name.length <= MAX_USERNAME;
      if (valid) this.#usernames.set(userId, name);
      client.emit("error_set_username", valid ? "" : `Use 1 to ${MAX_USERNAME} characters.`);
    });

    client.on("join_1v1", (userId) => this.#joinDuel(client, userId));
    client.on("join_private", (id, userId) => this.#joinRoom(client, id, userId));
    client.on("cancel", () => this.#leave(client));
    client.on("leave_game", () => this.#leave(client));

    client.on("set_force_start", (_room, wanted) => {
      this.#inRoom(client, (room, id) => {
        const setup = room.vote(client, wanted);
        if (!setup) return;
        this.#rooms.delete(id);
        this.#play(setup);
      });
    });
    client.on("set_custom_options", (_room, options, reply) => {
      this.#inRoom(client, (room) => room.setOptions(client, options));
      reply?.();
    });
    client.on("set_custom_team", (_room, team) => {
      this.#inRoom(client, (room) => room.setTeam(client, team));
    });
    client.on("shuai_add_bot", (_room, bot) => {
      if (this.#sim.bots().includes(bot)) this.#inRoom(client, (room) => room.addBot(bot));
    });
    client.on("shuai_remove_bot", () => this.#inRoom(client, (room) => room.removeBot()));

    client.on("attack", (start, end, half, index) => {
      this.#inMatch(client, (match) => match.attack(client, start, end, half, index));
    });
    client.on("undo_move", () => this.#inMatch(client, (match) => match.undo(client)));
    client.on("clear_moves", () => this.#inMatch(client, (match) => match.clear(client)));
    client.on("surrender", () => this.#inMatch(client, (match) => match.surrender(client)));
    client.on("rematch", (wanted) =>
      this.#inMatch(client, (match) => match.rematch(client, wanted)),
    );
    client.on("chat_message", (_room, text) => {
      const message = text.trim().slice(0, MAX_MESSAGE);
      if (!message) return;
      this.#inRoom(client, (room) => room.chat(client, message));
      this.#inMatch(client, (match) => match.chat(client, message));
    });
  }

  #username(userId: string): string {
    const known = this.#usernames.get(userId);
    if (known !== undefined) return known;
    const username = `Guest ${this.#usernames.size + 1}`;
    this.#usernames.set(userId, username);
    return username;
  }

  #joinRoom(client: Client, id: string, userId: string) {
    this.#leave(client);
    const room = this.#rooms.get(id) ?? new Room(id);
    const username = this.#username(userId);
    if (!room.join(client, username)) {
      client.emit("gio_error", "The room is full.");
      return;
    }
    this.#rooms.set(id, room);
    this.#places.set(client, { name: "room", room, id });
    room.say({ text: `${username} joined the custom lobby.` });
  }

  #joinDuel(client: Client, userId: string) {
    this.#leave(client);
    const username = this.#username(userId);
    const opponent = this.#waiting;
    if (!opponent) {
      this.#waiting = { client, username };
      this.#places.set(client, { name: "duel queue" });
      return;
    }
    this.#waiting = undefined;
    const seats = [opponent, { client, username }].map((player, index) => ({
      username: player.username,
      color: index,
      team: index + 1,
      player: { client: player.client },
    }));
    this.#play({ seats, spectators: [], options: {}, type: "1v1" });
  }
  #waiting: { client: Client; username: string } | undefined;

  #play(setup: MatchSetup) {
    const match = new Match(this.#sim, this.#replays, this.#timing, setup);
    const players = setup.seats.flatMap(({ player }) =>
      "client" in player ? [player.client] : [],
    );
    for (const client of [...players, ...setup.spectators]) {
      this.#places.set(client, { name: "match", match });
    }
  }

  #leave(client: Client) {
    const place = this.#places.get(client);
    this.#places.set(client, { name: "menu" });
    switch (place?.name) {
      case "room":
        place.room.leave(client);
        if (place.room.isEmpty) this.#rooms.delete(place.id);
        break;
      case "duel queue":
        this.#waiting = undefined;
        break;
      case "match":
        place.match.leave(client);
        break;
      case "menu":
      case undefined:
    }
  }

  #inRoom(client: Client, act: (room: Room, id: string) => void) {
    const place = this.#places.get(client);
    if (place?.name === "room") act(place.room, place.id);
  }

  #inMatch(client: Client, act: (match: Match) => void) {
    const place = this.#places.get(client);
    if (place?.name === "match") act(place.match);
  }
}
