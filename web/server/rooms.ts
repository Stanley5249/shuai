import type { Server } from "socket.io";
import { Sim } from "../src/sim.ts";
import { Match } from "./match.ts";
import type { Client, Duel, Seat, SocketData, Timing } from "./match.ts";
import type { ClientEvents, ServerEvents } from "./protocol.ts";
import type { ReplayStore } from "./replays.ts";

const MAX_PLAYERS = 16;

/** The clients that wait for a match, in the order they joined. */
type Room = { id: string; clients: Client[]; votes: Set<Client> };

/** Where a client is, unless it has not joined anything. */
type Place = { room: Room } | { match: Match };

/**
 * Lets bots that speak the generals.io protocol play in private rooms.
 *
 * A room starts once all its clients vote for it. A room named after a bot of the simulator
 * is different: each client has its own, and plays against that bot.
 */
export class Rooms {
  readonly #newSim: () => Sim;
  readonly #replays: ReplayStore;
  readonly #timing: Timing;
  readonly #duel: Duel | undefined;
  readonly #bots: string[];
  readonly #rooms = new Map<string, Room>();
  readonly #places = new Map<Client, Place>();
  /** Names by user ID. They last as long as the server. */
  readonly #usernames = new Map<string, string>();

  constructor(
    module: WebAssembly.Module,
    network: Uint8Array | undefined,
    replays: ReplayStore,
    timing: Timing,
    duel?: Duel,
  ) {
    this.#newSim = () => new Sim(module, network);
    this.#replays = replays;
    this.#timing = timing;
    this.#duel = duel;
    this.#bots = duel ? [] : this.#newSim().bots();
  }

  listen(io: Server<ClientEvents, ServerEvents, object, SocketData>) {
    io.on("connection", (client) => {
      client.on("disconnect", () => this.#leave(client));
      client.on("get_username", (userId, reply) => reply(this.#username(userId)));
      client.on("set_username", (userId, username) => {
        this.#usernames.set(userId, username);
        client.emit("error_set_username", "");
      });
      client.on("join_private", (id, userId) => this.#join(client, id, userId));
      client.on("set_force_start", (_room, wanted) => this.#vote(client, wanted));
      client.on("leave_game", () => this.#leave(client));

      const inMatch = (act: (match: Match) => void) => {
        const place = this.#places.get(client);
        if (place && "match" in place) act(place.match);
      };
      client.on("attack", (start, end, half, index) =>
        inMatch((match) => match.attack(client, { start, end, half, index })),
      );
      client.on("undo_move", () => inMatch((match) => match.command("undo", client)));
      client.on("clear_moves", () => inMatch((match) => match.command("clear", client)));
      client.on("surrender", () => inMatch((match) => match.surrender(client)));
    });
  }

  #username(userId: string): string {
    if (this.#duel) {
      const seat = this.#duel.players.indexOf(userId);
      return seat < 0 ? "" : `Player ${seat + 1}`;
    }
    const username = this.#usernames.get(userId) ?? `Guest ${this.#usernames.size + 1}`;
    this.#usernames.set(userId, username);
    return username;
  }

  #join(client: Client, id: string, userId: string) {
    this.#leave(client);
    const shared = this.#bots.includes(id) ? undefined : this.#rooms.get(id);
    const room = shared ?? { id, clients: [], votes: new Set() };
    if (room.clients.length === MAX_PLAYERS) return;
    if (this.#duel) {
      const seat = this.#duel.players.indexOf(userId);
      if (id !== this.#duel.room || seat < 0 || room.clients.some((c) => c.data.seat === seat))
        return;
      client.data = { username: this.#username(userId), seat };
    } else client.data = { username: this.#username(userId) };
    room.clients.push(client);
    if (this.#duel) room.clients.sort((a, b) => (a.data.seat ?? 0) - (b.data.seat ?? 0));
    if (!this.#bots.includes(id)) this.#rooms.set(id, room);
    this.#places.set(client, { room });
    this.#changed(room);
  }

  #vote(client: Client, wanted: boolean) {
    const place = this.#places.get(client);
    if (!place || !("room" in place)) return;
    const { room } = place;
    if (wanted) room.votes.add(client);
    else room.votes.delete(client);
    this.#notify(room);

    const seats: Seat[] = room.clients.map((member) => ({
      username: member.data.username,
      client: member,
    }));
    if (this.#bots.includes(room.id)) seats.push({ username: room.id, bot: room.id });
    if (seats.length < 2 || room.votes.size < room.clients.length) return;
    this.#rooms.delete(room.id);
    const match = new Match(this.#newSim(), this.#replays, this.#timing, seats, this.#duel);
    for (const member of room.clients) this.#places.set(member, { match });
  }

  #leave(client: Client) {
    const place = this.#places.get(client);
    this.#places.delete(client);
    if (!place) return;
    if ("match" in place) {
      place.match.leave(client);
      return;
    }
    const { room } = place;
    room.clients.splice(room.clients.indexOf(client), 1);
    if (room.clients.length === 0) this.#rooms.delete(room.id);
    this.#changed(room);
  }

  /** Clears the votes, as the real server does whenever a lobby changes. */
  #changed(room: Room) {
    room.votes.clear();
    this.#notify(room);
  }

  #notify({ clients, votes }: Room) {
    const players = [...clients.keys()];
    for (const [index, client] of clients.entries()) {
      client.emit("queue_update", {
        isForcing: votes.has(client),
        lobbyIndex: index,
        numForce: [...votes].map((voter) => clients.indexOf(voter)),
        numPlayers: clients.length,
        options: {},
        owner: 0,
        playerColors: players,
        playerIndices: players,
        teams: players.map((player) => player + 1),
        usernames: clients.map((member) => member.data.username),
      });
    }
  }
}
