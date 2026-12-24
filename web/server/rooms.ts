import { SPECTATOR_TEAM } from "../src/protocol.ts";
import type { ChatMessage, Options, QueueUpdate } from "../src/protocol.ts";
import type { Client, MatchSetup } from "./match.ts";

const MAX_PLAYERS = 16;

type Member = {
  username: string;
  color: number;
  team: number;
  player: { client: Client } | { bot: string };
};

/** A custom lobby. It ends when its game starts. */
export class Room {
  readonly #id: string;
  readonly #members: Member[] = [];
  readonly #votes = new Set<Client>();
  #options: Options = {};

  constructor(id: string) {
    this.#id = id;
  }

  get isEmpty(): boolean {
    return this.#clients().length === 0;
  }

  join(client: Client, username: string): boolean {
    return this.#add(username, { client });
  }

  addBot(bot: string): boolean {
    const count = this.#members.filter(({ player }) => "bot" in player).length;
    return this.#add(`${bot} ${count + 1}`, { bot });
  }

  removeBot() {
    const index = this.#members.findLastIndex(({ player }) => "bot" in player);
    if (index >= 0) this.#members.splice(index, 1);
    this.#changed();
  }

  leave(client: Client) {
    const index = this.#indexOf(client);
    if (index >= 0) this.#members.splice(index, 1);
    this.#votes.delete(client);
    this.#changed();
  }

  setOptions(client: Client, options: Options) {
    // Only the first member, who opened the room, can change the game.
    if (this.#clients()[0] !== client) return;
    const speed = options.game_speed;
    if (typeof speed !== "number") return;
    this.#options = { game_speed: Math.min(Math.max(speed, 0.25), 20) };
    this.#changed();
  }

  setTeam(client: Client, team: number) {
    const member = this.#members[this.#indexOf(client)];
    const valid = Number.isInteger(team) && team >= 1 && team <= SPECTATOR_TEAM;
    if (!member || !valid) return;
    member.team = team;
    this.#changed();
  }

  /** Counts a vote, and returns the game once everyone agrees to start it. */
  vote(client: Client, wanted: boolean): MatchSetup | undefined {
    if (wanted) this.#votes.add(client);
    else this.#votes.delete(client);
    this.#notify();

    const seats = this.#members.filter(({ team }) => team !== SPECTATOR_TEAM);
    const teams = new Set(seats.map(({ team }) => team));
    if (teams.size < 2 || this.#voters().some((voter) => !this.#votes.has(voter))) return undefined;
    const spectators = this.#clients((member) => member.team === SPECTATOR_TEAM);
    return { seats, spectators, options: this.#options, type: "custom" };
  }

  /** The players, or the spectators if only bots play. */
  #voters(): Client[] {
    const players = this.#clients(({ team }) => team !== SPECTATOR_TEAM);
    return players.length > 0 ? players : this.#clients();
  }

  #add(username: string, player: Member["player"]): boolean {
    if (this.#members.length >= MAX_PLAYERS) return false;
    const free = (taken: number[], first: number) => {
      let value = first;
      while (taken.includes(value)) value++;
      return value;
    };
    const color = free(
      this.#members.map((member) => member.color),
      0,
    );
    const team = free(
      this.#members.map((member) => member.team),
      1,
    );
    this.#members.push({ username, color, team, player });
    this.#changed();
    return true;
  }

  /** Clears the votes, as the real server does whenever the lobby changes. */
  #changed() {
    this.#votes.clear();
    this.#notify();
  }

  #notify() {
    const clients = this.#clients();
    for (const client of clients) {
      client.emit("queue_update", {
        isForcing: this.#votes.has(client),
        lobbyIndex: this.#indexOf(client),
        numForce: [...this.#votes].map((voter) => this.#indexOf(voter)),
        numPlayers: this.#members.length,
        options: this.#options,
        owner: clients[0] ? this.#indexOf(clients[0]) : 0,
        playerColors: this.#members.map(({ color }) => color),
        playerIndices: [...this.#members.keys()],
        teams: this.#members.map(({ team }) => team),
        usernames: this.#members.map(({ username }) => username),
      } satisfies QueueUpdate);
    }
  }

  #indexOf(client: Client): number {
    return this.#members.findIndex(({ player }) => "client" in player && player.client === client);
  }

  #clients(matches: (member: Member) => boolean = () => true): Client[] {
    return this.#members
      .filter(matches)
      .flatMap(({ player }) => ("client" in player ? [player.client] : []));
  }

  chat(client: Client, text: string) {
    const member = this.#members[this.#indexOf(client)];
    if (member) this.say({ text, username: member.username, playerColor: member.color });
  }

  say(message: ChatMessage) {
    for (const client of this.#clients()) {
      client.emit("chat_message", `chat_custom_queue_${this.#id}`, message);
    }
  }
}
