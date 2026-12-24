import type { NewGame } from "./sim.ts";

export const MAX_PLAYERS = 16;

/** The choice of a player that commands play, beside the names of the bots. */
export const HUMAN = "human";

/** A page address that opens a replay, or that sets up a game. */
export type Request = { replay: string } | NewGame;

type Player = NewGame["players"][number];

/** Returns the bot that a choice of player names, if any. */
export function botOf(choice: string): string | null {
  return choice === HUMAN ? null : choice;
}

/** Names a player by the letter of its general on a map in text form. */
export function newPlayer(index: number, choice: string, team = index + 1): Player {
  const name = String.fromCharCode("A".charCodeAt(0) + index);
  return { name, team, bot: botOf(choice) };
}

/** Reads who plays, which is the user against the fighter by default. */
export function readPlayers(parameters: URLSearchParams): Player[] {
  const choices = parameters.getAll("player");
  const teams = parameters.getAll("team");
  return (choices.length > 0 ? choices : [HUMAN, "fighter"]).map((choice, index) =>
    newPlayer(index, choice, Number(teams[index] ?? index + 1)),
  );
}

/** Reads what a page address asks for. Each game has one, so a link repeats it. */
export function readStart(search: string, randomSeed: () => number): Request {
  const parameters = new URLSearchParams(search);
  const replay = parameters.get("replay");
  if (replay) return { replay };

  const players = readPlayers(parameters);
  const text = parameters.get("map");
  if (text?.trim()) return { id: "map", map: { text }, players };
  const wanted = parameters.get("seed");
  const seed = wanted ? Number(wanted) : randomSeed();
  return { id: `seed-${seed}`, map: { seed }, players };
}

/** Returns the address with the seed of its map. */
export function withSeed(search: string, seed: number): string {
  const parameters = new URLSearchParams(search);
  parameters.set("seed", String(seed));
  return `?${parameters.toString()}`;
}
