import type { NewGame } from "./sim.ts";

export const MAX_PLAYERS = 16;

/** The choice of a player that commands play, beside the names of the bots. */
export const HUMAN = "human";
/** The name of Shuai's own bot. */
export const SHUAI = "shuai";

/** A page address that opens a replay, or that sets up a game. */
export type Request = { replay: string } | NewGame;

type Player = NewGame["players"][number];

/** Returns the bot that a choice of player names, if any. */
export function botOf(choice: string): string | null {
  return choice === HUMAN ? null : choice;
}

/** Returns a display name for a player seat based on its role. */
export function roleName(choices: string[], index: number): string {
  const choice = choices[index] ?? HUMAN;
  const label = choice === HUMAN ? "You" : choice === SHUAI ? "Shuai" : choice;
  const same = choices.filter((other) => other === choice).length;
  if (same <= 1) return label;
  const rank = choices.slice(0, index + 1).filter((other) => other === choice).length;
  return `${choice === HUMAN ? "Human" : label} ${rank}`;
}

/** Builds a player entry with a clear role-based name. */
export function newPlayer(index: number, choice: string, team = index + 1, name?: string): Player {
  return { name: name ?? roleName([choice], 0), team, bot: botOf(choice) };
}

/** Reads who plays, defaulting to you against Shuai when available (otherwise two humans). */
export function readPlayers(
  parameters: URLSearchParams,
  availableBots: string[] = [SHUAI],
): Player[] {
  const given = parameters.getAll("player");
  const fallback = availableBots.includes(SHUAI) ? SHUAI : HUMAN;
  const choices = given.length > 0 ? given : [HUMAN, fallback];
  const teams = parameters.getAll("team");
  return choices.map((choice, index) =>
    newPlayer(index, choice, Number(teams[index] ?? index + 1), roleName(choices, index)),
  );
}

/** Reads what a page address asks for. Each game has one, so a link repeats it. */
export function readStart(
  search: string,
  randomSeed: () => number,
  availableBots: string[] = [SHUAI],
): Request {
  const parameters = new URLSearchParams(search);
  const replay = parameters.get("replay");
  if (replay) return { replay };

  const players = readPlayers(parameters, availableBots);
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
