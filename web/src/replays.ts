import type { Replay } from "./game/playback.svelte.ts";

export type Entry = {
  id: string;
  usernames: string[];
  /** The players who won, by seat. An older server does not send them. */
  winners?: number[];
  turns: number;
  saved: number;
};

/** The last file that the user opened. The server does not keep it. */
let opened: Replay | undefined;

async function read<Answer>(address: string, request?: RequestInit): Promise<Answer> {
  const response = await fetch(address, request);
  // The server explains a failure in a sentence.
  if (!response.ok) throw new Error(await response.text());
  return (await response.json()) as Answer;
}

/** A game that still runs. */
export type Running = { room: string; usernames: string[]; turns: number };

export function listRunning(): Promise<Running[]> {
  return read("/api/games");
}

export function listReplays(): Promise<Entry[]> {
  return read("/api/replays");
}

export async function loadReplay(id: string): Promise<Replay> {
  return opened?.id === id ? opened : read(`/api/replays/${encodeURIComponent(id)}`);
}

/** Opens a replay file and returns its ID. */
export async function openFile(file: File): Promise<string> {
  opened = await read<Replay>("/api/replays", { method: "POST", body: file });
  return opened.id;
}
