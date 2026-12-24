import type { ReplayGame } from "./protocol.ts";

/** Replays opened from a file, which the server does not keep. */
export const opened = new Map<string, ReplayGame>();

/** Returns the replay of a response, or throws what the server says is wrong. */
export async function loadReplay(request: Promise<Response>): Promise<ReplayGame> {
  const response = await request;
  if (!response.ok) throw new Error(await response.text());
  return (await response.json()) as ReplayGame;
}
