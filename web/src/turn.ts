/** Writes a turn as the site does: two updates make one, and a dot marks the second half. */
export function formatTurn(turn: number): string {
  return `${Math.floor(turn / 2)}${turn % 2 === 1 ? "." : ""}`;
}

/** Reads what `formatTurn` writes. */
export function parseTurn(text: string): number | undefined {
  const [, whole, half] = /^\s*(\d+)(\.?)\s*$/.exec(text) ?? [];
  return whole === undefined ? undefined : Number(whole) * 2 + (half ? 1 : 0);
}
