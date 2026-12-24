const COLORS = [
  "#ff0000",
  "#2792ff",
  "#008000",
  "#008080",
  "#fa8c01",
  "#f032e6",
  "#800080",
  "#9b0101",
  "#b3ac32",
  "#9a5e24",
  "#1031ff",
  "#594ca5",
  "#85a91c",
  "#ff6668",
  "#b47fca",
  "#b49971",
];

/** Returns the color that the site shows for a color number. */
export function colorOf(color: number | undefined): string {
  return COLORS[color ?? -1] ?? "gray";
}

/** A turn as the site shows it: two updates make one turn, and a dot marks the half. */
export function turnLabel(turn: number): string {
  return `Turn ${Math.floor(turn / 2)}${turn % 2 === 1 ? "." : ""}`;
}
