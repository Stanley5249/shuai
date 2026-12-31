/** The colors of the board. The canvas cannot use the variables of theme.css. */
export const BOARD = {
  empty: "#dcdcdc",
  mountain: "#acacac",
  /** Cities and armies of nobody. */
  neutral: "#808080",
  fog: "#393939",
  line: "black",
  mark: "white",
  /** The teal of the site, for what a bot thinks. */
  thought: "#008080",
  /** What the network of a bot liked best before its search chose another move. */
  overruled: "#808080",
  outline: "rgb(0 0 0 / 60%)",
  /** The site darkens the tiles next to the selection by a fifth, but not the fog. */
  reachable: "rgb(0 0 0 / 20%)",
};

const PLAYERS = [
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
  return PLAYERS[color ?? -1] ?? BOARD.neutral;
}

/**
 * Returns the size of an army count, in units of the tile. As on the site, it grows with the tile
 * from 8px to 18px and then stops, so a close look at the map shows more ground and not larger text.
 */
export function numberSize(cell: number, ratio: number): number {
  const pixels = Math.min(Math.max((12 / 32) * (cell / ratio), 8), 18);
  return (Math.round(pixels * ratio) * 32) / cell;
}
