import { FOG, FOG_OBSTACLE, MOUNTAIN, neighbors } from "./board.ts";
import type { Cursor } from "./cursor.ts";
import type { View } from "./sim.ts";

/** Where the map's top left corner is on the canvas, and how wide a tile is. */
export type Camera = { x: number; y: number; cell: number };

// Icons are strokes on a tile of 32 units.
const ICONS = {
  crown: new Path2D(
    "M9 25V20H23V25ZM9 20L7 11L12.5 15.5L16 8L19.5 15.5L25 11L23 20M7 11a1.5 1.5 0 1 1 .01 0" +
      "M16 8a1.5 1.5 0 1 1 .01 0M25 11a1.5 1.5 0 1 1 .01 0",
  ),
  city: new Path2D(
    "M7 27V13H10V16H13V8H15V10H17V8H19V16H22V13H25V27ZM14 27V22a2 2 0 0 1 4 0V27M15 13H17",
  ),
  mountain: new Path2D("M5 25L13 9L19 21M17 17L20 13L27 25"),
};

const ARROWS = [
  { x: 0.87, y: 0.5, angle: 0 },
  { x: 0.5, y: 0.88, angle: Math.PI / 2 },
  { x: 0.12, y: 0.5, angle: Math.PI },
  { x: 0.5, y: 0.12, angle: -Math.PI / 2 },
];
const ARROW = new Path2D("M-4 -3.5L3 0L-4 3.5Z");

function background(board: View, tile: number, colors: string[]): string {
  const terrain = board.terrain[tile] ?? FOG;
  if (terrain >= 0) return colors[terrain] ?? "#dcdcdc";
  if (terrain === FOG || terrain === FOG_OBSTACLE) return "#393939";
  if (terrain === MOUNTAIN) return "#bbbbbb";
  return board.cities.includes(tile) || board.armies[tile] ? "#808080" : "#dcdcdc";
}

function icon(board: View, tile: number): Path2D | undefined {
  const terrain = board.terrain[tile];
  if (terrain === MOUNTAIN || terrain === FOG_OBSTACLE) return ICONS.mountain;
  if (board.generals.includes(tile)) return ICONS.crown;
  return board.cities.includes(tile) ? ICONS.city : undefined;
}

function drawText(context: CanvasRenderingContext2D, text: string, y = 16) {
  context.font = "400 12px Quicksand, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.lineWidth = 2;
  context.lineJoin = "round";
  context.strokeStyle = "rgb(0 0 0 / 60%)";
  context.strokeText(text, 16, y, 30);
  context.fillStyle = "white";
  context.fillText(text, 16, y, 30);
}

/** Returns the width of a border: a whole number of pixels, which grows with the tile. */
function line(cell: number): number {
  return (Math.max(1, Math.round(cell / 32)) * 32) / cell;
}

function drawTile(
  context: CanvasRenderingContext2D,
  board: View,
  tile: number,
  colors: string[],
  cell: number,
) {
  context.fillStyle = background(board, tile, colors);
  context.fillRect(0, 0, 32, 32);
  const terrain = board.terrain[tile] ?? FOG;
  if (terrain !== FOG && terrain !== FOG_OBSTACLE) {
    context.lineWidth = line(cell);
    context.strokeStyle = "black";
    context.strokeRect(0, 0, 32, 32);
  }
  const shape = icon(board, tile);
  if (shape) {
    context.lineWidth = 1.2;
    context.strokeStyle = "black";
    context.stroke(shape);
  }
  const army = board.armies[tile];
  if (army) drawText(context, String(army));
}

function drawOrders(
  context: CanvasRenderingContext2D,
  board: View,
  cursor: Cursor | undefined,
  cell: number,
) {
  const at = (tile: number, draw: () => void) => {
    context.save();
    context.translate((tile % board.width) * 32, Math.floor(tile / board.width) * 32);
    draw();
    context.restore();
  };
  for (const { start, end } of board.queues.flat()) {
    const direction = [1, board.width, -1, -board.width].indexOf(end - start);
    const arrow = ARROWS[direction];
    if (!arrow) continue;
    at(start, () => {
      context.translate(arrow.x * 32, arrow.y * 32);
      context.rotate(arrow.angle);
      context.lineWidth = 1.5;
      context.strokeStyle = "rgb(0 0 0 / 60%)";
      context.stroke(ARROW);
      context.fillStyle = "white";
      context.fill(ARROW);
    });
  }

  if (!cursor) return;
  for (const tile of neighbors(board, cursor.tile)) {
    if (board.terrain[tile] === MOUNTAIN) continue;
    at(tile, () => {
      // The site shows these tiles at 40% over its background.
      context.fillStyle = "rgb(34 34 34 / 60%)";
      context.fillRect(0, 0, 32, 32);
    });
  }
  at(cursor.tile, () => {
    context.lineWidth = 2 * line(cell);
    context.strokeStyle = "white";
    context.strokeRect(0, 0, 32, 32);
    if (cursor.half) drawText(context, "50%", 26);
  });
}

/** Draws the board with the queued moves and the selection on a canvas of device pixels. */
export function drawBoard(
  context: CanvasRenderingContext2D,
  board: View,
  colors: string[],
  cursor: Cursor | undefined,
  camera: Camera,
) {
  // Whole pixels leave no seams between tiles.
  const [x, y, cell] = [camera.x, camera.y, camera.cell].map(Math.round) as [
    number,
    number,
    number,
  ];
  context.save();
  context.translate(x, y);
  context.scale(cell / 32, cell / 32);
  for (const tile of board.terrain.keys()) {
    context.save();
    context.translate((tile % board.width) * 32, Math.floor(tile / board.width) * 32);
    drawTile(context, board, tile, colors, cell);
    context.restore();
  }
  drawOrders(context, board, cursor, cell);
  context.restore();
}
