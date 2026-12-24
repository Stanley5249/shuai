export const EMPTY = -1;
export const MOUNTAIN = -2;
export const FOG = -3;
export const FOG_OBSTACLE = -4;

/** The tiles one step away in the four move directions. */
export function neighbors({ width, height }: { width: number; height: number }, tile: number) {
  const column = tile % width;
  return [
    ...(column > 0 ? [tile - 1] : []),
    ...(column < width - 1 ? [tile + 1] : []),
    ...(tile >= width ? [tile - width] : []),
    ...(tile < width * (height - 1) ? [tile + width] : []),
  ];
}
