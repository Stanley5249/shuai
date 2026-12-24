<script lang="ts">
  import type { Board } from "../board.ts";
  import { drawBoard } from "../draw.ts";
  import type { Camera } from "../draw.ts";
  import { NO_ORDERS } from "../orders.ts";
  import type { Orders } from "../orders.ts";

  type Props = {
    board: Board;
    /** Each player's color. */
    colors: string[];
    orders?: Orders;
    onpick?: (tile: number) => void;
  };
  let { board, colors, orders = NO_ORDERS, onpick }: Props = $props();

  const ZOOM = { min: 10, max: 80 };
  /** How far the pointer moves, in pixels, before a click becomes a drag. */
  const DRAG = 5;

  let canvas: HTMLCanvasElement;
  let width = $state(0);
  let height = $state(0);
  /** Where the user moved the map, or `undefined` to fit it in the window. */
  let moved = $state.raw<Camera>();
  let drag: { x: number; y: number; camera: Camera; moving: boolean } | undefined;

  const fitted = $derived.by((): Camera => {
    const largest = Math.min((width * 0.95) / board.width, (height * 0.9) / board.height, 40);
    const cell = Math.max(Math.floor(largest), ZOOM.min);
    return {
      x: (width - board.width * cell) / 2,
      y: (height - board.height * cell) / 2,
      cell,
    };
  });
  const camera = $derived(moved ?? fitted);

  export function fit() {
    moved = undefined;
  }

  export function centerOn(tile: number) {
    const { cell } = camera;
    moved = {
      x: width / 2 - ((tile % board.width) + 0.5) * cell,
      y: height / 2 - (Math.floor(tile / board.width) + 0.5) * cell,
      cell,
    };
  }

  export function zoom(factor: number, x = width / 2, y = height / 2) {
    const wanted = factor > 1 ? Math.ceil(camera.cell * factor) : Math.floor(camera.cell * factor);
    const cell = Math.min(Math.max(wanted, ZOOM.min), ZOOM.max);
    const scale = cell / camera.cell;
    moved = { x: x - (x - camera.x) * scale, y: y - (y - camera.y) * scale, cell };
  }

  $effect(() => {
    const ratio = window.devicePixelRatio;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(ratio, ratio);
    drawBoard(context, board, colors, orders, camera);
  });

  function pointerdown(event: PointerEvent) {
    canvas.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, camera, moving: false };
  }

  function pointermove(event: PointerEvent) {
    if (!drag) return;
    const [x, y] = [event.clientX - drag.x, event.clientY - drag.y];
    drag.moving ||= Math.hypot(x, y) > DRAG;
    if (drag.moving) moved = { ...drag.camera, x: drag.camera.x + x, y: drag.camera.y + y };
  }

  function pointerup(event: PointerEvent) {
    const clicked = drag?.moving === false;
    drag = undefined;
    if (!clicked) return;
    const column = Math.floor((event.clientX - camera.x) / camera.cell);
    const row = Math.floor((event.clientY - camera.y) / camera.cell);
    const inside = column >= 0 && column < board.width && row >= 0 && row < board.height;
    if (inside) onpick?.(row * board.width + column);
  }

  function wheel(event: WheelEvent) {
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX, event.clientY);
  }
</script>

<svelte:window bind:innerWidth={width} bind:innerHeight={height} />
<canvas
  bind:this={canvas}
  onpointerdown={pointerdown}
  onpointermove={pointermove}
  onpointerup={pointerup}
  onpointercancel={() => (drag = undefined)}
  onwheel={wheel}
></canvas>

<style>
  canvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    touch-action: none;
  }
</style>
