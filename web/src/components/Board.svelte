<script lang="ts">
  import type { Snippet } from "svelte";
  import type { Marks } from "../game/draw.ts";
  import { seenBy } from "../game/frame.ts";
  import type { Frame } from "../game/frame.ts";
  import { colorOf } from "../game/theme.ts";
  import { formatTurn } from "../game/turn.ts";
  import Leaderboard from "./Leaderboard.svelte";
  import GameMap from "./Map.svelte";

  type Props = {
    frame: Frame;
    usernames: string[];
    colors: number[];
    marks?: Marks;
    /** Whether the user can look through the eyes of one player. */
    canLook: boolean;
    pov?: number | undefined;
    map?: GameMap | undefined;
    onpick?: ((tile: number) => void) | undefined;
    /** Under the turn, and in the lower left and middle. */
    left?: Snippet;
    corner?: Snippet;
    bottom?: Snippet;
  };
  let {
    frame,
    usernames,
    colors,
    marks = {},
    canLook,
    pov = $bindable(),
    map = $bindable(),
    onpick,
    left,
    corner,
    bottom,
  }: Props = $props();

  const seen = $derived(seenBy(frame, pov));
  const palette = $derived(colors.map(colorOf));

  /** After a click, the space bar belongs to the game. Tab still focuses controls. */
  function releaseFocus(event: MouseEvent) {
    const focused = document.activeElement;
    if (
      event.detail > 0 &&
      focused instanceof HTMLElement &&
      focused.matches(":is(button, a, [type=checkbox])")
    ) {
      focused.blur();
    }
  }
</script>

<svelte:window onclick={releaseFocus} />

<main>
  <GameMap bind:this={map} board={seen} colors={palette} {marks} {onpick} />
  <div class="left">
    <div class="block turn">Turn {formatTurn(frame.turn)}</div>
    {@render left?.()}
  </div>
  <div class="players">
    <Leaderboard
      scores={frame.scores}
      {usernames}
      {colors}
      {pov}
      onlook={canLook ? (player) => (pov = player) : undefined}
    />
  </div>
  <div class="bottom">
    <div class="corner">{@render corner?.()}</div>
    {@render bottom?.()}
  </div>
</main>

<style>
  main {
    position: relative;
    display: grid;
    grid-template-rows: minmax(0, 1fr) auto;
    grid-template-columns: auto minmax(0, 1fr) auto;
    height: 100%;
  }

  .left {
    display: flex;
    flex-direction: column;
    grid-row: 1;
    grid-column: 1;
    gap: var(--space-1);
    align-items: flex-start;
    align-self: start;
    min-width: var(--size-turn);
  }

  .turn {
    min-width: var(--size-turn);
  }

  .players {
    grid-row: 1;
    grid-column: 3;
    align-self: start;
    max-height: 100%;
    overflow: auto;
  }

  .bottom {
    display: flex;
    grid-row: 2;
    grid-column: 1 / -1;
    flex-wrap: wrap;
    gap: var(--space-2);
    align-items: flex-end;
    justify-content: center;
    padding-bottom: var(--space-1);
  }

  .corner {
    position: absolute;
    bottom: var(--space-1);
    left: 0;
  }
</style>
