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
    mode: "Playing" | "Watching" | "Game Over" | "Replay";
    player?: number | undefined;
    usernames: string[];
    colors: number[];
    marks?: Marks;
    /** Whether the user can look through the eyes of one player. */
    canLook: boolean;
    pov?: number | undefined;
    map?: GameMap | undefined;
    onpick?: ((tile: number) => void) | undefined;
    /** The way out, always beside the turn. */
    exit: Snippet;
    /** The controls under the map. */
    dock?: Snippet | undefined;
    reports?: Snippet;
    /** Whether a message covers the board. The controls hide, but keep their places. */
    isCovered?: boolean;
  };
  let {
    frame,
    mode,
    player,
    usernames,
    colors,
    marks = {},
    canLook,
    pov = $bindable(),
    map = $bindable(),
    onpick,
    exit,
    dock,
    reports,
    isCovered = false,
  }: Props = $props();

  const seen = $derived(seenBy(frame, pov));
  const palette = $derived(colors.map(colorOf));

  /** After a click, the space bar belongs to the game. Tab still focuses controls. */
  function releaseFocus(event: MouseEvent) {
    const focused = document.activeElement;
    if (
      event.detail &&
      focused instanceof HTMLElement &&
      focused.matches(":not(dialog *):is(button, a, [type=checkbox])")
    ) {
      focused.blur();
    }
  }
</script>

<svelte:window onclick={releaseFocus} />

<main>
  <GameMap bind:this={map} board={seen} colors={palette} {marks} {onpick} />
  <div class="strip turn">
    <span class="cell">Turn {formatTurn(frame.turn)}<small>{mode}</small></span>
    {@render exit()}
  </div>
  <div class="players">
    <div class="scores">
      <Leaderboard
        scores={frame.scores}
        {player}
        {usernames}
        {colors}
        {pov}
        onlook={canLook && frame.visible ? (player) => (pov = player) : undefined}
      />
    </div>
    <div class={["reports", { covered: isCovered }]}>{@render reports?.()}</div>
  </div>
  {#if dock}<div class={["dock", { covered: isCovered }]}>{@render dock()}</div>{/if}
</main>

<style>
  main {
    display: grid;
    grid-template-rows: minmax(0, 1fr) auto;
    grid-template-columns: auto minmax(0, 1fr) auto;
    height: 100%;
  }

  .turn {
    grid-row: 1;
    grid-column: 1;
    align-self: start;
    justify-self: start;
  }

  .players {
    grid-row: 1;
    grid-column: 3;
    align-self: start;
    max-height: 100%;
    overflow: auto;
  }

  .reports {
    display: grid;
    gap: var(--space-1);
    padding-top: var(--space-1);
  }

  .dock {
    position: relative;
    display: grid;
    justify-items: center;
    grid-row: -2;
    grid-column: 1 / -1;
    justify-self: center;
    padding-bottom: var(--space-1);
  }

  @media (width >= 900px) {
    main {
      grid-template-columns: var(--size-left) minmax(0, 1fr) auto;
    }

    .dock {
      grid-column: 2;
      padding-bottom: var(--space-2);
    }
  }

  @media (width < 680px) {
    main {
      grid-template-rows: auto minmax(0, 1fr) auto auto;
    }

    .turn {
      flex-direction: column;
    }

    .players {
      display: contents;
    }

    .scores {
      grid-row: 1;
      grid-column: 3;
      overflow: auto;
      max-height: var(--size-scores);
    }

    .reports {
      grid-row: 3;
      grid-column: 1 / -1;
      justify-items: center;
      padding-bottom: var(--space-1);
    }
  }
</style>
