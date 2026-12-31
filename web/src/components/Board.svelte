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
    mode?: "Playing" | "Watching" | "Game Over" | undefined;
    player?: number | undefined;
    usernames: string[];
    colors: number[];
    marks?: Marks;
    /** Whether the user can look through the eyes of one player. */
    canLook: boolean;
    pov?: number | undefined;
    map?: GameMap | undefined;
    onpick?: ((tile: number) => void) | undefined;
    menu?: Snippet;
    left?: Snippet;
    bottom?: Snippet;
    reports?: Snippet;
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
    menu,
    left,
    bottom,
    reports,
  }: Props = $props();

  const seen = $derived(seenBy(frame, pov));
  const palette = $derived(colors.map(colorOf));

  /** After a click, the space bar belongs to the game. Tab still focuses controls. */
  function releaseFocus(event: MouseEvent) {
    const focused = document.activeElement;
    if (
      event.detail &&
      focused instanceof HTMLElement &&
      focused.matches("button, a, [type=checkbox]")
    ) {
      focused.blur();
    }
  }
</script>

<svelte:window onclick={releaseFocus} />

<main>
  <GameMap bind:this={map} board={seen} colors={palette} {marks} {onpick} />
  <div class="left">
    <div class="block turn">
      <span>Turn {formatTurn(frame.turn)}</span>{#if mode}
        <small>{mode}</small>
      {/if}{@render menu?.()}
    </div>
    <div class="actions">{@render left?.()}</div>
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
    <div class="reports">{@render reports?.()}</div>
  </div>
  {#if bottom}<div class="bottom">{@render bottom()}</div>{/if}
</main>

<style>
  main {
    display: grid;
    grid-template-rows: minmax(0, 1fr) auto;
    grid-template-columns: auto minmax(0, 1fr) auto;
    height: 100%;
  }

  .left,
  .actions {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    align-items: flex-start;
  }

  .left {
    grid-row: 1;
    grid-column: 1;
    align-self: start;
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

  .reports {
    display: grid;
    justify-items: end;
    gap: var(--space-1);
    padding: var(--space-1);
  }

  .bottom {
    grid-row: -2;
    grid-column: 1 / -1;
    justify-self: center;
    padding-bottom: var(--space-1);
  }

  @media (width >= 900px) {
    .left {
      width: var(--size-form);
    }
    .bottom {
      grid-column: 2;
      padding-bottom: var(--space-2);
    }
  }

  @media (width < 680px) {
    main {
      grid-template-rows: auto minmax(0, 1fr) auto auto;
    }

    .left {
      width: var(--size-turn);
    }

    .turn {
      min-height: var(--size-header);
    }

    /* Over the map, which would otherwise shrink when a menu opens. */
    .actions {
      position: absolute;
      top: var(--space-header);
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
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      grid-row: 3;
      grid-column: 1 / -1;
    }
  }
</style>
