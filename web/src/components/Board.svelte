<script lang="ts">
  import type { Snippet } from "svelte";
  import type { Marks, Thoughts } from "../game/draw.ts";
  import { seenBy } from "../game/frame.ts";
  import type { Frame } from "../game/frame.ts";
  import { colorOf } from "../game/theme.ts";
  import { formatTurn } from "../game/turn.ts";
  import Leaderboard from "./Leaderboard.svelte";
  import { settings } from "../settings.svelte.ts";
  import Icon from "./Icon.svelte";
  import GameMap from "./Map.svelte";

  type Props = {
    frame: Frame;
    player?: number | undefined;
    usernames: string[];
    colors: number[];
    marks?: Omit<Marks, "thoughts">;
    /** The last report of each bot. Without it, there is nothing to switch on. */
    thoughts?: Iterable<[player: number, thoughts: Thoughts]> | undefined;
    onthoughts?: (areShown: boolean) => void;
    /** Whether the user can look through the eyes of players. */
    canLook: boolean;
    pov?: readonly number[];
    map?: GameMap | undefined;
    onpick?: ((tile: number) => void) | undefined;
    /** Whether a click on a tile does something, for the mouse to show. */
    canPick?: ((tile: number) => boolean) | undefined;
    /** The way out, always beside the turn. */
    exit: Snippet;
    /** The controls under the map. */
    dock?: Snippet | undefined;
    /** Whether a message covers the board. The controls hide, but keep their places. */
    isCovered?: boolean;
  };
  let {
    frame,
    player,
    usernames,
    colors,
    marks = {},
    thoughts,
    onthoughts = (areShown) => (settings.showsThoughts = areShown),
    canLook,
    pov = $bindable([]),
    map = $bindable(),
    onpick,
    canPick,
    exit,
    dock,
    isCovered = false,
  }: Props = $props();

  const seen = $derived(seenBy(frame, pov));
  /** A live game keeps the last report of each bot, which says nothing after the bot falls silent. */
  const isCurrent = ([player, { turn }]: [number, Thoughts]) =>
    frame.turn - turn <= 2 && !frame.scores.some(({ i, dead }) => i === player && dead);
  const shown = $derived(
    thoughts && settings.showsThoughts ? [...thoughts].filter(isCurrent) : undefined,
  );
  const wins = $derived(shown && new Map(shown.map(([player, { win }]) => [player, win])));
  /** The board shows what the selected players think. A result leaves it clear. */
  const drawn = $derived(
    isCovered ? [] : (shown ?? []).filter(([player]) => !pov.length || pov.includes(player)),
  );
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
  <GameMap
    bind:this={map}
    board={seen}
    colors={palette}
    marks={{ ...marks, thoughts: drawn }}
    {onpick}
    {canPick}
  />
  <div class="strip turn">
    <span class="cell">Turn {formatTurn(frame.turn)}</span>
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
        {wins}
        onlook={canLook && frame.visible ? (players) => (pov = players) : undefined}
      />
    </div>
    {#if thoughts}
      <div class={["strip", "thoughts", { covered: isCovered }]}>
        <button
          type="button"
          aria-pressed={settings.showsThoughts}
          title="Show what each bot expects and may do next. A bot reports after its opening, from about turn 25."
          onclick={() => onthoughts(!settings.showsThoughts)}
        >
          <Icon name="eye" />Bot Thoughts
        </button>
      </div>
    {/if}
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

  .thoughts {
    margin-top: var(--space-1);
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

    .thoughts {
      grid-row: 3;
      grid-column: 1 / -1;
      justify-self: center;
      margin: 0 0 var(--space-1);
    }
  }
</style>
