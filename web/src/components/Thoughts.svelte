<script lang="ts">
  import type { Thoughts } from "../game/draw.ts";
  import { colorOf } from "../game/theme.ts";
  import Icon from "./Icon.svelte";

  type Props = {
    isShown: boolean;
    ontoggle: () => void;
    /** What each bot that shares its thoughts thinks, for the player whose view is on the board. */
    thoughts: [player: number, thoughts: Thoughts][];
    usernames: string[];
    colors: number[];
  };
  let { isShown, ontoggle, thoughts, usernames, colors }: Props = $props();

  /** By seat, so the reports keep their places whichever bot answers first. */
  const seated = $derived(thoughts.toSorted(([a], [b]) => a - b));
</script>

<!-- One row, so that the map keeps its place when the reports appear. -->
<div class="strip thoughts">
  <button
    type="button"
    aria-pressed={isShown}
    title="Show what each bot expects and plans"
    onclick={ontoggle}
  >
    <Icon name="eye" />Bot Thoughts
  </button>
  {#if isShown}
    {#each seated as [player, { win }] (player)}
      {const chance = $derived(`${Math.round(100 * win)}% win`)}
      <span
        class="player"
        role="img"
        aria-label={`${usernames[player] ?? ""}: ${chance}`}
        title={`${usernames[player] ?? ""} expects a ${Math.round(100 * win)}% chance to win`}
        style:--player={colorOf(colors[player])}
      >
        {chance}
      </span>
    {:else}
      <span class="silent">No report</span>
    {/each}
  {/if}
</div>
