<script lang="ts">
  import { LAYERS } from "../game/draw.ts";
  import type { Thoughts } from "../game/draw.ts";
  import { colorOf } from "../game/theme.ts";
  import { settings } from "../settings.svelte.ts";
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

<div class="reports">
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
        {const chance = $derived(`${Math.round(100 * win)}%`)}
        <span
          role="img"
          aria-label={`${usernames[player] ?? ""}: ${chance} to win`}
          title={`${usernames[player] ?? ""} expects a ${chance} chance to win`}
        >
          <i class="swatch" style:--player={colorOf(colors[player])}></i>{chance}<span class="unit">
            win
          </span>
        </span>
      {:else}
        <span class="silent">No report</span>
      {/each}
    {/if}
  </div>
  {#if isShown}
    <div class="strip thoughts layers" role="group" aria-label="Layers">
      {#each LAYERS as { name, does } (name)}
        <label title={does}>
          <input
            type="checkbox"
            checked={!settings.hiddenLayers.includes(name)}
            onchange={() => settings.toggleLayer(name)}
          />{name}
        </label>
      {/each}
    </div>
  {/if}
</div>

<style>
  .reports {
    position: relative;
  }

  .layers {
    margin-top: var(--space-1);
  }

  @media (width < 360px) {
    .unit {
      display: none;
    }
  }

  /* Over the map, which keeps its place when the reports appear. */
  @media (width < 680px) {
    .layers {
      position: absolute;
      bottom: 100%;
      margin: 0 0 var(--space-1);
    }
  }
</style>
