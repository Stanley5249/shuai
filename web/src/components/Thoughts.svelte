<script lang="ts">
  import type { Thoughts } from "../game/draw.ts";
  import { colorOf } from "../game/theme.ts";

  type Props = {
    /** What each bot that shares its thoughts thinks, if the board shows them. */
    thoughts: [player: number, thoughts: Thoughts][];
    usernames: string[];
    colors: number[];
  };
  let { thoughts, usernames, colors }: Props = $props();

  /** By seat, so the reports keep their places whichever bot answers first. */
  const seated = $derived(thoughts.toSorted(([a], [b]) => a - b));
</script>

{#each seated as [player, { win }] (player)}
  <p class="block estimate">
    <span title={usernames[player]} class="chip" style:--player={colorOf(colors[player])}>
      {usernames[player]}
    </span>
    {Math.round(100 * win)}% to win
  </p>
{/each}

<style>
  .estimate {
    display: flex;
    gap: var(--space-1);
    align-items: center;
  }
</style>
