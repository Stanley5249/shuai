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
</script>

{#each thoughts as [player, { win }] (player)}
  <p class="block">
    <span class="chip" style:--player={colorOf(colors[player])}>
      {usernames[player]}
    </span>
    {Math.round(100 * win)}% to win
  </p>
{/each}

<style>
  /* The board needs the space, and choosing a player shows only its thoughts. */
  @media (width < 500px) {
    .chip {
      display: none;
    }
  }
</style>
