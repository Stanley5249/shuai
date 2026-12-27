<script lang="ts">
  import type { Score } from "../game/frame.ts";
  import { colorOf } from "../game/theme.ts";

  type Props = {
    scores: Score[];
    usernames: string[];
    colors: number[];
    /** The player whose view is on the board. Without `onlook`, nobody can choose. */
    pov?: number | undefined;
    onlook?: ((player: number | undefined) => void) | undefined;
  };
  let { scores, usernames, colors, pov, onlook }: Props = $props();
</script>

<table class="leaderboard">
  <thead>
    <tr>
      {#if onlook}<th>POV</th>{/if}
      <th class="name">Player</th>
      <th class="number">Army</th>
      <th class="number">Land</th>
    </tr>
  </thead>
  <tbody>
    {#each scores as { i, dead, total, tiles } (i)}
      <tr class={{ dead }}>
        {#if onlook}
          <td>
            <input
              type="checkbox"
              aria-label={`Show what ${usernames[i] ?? ""} sees`}
              checked={pov === i}
              onchange={() => onlook(pov === i ? undefined : i)}
            />
          </td>
        {/if}
        <td class="name" title={usernames[i]} style:--player={colorOf(colors[i])}>
          {usernames[i]}
        </td>
        <td class="number">{total}</td>
        <td class="number">{tiles}</td>
      </tr>
    {/each}
  </tbody>
</table>
