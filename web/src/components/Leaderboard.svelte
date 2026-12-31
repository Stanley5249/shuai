<script lang="ts">
  import type { Score } from "../game/frame.ts";
  import { colorOf } from "../game/theme.ts";

  type Props = {
    scores: Score[];
    player?: number | undefined;
    usernames: string[];
    colors: number[];
    /** The player whose view is on the board. Without `onlook`, nobody can choose. */
    pov?: number | undefined;
    /** The chance to win that each bot gives itself. Without it, the table has no such column. */
    wins?: ReadonlyMap<number, number> | undefined;
    onlook?: ((player: number | undefined) => void) | undefined;
  };
  let { player, scores, usernames, colors, pov, wins, onlook }: Props = $props();
  const id = $props.id();
</script>

<table class="leaderboard">
  <thead>
    <tr>
      {#if onlook}
        <th>
          <button
            class="pov"
            type="button"
            title="Show the full map"
            aria-label="Show full map"
            disabled={pov === undefined}
            onclick={() => onlook(undefined)}
          >
            POV
          </button>
        </th>
      {/if}
      <th class="name">Player</th>
      {#if wins}<th class="win" title="The chance to win that each bot expects">Win</th>{/if}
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
              id={`${id}-${i}`}
              type="checkbox"
              aria-label={`Show what ${usernames[i] ?? ""} sees`}
              checked={pov === i}
              onchange={({ currentTarget }) => onlook(currentTarget.checked ? i : undefined)}
            />
          </td>
        {/if}
        <td class="name" title={usernames[i]} style:--player={colorOf(colors[i])}>
          {#if onlook}
            <label for={`${id}-${i}`}>{usernames[i]}</label>
          {:else}
            {player === i ? "You: " : ""}{usernames[i]}
          {/if}
        </td>
        {#if wins}
          {const win = $derived(wins.get(i))}
          <td class="win">{win === undefined ? "" : `${Math.round(100 * win)}%`}</td>
        {/if}
        <td class="number">{total}</td>
        <td class="number">{tiles}</td>
      </tr>
    {/each}
  </tbody>
</table>
