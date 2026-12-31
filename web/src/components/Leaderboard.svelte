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
    onlook?: ((player: number | undefined) => void) | undefined;
  };
  let { player, scores, usernames, colors, pov, onlook }: Props = $props();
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
        <td class="number">{total}</td>
        <td class="number">{tiles}</td>
      </tr>
    {/each}
  </tbody>
</table>
