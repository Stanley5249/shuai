<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { botOf, HUMAN } from "../start.ts";
  import { colorOf } from "../theme.ts";

  let { lab }: { lab: Lab } = $props();
  const { view, start, thoughts } = $derived(lab);
  const hasTeams = $derived(new Set(view.teams).size < view.teams.length);
</script>

<div>
  <table>
    <thead>
      <tr>
        <th>POV</th>
        {#if hasTeams}<th>Team</th>{/if}
        <th>Player</th>
        <th>Played By</th>
        <th class="number">Army</th>
        <th class="number">Land</th>
        {#if thoughts}<th class="number">Win</th>{/if}
      </tr>
    </thead>
    <tbody>
      {#each view.scores as { i, dead, total, tiles } (i)}
        <tr class={{ dead }}>
          <td>
            <input
              type="checkbox"
              aria-label={`Show only what ${start.usernames[i] ?? i} sees`}
              checked={lab.viewer === i}
              onchange={() => lab.look(lab.viewer === i ? undefined : i)}
            />
          </td>
          {#if hasTeams}<td>{view.teams[i]}</td>{/if}
          <td class="player" style:--player={colorOf(start.colors[i])}>{start.usernames[i]}</td>
          <td>
            <select
              aria-label={`Who plays ${start.usernames[i] ?? i}`}
              value={view.players[i] ?? HUMAN}
              onchange={({ currentTarget }) => {
                lab.assign(i, botOf(currentTarget.value));
                // The keyboard goes back to the game.
                currentTarget.blur();
              }}
            >
              {#each [HUMAN, ...lab.bots] as name (name)}<option>{name}</option>{/each}
            </select>
          </td>
          <td>{total}</td>
          <td>{tiles}</td>
          {#if thoughts}
            <td>{Math.round(100 * (i === thoughts.player ? thoughts.win : 1 - thoughts.win))}%</td>
          {/if}
        </tr>
      {/each}
    </tbody>
  </table>
</div>

<style>
  div {
    grid-area: players;
    align-self: start;
    justify-self: end;
    max-width: 100%;
    max-height: 100%;
    overflow: auto;
  }
</style>
