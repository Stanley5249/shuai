<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { colorOf } from "../names.ts";
  import { botOf, HUMAN } from "../start.ts";

  let { lab }: { lab: Lab } = $props();
  const { view, start } = $derived(lab);
  const hasTeams = $derived(new Set(view.teams).size < view.teams.length);
</script>

<table>
  <thead>
    <tr>
      <th>POV</th>
      {#if hasTeams}<th>Team</th>{/if}
      <th>Player</th>
      <th>Played by</th>
      <th>Army</th>
      <th>Land</th>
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
        <td class="name" style:background={colorOf(start.colors[i])}>{start.usernames[i]}</td>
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
      </tr>
    {/each}
  </tbody>
</table>

<style>
  table {
    position: fixed;
    top: 0;
    right: 0;
    background: black;
  }

  :is(td, th) {
    max-width: 150px;
    padding: 5px;
    overflow: hidden;
    font-weight: 400;
    font-variant-numeric: tabular-nums;
    color: black;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
    background: white;
  }

  .name {
    min-width: 40px;
    color: white;
  }

  .dead {
    opacity: 0.4;
  }

  input {
    margin: 0;
    vertical-align: middle;
  }

  select {
    background: transparent;
  }

  @media (width <= 600px) {
    :is(td, th) {
      max-width: 80px;
      padding: 0 2px;
      font-size: 12px;
    }
  }
</style>
