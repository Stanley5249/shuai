<script lang="ts">
  import { COLORS } from "../names.ts";
  import type { Score } from "../protocol.ts";

  type Props = {
    scores: Score[];
    usernames: string[];
    teams: number[];
    /** The team whose view is shown, in a replay. */
    perspective?: number | undefined;
    onperspective?: (team: number | undefined) => void;
  };
  let { scores, usernames, teams, perspective, onperspective }: Props = $props();

  const groups = $derived.by(() => {
    const byTeam = Map.groupBy(scores, (score) => teams[score.i] ?? score.i);
    return [...byTeam].map(([team, members]) => ({
      team,
      members,
      total: members.reduce((sum, { total }) => sum + total, 0),
      tiles: members.reduce((sum, { tiles }) => sum + tiles, 0),
    }));
  });
  const hasTeams = $derived(groups.length < scores.length);
</script>

{#snippet eye(team: number)}
  {#if onperspective}
    <td>
      <input
        type="checkbox"
        aria-label="Show only what this team sees"
        checked={perspective === team}
        onchange={() => onperspective(perspective === team ? undefined : team)}
      />
    </td>
  {/if}
{/snippet}

<table>
  <thead>
    <tr>
      {#if onperspective}<th>View</th>{/if}
      <th>Player</th>
      <th>Army</th>
      <th>Land</th>
    </tr>
  </thead>
  <tbody>
    {#each groups as { team, members, total, tiles } (team)}
      {#if hasTeams}
        <tr class="team">
          {@render eye(team)}
          <td>Team {team}</td>
          <td>{total}</td>
          <td>{tiles}</td>
        </tr>
      {/if}
      {#each members as score (score.i)}
        <tr class={{ dead: score.dead }}>
          {#if hasTeams && onperspective}<td></td>{:else}{@render eye(team)}{/if}
          <td class="name" style:background={COLORS[score.color]}>{usernames[score.i]}</td>
          <td>{score.total}</td>
          <td>{score.tiles}</td>
        </tr>
      {/each}
    {/each}
  </tbody>
</table>

<style>
  table {
    position: fixed;
    top: 0;
    right: 0;
    z-index: 25;
    min-width: 300px;
    background: black;
  }

  :is(td, th) {
    max-width: 250px;
    padding: 5px;
    overflow: hidden;
    color: black;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
    background: white;
  }

  .name {
    color: white;
  }

  .team td {
    font-weight: 700;
    background: #ddd;
  }

  .dead {
    opacity: 0.4;
  }
</style>
