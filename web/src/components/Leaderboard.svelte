<script lang="ts">
  import type { Lab } from "../lab.svelte.ts";
  import { botOf, HUMAN, SHUAI } from "../start.ts";
  import { colorOf } from "../theme.ts";

  let { lab }: { lab: Lab } = $props();
  const { view, start, thoughts } = $derived(lab);
  const hasTeams = $derived(new Set(view.teams).size < view.teams.length);

  function optionLabel(choice: string, player: number): string {
    if (choice === HUMAN) return lab.roleOf(player) === "You" ? "You" : "Human";
    if (choice === SHUAI) return "Shuai";
    return choice;
  }
</script>

<div>
  <table>
    <thead>
      <tr>
        <th>POV</th>
        {#if hasTeams}<th>Team</th>{/if}
        <th>Player</th>
        <th>{lab.mode === "replay" ? "On Resume" : "Role"}</th>
        <th class="number">Army</th>
        <th class="number">Land</th>
        {#if thoughts}<th class="number">Win</th>{/if}
      </tr>
    </thead>
    <tbody>
      {#each view.scores as { i, dead, total, tiles } (i)}
        <tr class={{ dead, you: lab.mode === "play" && lab.human === i }}>
          <td>
            <input
              type="checkbox"
              aria-label={`View as ${start.usernames[i] ?? i}`}
              disabled={lab.resuming}
              checked={lab.viewer === i}
              onchange={() => void lab.look(lab.viewer === i ? undefined : i).catch(lab.fail)}
            />
          </td>
          {#if hasTeams}<td>{view.teams[i]}</td>{/if}
          <td class="player" title={start.usernames[i]} style:--player={colorOf(start.colors[i])}>
            {start.usernames[i]}
          </td>
          <td>
            <select
              class={{ role: true, human: view.players[i] === null }}
              aria-label={`${lab.mode === "replay" ? "Role on resume" : "Role"} for ${start.usernames[i] ?? i}`}
              disabled={lab.resuming}
              value={view.players[i] ?? HUMAN}
              onchange={({ currentTarget }) => {
                void lab.assign(i, botOf(currentTarget.value)).catch(lab.fail);
                // The keyboard goes back to the game.
                currentTarget.blur();
              }}
            >
              {#each [HUMAN, ...lab.bots] as name (name)}
                <option value={name}>{optionLabel(name, i)}</option>
              {/each}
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
