<script lang="ts">
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";

  type Props = { room: Room; stage: Extract<Stage, { name: "connecting" | "lobby" }> };
  let { room, stage }: Props = $props();

  const lobby = $derived(stage.name === "lobby" ? stage.lobby : undefined);
  const isStarting = $derived(stage.name === "lobby" && stage.isStarting);
  const players = $derived(lobby?.usernames ?? []);
  const title = $derived.by(() => {
    if (stage.name === "connecting") return "Connecting...";
    if (isStarting) return "Game Starting...";
    if (players.length < 2) return "Waiting for Players...";
    return `Room ${room.name}`;
  });
  const invite = $derived(new URL("/games/" + encodeURIComponent(room.name), location.origin).href);
</script>

<main>
  <h2 class="room-name" aria-live="polite">{title}</h2>
  <label class="invite">
    {room.isSpectator ? "Spectating" : "Invite a Player"}
    <input
      type="text"
      readonly
      value={invite}
      aria-label="Room link"
      title="Click to select the room link, then copy it"
      onfocus={({ currentTarget }) => currentTarget.select()}
      onclick={({ currentTarget }) => currentTarget.select()}
    />
  </label>
  {#if players.length}
    <table class="leaderboard" aria-label="Players">
      <tbody>
        {#each players as username, player (player)}
          <tr>
            <td class="name" title={username} style:--player={colorOf(lobby?.playerColors[player])}>
              {lobby?.lobbyIndex === player && !room.isSpectator ? "You: " : ""}{username}
            </td>
            {#if lobby?.numForce.includes(player)}
              <td class="vote voted">Voted</td>
            {:else}
              <td class="vote">Waiting</td>
            {/if}
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
  {#if lobby && players.length < 2 && !isStarting}
    <p>
      To add a bot, run
      <code>shuai join &lt;weights&gt;{room.name === "shuai" ? "" : " --room <name>"}</code>
    </p>
  {/if}
  <div class="action">
    {#if !room.isSpectator && players.length >= 2}
      <button
        class={{ button: true, force: true, inverted: lobby?.isForcing }}
        type="button"
        disabled={isStarting}
        aria-pressed={lobby?.isForcing ?? false}
        onclick={() => room.forceStart(!lobby?.isForcing)}
      >
        Force Start {lobby?.numForce.length ?? 0} / {players.length}
      </button>
    {:else if room.isSpectator && players.length >= 2}
      <p>Waiting for the players to start.</p>
    {/if}
    <a class="button" href="/">Leave Room</a>
  </div>
</main>

<style>
  main {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-3);
    align-content: safe center;
    overflow: auto;
    justify-items: center;
    height: 100%;
    text-align: center;
  }

  .invite {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: var(--space-2);
  }

  .action {
    display: grid;
    justify-items: center;
    gap: var(--space-2);
  }

  .invite input {
    width: var(--size-invite);
    min-width: 0;
  }
</style>
