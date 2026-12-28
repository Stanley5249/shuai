<script lang="ts">
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";

  type Props = { room: Room; stage: Extract<Stage, { name: "connecting" | "lobby" }> };
  let { room, stage }: Props = $props();

  const lobby = $derived(stage.name === "lobby" ? stage.lobby : undefined);
  const isStarting = $derived(stage.name === "lobby" && stage.isStarting);
  const players = $derived(lobby?.usernames ?? []);
  const title = $derived(
    stage.name === "connecting"
      ? "Connecting..."
      : isStarting
        ? "Game Starting..."
        : players.length < 2
          ? "Waiting for Players..."
          : "Custom Game",
  );
  const place = $derived(room.name === "shuai" ? "" : ` --room ${room.name}`);
</script>

<main>
  <h2>{title}</h2>
  <section class="lobby">
    <ul>
      {#each players as username, player (player)}
        <li class="seat" style:--player={colorOf(lobby?.playerColors[player])}>
          <h3 title={username}>{username}</h3>
          <p>{lobby?.numForce.includes(player) ? "Ready" : "Not ready"}</p>
        </li>
      {/each}
      {#each { length: Math.max(0, 2 - players.length) }, seat (seat)}
        <li class="seat">
          <h3>Empty</h3>
          <p>Waiting for a player</p>
        </li>
      {/each}
    </ul>
  </section>
  <p>To add a bot, run <code>shuai join &lt;weights&gt;{place}</code></p>
  <div class="actions">
    {#if !room.isSpectator}
      <button
        class={{ button: true, inverted: lobby?.isForcing }}
        type="button"
        disabled={players.length < 2 || isStarting}
        aria-pressed={lobby?.isForcing ?? false}
        onclick={() => room.forceStart(!lobby?.isForcing)}
      >
        Force Start {lobby?.numForce.length ?? 0} / {players.length}
      </button>
    {/if}
    <a class="button" href="/">Cancel</a>
  </div>
</main>

<style>
  main {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-3);
    align-content: center;
    justify-items: center;
    height: 100%;
    text-align: center;
  }

  section {
    width: var(--size-popup);
    max-width: var(--size-sheet-width);
  }

  ul {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-2);
  }

  .actions {
    display: flex;
    gap: var(--space-2);
  }
</style>
