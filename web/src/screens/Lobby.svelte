<script lang="ts">
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";
  import Icon from "../components/Icon.svelte";

  type Props = { room: Room; stage: Extract<Stage, { name: "connecting" | "lobby" }> };
  let { room, stage }: Props = $props();

  const lobby = $derived(stage.name === "lobby" ? stage.lobby : undefined);
  const isStarting = $derived(stage.name === "lobby" && stage.isStarting);
  const players = $derived(lobby?.usernames ?? []);
  const isAlone = $derived(players.length < 2);
  const status = $derived.by(() => {
    if (stage.name === "connecting") {
      return stage.isFailing ? "No answer from the server. Trying again..." : "Connecting...";
    }
    if (isStarting) return "Game Starting...";
    if (isAlone) return "Waiting for another player";
    if (room.isSpectator) return "Waiting for the players to start";
    return "The game starts when everyone is ready";
  });
  let copying = $state<"ready" | "copied" | "failed">("ready");
  let link: HTMLInputElement;

  async function copy() {
    try {
      await navigator.clipboard.writeText(invite);
      copying = "copied";
    } catch {
      // The browser only lends the clipboard to a secure page, which a local address may not be.
      link.select();
      copying = "failed";
    }
    setTimeout(() => (copying = "ready"), 2000);
  }
  const invite = $derived(new URL("/games/" + encodeURIComponent(room.name), location.origin).href);
</script>

<svelte:head>
  <title>{status} | shuai</title>
</svelte:head>

<div class="strip turn">
  <a href="/" title="Leave the room"><Icon name="exit" />Leave Room</a>
</div>
<main>
  <section class="room">
    <header>
      <h2>Room {room.name}</h2>
      <p role="status">{status}</p>
    </header>
    <div class="strip invite">
      <input
        bind:this={link}
        type="text"
        readonly
        value={invite}
        aria-label="Room link"
        onfocus={({ currentTarget }) => currentTarget.select()}
      />
      <button type="button" title="Copy the room link" onclick={copy}>
        <Icon name={copying === "copied" ? "check" : "copy"} />
        <span aria-live="polite">
          {copying === "copied" ? "Copied" : copying === "failed" ? "Ctrl+C" : "Invite"}
        </span>
      </button>
    </div>
    {#if lobby}
      <div class="seats">
        <table class="leaderboard" aria-label="Players">
          <tbody>
            {#each players as username, player (player)}
              {const hasVoted = $derived(lobby.numForce.includes(player))}
              <tr>
                <td class="name" title={username}>
                  <i class="swatch" style:--player={colorOf(lobby.playerColors[player])}></i>
                  {lobby.lobbyIndex === player && !room.isSpectator ? "You: " : ""}{username}
                </td>
                <td class={["vote", { voted: hasVoted }]}>{hasVoted ? "Ready" : "Not ready"}</td>
              </tr>
            {/each}
            {#if isAlone}
              <tr>
                <td class="open" colspan="2">
                  Add a bot:
                  <code>
                    shuai join &lt;weights&gt;{room.name === "shuai" ? "" : ` --room ${room.name}`}
                  </code>
                </td>
              </tr>
            {/if}
          </tbody>
        </table>
      </div>
    {/if}
    {#if !room.isSpectator}
      <button
        class={{ button: true, large: true, voted: lobby?.isForcing }}
        type="button"
        disabled={isAlone || isStarting}
        aria-pressed={lobby?.isForcing ?? false}
        onclick={() => room.forceStart(!lobby?.isForcing)}
      >
        Force Start {lobby?.numForce.length ?? 0} / {Math.max(players.length, 2)}
      </button>
    {/if}
  </section>
</main>

<style>
  .turn {
    position: absolute;
    top: 0;
    left: 0;
  }

  main {
    display: grid;
    align-content: safe center;
    justify-items: center;
    height: 100%;
    overflow: auto;
  }

  .room {
    display: grid;
    gap: var(--space-3);
    width: var(--size-room);
    text-align: center;
    padding: var(--space-room) 0;
  }

  .invite {
    display: grid;
    grid-template-columns: minmax(0, 1fr) var(--size-copy);
  }

  .seats {
    max-height: var(--size-seats);
    overflow: auto;
  }
</style>
