<script lang="ts">
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";
  import Icon from "../components/Icon.svelte";

  type Props = { room: Room; stage: Extract<Stage, { name: "connecting" | "lobby" }> };
  let { room, stage }: Props = $props();

  const lobby = $derived(stage.name === "lobby" ? stage.lobby : undefined);
  const isStarting = $derived(stage.name === "lobby" && stage.isStarting);
  const players = $derived(lobby?.usernames ?? []);
  const ready = $derived(lobby?.numForce ?? []);
  const isAlone = $derived(players.length < 2);
  const status = $derived.by(() => {
    if (stage.name === "connecting") {
      return stage.isFailing ? "No answer from the server. Trying again..." : "Connecting...";
    }
    if (isStarting) return "Game Starting...";
    if (room.isSpectator) return "Waiting for the players to start";
    // The roster and Force Start already show who is ready.
    return "";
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
  const vote = () => room.forceStart(!lobby?.isForcing);
  const invite = $derived(new URL("/games/" + encodeURIComponent(room.name), location.origin).href);
</script>

<svelte:head>
  <title>{status || `${ready.length} / ${Math.max(players.length, 2)} ready`} | shuai</title>
</svelte:head>

<div class="strip turn">
  <a href="/" title="Leave the room"><Icon name="exit" />Leave Room</a>
</div>
<main>
  <section class="room" aria-label={`Room ${room.name}`}>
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
    <ul class="roster" aria-label="Players">
      {#each players as username, player (player)}
        {const isReady = $derived(ready.includes(player))}
        {const isYou = $derived(lobby?.lobbyIndex === player && !room.isSpectator)}
        {const about = $derived(
          `${username}${isYou ? ", you" : ""}, ${isReady ? "ready" : "not ready"}`,
        )}
        <li style:--player={colorOf(lobby?.playerColors[player])}>
          {#if isYou}
            <button
              type="button"
              class="seat you"
              title={about}
              aria-label={about}
              aria-pressed={isReady}
              disabled={isAlone || isStarting}
              onclick={vote}
            >
              {@render seat(username, isReady)}
            </button>
          {:else}
            <span class="seat" role="img" title={about} aria-label={about}>
              {@render seat(username, isReady)}
            </span>
          {/if}
        </li>
      {/each}
    </ul>
    {#if !room.isSpectator}
      <button
        class={{ button: true, large: true, voted: lobby?.isForcing }}
        type="button"
        disabled={isAlone || isStarting}
        aria-pressed={lobby?.isForcing ?? false}
        onclick={vote}
      >
        Force Start {ready.length} / {Math.max(players.length, 2)}
      </button>
    {/if}
    <p role="status">
      {#if lobby && isAlone && !status}
        Invite a player, or run
        <code>shuai join &lt;weights&gt;{room.name === "shuai" ? "" : ` --room ${room.name}`}</code>
      {:else}
        {status}
      {/if}
    </p>
  </section>
</main>

{#snippet seat(username: string, isReady: boolean)}
  <!-- A box in the color of the player, checked when the player is ready. -->
  <span class={["check", { ready: isReady }]}>
    {#if isReady}<Icon name="check" />{/if}
  </span>
  <span class="name">{username}</span>
{/snippet}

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
    grid-template-columns: var(--size-room);
    justify-content: center;
    justify-items: center;
    gap: var(--space-3);
    width: var(--size-lobby);
    text-align: center;
    padding: var(--space-room) 0;
  }

  .button {
    width: 100%;
  }

  /* Wider than its column, so that a full room needs few rows. */
  .roster {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: var(--space-2);
    width: var(--size-lobby);
  }

  .invite {
    display: grid;
    grid-template-columns: minmax(0, 1fr) var(--size-copy);
  }
</style>
