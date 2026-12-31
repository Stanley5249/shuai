<script lang="ts">
  import type { Room, Stage } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";
  import Front from "../components/Front.svelte";
  import Icon from "../components/Icon.svelte";
  import Seat from "../components/Seat.svelte";

  type Props = { room: Room; stage: Extract<Stage, { name: "connecting" | "lobby" }> };
  let { room, stage }: Props = $props();

  const lobby = $derived(stage.name === "lobby" ? stage.lobby : undefined);
  const isStarting = $derived(stage.name === "lobby" && stage.isStarting);
  const players = $derived(lobby?.usernames ?? []);
  const ready = $derived(lobby?.numForce ?? []);
  const isAlone = $derived(players.length < 2);
  const isWatching = $derived(lobby?.lobbyIndex === null);
  const people = $derived(players.length - (lobby?.bots?.length ?? 0));
  const loading = $derived(lobby?.loading?.map((seat) => players[seat]).join(" and "));
  const status = $derived.by(() => {
    if (stage.name === "connecting") {
      return stage.isFailing ? "No answer from the server. Trying again..." : "Connecting...";
    }
    if (isStarting) return "Game Starting...";
    if (room.failure) return `${room.failure.bot} did not start`;
    if (loading) return `Loading ${loading}...`;
    if (isWatching && people > 0) return "Waiting for the players to start";
    // The seats and Force Start already show who is ready.
    return "";
  });
  let copying = $state<"ready" | "copied" | "failed">("ready");
  let link: HTMLInputElement;

  // Browsers leave out the usual port of the web.
  const port = location.port || "80";
  const quote = (name: string) =>
    /^[\w.-]+$/.test(name) ? name : `'${name.replaceAll("'", "'\\''")}'`;

  async function copy() {
    link.select();
    try {
      await navigator.clipboard.writeText(invite);
      copying = "copied";
    } catch {
      // The browser only lends the clipboard to a secure page, which a local address may not be.
      copying = "failed";
    }
    setTimeout(() => (copying = "ready"), 2000);
  }
  const address = $derived(`/games/${encodeURIComponent(room.name)}`);
  const command = $derived(
    // The settings of the command line may name another room, so this always says which one.
    `cargo shuai play custom --room=${quote(room.name)}` +
      (port === "8080" ? "" : ` --port ${port}`),
  );
  const invite = $derived(new URL(address, location.origin).href);
</script>

<svelte:head>
  <title>{status || "Room"} | shuai</title>
</svelte:head>

<main class="ground">
  <div class="strip exit">
    <a href="/" aria-label="Exit" title="Leave the room"><Icon name="exit" /></a>
  </div>
  <Front>
    {#snippet line()}
      {#if copying === "copied"}
        Link copied
      {:else if copying === "failed"}
        Press Ctrl+C to copy the link
      {:else if lobby && isAlone && !lobby.offers && !status}
        Invite a player, or run
        <code>{command}</code>
      {:else}
        <span title={room.failure?.reason}>{status}</span>
      {/if}
    {/snippet}

    <div class="field">
      <input
        bind:this={link}
        type="text"
        readonly
        value={invite}
        aria-label="Room link"
        onfocus={({ currentTarget }) => currentTarget.select()}
      />
      <button
        type="button"
        aria-label="Copy the room link"
        title="Copy the room link"
        onclick={copy}
      >
        <Icon name={copying === "copied" ? "check" : "copy"} />
      </button>
    </div>
    <button
      class={{ button: true, large: true, voted: lobby?.isForcing }}
      type="button"
      disabled={isAlone || isStarting || (isWatching && people > 0)}
      aria-pressed={lobby?.isForcing ?? false}
      onclick={() => room.forceStart(!lobby?.isForcing)}
    >
      {people > 1 ? `Force Start ${ready.length} / ${players.length}` : "Start"}
    </button>

    {#snippet below()}
      {#if lobby}
        <div class="seats">
          {#each [0, 1] as seat (seat)}<Seat {room} {lobby} {seat} />{/each}
        </div>
      {/if}
      <ul class="roster" aria-label="More players">
        {#each players.slice(2) as username, index (index)}
          {const player = $derived(index + 2)}
          {const isReady = $derived(ready.includes(player))}
          {const isYou = $derived(lobby?.lobbyIndex === player)}
          {const about = $derived(
            `${username}${isYou ? ", you" : ""}, ${isReady ? "ready" : "not ready"}`,
          )}
          <li
            class={{ you: isYou, ready: isReady }}
            style:--player={colorOf(lobby?.playerColors[player])}
          >
            <span role="img" title={about} aria-label={about}>
              <i class="swatch">
                {#if isReady}<Icon name="check" />{/if}
              </i>
              {isYou ? "You: " : ""}{username}
            </span>
          </li>
        {/each}
      </ul>
    {/snippet}
  </Front>
</main>

<style>
  .exit {
    position: absolute;
    top: 0;
    left: 0;
  }

  .seats {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-2);
    width: var(--size-column);
    margin-top: var(--space-3);
  }

  /* Under the seats, so that a player who joins moves no control. */
  .roster {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: var(--space-1) var(--space-3);
    width: var(--size-roster);
    margin-top: var(--space-3);
  }

  .roster span {
    display: flex;
    gap: var(--space-small);
    align-items: center;
    height: var(--size-cap);
  }
</style>
