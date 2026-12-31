<script lang="ts">
  import type { Room } from "../game/room.svelte.ts";
  import type { Lobby } from "../game/room.svelte.ts";
  import { colorOf } from "../game/theme.ts";
  import Icon from "./Icon.svelte";

  type Props = { room: Room; lobby: Lobby; seat: number };
  let { room, lobby, seat }: Props = $props();

  const username = $derived(lobby.usernames[seat]);
  const isYou = $derived(lobby.lobbyIndex === seat);
  const isBot = $derived(lobby.bots?.includes(seat) ?? false);
  const isReady = $derived(lobby.numForce.includes(seat));
  const isGuest = $derived(username !== undefined && !isYou && !isBot);
  /** The value of the choice: a bot by its place on the list, because it may have any name. */
  const choice = $derived(
    isYou ? "you" : username === undefined ? "open" : String(lobby.offers?.indexOf(username)),
  );
  const about = $derived(
    username === undefined
      ? "Open"
      : `${username}${isYou ? ", you" : ""}, ${isReady ? "ready" : "not ready"}`,
  );

  function choose({ value }: HTMLSelectElement) {
    if (value === "you") room.takeSeat(seat);
    else room.giveSeat(seat, value === "open" ? undefined : lobby.offers?.[Number(value)]);
  }
</script>

<div
  class={{ seat: true, ready: isReady, open: username === undefined }}
  style:--player={colorOf(lobby.playerColors[seat] ?? seat)}
  title={about}
>
  <i class="swatch" role="img" aria-label={about}>
    {#if isReady}<Icon name="check" />{/if}
  </i>
  {#if isGuest}
    <span>{username}</span>
  {:else}
    <select
      aria-label={`Seat ${seat + 1}`}
      value={choice}
      onchange={({ currentTarget }) => choose(currentTarget)}
    >
      <option value="you">You</option>
      <option value="open">Open</option>
      {#each lobby.offers ?? [] as bot, index (bot)}
        <option value={String(index)}>{bot}</option>
      {/each}
    </select>
  {/if}
</div>
