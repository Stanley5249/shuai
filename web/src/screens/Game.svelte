<script lang="ts">
  import { Room } from "../game/room.svelte.ts";
  import Lobby from "./Lobby.svelte";
  import Match from "./Match.svelte";
  import Starting from "./Starting.svelte";

  let { name, isSpectator }: { name: string; isSpectator: boolean } = $props();

  // The page makes a new component for another room, so the props never change here.
  // svelte-ignore state_referenced_locally
  const room = new Room(name, isSpectator);
  $effect(() => () => room.close());
</script>

{#if "live" in room.stage && room.stage.live.frame}
  {#key room.stage.live}
    <Match {room} stage={room.stage} live={room.stage.live} frame={room.stage.live.frame} />
  {/key}
{:else if "live" in room.stage}
  {const { start, player } = $derived(room.stage.live)}
  <Starting usernames={start.usernames} colors={start.playerColors} {player} />
{:else if room.stage.name === "starting"}
  {const lobby = $derived(room.stage.lobby)}
  <Starting
    usernames={lobby?.usernames ?? []}
    colors={lobby?.playerColors ?? []}
    player={lobby?.lobbyIndex ?? undefined}
  />
{:else}
  <Lobby {room} stage={room.stage} />
{/if}
