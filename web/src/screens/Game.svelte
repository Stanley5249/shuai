<script lang="ts">
  import { Room } from "../game/room.svelte.ts";
  import Lobby from "./Lobby.svelte";
  import Match from "./Match.svelte";

  let { name, isSpectator }: { name: string; isSpectator: boolean } = $props();

  // The page makes a new component for another room, so the props never change here.
  // svelte-ignore state_referenced_locally
  const room = new Room(name, isSpectator);
  $effect(() => () => room.close());
</script>

{#if "live" in room.stage}
  {#key room.stage.live}<Match {room} stage={room.stage} live={room.stage.live} />{/key}
{:else}
  <Lobby {room} stage={room.stage} />
{/if}
