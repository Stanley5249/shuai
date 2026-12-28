<script lang="ts">
  import { loadReplay } from "./replays.ts";
  import { router } from "./route.svelte.ts";
  import Game from "./screens/Game.svelte";
  import Home from "./screens/Home.svelte";
  import Message from "./screens/Message.svelte";
  import Replay from "./screens/Replay.svelte";

  const route = $derived(router.route);
  const reasonOf = (reason: unknown) => (reason instanceof Error ? reason.message : String(reason));
</script>

{#if route.name === "home"}
  <Home showsReplays={route.showsReplays} />
{:else if route.name === "game"}
  {#key route}<Game name={route.room} isSpectator={route.isSpectator} />{/key}
{:else}
  {#await loadReplay(route.id)}
    <Message text="Loading..." />
  {:then replay}
    {#key replay}<Replay {replay} />{/key}
  {:catch reason}
    <Message text={reasonOf(reason)} />
  {/await}
{/if}
