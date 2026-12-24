<script lang="ts">
  import Menu from "./pages/Menu.svelte";
  import Play from "./pages/Play.svelte";
  import Replay from "./pages/Replay.svelte";
  import Replays from "./pages/Replays.svelte";
  import { page } from "./router.svelte.ts";

  const [section = "", id] = $derived(page.path.split("/").slice(1).map(decodeURIComponent));
</script>

{#key page.path}
  {#if section === "games" && id}
    <Play room={id} />
  {:else if section === "1v1"}
    <Play />
  {:else if section === "replays" && id}
    <Replay {id} />
  {:else if section === "replays"}
    <Replays />
  {:else}
    <Menu />
  {/if}
{/key}
