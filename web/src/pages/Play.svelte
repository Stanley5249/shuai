<script lang="ts">
  import { onDestroy } from "svelte";
  import { navigate } from "../router.svelte.ts";
  import { Session } from "../session.svelte.ts";
  import { username } from "../username.svelte.ts";
  import Game from "./Game.svelte";
  import Lobby from "./Lobby.svelte";

  let { room }: { room?: string } = $props();
  // App makes a new page for each room.
  // svelte-ignore state_referenced_locally
  const session = new Session(room, username.value.trim());
  onDestroy(() => session.close());
</script>

{#if session.phase.name === "game"}
  <Game {session} game={session.phase.game} />
{:else if session.phase.name === "lobby"}
  <Lobby {session} lobby={session.phase.lobby} />
{:else}
  <main class="page">
    {#if session.phase.name === "starting"}
      <h1>Game Starting...</h1>
    {:else}
      <h1>{session.phase.name === "waiting" ? "Waiting for an opponent..." : "Connecting..."}</h1>
      <button onclick={() => navigate("/")}>Cancel</button>
    {/if}
  </main>
{/if}

{#if session.error}
  <div class="popup" role="alert">
    <p>{session.error}</p>
    <button class="small" onclick={() => (session.error = undefined)}>OK</button>
  </div>
{/if}
