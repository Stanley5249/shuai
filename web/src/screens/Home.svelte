<script lang="ts">
  import Controls from "../components/Controls.svelte";
  import Front from "../components/Front.svelte";
  import Replays from "../components/Replays.svelte";
  import SideButton from "../components/SideButton.svelte";
  import { router } from "../route.svelte.ts";
  import { settings } from "../settings.svelte.ts";

  let { showsReplays }: { showsReplays: boolean } = $props();
  let showsControls = $state(false);

  function play(event: SubmitEvent) {
    event.preventDefault();
    router.go("/games/shuai");
  }
</script>

<main class="ground">
  <nav>
    <SideButton label="Replays" icon="film" href="/replays" />
    <SideButton label="Controls" icon="keys" onclick={() => (showsControls = true)} />
  </nav>
  <Front>
    {#snippet line()}Protect your general. Capture enemy bots.{/snippet}
    <form class="menu" onsubmit={play}>
      <input
        class="large"
        type="text"
        aria-label="Username"
        placeholder="Anonymous"
        maxlength="18"
        autocomplete="off"
        spellcheck="false"
        bind:value={settings.username}
      />
      <button class="button large">PLAY</button>
      <a class="button quiet" href="/games/shuai?watch">Watch Bots</a>
    </form>
  </Front>
</main>

{#if showsReplays}<Replays />{/if}
{#if showsControls}<Controls onclose={() => (showsControls = false)} />{/if}

<style>
  nav {
    position: absolute;
    top: var(--space-1);
    right: var(--space-2);
    display: grid;
    gap: var(--space-2);
  }

  form {
    display: grid;
    gap: var(--space-2);
  }

  @media (width < 700px) {
    nav {
      position: static;
      grid-auto-flow: column;
      justify-self: end;
      margin: var(--space-2);
    }
  }
</style>
