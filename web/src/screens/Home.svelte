<script lang="ts">
  import Controls from "../components/Controls.svelte";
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

<main>
  <nav>
    <SideButton label="Replays" icon="play" href="/replays" />
    <SideButton label="Controls" icon="keys" onclick={() => (showsControls = true)} />
  </nav>
  <div class="menu">
    <h1>shuai</h1>
    <p>Protect your general. Capture enemy bots.</p>
    <form onsubmit={play}>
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
      <div class="choices">
        <button class="button large">PLAY</button>
        <a class="button" href="/games/shuai?watch">Watch Bots</a>
      </div>
    </form>
  </div>
</main>

{#if showsReplays}<Replays />{/if}
{#if showsControls}<Controls onclose={() => (showsControls = false)} />{/if}

<style>
  /* Somewhat above the middle, as on the site. */
  main {
    display: grid;
    grid-template-rows: var(--space-above) auto 1fr;
    overflow: auto;
    justify-items: center;
    height: 100%;
    text-align: center;
  }

  .menu {
    grid-row: 2;
  }

  nav {
    position: absolute;
    top: var(--space-1);
    right: var(--space-2);
    display: grid;
    gap: var(--space-2);
  }

  .choices {
    display: grid;
    gap: var(--space-2);
  }

  form {
    display: grid;
    gap: var(--space-2);
    justify-items: center;
    margin-top: var(--space-menu);
  }

  input {
    width: var(--size-column);
    margin-bottom: var(--space-1);
  }
  @media (width < 700px) {
    nav {
      position: static;
      grid-auto-flow: column;
      justify-self: end;
      margin: var(--space-2);
    }

    .menu {
      align-self: start;
      padding-bottom: var(--space-4);
    }
  }
</style>
