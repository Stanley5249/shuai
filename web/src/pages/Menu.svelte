<script lang="ts">
  import { follow, navigate } from "../router.svelte.ts";
  import { username } from "../username.svelte.ts";

  const custom = () => navigate(`/games/${Math.random().toString(36).slice(2, 6)}`);
</script>

<main class="page">
  <h1>shuai</h1>
  <p>A local generals.io simulator, unaffiliated with generals.io.</p>
  <input
    aria-label="Username"
    placeholder="Anonymous"
    maxlength="18"
    spellcheck="false"
    bind:value={username.value}
  />
  <div>
    <button onclick={custom}>Custom Game</button>
    <button onclick={() => navigate("/1v1")}>1v1</button>
  </div>
  <a href="/replays" onclick={follow}>Replay List</a>
</main>

<style>
  h1 {
    font-size: 64px;
  }

  input {
    padding: 5px 30px;
    font-size: 24px;
    text-align: center;
  }
</style>
