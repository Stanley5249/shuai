<script lang="ts">
  import Front from "../components/Front.svelte";

  let { text }: { text: string } = $props();
</script>

<main class="ground">
  <Front>
    {#snippet line()}{text}{/snippet}
    <a class="button" href="/replays">Back to Replays</a>
  </Front>
</main>
