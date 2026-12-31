<script lang="ts">
  let { text }: { text: string } = $props();
</script>

<main>
  <h2 role="status">{text}</h2>
  <a class="button" href="/replays">Back to Replays</a>
</main>

<style>
  main {
    display: grid;
    gap: var(--space-3);
    align-content: center;
    justify-items: center;
    height: 100%;
    margin: 0 var(--space-3);
    text-align: center;
  }
</style>
