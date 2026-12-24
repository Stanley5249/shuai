<script lang="ts">
  import Setup from "./components/Setup.svelte";
  import { Lab } from "./lab.svelte.ts";
  import LabPage from "./Lab.svelte";

  let lab = $state.raw<Lab>();
  let error = $state<string>();
  let setup = $state<Setup>();

  async function show(loading: Promise<Lab>) {
    try {
      lab = await loading;
      error = undefined;
      setup?.close();
    } catch (reason) {
      error = reason instanceof Error ? reason.message : String(reason);
      // The form is where the user corrects a game that cannot start.
      setup?.show();
    }
  }

  async function openFile(file: File) {
    await show(Lab.open(await file.bytes()));
  }

  function startOver() {
    error = undefined;
    setup?.show();
  }

  void show(Lab.load(location.search));
</script>

{#if lab}
  {#key lab}<LabPage {lab} onsetup={startOver} />{/key}
{/if}
<Setup bind:this={setup} currentMap={lab?.start.map} {error} onopen={openFile} />
