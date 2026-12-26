<script lang="ts">
  import { bots as loadedBots } from "../lab.svelte.ts";
  import { botOf, HUMAN, MAX_PLAYERS, newPlayer, readPlayers, SHUAI } from "../start.ts";
  import { colorOf } from "../theme.ts";
  import Tabs from "./Tabs.svelte";

  type Props = {
    currentMap: string | undefined;
    error: string | undefined;
    onopen: (file: File) => void;
    onclose: () => void;
  };
  let { currentMap, error, onopen, onclose }: Props = $props();

  const bots = loadedBots.catch(() => [] as string[]);
  const SOURCES = ["Random Map", "Map Text", "Replay"] as const;
  const COUNTS = Array.from({ length: MAX_PLAYERS - 1 }, (_, index) => index + 2);

  const address = new URLSearchParams(location.search);
  const given = readPlayers(address);
  let source = $state<(typeof SOURCES)[number]>(
    address.get("map") ? "Map Text" : address.get("replay") ? "Replay" : "Random Map",
  );
  /** Every player there can be, so that changing the count forgets no choice. */
  let players = $state(
    Array.from({ length: MAX_PLAYERS }, (_, index) => given[index] ?? newPlayer(index, SHUAI)),
  );
  let chosenCount = $state(given.length);
  let map = $state(address.get("map") ?? "");
  /** A map in text form names its generals by letter, so it tells how many play. */
  const count = $derived(
    source === "Map Text" ? new Set(map.match(/\b[A-P]\b/g)).size : chosenCount,
  );

  // If no network weights are loaded, fall back to human seats so the form stays valid.
  void bots.then((names) => {
    if (names.includes(SHUAI)) return;
    for (const player of players) {
      if (player.bot === SHUAI) player.bot = null;
    }
  });

  /** Writes dates as 2026-01-31 12:00:00, which sorts and reads the same for everyone. */
  const LOCALE = "sv-SE";
  type Saved = { id: string; saved: number };
  let replays = $state.raw<Promise<Saved[] | null>>(Promise.resolve([]));

  let dialog: HTMLDialogElement;
  let fileInput = $state<HTMLInputElement>();

  function optionLabel(choice: string): string {
    if (choice === HUMAN) return "Human";
    if (choice === SHUAI) return "Shuai";
    return choice;
  }

  export function show() {
    if (dialog.open) return;
    replays = fetch("/replays")
      .then((response) => response.json() as Promise<Saved[]>)
      .catch(() => null);
    dialog.showModal();
    // Otherwise the first button takes the focus and looks chosen.
    dialog.focus();
  }

  export function close() {
    dialog.close();
  }
</script>

<dialog bind:this={dialog} {onclose} class="sheet" tabindex="-1" aria-labelledby="setup">
  <h2 id="setup">New Game</h2>
  <!-- The address of the page is the game, so this form is a link to another one. -->
  <form id="game">
    <Tabs
      label="Start from"
      options={SOURCES}
      selected={source}
      onselect={(option) => (source = option)}
    />
    {#if error}<p class="error" role="alert">{error}</p>{/if}
    {#if source === "Replay"}
      <section>
        <h3><label for="replay">Replay ID:</label></h3>
        <input
          id="replay"
          class="field"
          name="replay"
          required
          placeholder="Local or generals.io"
          value={address.get("replay")}
        />
      </section>
      <section>
        <h3>Replay file (.gior or self-play .json):</h3>
        <!-- The browser's own file button is in the language of the browser. -->
        <button type="button" onclick={() => fileInput?.click()}>Choose File</button>
        <input
          bind:this={fileInput}
          type="file"
          hidden
          accept=".gior,.json"
          onchange={({ currentTarget }) => {
            const file = currentTarget.files?.[0];
            // Otherwise choosing the same file again does nothing.
            currentTarget.value = "";
            if (file) onopen(file);
          }}
        />
      </section>
      <section>
        <h3>Latest local games:</h3>
        {#await replays then list}
          <div class="replays">
            {#each list ?? [] as { id, saved } (id)}
              <a href={`?replay=${id}`}>{id}</a>
              <time>{new Date(saved).toLocaleString(LOCALE)}</time>
            {:else}
              {#if list === null}
                <p>Could not load local games. Check that <code>just serve</code> is running.</p>
              {:else}
                <p>Saved arena and local server games appear here.</p>
              {/if}
            {/each}
          </div>
        {/await}
      </section>
    {:else}
      {#if source === "Random Map"}
        <section>
          <h3><label for="seed">Seed:</label></h3>
          <input id="seed" class="field" name="seed" type="number" min="0" placeholder="Random" />
        </section>
      {:else}
        <section>
          <h3><label for="map">Map:</label></h3>
          <textarea
            id="map"
            class="field"
            name="map"
            rows="10"
            wrap="off"
            required
            spellcheck="false"
            aria-describedby="words"
            bind:value={map}
          ></textarea>
          <p id="words">
            <code>.</code> empty, <code>#</code> mountain, <code>40</code> city,
            <code>n40</code> neutral army, <code>A</code> to <code>P</code> generals
          </p>
          {#if currentMap}
            <button type="button" onclick={() => (map = currentMap)}>Use Current Map</button>
          {/if}
        </section>
      {/if}
      <section>
        <h3>Players:</h3>
        {#if source === "Random Map"}
          <Tabs
            label="Number of players"
            options={COUNTS}
            selected={count}
            onselect={(option) => (chosenCount = option)}
          />
        {/if}
        {#if count > 0}
          <table>
            <thead>
              <tr>
                <th>Player</th>
                <th>Role</th>
                <th>Team</th>
              </tr>
            </thead>
            <tbody>
              {#each players.slice(0, count) as player, index (index)}
                <tr>
                  <td class="player" style:--player={colorOf(index)}>
                    {player.name}
                  </td>
                  <td>
                    <select
                      name="player"
                      aria-label={`Role for player ${index + 1}`}
                      bind:value={
                        () => player.bot ?? HUMAN, (choice) => (player.bot = botOf(choice))
                      }
                    >
                      <option value={HUMAN}>{optionLabel(HUMAN)}</option>
                      {#await bots then names}
                        {#each names as name (name)}
                          <option value={name}>{optionLabel(name)}</option>
                        {/each}
                      {/await}
                    </select>
                  </td>
                  <td>
                    <select
                      name="team"
                      aria-label={`Team of player ${index + 1}`}
                      bind:value={player.team}
                    >
                      {#each { length: MAX_PLAYERS }, team}
                        <option value={team + 1}>{team + 1}</option>
                      {/each}
                    </select>
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>
    {/if}
  </form>

  <footer>
    {#if currentMap}<button type="button" onclick={close}>Cancel</button>{/if}
    <button form="game" class="inverted">{source === "Replay" ? "Open" : "Start"}</button>
  </footer>
</dialog>

<style>
  dialog[open] {
    display: grid;
    grid-template: auto minmax(0, 1fr) auto / minmax(0, 1fr);
  }

  form {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-3);
    align-content: start;
    justify-items: center;
    overflow-y: auto;
  }

  section {
    display: grid;
    gap: var(--space-2);
    justify-items: center;
    width: 100%;
  }

  .error {
    width: 100%;
  }

  input {
    width: var(--size-field);
  }

  textarea {
    width: 100%;
  }

  .replays {
    display: grid;
    grid-template-columns: auto auto;
    gap: var(--space-1) var(--space-3);
  }

  footer {
    display: flex;
    gap: var(--space-2);
    justify-content: center;
  }
</style>
