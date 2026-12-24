<script lang="ts">
  import { neighbors } from "../board.ts";
  import Chat from "../components/Chat.svelte";
  import GameMap from "../components/Map.svelte";
  import Leaderboard from "../components/Leaderboard.svelte";
  import { COLORS, turnLabel } from "../names.ts";
  import { clear, move, select, toggleHalf, undo } from "../orders.ts";
  import { follow, navigate } from "../router.svelte.ts";
  import type { Game, Session } from "../session.svelte.ts";

  type Props = { session: Session; game: Game };
  let { session, game }: Props = $props();

  let map = $state<GameMap>();
  let chat = $state<Chat>();
  let asksToSurrender = $state(false);
  /** Whether the user closed the result to look at the map. */
  let watching = $state(false);

  const { start, teams } = $derived(game);
  const colors = $derived(start.playerColors.map((color) => COLORS[color] ?? "gray"));
  const home = $derived(game.board?.generals[start.playerIndex] ?? -1);
  const result = $derived.by(() => {
    if (game.won) return "You won!";
    if (!game.lost) return "Game Over";
    if ("surrender" in game.lost) return "You surrendered.";
    const { killer } = game.lost;
    if (killer === undefined) return "You were defeated.";
    return `You were defeated by ${start.usernames[killer]}.`;
  });
  const hasResult = $derived((game.over || game.lost) && !watching);

  $effect(() => {
    if (game.over) watching = false;
  });

  // Clicking or stepping onto the next tile queues a move.
  function step(tile: number) {
    const { board, orders } = game;
    if (!board) return;
    const next = move(orders, board, tile);
    const order = next.queue.at(-1);
    if (next === orders || !order) return;
    game.orders = next;
    session.emit("attack", order.start, order.end, order.half, order.index);
  }

  function pick(tile: number) {
    const { board, orders } = game;
    if (!board || !game.isPlaying) return;
    const { selected } = orders;
    if (selected === tile) game.orders = toggleHalf(orders);
    else if (selected !== undefined && neighbors(board, selected).includes(tile)) step(tile);
    else {
      const usable =
        board.terrain[tile] === start.playerIndex || orders.queue.some(({ end }) => end === tile);
      game.orders = select(orders, usable ? tile : undefined);
    }
  }

  function walk(columns: number, rows: number) {
    const { board, orders } = game;
    if (board && orders.selected !== undefined)
      step(orders.selected + columns + rows * board.width);
  }

  function selectHome(centered: boolean) {
    if (home < 0) return;
    game.orders = select(game.orders, home);
    if (centered) map?.centerOn(home);
  }

  // The site's default keys.
  const viewKeys: Record<string, () => void> = {
    Digit0: () => map?.zoom(1.2),
    Digit9: () => map?.zoom(1 / 1.2),
    KeyC: () => map?.fit(),
    Enter: () => chat?.focus(),
  };
  const playKeys: Record<string, () => void> = {
    KeyW: () => walk(0, -1),
    ArrowUp: () => walk(0, -1),
    KeyA: () => walk(-1, 0),
    ArrowLeft: () => walk(-1, 0),
    KeyS: () => walk(0, 1),
    ArrowDown: () => walk(0, 1),
    KeyD: () => walk(1, 0),
    ArrowRight: () => walk(1, 0),
    KeyZ: () => (game.orders = toggleHalf(game.orders)),
    Space: () => (game.orders = select(game.orders, undefined)),
    KeyG: () => selectHome(true),
    KeyH: () => selectHome(false),
    KeyE: () => {
      game.orders = undo(game.orders);
      session.emit("undo_move");
    },
    KeyQ: () => {
      game.orders = clear(game.orders);
      session.emit("clear_moves");
    },
    Escape: () => (asksToSurrender = !asksToSurrender),
  };

  function keydown(event: KeyboardEvent) {
    const typing = event.target instanceof HTMLInputElement;
    if (typing || event.ctrlKey || event.metaKey || event.altKey) return;
    const act = viewKeys[event.code] ?? (game.isPlaying ? playKeys[event.code] : undefined);
    if (!act) return;
    event.preventDefault();
    act();
  }
</script>

<svelte:window onkeydown={keydown} />

{#if game.board}
  <GameMap bind:this={map} board={game.board} {colors} orders={game.orders} onpick={pick} />
{/if}
<div class="turn-counter">{turnLabel(game.turn)}</div>
<Leaderboard scores={game.scores} usernames={start.usernames} {teams} />
<Chat
  bind:this={chat}
  messages={session.messages}
  onsend={(text) => session.emit("chat_message", start.chat_room, text)}
/>

{#if hasResult}
  <div class="popup" role="dialog" aria-label="Result">
    <h2>{result}</h2>
    {#if game.over}
      {#if start.game_type === "1v1"}
        <button
          class={["small", { inverted: game.rematch?.voted }]}
          disabled={!game.rematch}
          onclick={() => session.emit("rematch", !game.rematch?.voted)}
        >
          Rematch {game.rematch?.votes ?? 0}/2
        </button>
      {/if}
      <button class="small" onclick={() => session.playAgain()}>Play Again</button>
      <a href={`/replays/${start.replay_id}`} onclick={follow}>Watch Replay</a>
    {/if}
    <button class="small" onclick={() => (watching = true)}>
      {game.over ? "View Map" : "Spectate"}
    </button>
    <button class="small inverted" onclick={() => navigate("/")}>Exit</button>
  </div>
{:else if watching || start.playerIndex < 0}
  <button class="small exit" onclick={() => navigate("/")}>Exit</button>
{:else if asksToSurrender && game.isPlaying}
  <div class="popup" role="dialog" aria-label="Surrender">
    <h2>Surrender?</h2>
    <button class="small" onclick={() => (asksToSurrender = false)}>Cancel</button>
    <button class="small inverted" onclick={() => session.emit("surrender")}>Surrender</button>
  </div>
{/if}

<style>
  .exit {
    position: fixed;
    top: 0;
    left: 50%;
    z-index: 25;
    transform: translateX(-50%);
  }
</style>
