<script lang="ts" module>
  /** Strokes on a tile of 24 units. The playback symbols are also filled. */
  const ICONS = {
    back: "M18 6L9 12L18 18ZM6 6V18",
    next: "M6 6L15 12L6 18ZM18 6V18",
    play: "M7 5L19 12L7 19Z",
    pause: "M7 6H9V18H7ZM15 6H17V18H15Z",
    restart: "M5 13a7 7 0 1 0 2.5-5.9M5 4V8.5H9.5",
    options: "M4 7H12M18 7H20M4 17H6M12 17H20M15 4.5V9.5M9 14.5V19.5",
    exit: "M13 4H5V20H13M10 12H21M17 8L21 12L17 16",
    flag: "M6 21V4H19L15.5 8.5L19 13H6",
    copy: "M9 9H20V20H9ZM5 15H4V4H15V5",
    check: "M5 13L10 18L19 7",
    close: "M6 6L18 18M18 6L6 18",
    eye: "M2 12Q12 1 22 12Q12 23 2 12ZM12 9.5a2.5 2.5 0 1 0 .01 0",
    film: "M4 4H20V20H4ZM4 8H20M4 16H20M8 4V8M12 4V8M16 4V8M8 16V20M12 16V20M16 16V20",
    keys: "M2 6H22V18H2ZM6 10H6.1M10 10H10.1M14 10H14.1M18 10H18.1M7 14H17",
  };
  export type IconName = keyof typeof ICONS;
  const FILLED = new Set<IconName>(["back", "next", "play", "pause"]);
</script>

<script lang="ts">
  let { name }: { name: IconName } = $props();
</script>

<svg
  class="icon"
  viewBox="0 0 24 24"
  fill={FILLED.has(name) ? "currentColor" : "none"}
  stroke="currentColor"
  stroke-width="2"
  aria-hidden="true"
>
  <path d={ICONS[name]} stroke-linecap="round" stroke-linejoin="round" />
</svg>
