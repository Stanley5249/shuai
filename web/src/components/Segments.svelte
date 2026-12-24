<script lang="ts" generics="Option extends string | number">
  type Props = {
    label: string;
    options: readonly Option[];
    selected: Option;
    onselect: (option: Option) => void;
    /** What follows each option, such as the unit of a number. */
    suffix?: string;
  };
  let { label, options, selected, onselect, suffix = "" }: Props = $props();
</script>

<div class="segments" role="group" aria-label={label}>
  {#each options as option (option)}
    <button
      type="button"
      class={{ inverted: option === selected }}
      aria-pressed={option === selected}
      onclick={() => onselect(option)}
    >
      {option}{suffix}
    </button>
  {/each}
</div>
