// ESLint reads imports without the component types that svelte-check generates.
declare module "*.svelte" {
  import type { Component } from "svelte";
  const View: Component;
  type View = ReturnType<typeof View>;
  export default View;
}
