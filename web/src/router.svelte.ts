/** The current page. Its paths are the ones the real site uses. */
export const page = $state({ path: location.pathname });

window.addEventListener("popstate", () => (page.path = location.pathname));

export function navigate(path: string) {
  history.pushState(null, "", path);
  page.path = path;
}

/** Follows a link to this site without loading the page again. */
export function follow(event: MouseEvent & { currentTarget: HTMLAnchorElement }) {
  if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  navigate(event.currentTarget.pathname);
}
