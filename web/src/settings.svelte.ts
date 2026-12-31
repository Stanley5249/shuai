/** Reads and keeps a text of this browser, tolerating unavailable storage. */
function stored(key: string, fallback: () => string): string {
  try {
    const text = localStorage.getItem(key) ?? fallback();
    localStorage.setItem(key, text);
    return text;
  } catch {
    return fallback();
  }
}

function writeStorage(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private browsing or quota errors should not break in-memory settings.
  }
}

/** What the browser remembers between visits. */
class Settings {
  /** Names this browser to the local server, which has no accounts. */
  readonly userId = stored("userId", () =>
    Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16)).join(""),
  );
  #username = $state(stored("username", () => ""));
  #showsThoughts = $state(stored("showsThoughts", () => "false") === "true");

  /** The layers of the bots' thoughts that the user turned off, in every game and replay. */
  #hiddenLayers = $state.raw(stored("hiddenLayers", () => "").split(","));

  get username() {
    return this.#username;
  }
  set username(name: string) {
    this.#username = name;
    writeStorage("username", name.trim());
  }

  get showsThoughts() {
    return this.#showsThoughts;
  }
  set showsThoughts(shows: boolean) {
    this.#showsThoughts = shows;
    writeStorage("showsThoughts", String(shows));
  }

  get hiddenLayers(): readonly string[] {
    return this.#hiddenLayers;
  }
  toggleLayer(name: string) {
    const others = this.#hiddenLayers.filter((each) => each !== name);
    this.#hiddenLayers =
      others.length < this.#hiddenLayers.length ? others : [...this.#hiddenLayers, name];
    writeStorage("hiddenLayers", this.#hiddenLayers.join(","));
  }
}

export const settings = new Settings();
