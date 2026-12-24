/** The tokens of one kind, any number of them, and the few words that need no token. */
const only = (tokens, words = "") =>
  new RegExp(`^(?:(?:var\\(--(?:${tokens})\\)|0${words})(?:\\s+|$))+$`);

const COLORS = "ground|paper|sheet|bar|ink|line-color|accent|accent-hover|alert|shade|player";
const SPACES = "space-\\w+";

/** Keeps the look in theme.css and parts.css. docs/design.md says how to change it. */
/** @type {import("stylelint").Config} */
export default {
  reportNeedlessDisables: true,
  reportDescriptionlessDisables: true,
  referenceFiles: ["src/theme.css"],
  rules: {
    "no-unknown-custom-properties": true,
    "property-no-unknown": true,
    "declaration-no-important": true,
    "color-no-hex": true,
    "color-named": "never",
    "declaration-property-unit-allowed-list": { "/./": ["%", "fr"] },
    "function-allowed-list": ["var", "repeat", "minmax"],
    "media-feature-name-allowed-list": ["width"],
    "media-feature-name-value-allowed-list": { width: ["900px"] },
    "declaration-property-value-allowed-list": {
      "/^--/": [],
      "/^(margin|padding|inset|top|right|bottom|left)/": [only(SPACES, "|auto")],
      "/gap$/": [only(SPACES)],
      "/(^|-)(width|height)$/": [only(`${SPACES}|size-[\\w-]+`, "|auto|100%")],
      "/color$|^background|^fill$|^stroke$/": [only(COLORS, "|inherit|transparent")],
      "/^border(-(top|right|bottom|left))?$/": [
        "0",
        /^var\(--line-thin\) solid var\(--line-color\)$/,
      ],
      "/radius$/": ["0"],
      "/^transition/": ["var(--motion)"],
      "/^animation/": [],
      "/^outline$/": ["0", /^var\(--line\) solid var\(--accent\)$/],
      "/^(outline-offset|border-spacing)$/": [only("line|line-inset")],
      "/shadow$/": ["none", /^var\(--shadow(-[a-z-]+)?\)$/],
      "/^(filter|backdrop-filter|zoom|transform|scale|translate|letter-spacing|word-spacing)$/": [],
      font: ["inherit"],
      "font-family": [only("font|font-code", "|inherit")],
      "font-size": [only("text|text-small|text-button|text-title", "|inherit")],
      "font-weight": ["normal", "bold"],
      "line-height": [],
      opacity: [only("faded")],
    },
  },
  overrides: [
    {
      files: ["src/theme.css"],
      rules: {
        "color-no-hex": null,
        "color-named": null,
        "declaration-property-unit-allowed-list": null,
        "function-allowed-list": null,
        "declaration-property-value-allowed-list": null,
      },
    },
    {
      files: ["src/**/*.svelte"],
      customSyntax: "postcss-html",
      rules: {
        // Components arrange the parts, so their look cannot differ between screens.
        "property-allowed-list": [
          "display",
          "gap",
          "order",
          "touch-action",
          "/^(grid|flex|align|justify|place|margin|overflow)(-|$)/",
          "/^((min|max)-)?(width|height)$/",
        ],
      },
    },
  ],
};
