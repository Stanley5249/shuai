import js from "@eslint/js";
import svelte from "eslint-plugin-svelte";
import { defineConfig, globalIgnores } from "eslint/config";
import tseslint from "typescript-eslint";
import svelteConfig from "./svelte.config.js";

export default defineConfig(
  globalIgnores(["dist/**", ".svelte-check/**"]),
  { linterOptions: { reportUnusedDisableDirectives: "error" } },
  js.configs.recommended,
  tseslint.configs.strictTypeChecked,
  tseslint.configs.stylisticTypeChecked,
  svelte.configs.recommended,
  { files: ["**/*.js"], extends: [tseslint.configs.disableTypeChecked] },
  {
    files: ["**/*.ts", "**/*.svelte"],
    languageOptions: {
      parserOptions: { projectService: true, extraFileExtensions: [".svelte"] },
    },
    rules: {
      // TypeScript already resolves every name against the configured libs.
      "no-undef": "off",
      "@typescript-eslint/consistent-type-definitions": ["error", "type"],
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
      "@typescript-eslint/no-confusing-void-expression": ["error", { ignoreArrowShorthand: true }],
    },
  },
  {
    // Stylelint checks the style sheets. This covers styles in markup and on the canvas.
    files: ["src/**/*.ts", "src/**/*.svelte"],
    ignores: ["src/game/theme.ts"],
    rules: {
      "no-restricted-syntax": [
        "error",
        {
          selector:
            "SvelteStyleDirective[key.name.name!='--player'], SvelteAttribute[key.name='style']",
          message: "Style a part in parts.css instead.",
        },
        {
          selector:
            "Literal[value=/^(#[0-9a-f]{3,8}|(rgb|hsl|hwb|lab|lch|oklab|oklch|color)a?\\(.*)$/i]",
          message: "Take the color from game/theme.ts.",
        },
        {
          selector:
            "AssignmentExpression[left.property.name=/^(fill|stroke)Style$/] > Literal.right",
          message: "Take the color from game/theme.ts.",
        },
      ],
    },
  },
  {
    files: ["**/*.svelte", "**/*.svelte.ts"],
    languageOptions: { parserOptions: { parser: tseslint.parser, svelteConfig } },
    rules: {
      "@typescript-eslint/no-confusing-void-expression": "off",
      // Imported components have no types here. svelte-check knows them.
      "@typescript-eslint/no-unsafe-argument": "off",
      "@typescript-eslint/no-unsafe-assignment": "off",
      "@typescript-eslint/no-unsafe-call": "off",
      "@typescript-eslint/no-unsafe-return": "off",
    },
  },
  {
    // Tests index small literal arrays, where a wrong index fails the test anyway.
    files: ["**/*.test.ts"],
    rules: { "@typescript-eslint/no-non-null-assertion": "off" },
  },
);
