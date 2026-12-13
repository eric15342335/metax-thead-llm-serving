import { existsSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import starlight from "@astrojs/starlight";
import { defineConfig, fontProviders } from "astro/config";
import { syncDocs } from "./src/integrations/sync-docs.ts";

const results = fileURLToPath(new URL("../results/", import.meta.url));
const runs = readdirSync(results).filter((name) => existsSync(`${results}${name}/run.yaml`)).length;

// GitHub Pages serves the project under /<repository>/; the workflow sets SITE_BASE to that.
export default defineConfig({
  site: "https://eric15342335.github.io",
  base: process.env.SITE_BASE ?? "/",
  trailingSlash: "always",
  // The chart chunk is ECharts core with only the line chart, its components and the SVG
  // renderer (tree-shaken): about 550 kB, 180 kB gzipped, loaded only on pages with charts.
  vite: { build: { chunkSizeWarningLimit: 600 } },
  // Astro's Fonts API: preloads the pinned Fontsource files and generates metric-matched
  // fallbacks, so text does not shift when Geist arrives.
  fonts: [
    {
      provider: fontProviders.local(),
      name: "Geist",
      cssVariable: "--font-geist",
      fallbacks: ["system-ui", "sans-serif"],
      options: {
        variants: [
          {
            src: ["@fontsource-variable/geist/files/geist-latin-wght-normal.woff2"],
            weight: "100 900",
            style: "normal",
          },
        ],
      },
    },
    {
      provider: fontProviders.local(),
      name: "Geist Mono",
      cssVariable: "--font-geist-mono",
      fallbacks: ["ui-monospace", "monospace"],
      options: {
        variants: [
          {
            src: ["@fontsource-variable/geist-mono/files/geist-mono-latin-wght-normal.woff2"],
            weight: "100 900",
            style: "normal",
          },
        ],
      },
    },
  ],
  integrations: [
    syncDocs(),
    starlight({
      title: "metax-thead-llm-serving",
      description: "LLM serving recipes and benchmarks on MetaX C550 and T-Head PPU-ZW810.",
      customCss: ["./src/styles/theme.css"],
      components: { Head: "./src/components/Head.astro" },
      routeMiddleware: "./src/routeData.ts",
      // Code blocks wrap, except shell commands, which scroll so no flag breaks mid-word; shell
      // blocks get the plain code frame, not the terminal frame with window dots.
      expressiveCode: {
        defaultProps: { wrap: true, overridesByLang: { "sh,bash,shell": { wrap: false, frame: "code" } } },
      },
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/eric15342335/metax-thead-llm-serving" }],
      tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
      // Previous/next links would chain unrelated pages (a run index into a hardware note).
      pagination: false,
      sidebar: [
        { label: "Overview", link: "/" },
        { label: `Results (${runs})`, link: "/results/" },
        { label: "Hardware", items: [{ autogenerate: { directory: "hardware" } }] },
        { label: "Models", items: [{ autogenerate: { directory: "models" } }] },
        { label: "Runbooks", items: [{ autogenerate: { directory: "runbooks" } }] },
        {
          label: "Serving",
          items: [
            { label: "Serving on MetaX C550", link: "/serve/c550/" },
            { label: "Serving on T-Head PPU-ZW810", link: "/serve/ppu-zw810/" },
          ],
        },
        { label: "Reports", collapsed: true, items: [{ autogenerate: { directory: "reports" } }] },
        { label: "History", collapsed: true, items: [{ autogenerate: { directory: "history" } }] },
        { label: "Repository README", link: "/repository/" },
      ],
    }),
  ],
});
