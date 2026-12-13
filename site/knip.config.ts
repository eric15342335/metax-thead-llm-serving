import type { KnipConfig } from "knip";

const config: KnipConfig = {
  // Font files that astro.config.ts hands to the Fonts API by path, which knip does not read.
  ignoreDependencies: ["@fontsource-variable/geist", "@fontsource-variable/geist-mono"],
};

export default config;
