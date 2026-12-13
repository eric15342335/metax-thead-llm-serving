// Astro content loader for results/*/run.yaml: validates each against
// tools/quality/run.schema.json, reads its bench_matrix data and renders its README with
// repository links rewritten. An invalid run.yaml fails the build, as index.py fails.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Loader } from "astro/loaders";
import { fileContext } from "../integrations/sync-docs.ts";
import { rewrite } from "./links.ts";
import { loadRun, readmeBody, runLinkTitles } from "./runs.ts";

export function runsLoader(): Loader {
  return {
    name: "runs",
    load: async ({ store, config, renderMarkdown, generateDigest, logger }) => {
      const root = join(fileURLToPath(config.root), "..");
      const results = join(root, "results");
      const schema = JSON.parse(readFileSync(join(root, "tools/quality/run.schema.json"), "utf8"));
      const ctx = fileContext(root, config.base);
      const problems: string[] = [];
      store.clear();
      const folders = readdirSync(results, { withFileTypes: true })
        .filter((d) => d.isDirectory() && existsSync(join(results, d.name, "run.yaml")))
        .map((d) => d.name)
        .sort();
      const loaded = folders.map((name) => ({ name, result: loadRun(join(results, name), name, schema) }));
      // Run titles, so a README link whose text is a folder name reads as the run's title.
      const titles = new Map(
        loaded.flatMap(({ name, result }) => ("run" in result ? [[name, result.run.title] as [string, string]] : [])),
      );
      for (const { name, result } of loaded) {
        if ("problems" in result) {
          problems.push(...result.problems);
          continue;
        }
        const { run } = result;
        const body = readmeBody(join(results, name));
        const readme =
          body === null ? undefined : runLinkTitles(rewrite(body, `results/${name}/README.md`, ctx).text, titles);
        store.set({
          id: name,
          data: run,
          ...(readme ? { body: readme, rendered: await renderMarkdown(readme) } : {}),
          digest: generateDigest({ run, readme: readme ?? "" }),
        });
      }
      if (problems.length) throw new Error(`invalid run.yaml:\n${problems.join("\n")}`);
      logger.info(`loaded ${folders.length} runs`);
    },
  };
}
