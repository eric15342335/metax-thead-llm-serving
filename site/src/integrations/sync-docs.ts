// Build-time sync: the root README, docs/**/*.md and serve/*/README.md become Starlight pages
// under src/content/docs/ (git-ignored), with repository links rewritten (see links.ts). The
// files those pages and the run READMEs link to under docs/ (and run images) are copied to
// public/attachments/. Both folders are this step's own output and are rebuilt every time.
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { AstroIntegration } from "astro";
import { gpuName, modelName } from "../lib/format.ts";
import { pageRoute, rewrite, type LinkContext } from "../lib/links.ts";

export function fileContext(root: string, base: string): LinkContext {
  const stat = (path: string) => {
    try {
      return statSync(join(root, path));
    } catch {
      return undefined;
    }
  };
  return {
    base,
    isFile: (path) => stat(path)?.isFile() ?? false,
    isDir: (path) => stat(path)?.isDirectory() ?? false,
  };
}

function walk(root: string, dir: string): string[] {
  if (!existsSync(join(root, dir))) return [];
  return readdirSync(join(root, dir), { withFileTypes: true }).flatMap((entry) => {
    const path = `${dir}/${entry.name}`;
    return entry.isDirectory() ? walk(root, path) : [path];
  });
}

/** The repository's Markdown pages the site publishes, as repository paths. */
function sourcePages(root: string): string[] {
  const serve = existsSync(join(root, "serve"))
    ? readdirSync(join(root, "serve"))
        .map((name) => `serve/${name}/README.md`)
        .filter((path) => existsSync(join(root, path)))
    : [];
  const docs = walk(root, "docs").filter((path) => path.endsWith(".md"));
  return ["README.md", ...docs, ...serve].filter((path) => existsSync(join(root, path)));
}

/** A page's Starlight source: frontmatter with the title (its first H1) and a fixed slug, so
 * that dots in file names survive into the route. */
function toStarlight(text: string, path: string, route: string): string {
  const heading = /^\s*#\s+(.+?)\s*#*\s*(\n|$)/.exec(text);
  const name = path.split("/").at(-1) === "README.md" ? path.split("/").at(-2) : path.split("/").at(-1);
  const title = heading?.[1] ?? name?.replace(/\.md$/, "") ?? path;
  const body = heading ? text.slice(heading[0].length) : text;
  const slug = route.replace(/^\/|\/$/g, "");
  // Hardware and model pages are listed under the GPU's or model's name, whatever their
  // first heading says, so the sidebar names them all the same way.
  const gpu = /^docs\/hardware\/([^/]+)\.md$/.exec(path)?.[1];
  const model = /^docs\/models\/([^/]+)\.md$/.exec(path)?.[1];
  const listed = gpu ? gpuName(gpu) : model ? modelName(model) : undefined;
  const sidebar = listed ? `sidebar:\n  label: ${JSON.stringify(listed)}\n` : "";
  return `---\ntitle: ${JSON.stringify(title)}\nslug: ${JSON.stringify(slug)}\n${sidebar}---\n\n${body.trimStart()}`;
}

export function syncDocs(): AstroIntegration {
  return {
    name: "sync-docs",
    hooks: {
      "astro:config:setup": ({ config, logger }) => {
        const site = fileURLToPath(config.root);
        const root = join(site, "..");
        const ctx = fileContext(root, config.base);
        const out = join(site, "src/content/docs");
        const files = join(site, "public/attachments");
        rmSync(out, { recursive: true, force: true });
        rmSync(files, { recursive: true, force: true });
        const attachments = new Set<string>();
        const pages = sourcePages(root);
        for (const path of pages) {
          const route = pageRoute(path, ctx.isFile);
          if (!route) continue;
          const { text, attachments: used } = rewrite(readFileSync(join(root, path), "utf8"), path, ctx);
          used.forEach((a) => attachments.add(a));
          const target = join(out, `${route.replace(/^\/|\/$/g, "")}.md`);
          mkdirSync(dirname(target), { recursive: true });
          writeFileSync(target, toStarlight(text, path, route));
        }
        const runs = existsSync(join(root, "results")) ? readdirSync(join(root, "results")) : [];
        for (const readme of runs.map((run) => `results/${run}/README.md`).filter(ctx.isFile)) {
          rewrite(readFileSync(join(root, readme), "utf8"), readme, ctx).attachments.forEach((a) => attachments.add(a));
        }
        for (const path of attachments) {
          mkdirSync(dirname(join(files, path)), { recursive: true });
          copyFileSync(join(root, path), join(files, path));
        }
        logger.info(`synced ${pages.length} pages and ${attachments.size} attachments`);
      },
    },
  };
}
