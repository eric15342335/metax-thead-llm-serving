// Repository links -> site links. A link to a synced page becomes its route, a link to a run
// folder or its README becomes /results/<run>/, a file under docs/ or an image under results/
// becomes a copied attachment, and anything else in the repository becomes a GitHub URL.
import { posix } from "node:path";

export const REPO = "https://github.com/eric15342335/metax-thead-llm-serving";
const IMAGE = /\.(png|svg|jpe?g|gif|webp)$/i;

/** The route (without base) of a synced Markdown page, or null for a page the site leaves out. */
export function pageRoute(path: string, isFile?: (path: string) => boolean): string | null {
  if (path === "README.md") return "/repository/";
  if (/^serve\/[^/]+\/README\.md$/.test(path)) return `/${path.slice(0, -"README.md".length)}`;
  if (!path.startsWith("docs/") || !path.endsWith(".md")) return null;
  const inner = path.slice("docs/".length, -".md".length);
  if (!inner.endsWith("/README")) return `/${inner}/`;
  // A folder's README takes the folder's route unless a page of that name already has it.
  const folder = inner.slice(0, -"/README".length);
  return isFile?.(`docs/${folder}.md`) ? `/${folder}/readme/` : `/${folder}/`;
}

/** /results/ or /results/<run>/ for a results path, else null. */
export function resultsRoute(path: string): string | null {
  if (path === "results" || path === "results/README.md") return "/results/";
  const m = /^results\/([^/]+)(\/README\.md)?\/?$/.exec(path);
  return m && m[1] !== "index.json" && m[1] !== "index.csv" ? `/results/${m[1]}/` : null;
}

export interface LinkContext {
  base: string;
  isFile(path: string): boolean;
  isDir(path: string): boolean;
}

const joinBase = (base: string, route: string): string => `${base.replace(/\/$/, "")}${route}`;

/** The site URL for TARGET written in the repository file FROM, and the attachment it needs. */
export function siteLink(target: string, from: string, ctx: LinkContext): { href: string; attachment?: string } {
  if (/^([a-z][a-z0-9+.-]*:|\/\/|#)/i.test(target) || target === "") return { href: target };
  const [pathPart, ...rest] = target.split("#");
  const anchor = rest.length ? `#${rest.join("#")}` : "";
  let decoded = pathPart;
  try {
    decoded = decodeURI(pathPart);
  } catch {
    // keep the raw text
  }
  const path = posix.normalize(posix.join(posix.dirname(from), decoded)).replace(/\/$/, "");
  if (path.startsWith("..")) return { href: target };
  const page =
    pageRoute(path, ctx.isFile) ??
    (ctx.isFile(`${path}/README.md`) ? pageRoute(`${path}/README.md`, ctx.isFile) : null) ??
    resultsRoute(path);
  if (page && (ctx.isFile(path) || ctx.isDir(path))) return { href: joinBase(ctx.base, page) + anchor };
  if (ctx.isFile(path) && (path.startsWith("docs/") || (path.startsWith("results/") && IMAGE.test(path)))) {
    return { href: joinBase(ctx.base, `/attachments/${path}`) + anchor, attachment: path };
  }
  const kind = ctx.isDir(path) ? "tree" : "blob";
  return { href: `${REPO}/${kind}/main/${path.split("/").map(encodeURIComponent).join("/")}${anchor}` };
}

const INLINE = /(\]\()(<[^>]*>|[^)\s]+)((?:\s+"[^"]*")?\))/g;
const REFERENCE = /^(\s{0,3}\[[^\]]+\]:\s*)(\S+)/gm;

/** TEXT with every Markdown link rewritten, outside fenced code; and the attachments used. */
export function rewrite(text: string, from: string, ctx: LinkContext): { text: string; attachments: string[] } {
  const attachments = new Set<string>();
  const swap = (raw: string): string => {
    const bare = raw.startsWith("<") ? raw.slice(1, -1) : raw;
    const { href, attachment } = siteLink(bare, from, ctx);
    if (attachment) attachments.add(attachment);
    return raw.startsWith("<") ? `<${href}>` : href;
  };
  const parts = text.split(/(^```[^\n]*\n[\s\S]*?^```[^\n]*$)/m);
  const out = parts
    .map((part) =>
      part.startsWith("```")
        ? part
        : part
            .replace(INLINE, (_, open: string, raw: string, close: string) => open + swap(raw) + close)
            .replace(REFERENCE, (_, lead: string, raw: string) => lead + swap(raw)),
    )
    .join("");
  return { text: out, attachments: [...attachments] };
}
