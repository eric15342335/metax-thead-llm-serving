import { describe, expect, test } from "vitest";
import { pageRoute, resultsRoute, rewrite, siteLink, type LinkContext } from "../src/lib/links.ts";

const files = new Set([
  "README.md",
  "docs/runbooks/deploy-glm.md",
  "docs/reports/a.md",
  "docs/reports/a/README.md",
  "docs/reports/b/README.md",
  "docs/reports/a/notes.json",
  "serve/c550/README.md",
  "serve/c550/deploy.sh",
  "results/r1/README.md",
  "results/r1/concurrency.png",
  "results/r1/tables.md",
]);
const dirs = new Set([
  "docs",
  "docs/reports",
  "docs/reports/a",
  "docs/reports/b",
  "serve",
  "serve/c550",
  "results",
  "results/r1",
]);
const ctx: LinkContext = { base: "/site/", isFile: (p) => files.has(p), isDir: (p) => dirs.has(p) };

describe("routes", () => {
  test("pages", () => {
    expect(pageRoute("README.md")).toBe("/repository/");
    expect(pageRoute("docs/runbooks/deploy-glm.md")).toBe("/runbooks/deploy-glm/");
    expect(pageRoute("serve/c550/README.md")).toBe("/serve/c550/");
    expect(pageRoute("docs/reports/a/README.md", ctx.isFile)).toBe("/reports/a/readme/");
    expect(pageRoute("docs/reports/b/README.md", ctx.isFile)).toBe("/reports/b/");
    expect(pageRoute("lib/README.md")).toBeNull();
  });

  test("results", () => {
    expect(resultsRoute("results/README.md")).toBe("/results/");
    expect(resultsRoute("results/r1/README.md")).toBe("/results/r1/");
    expect(resultsRoute("results/r1")).toBe("/results/r1/");
    expect(resultsRoute("results/index.json")).toBeNull();
  });
});

describe("links", () => {
  const from = "docs/runbooks/deploy-glm.md";
  test("pages, runs, attachments, code and outside links", () => {
    expect(siteLink("../reports/a.md#step-2", from, ctx).href).toBe("/site/reports/a/#step-2");
    expect(siteLink("../reports/b/", from, ctx).href).toBe("/site/reports/b/");
    expect(siteLink("../../results/r1/README.md", from, ctx).href).toBe("/site/results/r1/");
    expect(siteLink("../reports/a/notes.json", from, ctx)).toEqual({
      href: "/site/attachments/docs/reports/a/notes.json",
      attachment: "docs/reports/a/notes.json",
    });
    expect(siteLink("../../serve/c550/deploy.sh", from, ctx).href).toBe(
      "https://github.com/eric15342335/metax-thead-llm-serving/blob/main/serve/c550/deploy.sh",
    );
    expect(siteLink("../../serve/c550", from, ctx).href).toBe("/site/serve/c550/");
    expect(siteLink("https://example.org/x", from, ctx).href).toBe("https://example.org/x");
    expect(siteLink("#local", from, ctx).href).toBe("#local");
  });

  test("a run README's image becomes an attachment and its table a GitHub link", () => {
    const { text, attachments } = rewrite("![c](concurrency.png) [t](tables.md)", "results/r1/README.md", ctx);
    expect(text).toBe(
      "![c](/site/attachments/results/r1/concurrency.png) [t](https://github.com/eric15342335/metax-thead-llm-serving/blob/main/results/r1/tables.md)",
    );
    expect(attachments).toEqual(["results/r1/concurrency.png"]);
  });

  test("fenced code and reference links", () => {
    const text = "```\n[x](../reports/a.md)\n```\n[ref]: ../reports/a.md\n";
    expect(rewrite(text, from, ctx).text).toBe("```\n[x](../reports/a.md)\n```\n[ref]: /site/reports/a/\n");
  });
});
