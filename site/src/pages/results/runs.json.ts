import type { APIRoute } from "astro";
import { allRuns } from "../../lib/site.ts";

/** Every run, in the loader's normalized form (index.json's fields plus completions). */
export const GET: APIRoute = async () => {
  const { runs } = await allRuns();
  return new Response(`${JSON.stringify({ schema: 1, runs }, null, 1)}\n`);
};
