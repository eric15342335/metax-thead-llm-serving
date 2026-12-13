import type { APIRoute } from "astro";
import { csv } from "../../lib/export.ts";
import { allRuns } from "../../lib/site.ts";

/** Every measured level of every run, one row each. */
export const GET: APIRoute = async () => new Response(csv((await allRuns()).runs));
