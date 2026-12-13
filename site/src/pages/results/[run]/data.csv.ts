import type { APIRoute } from "astro";
import { getCollection } from "astro:content";
import { csv } from "../../../lib/export.ts";
import type { Run } from "../../../lib/runs.ts";

export async function getStaticPaths() {
  const entries = await getCollection("runs");
  return entries.map((entry) => ({ params: { run: entry.id }, props: { run: entry.data as Run } }));
}

/** One row per measured level of every series of the run. */
export const GET: APIRoute = ({ props }) => new Response(csv([props.run as Run]));
