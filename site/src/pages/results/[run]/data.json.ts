import type { APIRoute } from "astro";
import { getCollection } from "astro:content";

export async function getStaticPaths() {
  const entries = await getCollection("runs");
  return entries.map((entry) => ({ params: { run: entry.id }, props: { data: entry.data } }));
}

/** One run's metadata and points, as the loader normalized them. */
export const GET: APIRoute = ({ props }) => new Response(`${JSON.stringify(props.data, null, 1)}\n`);
