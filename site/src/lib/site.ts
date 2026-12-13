// Page-side access to the runs collection and site URLs.
import { getCollection } from "astro:content";
import type { Run } from "./runs.ts";

export async function allRuns(): Promise<{ runs: Run[]; byId: Map<string, Run> }> {
  const entries = await getCollection("runs");
  const runs = entries.map((e) => e.data as Run);
  return { runs, byId: new Map(runs.map((r) => [r.run, r])) };
}

/** PATH (starting with /) under the site's base. */
export const url = (path: string): string => `${import.meta.env.BASE_URL.replace(/\/$/, "")}${path}`;

export const runUrl = (id: string): string => url(`/results/${id}/`);
