// Starlight route middleware: a run page (/results/<run>/) marks "Results" as the current
// sidebar entry, since the runs themselves are not in the sidebar.
import { defineRouteMiddleware } from "@astrojs/starlight/route-data";

export const onRequest = defineRouteMiddleware((context) => {
  if (!/\/results\/[^/]+\/$/.test(context.url.pathname)) return;
  for (const entry of context.locals.starlightRoute.sidebar) {
    if (entry.type === "link" && entry.href.endsWith("/results/")) entry.isCurrent = true;
  }
});
