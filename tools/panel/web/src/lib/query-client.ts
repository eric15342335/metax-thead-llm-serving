import { QueryClient } from "@tanstack/react-query";

/** Status reads cost SSH round trips, so data refreshes only on request. The server is local: no network needed. */
export function createQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        staleTime: Number.POSITIVE_INFINITY,
        refetchOnWindowFocus: false,
        networkMode: "always",
      },
    },
  });
}
