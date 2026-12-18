export const TABS = [
  { id: "overview", label: "Overview" },
  { id: "kv-spec", label: "KV & Spec" },
  { id: "actions", label: "Actions" },
  { id: "logs", label: "Logs" },
] as const;

export type TabId = (typeof TABS)[number]["id"];
