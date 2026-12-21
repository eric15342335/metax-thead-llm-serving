export type ActionId =
  | "push_env"
  | "stage"
  | "start"
  | "restart"
  | "stop"
  | "test"
  | "status"
  | "abort_all"
  | "deploy"
  | "bootstrap"
  | "embed_setup"
  | "embed_start"
  | "embed_stop"
  | "embed_status"
  | "pull_logs_dry"
  | "pull_logs_apply";

export interface ActionSpec {
  label: string;
  hint: string;
  /** Set on disruptive actions: the label of the second, confirming step. */
  confirm?: string;
  tone?: "primary" | "danger";
}

export const ACTIONS: Record<ActionId, ActionSpec> = {
  push_env: { label: "Push .env only", hint: "Copy the profile to the node" },
  stage: { label: "RAM stage", hint: "Load the checkpoint into RAM" },
  start: { label: "Start", hint: "Start the model server", tone: "primary" },
  restart: {
    label: "Restart",
    hint: "Stop, then start the model server",
    confirm: "Confirm restart",
  },
  stop: { label: "Stop", hint: "Stop the model server", confirm: "Confirm stop", tone: "danger" },
  test: { label: "Test", hint: "Send a test request" },
  status: { label: "Status", hint: "Run dsctl.sh status" },
  abort_all: {
    label: "Abort all",
    hint: "Clear stuck prefill and queued requests via /abort_request",
    confirm: "Confirm abort all",
    tone: "danger",
  },
  deploy: {
    label: "Full deploy",
    hint: "Run deploy.sh from start to finish",
    confirm: "Confirm deploy",
  },
  bootstrap: { label: "Bootstrap", hint: "Run the bootstrap with --update" },
  embed_setup: {
    label: "Setup",
    hint: "Run setup.sh for the embedding server",
    confirm: "Confirm setup",
  },
  embed_start: { label: "Start", hint: "Start the embedding server" },
  embed_stop: {
    label: "Stop",
    hint: "Stop the embedding server",
    confirm: "Confirm stop",
    tone: "danger",
  },
  embed_status: { label: "Status", hint: "Check the embedding server" },
  pull_logs_dry: { label: "Pull logs (dry run)", hint: "List the logs a pull would copy" },
  pull_logs_apply: {
    label: "Pull logs (apply)",
    hint: "Copy the logs to this computer",
    confirm: "Confirm pull",
  },
};

export const ACTION_GROUPS: { title: string; actions: ActionId[] }[] = [
  {
    title: "Model serving",
    actions: ["push_env", "stage", "start", "restart", "stop", "abort_all", "test", "status"],
  },
  { title: "Provisioning", actions: ["deploy", "bootstrap"] },
  {
    title: "Embedding server",
    actions: ["embed_setup", "embed_start", "embed_stop", "embed_status"],
  },
  { title: "Request logs", actions: ["pull_logs_dry", "pull_logs_apply"] },
];

/** The /api/actions body: log pulls take a list of ports, everything else one port and a profile. */
export function nodePayload(action: ActionId, port: number, profile: string) {
  return action.startsWith("pull_logs") ? { action, ports: [port] } : { action, port, profile };
}

/** A label that still makes sense away from its group heading, as in toasts and the palette. */
export function actionLabel(action: string) {
  const label = ACTIONS[action as ActionId]?.label ?? action;
  return action.startsWith("embed_") ? `Embedding ${label.toLowerCase()}` : label;
}
