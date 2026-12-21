import { QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { config, kvSpec, logTail, nodeStatus, nodes } from "../scripts/fixtures.mjs";
import { App } from "../src/app";
import { CONFIRM_MS, ConfirmButton } from "../src/components/button";
import { createQueryClient } from "../src/lib/query-client";

class FakeEventSource extends EventTarget {
  static CLOSED = 2;
  static last: FakeEventSource | undefined;
  readyState = 1;
  constructor(readonly url: string) {
    super();
    FakeEventSource.last = this;
  }
  emit(type: string, data: unknown) {
    this.dispatchEvent(new MessageEvent(type, { data: JSON.stringify(data) }));
  }
  close() {
    this.readyState = 2;
  }
}

const posts: { url: string; body: unknown }[] = [];
const JOB = { job_id: "job-1", display_command: "ssh example", status: "running", exit_code: null };

function respond(url: URL, init?: RequestInit) {
  const port = Number(url.searchParams.get("port"));
  if (init?.method === "POST") {
    const body = JSON.parse(String(init.body));
    posts.push({ url: url.pathname, body });
    if (url.pathname === "/api/nodes") return { nodes: [...nodes, body] };
    const keeperStop = url.pathname.match(/^\/api\/nodes\/(\d+)\/ram-keepers\/stop$/);
    if (keeperStop) {
      const targetPort = Number(keeperStop[1]);
      const keeper = nodeStatus(targetPort).ram_keepers.find((item) => item.pid === body.pid);
      return { ok: true, port: targetPort, ...keeper, stopped: true };
    }
    if (url.pathname === "/api/pd-router/apply") {
      const decodeUrls = (body.decodePorts as number[]).map(() => "http://172.20.14.92:8000");
      return {
        ok: true,
        prefill_port: body.prefillPort,
        decode_ports: body.decodePorts,
        decode_urls: decodeUrls,
        decode_policy: decodeUrls.length >= 2 ? "power_of_two" : "round_robin",
        healthy: true,
        status: "pd-router running",
        warning:
          "Mooncake d20261111 (#2930): if an existing Decode node restarts, restart the Prefill node too.",
      };
    }
    return { ...JOB, action: body.action, port: body.port ?? null, ports: body.ports ?? [] };
  }
  switch (url.pathname) {
    case "/api/config":
      return config;
    case "/api/nodes":
      return { nodes };
    case "/api/jobs":
      return { jobs: [] };
    case "/api/status":
      return {
        nodes: (url.searchParams.get("ports") ?? "").split(",").map(Number).map(nodeStatus),
      };
    case "/api/kv-spec":
      return kvSpec(port);
    case "/api/log-tail":
      return logTail(port, Number(url.searchParams.get("lines")));
  }
}

beforeEach(() => {
  posts.length = 0;
  vi.stubGlobal("EventSource", FakeEventSource);
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) =>
    Response.json(respond(new URL(url, "http://panel.example.invalid"), init)),
  );
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function renderApp() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <App />
    </QueryClientProvider>,
  );
  return userEvent.setup();
}

async function openNode(user: ReturnType<typeof userEvent.setup>) {
  const table = screen.getByRole("table", { name: "All nodes" });
  await user.click(await within(table).findByRole("button", { name: "node-1" }));
  // The node view is a lazy chunk; its first, cold import can take over a second.
  await screen.findByRole("heading", { level: 1, name: "node-1" }, { timeout: 10_000 });
}

test("the fleet table shows each node's state and sorts", async () => {
  const user = renderApp();
  const table = screen.getByRole("table", { name: "All nodes" });
  // The model and the dsctl profile column.
  expect(await within(table).findAllByText("example-model-b")).toHaveLength(2);
  expect(within(table).getByText("12/3")).toBeVisible();
  expect(within(table).getByText("58.4/64 GiB (8)")).toBeVisible();

  const names = () => within(table).getAllByRole("button", { name: /^node-/ });
  expect(names().map((button) => button.textContent)).toEqual(["node-1", "node-2"]);
  await user.click(within(table).getByRole("button", { name: "Node" }));
  await user.click(within(table).getByRole("button", { name: "Node" }));
  expect(names().map((button) => button.textContent)).toEqual(["node-2", "node-1"]);
});

test("opening a node and copying its KV report", async () => {
  const user = renderApp();
  await openNode(user);
  expect(screen.getByText("12 running, 3 queued")).toBeVisible();

  await user.click(screen.getByRole("tab", { name: "KV & Spec" }));
  expect(await screen.findByRole("table", { name: "KV cache" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Copy Markdown" }));
  expect(await navigator.clipboard.readText()).toContain("## Speculative Decoding Table");
});

test("stopping a node takes two clicks, then streams the job", async () => {
  const user = renderApp();
  await openNode(user);
  await user.click(screen.getByRole("button", { name: "Stop" }));
  expect(posts).toEqual([]);
  await user.click(screen.getByRole("button", { name: "Confirm stop" }));
  await waitFor(() =>
    expect(posts).toEqual([
      { url: "/api/actions", body: { action: "stop", port: 20001, profile: "example-model-b" } },
    ]),
  );
  const drawer = await screen.findByRole("region", { name: "Live output" });
  expect(within(drawer).getByText("ssh example")).toBeVisible();
  expect(within(drawer).getByRole("button", { name: "Stop job" })).toBeVisible();

  act(() =>
    FakeEventSource.last?.emit("done", {
      ...JOB,
      action: "stop",
      port: 20001,
      status: "failed",
      exit_code: 7,
    }),
  );
  expect(await screen.findByText("Stop on 20001 failed (exit 7)")).toBeInTheDocument();
  expect(within(drawer).queryByRole("button", { name: "Stop job" })).toBeNull();
});

test("aborting all requests takes two clicks and sends abort_all", async () => {
  const user = renderApp();
  await openNode(user);
  await user.click(screen.getByRole("button", { name: "Abort all" }));
  expect(posts).toEqual([]);
  await user.click(screen.getByRole("button", { name: "Confirm abort all" }));
  await waitFor(() =>
    expect(posts).toEqual([
      {
        url: "/api/actions",
        body: { action: "abort_all", port: 20001, profile: "example-model-b" },
      },
    ]),
  );
});

test("a half-confirmed button resets by itself", () => {
  vi.useFakeTimers();
  const onConfirm = vi.fn();
  render(
    <ConfirmButton confirmLabel="Confirm stop" onConfirm={onConfirm}>
      Stop
    </ConfirmButton>,
  );
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  act(() => vi.advanceTimersByTime(CONFIRM_MS));
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(onConfirm).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Confirm stop" }));
  expect(onConfirm).toHaveBeenCalledOnce();
});

test("deploying registers a new node, then starts the job", async () => {
  const user = renderApp();
  await screen.findAllByText("node-1");
  await user.click(screen.getByRole("button", { name: "Deploy new" }));
  await user.type(await screen.findByLabelText("SSH port"), "20003");
  await user.click(screen.getByLabelText("Include embedding server"));
  await user.click(screen.getByRole("button", { name: "Start deploy" }));
  await waitFor(() =>
    expect(posts).toEqual([
      { url: "/api/nodes", body: { port: 20003, label: "" } },
      {
        url: "/api/actions",
        body: { action: "deploy", port: 20003, profile: "example-model-a", no_embed: true },
      },
    ]),
  );
});

test("the command palette also asks twice before a disruptive action", async () => {
  const user = renderApp();
  await openNode(user);
  await user.keyboard("{Control>}k{/Control}");
  await user.type(await screen.findByPlaceholderText("Find a node, tab or action"), "restart");
  await user.keyboard("{Enter}");
  expect(await screen.findByText("Confirm restart: select again")).toBeVisible();
  expect(posts).toEqual([]);
  await user.keyboard("{Enter}");
  await waitFor(() => expect(posts).toHaveLength(1));
});

test("the theme choice is applied and remembered", async () => {
  const user = renderApp();
  for (const [theme, dark] of [
    ["dark", true],
    ["light", false],
  ] as const) {
    await user.click(screen.getByRole("button", { name: "Theme" }));
    await user.click(await screen.findByRole("menuitemradio", { name: theme }));
    expect(document.documentElement.classList.contains("dark")).toBe(dark);
    expect(localStorage.getItem("panel-theme")).toBe(theme);
  }
});

test("PD Router card shows policy, snippet, and posts apply", async () => {
  const user = renderApp();
  const section = await screen.findByRole("region", { name: "PD Router" });
  expect(await within(section).findByText("Policy: round_robin (1 D)")).toBeVisible();
  expect(
    within(section).getByText(
      "Reconfigures pd-router on the P node to route to the checked D nodes, without restarting GPU workers.",
    ),
  ).toBeVisible();
  expect(await within(section).findByText(/20001 8000 8001 m:8002/)).toBeVisible();
  expect(within(section).getByText(/20002 8001 m:8000/)).toBeVisible();

  await user.click(within(section).getByRole("button", { name: "Copy snippet" }));
  expect(await within(section).findByText("Copied")).toBeVisible();

  await user.click(within(section).getByRole("button", { name: "Apply to 20001" }));
  await waitFor(() =>
    expect(posts).toEqual([
      { url: "/api/pd-router/apply", body: { prefillPort: 20001, decodePorts: [20002] } },
    ]),
  );
  expect(await within(section).findByText(/#2930/)).toBeVisible();
});

test("the Actions tab defaults to the profile the node is running", async () => {
  const user = renderApp();
  await openNode(user);
  await user.click(screen.getByRole("tab", { name: "Actions" }));
  const select = screen.getByLabelText<HTMLSelectElement>("Profile");
  expect(select.value).toBe("example-model-b");
  expect(screen.getByText("Matches running")).toBeVisible();

  await user.selectOptions(select, "example-model-a");
  expect(screen.getByText("Differs from running")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Restart" }));
  await user.click(screen.getByRole("button", { name: "Confirm restart" }));
  await waitFor(() =>
    expect(posts).toEqual([
      {
        url: "/api/actions",
        body: { action: "restart", port: 20001, profile: "example-model-a" },
      },
    ]),
  );
});

test("stopping one RAM keeper takes two clicks and names only its PID", async () => {
  const user = renderApp();
  await openNode(user);
  const keepers = screen.getByRole("region", { name: /RAM stage keepers/ });
  expect(
    within(keepers).getByText("/root/model-ram-example-model-a-20260101-000000"),
  ).toBeVisible();
  // Only the keeper of the live server's checkpoint is flagged.
  expect(within(keepers).getAllByText("Serving model")).toHaveLength(1);

  await user.click(
    within(keepers).getByRole("button", { name: "Stop keeper example-model-a (PID 4321)" }),
  );
  expect(posts).toEqual([]);
  await user.click(within(keepers).getByRole("button", { name: /Confirm stop PID 4321/ }));
  await waitFor(() =>
    expect(posts).toEqual([{ url: "/api/nodes/20001/ram-keepers/stop", body: { pid: 4321 } }]),
  );
  expect(await screen.findByText("Stopped keeper example-model-a (PID 4321)")).toBeInTheDocument();
});

test("the log viewer hides noise and filters by category", async () => {
  const user = renderApp();
  await openNode(user);
  await user.click(screen.getByRole("tab", { name: "Logs" }));
  expect(await screen.findByText(/^\d+ of 500 lines$/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /^Hide noise/ })).toHaveAttribute(
    "aria-pressed",
    "true",
  );

  await user.click(screen.getByRole("button", { name: /^Errors \/ Warn/ }));
  await user.click(screen.getByRole("button", { name: "Copy filtered" }));
  const copied = (await navigator.clipboard.readText()).split("\n");
  expect(copied.length).toBeGreaterThan(3);
  expect(copied.every((line) => /WARNING|ERROR|Traceback|^\s+File/.test(line))).toBe(true);
  expect(copied.at(-1)).toContain("conn.py");

  await user.type(screen.getByLabelText("Search lines"), "KVTransferError");
  expect(await screen.findByText("1 of 500 lines, 1 matches")).toBeInTheDocument();
});
