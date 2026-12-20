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
      return logTail(port, 3);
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
  await screen.findByRole("heading", { level: 1, name: "node-1" });
}

test("the fleet table shows each node's state and sorts", async () => {
  const user = renderApp();
  const table = screen.getByRole("table", { name: "All nodes" });
  expect(await within(table).findByText("example-model-a")).toBeVisible();
  expect(within(table).getByText("example-model-a-sglang")).toBeVisible();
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
      { url: "/api/actions", body: { action: "stop", port: 20001, profile: "example-model-a" } },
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
