// Serves dist/ and a made-up /api, so accessibility tests and Lighthouse run without SSH.
// Usage: bun scripts/mock-api.mjs [--port 4173]
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs, promisify } from "node:util";
import { gzip } from "node:zlib";
import { config, kvSpec, logTail, nodeStatus, nodes as seedNodes } from "./fixtures.mjs";

const DIST = fileURLToPath(new URL("../dist", import.meta.url));
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
};
const LINE_MS = 400;
const compress = promisify(gzip);

let nodes = [...seedNodes];
let jobs = [];
const output = new Map();
const streams = new Map();

function sendEvent(res, event, data) {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function log(job, line) {
  output.get(job.job_id).push(line);
  for (const res of streams.get(job.job_id)) sendEvent(res, "log", line);
}

function finish(job, status, exitCode) {
  if (job.status !== "running") return;
  job.status = status;
  job.exit_code = exitCode;
  for (const res of streams.get(job.job_id)) {
    sendEvent(res, "done", job);
    res.end();
  }
}

function startJob({ action, port = null, ports = [], profile = "" }) {
  const job = {
    job_id: crypto.randomUUID(),
    action,
    port,
    ports,
    display_command: `mock ${action} ${profile} ${port ?? ports.join(",")}`,
    status: "running",
    exit_code: null,
  };
  jobs = [job, ...jobs];
  output.set(job.job_id, []);
  streams.set(job.job_id, new Set());
  const lines = [`Running ${action}`, "\u001b[32mREADY\u001b[0m mock service", "Finished"];
  const timer = setInterval(() => {
    if (job.status === "running" && lines.length) log(job, lines.shift());
    else {
      clearInterval(timer);
      finish(job, "done", 0);
    }
  }, LINE_MS);
  return job;
}

function stream(res, job) {
  res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-store" });
  for (const line of output.get(job.job_id)) sendEvent(res, "log", line);
  if (job.status !== "running") {
    sendEvent(res, "done", job);
    res.end();
    return;
  }
  const open = streams.get(job.job_id);
  open.add(res);
  res.on("close", () => open.delete(res));
}

async function readJson(req) {
  let text = "";
  for await (const chunk of req) text += chunk;
  return JSON.parse(text);
}

/** Returns the JSON answer, or undefined for an unknown route. */
async function answer(req, { pathname, searchParams }) {
  const port = Number(searchParams.get("port"));
  const [, , resource, id, verb] = pathname.split("/");
  switch (`${req.method} ${resource}`) {
    case "GET config":
      return config;
    case "GET nodes":
      return { nodes };
    case "POST nodes": {
      if (id && verb === "ram-keepers") {
        const body = await readJson(req);
        const targetPort = Number(id);
        const keeper = nodeStatus(targetPort).ram_keepers.find((item) => item.pid === body.pid);
        if (!pathname.endsWith("/ram-keepers/stop") || !keeper) return undefined;
        return { ok: true, port: targetPort, ...keeper, stopped: true };
      }
      const body = await readJson(req);
      const label = body.label || `node-${body.port}`;
      nodes = [...nodes.filter((node) => node.port !== body.port), { port: body.port, label }];
      return { nodes };
    }
    case "DELETE nodes":
      nodes = nodes.filter((node) => node.port !== Number(id));
      return { nodes };
    case "GET status":
      return { nodes: searchParams.get("ports").split(",").map(Number).map(nodeStatus) };
    case "GET kv-spec":
      return kvSpec(port);
    case "GET log-tail":
      return logTail(port, Number(searchParams.get("lines")));
    case "POST actions":
      return startJob(await readJson(req));
    case "GET jobs":
      return { jobs };
    case "POST jobs": {
      const job = jobs.find((item) => item.job_id === id);
      if (!job || verb !== "stop") return undefined;
      finish(job, "stopped", -15);
      return job;
    }
  }
}

async function send(req, res, status, type, body, cache = "no-store") {
  const zipped = /\bgzip\b/.test(req.headers["accept-encoding"] ?? "");
  const headers = { "Content-Type": type, "Cache-Control": cache, Vary: "Accept-Encoding" };
  if (zipped) headers["Content-Encoding"] = "gzip";
  res.writeHead(status, headers);
  res.end(zipped ? await compress(body) : body);
}

async function sendStatic(req, res, pathname) {
  const file = join(DIST, decodeURIComponent(pathname));
  if (file.startsWith(DIST + sep) && extname(file)) {
    const body = await readFile(file).catch(() => null);
    if (!body) return send(req, res, 404, TYPES[".txt"], "Not found");
    const hashed = pathname.startsWith("/assets/");
    const type = TYPES[extname(file)] ?? "application/octet-stream";
    return send(req, res, 200, type, body, hashed ? "max-age=31536000, immutable" : undefined);
  }
  return send(req, res, 200, TYPES[".html"], await readFile(join(DIST, "index.html")));
}

async function handle(req, res) {
  const url = new URL(req.url, "http://127.0.0.1");
  if (!url.pathname.startsWith("/api/")) return sendStatic(req, res, url.pathname);
  const streamed = url.pathname.match(/^\/api\/jobs\/([^/]+)\/stream$/);
  const job = streamed && jobs.find((item) => item.job_id === streamed[1]);
  if (job) return stream(res, job);
  const data = await answer(req, url);
  const body = JSON.stringify(data ?? { error: `No route for ${req.method} ${url.pathname}` });
  return send(req, res, data ? 200 : 404, "application/json", body);
}

const { values } = parseArgs({ options: { port: { type: "string", default: "4173" } } });
createServer((req, res) => {
  handle(req, res).catch((err) => {
    console.error(err);
    if (!res.headersSent) res.writeHead(500);
    res.end();
  });
}).listen(Number(values.port), "127.0.0.1", () => {
  console.log(`Mock panel listening on http://127.0.0.1:${values.port}/`);
});
