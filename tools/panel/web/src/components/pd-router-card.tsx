import { Check, Copy } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { api, errorText, type PanelNode } from "../lib/api";
import { copyText } from "../lib/clipboard";
import type { Statuses } from "../lib/fleet";
import { Button } from "./button";
import { Field, Select } from "./fields";
import { Badge, Pill } from "./status";

interface PdRouterApplyResult {
  ok: boolean;
  prefill_port: number;
  decode_ports: number[];
  decode_urls: string[];
  decode_policy: string;
  healthy: boolean;
  status: string;
  warning: string;
}

export function roleBadge(
  role: string | null | undefined,
): [level: "ok" | "warn" | "info" | "unknown", text: string] {
  if (role === "prefill") return ["info", "P"];
  if (role === "decode") return ["ok", "D"];
  if (role === "aggregated") return ["unknown", "Agg"];
  return ["unknown", "-"];
}

export function PdRouterCard({
  nodes,
  statuses,
  onApplied,
}: {
  nodes: PanelNode[];
  statuses: Statuses;
  onApplied?: () => void;
}) {
  const prefillCandidates = useMemo(
    () => nodes.filter((n) => statuses[n.port]?.pd_role === "prefill"),
    [nodes, statuses],
  );
  const decodeCandidates = useMemo(
    () => nodes.filter((n) => statuses[n.port]?.pd_role === "decode"),
    [nodes, statuses],
  );
  const aggCount = useMemo(
    () => nodes.filter((n) => statuses[n.port]?.pd_role === "aggregated").length,
    [nodes, statuses],
  );

  const [prefillPort, setPrefillPort] = useState<number | "">("");
  const [selectedDecode, setSelectedDecode] = useState<number[]>([]);
  const [applying, setApplying] = useState(false);
  const [result, setResult] = useState<PdRouterApplyResult | null>(null);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | undefined>(undefined);

  useEffect(() => {
    const first = prefillCandidates[0];
    if (prefillPort === "" && first) {
      setPrefillPort(first.port);
    }
  }, [prefillCandidates, prefillPort]);

  useEffect(() => {
    if (selectedDecode.length === 0 && decodeCandidates.length > 0) {
      setSelectedDecode(decodeCandidates.map((n) => n.port));
    }
  }, [decodeCandidates, selectedDecode.length]);

  useEffect(() => () => window.clearTimeout(copyTimer.current), []);

  const policy = selectedDecode.length >= 2 ? "power_of_two" : "round_robin";
  const decodeCountLabel = selectedDecode.length >= 2 ? `${selectedDecode.length} D` : "1 D";
  const activePrefill = prefillPort === "" ? null : statuses[prefillPort];
  const router = activePrefill?.pd_router;
  const activePolicy = router?.decode_policy || null;
  const policyChanged = Boolean(activePolicy && selectedDecode.length > 0 && activePolicy !== policy);

  const snippet = useMemo(() => {
    const lines: string[] = [];
    if (prefillPort !== "") lines.push(`${prefillPort} 8000 8001 m:8002`);
    for (const dp of selectedDecode) lines.push(`${dp} 8001 m:8000`);
    return lines.join("\n");
  }, [prefillPort, selectedDecode]);

  function toggleDecode(port: number) {
    setSelectedDecode((prev) =>
      prev.includes(port) ? prev.filter((p) => p !== port) : [...prev, port],
    );
  }

  async function copySnippet() {
    if (!snippet) return;
    await copyText(snippet, "tunnel/nodes.txt snippet");
    setCopied(true);
    window.clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopied(false), 2000);
  }

  async function apply() {
    if (prefillPort === "" || selectedDecode.length === 0) return;
    setApplying(true);
    setError("");
    try {
      const data = await api<PdRouterApplyResult>("/api/pd-router/apply", {
        method: "POST",
        body: { prefillPort, decodePorts: selectedDecode },
      });
      setResult(data);
      toast.success(`pd-router applied (${data.decode_policy})`);
      onApplied?.();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setApplying(false);
    }
  }

  if (nodes.length === 0) return null;

  const buttonLabel = applying
    ? "Applying..."
    : prefillPort === ""
      ? "Update PD router"
      : `Apply to ${prefillPort}`;

  return (
    <section
      aria-label="PD Router"
      className="grid gap-4 rounded-lg border border-hairline bg-surface p-4"
    >
      <div className="grid gap-1">
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="font-semibold text-base tracking-tight">PD Router</h2>
          <div aria-live="polite" className="flex flex-wrap items-center gap-2">
            {router ? (
              <Badge level={router.healthy ? "ok" : router.running ? "warn" : "err"}>
                {router.healthy ? "healthy" : router.running ? "unhealthy" : "stopped"}
              </Badge>
            ) : null}
            {router?.decode_urls?.length ? (
              <span className="font-mono text-muted text-xs tabular-nums">
                active: {router.decode_urls.join(", ")}
              </span>
            ) : null}
          </div>
        </div>
        <p className="text-muted text-xs">
          Reconfigures pd-router on the selected P node using the checked D nodes. Does not restart
          or convert GPU workers.
        </p>
      </div>

      <div className="grid grid-cols-1 items-end gap-4 lg:grid-cols-[minmax(210px,260px)_1fr_auto_auto]">
        <Field id="pd-prefill-select" label="Prefill node (P)" className="text-xs font-medium text-muted">
          <Select
            id="pd-prefill-select"
            className="w-full font-mono text-xs text-ink tabular-nums"
            value={String(prefillPort)}
            onChange={(e) => setPrefillPort(e.target.value ? Number(e.target.value) : "")}
          >
            <option value="">Select P node</option>
            {nodes.map((node) => {
              const st = statuses[node.port];
              return (
                <option key={node.port} value={node.port}>
                  {node.label} ({node.port}){st?.eth0_ip ? ` · ${st.eth0_ip}` : ""}
                </option>
              );
            })}
          </Select>
        </Field>

        <fieldset className="grid min-w-0 gap-1">
          <legend className="mb-1 font-medium text-muted text-xs">Decode nodes (D)</legend>
          <div className="flex min-h-8 flex-wrap items-center gap-2">
            {decodeCandidates.length === 0 ? (
              <span className="text-muted text-xs">No active decode nodes detected</span>
            ) : (
              decodeCandidates.map((node) => {
                const st = statuses[node.port];
                const checked = selectedDecode.includes(node.port);
                return (
                  <label
                    key={node.port}
                    className={
                      checked
                        ? "inline-flex h-8 cursor-pointer items-center gap-2 rounded-md border border-accent/50 bg-accent-soft px-2.5 font-mono text-ink text-xs tabular-nums transition-colors"
                        : "inline-flex h-8 cursor-pointer items-center gap-2 rounded-md border border-hairline-strong bg-elevated px-2.5 font-mono text-muted text-xs tabular-nums transition-colors hover:text-ink"
                    }
                  >
                    <input
                      type="checkbox"
                      className="size-3.5 accent-accent"
                      checked={checked}
                      onChange={() => toggleDecode(node.port)}
                    />
                    <span>
                      {node.label} ({node.port}
                      {st?.eth0_ip ? ` · ${st.eth0_ip}` : ""})
                    </span>
                  </label>
                );
              })
            )}
          </div>
        </fieldset>

        <div className="flex h-8 items-center gap-1.5 whitespace-nowrap">
          <Pill level={policyChanged ? "warn" : "info"}>
            {`Policy: ${policy} (${decodeCountLabel})`}
          </Pill>
        </div>

        <Button
          tone="primary"
          className="h-8 tabular-nums"
          disabled={applying || prefillPort === "" || selectedDecode.length === 0}
          onClick={() => void apply()}
        >
          {buttonLabel}
        </Button>
      </div>

      {policyChanged || aggCount > 0 ? (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-muted text-xs">
          {policyChanged ? (
            <span className="font-mono tabular-nums">
              {`Policy change: ${activePolicy} -> ${policy}`}
            </span>
          ) : null}
          {aggCount > 0 ? (
            <span>
              {`${aggCount} Agg node(s) hidden: switch a node to the pd-decode profile to attach it as D.`}
            </span>
          ) : null}
        </div>
      ) : null}

      {error ? (
        <p
          role="alert"
          className="rounded-md border border-err/40 bg-err-soft px-3 py-2 text-err text-xs"
        >
          {error}
        </p>
      ) : null}

      {result ? (
        <div
          aria-live="polite"
          className="rounded-md border border-ok/30 bg-ok-soft px-3 py-2 text-xs text-ink"
        >
          <span className="font-medium text-ok">
            {`Applied ${result.decode_urls.join(", ")} (${result.decode_policy}).`}
          </span>{" "}
          {result.warning ? <span className="text-muted">{result.warning}</span> : null}
        </div>
      ) : null}

      {snippet ? (
        <div className="overflow-hidden rounded-md border border-hairline bg-canvas">
          <div className="flex items-center justify-between gap-2 border-b border-hairline bg-elevated px-3 py-1.5">
            <span className="font-medium text-muted text-xs">
              tunnel/nodes.txt snippet (read-only helper for 192.168.31.37)
            </span>
            <Button
              tone="ghost"
              className="h-7 px-2 text-xs"
              aria-label={copied ? "Snippet copied" : "Copy snippet"}
              onClick={() => void copySnippet()}
            >
              {copied ? (
                <>
                  <Check aria-hidden="true" className="size-3.5 text-ok" />
                  <span className="text-ok">Copied</span>
                </>
              ) : (
                <>
                  <Copy aria-hidden="true" className="size-3.5" />
                  Copy snippet
                </>
              )}
            </Button>
          </div>
          <pre className="overflow-x-auto px-3 py-2 font-mono text-ink text-xs leading-5 tabular-nums">
            {snippet}
          </pre>
        </div>
      ) : null}
    </section>
  );
}
