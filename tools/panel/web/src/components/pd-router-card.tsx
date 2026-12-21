import { ArrowRight, Check, Copy } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { api, errorText, type PanelNode } from "../lib/api";
import { copyText } from "../lib/clipboard";
import type { Statuses } from "../lib/fleet";
import { Button } from "./button";
import { Checkbox, Field, Select } from "./fields";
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

/** "node-1 (20001, 172.20.25.40)": the label, then the SSH port and the eth0 address. */
function nodeName(node: PanelNode, statuses: Statuses) {
  const ip = statuses[node.port]?.eth0_ip;
  return `${node.label} (${node.port}${ip ? `, ${ip}` : ""})`;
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
    // A node that is no longer a prefill node cannot host the router, so fall back to the first.
    if (prefillCandidates.some((node) => node.port === prefillPort)) return;
    setPrefillPort(prefillCandidates[0]?.port ?? "");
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
  const policyChanged = Boolean(
    activePolicy && selectedDecode.length > 0 && activePolicy !== policy,
  );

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
    <section aria-label="PD Router" className="glass grid gap-4 p-4">
      <div className="grid gap-1">
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="font-semibold text-base">PD Router</h2>
          <div aria-live="polite" className="flex flex-wrap items-center gap-2">
            {router ? (
              <Badge level={router.healthy ? "ok" : router.running ? "warn" : "err"}>
                {router.healthy ? "healthy" : router.running ? "unhealthy" : "stopped"}
              </Badge>
            ) : null}
            {router?.decode_urls?.length ? (
              <span className="font-mono text-muted text-xs [overflow-wrap:anywhere]">
                active: {router.decode_urls.join(", ")}
              </span>
            ) : null}
          </div>
        </div>
        <p className="text-muted">
          Reconfigures pd-router on the P node to route to the checked D nodes, without restarting
          GPU workers.
        </p>
      </div>

      <div className="flex flex-wrap items-end gap-x-3 gap-y-4">
        <Field id="pd-prefill-select" label="Prefill node (P)" className="w-full sm:w-80">
          <Select
            id="pd-prefill-select"
            className="w-full font-mono text-sm"
            value={prefillPort === "" ? "" : String(prefillPort)}
            onValueChange={(next) => setPrefillPort(Number(next))}
            placeholder={
              prefillCandidates.length ? "Select P node" : "No prefill (P) nodes detected"
            }
            // Only prefill nodes can host the router; D and Agg nodes are never offered here.
            options={prefillCandidates.map((node) => ({
              value: String(node.port),
              label: nodeName(node, statuses),
            }))}
          />
        </Field>

        {/* The policy sits on the P to D link it governs. */}
        <div className="flex h-9 items-center gap-2">
          <Pill level={policyChanged ? "warn" : "info"}>
            {`Policy: ${policy} (${decodeCountLabel})`}
          </Pill>
          <ArrowRight aria-hidden="true" className="hidden size-5 text-muted lg:block" />
        </div>

        <fieldset className="grid min-w-0 flex-1 basis-64 gap-1">
          <legend className="mb-1 font-medium text-muted text-xs">Decode nodes (D)</legend>
          <div className="flex min-h-9 flex-wrap items-center gap-2">
            {decodeCandidates.length === 0 ? (
              <span className="text-muted">No active decode nodes detected</span>
            ) : (
              decodeCandidates.map((node) => {
                const id = `pd-decode-${node.port}`;
                return (
                  <span
                    key={node.port}
                    className="inline-flex h-9 items-center gap-2 border border-hairline-strong bg-field px-2.5 transition-colors hover:border-accent-line has-data-[state=checked]:border-accent-line has-data-[state=checked]:bg-accent-soft"
                  >
                    <Checkbox
                      id={id}
                      checked={selectedDecode.includes(node.port)}
                      onCheckedChange={() => toggleDecode(node.port)}
                    />
                    <label
                      htmlFor={id}
                      className="cursor-pointer whitespace-nowrap font-mono text-ink text-sm"
                    >
                      {nodeName(node, statuses)}
                    </label>
                  </span>
                );
              })
            )}
          </div>
        </fieldset>

        <Button
          tone="primary"
          className="ml-auto"
          disabled={applying || prefillPort === "" || selectedDecode.length === 0}
          onClick={() => void apply()}
        >
          {buttonLabel}
        </Button>
      </div>

      {policyChanged || aggCount > 0 ? (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-muted">
          {policyChanged ? (
            <span className="inline-flex items-center gap-1.5 font-mono text-warn text-xs">
              {`Policy change: ${activePolicy}`}
              <ArrowRight aria-hidden="true" className="size-3.5" />
              <span className="sr-only">to</span>
              {policy}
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
        <p role="alert" className="border border-err-line bg-err-soft px-3 py-2 text-err">
          {error}
        </p>
      ) : null}

      {result ? (
        <div aria-live="polite" className="border border-ok-line bg-ok-soft px-3 py-2 text-ink">
          <span className="font-semibold text-ok">
            {`Applied ${result.decode_urls.join(", ")} (${result.decode_policy}).`}
          </span>{" "}
          {result.warning ? <span className="text-muted">{result.warning}</span> : null}
        </div>
      ) : null}

      {snippet ? (
        <div className="border border-hairline bg-field">
          <div className="flex items-center justify-between gap-2 border-hairline border-b px-3 py-1">
            <span className="font-medium text-muted text-xs">
              tunnel/nodes.txt snippet (read-only helper for 192.168.31.37)
            </span>
            <Button
              tone="ghost"
              size="sm"
              aria-label={copied ? "Snippet copied" : "Copy snippet"}
              onClick={() => void copySnippet()}
            >
              {copied ? (
                <>
                  <Check aria-hidden="true" className="size-4 text-ok-mark" />
                  <span className="text-ok">Copied</span>
                </>
              ) : (
                <>
                  <Copy aria-hidden="true" className="size-4" />
                  Copy snippet
                </>
              )}
            </Button>
          </div>
          <pre className="overflow-x-auto px-3 py-2 font-mono text-ink text-xs leading-5">
            {snippet}
          </pre>
        </div>
      ) : null}
    </section>
  );
}
