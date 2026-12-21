import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { api, errorText, type PanelNode } from "../lib/api";
import { copyText } from "../lib/clipboard";
import type { Statuses } from "../lib/fleet";
import { Button } from "./button";
import { Field, Select } from "./fields";
import { Badge } from "./status";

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

export function roleBadge(role: string | null | undefined): [level: "ok" | "warn" | "unknown", text: string] {
  if (role === "prefill") return ["ok", "P"];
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

  const [prefillPort, setPrefillPort] = useState<number | "">("");
  const [selectedDecode, setSelectedDecode] = useState<number[]>([]);
  const [applying, setApplying] = useState(false);
  const [result, setResult] = useState<PdRouterApplyResult | null>(null);
  const [error, setError] = useState("");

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

  const policy = selectedDecode.length >= 2 ? "power_of_two" : "round_robin";
  const activePrefill = prefillPort === "" ? null : statuses[prefillPort];
  const router = activePrefill?.pd_router;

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

  return (
    <section
      aria-label="PD Router"
      className="grid gap-3 rounded-lg border border-hairline bg-surface p-4"
    >
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="font-semibold text-base">PD Router</h2>
        {router ? (
          <Badge level={router.healthy ? "ok" : router.running ? "warn" : "err"}>
            {router.healthy ? "healthy" : router.running ? "unhealthy" : "stopped"}
          </Badge>
        ) : null}
        <span className="font-mono text-muted text-xs">
          decode-policy: {policy}
        </span>
        {router?.decode_urls?.length ? (
          <span className="font-mono text-muted text-xs">
            active: {router.decode_urls.join(", ")}
          </span>
        ) : null}
      </div>

      <div className="flex flex-wrap items-end gap-4">
        <Field id="pd-prefill-select" label="Prefill node (P)">
          <Select
            id="pd-prefill-select"
            value={String(prefillPort)}
            onChange={(e) => setPrefillPort(e.target.value ? Number(e.target.value) : "")}
          >
            <option value="">Select P node</option>
            {nodes.map((node) => {
              const st = statuses[node.port];
              return (
                <option key={node.port} value={node.port}>
                  {node.label} ({node.port}) {st?.eth0_ip ? `— ${st.eth0_ip}` : ""}
                </option>
              );
            })}
          </Select>
        </Field>

        <fieldset className="flex flex-wrap items-center gap-3">
          <legend className="mb-1 text-muted text-xs">Decode nodes (D)</legend>
          {decodeCandidates.length === 0 ? (
            <span className="text-muted text-xs">No active decode nodes detected</span>
          ) : (
            decodeCandidates.map((node) => {
              const st = statuses[node.port];
              return (
                <label
                  key={node.port}
                  className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-xs"
                >
                  <input
                    type="checkbox"
                    checked={selectedDecode.includes(node.port)}
                    onChange={() => toggleDecode(node.port)}
                  />
                  <span>
                    {node.label} ({node.port}
                    {st?.eth0_ip ? ` ${st.eth0_ip}` : ""})
                  </span>
                </label>
              );
            })
          )}
        </fieldset>

        <Button
          disabled={applying || prefillPort === "" || selectedDecode.length === 0}
          onClick={() => void apply()}
        >
          {applying ? "Applying..." : "Apply PD Router"}
        </Button>
      </div>

      {error ? (
        <p role="alert" className="text-err text-xs">
          {error}
        </p>
      ) : null}

      {result ? (
        <p className="text-muted text-xs">
          Applied {result.decode_urls.join(", ")} ({result.decode_policy}). {result.warning}
        </p>
      ) : null}

      {snippet ? (
        <div className="flex flex-wrap items-start gap-2 border-hairline border-t pt-2">
          <div className="grid gap-1">
            <span className="text-muted text-xs">
              tunnel/nodes.txt snippet (read-only helper for 192.168.31.37)
            </span>
            <pre className="rounded bg-canvas px-2 py-1 font-mono text-xs">{snippet}</pre>
          </div>
          <Button onClick={() => void copyText(snippet, "tunnel/nodes.txt snippet")}>
            Copy snippet
          </Button>
        </div>
      ) : null}
    </section>
  );
}
