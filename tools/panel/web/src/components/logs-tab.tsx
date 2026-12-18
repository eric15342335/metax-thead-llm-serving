import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api, type LogTail } from "../lib/api";
import { copyText } from "../lib/clipboard";
import { fmtNum } from "../lib/format";
import { ActionButton } from "./action-button";
import { Button } from "./button";
import { Field, Input, OutputText, Select } from "./fields";
import { Notice } from "./status";

const LINE_COUNTS = [150, 500, 1000];

export function LogsTab({ port, profile }: { port: number; profile: string }) {
  const [count, setCount] = useState(150);
  const [filter, setFilter] = useState("");
  const tail = useQuery({
    queryKey: ["log-tail", port, count],
    queryFn: () => api<LogTail>(`/api/log-tail?port=${port}&lines=${count}`),
  });
  const { data } = tail;
  const text = useMemo(() => {
    const needle = filter.toLowerCase();
    return (data?.lines ?? []).filter((line) => line.toLowerCase().includes(needle)).join("\n");
  }, [data, filter]);
  const problem = tail.error?.message ?? data?.error;

  return (
    <div className="grid grid-cols-1 gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-auto font-semibold">Server log tail</h2>
        <ActionButton action="pull_logs_dry" port={port} profile={profile} />
        <ActionButton action="pull_logs_apply" port={port} profile={profile} />
        <Button disabled={tail.isFetching} onClick={() => void tail.refetch()}>
          Refresh tail
        </Button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          type="search"
          aria-label="Filter lines"
          placeholder="Filter lines"
          className="w-full sm:w-72"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
        <Field id="line-count" label="Lines" className="flex items-center gap-2 text-muted">
          <Select
            id="line-count"
            value={count}
            onChange={(event) => setCount(Number(event.target.value))}
          >
            {LINE_COUNTS.map((lines) => (
              <option key={lines}>{lines}</option>
            ))}
          </Select>
        </Field>
        <Button disabled={!text} onClick={() => void copyText(text, "log lines")}>
          Copy
        </Button>
      </div>
      {problem && <Notice>{`The log could not be read: ${problem}`}</Notice>}
      {tail.isPending && <p className="text-muted">Reading the newest sglang log</p>}
      {data && !problem && (
        <>
          <p className="break-all font-mono text-muted text-xs">
            {data.log} ({fmtNum(data.size_bytes)} bytes, {data.mtime_utc})
          </p>
          <OutputText
            label="Server log tail"
            text={text || (filter ? "No lines match the filter." : "The log is empty.")}
            className="h-[60vh]"
          />
        </>
      )}
    </div>
  );
}
