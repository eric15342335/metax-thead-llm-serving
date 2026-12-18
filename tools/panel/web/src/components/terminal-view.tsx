import { FitAddon } from "@xterm/addon-fit";
import { Terminal } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";
import { useEffect, useRef } from "react";
import type { JobLog } from "../lib/job-logs";

const THEMES = {
  light: {
    background: "#ffffff",
    foreground: "#14181f",
    cursor: "#ffffff",
    selectionBackground: "#c9d8e6",
    green: "#17702f",
    yellow: "#855600",
    red: "#b42318",
    blue: "#1e4e79",
    white: "#525b69",
    brightWhite: "#14181f",
  },
  dark: {
    background: "#11161f",
    foreground: "#e6edf3",
    cursor: "#11161f",
    selectionBackground: "#2b4a6b",
  },
};

export default function TerminalView({ log, dark }: { log: JobLog; dark: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const terminal = useRef<Terminal>(null);
  const drawn = useRef({ epoch: -1, lines: 0 });

  useEffect(() => {
    if (!host.current) return;
    const term = new Terminal({
      disableStdin: true,
      convertEol: true,
      screenReaderMode: true,
      scrollback: 5000,
      fontSize: 12,
      minimumContrastRatio: 4.5,
      fontFamily: '"JetBrains Mono", "Cascadia Mono", Consolas, monospace',
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host.current);
    terminal.current = term;
    drawn.current = { epoch: -1, lines: 0 };
    const observer = new ResizeObserver(() => fit.fit());
    observer.observe(host.current);
    return () => {
      observer.disconnect();
      term.dispose();
    };
  }, []);

  useEffect(() => {
    if (terminal.current) terminal.current.options.theme = dark ? THEMES.dark : THEMES.light;
  }, [dark]);

  useEffect(() => {
    const term = terminal.current;
    if (!term) return;
    if (drawn.current.epoch !== log.epoch) {
      term.reset();
      drawn.current = { epoch: log.epoch, lines: 0 };
    }
    const fresh = log.lines.slice(Math.max(0, drawn.current.lines - log.dropped));
    if (fresh.length) term.write(`${fresh.join("\n")}\n`);
    drawn.current.lines = log.dropped + log.lines.length;
  }, [log]);

  return <div ref={host} className="min-h-0 flex-1 overflow-hidden py-2 pl-3" />;
}
