import {
  amber,
  amberDark,
  crimson,
  crimsonDark,
  cyan,
  cyanDark,
  iris,
  irisDark,
  jade,
  jadeDark,
  slate,
  slateDark,
} from "@radix-ui/colors";
import { FitAddon } from "@xterm/addon-fit";
import { Terminal } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";
import { useEffect, useRef } from "react";
import type { JobLog } from "../lib/job-logs";

// The same Radix steps as the CSS tokens; xterm draws on a canvas, so it needs the values.
const THEMES = {
  light: {
    background: slate.slate1,
    foreground: slate.slate12,
    cursor: slate.slate1,
    selectionBackground: iris.iris5,
    green: jade.jade12,
    yellow: amber.amber12,
    red: crimson.crimson12,
    blue: cyan.cyan12,
    white: slate.slate11,
    brightWhite: slate.slate12,
  },
  dark: {
    background: slateDark.slate1,
    foreground: slateDark.slate12,
    cursor: slateDark.slate1,
    selectionBackground: irisDark.iris6,
    green: jadeDark.jade11,
    yellow: amberDark.amber11,
    red: crimsonDark.crimson11,
    blue: cyanDark.cyan11,
    white: slateDark.slate11,
    brightWhite: slateDark.slate12,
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
      fontSize: 13,
      minimumContrastRatio: 4.5,
      fontFamily: '"JetBrains Mono Variable", "Cascadia Mono", Consolas, monospace',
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
