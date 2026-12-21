import * as Menu from "@radix-ui/react-dropdown-menu";
import { Check, Monitor, Moon, PanelLeft, Search, Sun } from "lucide-react";
import { useJobs } from "../lib/jobs";
import { THEMES, type Theme } from "../lib/theme";
import { Button } from "./button";

const ICONS = { light: Sun, dark: Moon, system: Monitor };
const SHORTCUT = /Mac|iPhone|iPad/.test(navigator.userAgent) ? "⌘K" : "Ctrl+K";

interface TopBarProps {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  railOpen: boolean;
  onToggleRail: () => void;
  onSearch: () => void;
  onDeploy: () => void;
  onRefresh: () => void;
  canRefresh: boolean;
}

export function TopBar(props: TopBarProps) {
  const { jobs, open, setOpen } = useJobs();
  const running = jobs.filter((job) => job.status === "running").length;
  return (
    <header className="flex flex-wrap items-center gap-2 border-b border-hairline bg-surface px-3 py-1.5">
      <Button
        tone="ghost"
        className="size-8 px-0 md:hidden"
        aria-label="Nodes"
        aria-expanded={props.railOpen}
        onClick={props.onToggleRail}
      >
        <PanelLeft aria-hidden="true" className="size-4" />
      </Button>
      <div className="mr-auto font-semibold text-sm tracking-tight">C550 control plane</div>
      <Button
        tone="ghost"
        className="border border-hairline-strong bg-elevated text-muted hover:text-ink"
        aria-keyshortcuts="Control+K Meta+K"
        onClick={props.onSearch}
      >
        <Search aria-hidden="true" className="size-3.5" />
        Search
        <kbd className="hidden rounded border border-hairline bg-surface px-1 font-mono text-[10px] text-muted sm:inline">
          {SHORTCUT}
        </kbd>
      </Button>
      <Button onClick={props.onRefresh} disabled={!props.canRefresh}>
        Refresh all
      </Button>
      <Button tone="primary" onClick={props.onDeploy}>
        Deploy new
      </Button>
      <Button aria-expanded={open} onClick={() => setOpen(!open)}>
        Jobs
        {running > 0 && <span className="text-warn tabular-nums">{running} running</span>}
      </Button>
      <ThemeMenu theme={props.theme} setTheme={props.setTheme} />
    </header>
  );
}

function ThemeMenu({ theme, setTheme }: Pick<TopBarProps, "theme" | "setTheme">) {
  const Icon = ICONS[theme];
  return (
    <Menu.Root>
      <Menu.Trigger asChild>
        <Button tone="ghost" className="size-8 px-0" aria-label="Theme">
          <Icon aria-hidden="true" className="size-4" />
        </Button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content
          align="end"
          sideOffset={4}
          className="z-50 min-w-36 rounded-md border bg-surface p-1"
        >
          <Menu.RadioGroup value={theme}>
            {THEMES.map((option) => {
              const OptionIcon = ICONS[option];
              return (
                <Menu.RadioItem
                  key={option}
                  value={option}
                  onSelect={() => setTheme(option)}
                  className="flex h-8 cursor-pointer items-center gap-2 rounded px-2 capitalize outline-none data-highlighted:bg-subtle"
                >
                  <OptionIcon aria-hidden="true" className="size-4 text-muted" />
                  {option}
                  <Menu.ItemIndicator className="ml-auto">
                    <Check aria-hidden="true" className="size-4" />
                  </Menu.ItemIndicator>
                </Menu.RadioItem>
              );
            })}
          </Menu.RadioGroup>
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}
