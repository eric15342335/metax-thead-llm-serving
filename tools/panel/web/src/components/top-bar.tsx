import {
  Check,
  Monitor,
  Moon,
  PanelLeft,
  Plus,
  RefreshCw,
  Search,
  Sun,
  Terminal,
} from "lucide-react";
import { DropdownMenu as Menu, ToggleGroup } from "radix-ui";
import { useJobs } from "../lib/jobs";
import { SCALES, type Scale, THEMES, type Theme, useScale } from "../lib/theme";
import { Button } from "./button";
import { Tip } from "./tooltip";

const ICONS = { light: Sun, dark: Moon, system: Monitor };
const SHORTCUT = /Mac|iPhone|iPad/.test(navigator.userAgent) ? "Cmd+K" : "Ctrl+K";

interface TopBarProps {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  railOpen: boolean;
  onToggleRail: () => void;
  onSearch: () => void;
  onDeploy: () => void;
  onRefresh: () => void;
  canRefresh: boolean;
  /** Where the main view is, as breadcrumb parts after the fleet. */
  location: string[];
}

export function TopBar(props: TopBarProps) {
  const { jobs, open, setOpen } = useJobs();
  const running = jobs.filter((job) => job.status === "running").length;
  return (
    <header className="glass-strong relative z-20 flex flex-wrap items-center gap-2 border-x-0 border-t-0 px-3 py-2">
      <Button
        tone="ghost"
        size="icon"
        className="md:hidden"
        aria-label="Nodes"
        aria-expanded={props.railOpen}
        onClick={props.onToggleRail}
      >
        <PanelLeft aria-hidden="true" className="size-4" />
      </Button>
      <div className="flex min-w-0 items-center gap-3">
        <BrandMark />
        <div className="flex min-w-0 items-baseline gap-2">
          <span className="font-mono font-semibold text-base tracking-tight">C550</span>
          <span className="hidden text-muted 2xl:inline">control plane</span>
        </div>
        <nav aria-label="Breadcrumb" className="hidden min-w-0 lg:block">
          <ol className="flex items-center gap-1.5 text-muted">
            {["Fleet", ...props.location].map((part, index, all) => (
              <li key={part} className="flex min-w-0 items-center gap-1.5">
                <span aria-hidden="true" className="text-hairline-strong">
                  /
                </span>
                <span
                  aria-current={index === all.length - 1 ? "page" : undefined}
                  className="truncate aria-[current=page]:font-medium aria-[current=page]:text-ink"
                >
                  {part}
                </span>
              </li>
            ))}
          </ol>
        </nav>
      </div>
      <Button
        tone="plain"
        className="ml-auto w-9 justify-start px-0 text-muted sm:w-60 sm:px-3 2xl:w-72"
        aria-keyshortcuts="Control+K Meta+K"
        onClick={props.onSearch}
      >
        <Search aria-hidden="true" className="mx-auto size-4 sm:mx-0" />
        <span className="sr-only sm:not-sr-only">
          <span className="whitespace-nowrap">Find a node or action</span>
        </span>
        <kbd className="ml-auto hidden border border-hairline-strong px-1.5 font-mono text-ink text-xs sm:inline">
          {SHORTCUT}
        </kbd>
      </Button>
      <Button onClick={props.onRefresh} disabled={!props.canRefresh}>
        <RefreshCw aria-hidden="true" className="size-4" />
        <span className="sr-only md:not-sr-only">Refresh all</span>
      </Button>
      <Button aria-expanded={open} onClick={() => setOpen(!open)}>
        <Terminal aria-hidden="true" className="size-4" />
        Jobs
        {running > 0 && (
          <span className="border border-warn-line bg-warn-soft px-1.5 font-mono text-warn text-xs">
            {running} running
          </span>
        )}
      </Button>
      <Button tone="primary" onClick={props.onDeploy}>
        <Plus aria-hidden="true" className="size-4" />
        Deploy new
      </Button>
      <ScaleToggle />
      <ThemeMenu theme={props.theme} setTheme={props.setTheme} />
    </header>
  );
}

/** A rack of four GPU slots, the fourth lit: the panel's one decorative mark. */
function BrandMark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" className="size-5 shrink-0">
      <rect x="0.5" y="0.5" width="19" height="19" fill="none" stroke="var(--hairline-strong)" />
      <rect x="3" y="3" width="6" height="6" fill="var(--slate-a8)" />
      <rect x="11" y="3" width="6" height="6" fill="var(--slate-a8)" />
      <rect x="3" y="11" width="6" height="6" fill="var(--slate-a8)" />
      <rect x="11" y="11" width="6" height="6" fill="var(--accent)" />
    </svg>
  );
}

const SCALE_LABELS: Record<Scale, [label: string, size: string]> = {
  compact: ["Compact text", "text-[0.75rem]"],
  default: ["Default text", "text-[0.9375rem]"],
  large: ["Large text", "text-[1.125rem]"],
};

/** Three sizes of the letter A; index.css scales the whole panel from the root font size. */
function ScaleToggle() {
  const { scale, setScale } = useScale();
  return (
    <ToggleGroup.Root
      type="single"
      aria-label="Text size"
      value={scale}
      onValueChange={(value) => value && setScale(value as Scale)}
      className="hidden h-9 border border-hairline-strong bg-field lg:flex"
    >
      {SCALES.map((option) => {
        const [label, size] = SCALE_LABELS[option];
        return (
          <Tip key={option} content={label}>
            <ToggleGroup.Item
              value={option}
              aria-label={label}
              className={`w-8 font-semibold text-muted leading-none transition-colors hover:bg-accent-soft hover:text-ink data-[state=on]:bg-accent-soft data-[state=on]:text-ink ${size}`}
            >
              A
            </ToggleGroup.Item>
          </Tip>
        );
      })}
    </ToggleGroup.Root>
  );
}

function ThemeMenu({ theme, setTheme }: Pick<TopBarProps, "theme" | "setTheme">) {
  const Icon = ICONS[theme];
  return (
    <Menu.Root>
      <Menu.Trigger asChild>
        <Button tone="ghost" size="icon" aria-label="Theme">
          <Icon aria-hidden="true" className="size-4" />
        </Button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content align="end" sideOffset={6} className="glass-strong z-50 min-w-40 p-1">
          <Menu.RadioGroup value={theme}>
            {THEMES.map((option) => {
              const OptionIcon = ICONS[option];
              return (
                <Menu.RadioItem
                  key={option}
                  value={option}
                  onSelect={() => setTheme(option)}
                  className="flex h-9 cursor-pointer items-center gap-2 px-2 capitalize outline-none data-highlighted:bg-accent-soft"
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
