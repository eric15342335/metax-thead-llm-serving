import { Tooltip } from "radix-ui";
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { Toaster } from "sonner";
import { FleetView } from "./components/fleet-view";
import { NodeRail } from "./components/node-rail";
import { Notice } from "./components/status";
import { TopBar } from "./components/top-bar";
import { useFleet } from "./lib/fleet";
import { JobsProvider, useJobs } from "./lib/jobs";
import { TABS, type TabId } from "./lib/tabs";
import { useTheme } from "./lib/theme";

const NodeView = lazy(() => import("./components/node-view"));
const JobsDrawer = lazy(() => import("./components/jobs-drawer"));
const DeployDialog = lazy(() => import("./components/deploy-dialog"));
const CommandPalette = lazy(() => import("./components/command-palette"));

export function App() {
  return (
    <JobsProvider>
      <Tooltip.Provider delayDuration={300}>
        <Panel />
      </Tooltip.Provider>
    </JobsProvider>
  );
}

function Panel() {
  const { theme, dark, setTheme } = useTheme();
  const [refreshMs, setRefreshMs] = useState<number | false>(false);
  const fleet = useFleet(refreshMs);
  const jobs = useJobs();
  const [selected, setSelected] = useState<number | null>(null);
  const [tab, setTab] = useState<TabId>("overview");
  const [chosenProfiles, setChosenProfiles] = useState<Record<number, string>>({});
  const [dialog, setDialog] = useState<"deploy" | "search" | null>(null);
  const [railOpen, setRailOpen] = useState(false);

  const { nodes, statuses } = fleet;
  const node = nodes.find((item) => item.port === selected);
  const profiles = fleet.config?.profiles ?? [];
  const fallback = fleet.config?.default_model ?? "";
  const defaultProfile = profiles.includes(fallback) ? fallback : (profiles[0] ?? "");
  // A node's actions default to the profile it is running now, not the first one in the list.
  const runningProfile = node ? statuses[node.port]?.sglang?.profile : undefined;
  const profile =
    [node && chosenProfiles[node.port], runningProfile].find(
      (name): name is string => !!name && profiles.includes(name),
    ) ?? defaultProfile;
  const setProfile = (name: string) =>
    node && setChosenProfiles((old) => ({ ...old, [node.port]: name }));

  const select = useCallback((port: number | null, nextTab?: TabId) => {
    setSelected(port);
    if (nextTab) setTab(nextTab);
    setRailOpen(false);
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key.toLowerCase() !== "k" || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      setDialog((open) => (open === "search" ? null : "search"));
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const closeDialog = () => setDialog(null);

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <TopBar
        theme={theme}
        setTheme={setTheme}
        railOpen={railOpen}
        onToggleRail={() => setRailOpen(!railOpen)}
        onSearch={() => setDialog("search")}
        onDeploy={() => setDialog("deploy")}
        onRefresh={fleet.refreshAll}
        canRefresh={nodes.length > 0 && !fleet.refreshing}
        location={node ? [node.label, TABS.find((item) => item.id === tab)?.label ?? ""] : []}
      />
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <NodeRail
          nodes={nodes}
          statuses={statuses}
          selected={selected}
          open={railOpen}
          onSelect={select}
          addNode={fleet.addNode}
          removeNode={fleet.removeNode}
        />
        <main className="flex min-w-0 flex-1 flex-col gap-4 overflow-y-auto p-4 md:p-6">
          {fleet.problem && <Notice>{fleet.problem}</Notice>}
          {node ? (
            <Suspense fallback={<p className="text-muted">Loading {node.label}</p>}>
              {/* The key drops half-confirmed actions when the node changes. */}
              <NodeView
                key={node.port}
                node={node}
                status={statuses[node.port]}
                tab={tab}
                setTab={setTab}
                profiles={profiles}
                profile={profile}
                setProfile={setProfile}
                runningProfile={runningProfile}
              />
            </Suspense>
          ) : (
            <FleetView
              nodes={nodes}
              loading={fleet.nodesLoading}
              statuses={statuses}
              refreshing={fleet.refreshing}
              updatedAt={fleet.updatedAt}
              refreshMs={refreshMs}
              setRefreshMs={setRefreshMs}
              onSelect={select}
            />
          )}
        </main>
      </div>
      <Suspense>{jobs.opened && <JobsDrawer dark={dark} />}</Suspense>
      <Suspense>
        {dialog === "deploy" && (
          <DeployDialog
            profiles={profiles}
            defaultProfile={defaultProfile}
            ports={nodes.map((item) => item.port)}
            addNode={fleet.addNode}
            onClose={closeDialog}
          />
        )}
        {dialog === "search" && (
          <CommandPalette
            nodes={nodes}
            selected={node}
            profile={profile}
            onSelect={select}
            onDeploy={() => setDialog("deploy")}
            setTheme={setTheme}
            onClose={closeDialog}
          />
        )}
      </Suspense>
      <Toaster theme={dark ? "dark" : "light"} position="top-center" closeButton />
    </div>
  );
}
