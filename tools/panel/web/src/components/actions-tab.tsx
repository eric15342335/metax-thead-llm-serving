import { ACTION_GROUPS, ACTIONS } from "../lib/actions";
import { ActionButton } from "./action-button";
import { Field, ProfileOptions, Select } from "./fields";
import { Pill } from "./status";

interface ActionsTabProps {
  port: number;
  profiles: string[];
  profile: string;
  setProfile: (profile: string) => void;
  /** The profile the node's live server was launched with, if dsctl recorded one. */
  runningProfile: string | null | undefined;
}

function ProfileState({
  profile,
  running,
  listed,
}: {
  profile: string;
  running: string | null | undefined;
  listed: boolean;
}) {
  if (!running)
    return <p className="text-muted">No dsctl launch record, so there is no running profile.</p>;
  if (!listed)
    return (
      <p className="text-muted">
        Running <span className="font-mono text-ink">{running}</span>, which is not in the profile
        list.
      </p>
    );
  if (running === profile)
    return (
      <p className="flex flex-wrap items-center gap-2 text-muted">
        <Pill level="ok">Matches running</Pill>
        The node runs this profile now.
      </p>
    );
  return (
    <p className="flex flex-wrap items-center gap-2 text-muted">
      <Pill level="warn">Differs from running</Pill>
      <span>
        The node runs <span className="font-mono text-ink">{running}</span>. Start or restart
        switches it.
      </span>
    </p>
  );
}

export function ActionsTab({
  port,
  profiles,
  profile,
  setProfile,
  runningProfile,
}: ActionsTabProps) {
  return (
    <div className="grid max-w-4xl grid-cols-1 gap-5">
      <section aria-label="Launch profile" className="glass grid gap-2 p-4">
        <Field id="node-profile" label="Profile">
          <Select
            id="node-profile"
            className="w-full max-w-xl font-mono"
            value={profile}
            onChange={(event) => setProfile(event.target.value)}
          >
            <ProfileOptions profiles={profiles} />
          </Select>
        </Field>
        <div aria-live="polite">
          <ProfileState
            profile={profile}
            running={runningProfile}
            listed={!!runningProfile && profiles.includes(runningProfile)}
          />
        </div>
        <p className="text-muted text-xs">
          Used by push, stage, start, restart, test and full deploy.
        </p>
      </section>
      {ACTION_GROUPS.map(({ title, actions }) => (
        <section key={title} aria-label={title} className="grid gap-2">
          <h2 className="font-semibold">{title}</h2>
          <ul className="glass">
            {actions.map((action) => (
              <li
                key={action}
                className="flex items-center justify-between gap-4 border-hairline border-b px-4 py-2 last:border-0"
              >
                <span className="text-muted">{ACTIONS[action].hint}</span>
                <ActionButton action={action} port={port} profile={profile} className="w-40" />
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
