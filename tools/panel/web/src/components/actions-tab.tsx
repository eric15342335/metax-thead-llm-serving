import { ACTION_GROUPS, ACTIONS } from "../lib/actions";
import { ActionButton } from "./action-button";
import { Field, ProfileOptions, Select } from "./fields";

interface ActionsTabProps {
  port: number;
  profiles: string[];
  profile: string;
  setProfile: (profile: string) => void;
}

export function ActionsTab({ port, profiles, profile, setProfile }: ActionsTabProps) {
  return (
    <div className="grid max-w-3xl grid-cols-1 gap-6">
      <div className="grid gap-1">
        <Field id="node-profile" label="Profile" className="flex flex-wrap items-center gap-2">
          <Select
            id="node-profile"
            className="min-w-0 max-w-full font-mono"
            value={profile}
            onChange={(event) => setProfile(event.target.value)}
          >
            <ProfileOptions profiles={profiles} />
          </Select>
        </Field>
        <p className="text-muted">Used by push, stage, start, restart, test and full deploy.</p>
      </div>
      {ACTION_GROUPS.map(({ title, actions }) => (
        <section key={title} aria-label={title} className="grid gap-2">
          <h2 className="font-semibold">{title}</h2>
          <ul className="rounded-md border bg-surface">
            {actions.map((action) => (
              <li
                key={action}
                className="flex items-center justify-between gap-4 border-b px-3 py-2 last:border-0"
              >
                <span className="text-muted">{ACTIONS[action].hint}</span>
                <ActionButton action={action} port={port} profile={profile} className="w-36" />
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
