import { ACTIONS, type ActionId, actionLabel, nodePayload } from "../lib/actions";
import { useJobs } from "../lib/jobs";
import { Button, ConfirmButton } from "./button";

interface ActionButtonProps {
  action: ActionId;
  port: number;
  profile: string;
  className?: string;
}

export function ActionButton({ action, port, profile, className }: ActionButtonProps) {
  const { start } = useJobs();
  const { label, hint, confirm, tone } = ACTIONS[action];
  const run = () => void start(nodePayload(action, port, profile));
  if (!confirm)
    return (
      <Button tone={tone} className={className} onClick={run}>
        {label}
      </Button>
    );
  return (
    <ConfirmButton
      tone={tone}
      className={className}
      title={`${actionLabel(action)} on port ${port}?`}
      description={`${hint}.`}
      confirmLabel={confirm}
      onConfirm={run}
    >
      {label}
    </ConfirmButton>
  );
}
