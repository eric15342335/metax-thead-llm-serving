import { type FormEvent, useState } from "react";
import { toast } from "sonner";
import { errorText } from "../lib/api";
import { useJobs } from "../lib/jobs";
import { Button } from "./button";
import { Checkbox, Field, Input, PortInput, profileOptions, readNodeForm, Select } from "./fields";
import { Modal } from "./modal";

interface DeployDialogProps {
  profiles: string[];
  defaultProfile: string;
  ports: number[];
  addNode: (port: number, label: string) => Promise<void>;
  onClose: () => void;
}

export default function DeployDialog(props: DeployDialogProps) {
  const { profiles, defaultProfile, ports, addNode, onClose } = props;
  const { start } = useJobs();
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { port, label, data } = readNodeForm(event.currentTarget);
    setBusy(true);
    try {
      if (!ports.includes(port)) await addNode(port, label);
      onClose();
      await start({
        action: "deploy",
        port,
        profile: String(data.get("profile")),
        no_embed: !data.has("embed"),
      });
    } catch (err) {
      toast.error(`The node was not added: ${errorText(err)}`);
      setBusy(false);
    }
  }

  return (
    <Modal
      title="Deploy new"
      description="Registers the node if it is new, then runs deploy.sh on it."
      onClose={onClose}
    >
      <form onSubmit={submit} className="grid gap-4 p-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field id="deploy-port" label="SSH port">
            <PortInput id="deploy-port" placeholder="20001" />
          </Field>
          <Field id="deploy-label" label="Label">
            <Input id="deploy-label" name="label" maxLength={64} placeholder="Optional" />
          </Field>
        </div>
        <Field id="deploy-profile" label="Profile">
          <Select
            id="deploy-profile"
            name="profile"
            required
            defaultValue={defaultProfile}
            className="w-full font-mono"
            options={profileOptions(profiles)}
            placeholder="No profiles found"
          />
        </Field>
        <div className="flex min-h-9 items-center gap-2.5">
          <Checkbox id="deploy-embed" name="embed" defaultChecked />
          <label htmlFor="deploy-embed" className="cursor-pointer">
            Include embedding server
          </label>
        </div>
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" tone="primary" disabled={busy}>
            Start deploy
          </Button>
        </div>
      </form>
    </Modal>
  );
}
