import type { ComponentProps, ReactNode } from "react";
import { cn } from "../lib/cn";

const CONTROL =
  "h-9 border border-hairline-strong bg-field px-2.5 text-ink placeholder:text-muted transition-colors hover:border-accent-line";

interface FieldProps {
  /** The id of the control inside. */
  id: string;
  label: string;
  className?: string;
  children: ReactNode;
}

export function Field({ id, label, className, children }: FieldProps) {
  return (
    <div className={cn("grid gap-1", className)}>
      <label htmlFor={id} className="font-medium text-muted text-xs">
        {label}
      </label>
      {children}
    </div>
  );
}

export function Input({ className, ...props }: ComponentProps<"input">) {
  return <input className={cn(CONTROL, className)} {...props} />;
}

export function Select({ className, ...props }: ComponentProps<"select">) {
  return <select className={cn(CONTROL, "pr-8", className)} {...props} />;
}

export function PortInput(props: ComponentProps<"input">) {
  return (
    <Input
      type="number"
      name="port"
      min={1}
      max={65535}
      required
      className="w-full font-mono"
      {...props}
    />
  );
}

export function ProfileOptions({ profiles }: { profiles: string[] }) {
  return profiles.map((profile) => <option key={profile}>{profile}</option>);
}

interface OutputTextProps {
  label: string;
  text: string;
  className?: string;
}

/** Read-only output. A textarea scrolls and selects from the keyboard without extra work. */
export function OutputText({ label, text, className }: OutputTextProps) {
  return (
    <textarea
      readOnly
      aria-label={label}
      spellCheck={false}
      value={text}
      className={cn(
        "block w-full resize-none overflow-auto whitespace-pre-wrap break-all border border-hairline bg-field p-3 font-mono text-ink text-xs leading-5",
        className,
      )}
    />
  );
}

/** Reads the port and label fields that the add and deploy forms share. */
export function readNodeForm(form: HTMLFormElement) {
  const data = new FormData(form);
  return { port: Number(data.get("port")), label: String(data.get("label") ?? "").trim(), data };
}
