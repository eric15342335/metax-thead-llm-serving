import { type ComponentProps, useEffect, useState } from "react";
import { cn } from "../lib/cn";

const TONES = {
  plain: "bg-surface hover:bg-subtle",
  primary: "border-accent bg-accent text-on-accent hover:opacity-90",
  danger: "bg-surface text-err hover:bg-subtle",
  confirm: "border-err bg-surface font-medium text-err",
  ghost: "border-transparent hover:bg-subtle",
};

export interface ButtonProps extends ComponentProps<"button"> {
  tone?: keyof typeof TONES;
}

export function Button({ tone = "plain", className, ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex h-8 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-md border px-2.5 disabled:cursor-not-allowed disabled:opacity-60",
        TONES[tone],
        className,
      )}
      {...props}
    />
  );
}

export const CONFIRM_MS = 4000;

interface ConfirmButtonProps extends Omit<ButtonProps, "onClick"> {
  confirmLabel: string;
  onConfirm: () => void;
}

/** Asks for a second click, and forgets the first one after CONFIRM_MS. */
export function ConfirmButton({
  confirmLabel,
  onConfirm,
  tone,
  children,
  ...props
}: ConfirmButtonProps) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const timer = setTimeout(() => setArmed(false), CONFIRM_MS);
    return () => clearTimeout(timer);
  }, [armed]);
  return (
    <Button
      {...props}
      tone={armed ? "confirm" : tone}
      onClick={() => {
        setArmed(!armed);
        if (armed) onConfirm();
      }}
    >
      {armed ? confirmLabel : children}
    </Button>
  );
}
