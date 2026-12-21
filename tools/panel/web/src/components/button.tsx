import { type ComponentProps, useEffect, useState } from "react";
import { cn } from "../lib/cn";

const TONES = {
  plain:
    "border-hairline-strong bg-elevated text-ink hover:bg-subtle",
  primary:
    "border-accent bg-accent font-medium text-on-accent hover:brightness-110",
  danger:
    "border-hairline-strong bg-elevated text-err hover:border-err hover:bg-err-soft",
  confirm:
    "border-err bg-err-soft font-medium text-err",
  ghost:
    "border-transparent text-ink hover:bg-subtle",
};

export interface ButtonProps extends ComponentProps<"button"> {
  tone?: keyof typeof TONES;
}

export function Button({ tone = "plain", className, ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex h-8 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-md border px-3 font-medium text-[13px] transition-colors disabled:cursor-not-allowed disabled:opacity-50",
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
