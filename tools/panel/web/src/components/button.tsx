import { type ComponentProps, useEffect, useState } from "react";
import { cn } from "../lib/cn";

const TONES = {
  plain: "border-hairline-strong bg-field text-ink hover:border-accent-line hover:bg-accent-soft",
  primary:
    "border-accent bg-accent font-semibold text-on-accent shadow-[inset_0_1px_0_rgb(255_255_255/0.25)] hover:brightness-110",
  danger: "border-hairline-strong bg-field text-err hover:border-err-line hover:bg-err-soft",
  confirm: "border-err-mark bg-err-soft font-semibold text-err",
  ghost: "border-transparent text-ink hover:border-hairline hover:bg-subtle",
};

export interface ButtonProps extends ComponentProps<"button"> {
  tone?: keyof typeof TONES;
}

export function Button({ tone = "plain", className, ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap border px-3 font-medium text-[13px] transition-[background-color,border-color,color,filter] duration-150 disabled:cursor-not-allowed disabled:border-hairline disabled:bg-transparent disabled:text-muted disabled:shadow-none disabled:brightness-100",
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
