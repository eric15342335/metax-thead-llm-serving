import { cva, type VariantProps } from "class-variance-authority";
import { AlertDialog } from "radix-ui";
import type { ComponentProps, ReactNode } from "react";
import { cn } from "../lib/cn";

export const buttonVariants = cva(
  "inline-flex shrink-0 items-center justify-center gap-1.5 whitespace-nowrap border font-medium transition-[background-color,border-color,color,filter] duration-150 disabled:cursor-not-allowed disabled:border-hairline disabled:bg-transparent disabled:text-muted disabled:shadow-none disabled:brightness-100",
  {
    variants: {
      tone: {
        plain:
          "border-hairline-strong bg-field text-ink hover:border-accent-line hover:bg-accent-soft",
        primary:
          "border-accent bg-accent font-semibold text-on-accent shadow-[inset_0_1px_0_rgb(255_255_255/0.25)] hover:brightness-110",
        danger: "border-hairline-strong bg-field text-err hover:border-err-line hover:bg-err-soft",
        confirm: "border-err-mark bg-err-soft font-semibold text-err hover:bg-err-line",
        ghost: "border-transparent text-ink hover:border-hairline hover:bg-subtle",
      },
      size: {
        md: "h-9 px-3",
        sm: "h-8 px-2.5 text-sm",
        icon: "size-9 px-0",
        "icon-sm": "size-8 px-0",
      },
    },
    defaultVariants: { tone: "plain", size: "md" },
  },
);

export interface ButtonProps
  extends ComponentProps<"button">,
    VariantProps<typeof buttonVariants> {}

export function Button({ tone, size, className, ...props }: ButtonProps) {
  return (
    <button type="button" className={cn(buttonVariants({ tone, size }), className)} {...props} />
  );
}

interface ConfirmDialogProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** The question the dialog asks, such as "Restart node-1?". */
  title: string;
  description: string;
  confirmLabel: string;
  onConfirm: () => void;
  /** The button that opens the dialog; leave it out to control `open` from outside. */
  trigger?: ReactNode;
}

/** A blocking yes-or-no question for a disruptive action; Cancel has the first focus. */
export function ConfirmDialog(props: ConfirmDialogProps) {
  const { open, onOpenChange, title, description, confirmLabel, onConfirm, trigger } = props;
  return (
    <AlertDialog.Root open={open} onOpenChange={onOpenChange}>
      {trigger && <AlertDialog.Trigger asChild>{trigger}</AlertDialog.Trigger>}
      <AlertDialog.Portal>
        <AlertDialog.Overlay className="fixed inset-0 z-50 bg-(--slate-a8) backdrop-blur-[2px]" />
        <AlertDialog.Content className="glass-strong fixed inset-x-4 top-[18vh] z-50 mx-auto grid max-w-md gap-4 p-5">
          <div className="grid gap-1.5">
            <AlertDialog.Title className="font-semibold text-base">{title}</AlertDialog.Title>
            <AlertDialog.Description className="text-muted">{description}</AlertDialog.Description>
          </div>
          <div className="flex justify-end gap-2">
            <AlertDialog.Cancel asChild>
              <Button>Cancel</Button>
            </AlertDialog.Cancel>
            <AlertDialog.Action asChild>
              <Button tone="confirm" onClick={onConfirm}>
                {confirmLabel}
              </Button>
            </AlertDialog.Action>
          </div>
        </AlertDialog.Content>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  );
}

interface ConfirmButtonProps extends Omit<ButtonProps, "onClick" | "title"> {
  title: string;
  description: string;
  confirmLabel: string;
  onConfirm: () => void;
}

export function ConfirmButton({
  title,
  description,
  confirmLabel,
  onConfirm,
  ...props
}: ConfirmButtonProps) {
  return (
    <ConfirmDialog
      title={title}
      description={description}
      confirmLabel={confirmLabel}
      onConfirm={onConfirm}
      trigger={<Button {...props} />}
    />
  );
}
