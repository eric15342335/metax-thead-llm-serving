import { Check, ChevronDown, ChevronUp } from "lucide-react";
import {
  Checkbox as CheckboxPrimitive,
  Select as SelectPrimitive,
  Switch as SwitchPrimitive,
} from "radix-ui";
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
  return <input className={cn(CONTROL, "w-full min-w-0", className)} {...props} />;
}

export interface Option {
  value: string;
  label: ReactNode;
}

interface SelectProps {
  id: string;
  options: Option[];
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  /** Shown when nothing is chosen, and on its own (disabled) when there are no options. */
  placeholder?: string;
  name?: string;
  required?: boolean;
  disabled?: boolean;
  className?: string;
}

export function Select({ id, options, placeholder, className, disabled, ...props }: SelectProps) {
  return (
    <SelectPrimitive.Root disabled={disabled || options.length === 0} {...props}>
      <SelectPrimitive.Trigger
        id={id}
        className={cn(
          CONTROL,
          "inline-flex min-w-0 items-center justify-between gap-2 text-left disabled:cursor-not-allowed disabled:text-muted data-placeholder:text-muted",
          className,
        )}
      >
        <span className="min-w-0 truncate">
          <SelectPrimitive.Value placeholder={placeholder} />
        </span>
        <SelectPrimitive.Icon>
          <ChevronDown aria-hidden="true" className="size-4 shrink-0 text-muted" />
        </SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content
          position="popper"
          sideOffset={4}
          className="glass-strong z-50 max-h-(--radix-select-content-available-height) min-w-(--radix-select-trigger-width) overflow-hidden"
        >
          <SelectPrimitive.ScrollUpButton className="flex h-7 items-center justify-center text-muted">
            <ChevronUp aria-hidden="true" className="size-4" />
          </SelectPrimitive.ScrollUpButton>
          <SelectPrimitive.Viewport className="p-1">
            {options.map((option) => (
              <SelectPrimitive.Item
                key={option.value}
                value={option.value}
                className="relative flex min-h-9 cursor-pointer select-none items-center gap-2 py-1.5 pr-3 pl-8 text-ink outline-none data-disabled:cursor-not-allowed data-highlighted:bg-accent-soft data-[state=checked]:font-semibold data-disabled:text-muted"
              >
                <SelectPrimitive.ItemIndicator className="absolute left-2 inline-flex">
                  <Check aria-hidden="true" className="size-4 text-accent-ink" />
                </SelectPrimitive.ItemIndicator>
                <SelectPrimitive.ItemText>{option.label}</SelectPrimitive.ItemText>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
          <SelectPrimitive.ScrollDownButton className="flex h-7 items-center justify-center text-muted">
            <ChevronDown aria-hidden="true" className="size-4" />
          </SelectPrimitive.ScrollDownButton>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}

const BOX =
  "grid size-[1.125rem] shrink-0 place-content-center border border-hairline-strong bg-field text-on-accent transition-colors hover:border-accent-line data-[state=checked]:border-accent data-[state=checked]:bg-accent";

export function Checkbox({ className, ...props }: ComponentProps<typeof CheckboxPrimitive.Root>) {
  return (
    <CheckboxPrimitive.Root className={cn(BOX, className)} {...props}>
      <CheckboxPrimitive.Indicator>
        <Check aria-hidden="true" strokeWidth={3} className="size-3.5" />
      </CheckboxPrimitive.Indicator>
    </CheckboxPrimitive.Root>
  );
}

interface SwitchProps extends ComponentProps<typeof SwitchPrimitive.Root> {
  id: string;
  label: ReactNode;
}

/** A labelled on/off switch; the whole label is the click target. */
export function Switch({ id, label, className, ...props }: SwitchProps) {
  return (
    <span className={cn("inline-flex h-9 items-center gap-2", className)}>
      <SwitchPrimitive.Root
        id={id}
        className="group inline-flex h-5 w-9 shrink-0 items-center border border-hairline-strong bg-subtle p-px transition-colors data-[state=checked]:border-accent data-[state=checked]:bg-accent"
        {...props}
      >
        <SwitchPrimitive.Thumb className="block size-4 bg-muted transition-transform duration-150 data-[state=checked]:translate-x-4 data-[state=checked]:bg-on-accent" />
      </SwitchPrimitive.Root>
      <label htmlFor={id} className="inline-flex cursor-pointer items-center gap-1.5 font-medium">
        {label}
      </label>
    </span>
  );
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

export function profileOptions(profiles: string[]): Option[] {
  return profiles.map((profile) => ({ value: profile, label: profile }));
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
