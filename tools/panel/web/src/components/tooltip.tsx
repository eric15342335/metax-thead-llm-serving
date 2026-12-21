import { Tooltip } from "radix-ui";
import type { ReactNode } from "react";

/** A hover and focus hint; the trigger keeps its own accessible name. */
export function Tip({ content, children }: { content: ReactNode; children: ReactNode }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          sideOffset={6}
          collisionPadding={8}
          className="glass-strong z-50 max-w-[min(32rem,90vw)] px-2.5 py-1.5 font-mono text-ink text-xs [overflow-wrap:anywhere]"
        >
          {content}
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
