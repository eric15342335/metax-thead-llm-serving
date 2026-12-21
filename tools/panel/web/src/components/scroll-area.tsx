import { ScrollArea as Primitive } from "radix-ui";
import type { ReactNode } from "react";
import { cn } from "../lib/cn";

const BAR =
  "flex touch-none select-none p-px transition-colors data-[orientation=horizontal]:h-2.5 data-[orientation=vertical]:w-2.5 data-[orientation=horizontal]:flex-col";

/** Sharp overlay scrollbars that look the same in every browser. */
export function ScrollArea({
  className,
  viewportClassName,
  children,
}: {
  className?: string;
  viewportClassName?: string;
  children: ReactNode;
}) {
  return (
    <Primitive.Root type="hover" className={cn("relative overflow-hidden", className)}>
      <Primitive.Viewport className={cn("size-full", viewportClassName)}>
        {children}
      </Primitive.Viewport>
      {(["vertical", "horizontal"] as const).map((orientation) => (
        <Primitive.Scrollbar key={orientation} orientation={orientation} className={BAR}>
          <Primitive.Thumb className="relative flex-1 bg-(--slate-a7) hover:bg-(--slate-a9)" />
        </Primitive.Scrollbar>
      ))}
    </Primitive.Root>
  );
}
