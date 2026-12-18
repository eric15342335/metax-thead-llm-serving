import * as Dialog from "@radix-ui/react-dialog";
import * as m from "motion/react-m";
import type { ReactNode } from "react";
import { cn } from "../lib/cn";
import { Motion } from "./motion";

interface ModalProps {
  title: string;
  description: string;
  /** Keeps the title for screen readers only. */
  bare?: boolean;
  onClose: () => void;
  children: ReactNode;
}

/** Mount it to open it. */
export function Modal({ title, description, bare, onClose, children }: ModalProps) {
  return (
    <Motion>
      <Dialog.Root open onOpenChange={(open) => open || onClose()}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/40" />
          <Dialog.Content asChild>
            <m.div
              initial={{ y: -8 }}
              animate={{ y: 0 }}
              transition={{ duration: 0.15 }}
              className="fixed inset-x-4 top-[12vh] z-50 mx-auto max-w-lg overflow-hidden rounded-lg border bg-surface"
            >
              <div className={cn(bare ? "sr-only" : "border-b px-4 py-3")}>
                <Dialog.Title className="font-semibold text-base">{title}</Dialog.Title>
                <Dialog.Description className="text-muted">{description}</Dialog.Description>
              </div>
              {children}
            </m.div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </Motion>
  );
}
