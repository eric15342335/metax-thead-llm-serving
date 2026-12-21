import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(() => {
  cleanup();
  localStorage.clear();
});

// Radix Select tracks the pointer and scrolls the chosen item into view; happy-dom has neither.
for (const name of ["hasPointerCapture", "releasePointerCapture", "scrollIntoView"] as const) {
  if (!(name in Element.prototype)) Object.assign(Element.prototype, { [name]: () => false });
}
