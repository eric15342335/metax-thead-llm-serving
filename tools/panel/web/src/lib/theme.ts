import { useEffect, useState } from "react";

export const THEMES = ["light", "dark", "system"] as const;
export type Theme = (typeof THEMES)[number];

const KEY = "panel-theme";
const darkQuery = () => window.matchMedia("(prefers-color-scheme: dark)");

function storedTheme(): Theme {
  const stored = localStorage.getItem(KEY);
  return THEMES.find((theme) => theme === stored) ?? "system";
}

export function useTheme() {
  const [theme, setTheme] = useState(storedTheme);
  const [systemDark, setSystemDark] = useState(() => darkQuery().matches);
  const dark = theme === "dark" || (theme === "system" && systemDark);

  useEffect(() => {
    const query = darkQuery();
    const update = () => setSystemDark(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    localStorage.setItem(KEY, theme);
    document.documentElement.classList.toggle("dark", dark);
  }, [theme, dark]);

  return { theme, dark, setTheme };
}

export const SCALES = ["compact", "default", "large"] as const;
export type Scale = (typeof SCALES)[number];

const SCALE_KEY = "panel-scale";

/** The text size: index.css scales the root font size, and every size in the panel is in rem. */
export function useScale() {
  const [scale, setScale] = useState<Scale>(
    () => SCALES.find((item) => item === localStorage.getItem(SCALE_KEY)) ?? "default",
  );

  useEffect(() => {
    localStorage.setItem(SCALE_KEY, scale);
    document.documentElement.dataset.scale = scale;
  }, [scale]);

  return { scale, setScale };
}
