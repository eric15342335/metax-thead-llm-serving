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
