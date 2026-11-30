import { useCallback, useEffect, useState } from "react";

/** Engine numbers a sentence names: "engine 20", "unit 13", "engine units 11, 14, and 3". */
const ENGINE_LIST =
  /\b(?:engine|unit)s?(?:\s+units?)?(?:\s+no\.)?\s+(\d+(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)(?:(?:engine|unit)s?\s+)?\d+)*)/gi;

export function enginesIn(text: string, valid?: Set<number>): number[] {
  const found = new Set<number>();
  for (const m of text.matchAll(ENGINE_LIST)) {
    for (const n of (m[1] ?? "").match(/\d+/g) ?? []) {
      const v = Number(n);
      if (!valid || valid.has(v)) found.add(v);
    }
  }
  return [...found];
}

export type Theme = "light" | "dark";

export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light",
  );
  useEffect(() => {
    if (theme === "dark") document.documentElement.dataset.theme = "dark";
    else delete document.documentElement.dataset.theme;
  }, [theme]);
  const toggle = useCallback(() => {
    setTheme((t) => {
      const next = t === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("aegis-theme", next);
      } catch {
        /* private mode: the choice just isn't remembered */
      }
      return next;
    });
  }, []);
  return [theme, toggle];
}

/** Fetches once on mount (and when `key` changes); `reload` fetches again. */
export function useLoad<T>(load: () => Promise<T>, key: unknown = null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Tracked separately: a load may finish with null ("nothing there"), which is not "loading".
  const [done, setDone] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let alive = true;
    setDone(false);
    load()
      .then((d) => alive && (setData(d), setError(null), setDone(true)))
      .catch((e: unknown) => alive && (setError(e instanceof Error ? e.message : String(e)), setDone(true)));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, reload, loading: !done };
}
