// Mirrors the verifier's number reading (aegis/agents/verification.py): thousands separators are
// removed first, and numbers glued to letters or underscores (sensor_11, T30) are not values.
const THOUSANDS = /(?<![\w.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w,])/g;
const NUMBER = /(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])/g;

export type ClaimNumber = { value: number; decimals: number };

export function claimNumbers(text: string): ClaimNumber[] {
  const clean = text.replace(/−/g, "-").replace(THOUSANDS, (m) => m.replace(/,/g, ""));
  const out: ClaimNumber[] = [];
  for (const m of clean.matchAll(NUMBER)) {
    const raw = m[0];
    const value = Number(raw);
    if (!Number.isFinite(value)) continue;
    const dot = raw.indexOf(".");
    out.push({ value, decimals: dot >= 0 && !/[eE]/.test(raw) ? raw.length - dot - 1 : 0 });
  }
  return out;
}

/** True when a result cell shows a number the claim states, at the claim's precision. */
export function cellMatches(cell: unknown, numbers: ClaimNumber[]): boolean {
  if (typeof cell !== "number" || !Number.isFinite(cell)) return false;
  return numbers.some((n) => {
    const factor = 10 ** n.decimals;
    return Math.round(cell * factor) / factor === n.value;
  });
}
