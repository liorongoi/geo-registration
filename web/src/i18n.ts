// All UI text lives in i18n/<language>.json (SRS NFR-UI-005): t("key", {n: 3}) fills {n}.
import en from "./i18n/en.json";

export type Key = keyof typeof en;
const strings: Record<string, string> = en;

export function t(key: Key, vars: Record<string, string | number> = {}): string {
  const n = vars["n"];
  const text = (n === 1 && strings[`${key}.one`]) || strings[key] || key;
  return text.replace(/\{(\w+)\}/g, (_, v: string) => String(vars[v] ?? `{${v}}`));
}
