// Times and sizes as the screens show them.

export function duration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  return `${h} h ${String(m % 60).padStart(2, "0")} min`;
}

export function size(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = bytes;
  let i = 0;
  while (v >= 1000 && i < units.length - 1) {
    v /= 1000;
    i += 1;
  }
  return `${i ? v.toFixed(v < 10 ? 1 : 0) : v} ${units[i]}`;
}

export function percent(p: number): string {
  return `${Math.floor(p * 100)}%`;
}

/** Time left from progress seen at two moments (s, 0 to 1); null until it can tell. */
export function remaining(
  first: { at: number; progress: number },
  now: { at: number; progress: number },
): number | null {
  const gained = now.progress - first.progress;
  if (gained <= 0.005 || now.at <= first.at) return null;
  return ((now.at - first.at) / gained) * (1 - now.progress);
}
