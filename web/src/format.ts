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

/** A latitude or longitude as the user chose to see it (SRS FR-CRS-001, Q24): decimal
 * degrees to 7 places (about 1 cm), or degrees, minutes and seconds to 4 places. */
export function degrees(value: number, axis: "lat" | "lon", dms: boolean): string {
  if (!dms) return value.toFixed(7).replace(/^-(0\.0+)$/, "$1"); // no "-0.0000000"
  const hemi = axis === "lat" ? (value < 0 ? "S" : "N") : value < 0 ? "W" : "E";
  // Rounded once, in ten-thousandths of a second, so 59.99999" never shows as 60".
  const total = Math.round(Math.abs(value) * 3600 * 1e4);
  const d = Math.floor(total / 3600e4);
  const m = Math.floor((total % 3600e4) / 60e4);
  const s = (total % 60e4) / 1e4;
  return `${d}° ${String(m).padStart(2, "0")}′ ${s.toFixed(4).padStart(7, "0")}″ ${hemi}`;
}

/** Where each user's choice of degrees-minutes-seconds is kept (FR-CRS-001). */
export const DMS_KEY = "georeg.dms";
export const savedDms = () => localStorage.getItem(DMS_KEY) === "1";
