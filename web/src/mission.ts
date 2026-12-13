// The submission form's state, what it still needs, and the mission it sends
// (georeg.jobs.mission.Mission).
import type { MissionBody } from "./api";
import type { Key } from "./i18n";

export type Adjustment = "auto" | "image" | "joint";

export interface Draft {
  owner: string;
  images: string[]; // stored paths
  ortho: string | null | undefined; // undefined: not chosen yet; null: run without one
  dem: string[];
  geoid: string | undefined;
  output: string | undefined;
  target: 3 | 5 | 10;
  vendorCe90: string; // as typed
  adjustment: Adjustment;
  exportCrs: string | undefined; // set: also write orthorectified copies
  extent: "image" | "aoi"; // the whole images, or an AOI (FR-AOI-001)
  aoiId: string | undefined; // the saved AOI picked
  gcps: { path: string; mode: "with_auto" | "only" } | undefined; // the GCP file (georeg.gcp)
}

export const emptyDraft = (owner = ""): Draft => ({
  owner,
  images: [],
  ortho: undefined,
  dem: [],
  geoid: undefined,
  output: undefined,
  target: 3,
  vendorCe90: "",
  adjustment: "auto",
  exportCrs: undefined,
  extent: "image",
  aoiId: undefined,
  gcps: undefined,
});

// The server's NAME_PATTERN (georeg.jobs.mission): its \w is Unicode, so "\w" here is
// spelled out (JavaScript's \w is ASCII only, even with the u flag).
const W = String.raw`\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}`;
const OWNER = new RegExp(`^[${W}][${W} .:@+-]{0,199}$`, "u");

/** What the draft still needs before it can run, as message keys, in the form's order. */
export function missing(d: Draft): Key[] {
  const out: Key[] = [];
  if (!OWNER.test(d.owner.trim())) out.push("need.owner");
  if (!d.images.length) out.push("need.images");
  if (d.ortho === undefined) out.push("need.ortho");
  else if (d.ortho === null && (d.images.length < 2 || d.adjustment === "image"))
    out.push("need.ortho.none");
  if (d.gcps && d.ortho === null) out.push("need.points");
  if (d.extent === "aoi") out.push(d.aoiId ? "need.aoi.later" : "need.aoi");
  if (!d.dem.length) out.push("need.dem");
  const ce90 = Number(d.vendorCe90);
  if (!d.vendorCe90.trim() || !(ce90 > 0)) out.push("need.vendor");
  if (!d.output) out.push("need.output");
  if (d.exportCrs !== undefined && !/^EPSG:[0-9]{4,6}$/.test(d.exportCrs)) out.push("need.crs");
  return out;
}

/** The mission for a complete draft. */
export function toMission(d: Draft): MissionBody {
  const body: MissionBody = {
    owner: d.owner.trim(),
    images: d.images.map((path) => ({ path })),
    ortho: d.ortho ?? null,
    dem: d.dem,
    output: d.output ?? "",
    target_ce90_m: d.target,
    vendor_ce90_m: Number(d.vendorCe90),
  };
  if (d.geoid) body.geoid = d.geoid;
  if (d.adjustment !== "auto") body.adjustment = d.adjustment;
  if (d.exportCrs) body.ortho_export = { crs: d.exportCrs };
  if (d.gcps) body.gcps = d.gcps.mode === "only" ? d.gcps : { path: d.gcps.path };
  return body;
}

/** The last part of a stored path, for display. */
export function base(stored: string): string {
  const rel = stored.slice(stored.indexOf(":") + 1);
  return rel.slice(rel.lastIndexOf("/") + 1) || stored;
}

/** The folder part of a stored path ("root:a/b" for "root:a/b/c.tif"). */
export function parent(stored: string): string {
  const i = stored.lastIndexOf("/");
  return i < 0 ? stored.slice(0, stored.indexOf(":") + 1) : stored.slice(0, i);
}
