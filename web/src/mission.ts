// The submission form's state, what it still needs, and the mission it sends
// (georeg.jobs.mission.Mission).
import type { MissionBody, Polygons } from "./api";
import type { Key } from "./i18n";

export type Adjustment = "auto" | "image" | "joint";

export interface Draft {
  owner: string;
  images: string[]; // stored paths
  ortho: string | null | undefined; // undefined: not chosen yet; null: run without one
  orthoService: { id: string; name: string; basemap?: boolean | undefined } | undefined; // the orthophoto's map service, if from one
  dem: string[];
  geoid: string | undefined;
  output: string | undefined;
  target: 3 | 5 | 10;
  vendorCe90: string; // as typed
  adjustment: Adjustment;
  exportCrs: string | undefined; // set: also write orthorectified copies
  extent: "image" | "aoi"; // the whole images, or an AOI (FR-AOI-001)
  aoiId: string | undefined; // the saved AOI picked
  aoiScope: "aoi" | "aoi-focus"; // an RPC for the area only, or for the image favouring it
  gcps: { path: string; mode: "with_auto" | "only" } | undefined; // the GCP file (georeg.gcp)
}

export const emptyDraft = (owner = ""): Draft => ({
  owner,
  images: [],
  ortho: undefined,
  orthoService: undefined,
  dem: [],
  geoid: undefined,
  output: undefined,
  target: 3,
  vendorCe90: "",
  adjustment: "auto",
  exportCrs: undefined,
  extent: "image",
  aoiId: undefined,
  aoiScope: "aoi",
  gcps: undefined,
});

// The server's NAME_PATTERN (georeg.jobs.mission): its \w is Unicode, so "\w" here is
// spelled out (JavaScript's \w is ASCII only, even with the u flag).
const W = String.raw`\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}`;
const OWNER = new RegExp(`^[${W}][${W} .:@+-]{0,199}$`, "u");

/** Whether where the orthophoto comes from is settled: a file, a map service, or none. */
export const orthoChosen = (d: Draft) => d.ortho !== undefined || d.orthoService !== undefined;

/** What the draft still needs before it can run, as message keys, in the form's order;
 *  ``onlineHeights``: the server fetches the heights when no DEM tiles are named. */
export function missing(d: Draft, onlineHeights = false): Key[] {
  const out: Key[] = [];
  if (!OWNER.test(d.owner.trim())) out.push("need.owner");
  if (!d.images.length) out.push("need.images");
  if (!orthoChosen(d)) out.push("need.ortho");
  else if (
    d.ortho === null &&
    d.extent !== "aoi" && // an AOI mission needs one outright (need.aoi.ortho below)
    (d.images.length < 2 || d.adjustment === "image")
  )
    out.push("need.ortho.none");
  if (d.gcps && d.ortho === null) out.push("need.points");
  if (d.extent === "aoi") {
    if (!d.aoiId) out.push("need.aoi");
    if (d.ortho === null) out.push("need.aoi.ortho");
    if (d.adjustment === "joint") out.push("need.aoi.joint");
  }
  if (!d.dem.length && !onlineHeights) out.push("need.dem");
  const ce90 = Number(d.vendorCe90);
  if (!d.vendorCe90.trim() || !(ce90 > 0)) out.push("need.vendor");
  if (!d.output) out.push("need.output");
  if (d.exportCrs !== undefined && !/^EPSG:[0-9]{4,6}$/.test(d.exportCrs)) out.push("need.crs");
  return out;
}

// Python's \w as the server's re module has it: str.isalnum() or "_" (no combining marks
// or joiners, which W above allows).
const AREA_W = String.raw`\p{L}\p{N}_`;

/** A saved AOI's name as a mission area's (georeg.jobs.mission.MissionArea): word
 *  characters and . + -, up to 64 (characters, as Python counts them), starting with a
 *  word character; the rest become _. */
export function areaName(name: string): string {
  const cut = (s: string) => Array.from(s).slice(0, 64).join("");
  const out = cut(name.trim().replace(new RegExp(`[^${AREA_W}.+-]`, "gu"), "_"));
  const word = new RegExp(`^[${AREA_W}]`, "u");
  const fixed = word.test(out) ? out : cut(`area_${out}`);
  return fixed.endsWith(".") ? `${fixed.slice(0, -1)}_` : fixed;
}

/** Names for images whose file names repeat (a delivery's P001/image.tif and P002/image.tif):
 *  the server names an image after its file and refuses two of one name, ignoring case.
 *  The folder goes before the file's name; undefined for the others. */
export function imageNames(paths: string[]): (string | undefined)[] {
  const stems = paths.map((p) => base(p).replace(/(?<=.)\.[^.]*$/, ""));
  const key = (s: string) => s.toLowerCase();
  const count = new Map<string, number>();
  for (const s of stems) count.set(key(s), (count.get(key(s)) ?? 0) + 1);
  const taken = new Set(stems.map(key).filter((s) => count.get(s) === 1));
  return paths.map((p, i) => {
    const stem = stems[i] ?? "";
    if (count.get(key(stem)) === 1) return undefined;
    const folder = base(parent(p)).replace(/:$/, "");
    const wanted = Array.from(`${folder}_${stem}`.replace(/[^\p{L}\p{N}_ .@+-]/gu, "_"))
      .slice(0, 190)
      .join("")
      .replace(/^[^\p{L}\p{N}_]|[ .]$/gu, "_");
    let name = wanted;
    for (let n = 2; taken.has(key(name)); n++) name = `${wanted}_${n}`;
    taken.add(key(name));
    return name;
  });
}

/** The mission for a complete draft; ``aoi``, the picked AOI, when its extent is an AOI. */
export function toMission(d: Draft, aoi?: { name: string; polygons: Polygons }): MissionBody {
  const names = imageNames(d.images);
  const body: MissionBody = {
    owner: d.owner.trim(),
    images: d.images.map((path, i) => (names[i] ? { path, name: names[i] } : { path })),
    ortho: d.ortho ?? null,
    dem: d.dem,
    output: d.output ?? "",
    target_ce90_m: d.target,
    vendor_ce90_m: Number(d.vendorCe90),
  };
  if (d.orthoService) body.ortho_connection = d.orthoService.id;
  if (d.geoid && d.dem.length) body.geoid = d.geoid;
  if (d.adjustment !== "auto") body.adjustment = d.adjustment;
  if (d.exportCrs) body.ortho_export = { crs: d.exportCrs };
  if (d.extent === "aoi" && aoi) {
    const geometry = { type: "MultiPolygon" as const, coordinates: aoi.polygons };
    body.aoi = { areas: [{ name: areaName(aoi.name), geometry }], scope: d.aoiScope };
  }
  if (d.gcps) body.gcps = d.gcps.mode === "only" ? d.gcps : { path: d.gcps.path };
  return body;
}

/** The last part of a stored path, for display. */
/** ``stored`` (root:a/b) as the folder listing takes it: [root, path]. */
export function split(stored: string): [string, string] {
  const at = stored.indexOf(":");
  return [stored.slice(0, at), stored.slice(at + 1)];
}

export function base(stored: string): string {
  const rel = stored.slice(stored.indexOf(":") + 1);
  return rel.slice(rel.lastIndexOf("/") + 1) || stored;
}

/** The folder part of a stored path ("root:a/b" for "root:a/b/c.tif"). */
export function parent(stored: string): string {
  const i = stored.lastIndexOf("/");
  return i < 0 ? stored.slice(0, stored.indexOf(":") + 1) : stored.slice(0, i);
}
