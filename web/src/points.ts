// The point editor's logic (FR-REV-003): what a click in a view measures, where a point
// shows in a view, and the rows saved as the mission's GCP file.
import type { Chip, GcpRow, Proposed, QaSummary } from "./api";
import { base } from "./mission";

/** A point being edited: a GCP row, and what the editor knows about it. */
export interface EditPoint extends GcpRow {
  key: string; // stable while the id is edited
  inImage: boolean; // measured in the image (a proposal is not, until confirmed)
  onGround: boolean; // its ground position is set
  proposed: boolean; // from the library, waiting for the operator to confirm it
  result?: { outlier: boolean; line: number | null; sample: number | null } | undefined; // last run
}

/** A mission image's name: its file name without the suffix (georeg.jobs.mission). */
export const imageName = (stored: string) => base(stored).replace(/\.[^.]*$/, "");

let next = 0;
export const newKey = () => `p${++next}`;

/** The (line, sample) a click at (x, y) screen pixels in an image view measures. The view's
 *  origin is in pixel-edge coordinates; an RPC counts 0 at the first pixel's centre. */
export function imageAt(origin: NonNullable<Chip["origin"]>, x: number, y: number) {
  const [line0, sample0, zoom] = origin;
  return { line: line0 + y * zoom - 0.5, sample: sample0 + x * zoom - 0.5 };
}

/** Where (line, sample) shows in an image view, in screen pixels. */
export function imageXY(origin: NonNullable<Chip["origin"]>, line: number, sample: number) {
  const [line0, sample0, zoom] = origin;
  return { x: (sample + 0.5 - sample0) / zoom, y: (line + 0.5 - line0) / zoom };
}

/** The (lon, lat) a click at (x, y) in an orthophoto view of side ``size`` measures: the
 *  view's corners interpolated (a map projection is affine to well under a centimetre over
 *  a view's few hundred metres). */
export function groundAt(corners: [number, number][], size: number, x: number, y: number) {
  const [tl, tr, br, bl] = corners as [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
  const u = x / size;
  const v = y / size;
  const mix = (k: 0 | 1) =>
    (1 - u) * (1 - v) * tl[k] + u * (1 - v) * tr[k] + u * v * br[k] + (1 - u) * v * bl[k];
  return { lon: mix(0), lat: mix(1) };
}

/** Where (lon, lat) shows in an orthophoto view of side ``size``, in screen pixels. */
export function groundXY(corners: [number, number][], size: number, lon: number, lat: number) {
  const [tl, tr, , bl] = corners as [[number, number], [number, number], unknown, [number, number]];
  const ax = tr[0] - tl[0], ay = tr[1] - tl[1]; // prettier-ignore
  const bx = bl[0] - tl[0], by = bl[1] - tl[1]; // prettier-ignore
  const dx = lon - tl[0], dy = lat - tl[1]; // prettier-ignore
  const det = ax * by - ay * bx;
  return { x: ((dx * by - dy * bx) / det) * size, y: ((ax * dy - ay * dx) / det) * size };
}

/** A point from a row of a GCP file, as text; kept even when unusable (no id, say), so
 *  the operator can mend it rather than lose it on the next save. */
export function fromFile(row: Record<keyof GcpRow, string>): EditPoint {
  const n = (s: string) => (s.trim() === "" ? NaN : Number(s));
  const word = (s: string) => s.trim().toLowerCase(); // as georeg.gcp reads source and use
  const use = word(row.use);
  const p: EditPoint = {
    key: newKey(),
    id: row.id,
    image: row.image,
    line: n(row.line),
    sample: n(row.sample),
    lon: n(row.lon),
    lat: n(row.lat),
    height: row.height.trim() ? n(row.height) : null,
    source: word(row.source) === "gnss" ? "gnss" : "orthophoto",
    accuracy_m: n(row.accuracy_m) || 1,
    use: use === "check" || use === "off" ? use : "control",
    source_name: row.source_name,
    inImage: false,
    onGround: false,
    proposed: false,
  };
  p.inImage = Number.isFinite(p.line) && Number.isFinite(p.sample);
  p.onGround = Number.isFinite(p.lon) && Number.isFinite(p.lat);
  return p;
}

/** Library proposals as points to confirm; ids are the library names, made unique. */
export function fromProposals(found: Proposed[], image: string, taken: Set<string>): EditPoint[] {
  return found.map((f) => {
    let id = f.name;
    for (let k = 2; taken.has(id); k++) id = `${f.name} ${k}`;
    taken.add(id);
    return {
      key: newKey(),
      id,
      image,
      line: f.line,
      sample: f.sample,
      lon: f.lon,
      lat: f.lat,
      height: f.height,
      source: f.source,
      accuracy_m: f.accuracy_m,
      use: "control",
      source_name: f.source_name,
      inImage: false,
      onGround: true,
      proposed: true,
    };
  });
}

/** The last run's residuals and outlier flags, onto the points of that image. */
export function withResults(points: EditPoint[], qa: QaSummary): EditPoint[] {
  const by = new Map((qa.gcps?.points ?? []).map((r) => [r.id, r]));
  return points.map((p) => {
    const r = p.image === qa.image ? by.get(p.id) : undefined;
    if (!r) return p;
    return {
      ...p,
      result: { outlier: r.outlier, line: r.residual_m.line, sample: r.residual_m.sample },
    };
  });
}

/** What keeps the points from being saved, as message keys with a count. */
export function blockers(
  points: EditPoint[],
): { key: "pts.unconfirmed" | "pts.unplaced" | "pts.twice" | "pts.noId"; n: number }[] {
  const out: {
    key: "pts.unconfirmed" | "pts.unplaced" | "pts.twice" | "pts.noId";
    n: number;
  }[] = [];
  const unconfirmed = points.filter((p) => p.proposed).length;
  if (unconfirmed) out.push({ key: "pts.unconfirmed", n: unconfirmed });
  const unplaced = points.filter((p) => !p.proposed && (!p.inImage || !p.onGround)).length;
  if (unplaced) out.push({ key: "pts.unplaced", n: unplaced });
  const seen = new Set<string>();
  let twice = 0;
  for (const p of points) {
    const k = `${p.image}\u0000${p.id.trim()}`;
    if (seen.has(k)) twice++;
    seen.add(k);
  }
  if (twice) out.push({ key: "pts.twice", n: twice });
  const noId = points.filter((p) => !p.id.trim()).length;
  if (noId) out.push({ key: "pts.noId", n: noId });
  return out;
}

/** The rows to save. */
export const toRows = (points: EditPoint[]): GcpRow[] =>
  points.map((p) => ({
    id: p.id.trim(),
    image: p.image,
    line: p.line,
    sample: p.sample,
    lon: p.lon,
    lat: p.lat,
    height: p.height,
    source: p.source,
    accuracy_m: p.accuracy_m,
    use: p.use,
    source_name: p.source_name,
  }));
