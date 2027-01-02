// The coordinator's API (src/georeg/coordinator/api.py), as the screens use it.

export type JobState = "queued" | "running" | "paused" | "stopped" | "done";
export type ImageState =
  | "waiting"
  | "running"
  | "paused"
  | "needs-input" // a task asked the owner a question and waits for the answer
  | "stopped"
  | "succeeded"
  | "failed";

export interface ImageStatus {
  name: string;
  state: ImageState;
  stage: number;
  tasks_done: number;
  tasks_total: number;
  progress: number;
  message: string;
}

export interface JobStatus {
  job_id: string;
  owner: string | null; // null: another user's job, shown without its owner
  anonymous?: boolean;
  state: JobState;
  paused?: boolean; // by a user: a queued job so paused stays queued until it is resumed
  submitted_at: number; // seconds since the epoch
  position: number | null;
  progress: number;
  images: ImageStatus[];
  events: string[];
}

export type FileKind = "raw" | "image" | "rpc" | "dem" | "gcp" | "other";

export interface Entry {
  name: string;
  path: string; // stored: root:a/b
  size: number;
}

export interface Listing {
  root: string;
  path: string;
  folders: Entry[];
  files: Entry[];
  kinds: Record<string, FileKind>;
  cut: boolean;
}

/** An image found in a folder or below it, told from a preview by its RPC and size. */
export interface FolderImage extends Entry {
  below: string; // its path under the folder looked in
  width: number; // pixels; 0 when it cannot be read
  height: number;
  rpc: boolean;
  preview: boolean;
}

/** What the system's own file window is asked for (georeg.own_folders). */
export type PickWhat = "images" | "ortho" | "dem" | "geoid" | "gcp" | "qa" | "folder" | "output";

export interface Storage {
  roots: string[];
  folders: Record<string, string> | null; // each root's folder, on one's own PC only
}

export interface MissionBody {
  owner: string;
  images: { path: string; name?: string }[];
  ortho: string | null;
  ortho_connection?: string; // a saved map service, instead of an orthophoto file
  dem: string[];
  geoid?: string;
  output: string;
  target_ce90_m: number;
  vendor_ce90_m: number;
  adjustment?: "image" | "joint";
  ortho_export?: { crs: string };
  gcps?: { path: string; mode?: "with_auto" | "only" };
  aoi?: {
    areas: { name: string; geometry: { type: "MultiPolygon"; coordinates: Polygons } }[];
    scope: "aoi" | "aoi-focus";
  };
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly details: string[],
  ) {
    super(details.join("; "));
  }
}

/** FastAPI's "detail": a message, a list of messages, or a list of field errors. */
function details(body: unknown): string[] {
  const d = (body as { detail?: unknown } | null)?.detail;
  if (typeof d === "string") return [d];
  if (Array.isArray(d)) {
    return d.map((x) => {
      if (typeof x === "string") return x;
      const e = x as { loc?: unknown[]; msg?: string };
      const where = (e.loc ?? []).filter((p) => p !== "body").join(" › ");
      return where ? `${where}: ${e.msg ?? ""}` : (e.msg ?? "");
    });
  }
  return [];
}

/** A refused request as an ApiError, with the server's reasons when it gave them. */
async function failure(r: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await r.json();
  } catch {
    // not JSON: the status says enough
  }
  const found = details(body);
  return new ApiError(r.status, found.length ? found : [`${r.status} ${r.statusText}`]);
}

/** Sent when the server says the session has ended, so the sign-in screen comes back. */
export const SIGNED_OUT = "georeg:signed-out";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, {
    ...init,
    headers: { "content-type": "application/json", ...init?.headers },
  });
  if (r.status === 401 && path !== "/login") window.dispatchEvent(new Event(SIGNED_OUT));
  if (!r.ok) throw await failure(r);
  return (r.status === 204 ? undefined : await r.json()) as T;
}

export interface Me {
  sign_in: boolean; // whether this server asks for a sign-in
  accounts?: boolean; // the users are georeg's own accounts, not the company's
  user: { name: string; display: string; admin: boolean } | null;
}

/** A question a job asked its owner (ask, don't guess: FR-ASK-001 to 005). */
export interface Question {
  id: string;
  job_id: string;
  owner: string;
  image: string;
  key: string;
  text: string;
  options: string[];
  suggestion: string; // the app's own pick, one of the options or free text
  evidence: string; // what the user needs to decide: text, or a JSON object
  free: boolean; // any text is an answer too
  asked_at: number; // seconds since the epoch
  state: "open" | "answered" | "withdrawn";
  answer: string;
  answered_by: string;
}

export const questionApi = {
  /** Open questions, oldest first: the user's own when signed in, else ``owner``'s. */
  list: (owner?: string) => call<Question[]>(`/questions${owner ? `?${q({ owner })}` : ""}`),
  answer: (question: Question, answer: string, by: string) =>
    call<undefined>(
      `/jobs/${encodeURIComponent(question.job_id)}/questions/${encodeURIComponent(question.id)}`,
      {
        method: "POST",
        body: JSON.stringify({ answer, by: by || "local" }),
      },
    ),
};

export const authApi = {
  me: () => call<Me>("/me"),
  login: (name: string, password: string) =>
    call<NonNullable<Me["user"]>>("/login", {
      method: "POST",
      body: JSON.stringify({ name, password }),
    }),
  logout: () => call<undefined>("/logout", { method: "POST" }),
  /** The signed-in user's own new password; their other sessions end. */
  password: (old: string, now: string) =>
    call<undefined>("/me/password", {
      method: "POST",
      body: JSON.stringify({ old, new: now }),
    }),
};

/** The shortest password georeg's own accounts may have (coordinator/auth.py). */
export const MIN_PASSWORD = 12;

/** One of georeg's own user accounts, for a server with no company directory. */
export interface Account {
  name: string;
  display: string;
  admin: boolean;
}

export const userApi = {
  list: () => call<Account[]>("/admin/users"),
  /** ``again``: the same person as the removed user of this name (else status 410). */
  add: (account: Account & { password: string; again?: boolean }) =>
    call<undefined>("/admin/users", { method: "POST", body: JSON.stringify(account) }),
  change: (name: string, change: Partial<Omit<Account, "name">> & { password?: string }) =>
    call<undefined>(`/admin/users/${encodeURIComponent(name)}`, {
      method: "PATCH",
      body: JSON.stringify(change),
    }),
  remove: (name: string) =>
    call<undefined>(`/admin/users/${encodeURIComponent(name)}`, { method: "DELETE" }),
};

export const api = {
  storage: () => call<Storage>("/storage"),
  /** Opens this PC's own file window; answers when the user has picked, nothing if
   *  they cancelled. ``previews``: picked images that are too small to use. */
  pick: (what: PickWhat, start?: string) =>
    call<{ paths: string[]; previews: string[] }>("/storage/pick", {
      method: "POST",
      body: JSON.stringify({ what, start: start ?? null }),
    }),
  images: (root: string, path = "", deep = true) =>
    call<{ images: FolderImage[]; cut: boolean }>(
      `/storage/${encodeURIComponent(root)}/images?path=${encodeURIComponent(path)}&deep=${deep}`,
    ),
  folder: (root: string, path = "") =>
    call<Listing>(`/storage/${encodeURIComponent(root)}?path=${encodeURIComponent(path)}`),
  /** ``key``: sent again with the same one, a mission whose answer was lost is not queued twice. */
  submit: (m: MissionBody, key: string) =>
    call<{ job_id: string }>("/missions", {
      method: "POST",
      body: JSON.stringify(m),
      headers: { "idempotency-key": key },
    }),
  control: (jobId: string, action: "pause" | "resume" | "stop" | "rerun", image?: string) =>
    call<undefined>(
      `/jobs/${encodeURIComponent(jobId)}/${action}` +
        (image ? `?image=${encodeURIComponent(image)}` : ""),
      { method: "POST" },
    ),
  remove: (jobId: string) =>
    call<undefined>(`/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" }),
};

export interface Basemap {
  id: string;
  name: string;
  url: string;
  attribution: string;
  max_zoom: number;
  reference?: boolean; // missions may use it as the orthophoto, once warned
}

export type Footprint = { ring: [number, number][] } | { error: string };

// The server takes 200 paths a request (MAX_FOOTPRINTS), and a URL stays well under the
// 16 KiB a request line may hold: a mission of up to 10 000 images goes in several.
const FOOTPRINTS_PER_CALL = 200;
const QUERY_CHARS = 8000;

function footprintQueries(paths: string[]): string[] {
  const out: string[] = [];
  let parts: string[] = [];
  let chars = 0;
  for (const p of paths) {
    const part = `path=${encodeURIComponent(p)}`;
    if (
      parts.length &&
      (parts.length >= FOOTPRINTS_PER_CALL || chars + part.length > QUERY_CHARS)
    ) {
      out.push(parts.join("&"));
      parts = [];
      chars = 0;
    }
    parts.push(part);
    chars += part.length + 1;
  }
  if (parts.length) out.push(parts.join("&"));
  return out;
}

export const mapApi = {
  config: () => call<{ basemaps: Basemap[] }>("/web-config"),
  footprints: async (paths: string[]) => {
    const found = await Promise.all(
      footprintQueries(paths).map((q) => call<Record<string, Footprint>>(`/footprints?${q}`)),
    );
    return Object.assign({}, ...found) as Record<string, Footprint>;
  },
};

/** (west, south, east, north), WGS 84 degrees. */
export type Box = [number, number, number, number];

/** MultiPolygon coordinates in WGS 84: polygons of an outer ring and its holes. */
export type Polygons = [number, number][][][];

export interface SavedAoi {
  id: string;
  name: string;
  description: string;
  polygons: Polygons;
  source_crs: string;
  box: Box;
  created_at: number;
  created_by: string;
}

/** The text of an error, for the screen. */
export const why = (e: unknown) => (e instanceof Error ? e.message : String(e));

export const aoiApi = {
  list: () => call<SavedAoi[]>("/aois"),
  save: (name: string, polygons: Polygons, by: string, sourceCrs = "EPSG:4326") =>
    call<{ id: string }>("/aois", {
      method: "POST",
      body: JSON.stringify({ aoi: { name, polygons, source_crs: sourceCrs }, by }),
    }),
  remove: (id: string) => call<undefined>(`/aois/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

// The point editor (FR-REV-002, FR-REV-003).

/** One point in one image, as the mission's GCP file holds it (georeg.gcp). */
export interface GcpRow {
  id: string;
  image: string; // the mission's image name: the file name without its suffix
  line: number;
  sample: number;
  lon: number;
  lat: number;
  height: number | null; // above the ellipsoid; null: from the DEM
  source: "orthophoto" | "gnss";
  accuracy_m: number;
  use: "control" | "check" | "off";
  source_name: string;
}

/** A view around a point: its picture, and where its pixels are. */
export interface Chip {
  url: string; // an object URL; revoke it when replaced
  origin?: [number, number, number]; // image: line0, sample0, file pixels per screen pixel
  corners?: [number, number][]; // orthophoto: (lon, lat), clockwise from the top left
}

/** A run's QA file, as far as the point editor reads it. */
export interface QaSummary {
  image: string;
  grade: string;
  reasons: string[];
  gcps: {
    check_ce90_m: number | null;
    outliers: number;
    points: {
      id: string;
      use: string;
      outlier: boolean;
      residual_m: { line: number | null; sample: number | null };
    }[];
  } | null;
}

/** A library point proposed in an image: where its RPC puts it. */
export interface Proposed {
  id: string;
  name: string;
  lon: number;
  lat: number;
  height: number | null;
  source: "orthophoto" | "gnss";
  accuracy_m: number;
  source_name: string;
  line: number;
  sample: number;
}

const q = (params: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])).toString();

async function chip(path: string, header: string): Promise<{ url: string; header: string }> {
  const r = await fetch(path);
  if (!r.ok) throw await failure(r);
  return { url: URL.createObjectURL(await r.blob()), header: r.headers.get(header) ?? "" };
}

export const pointApi = {
  imageChip: async (
    path: string,
    line: number,
    sample: number,
    size: number,
    zoom: number,
  ): Promise<Chip> => {
    const c = await chip(`/chips/image?${q({ path, line, sample, size, zoom })}`, "X-Chip-Origin");
    return { url: c.url, origin: c.header.split(",").map(Number) as [number, number, number] };
  },
  orthoChip: async (
    path: string,
    lon: number,
    lat: number,
    size: number,
    zoom: number,
  ): Promise<Chip> => {
    const c = await chip(`/chips/ortho?${q({ path, lon, lat, size, zoom })}`, "X-Chip-Corners");
    const corners = c.header.split(";").map((p) => p.split(",").map(Number) as [number, number]);
    return { url: c.url, corners };
  },
  locate: (path: string, lon: number, lat: number) =>
    call<{ line: number; sample: number }>(`/locate?${q({ path, lon, lat })}`),
  load: (path: string) => call<Record<keyof GcpRow, string>[]>(`/gcp-file?${q({ path })}`),
  save: (path: string, rows: GcpRow[], by: string) =>
    call<undefined>(`/gcp-file?${q({ path })}`, {
      method: "PUT",
      body: JSON.stringify({ rows, by }),
    }),
  qa: (path: string) => call<QaSummary>(`/qa?${q({ path })}`),
  areas: () => call<Record<string, number>>("/gcp-library"),
  propose: (area: string, image: string, dem: string[]) =>
    call<Proposed[]>(
      `/gcp-library/${encodeURIComponent(area)}/proposals?${q({ image })}` +
        dem.map((d) => `&dem=${encodeURIComponent(d)}`).join(""),
    ),
};

/** What the review of a finished image shows (georeg.coordinator.review). */
export interface Review {
  unit: string; // the image, or <image>@<area>
  qa: string; // its QA JSON, stored
  grade: string | null;
  ce90_m: number | null; // the graded CE90, metres
  before: { image: string; rpc: string | null }; // rpc: the supplier's sidecar, if given apart
  after: { image: string; rpc: string } | null; // null: graded D or F, nothing exported
  ortho: string | null;
  dem: string[];
  geoid: string | null;
  area: string | null;
}

/** A web-map tile URL template ({z}/{x}/{y}) for an image through an RPC over the DEM. */
export function imageTiles(
  image: string,
  rpc: string | null,
  r: Pick<Review, "dem" | "geoid">,
  whole?: string,
) {
  const p = new URLSearchParams({ image });
  if (rpc) p.set("rpc", rpc);
  for (const d of r.dem) p.append("dem", d);
  if (r.geoid) p.set("geoid", r.geoid);
  if (whole && whole !== image) p.set("whole", whole);
  return `/tiles/image/{z}/{x}/{y}.png?${p.toString()}`;
}

/** A web-map tile URL template for a georeferenced file: the orthophoto. */
export const geoTiles = (path: string) =>
  `/tiles/geo/{z}/{x}/{y}.png?${new URLSearchParams({ path }).toString()}`;

/** Where an image's PDF report is downloaded from (FR-OUT-007). */
export const reportUrl = (jobId: string, unit: string) =>
  `/jobs/${encodeURIComponent(jobId)}/report?${new URLSearchParams({ unit })}`;

/** An image's PDF report, as a file; ApiError saying why when it cannot be made. */
export async function fetchReport(jobId: string, unit: string): Promise<Blob> {
  const r = await fetch(reportUrl(jobId, unit));
  if (!r.ok) throw await failure(r);
  return r.blob();
}

export const reviewApi = {
  get: (jobId: string, unit: string) =>
    call<Review>(`/jobs/${encodeURIComponent(jobId)}/review?${new URLSearchParams({ unit })}`),
};

/** An image catalogue (STAC) users search (FR-SRC-001). */
export interface Catalogue {
  id: string;
  name: string;
  held: boolean; // its products may be downloaded (FR-SRC-003)
  terms_acknowledged: boolean;
}

/** One image a search found; null where the catalogue does not say. */
export interface FoundImage {
  id: string;
  collection: string | null;
  datetime: string | null;
  footprint: { type: string; coordinates: unknown } | null;
  bbox: number[] | null;
  cloud_cover: number | null;
  off_nadir: number | null;
  gsd: number | null;
  sensor: string | null;
  data?: "eo" | "sar" | null; // optical or radar, when its catalogue says
  preview: boolean;
  downloadable: boolean;
}

export interface ImageQuery {
  connection: string;
  bbox: Box;
  start?: string | undefined;
  end?: string | undefined;
  max_cloud?: number | undefined;
  max_off_nadir?: number | undefined;
  sensors?: string[];
}

export interface ImageDownload {
  id: string;
  connection: string;
  collection: string;
  item: string;
  folder: string; // stored: root:a/b
  state: "queued" | "running" | "done" | "failed";
  bytes: number;
  files: string[];
  error: string | null;
}

export const searchApi = {
  catalogues: () =>
    call<{ catalogues: Catalogue[]; downloads: boolean }>("/image-search/catalogues"),
  search: (q: ImageQuery) =>
    call<{ catalogue: string; downloads: boolean; items: FoundImage[] }>("/image-search", {
      method: "POST",
      body: JSON.stringify(q),
    }),
  previewUrl: (cid: string, collection: string, item: string) =>
    `/image-search/${encodeURIComponent(cid)}/preview?collection=${encodeURIComponent(
      collection,
    )}&item=${encodeURIComponent(item)}`,
  download: (connection: string, collection: string, item: string) =>
    call<ImageDownload>("/image-search/downloads", {
      method: "POST",
      body: JSON.stringify({ connection, collection, item }),
    }),
  downloads: () => call<ImageDownload[]>("/image-search/downloads"),
};

// Mission workflows (georeg.workflow): missions that run by themselves on images as they come.

export const WORKFLOW_MODES = ["folder", "online", "historic", "hybrid"] as const;
export type WorkflowMode = (typeof WORKFLOW_MODES)[number];

export interface WorkflowBody {
  name: string;
  mode: WorkflowMode;
  folder?: string;
  existing?: boolean;
  search?: {
    connection: string;
    area: { type: "MultiPolygon"; coordinates: Polygons };
    start?: string; // ISO 8601, with its time zone
    end?: string;
    max_cloud?: number;
    data?: "eo" | "sar";
    min_cover: number; // percent of the area
    sensors: string[];
    max_past?: number;
  };
  interval_s: number;
  alert: boolean;
  profile: Partial<MissionBody>; // without its owner and images
}

export interface Workflow extends WorkflowBody {
  id: string;
  owner: string;
  state: "active" | "paused" | "stopped" | "done";
  checked_at: number | null;
  error: string | null;
  note: string | null;
  counts: Partial<Record<WorkflowItem["state"], number>> & { unseen: number };
}

/** An image, a product or a movie a workflow found, and what became of it. */
export interface WorkflowItem {
  id: string;
  name: string;
  state: "found" | "downloading" | "running" | "done" | "failed" | "listed" | "duplicate";
  found_at: number;
  path: string | null;
  info: Partial<FoundImage> & { cover?: number | null }; // a catalogue's product only
  job_id: string | null;
  units: string[]; // its job's images
  reason: string | null;
}

export const workflowApi = {
  list: () => call<Workflow[]>("/workflows"),
  add: (w: WorkflowBody, by: string) =>
    call<Workflow>(`/workflows?${q({ by })}`, { method: "POST", body: JSON.stringify(w) }),
  control: (id: string, action: "pause" | "resume" | "stop") =>
    call<Workflow>(`/workflows/${id}/${action}`, { method: "POST" }),
  remove: (id: string) => call<undefined>(`/workflows/${id}`, { method: "DELETE" }),
  items: (id: string) => call<WorkflowItem[]>(`/workflows/${id}/items`),
  seen: (id: string) => call<undefined>(`/workflows/${id}/seen`, { method: "POST" }),
  retry: (id: string, item: string) =>
    call<WorkflowItem>(`/workflows/${id}/items/${item}/retry`, { method: "POST" }),
};

// Map services (FR-CON-001 to 007): a WMS or WMTS missions take their orthophoto from.

/** A saved connection as every user sees it: no address, no sign-in. */
export interface MapService {
  id: string;
  name: string;
  kind: string;
  terms_acknowledged: boolean;
  changed_at: number;
  basemap?: boolean; // it is the map's own satellite basemap
}

export interface ServiceConnection {
  url: string;
  auth: { kind: string; username?: string; password?: string } | null;
  add_ons: Record<string, string>; // the text after the address: name, value
}

export interface ServiceLayer {
  kind: string;
  layer?: string;
  style?: string;
  format?: string;
  crs?: string; // WMS
  version?: string; // WMS
  max_piece_px?: number; // WMS
  tile_matrix_set?: string; // WMTS
}

export interface NewService {
  name: string;
  source: { connection: ServiceConnection; layer: ServiceLayer };
  terms_url: string | null;
  cache_allowed: boolean;
  test_point: [number, number] | null;
}

/** A saved connection as an administrator sees it, each secret hidden. */
export interface AdminService extends NewService, MapService {
  request_url: string;
}

export type ServiceTest =
  | { ok: false; error: string }
  | { ok: true; open_ms: number; tile_ms: number; first_tile_png: string | null };

export interface OfferedLayer {
  name: string;
  title: string;
  styles: string[];
  crs?: string[]; // WMS
  formats?: string[]; // WMTS
  tile_matrix_sets?: string[]; // WMTS
}

export interface LayersOffered {
  version?: string; // WMS
  formats?: string[]; // WMS
  max_size?: [number | null, number | null]; // WMS: the largest picture, pixels
  layers: OfferedLayer[];
  tile_matrix_sets?: Record<string, string>; // WMTS: name, CRS
}

/** Where missions' orthophotos from map services are fetched to. */
export interface ReferenceFolder {
  folder: string | null;
  fixed: boolean; // set on the server's command line
  lasting: boolean; // saved services outlast a restart
}

const send = (method: string, body: unknown) => ({ method, body: JSON.stringify(body) });

/** Where missions that name no DEM tiles get their heights (georeg.coordinator.height_source). */
export interface HeightSource {
  source: "glo30" | null;
  offered: boolean; // false in restricted mode: no outbound connections
}

export const heightApi = {
  source: () => call<HeightSource>("/height-source"),
  /** ``problem``: why the source does not answer now; the choice is saved all the same. */
  setSource: (source: HeightSource["source"]) =>
    call<HeightSource & { problem: string | null }>("/height-source", send("PUT", { source })),
};

type Saved = AdminService & { test: ServiceTest | null };

export const serviceApi = {
  list: () => call<MapService[]>("/connections"),
  all: () => call<AdminService[]>("/connections"), // for administrators
  add: (s: NewService) => call<Saved>("/connections", send("POST", s)),
  change: (id: string, s: NewService) => call<Saved>(`/connections/${id}`, send("PUT", s)),
  remove: (id: string) => call<undefined>(`/connections/${id}`, { method: "DELETE" }),
  test: (id: string) => call<ServiceTest>(`/connections/${id}/test`, { method: "POST" }),
  acknowledge: (id: string) =>
    call<AdminService>(`/connections/${id}/acknowledge-terms`, { method: "POST" }),
  layers: (connection: ServiceConnection, kind: string, saved?: string) =>
    call<LayersOffered>("/connection-layers", send("POST", { connection, kind, saved })),
  /** Lets missions use the satellite basemap: its warning was accepted. */
  useBasemap: () => call<MapService>("/basemap-reference", { method: "POST" }),
  folder: () => call<ReferenceFolder>("/reference-folder"),
  setFolder: (folder: string) =>
    call<ReferenceFolder>("/reference-folder", send("PUT", { folder })),
};

/** A web-map tile URL template for a saved map service, through the coordinator; a changed
 *  service has another, so the browser shows none it kept of the old one. */
export const serviceTiles = (s: MapService) =>
  `/connections/${s.id}/tiles/{z}/{x}/{y}.png?v=${s.changed_at}`;
