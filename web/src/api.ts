// The coordinator's API (src/georeg/coordinator/api.py), as the screens use it.

export type JobState = "queued" | "running" | "paused" | "stopped" | "done";
export type ImageState = "waiting" | "running" | "paused" | "stopped" | "succeeded" | "failed";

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
  owner: string;
  state: JobState;
  submitted_at: number; // seconds since the epoch
  position: number | null;
  progress: number;
  images: ImageStatus[];
  events: string[];
}

export type FileKind = "image" | "rpc" | "dem" | "gcp" | "other";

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

export interface MissionBody {
  owner: string;
  images: { path: string }[];
  ortho: string | null;
  dem: string[];
  geoid?: string;
  output: string;
  target_ce90_m: number;
  vendor_ce90_m: number;
  adjustment?: "image" | "joint";
  ortho_export?: { crs: string };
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

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, {
    ...init,
    headers: { "content-type": "application/json", ...init?.headers },
  });
  if (!r.ok) {
    let body: unknown = null;
    try {
      body = await r.json();
    } catch {
      // not JSON: the status says enough
    }
    const found = details(body);
    throw new ApiError(r.status, found.length ? found : [`${r.status} ${r.statusText}`]);
  }
  return (r.status === 204 ? undefined : await r.json()) as T;
}

export const api = {
  roots: () => call<{ roots: string[] }>("/storage").then((r) => r.roots),
  folder: (root: string, path = "") =>
    call<Listing>(`/storage/${encodeURIComponent(root)}?path=${encodeURIComponent(path)}`),
  submit: (m: MissionBody) =>
    call<{ job_id: string }>("/missions", { method: "POST", body: JSON.stringify(m) }),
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
}

export type Footprint = { ring: [number, number][] } | { error: string };

export const mapApi = {
  config: () => call<{ basemaps: Basemap[] }>("/web-config"),
  footprints: (paths: string[]) =>
    call<Record<string, Footprint>>(
      `/footprints?${paths.map((p) => `path=${encodeURIComponent(p)}`).join("&")}`,
    ),
};
