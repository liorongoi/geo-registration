// A map service as an administrator types it, and the connection it is saved as
// (georeg.connectors.library.SavedConnection).
import type {
  AdminService,
  LayersOffered,
  NewService,
  OfferedLayer,
  ServiceConnection,
  ServiceLayer,
} from "./api";
import type { Key } from "./i18n";

export type Kind = "wms" | "wmts";

export interface ServiceForm {
  name: string;
  kind: Kind;
  kindPicked: boolean; // by the administrator: the address does not change it
  url: string;
  user: string;
  password: string;
  extra: string; // what follows the ? in the address: name=value&name=value
  layer: ServiceLayer | null; // the layer picked, once the service's layers are read
  cache: boolean; // the provider's terms let copies be kept
  terms: boolean; // the terms are read and allow this use
}

export const emptyForm: ServiceForm = {
  name: "",
  kind: "wmts",
  kindPicked: false,
  url: "",
  user: "",
  password: "",
  extra: "",
  layer: null,
  cache: false,
  terms: false,
};

// What the app writes into every request itself: never part of a service's own address.
const OGC = new Set(
  (
    "service request version layer layers style styles format crs srs bbox width height " +
    "transparent tilematrixset tilematrix tilerow tilecol"
  ).split(" "),
);

const decode = (s: string) => {
  try {
    return decodeURIComponent(s);
  } catch {
    return s; // a lone %, as typed
  }
};

/** The parts of an address's query that are the service's own, as they stand in it. */
const own = (query: string) =>
  query
    .trim()
    .replace(/^[?&]+/, "")
    .split("&")
    .filter((p) => p && !OGC.has(decode(p.split("=")[0] ?? "").toLowerCase()));

/** A whole address, as the service's owner gives it, taken apart: the user name and
 *  password before the host, and the service's own text after the ?. Nothing it lacks
 *  replaces what is typed already. */
export function splitAddress(f: ServiceForm): ServiceForm {
  const m = /^(https?:\/\/)(?:([^/?#]*)@)?([^?#]*)(?:\?([^#]*))?(?:#.*)?$/i.exec(f.url.trim());
  if (!m) return f;
  const [, scheme = "", signIn, rest = "", query = ""] = m;
  const out = { ...f, url: scheme + rest };
  if (signIn) {
    const at = signIn.indexOf(":");
    out.user = decode(at < 0 ? signIn : signIn.slice(0, at));
    if (at >= 0) out.password = decode(signIn.slice(at + 1));
  }
  const had = new Set(own(f.extra));
  // In a whole address a + is a space; in the extra text, which may be typed, it is a +.
  const said = own(query).map((p) => p.replace(/\+/g, "%20"));
  out.extra = [...had, ...said.filter((p) => !had.has(p))].join("&");
  const named = /(?:^|&)service=(wmts|wms)(?:&|$)/i.exec(query)?.[1];
  const last = f.kindPicked ? undefined : /\/(wmts|wms)\/?$/i.exec(rest)?.[1];
  const kind = (named ?? last)?.toLowerCase() as Kind | undefined;
  if (kind && kind !== f.kind) {
    out.kind = kind;
    out.layer = null;
  }
  return out;
}

/** The connection a form gives; the rest of ``before``, the saved one, is kept. */
export function toConnection(f: ServiceForm, before?: ServiceConnection): ServiceConnection {
  const signIn = f.user.trim()
    ? { kind: "basic", username: f.user.trim(), password: f.password }
    : // A sign-in of another kind, set through the API, is not shown here: it stays.
      before?.auth && before.auth.kind !== "basic"
      ? before.auth
      : null;
  return {
    ...before,
    url: f.url.trim(),
    auth: signIn,
    add_ons: Object.fromEntries(
      own(f.extra).map((p) => {
        const at = p.indexOf("=");
        return [decode(p.slice(0, at)), decode(p.slice(at + 1))];
      }),
    ),
  };
}

export function toService(f: ServiceForm, layer: ServiceLayer, before?: AdminService): NewService {
  return {
    name: f.name.trim(),
    source: { connection: toConnection(f, before?.source.connection), layer },
    terms_url: before?.terms_url ?? null,
    cache_allowed: f.cache,
    test_point: before?.test_point ?? null,
  };
}

/** A saved service as the form shows it; its secrets as the hidden text the server gives,
 *  which keeps them when sent back. */
export function fromService(s: AdminService): ServiceForm {
  const { connection: c, layer } = s.source;
  const basic = c.auth?.kind === "basic" ? c.auth : null;
  return {
    name: s.name,
    kind: layer.kind as Kind,
    kindPicked: true,
    url: c.url,
    user: basic?.username ?? "",
    password: basic?.password ?? "",
    extra: Object.entries(c.add_ons)
      .map(([k, v]) => `${encodeURIComponent(k)}=${v}`)
      .join("&"),
    layer,
    cache: s.cache_allowed,
    terms: s.terms_acknowledged,
  };
}

/** What keeps the address from being asked for its layers, as a message key. */
export function problem(f: ServiceForm): Key | null {
  if (!/^https?:\/\/[^/]+/i.test(f.url.trim())) return "svc.need.url";
  if (f.password && !f.user.trim()) return "svc.need.user";
  if (own(f.extra).some((p) => p.indexOf("=") < 1)) return "svc.need.extra";
  return null;
}

// The picture size the server asks a WMS for, unless the service allows less.
const PIECE_PX = 2048;
const MERCATOR = /(?:3857|900913|GoogleMapsCompatible)$/i;
const first = (all: string[], ...wanted: string[]) =>
  wanted.find((w) => all.includes(w)) ?? all[0] ?? "";

/** The tile matrix sets of a WMTS layer the app can use. */
export const matrixSets = (l: OfferedLayer, o: LayersOffered) =>
  (l.tile_matrix_sets ?? []).filter((s) => o.tile_matrix_sets?.[s] !== undefined);

/** Layer ``l`` of what a service offers, set up with the best it has: PNG (it keeps the
 *  pixels as they are), and Web Mercator, the map's own grid. */
export function pickLayer(kind: Kind, l: OfferedLayer, o: LayersOffered): ServiceLayer {
  if (kind === "wms") {
    const crs = l.crs ?? [];
    return {
      kind,
      layer: l.name,
      style: "",
      format: first(o.formats ?? [], "image/png", "image/jpeg") || "image/png",
      crs: crs.find((c) => c === "EPSG:3857") ?? crs.find((c) => /^EPSG:/i.test(c)) ?? "EPSG:3857",
      version: o.version?.startsWith("1.1") ? "1.1.1" : "1.3.0",
      max_piece_px: Math.max(
        64,
        Math.min(PIECE_PX, ...(o.max_size ?? []).map((v) => v ?? PIECE_PX)),
      ),
    };
  }
  const sets = matrixSets(l, o);
  return {
    kind,
    layer: l.name,
    style: "",
    format: first(l.formats ?? [], "image/png", "image/jpeg") || "image/png",
    tile_matrix_set:
      sets.find((s) => MERCATOR.test(o.tile_matrix_sets?.[s] ?? "")) ?? sets[0] ?? "",
  };
}

/** ``was``, set up before, on what the service offers now: each choice it still has is
 *  kept, the others are picked again. */
export function stillOffered(
  kind: Kind,
  was: ServiceLayer,
  l: OfferedLayer,
  o: LayersOffered,
): ServiceLayer {
  const now = pickLayer(kind, l, o);
  const keep = (value: string | undefined, all: string[] | undefined) =>
    value !== undefined && all?.includes(value) ? value : undefined;
  const style = keep(was.style, l.styles);
  const format = keep(was.format, kind === "wms" ? o.formats : l.formats);
  const crs = kind === "wms" ? keep(was.crs, l.crs) : undefined;
  const set = kind === "wmts" ? keep(was.tile_matrix_set, matrixSets(l, o)) : undefined;
  return {
    ...was,
    ...now,
    ...(style !== undefined && { style }),
    ...(format !== undefined && { format }),
    ...(crs !== undefined && { crs }),
    ...(set !== undefined && { tile_matrix_set: set }),
  };
}

/** Whether two addresses are on one provider's server: what its terms were read for. */
export function sameServer(a: string, b: string): boolean {
  try {
    return new URL(a).origin === new URL(b).origin;
  } catch {
    return a === b; // still being typed
  }
}
