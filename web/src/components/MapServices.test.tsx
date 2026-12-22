import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AdminService,
  HeightSource,
  LayersOffered,
  OfferedLayer,
  ReferenceFolder,
} from "../api";
import {
  emptyForm,
  fromService,
  pickLayer,
  problem,
  splitAddress,
  stillOffered,
  toConnection,
} from "../mapservice";
import { MapServices } from "./MapServices";

const HIDDEN = "**********";
const CID = "a".repeat(32);
const offered: LayersOffered = {
  layers: [
    {
      name: "base",
      title: "Base map",
      styles: ["d"],
      formats: ["image/jpeg"],
      tile_matrix_sets: ["itm"],
    },
    {
      name: "ortho",
      title: "Ortho 2026",
      styles: ["d"],
      formats: ["image/jpeg", "image/png"],
      tile_matrix_sets: ["odd", "itm", "web"],
    },
  ],
  tile_matrix_sets: { itm: "urn:ogc:def:crs:EPSG::2039", web: "urn:ogc:def:crs:EPSG::3857" },
};
const saved: AdminService = {
  id: CID,
  name: "Site ortho",
  kind: "wmts",
  source: {
    connection: {
      url: "https://maps.test/wmts",
      auth: { kind: "basic", username: "dana", password: HIDDEN },
      add_ons: { sitekey: HIDDEN },
    },
    layer: { kind: "wmts", layer: "ortho", style: "", format: "image/png", tile_matrix_set: "web" },
  },
  terms_url: null,
  cache_allowed: false,
  test_point: null,
  changed_at: 1,
  request_url: `https://dana:${HIDDEN}@maps.test/wmts?sitekey=${HIDDEN}`,
  terms_acknowledged: false,
};

let services: AdminService[] = [];
let sent: { method: string; url: string; body: unknown }[] = [];
let layersFail = "";
let heightsProblem: string | null = null;
let heightsFail = "";

function fakeFetch(url: string, init?: RequestInit): Promise<Response> {
  const method = init?.method ?? "GET";
  const body: unknown = init?.body ? JSON.parse(init.body as string) : undefined;
  if (method !== "GET") sent.push({ method, url, body });
  const json = (b: unknown, status = 200) =>
    Promise.resolve(new Response(JSON.stringify(b), { status }));
  if (url === "/connections" && method === "GET") return json(services);
  if (url === "/connection-layers")
    return layersFail ? json({ detail: layersFail }, 502) : json(offered);
  if (url === "/connections" || url === `/connections/${CID}`) {
    services = [saved];
    return json({ ...saved, test: { ok: false, error: "no layer 'x'" } });
  }
  if (url === "/height-source")
    return heightsFail
      ? json({ detail: heightsFail }, 409)
      : json({ ...(body as object), offered: true, problem: heightsProblem });
  if (url.endsWith("/acknowledge-terms")) {
    services = [{ ...saved, terms_acknowledged: true }];
    return json(services[0]);
  }
  return json({}, 404);
}

const folder: ReferenceFolder = { folder: "out:refs", fixed: false, lasting: true };
const open = (heights: HeightSource = { source: null, offered: true }, at = folder) => {
  const changed = vi.fn();
  render(
    <MapServices folder={at} heights={heights} onChanged={changed} onClose={() => undefined} />,
  );
  return changed;
};

describe("a map service's address", () => {
  it("is taken apart into its fields", () => {
    const f = splitAddress({
      ...emptyForm,
      url: " https://dana:p%40ss@maps.test:8443/geo/wms?SERVICE=WMS&REQUEST=GetCapabilities&map=/a b&sitekey=k-1#x",
      extra: "sitekey=k-1",
    });
    expect(f).toMatchObject({
      url: "https://maps.test:8443/geo/wms",
      user: "dana",
      password: "p@ss",
      extra: "sitekey=k-1&map=/a b",
      kind: "wms",
    });
    expect(toConnection(f)).toEqual({
      url: "https://maps.test:8443/geo/wms",
      auth: { kind: "basic", username: "dana", password: "p@ss" },
      add_ons: { sitekey: "k-1", map: "/a b" },
    });
  });

  it("keeps a user name and password that go after the ? there", () => {
    const f = splitAddress({
      ...emptyForm,
      url: "https://maps.test/wmts?user=dana&password=pw&code=x1",
    });
    expect(f.user).toBe("");
    expect(toConnection(f)).toMatchObject({
      auth: null,
      add_ons: { user: "dana", password: "pw", code: "x1" },
    });
  });

  it("leaves the type picked alone, whatever words the address holds", () => {
    const url = "https://wms.maps.test/geoserver/gwc/service/wmts";
    expect(splitAddress({ ...emptyForm, url }).kind).toBe("wmts");
    const picked = { ...emptyForm, kindPicked: true };
    expect(splitAddress({ ...picked, url: "https://maps.test/wms" }).kind).toBe("wmts");
    expect(splitAddress({ ...picked, url: "https://maps.test/x?service=WMS" }).kind).toBe("wms");
  });

  it("sends the extra text as it is typed", () => {
    const typed = { ...emptyForm, url: "https://maps.test/wmts", extra: "?key=a+b/c==&n=50%" };
    expect(problem(typed)).toBeNull();
    expect(toConnection(typed).add_ons).toEqual({ key: "a+b/c==", n: "50%" });
    const pasted = splitAddress({ ...emptyForm, url: "https://maps.test/wmts?name=my+site" });
    expect(toConnection(pasted).add_ons).toEqual({ name: "my site" });
  });

  it("sets a layer up with what the service offers", () => {
    const wms: LayersOffered = {
      version: "1.3.0",
      formats: ["image/jpeg"],
      max_size: [1024, null],
      layers: [{ name: "o", title: "o", styles: [], crs: ["CRS:84", "EPSG:2039"] }],
    };
    const [o] = wms.layers;
    expect(pickLayer("wms", o as OfferedLayer, wms)).toMatchObject({
      crs: "EPSG:2039",
      format: "image/jpeg",
      max_piece_px: 1024,
    });
    const was = { ...saved.source.layer, format: "image/jpeg", tile_matrix_set: "gone" };
    expect(stillOffered("wmts", was, offered.layers[1] as OfferedLayer, offered)).toMatchObject({
      format: "image/jpeg", // still offered: kept
      tile_matrix_set: "web",
    });
  });

  it("says what is wrong with it", () => {
    const f = { ...emptyForm, url: "https://maps.test/wmts" };
    expect(problem(f)).toBeNull();
    expect(problem({ ...f, url: "maps.test" })).toBe("svc.need.url");
    expect(problem({ ...f, password: "x" })).toBe("svc.need.user");
    expect(problem({ ...f, extra: "abc123" })).toBe("svc.need.extra");
  });

  it("keeps the hidden secrets, and a sign-in the form does not show", () => {
    expect(toConnection(fromService(saved), saved.source.connection)).toEqual(
      saved.source.connection,
    );
    const token = { ...saved.source.connection, auth: { kind: "token", token: HIDDEN } };
    const s = { ...saved, source: { ...saved.source, connection: token } };
    expect(toConnection(fromService(s), token)).toEqual(token);
  });
});

describe("the map services", () => {
  beforeEach(() => {
    services = [];
    sent = [];
    layersFail = "";
    heightsProblem = null;
    heightsFail = "";
    vi.stubGlobal("fetch", vi.fn(fakeFetch));
    HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
      this.open = true;
    };
  });
  afterEach(() => vi.unstubAllGlobals());

  it("adds a service: its address, its layer from the list, its terms", async () => {
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Add a service" }));
    await userEvent.type(screen.getByLabelText("Name"), "Site ortho");
    await userEvent.type(screen.getByLabelText("Address (URL)"), "https://maps.test/wmts");
    await userEvent.type(screen.getByLabelText("User name"), "dana");
    await userEvent.type(screen.getByLabelText("Password"), "pw");
    await userEvent.type(screen.getByLabelText("Extra text"), "sitekey=k-1");
    expect(screen.getByRole("button", { name: "Save and test" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Show layers" }));
    await userEvent.selectOptions(await screen.findByLabelText("Layer"), "ortho");
    expect(screen.getByLabelText("Tile grid")).toHaveValue("web"); // the map's own grid
    expect(screen.queryByRole("option", { name: /odd/ })).toBeNull(); // cannot be used
    await userEvent.click(screen.getByLabelText(/checked the provider's terms/));
    await userEvent.click(screen.getByRole("button", { name: "Save and test" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("no layer 'x'");
    const connection = {
      url: "https://maps.test/wmts",
      auth: { kind: "basic", username: "dana", password: "pw" },
      add_ons: { sitekey: "k-1" },
    };
    expect(sent.map((s) => s.url)).toEqual([
      "/connection-layers",
      "/connections",
      `/connections/${CID}/acknowledge-terms`,
    ]);
    expect(sent[0]?.body).toEqual({ connection, kind: "wmts" });
    expect(sent[1]?.body).toMatchObject({
      name: "Site ortho",
      cache_allowed: false,
      source: {
        connection,
        layer: { layer: "ortho", format: "image/png", tile_matrix_set: "web" },
      },
    });
  });

  it("changes a service without its secrets being typed again", async () => {
    services = [saved];
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Change Site ortho" }));
    await userEvent.type(screen.getByLabelText("Name"), " 2");
    await userEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      method: "PUT",
      url: `/connections/${CID}`,
      body: { name: "Site ortho 2", source: saved.source },
    });
  });

  it("asks for the terms again when the service moves to another provider", async () => {
    services = [{ ...saved, terms_acknowledged: true }];
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Change Site ortho" }));
    const terms = screen.getByLabelText(/checked the provider's terms/);
    expect(terms).toBeChecked();
    expect(terms).toBeDisabled();
    const url = screen.getByLabelText("Address (URL)");
    await userEvent.clear(url);
    await userEvent.type(url, "https://other.test/wmts");
    expect(terms).not.toBeChecked();
    expect(terms).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(sent).toHaveLength(1)); // saved, and nothing acknowledged
  });

  it("drops the layers of a service changed while they were read", async () => {
    let answer: (r: Response) => void = () => undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string, init?: RequestInit) =>
        url === "/connection-layers"
          ? new Promise<Response>((done) => (answer = done))
          : fakeFetch(url, init),
      ),
    );
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Add a service" }));
    await userEvent.type(screen.getByLabelText("Address (URL)"), "https://maps.test/wmts");
    await userEvent.click(screen.getByRole("button", { name: "Show layers" }));
    await userEvent.click(screen.getByRole("radio", { name: "WMS" }));
    answer(new Response(JSON.stringify(offered)));
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByLabelText("Layer")).toBeNull();
    expect(screen.getByRole("button", { name: "Save and test" })).toBeDisabled();
  });

  it("says why the layers cannot be read, and confirms terms from the list", async () => {
    layersFail = "the user name, password or token was refused (HTTP 401)";
    services = [saved];
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Terms allow it" }));
    await waitFor(() => expect(screen.queryByText(/Not in use yet/)).toBeNull());
    await userEvent.click(screen.getByRole("button", { name: "Change Site ortho" }));
    await userEvent.click(screen.getByRole("button", { name: "Show layers" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("was refused");
    expect(sent.at(-1)?.body).toMatchObject({ saved: CID });
  });

  it("turns online heights on for every mission, and tried at once", async () => {
    const user = userEvent.setup();
    const changed = open();
    await user.click(screen.getByRole("radio", { name: "Copernicus GLO-30" }));
    expect(await screen.findByText(/^It works/)).toBeInTheDocument();
    expect(sent.at(-1)).toEqual({
      method: "PUT",
      url: "/height-source",
      body: { source: "glo30" },
    });
    expect(changed).toHaveBeenCalled();
  });

  it("says why the online heights do not answer, or why the choice was refused", async () => {
    const user = userEvent.setup();
    heightsProblem = "cdn.proj.org cannot be reached from this server";
    open();
    await user.click(screen.getByRole("radio", { name: "Copernicus GLO-30" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Saved, but .*cdn\.proj\.org/);
    heightsFail = "for administrators only";
    await user.click(screen.getByRole("radio", { name: "Copernicus GLO-30" }));
    expect(await screen.findByText("for administrators only")).toBeInTheDocument();
  });

  it("asks for the folder for online heights, turns them off, and offers none in restricted mode", async () => {
    const user = userEvent.setup();
    open({ source: "glo30", offered: true }, { ...folder, folder: null });
    expect(screen.getByText(/choose the folder for fetched files, above/)).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "None" }));
    await waitFor(() => expect(sent.at(-1)?.body).toEqual({ source: null }));
    open({ source: null, offered: false });
    expect(screen.getByText(/restricted mode/)).toBeInTheDocument();
  });
});
