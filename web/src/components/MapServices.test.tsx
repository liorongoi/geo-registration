import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AdminService, LayersOffered } from "../api";
import { emptyForm, fromService, problem, splitAddress, toConnection } from "../mapservice";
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
  request_url: `https://dana:${HIDDEN}@maps.test/wmts?sitekey=${HIDDEN}`,
  terms_acknowledged: false,
};

let services: AdminService[] = [];
let sent: { method: string; url: string; body: unknown }[] = [];
let layersFail = "";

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
  if (url.endsWith("/acknowledge-terms")) {
    services = [{ ...saved, terms_acknowledged: true }];
    return json(services[0]);
  }
  return json({}, 404);
}

const folder = { folder: "out:refs", fixed: false, lasting: true };
const open = () =>
  render(<MapServices folder={folder} onChanged={() => undefined} onClose={() => undefined} />);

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
});
