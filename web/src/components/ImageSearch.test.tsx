import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { FoundImage, ImageDownload } from "../api";
import { ImageSearch } from "./ImageSearch";

const CID = "a".repeat(32);
const found: FoundImage = {
  id: "scene-1",
  collection: "archive",
  datetime: "2026-05-01T08:00:00Z",
  footprint: { type: "Polygon", coordinates: [] },
  bbox: null,
  cloud_cover: 4,
  off_nadir: null,
  gsd: 0.31,
  sensor: "worldview-3",
  preview: true,
  downloadable: true,
};
const done: ImageDownload = {
  id: "d1",
  connection: CID,
  collection: "archive",
  item: "scene-1",
  folder: "inputs:downloads/me/archive/scene-1",
  state: "done",
  bytes: 2048,
  files: ["IMG.TIF"],
  error: null,
};

let sent: { url: string; body: unknown }[] = [];

function fakeFetch(input: string, init?: RequestInit): Promise<Response> {
  const url = new URL(input, "http://127.0.0.1");
  const json = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)));
  if (init?.body) sent.push({ url: url.pathname, body: JSON.parse(init.body as string) });
  switch (url.pathname) {
    case "/image-search/catalogues":
      return json({
        downloads: true,
        catalogues: [{ id: CID, name: "Vendor", held: true, terms_acknowledged: true }],
      });
    case "/image-search":
      return json({ catalogue: "Vendor", downloads: true, items: [found] });
    case "/image-search/downloads":
      return json(init?.method === "POST" ? { ...done, state: "queued" } : [done]);
    case "/storage/inputs":
      return json({
        root: "inputs",
        path: "downloads/me/archive/scene-1",
        folders: [],
        files: [
          { name: "IMG.TIF", path: "inputs:downloads/me/archive/scene-1/IMG.TIF", size: 9 },
          { name: "IMG_RPC.TXT", path: "inputs:downloads/me/archive/scene-1/IMG_RPC.TXT", size: 1 },
        ],
        kinds: { "IMG.TIF": "image", "IMG_RPC.TXT": "rpc" },
        cut: false,
      });
  }
  return Promise.resolve(new Response("{}", { status: 404 }));
}

describe("image search", () => {
  beforeEach(() => {
    sent = [];
    vi.stubGlobal("fetch", vi.fn(fakeFetch));
  });
  afterEach(() => vi.unstubAllGlobals());

  it("searches the map's view and lists what it found, with previews", async () => {
    const onFound = vi.fn();
    render(
      <ImageSearch
        view={[34, 31, 35, 32]}
        aoiBox={null}
        onFound={onFound}
        hovered={undefined}
        onHover={() => undefined}
        onAdd={() => undefined}
        onClose={() => undefined}
      />,
    );
    await screen.findByRole("option", { name: "Vendor" });
    await userEvent.type(screen.getByLabelText("Cloud at most (%)"), "10");
    await userEvent.type(screen.getByLabelText("Sensors"), "worldview-3, pleiades-neo");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    const list = await screen.findByRole("list", { name: "1 image found" });
    expect(within(list).getByText("scene-1")).toBeInTheDocument();
    expect(sent[0]).toEqual({
      url: "/image-search",
      body: {
        connection: CID,
        bbox: [34, 31, 35, 32],
        max_cloud: 10,
        sensors: ["worldview-3", "pleiades-neo"],
      },
    });
    expect(onFound).toHaveBeenCalledWith([found]);
    expect(screen.getByRole("img", { name: "Preview of scene-1" })).toHaveAttribute(
      "src",
      `/image-search/${CID}/preview?collection=archive&item=scene-1`,
    );
    expect(screen.getByText(/cloud 4% · off-nadir unknown · 0.31 m/)).toBeInTheDocument();
  });

  it("downloads a held product and adds its images to the mission", async () => {
    const onAdd = vi.fn();
    render(
      <ImageSearch
        view={[34, 31, 35, 32]}
        aoiBox={null}
        onFound={() => undefined}
        hovered={undefined}
        onHover={() => undefined}
        onAdd={onAdd}
        onClose={() => undefined}
      />,
    );
    await screen.findByRole("option", { name: "Vendor" });
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    await userEvent.click(await screen.findByRole("button", { name: "Download" }));
    expect(sent.at(-1)).toEqual({
      url: "/image-search/downloads",
      body: { connection: CID, collection: "archive", item: "scene-1" },
    });
    await userEvent.click(
      screen.getAllByRole("button", { name: "Add to the mission" })[0] as HTMLElement,
    );
    await waitFor(() =>
      expect(onAdd).toHaveBeenCalledWith(["inputs:downloads/me/archive/scene-1/IMG.TIF"]),
    );
  });
});
