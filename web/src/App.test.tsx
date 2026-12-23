import { act, render, screen, within, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { JobStatus, Listing, Question } from "./api";

// OpenLayers needs a real canvas; the map is checked in the browser, not here.
vi.mock("./components/MapView", () => ({ MapView: () => null }));

class FakeSource {
  static OPEN = 1;
  readyState = 1;
  static last: FakeSource | null = null;
  listeners = new Map<string, (e: MessageEvent) => void>();
  onerror: (() => void) | null = null;
  constructor(readonly url: string) {
    FakeSource.last = this;
  }
  addEventListener(name: string, fn: (e: MessageEvent) => void) {
    this.listeners.set(name, fn);
  }
  close() {}
  emit(name: string, data: unknown) {
    this.listeners.get(name)?.({ data: JSON.stringify(data) } as MessageEvent);
  }
}

const listings: Record<string, Listing> = {
  "inputs:": {
    root: "inputs",
    path: "",
    folders: [{ name: "m1", path: "inputs:m1", size: 0 }],
    files: [],
    kinds: {},
    cut: false,
  },
  "inputs:m1": {
    root: "inputs",
    path: "m1",
    folders: [],
    files: [
      { name: "a.tif", path: "inputs:m1/a.tif", size: 1000 },
      { name: "a_RPC.TXT", path: "inputs:m1/a_RPC.TXT", size: 10 },
      { name: "b.tif", path: "inputs:m1/b.tif", size: 2000 },
      { name: "small.tif", path: "inputs:m1/small.tif", size: 20 },
    ],
    kinds: { "a.tif": "image", "a_RPC.TXT": "rpc", "b.tif": "image", "small.tif": "image" },
    cut: false,
  },
};

let posted: unknown[] = [];
let keys: (string | null)[] = []; // of the missions sent
let cut = false; // the connection drops before a mission's answer
let services: unknown[] = [];
let onlineHeights = false;
let own: Record<string, string> | null = null; // the folders of one's own PC
let picks: string[] = [];
let small = false; // a preview is among the images picked
let questions: Question[] = [];
let answers: { url: string; body: unknown }[] = [];

function fakeFetch(input: string, init?: RequestInit): Promise<Response> {
  const url = new URL(input, "http://127.0.0.1");
  const json = (body: unknown, status = 200) =>
    Promise.resolve(new Response(JSON.stringify(body), { status }));
  if (url.pathname === "/storage")
    return json({ roots: Object.keys(own ?? { inputs: "" }), folders: own });
  if (url.pathname === "/storage/pick") {
    const { what } = JSON.parse(String(init?.body)) as { what: string };
    picks.push(what);
    if (what === "folder") own = { ...own, delivery: "D:\\Delivery" };
    if (small) return json({ paths: ["inputs:m1/a.tif"], previews: ["inputs:m1/small.tif"] });
    return json({ paths: what === "folder" ? ["delivery:"] : ["inputs:m1/a.tif"], previews: [] });
  }
  if (url.pathname === "/storage/delivery/images") {
    const image = (name: string, width: number, rpc: boolean) => ({
      name,
      path: `delivery:P001/${name}`,
      below: `P001/${name}`,
      size: 1000,
      width,
      height: width,
      rpc,
      preview: !rpc,
    });
    return json({
      images: [image("full.tif", 35000, true), image("small.tif", 900, false)],
      cut: false,
    });
  }
  if (url.pathname === "/storage/inputs/images") {
    const at = url.searchParams.get("path");
    const image = (name: string, preview: boolean) => ({
      name,
      path: `inputs:m1/${name}`,
      below: name,
      size: 1000,
      width: preview ? 900 : 35000,
      height: 900,
      rpc: true,
      preview,
    });
    const images =
      at === "m1" ? [image("a.tif", false), image("b.tif", false), image("small.tif", true)] : [];
    return json({ images, cut: false });
  }
  if (url.pathname.startsWith("/storage/")) {
    const key = `${url.pathname.slice(9)}:${url.searchParams.get("path") ?? ""}`;
    return json(listings[key] ?? { detail: "no folder" }, listings[key] ? 200 : 404);
  }
  if (url.pathname === "/height-source" && onlineHeights)
    return json({ source: "glo30", offered: true });
  if (url.pathname === "/questions") return json(questions);
  if (url.pathname === "/web-config")
    return json({ basemaps: [{ id: "satellite", name: "Satellite", reference: true }] });
  if (url.pathname === "/connections") return json(services);
  if (url.pathname === "/reference-folder")
    return json({ folder: null, fixed: false, lasting: true });
  if (url.pathname === "/basemap-reference" && init?.method === "POST") {
    services = [
      {
        id: "s1",
        name: "Satellite map",
        kind: "xyz",
        terms_acknowledged: true,
        basemap: true,
        source: { layer: { kind: "xyz" } },
      },
    ];
    return json(services[0]);
  }
  if (url.pathname.includes("/questions/") && init?.method === "POST") {
    answers.push({ url: url.pathname, body: JSON.parse(String(init.body)) });
    questions = [];
    return Promise.resolve(new Response(null, { status: 204 }));
  }
  if (url.pathname === "/missions") {
    posted.push(JSON.parse(String(init?.body)));
    keys.push(new Headers(init?.headers).get("idempotency-key"));
    if (cut) return Promise.reject(new TypeError("Failed to fetch"));
    return json({ detail: ["inputs:m1/b.tif: no such file"] }, 422);
  }
  return json({ detail: "not found" }, 404);
}

beforeEach(() => {
  posted = [];
  keys = [];
  cut = false;
  services = [];
  own = null;
  picks = [];
  small = false;
  questions = [];
  answers = [];
  localStorage.clear();
  vi.stubGlobal("EventSource", FakeSource);
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
  // jsdom has no modal dialogs
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function (this: HTMLDialogElement) {
    this.open = false;
  };
});
afterEach(() => vi.unstubAllGlobals());

describe("the workspace", () => {
  it("shows every step at once and says what is still needed", () => {
    render(<App />);
    for (const step of ["Images", "Reference", "Accuracy", "Output"]) {
      expect(screen.getByRole("heading", { name: new RegExp(step) })).toBeInTheDocument();
    }
    expect(screen.getByText(/Still needed/).parentElement).toHaveTextContent(
      "your name (top right) · images · orthophoto · DEM tiles · supplier CE90 · output folder",
    );
    expect(screen.getByRole("button", { name: "Run mission" })).toBeDisabled();
  });

  it("offers no window of this PC on a site's server", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Add images" }));
    await screen.findByRole("button", { name: "m1" });
    expect(screen.queryByRole("button", { name: "Browse this PC…" })).toBeNull();
  });

  it("adds images picked in this PC's own window", async () => {
    own = { inputs: "C:\\work" };
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Add images" }));
    await user.click(await screen.findByRole("button", { name: "Browse this PC…" }));
    expect(await screen.findByRole("list", { name: "1 image" })).toHaveTextContent("a.tif");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(picks).toEqual(["images"]);
  });

  it("says that a small preview picked in the PC's window is not added", async () => {
    own = { inputs: "C:\\work" };
    small = true;
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Add images" }));
    await user.click(await screen.findByRole("button", { name: "Browse this PC…" }));
    expect(await screen.findByText(/Not added: small.tif/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Add 1" }));
    expect(screen.getByRole("list", { name: "1 image" })).toHaveTextContent("a.tif×");
  });

  it("adds a folder and offers its full-size images, previews apart", async () => {
    own = { inputs: "C:\\work" };
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Add images" }));
    await user.click(await screen.findByRole("button", { name: "Add a folder…" }));
    expect(await screen.findByLabelText("P001/full.tif")).toBeChecked();
    expect(screen.getByText("P001/small.tif")).toBeInTheDocument(); // shown, not offered
    expect(screen.getAllByRole("checkbox", { name: /\.tif/ })).toHaveLength(1);
    expect(screen.getByRole("combobox", { name: "Storage" })).toHaveDisplayValue("D:\\Delivery");
    await user.click(screen.getByRole("button", { name: "Add 1" }));
    expect(screen.getByRole("list", { name: "1 image" })).toHaveTextContent("full.tif×");
  });

  it("builds a mission from picked files and shows the coordinator's refusal", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Your name"), "lior");
    await user.click(screen.getByRole("button", { name: "Add images" }));
    const dialog = await screen.findByRole("dialog");
    await user.click(await within(dialog).findByRole("button", { name: "m1" }));
    await within(dialog).findByText("a_RPC.TXT");
    // neither the RPC nor the small preview is offered
    await waitFor(() => expect(within(dialog).getAllByRole("checkbox")).toHaveLength(2));
    await user.click(within(dialog).getByRole("button", { name: "Select all 2 here" }));
    await user.click(within(dialog).getByRole("button", { name: "Add 2" }));
    expect(screen.getByRole("list", { name: "2 images" })).toHaveTextContent("a.tif×b.tif×");

    await user.click(screen.getByRole("button", { name: "Image to image" }));
    await user.type(screen.getByLabelText("Supplier CE90"), "4.5");
    expect(screen.getByText(/Still needed/).parentElement).toHaveTextContent(
      "DEM tiles · output folder",
    );

    await user.click(screen.getByRole("button", { name: "Choose tiles" }));
    let pick = await screen.findByRole("dialog");
    await user.click(await within(pick).findByRole("button", { name: "m1" }));
    await user.click(await within(pick).findByLabelText("b.tif"));
    await user.click(within(pick).getByRole("button", { name: "Add 1" }));
    await user.click(screen.getByRole("button", { name: "Choose folder" }));
    pick = await screen.findByRole("dialog");
    await user.click(await within(pick).findByRole("button", { name: "m1" }));
    await within(pick).findByText("a.tif");
    expect(within(pick).queryAllByRole("checkbox")).toHaveLength(0);
    await user.click(within(pick).getByRole("button", { name: "Use this folder" }));

    await user.click(screen.getByRole("button", { name: "Run mission" }));
    expect(await screen.findByText("inputs:m1/b.tif: no such file")).toBeInTheDocument();
    expect(posted).toEqual([
      {
        owner: "lior",
        images: [{ path: "inputs:m1/a.tif" }, { path: "inputs:m1/b.tif" }],
        ortho: null,
        dem: ["inputs:m1/b.tif"],
        output: "inputs:m1",
        target_ce90_m: 3,
        vendor_ce90_m: 4.5,
      },
    ]);

    // The connection drops before the answer: not a refusal, and safe to send again.
    cut = true;
    await user.click(screen.getByRole("button", { name: "Run mission" }));
    expect(await screen.findByText(/Lost the connection to georeg/)).toBeInTheDocument();
    expect(screen.queryByText(/refused the mission/)).toBeNull();
    expect(screen.queryByText(/Failed to fetch/)).toBeNull();
    await user.click(screen.getByRole("button", { name: "Run mission" }));
    await waitFor(() => expect(keys).toHaveLength(3));
    expect(keys[0]).toMatch(/^[0-9a-f]{32}$/);
    expect(new Set(keys).size).toBe(1); // the same mission, the same key
    await user.type(screen.getByLabelText("Supplier CE90"), "1"); // changed: another mission
    await user.click(await screen.findByRole("button", { name: "Run mission" }));
    await waitFor(() => expect(keys).toHaveLength(4));
    expect(keys[3]).not.toBe(keys[0]);
  });

  it("offers the satellite map as the orthophoto only after its warning", async () => {
    const user = userEvent.setup();
    render(<App />);
    const pick = () => screen.findByRole("combobox", { name: "From a map service" });
    await user.selectOptions(await pick(), "Satellite map (Esri)…");
    const warning = screen.getByRole("group", { name: /Before you use the satellite map/ });
    expect(warning).toHaveTextContent("Esri's terms may not allow that");
    expect(warning).toHaveTextContent("off by 5 m or more");
    await user.click(within(warning).getByRole("button", { name: "Cancel" }));
    expect(services).toEqual([]);

    await user.selectOptions(await pick(), "Satellite map (Esri)…");
    await user.click(screen.getByRole("button", { name: "Use it anyway" }));
    expect(await screen.findByText(/measured against the map, not the true/)).toBeInTheDocument();
    expect(screen.getByTitle("Satellite map")).toBeInTheDocument();
    // No folder is set up yet: the way to choose one is right there.
    await user.click(screen.getByRole("button", { name: /First choose the folder/ }));
    expect(await screen.findByRole("dialog", { name: "Map services" })).toBeInTheDocument();
  });

  it("needs no DEM tiles or geoid once an administrator turned online heights on", async () => {
    onlineHeights = true;
    render(<App />);
    expect(await screen.findByTitle("Copernicus GLO-30")).toBeInTheDocument();
    expect(screen.queryByText("Geoid")).toBeNull();
    expect(screen.getByText(/Still needed/).parentElement).not.toHaveTextContent("DEM tiles");
    onlineHeights = false;
  });

  it("lets each user choose light, dark or the system's colours, and keeps the choice", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("radio", { name: "Dark" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(localStorage.getItem("georeg.theme")).toBe("dark");
    await user.click(screen.getByRole("radio", { name: "Auto" }));
    expect(document.documentElement.dataset.theme).toBeUndefined();
  });

  it("shows live jobs with their progress and controls", () => {
    render(<App />);
    const job: JobStatus = {
      job_id: "0123456789abcdef",
      owner: "dana",
      state: "running",
      submitted_at: Date.now() / 1000 - 90,
      position: 0,
      progress: 0.5,
      images: [
        {
          name: "WV3_P001",
          state: "running",
          stage: 0,
          tasks_done: 1,
          tasks_total: 2,
          progress: 0.5,
          message: "Matching tile 42 of 160",
        },
      ],
      events: ["submitted by dana with 1 images", "admitted"],
    };
    expect(screen.getByText(/No jobs yet/)).toBeInTheDocument();
    act(() => FakeSource.last?.emit("jobs", [job]));
    const card = screen.getByRole("listitem", { name: "dana 01234567" });
    expect(within(card).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
    expect(card).toHaveTextContent("0 of 1 images done");
    expect(card).toHaveTextContent("Matching tile 42 of 160");
    expect(within(card).getByRole("button", { name: "Pause 01234567" })).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Stop WV3_P001" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Live");
    act(() => FakeSource.last?.emit("unavailable", { detail: "x" }));
    expect(screen.getByRole("status")).toHaveTextContent("cannot be read");
  });

  it("asks the user what a job cannot decide, and sends the answer", async () => {
    const user = userEvent.setup();
    questions = [
      {
        id: "q1",
        job_id: "0123456789abcdef",
        owner: "dana",
        image: "WV3_P001",
        key: "bands",
        text: "The image has 8 bands. Which bands should be matched?",
        options: ["5,3,2", "3,2,1"],
        suggestion: "5,3,2",
        evidence: '{"bands": 8}',
        free: true,
        asked_at: Date.now() / 1000 - 60,
        state: "open",
        answer: "",
        answered_by: "",
      },
    ];
    render(<App />);
    await user.type(screen.getByLabelText("Your name"), "dana");
    const job: JobStatus = {
      job_id: "0123456789abcdef",
      owner: "dana",
      state: "running",
      submitted_at: Date.now() / 1000 - 90,
      position: 0,
      progress: 0.1,
      images: [
        {
          name: "WV3_P001",
          state: "needs-input",
          stage: 0,
          tasks_done: 0,
          tasks_total: 2,
          progress: 0,
          message: "",
        },
      ],
      events: [],
    };
    act(() => FakeSource.last?.emit("jobs", [job]));
    const inbox = await screen.findByRole("region", { name: "Needs your input (1)" });
    expect(inbox).toHaveTextContent("Which bands should be matched?");
    expect(inbox).toHaveTextContent("bands8");
    const card = screen.getByRole("listitem", { name: "dana 01234567" });
    expect(card).toHaveTextContent("1 need your input");
    await user.click(within(inbox).getByRole("button", { name: "5,3,2 suggested" }));
    expect(answers).toEqual([
      {
        url: "/jobs/0123456789abcdef/questions/q1",
        body: { answer: "5,3,2", by: "dana" },
      },
    ]);
    await vi.waitFor(() =>
      expect(screen.queryByRole("region", { name: /Needs your input/ })).toBeNull(),
    );
  });
});
