import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Polygons, Workflow, WorkflowItem } from "../api";
import { emptyDraft, emptyWorkflow, missing, toWorkflow, type Draft } from "../mission";
import { WorkflowAlert, WorkflowResults, Workflows } from "./Workflows";
import { WorkflowStep } from "./WorkflowStep";

const SQUARE: Polygons = [
  [
    [
      [34, 31],
      [35, 31],
      [35, 32],
      [34, 31],
    ],
  ],
];
const flow = (over: Partial<Workflow> = {}): Workflow => ({
  id: "w1",
  owner: "dana",
  name: "Port",
  mode: "online",
  interval_s: 3600,
  alert: true,
  profile: {},
  state: "active",
  checked_at: null,
  error: null,
  note: null,
  counts: { done: 2, unseen: 2 },
  ...over,
});
const item = (over: Partial<WorkflowItem>): WorkflowItem => ({
  id: "i1",
  name: "scene",
  state: "done",
  found_at: 0,
  path: null,
  info: {},
  job_id: "j1",
  units: ["scene"],
  reason: null,
  retryable: over.state === "failed",
  ...over,
});

let calls: string[] = [];
let items: WorkflowItem[] = [];
beforeEach(() => {
  calls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string, init?: RequestInit) => {
      calls.push(`${init?.method ?? "GET"} ${url}`);
      const body = url.endsWith("/items")
        ? items
        : url.endsWith("/catalogues")
          ? {
              catalogues: [{ id: "c1", name: "Archive", held: false, terms_acknowledged: true }],
              downloads: true,
            }
          : {};
      if (url.endsWith("/seen")) return Promise.resolve(new Response(null, { status: 204 }));
      return Promise.resolve(new Response(JSON.stringify(body)));
    }),
  );
});
afterEach(() => vi.unstubAllGlobals());

describe("the workflow a draft sends", () => {
  const ready: Draft = {
    ...emptyDraft("dana"),
    ortho: "in:o.tif",
    dem: ["in:d.tif"],
    output: "out:w",
    vendorCe90: "5",
  };

  it("needs no images, and says what each mode still needs", () => {
    const w = emptyWorkflow();
    expect(missing({ ...ready, workflow: w })).toEqual([
      "need.workflow.name",
      "need.workflow.folder",
    ]);
    const past = { ...w, name: "W", mode: "historic" as const };
    expect(missing({ ...ready, workflow: past })).toEqual([
      "need.workflow.catalogue",
      "need.workflow.area",
      "need.workflow.dates",
    ]);
    const bad = { ...past, connection: "c", aoiId: "a", start: "2026-02-01T00:00", every: "0" };
    expect(missing({ ...ready, workflow: { ...bad, end: "2026-01-01T00:00", cover: "" } })).toEqual(
      ["need.workflow.order", "need.workflow.numbers", "need.workflow.every"],
    );
    expect(
      missing({ ...ready, ortho: null, workflow: { ...w, name: "W", folder: "in:a" } }),
    ).toEqual(["need.workflow.ortho"]);
  });

  it("carries the mission without its owner and images", () => {
    const w = { ...emptyWorkflow(), name: " W ", folder: "in:a", every: "2", unit: "min" as const };
    const body = toWorkflow({ ...ready, workflow: w }, w);
    expect(body).toMatchObject({ name: "W", mode: "folder", folder: "in:a", interval_s: 120 });
    expect(body.profile).toMatchObject({ ortho: "in:o.tif", output: "out:w", vendor_ce90_m: 5 });
    expect(body.profile).not.toHaveProperty("owner");
    expect(body.profile).not.toHaveProperty("images");
  });

  it("searches the picked area, from local time", () => {
    const w = {
      ...emptyWorkflow(),
      name: "W",
      mode: "hybrid" as const,
      connection: "c",
      start: "2026-01-01T06:30",
      cloud: "20",
      cover: "75",
      sensors: "a, b,",
      data: "eo" as const,
    };
    expect(toWorkflow(ready, w, undefined, { polygons: SQUARE }).search).toEqual({
      connection: "c",
      area: { type: "MultiPolygon", coordinates: SQUARE },
      start: new Date("2026-01-01T06:30").toISOString(),
      max_cloud: 20,
      min_cover: 75,
      max_past: 100,
      sensors: ["a", "b"],
      data: "eo",
    });
  });
});

describe("the workflow step", () => {
  it("asks each mode's own questions", async () => {
    const onChange = vi.fn();
    const props = { aois: [], onChange, onFolder: vi.fn() };
    const { rerender } = render(<WorkflowStep draft={emptyWorkflow()} {...props} />);
    await userEvent.selectOptions(screen.getByLabelText("Takes images from"), "historic");
    expect(onChange).toHaveBeenCalledWith({ mode: "historic" });
    expect(screen.queryByLabelText("Archive")).not.toBeInTheDocument();
    rerender(
      <WorkflowStep draft={{ ...emptyWorkflow(), mode: "online", connection: "c1" }} {...props} />,
    );
    expect(await screen.findByRole("option", { name: "Archive" })).toBeInTheDocument();
    expect(screen.getByText(/for search only/)).toBeInTheDocument();
    expect(screen.queryByLabelText("From")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Until")).toBeInTheDocument();
  });
});

describe("the alert", () => {
  it("jumps up, can wait, and comes back with the next result", async () => {
    const onOpen = vi.fn();
    const at = (unseen: number) => [flow({ counts: { done: unseen, unseen } })];
    const { rerender } = render(<WorkflowAlert workflows={at(2)} onOpen={onOpen} />);
    expect(screen.getByText("Port: 2 new results")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Later" }));
    expect(screen.queryByText(/new result/)).not.toBeInTheDocument();
    rerender(<WorkflowAlert workflows={at(3)} onOpen={onOpen} />);
    await userEvent.click(screen.getByRole("button", { name: "Open results" }));
    expect(onOpen).toHaveBeenCalledWith("w1");
    rerender(<WorkflowAlert workflows={at(0)} onOpen={onOpen} />);
    rerender(<WorkflowAlert workflows={at(1)} onOpen={onOpen} />);
    expect(screen.getByText("Port: 1 new result")).toBeInTheDocument();
  });

  it("stays away from a workflow that only lists its results", () => {
    render(<WorkflowAlert workflows={[flow({ alert: false })]} onOpen={vi.fn()} />);
    expect(screen.queryByText(/new result/)).not.toBeInTheDocument();
  });
});

describe("the list and the results screen", () => {
  it("controls a workflow and opens its results", async () => {
    const onOpen = vi.fn();
    const onChanged = vi.fn();
    render(<Workflows workflows={[flow()]} onOpen={onOpen} onChanged={onChanged} />);
    expect(screen.getByText("2 new")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Pause Port" }));
    expect(calls).toContain("POST /workflows/w1/pause");
    await waitFor(() => expect(onChanged).toHaveBeenCalled());
    await userEvent.click(screen.getByRole("button", { name: "Results" }));
    expect(onOpen).toHaveBeenCalledWith("w1");
  });

  it("shows what became of each thing found, and marks it seen", async () => {
    items = [
      item({ info: { footprint: { type: "Polygon", coordinates: [] }, cover: 80 } }),
      item({ id: "i2", name: "bad", state: "failed", reason: "its job was stopped" }),
      item({ id: "i3", name: "flight.mp4", state: "listed", reason: "movies", job_id: null }),
    ];
    const onReview = vi.fn();
    const onFound = vi.fn();
    render(
      <WorkflowResults
        workflow={flow()}
        mine
        onFound={onFound}
        hovered={undefined}
        onHover={vi.fn()}
        onReview={onReview}
        onChanged={vi.fn()}
        onClose={vi.fn()}
      />,
    );
    const failed = (await screen.findByText("bad")).closest("li") as HTMLElement;
    expect(screen.getByText("covers 80%")).toBeInTheDocument();
    expect(onFound).toHaveBeenLastCalledWith([expect.objectContaining({ id: "i1" })]);
    await userEvent.click(screen.getByRole("button", { name: "Review scene" }));
    expect(onReview).toHaveBeenCalledWith("j1", "scene");
    await act(() => userEvent.click(within(failed).getByRole("button", { name: "Try again" })));
    expect(calls).toContain("POST /workflows/w1/items/i2/retry");
    expect(calls).toContain("POST /workflows/w1/seen");
  });
});
