import { describe, expect, it } from "vitest";
import { degrees, duration, percent, remaining, size } from "./format";
import { t } from "./i18n";
import en from "./i18n/en.json";
import {
  areaName,
  base,
  emptyDraft,
  imageNames,
  missing,
  parent,
  toMission,
  type Draft,
} from "./mission";
import { actions, shown } from "./components/Queue";
import { askingKey, evidenceRows } from "./components/Questions";
import { overlaps, readAoiFile, size as aoiSize } from "./aoi";
import {
  blockers,
  fromFile,
  fromProposals,
  groundAt,
  groundXY,
  imageAt,
  imageName,
  imageXY,
  toRows,
  withResults,
} from "./points";
import { track } from "./useJobs";
import { imageTiles, type JobStatus, type Polygons } from "./api";
import { checker, look } from "./components/ReviewView";

const complete: Draft = {
  ...emptyDraft("lior"),
  images: ["inputs:a/one.tif", "inputs:a/two.tif"],
  ortho: "ortho:o.tif",
  dem: ["height:n32.tif"],
  output: "outputs:run",
  vendorCe90: "5",
};

describe("the mission draft", () => {
  it("lists every step still missing, in the form's order", () => {
    expect(missing(emptyDraft())).toEqual([
      "need.owner",
      "need.images",
      "need.ortho",
      "need.dem",
      "need.vendor",
      "need.output",
    ]);
    expect(missing(complete)).toEqual([]);
  });

  it("allows no orthophoto only for two or more images adjusted together", () => {
    expect(missing({ ...complete, ortho: null })).toEqual([]);
    const orthoService = { id: "a".repeat(32), name: "Site" };
    const served = { ...complete, ortho: undefined, orthoService };
    expect(missing(served)).toEqual([]);
    expect(toMission(served)).toMatchObject({ ortho: null, ortho_connection: orthoService.id });
    expect(missing({ ...complete, ortho: null, images: ["inputs:a.tif"] })).toEqual([
      "need.ortho.none",
    ]);
    expect(missing({ ...complete, ortho: null, adjustment: "image" })).toEqual(["need.ortho.none"]);
  });

  it("needs no DEM tiles when the server fetches the heights, and then names no geoid", () => {
    const online = { ...complete, dem: [], geoid: "height:g.tif" };
    expect(missing(online)).toEqual(["need.dem"]);
    expect(missing(online, true)).toEqual([]);
    expect(toMission(online)).not.toHaveProperty("geoid");
    expect(toMission({ ...complete, geoid: "height:g.tif" }).geoid).toBe("height:g.tif");
  });

  it("takes the names the server takes, in any script", () => {
    for (const owner of ["ליאור", "José Ñ", "dana@site"]) {
      expect(missing({ ...complete, owner })).toEqual([]);
    }
    for (const owner of ["-x", "a\tb", "a/b"]) {
      expect(missing({ ...complete, owner })).toEqual(["need.owner"]);
    }
  });

  it("never picks a CRS for the user", () => {
    expect(missing({ ...complete, exportCrs: "EPSG:" })).toEqual(["need.crs"]);
    expect(missing({ ...complete, exportCrs: "EPSG:32636" })).toEqual([]);
  });

  it("refuses a CE90 that is not a positive number", () => {
    for (const v of ["0", "-1", "abc", " "]) {
      expect(missing({ ...complete, vendorCe90: v })).toEqual(["need.vendor"]);
    }
  });

  it("sends the mission the coordinator expects, leaving out what is automatic", () => {
    expect(toMission(complete)).toEqual({
      owner: "lior",
      images: [{ path: "inputs:a/one.tif" }, { path: "inputs:a/two.tif" }],
      ortho: "ortho:o.tif",
      dem: ["height:n32.tif"],
      output: "outputs:run",
      target_ce90_m: 3,
      vendor_ce90_m: 5,
    });
    const all = toMission({
      ...complete,
      ortho: null,
      geoid: "height:egm.gtx",
      adjustment: "joint",
      exportCrs: "EPSG:4326",
      target: 5,
    });
    expect(all).toMatchObject({
      ortho: null,
      geoid: "height:egm.gtx",
      adjustment: "joint",
      ortho_export: { crs: "EPSG:4326" },
      target_ce90_m: 5,
    });
  });

  it("names stored paths by their last part and their folder", () => {
    expect(base("inputs:a/b/c.tif")).toBe("c.tif");
    expect(base("inputs:c.tif")).toBe("c.tif");
    expect(parent("inputs:a/b/c.tif")).toBe("inputs:a/b");
    expect(parent("inputs:c.tif")).toBe("inputs:");
  });
});

describe("formats", () => {
  it("shows durations, sizes and percentages", () => {
    expect(duration(42)).toBe("42 s");
    expect(duration(125)).toBe("2 min");
    expect(duration(3 * 3600 + 5 * 60)).toBe("3 h 05 min");
    expect(size(512)).toBe("512 B");
    expect(size(2_500_000)).toBe("2.5 MB");
    expect(percent(0.999)).toBe("99%");
  });

  it("shows coordinates to 7 decimals or as DMS to 4 decimal seconds", () => {
    expect(degrees(31.7821469123, "lat", false)).toBe("31.7821469");
    expect(degrees(35.5, "lon", true)).toBe("35° 30′ 00.0000″ E");
    expect(degrees(-33.8688, "lat", true)).toBe("33° 52′ 07.6800″ S");
    expect(degrees(-0.0000001, "lon", true)).toBe("0° 00′ 00.0004″ W");
    expect(degrees(31.99999999999, "lat", true)).toBe("32° 00′ 00.0000″ N");
  });

  it("estimates the time left only once progress has moved", () => {
    expect(remaining({ at: 0, progress: 0.1 }, { at: 10, progress: 0.1 })).toBeNull();
    expect(remaining({ at: 0, progress: 0 }, { at: 60, progress: 0.25 })).toBeCloseTo(180);
  });
});

describe("text", () => {
  it("fills values and uses the singular for one", () => {
    expect(t("images.count", { n: 3 })).toBe("3 images");
    expect(t("images.count", { n: 1 })).toBe("1 image");
    expect(t("job.images", { done: 2, n: 5 })).toBe("2 of 5 images done");
  });

  it("has every key the screens use", () => {
    expect(Object.values(en).every((v) => v.trim().length > 0)).toBe(true);
  });
});

describe("queue", () => {
  it("offers only the actions a state allows", () => {
    expect(actions("running", false)).toEqual(["pause", "stop"]);
    expect(actions("paused", false)).toEqual(["resume", "stop"]);
    expect(actions("done", false)).toEqual(["rerun", "delete"]);
    const queued = { state: "queued", paused: true } as JobStatus;
    expect(actions(shown(queued), false)).toEqual(["resume", "stop"]);
    expect(shown({ ...queued, paused: false })).toBe("queued");
    expect(shown({ ...queued, state: "stopped" })).toBe("stopped");
    expect(actions("done", true)).toEqual([]);
    expect(actions("waiting", true)).toEqual(["pause", "stop"]);
  });

  it("remembers when it first saw each running job, and forgets ended ones", () => {
    const job = (id: string, state: JobStatus["state"], progress: number) =>
      ({ job_id: id, state, progress }) as JobStatus;
    let s = track({ jobs: [], first: new Map() }, [job("a", "running", 0.1)], 100);
    s = track(s, [job("a", "running", 0.4), job("b", "queued", 0)], 160);
    expect(s.first.get("a")).toEqual({ at: 100, progress: 0.1 });
    expect(s.first.has("b")).toBe(false);
    s = track(s, [job("a", "done", 1)], 200);
    expect(s.first.size).toBe(0);
  });
});

describe("areas of interest", () => {
  const square = {
    type: "Polygon",
    coordinates: [
      [
        [34, 31],
        [34.1, 31],
        [34.1, 31.1],
        [34, 31.1],
      ],
    ],
  };

  it("reads GeoJSON polygons and closes open rings", () => {
    const [polygon] = readAoiFile("a.geojson", JSON.stringify(square));
    expect(polygon?.[0]).toHaveLength(5);
    expect(polygon?.[0]?.[4]).toEqual([34, 31]);
    const collection = {
      type: "FeatureCollection",
      features: [{ type: "Feature", properties: {}, geometry: square }],
    };
    expect(readAoiFile("a.json", JSON.stringify(collection))).toHaveLength(1);
  });

  it("reads KML polygons", () => {
    const kml = `<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark><Polygon><outerBoundaryIs>
      <LinearRing><coordinates>34,31 34.1,31 34.1,31.1 34,31.1 34,31</coordinates></LinearRing>
      </outerBoundaryIs></Polygon></Placemark></kml>`;
    expect(readAoiFile("a.KML", kml)[0]?.[0]?.[2]).toEqual([34.1, 31.1]);
  });

  it("refuses other CRSs, other formats and files without a polygon", () => {
    const projected = { ...square, crs: { properties: { name: "EPSG:2039" } } };
    expect(() => readAoiFile("a.geojson", JSON.stringify(projected))).toThrow(/EPSG:2039/);
    expect(() => readAoiFile("a.shp", "")).toThrow(/GeoJSON or KML/);
    const point = { type: "Point", coordinates: [34, 31] };
    expect(() => readAoiFile("a.geojson", JSON.stringify(point))).toThrow(/no polygon/);
  });

  it("measures size and overlap", () => {
    const s = aoiSize(readAoiFile("a.geojson", JSON.stringify(square)));
    expect(s.km2).toBeGreaterThan(100);
    expect(s.km2).toBeLessThan(120);
    expect(s.widthKm).toBeCloseTo(9.54, 1);
    expect(overlaps([0, 0, 1, 1], [1, 1, 2, 2])).toBe(true);
    expect(overlaps([0, 0, 1, 1], [1.1, 0, 2, 1])).toBe(false);
  });

  it("blocks AOI missions until they can be run", () => {
    expect(missing({ ...complete, extent: "aoi" })).toEqual(["need.aoi"]);
    expect(missing({ ...complete, extent: "aoi", aoiId: "a" })).toEqual([]);
    expect(missing({ ...complete, extent: "aoi", aoiId: "a", adjustment: "joint" })).toEqual([
      "need.aoi.joint",
    ]);
    expect(missing({ ...complete, extent: "aoi", aoiId: "a", ortho: null })).toEqual([
      "need.aoi.ortho",
    ]);
  });

  it("sends the picked AOI as the mission's area, named as a mission area must be", () => {
    expect(areaName("North field 2")).toBe("North_field_2");
    expect(areaName("-edge.")).toBe("area_-edge_");
    expect(areaName("שדה")).toBe("שדה");
    expect(areaName("נָהָר")).toBe("נ_ה_ר"); // the server's \w takes no marks
    expect(areaName("𝐀".repeat(70))).toBe("𝐀".repeat(64)); // 64 characters, none cut in half
    const polygons: Polygons = [
      [
        [
          [34, 31],
          [34.1, 31],
          [34.1, 31.1],
          [34, 31],
        ],
      ],
    ];
    const body = toMission(
      { ...complete, extent: "aoi", aoiId: "a", aoiScope: "aoi-focus" },
      {
        name: "North field",
        polygons,
      },
    );
    expect(body.aoi).toEqual({
      areas: [{ name: "North_field", geometry: { type: "MultiPolygon", coordinates: polygons } }],
      scope: "aoi-focus",
    });
    expect(toMission(complete, { name: "x", polygons }).aoi).toBeUndefined();
  });
});

describe("the point editor", () => {
  it("turns a click in an image view into (line, sample) and back", () => {
    const origin: [number, number, number] = [100, 200, 2];
    const at = imageAt(origin, 10, 20);
    expect(at).toEqual({ line: 140, sample: 220 });
    expect(imageXY(origin, at.line, at.sample)).toEqual({ x: 10, y: 20 });
  });

  it("turns a click in an orthophoto view into (lon, lat) and back", () => {
    const corners: [number, number][] = [
      [34, 32],
      [34.01, 32.001],
      [34.011, 31.991],
      [34.001, 31.99],
    ];
    const g = groundAt(corners, 256, 64, 128);
    const back = groundXY(corners, 256, g.lon, g.lat);
    expect(back.x).toBeCloseTo(64, 9); // the same model both ways
    expect(back.y).toBeCloseTo(128, 9);
    expect(groundAt(corners, 256, 0, 0)).toEqual({ lon: 34, lat: 32 });
  });

  it("names images as missions do", () => {
    expect(imageName("inputs:mission_a/WV3_P001.tif")).toBe("WV3_P001");
  });

  it("reads a file's rows, proposals and a run's results, and says what blocks a save", () => {
    const row = {
      id: "A",
      image: "img",
      line: "10",
      sample: "20",
      lon: "34.1",
      lat: "31.2",
      height: "",
      source: "gnss",
      accuracy_m: "0.05",
      use: "check",
      source_name: "survey",
    };
    const a = fromFile(row);
    expect(a).toMatchObject({
      id: "A",
      height: null,
      source: "gnss",
      use: "check",
      inImage: true,
      onGround: true,
    });
    const b = fromFile({ ...row, id: "B", line: "" });
    expect(b.inImage).toBe(false);
    // as the run reads them: case and spaces aside; a row with no id is kept to mend
    expect(fromFile({ ...row, source: " GNSS", use: "Off " })).toMatchObject({
      source: "gnss",
      use: "off",
    });
    const nameless = fromFile({ ...row, id: "" });
    expect(blockers([nameless])).toEqual([{ key: "pts.noId", n: 1 }]);
    const proposed = fromProposals(
      [
        {
          id: "x",
          name: "A",
          lon: 34,
          lat: 31,
          height: null,
          source: "orthophoto",
          accuracy_m: 1,
          source_name: "",
          line: 5,
          sample: 6,
        },
      ],
      "img",
      new Set(["A"]),
    );
    expect(proposed[0]).toMatchObject({ id: "A 2", proposed: true, inImage: false });
    const points = [a!, b!, ...proposed]; // eslint-disable-line @typescript-eslint/no-non-null-assertion
    expect(blockers(points)).toEqual([
      { key: "pts.unconfirmed", n: 1 },
      { key: "pts.unplaced", n: 1 },
    ]);
    const qa = {
      image: "img",
      grade: "C",
      reasons: [],
      gcps: {
        check_ce90_m: 2,
        outliers: 1,
        points: [{ id: "A", use: "check", outlier: true, residual_m: { line: 3, sample: 4 } }],
      },
    };
    expect(withResults(points, qa)[0]?.result).toEqual({ outlier: true, line: 3, sample: 4 });
    expect(toRows([a!])[0]).not.toHaveProperty("key"); // eslint-disable-line @typescript-eslint/no-non-null-assertion
  });
});

describe("the before/after review", () => {
  it("shows the image by mode: a share of the width, its opacity, or all of it", () => {
    expect(look("swipe", 0.3)).toEqual({ width: 0.3, opacity: 1 });
    expect(look("blend", 0.3)).toEqual({ width: 1, opacity: 0.3 });
    expect(look("flicker", 0.3)).toEqual({ width: 1, opacity: 1 });
    expect(look("checker", 0.3)).toEqual({ width: 1, opacity: 1 });
  });

  it("lays the checkerboard on the map grid, the same in both halves at any pan", () => {
    // A 400 x 200 px view at 1 m a pixel, its top-left corner at (1000, 2000) metres.
    const at = (cx: number) => checker([cx, 1900], 1, [400, 200], 1, 100);
    const squares = at(1200) ?? [];
    expect(squares).toHaveLength(4); // 4 x 2 squares, half of them the image's
    expect(squares).toContainEqual([0, 100, 100, 100]); // column 10, row 18: even
    expect(squares).not.toContainEqual([0, 0, 100, 100]); // row 19: odd, the orthophoto's
    // Panned 30 m east, the squares stay where they are on the ground.
    expect(at(1230)).toContainEqual([-30, 100, 100, 100]);
    // Twice the pixel ratio, twice the render pixels.
    expect(checker([1200, 1900], 1, [400, 200], 2, 100)).toContainEqual([0, 200, 200, 200]);
    // Zoomed out until a square is under 6 px: no board.
    expect(checker([1200, 1900], 20, [400, 200], 1, 100)).toBeNull();
  });

  it("asks for an image's tiles through the corrected RPC over every DEM tile", () => {
    const url = imageTiles("in:a.tif", "out:a.RPB", { dem: ["h:1.tif", "h:2.tif"], geoid: null });
    const q = new URLSearchParams(url.split("?")[1]);
    expect(url.startsWith("/tiles/image/{z}/{x}/{y}.png?")).toBe(true);
    expect(q.getAll("dem")).toEqual(["h:1.tif", "h:2.tif"]);
    expect(q.get("rpc")).toBe("out:a.RPB");
    expect(q.has("whole")).toBe(false);
    expect(
      new URLSearchParams(
        imageTiles("o:c.tif", "o:c.RPB", { dem: [], geoid: "g:x.tif" }, "in:a.tif").split("?")[1],
      ).get("whole"),
    ).toBe("in:a.tif");
  });
});

describe("questions", () => {
  it("shows JSON evidence as pairs and anything else as text", () => {
    expect(evidenceRows('{"bands": 8, "names": ["a", "b"]}')).toEqual([
      ["bands", "8"],
      ["names", '["a","b"]'],
    ]);
    expect(evidenceRows("the metadata names no bands")).toBe("the metadata names no bands");
    expect(evidenceRows("[1, 2]")).toBe("[1, 2]");
    expect(evidenceRows("")).toEqual([]);
  });

  it("fetches again only when an image starts or stops waiting for an answer", () => {
    const job = (state: "running" | "needs-input") =>
      ({ job_id: "j", images: [{ name: "a", state }] }) as unknown as Parameters<
        typeof askingKey
      >[0][0];
    expect(askingKey([job("running")])).toBe("");
    expect(askingKey([job("needs-input")])).toBe("j/a");
  });

  it("lets a waiting image be paused or stopped", () => {
    expect(actions("needs-input", true)).toEqual(["pause", "stop"]);
  });
});

describe("imageNames", () => {
  it("names only images whose file names repeat, after their folders", () => {
    expect(imageNames(["in:P001/image.tif", "in:P002/IMAGE.ntf", "in:P002/other.v1.tif"])).toEqual([
      "P001_image",
      "P002_IMAGE",
      undefined,
    ]);
  });
  it("numbers what still repeats, and keeps to the server's letters", () => {
    expect(imageNames(["a:x/P(1)/i.tif", "a:y/P(1)/i.tif", "a:P_1__i.tif", "root:i.tif"])).toEqual([
      "P_1__i_2",
      "P_1__i_3",
      undefined,
      "root_i",
    ]);
  });
});
