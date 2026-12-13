// The before/after review of a finished image (SRS FR-REV-002): two linked halves, the image
// through the supplier's RPC and through the corrected one, each over the orthophoto. One
// view moves both; swipe, blend or flicker compares the image with the orthophoto under it,
// and the ground point under the cursor is marked in both, in WGS 84 (FR-CRS-001).
import "ol/ol.css";
import OlMap from "ol/Map";
import Overlay from "ol/Overlay";
import View from "ol/View";
import { defaults as defaultControls, ScaleLine } from "ol/control";
import { boundingExtent } from "ol/extent";
import TileLayer from "ol/layer/Tile";
import { fromLonLat, toLonLat } from "ol/proj";
import type RenderEvent from "ol/render/Event";
import XYZ from "ol/source/XYZ";
import { useEffect, useRef, useState } from "react";
import { geoTiles, imageTiles, mapApi, fetchReport, reviewApi, why, type Review } from "../api";
import { degrees, savedDms } from "../format";
import { fitTo } from "./MapView";
import { t } from "../i18n";
import { Seg } from "./Seg";

export type Mode = "swipe" | "checker" | "blend" | "flicker";
const MODES: readonly Mode[] = ["swipe", "checker", "blend", "flicker"];
const FLICKER_MS = 700;
/** Checkerboard square sides on the ground, metres (FR-CHK-004). */
export const SQUARES = [10, 25, 50, 100, 250] as const;
export type Square = (typeof SQUARES)[number];
/** Squares smaller than this on screen, CSS pixels, would be noise: none are drawn. */
const MIN_SQUARE_PX = 6;

interface Props {
  jobId: string;
  unit: string;
  onClose: () => void;
}

/** How the image layer shows for a mode and the slider (0 to 1): the share of the width it
 *  covers (swipe), and its opacity (blend). */
export function look(mode: Mode, value: number): { width: number; opacity: number } {
  if (mode === "swipe") return { width: value, opacity: 1 };
  if (mode === "blend") return { width: 1, opacity: value };
  return { width: 1, opacity: 1 };
}

/** The image's squares of a checkerboard on the map grid (FR-CHK-001), as canvas
 *  rectangles [x, y, w, h] in render pixels: squares of ``side`` metres whose corners sit
 *  on multiples of ``side`` in map coordinates, so both halves and every zoom share one
 *  board; the image takes the squares whose column and row add up to an even number.
 *  Null when the squares would be too small to see. */
export function checker(
  center: number[],
  resolution: number,
  size: number[],
  pixelRatio: number,
  side: number,
): [number, number, number, number][] | null {
  const px = side / resolution; // CSS pixels per square
  if (px < MIN_SQUARE_PX) return null;
  const [cx = 0, cy = 0] = center;
  const [w = 0, h = 0] = size;
  const west = cx - (w / 2) * resolution;
  const north = cy + (h / 2) * resolution;
  const out: [number, number, number, number][] = [];
  const i0 = Math.floor(west / side);
  const j0 = Math.floor((north - h * resolution) / side);
  for (let i = i0; i * side < west + w * resolution; i++) {
    for (let j = j0; j * side < north; j++) {
      if ((((i + j) % 2) + 2) % 2) continue;
      const x = (i * side - west) / resolution;
      const y = (north - (j + 1) * side) / resolution;
      out.push([x * pixelRatio, y * pixelRatio, px * pixelRatio, px * pixelRatio]);
    }
  }
  return out;
}

/** How the image layer is cut: up to ``width`` of the map (swipe), or to the checkerboard's
 *  squares of ``square`` metres on the ground; ``stretch`` turns ground metres into Web
 *  Mercator metres at the image's latitude (1 / cos lat), fixed so the board never shifts. */
interface Cut {
  width: number;
  square: number | null;
  stretch: number;
}

/** One half: the orthophoto, and the image over it, cut as ``cut`` says. */
function half(ortho: string | null, tiles: string, cut: { current: Cut }) {
  const image = new TileLayer({ source: new XYZ({ url: tiles, maxZoom: 22 }), zIndex: 1 });
  image.on("prerender", (e: RenderEvent) => {
    const ctx = e.context as CanvasRenderingContext2D;
    ctx.save();
    ctx.beginPath();
    const { square, width, stretch } = cut.current;
    const f = e.frameState;
    const squares =
      square && f
        ? checker(
            f.viewState.center,
            f.viewState.resolution,
            f.size,
            f.pixelRatio,
            square * stretch,
          )
        : null;
    if (squares) for (const [x, y, w, h] of squares) ctx.rect(x, y, w, h);
    else ctx.rect(0, 0, ctx.canvas.width * width, ctx.canvas.height);
    ctx.clip();
  });
  image.on("postrender", (e: RenderEvent) => (e.context as CanvasRenderingContext2D).restore());
  const layers = [image];
  if (ortho) layers.unshift(new TileLayer({ source: new XYZ({ url: geoTiles(ortho) }) }));
  return { layers, image };
}

const where = (lat: number, lon: number) => {
  const dms = savedDms();
  return `${degrees(lat, "lat", dms)}, ${degrees(lon, "lon", dms)}`;
};

export function ReviewView({ jobId, unit, onClose }: Props) {
  // The parent keys this view by job and image, so these start afresh for each.
  const [review, setReview] = useState<Review | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>("swipe");
  const [value, setValue] = useState(0.5);
  const foot = useRef<HTMLParagraphElement>(null);
  const left = useRef<HTMLDivElement>(null);
  const right = useRef<HTMLDivElement>(null);
  const [square, setSquare] = useState<Square>(50);
  const cut = useRef<Cut>({ width: 0.5, square: null, stretch: 1 });
  const images = useRef<TileLayer[]>([]);
  const maps = useRef<OlMap[]>([]);
  const [making, setMaking] = useState(false);

  // The report is fetched rather than linked, so a refusal shows here instead of being
  // saved as the file.
  const download = () => {
    setMaking(true);
    fetchReport(jobId, unit).then(
      (blob) => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${unit}_report.pdf`;
        a.click();
        window.setTimeout(() => URL.revokeObjectURL(a.href), 0);
        setMaking(false);
      },
      (e: unknown) => {
        setFailed(why(e));
        setMaking(false);
      },
    );
  };

  useEffect(() => {
    let live = true;
    reviewApi.get(jobId, unit).then(
      (r) => live && setReview(r),
      (e: unknown) => live && setFailed(why(e)),
    );
    return () => {
      live = false;
    };
  }, [jobId, unit]);

  // The two maps, sharing one view, made when the review arrives.
  useEffect(() => {
    if (!review || !left.current) return;
    const view = new View({ center: fromLonLat([35, 31.5]), zoom: 6, maxZoom: 22 });
    const halves = [
      { target: left.current, tiles: imageTiles(review.before.image, review.before.rpc, review) },
      ...(review.after && right.current
        ? [
            {
              target: right.current,
              tiles: imageTiles(review.after.image, review.after.rpc, review, review.before.image),
            },
          ]
        : []),
    ];
    const made = halves.map(({ target, tiles }) => {
      const { layers, image } = half(review.ortho, tiles, cut);
      const cross = document.createElement("div");
      cross.className = "cross";
      const mark = new Overlay({ element: cross, positioning: "center-center", stopEvent: false });
      const map = new OlMap({
        target,
        layers,
        view,
        overlays: [mark],
        controls: defaultControls({ attribution: false, rotate: false }).extend([new ScaleLine()]),
      });
      return { map, image, mark };
    });
    for (const { map } of made) {
      map.on("pointermove", (e) => {
        for (const m of made) m.mark.setPosition(e.coordinate);
        const [lon, lat] = toLonLat(e.coordinate);
        // Written straight to the footer: a render per mouse move would redraw the bar.
        if (foot.current) foot.current.textContent = where(lat ?? 0, lon ?? 0);
      });
      map.getViewport()?.addEventListener("pointerleave", () => {
        for (const m of made) m.mark.setPosition(undefined);
        if (foot.current) foot.current.textContent = t("review.hover");
      });
    }
    images.current = made.map((m) => m.image);
    maps.current = made.map((m) => m.map);
    let live = true;
    mapApi.footprints([review.before.image]).then(
      (f) => {
        const ring = f[review.before.image];
        if (!live || !ring || !("ring" in ring)) return;
        const lats = ring.ring.map(([, lat]) => lat);
        const mid = (Math.min(...lats) + Math.max(...lats)) / 2;
        cut.current = { ...cut.current, stretch: 1 / Math.cos((mid * Math.PI) / 180) };
        fitTo(made[0]?.map ?? null, boundingExtent(ring.ring.map((c) => fromLonLat(c))), 20);
      },
      () => undefined, // the view stays where it is; the tiles still show the image
    );
    return () => {
      live = false;
      for (const { map } of made) map.setTarget(undefined);
      images.current = [];
      maps.current = [];
    };
  }, [review]);

  // The mode and the slider: the image's width and opacity, or its flicker.
  useEffect(() => {
    const { width: w, opacity } = look(mode, value);
    cut.current = { ...cut.current, width: w, square: mode === "checker" ? square : null };
    for (const l of images.current) {
      l.setOpacity(opacity);
      l.setVisible(true);
    }
    for (const m of maps.current) m.render();
    if (mode !== "flicker") return;
    let on = true;
    const timer = window.setInterval(() => {
      on = !on;
      for (const l of images.current) l.setVisible(on);
    }, FLICKER_MS);
    return () => window.clearInterval(timer);
  }, [mode, value, square, review]);

  const grade = review?.grade;
  // Swipe: the image left of the line, the orthophoto right of it.
  const divide = mode === "swipe" && (
    <span className="divide" style={{ left: `${value * 100}%` }} aria-hidden="true" />
  );
  return (
    <section className="review" aria-label={t("review.title", { unit })}>
      <div className="review-bar">
        <h3>
          {t("review.title", { unit })}
          {grade && <span className={`grade g${grade}`}>{grade}</span>}
        </h3>
        <Seg
          name="review-mode"
          label={t("review.mode")}
          options={MODES}
          value={mode}
          text={(m) => t(`review.mode.${m}`)}
          onChange={setMode}
        />
        {mode === "checker" && (
          <Seg
            name="review-square"
            label={t("review.square")}
            options={SQUARES}
            value={square}
            text={(m) => `${m} m`}
            onChange={setSquare}
          />
        )}
        {(mode === "swipe" || mode === "blend") && (
          <label className="slider">
            <span>{t(mode === "swipe" ? "review.swipe" : "review.blend")}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={value}
              onChange={(e) => setValue(Number(e.target.value))}
            />
          </label>
        )}
        <button type="button" className="btn small" disabled={making} onClick={download}>
          {t(making ? "review.reportMaking" : "review.report")}
        </button>
        <button
          type="button"
          className="tool"
          aria-label={t("review.close")}
          title={t("review.close")}
          onClick={onClose}
        >
          ×
        </button>
      </div>
      {failed && (
        <p className="msg bad" role="alert">
          {failed}
        </p>
      )}
      {!review?.ortho && review && <p className="hint">{t("review.noOrtho")}</p>}
      <div className="halves">
        <figure className="half">
          <figcaption>{t("review.before")}</figcaption>
          <div ref={left} className="half-map" />
          {divide}
        </figure>
        <figure className="half">
          <figcaption>{t("review.after")}</figcaption>
          {review && !review.after ? (
            <p className="half-empty">{t("review.noAfter", { grade: grade ?? "?" })}</p>
          ) : (
            <>
              <div ref={right} className="half-map" />
              {divide}
            </>
          )}
        </figure>
      </div>
      <p className="review-foot" ref={foot}>
        {t("review.hover")}
      </p>
    </section>
  );
}
