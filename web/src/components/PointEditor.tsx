// The point editor (SRS FR-REV-002, FR-REV-003): ground control points placed by hand in an
// image and on the orthophoto, library points confirmed, and a run's outliers switched
// off; saved as the mission's GCP file (georeg.gcp). It sits under the map: a click on the
// map brings both views there.
import { useEffect, useMemo, useRef, useState } from "react";
import { pointApi, why, type Chip } from "../api";
import { t, type Key } from "../i18n";
import { base, parent } from "../mission";
import {
  blockers,
  fromFile,
  fromProposals,
  groundAt,
  groundXY,
  imageAt,
  imageName,
  imageXY,
  newKey,
  toRows,
  withResults,
  type EditPoint,
} from "../points";
import { FolderBrowser, type Purpose } from "./FolderBrowser";

const SIZE = 256; // each view, screen pixels
const MIN_ZOOM = 0.125; // file pixels per screen pixel, as georeg.coordinator.chips allows
const MAX_ZOOM = 16;
export const GCP_FILE = "control_points.csv";

export interface Spot {
  lon: number;
  lat: number;
  n: number; // changes on every map click, so the same spot can be asked twice
}

interface Props {
  images: string[]; // stored paths
  ortho: string | null | undefined;
  fromService: boolean; // the orthophoto comes from a map service, when the mission runs
  dem: string[];
  output: string | undefined;
  owner: string;
  file: string | undefined; // the mission's GCP file, if any
  points: EditPoint[];
  setPoints: (f: (p: EditPoint[]) => EditPoint[]) => void;
  selected: string | undefined; // a point's key
  onSelect: (key: string | undefined) => void;
  spot: Spot | null; // the last map click
  onSaved: (path: string) => void;
  onClose: () => void;
}

/** One view: a picture, the points in it as crosses, a click measures. */
function View(props: {
  title: string;
  chip: Chip | null;
  marks: { key: string; x: number; y: number; label: string; tone: string }[];
  hint: string;
  onClick: (x: number, y: number) => void;
  zoom: number;
  onZoom: (z: number) => void;
  busy: boolean;
}) {
  return (
    <figure className="view">
      <figcaption>
        <strong>{props.title}</strong>
        <span className="row">
          <button
            type="button"
            className="tool"
            aria-label={t("pts.zoomIn")}
            onClick={() => props.onZoom(Math.max(MIN_ZOOM, props.zoom / 2))}
          >
            +
          </button>
          <button
            type="button"
            className="tool"
            aria-label={t("pts.zoomOut")}
            onClick={() => props.onZoom(Math.min(MAX_ZOOM, props.zoom * 2))}
          >
            −
          </button>
        </span>
      </figcaption>
      <div
        className={`view-pic${props.busy ? " busy" : ""}`}
        style={{ width: SIZE, height: SIZE }}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          props.onClick(e.clientX - r.left, e.clientY - r.top);
        }}
      >
        {props.chip ? <img src={props.chip.url} alt="" draggable={false} /> : null}
        {!props.chip && <p className="view-pic-hint">{props.hint}</p>}
        {props.chip && <span className="aim" aria-hidden="true" />}
        {props.marks
          .filter((m) => m.x >= 0 && m.y >= 0 && m.x <= SIZE && m.y <= SIZE)
          .map((m) => (
            <span
              key={m.key}
              className={`mark ${m.tone}`}
              style={{ left: m.x, top: m.y }}
              title={m.label}
            >
              <b>{m.label}</b>
            </span>
          ))}
      </div>
    </figure>
  );
}

/** A view's picture for ``key`` (empty: none), fetched when the key changes; the last one
 *  stays shown, as busy, until the next arrives, and an old picture's URL is let go. */
function useChip(key: string, fetch: () => Promise<Chip>, onError: (e: unknown) => void) {
  const [shown, setShown] = useState<{ chip: Chip; key: string } | null>(null);
  const latest = useRef({ fetch, onError });
  useEffect(() => {
    latest.current = { fetch, onError };
  });
  useEffect(() => {
    if (!key) return;
    let live = true; // a newer key wins over a late answer
    latest.current.fetch().then(
      (chip) => {
        if (!live) return URL.revokeObjectURL(chip.url);
        setShown((old) => {
          if (old) URL.revokeObjectURL(old.chip.url);
          return { chip, key };
        });
      },
      (e: unknown) => live && latest.current.onError(e),
    );
    return () => {
      live = false;
    };
  }, [key]);
  return { chip: shown?.chip ?? null, busy: !!key && shown?.key !== key };
}

export function PointEditor(p: Props) {
  const { images, ortho, points, setPoints, selected, onSelect, spot } = p;
  const [image, setImage] = useState(images[0]);
  const current = image && images.includes(image) ? image : images[0];
  const name = current ? imageName(current) : "";
  const [imgAt, setImgAt] = useState<{ line: number; sample: number } | null>(null);
  const [groundAtCentre, setGroundAtCentre] = useState<{ lon: number; lat: number } | null>(null);
  const [imgZoom, setImgZoom] = useState(1);
  const [orthoZoom, setOrthoZoom] = useState(1);
  const imgKey = current && imgAt ? `${current}|${imgAt.line}|${imgAt.sample}|${imgZoom}` : "";
  const orthoKey =
    ortho && groundAtCentre
      ? `${ortho}|${groundAtCentre.lon}|${groundAtCentre.lat}|${orthoZoom}`
      : "";
  // A map click brings both views there (the image's through its RPC, below).
  const [seenSpot, setSeenSpot] = useState(spot);
  if (spot !== seenSpot) {
    setSeenSpot(spot);
    if (spot) setGroundAtCentre({ lon: spot.lon, lat: spot.lat });
  }
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [areas, setAreas] = useState<string[]>([]);
  const [area, setArea] = useState("");
  const [browse, setBrowse] = useState<Purpose | null>(null);
  const [saving, setSaving] = useState(false);
  const loadedFile = useRef<string | undefined>(undefined);

  const mine = useMemo(() => points.filter((q) => q.image === name), [points, name]);
  const sel = points.find((q) => q.key === selected);
  const stop = blockers(points);
  const target = p.file ?? (p.output ? `${p.output}/${GCP_FILE}` : undefined);

  useEffect(() => {
    pointApi.areas().then(
      (a) => setAreas(Object.keys(a)),
      () => setAreas([]),
    );
  }, []);

  // The mission's GCP file, once, when the editor opens on one.
  useEffect(() => {
    if (!p.file || loadedFile.current === p.file || points.length) return;
    loadedFile.current = p.file;
    pointApi.load(p.file).then(
      (rows) => setPoints(() => rows.map(fromFile)),
      (e: unknown) => setError(why(e)),
    );
  }, [p.file, points.length, setPoints]);

  // The views follow their centres.
  const img = useChip(
    imgKey,
    () => pointApi.imageChip(current ?? "", imgAt?.line ?? 0, imgAt?.sample ?? 0, SIZE, imgZoom),
    (e) => setError(why(e)),
  );
  const orthoView = useChip(
    orthoKey,
    () =>
      pointApi.orthoChip(
        ortho ?? "",
        groundAtCentre?.lon ?? 0,
        groundAtCentre?.lat ?? 0,
        SIZE,
        orthoZoom,
      ),
    (e) => setError(why(e)),
  );
  const imgChip = img.chip;
  const orthoChip = orthoView.chip;

  // A map click brings both views there; the image's through its RPC.
  useEffect(() => {
    if (!spot || !current) return;
    let live = true; // a later click, or another image, wins over a late answer
    pointApi.locate(current, spot.lon, spot.lat).then(
      (at) => live && setImgAt(at),
      (e: unknown) => live && setError(why(e)),
    );
    return () => {
      live = false;
    };
  }, [spot, current]);

  const goTo = (q: EditPoint) => {
    onSelect(q.key);
    if (q.image !== name) setImage(images.find((i) => imageName(i) === q.image));
    if (Number.isFinite(q.line)) setImgAt({ line: q.line, sample: q.sample });
    if (q.onGround) setGroundAtCentre({ lon: q.lon, lat: q.lat });
  };
  const change = (key: string, patch: Partial<EditPoint>) =>
    setPoints((all) => all.map((q) => (q.key === key ? { ...q, ...patch } : q)));

  const add = () => {
    const taken = new Set(mine.map((q) => q.id));
    let n = mine.length + 1;
    while (taken.has(`P${n}`)) n++;
    const q: EditPoint = {
      key: newKey(),
      id: `P${n}`,
      image: name,
      line: NaN,
      sample: NaN,
      lon: NaN,
      lat: NaN,
      height: null,
      source: "orthophoto",
      accuracy_m: 1,
      use: "control",
      source_name: ortho ? base(ortho) : "",
      inImage: false,
      onGround: false,
      proposed: false,
    };
    setPoints((all) => [...all, q]);
    onSelect(q.key);
    setNote(t("pts.addHint"));
  };
  const propose = async () => {
    if (!current || !area) return;
    try {
      const found = await pointApi.propose(area, current, p.dem);
      const fresh = fromProposals(found, name, new Set(mine.map((q) => q.id)));
      setPoints((all) => [...all, ...fresh]);
      setNote(t(fresh.length ? "pts.proposed" : "pts.proposedNone", { n: fresh.length }));
      if (fresh[0]) goTo(fresh[0]);
    } catch (e) {
      setError(why(e));
    }
  };
  const save = async () => {
    if (!target) return;
    setSaving(true);
    try {
      await pointApi.save(target, toRows(points), p.owner.trim() || "local");
      p.onSaved(target);
      setNote(t("pts.saved", { file: base(target) }));
      setError(null);
    } catch (e) {
      setError(why(e));
    } finally {
      setSaving(false);
    }
  };
  const picked = async (kind: Purpose, path: string) => {
    setBrowse(null);
    try {
      if (kind === "gcp") {
        const rows = await pointApi.load(path);
        setPoints(() => rows.map(fromFile));
        p.onSaved(path);
      } else {
        const qa = await pointApi.qa(path);
        setPoints((all) => withResults(all, qa));
        const g = qa.gcps;
        setNote(
          t("pts.results", {
            image: qa.image,
            grade: qa.grade,
            n: g?.outliers ?? 0,
            ce90: g?.check_ce90_m == null ? "–" : `${g.check_ce90_m.toFixed(2)} m`,
          }),
        );
      }
      setError(null);
    } catch (e) {
      setError(why(e));
    }
  };

  const tone = (q: EditPoint) =>
    q.key === selected
      ? "sel"
      : q.proposed
        ? "prop"
        : q.use === "off"
          ? "off"
          : q.result?.outlier
            ? "bad"
            : "ok";
  const origin = imgChip?.origin;
  const corners = orthoChip?.corners;
  const imgMarks = origin
    ? mine
        .filter((q) => Number.isFinite(q.line))
        .map((q) => ({
          key: q.key,
          label: q.id,
          tone: tone(q),
          ...imageXY(origin, q.line, q.sample),
        }))
    : [];
  const orthoMarks = corners
    ? mine
        .filter((q) => q.onGround)
        .map((q) => ({
          key: q.key,
          label: q.id,
          tone: tone(q),
          ...groundXY(corners, SIZE, q.lon, q.lat),
        }))
    : [];

  return (
    <section className="editor" aria-label={t("pts.title")}>
      <header className="editor-bar">
        <h3>{t("pts.title")}</h3>
        <select
          aria-label={t("pts.image")}
          value={current ?? ""}
          onChange={(e) => setImage(e.target.value)}
        >
          {images.map((i) => (
            <option key={i} value={i}>
              {imageName(i)}
            </option>
          ))}
        </select>
        <button type="button" className="btn small" onClick={add} disabled={!current}>
          {t("pts.add")}
        </button>
        <span className="row nowrap">
          <select aria-label={t("pts.area")} value={area} onChange={(e) => setArea(e.target.value)}>
            <option value="">{t("pts.library")}</option>
            {areas.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn small"
            disabled={!area || !current}
            onClick={() => void propose()}
          >
            {t("pts.propose")}
          </button>
        </span>
        <button type="button" className="btn small quiet" onClick={() => setBrowse("qa")}>
          {t("pts.loadResults")}
        </button>
        <button type="button" className="btn small quiet" onClick={() => setBrowse("gcp")}>
          {t("pts.open")}
        </button>
        <span className="grow" />
        <button
          type="button"
          className="btn small primary"
          disabled={!target || saving || stop.length > 0 || !points.length}
          title={target ? base(target) : t("pts.needOutput")}
          onClick={() => void save()}
        >
          {t("pts.save")}
        </button>
        <button type="button" className="tool" aria-label={t("pts.close")} onClick={p.onClose}>
          ×
        </button>
      </header>
      {(error || note || stop.length > 0 || !target) && (
        <p className={`editor-msg${error ? " bad" : ""}`} role={error ? "alert" : "status"}>
          {error ??
            [
              ...stop.map((b) => t(b.key, { n: b.n })),
              ...(target ? [] : [t("pts.needOutput")]),
              note ?? "",
            ]
              .filter(Boolean)
              .join(" · ")}
        </p>
      )}
      <div className="editor-body">
        <div className="views">
          <View
            title={t("pts.inImage", { image: name })}
            chip={imgChip}
            marks={imgMarks}
            hint={t("pts.mapFirst")}
            zoom={imgZoom}
            onZoom={setImgZoom}
            busy={img.busy}
            onClick={(x, y) => {
              if (!imgChip?.origin) return;
              const at = imageAt(imgChip.origin, x, y);
              if (sel && sel.image === name) {
                change(sel.key, { ...at, inImage: true, proposed: false, result: undefined });
                setImgAt(at);
              } else setNote(t("pts.pickFirst"));
            }}
          />
          <View
            title={ortho ? t("pts.onOrtho", { ortho: base(ortho) }) : t("pts.noOrtho")}
            chip={ortho ? orthoChip : null}
            marks={orthoMarks}
            hint={t(ortho ? "pts.mapFirst" : p.fromService ? "pts.serviceHint" : "pts.noOrthoHint")}
            zoom={orthoZoom}
            onZoom={setOrthoZoom}
            busy={orthoView.busy}
            onClick={(x, y) => {
              if (!orthoChip?.corners) return;
              const at = groundAt(orthoChip.corners, SIZE, x, y);
              if (sel && sel.image === name) {
                change(sel.key, { ...at, onGround: true, result: undefined });
                setGroundAtCentre(at);
              } else setNote(t("pts.pickFirst"));
            }}
          />
        </div>
        <div className="pts-table">
          {mine.length === 0 ? (
            <p className="hint">{t("pts.none", { image: name })}</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>{t("pts.id")}</th>
                  <th>{t("pts.use")}</th>
                  <th>{t("pts.accuracy")}</th>
                  <th>{t("pts.state")}</th>
                  <th>{t("pts.residual")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {mine.map((q) => {
                  const r = q.result;
                  const res =
                    r && r.line != null && r.sample != null ? Math.hypot(r.line, r.sample) : null;
                  return (
                    <tr
                      key={q.key}
                      className={q.key === selected ? "sel" : undefined}
                      onClick={() => goTo(q)}
                    >
                      <td>
                        <input
                          className="text id"
                          value={q.id}
                          maxLength={64}
                          aria-label={t("pts.id")}
                          onChange={(e) => change(q.key, { id: e.target.value })}
                        />
                      </td>
                      <td>
                        <select
                          value={q.use}
                          aria-label={t("pts.use")}
                          onChange={(e) =>
                            change(q.key, { use: e.target.value as EditPoint["use"] })
                          }
                        >
                          <option value="control">{t("pts.use.control")}</option>
                          <option value="check">{t("pts.use.check")}</option>
                          <option value="off">{t("pts.use.off")}</option>
                        </select>
                      </td>
                      <td>
                        <input
                          className="text num"
                          type="number"
                          min={0.01}
                          step={0.1}
                          defaultValue={q.accuracy_m}
                          aria-label={t("pts.accuracy")}
                          onChange={(e) => {
                            // uncontrolled, so "0.5" can be typed through "0" and "0."
                            const v = e.target.valueAsNumber;
                            if (v > 0) change(q.key, { accuracy_m: v });
                          }}
                        />
                      </td>
                      <td>
                        <span
                          className={`chip ${q.proposed ? "queued" : q.inImage && q.onGround ? "succeeded" : "paused"}`}
                        >
                          {t(
                            (q.proposed
                              ? "pts.state.proposed"
                              : !q.inImage
                                ? "pts.state.noImage"
                                : !q.onGround
                                  ? "pts.state.noGround"
                                  : "pts.state.placed") as Key,
                          )}
                        </span>
                      </td>
                      <td>
                        {res == null ? (
                          "–"
                        ) : (
                          <span className={r?.outlier ? "outlier" : undefined}>
                            {res.toFixed(2)} m{r?.outlier ? ` · ${t("pts.outlier")}` : ""}
                          </span>
                        )}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="tool danger"
                          aria-label={t("pts.remove", { id: q.id })}
                          onClick={(e) => {
                            e.stopPropagation();
                            setPoints((all) => all.filter((x) => x.key !== q.key));
                          }}
                        >
                          ×
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
      {browse && (
        <FolderBrowser
          purpose={browse}
          start={browse === "gcp" ? (p.file ? parent(p.file) : p.output) : p.output}
          onPick={([path]) => path && void picked(browse, path)}
          onClose={() => setBrowse(null)}
        />
      )}
    </section>
  );
}
