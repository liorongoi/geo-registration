// The mission's extent (SRS FR-AOI-001, 011 to 014): the whole images, or an AOI picked
// from the library, drawn on the map or imported from a file and saved to the library.
import { useRef, useState } from "react";
import { aoiApi, type Polygons, type SavedAoi } from "../api";
import { overlaps, readAoiFile, size, type Box } from "../aoi";
import { t } from "../i18n";

export interface Sketch {
  polygons: Polygons;
  sourceCrs: string;
}

interface Props {
  extent: "image" | "aoi";
  aoiId: string | undefined;
  aois: SavedAoi[];
  imageBoxes: Box[]; // the picked images' outlines, to offer only AOIs over them
  owner: string;
  sketch: Sketch | null;
  drawing: boolean;
  onExtent: (e: "image" | "aoi") => void;
  onPick: (id: string | undefined) => void;
  onSketch: (s: Sketch | null) => void;
  onDraw: (on: boolean) => void;
  onSaved: (id: string) => void;
}

function Size({ polygons }: { polygons: Polygons }) {
  const s = size(polygons);
  const f = (v: number) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
  return (
    <span className="area-size">
      {t("area.size", { km2: f(s.km2), w: f(s.widthKm), h: f(s.heightKm) })}
    </span>
  );
}

export function AreaStep(p: Props) {
  const file = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const over = (a: SavedAoi) =>
    !p.imageBoxes.length || p.imageBoxes.some((b) => overlaps(a.box, b));
  // The picked AOI stays offered even off the images, with a warning, so the pick shows.
  const offered = p.aois.filter((a) => a.id === p.aoiId || over(a));
  const hidden = p.aois.length - offered.length;
  const picked = p.aois.find((a) => a.id === p.aoiId);

  const load = async (f: File) => {
    try {
      p.onSketch({ polygons: readAoiFile(f.name, await f.text()), sourceCrs: "EPSG:4326" });
      setName(f.name.replace(/\.[^.]+$/, ""));
      setError(null);
    } catch (e) {
      setError(`${f.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  };
  const save = async () => {
    if (!p.sketch) return;
    try {
      const { id } = await aoiApi.save(name.trim(), p.sketch.polygons, p.owner.trim() || "local");
      p.onSaved(id);
      p.onSketch(null);
      setName("");
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  const remove = async (a: SavedAoi) => {
    if (!window.confirm(t("area.confirmDelete", { name: a.name }))) return;
    try {
      await aoiApi.remove(a.id);
      p.onPick(undefined);
      p.onSaved("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <>
      <div className="field inline">
        <span id="extent-label">{t("area.label")}</span>
        <div className="seg" role="radiogroup" aria-labelledby="extent-label">
          {(["image", "aoi"] as const).map((v) => (
            <label key={v}>
              <input
                type="radio"
                name="extent"
                id={`extent-${v}`}
                checked={p.extent === v}
                onChange={() => p.onExtent(v)}
              />
              <span>{t(`area.${v}`)}</span>
            </label>
          ))}
        </div>
      </div>
      {p.extent === "aoi" && (
        <>
          {!p.sketch && (
            <div className="field inline">
              <label htmlFor="aoi-pick">{t("area.saved")}</label>
              <div className="row" style={{ flexWrap: "nowrap" }}>
                <select
                  id="aoi-pick"
                  className="grow-1"
                  value={p.aoiId ?? ""}
                  onChange={(e) => p.onPick(e.target.value || undefined)}
                >
                  <option value="">{t("area.none")}</option>
                  {offered.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
                </select>
                {picked && (
                  <button
                    type="button"
                    className="tool danger"
                    title={t("area.delete")}
                    aria-label={t("area.delete")}
                    onClick={() => void remove(picked)}
                  >
                    ×
                  </button>
                )}
              </div>
              {picked && (
                <span className="hint">
                  <Size polygons={picked.polygons} />
                  {picked.source_crs !== "EPSG:4326" &&
                    ` · ${t("area.sourceCrs", { crs: picked.source_crs })}`}
                  {!over(picked) && <span className="warn"> · {t("area.outside")}</span>}
                </span>
              )}
              {hidden > 0 && <span className="hint">{t("area.otherAois", { n: hidden })}</span>}
            </div>
          )}
          {p.sketch ? (
            <div className="field inline">
              <label htmlFor="aoi-name">{t("area.name")}</label>
              <div className="row" style={{ flexWrap: "nowrap" }}>
                <input
                  id="aoi-name"
                  className="text grow-1"
                  value={name}
                  maxLength={100}
                  onChange={(e) => setName(e.target.value)}
                />
                <button
                  type="button"
                  className="btn small primary"
                  disabled={!name.trim()}
                  onClick={() => void save()}
                >
                  {t("area.save")}
                </button>
                <button type="button" className="btn small quiet" onClick={() => p.onSketch(null)}>
                  {t("area.discard")}
                </button>
              </div>
              <span className="hint">
                <Size polygons={p.sketch.polygons} /> · {t("area.edit")}
              </span>
            </div>
          ) : (
            <div className="field inline">
              <span />
              <div className="row">
                <button
                  type="button"
                  className="btn small"
                  aria-pressed={p.drawing}
                  onClick={() => p.onDraw(!p.drawing)}
                >
                  {t("area.draw")}
                </button>
                <button type="button" className="btn small" onClick={() => file.current?.click()}>
                  {t("area.import")}
                </button>
                <input
                  ref={file}
                  type="file"
                  accept=".geojson,.json,.kml"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void load(f);
                    e.target.value = "";
                  }}
                />
              </div>
            </div>
          )}
          {error && (
            <p className="msg bad" role="alert">
              {error}
            </p>
          )}
        </>
      )}
    </>
  );
}
