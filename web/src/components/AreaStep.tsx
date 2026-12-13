// The mission's extent (SRS FR-AOI-001, 011 to 014): the whole images, or an AOI picked
// from the library, drawn on the map or imported from a file and saved to the library.
import { useMemo, useRef, useState } from "react";
import { aoiApi, why, type Polygons, type SavedAoi } from "../api";
import { overlaps, readAoiFile, size, type Box } from "../aoi";
import { t } from "../i18n";
import { Seg } from "./Seg";

interface Props {
  extent: "image" | "aoi";
  scope: "aoi" | "aoi-focus";
  aoiId: string | undefined;
  aois: SavedAoi[];
  imageBoxes: Box[]; // the picked images' outlines, to offer only AOIs over them
  owner: string;
  sketch: Polygons | null; // drawn or imported, not saved yet
  drawing: boolean;
  onExtent: (e: "image" | "aoi") => void;
  onScope: (s: "aoi" | "aoi-focus") => void;
  onPick: (id: string | undefined) => void;
  onSketch: (s: Polygons | null) => void;
  onDraw: (on: boolean) => void;
  onShowAll: () => void; // move the map to every saved AOI, to pick one there
  onChanged: (id: string | undefined) => void; // saved (its id) or deleted: reload, pick
}

function Size({ polygons, box }: { polygons: Polygons; box?: Box }) {
  const s = useMemo(() => size(polygons, box), [polygons, box]);
  const f = (v: number) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
  return <span>{t("area.size", { km2: f(s.km2), w: f(s.widthKm), h: f(s.heightKm) })}</span>;
}

export function AreaStep(p: Props) {
  const file = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const { imageBoxes, aois, aoiId } = p;
  const { offered, picked, pickedOver } = useMemo(() => {
    const over = (a: SavedAoi) => !imageBoxes.length || imageBoxes.some((b) => overlaps(a.box, b));
    const picked = aois.find((a) => a.id === aoiId);
    // The picked AOI stays offered even off the images, with a warning, so the pick shows.
    return {
      offered: aois.filter((a) => a === picked || over(a)),
      picked,
      pickedOver: !picked || over(picked),
    };
  }, [imageBoxes, aois, aoiId]);
  const hidden = aois.length - offered.length;

  const load = async (f: File) => {
    try {
      p.onSketch(readAoiFile(f.name, await f.text()));
      setName(f.name.replace(/\.[^.]+$/, ""));
      setError(null);
    } catch (e) {
      setError(`${f.name}: ${why(e)}`);
    }
  };
  const save = async () => {
    if (!p.sketch) return;
    try {
      const { id } = await aoiApi.save(name.trim(), p.sketch, p.owner.trim() || "local");
      p.onChanged(id);
      p.onSketch(null);
      setName("");
      setError(null);
    } catch (e) {
      setError(why(e));
    }
  };
  const remove = async (a: SavedAoi) => {
    if (!window.confirm(t("area.confirmDelete", { name: a.name }))) return;
    try {
      await aoiApi.remove(a.id);
      p.onChanged(undefined);
    } catch (e) {
      setError(why(e));
    }
  };

  return (
    <>
      <Seg
        name="extent"
        label={t("area.label")}
        options={["image", "aoi"] as const}
        value={p.extent}
        text={(v) => t(`area.${v}`)}
        onChange={p.onExtent}
      />
      {p.extent === "aoi" && (
        <>
          {!p.sketch && (
            <div className="field inline">
              <label htmlFor="aoi-pick">{t("area.saved")}</label>
              <div className="row nowrap">
                <select
                  id="aoi-pick"
                  className="grow"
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
                  <Size polygons={picked.polygons} box={picked.box} />
                  {picked.source_crs !== "EPSG:4326" &&
                    ` · ${t("area.sourceCrs", { crs: picked.source_crs })}`}
                  {!pickedOver && <span className="warn"> · {t("area.outside")}</span>}
                </span>
              )}
              {hidden > 0 && <span className="hint">{t("area.otherAois", { n: hidden })}</span>}
              {aois.length > 0 && (
                <span className="hint row">
                  <button type="button" className="btn small" onClick={p.onShowAll}>
                    {t("area.showAll", { n: aois.length })}
                  </button>
                  {t("area.clickToPick")}
                </span>
              )}
            </div>
          )}
          {p.sketch ? (
            <div className="field inline">
              <label htmlFor="aoi-name">{t("area.name")}</label>
              <div className="row nowrap">
                <input
                  id="aoi-name"
                  className="text grow"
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
                <Size polygons={p.sketch} /> · {t("area.edit")}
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
          {p.aoiId && !p.sketch && (
            <Seg
              name="aoi-scope"
              label={t("area.scope")}
              options={["aoi", "aoi-focus"] as const}
              value={p.scope}
              text={(v) => t(`area.scope.${v}`)}
              onChange={p.onScope}
            />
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
