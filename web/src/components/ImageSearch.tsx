// Image search (SRS FR-SRC-001 to 003): the image catalogues searched over the map's view
// or the picked AOI, by dates, cloud cover, off-nadir angle and sensor; the footprints go
// on the map, each with its preview. A product the account holds is downloaded to the
// downloads folder, and from there added to the mission like any other image.
import { useEffect, useState } from "react";
import {
  api,
  searchApi,
  why,
  type Box,
  type Catalogue,
  type FoundImage,
  type ImageDownload,
} from "../api";
import { size } from "../format";
import { t } from "../i18n";

interface Props {
  view: Box | null; // what the map shows
  aoiBox: Box | null; // the picked AOI's box, if any
  onFound: (items: FoundImage[]) => void; // their footprints go on the map
  hovered: string | undefined;
  onHover: (id: string | undefined) => void;
  onAdd: (paths: string[]) => void; // images to add to the mission
  onClose: () => void;
}

const POLL_MS = 2000;

/** ``stored`` (root:a/b) as the folder listing takes it: [root, path]. */
function split(stored: string): [string, string] {
  const at = stored.indexOf(":");
  return [stored.slice(0, at), stored.slice(at + 1)];
}

const shown = (v: number | null, unit: string, digits = 0) =>
  v === null ? t("search.unknown") : `${v.toFixed(digits)}${unit}`;

export function ImageSearch({ view, aoiBox, onFound, hovered, onHover, onAdd, onClose }: Props) {
  const [catalogues, setCatalogues] = useState<Catalogue[]>([]);
  const [cid, setCid] = useState("");
  const [useAoi, setUseAoi] = useState(!!aoiBox);
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [cloud, setCloud] = useState("");
  const [angle, setAngle] = useState("");
  const [sensors, setSensors] = useState("");
  // What the last search found, with the catalogue it came from (previews and downloads
  // go to that one, whatever is picked since).
  const [result, setResult] = useState<{ cid: string; items: FoundImage[] } | null>(null);
  const items = result?.items ?? null;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [downloads, setDownloads] = useState<ImageDownload[]>([]);

  useEffect(() => {
    searchApi.catalogues().then(
      (c) => {
        setCatalogues(c.catalogues);
        setCid((now) => now || (c.catalogues[0]?.id ?? ""));
        if (c.downloads) void searchApi.downloads().then(setDownloads, () => undefined);
      },
      (e) => setError(why(e)),
    );
  }, []);

  // While a download runs, its progress is read again every few seconds.
  const running = downloads.some((d) => d.state === "queued" || d.state === "running");
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      searchApi.downloads().then(setDownloads, () => undefined);
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [running]);

  const area = useAoi && aoiBox ? aoiBox : view;
  const run = () => {
    if (!cid || !area) return;
    setBusy(true);
    setError("");
    const num = (s: string) => (s.trim() === "" ? undefined : Number(s));
    searchApi
      .search({
        connection: cid,
        bbox: area,
        start: start || undefined,
        end: end || undefined,
        max_cloud: num(cloud),
        max_off_nadir: num(angle),
        sensors: sensors
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
      })
      .then(
        (r) => {
          setResult({ cid, items: r.items });
          onFound(r.items);
        },
        (e) => setError(why(e)),
      )
      .finally(() => setBusy(false));
  };

  const from = result?.cid ?? cid;
  const download = (f: FoundImage) =>
    searchApi.download(from, f.collection ?? "", f.id).then(
      (d) => setDownloads((now) => [d, ...now]),
      (e) => setError(why(e)),
    );

  const add = (d: ImageDownload) => {
    const [root, path] = split(d.folder);
    api.folder(root, path).then(
      (listing) => {
        const images = listing.files.filter((f) =>
          ["image", "raw"].includes(listing.kinds[f.name] ?? "other"),
        );
        if (images.length) onAdd(images.map((f) => f.path));
        else setError(t("search.noImages", { folder: d.folder }));
      },
      (e) => setError(why(e)),
    );
  };

  const catalogue = catalogues.find((c) => c.id === cid);
  return (
    <section className="editor search" aria-label={t("search.title")}>
      <header className="editor-bar">
        <h3>{t("search.title")}</h3>
        <select
          aria-label={t("search.catalogue")}
          value={cid}
          onChange={(e) => setCid(e.target.value)}
        >
          {catalogues.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
        <button type="button" className="btn quiet small" onClick={onClose}>
          {t("search.close")}
        </button>
      </header>
      {!catalogues.length && !error && <p className="editor-msg">{t("search.none")}</p>}
      {catalogue && !catalogue.terms_acknowledged && (
        <p className="editor-msg">{t("search.terms")}</p>
      )}
      {catalogue && !catalogue.held && <p className="editor-msg">{t("search.searchOnly")}</p>}
      {error && (
        <p className="editor-msg bad" role="alert">
          {error}
        </p>
      )}
      <div className="editor-body search-body">
        <form
          className="search-form"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <fieldset>
            <legend>{t("search.area")}</legend>
            <label>
              <input type="radio" checked={!useAoi} onChange={() => setUseAoi(false)} />
              {t("search.view")}
            </label>
            <label>
              <input
                type="radio"
                checked={useAoi}
                disabled={!aoiBox}
                onChange={() => setUseAoi(true)}
              />
              {t("search.aoi")}
            </label>
          </fieldset>
          <label>
            {t("search.from")}
            <input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
          </label>
          <label>
            {t("search.to")}
            <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
          </label>
          <label>
            {t("search.cloud")}
            <input
              type="number"
              min={0}
              max={100}
              value={cloud}
              onChange={(e) => setCloud(e.target.value)}
            />
          </label>
          <label>
            {t("search.angle")}
            <input
              type="number"
              min={0}
              max={90}
              value={angle}
              onChange={(e) => setAngle(e.target.value)}
            />
          </label>
          <label>
            {t("search.sensors")}
            <input
              value={sensors}
              placeholder="worldview-3, pleiades-neo"
              onChange={(e) => setSensors(e.target.value)}
            />
          </label>
          <button type="submit" className="btn small" disabled={busy || !cid || !area}>
            {busy ? t("search.running") : t("search.run")}
          </button>
        </form>
        {items && (
          <ul className="found" aria-label={t("search.found", { n: items.length })}>
            {!items.length && <li className="unset">{t("search.nothing")}</li>}
            {items.map((f) => (
              <li
                key={f.id}
                className={f.id === hovered ? "on" : undefined}
                onMouseEnter={() => onHover(f.id)}
                onMouseLeave={() => onHover(undefined)}
              >
                {f.preview && f.collection && (
                  <img
                    src={searchApi.previewUrl(from, f.collection, f.id)}
                    alt={t("search.preview", { id: f.id })}
                    loading="lazy"
                  />
                )}
                <div>
                  <b title={f.id}>{f.id}</b>
                  <small>
                    {[
                      f.datetime?.slice(0, 10) ?? t("search.unknown"),
                      f.sensor ?? t("search.unknown"),
                      `${t("search.cloudShort")} ${shown(f.cloud_cover, "%")}`,
                      `${t("search.angleShort")} ${shown(f.off_nadir, "°", 1)}`,
                      ...(f.gsd === null ? [] : [`${f.gsd.toFixed(2)} m`]),
                    ].join(" · ")}
                  </small>
                  {f.downloadable && f.collection && (
                    <button type="button" className="btn small" onClick={() => void download(f)}>
                      {t("search.download")}
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ul>
        )}
        {downloads.length > 0 && (
          <ul className="downloads" aria-label={t("search.downloads")}>
            {downloads.map((d) => (
              <li key={d.id}>
                <span title={d.folder}>{d.item}</span>
                <small>
                  {t(`search.state.${d.state}`)}
                  {d.bytes > 0 && ` · ${size(d.bytes)}`}
                  {d.error && ` · ${d.error}`}
                </small>
                {d.state === "done" && (
                  <button type="button" className="btn small" onClick={() => add(d)}>
                    {t("search.add")}
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
