// The map (SRS NFR-UI-002, FR-CRS-001): a basemap the user can switch or turn off, the
// outlines of the picked images and the orthophoto, and the ground point under the cursor.
import "ol/ol.css";
import Feature from "ol/Feature";
import OlMap from "ol/Map";
import View from "ol/View";
import { defaults as defaultControls, ScaleLine } from "ol/control";
import Polygon from "ol/geom/Polygon";
import TileLayer from "ol/layer/Tile";
import VectorLayer from "ol/layer/Vector";
import { fromLonLat, toLonLat } from "ol/proj";
import VectorSource from "ol/source/Vector";
import XYZ from "ol/source/XYZ";
import { Fill, Stroke, Style, Text } from "ol/style";
import { useEffect, useRef, useState } from "react";
import { mapApi, type Basemap, type Footprint } from "../api";
import { degrees } from "../format";
import { t } from "../i18n";
import { base } from "../mission";

const BASEMAP_KEY = "georeg.basemap";
const DMS_KEY = "georeg.dms";

// Fixed colours with a dark halo: they read on satellite imagery and on a street map alike,
// in either theme.
const HALO = new Stroke({ color: "rgba(0, 0, 0, 0.55)", width: 4 });

function imageStyle(name: string): Style[] {
  return [
    new Style({ stroke: HALO }),
    new Style({
      stroke: new Stroke({ color: "#5fd3b3", width: 2 }),
      fill: new Fill({ color: "rgba(95, 211, 179, 0.14)" }),
      text: new Text({
        text: name,
        font: "600 12px 'Inter Variable', system-ui, sans-serif",
        fill: new Fill({ color: "#ffffff" }),
        stroke: new Stroke({ color: "rgba(0, 0, 0, 0.7)", width: 3 }),
        overflow: true,
      }),
    }),
  ];
}

const ORTHO_STYLE = [
  new Style({ stroke: HALO }),
  new Style({ stroke: new Stroke({ color: "#f2c060", width: 2, lineDash: [8, 6] }) }),
];

interface Props {
  images: string[];
  ortho: string | null | undefined;
}

export function MapView({ images, ortho }: Props) {
  const target = useRef<HTMLDivElement>(null);
  const map = useRef<OlMap | null>(null);
  const tiles = useRef(new TileLayer({ zIndex: 0 }));
  const outlines = useRef(new VectorSource());
  const [basemaps, setBasemaps] = useState<Basemap[]>([]);
  const [chosen, setChosen] = useState(() => localStorage.getItem(BASEMAP_KEY));
  const [dms, setDms] = useState(() => localStorage.getItem(DMS_KEY) === "1");
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  // Files without an outline, for the request they answer (stale answers are not shown).
  const [lacking, setLacking] = useState<{ key: string; list: [string, string][] }>({
    key: "",
    list: [],
  });

  // The map itself, made once.
  useEffect(() => {
    if (!target.current) return;
    const m = new OlMap({
      target: target.current,
      layers: [
        tiles.current,
        new VectorLayer({ source: outlines.current, zIndex: 1, declutter: true }),
      ],
      view: new View({ center: fromLonLat([35, 31.5]), zoom: 6, maxZoom: 21 }),
      controls: defaultControls({ attributionOptions: { collapsible: false } }).extend([
        new ScaleLine(),
      ]),
    });
    m.on("pointermove", (e) => {
      const [lon, lat] = toLonLat(e.coordinate);
      setCursor([lon ?? 0, lat ?? 0]);
    });
    m.getViewport()?.addEventListener("pointerleave", () => setCursor(null));
    map.current = m;
    return () => m.setTarget(undefined);
  }, []);

  useEffect(() => {
    mapApi.config().then(
      (c) => setBasemaps(c.basemaps),
      () => setBasemaps([]),
    );
  }, []);

  const active = basemaps.find((b) => b.id === (chosen ?? basemaps[0]?.id));
  useEffect(() => {
    tiles.current.setSource(
      active
        ? new XYZ({
            url: active.url,
            attributions: active.attribution,
            maxZoom: 19,
            crossOrigin: null,
          })
        : null,
    );
  }, [active]);

  // The outlines of what the mission names, fetched when it changes.
  const wanted = [...images, ...(ortho ? [ortho] : [])];
  const key = wanted.join("\n");
  useEffect(() => {
    const paths = key ? key.split("\n") : [];
    const source = outlines.current;
    if (!paths.length) {
      source.clear();
      return;
    }
    let live = true;
    mapApi.footprints(paths).then(
      (found) => {
        if (!live) return;
        const features: Feature[] = [];
        const list: [string, string][] = [];
        for (const [path, f] of Object.entries(found) as [string, Footprint][]) {
          if ("error" in f) {
            list.push([base(path), f.error]);
            continue;
          }
          const ring = f.ring.map((p) => fromLonLat(p));
          const feature = new Feature(new Polygon([[...ring, ring[0] ?? [0, 0]]]));
          feature.setStyle(
            path === ortho ? ORTHO_STYLE : imageStyle(base(path).replace(/\.[^.]+$/, "")),
          );
          features.push(feature);
        }
        source.clear();
        source.addFeatures(features);
        setLacking({ key, list });
        const extent = source.getExtent();
        if (features.length && extent && map.current) {
          map.current
            .getView()
            .fit(extent, { padding: [48, 48, 48, 48], maxZoom: 16, duration: 300 });
        }
      },
      (e: Error) => live && setLacking({ key, list: [["", e.message]] }),
    );
    return () => {
      live = false;
    };
  }, [key, ortho]);

  const missing = key && lacking.key === key ? lacking.list : [];
  const pickBasemap = (id: string) => {
    setChosen(id);
    localStorage.setItem(BASEMAP_KEY, id);
  };
  const toggleDms = () => {
    setDms(!dms);
    localStorage.setItem(DMS_KEY, dms ? "0" : "1");
  };

  return (
    <div className="mapview">
      <div ref={target} className="olmap" role="application" aria-label={t("map.title")} />
      <div className="map-tools">
        <label htmlFor="basemap" className="sr">
          {t("map.basemap")}
        </label>
        <select
          id="basemap"
          value={active?.id ?? "none"}
          onChange={(e) => pickBasemap(e.target.value)}
        >
          {basemaps.map((b) => (
            <option key={b.id} value={b.id}>
              {b.name}
            </option>
          ))}
          <option value="none">{t("map.noBasemap")}</option>
        </select>
      </div>
      {!wanted.length && <p className="map-hint">{t("map.empty")}</p>}
      {missing.length > 0 && (
        <div className="map-missing" role="status">
          <strong>{t("map.noFootprint", { n: missing.length })}</strong>
          <ul>
            {missing.map(([name, why]) => (
              <li key={name + why}>
                {name && <b>{name}: </b>}
                {why}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="coords">
        <span aria-live="off">
          {cursor
            ? `${degrees(cursor[1], "lat", dms)}, ${degrees(cursor[0], "lon", dms)}`
            : t("map.pointHint")}
        </span>
        <button type="button" className="link" onClick={toggleDms} aria-pressed={dms}>
          {dms ? t("map.decimal") : t("map.dms")}
        </button>
      </div>
    </div>
  );
}
