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
import Draw from "ol/interaction/Draw";
import Modify from "ol/interaction/Modify";
import MultiPolygon from "ol/geom/MultiPolygon";
import { useEffect, useRef, useState } from "react";
import { mapApi, type Basemap, type Footprint, type Polygons, type SavedAoi } from "../api";
import { boxOf, type Box } from "../aoi";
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

const AOI_PICKED = [
  new Style({ stroke: HALO }),
  new Style({
    stroke: new Stroke({ color: "#ff6fae", width: 2.5 }),
    fill: new Fill({ color: "rgba(255, 111, 174, 0.12)" }),
  }),
];

function aoiOffered(name: string): Style {
  return new Style({
    stroke: new Stroke({ color: "rgba(255, 255, 255, 0.9)", width: 1.5, lineDash: [4, 4] }),
    fill: new Fill({ color: "rgba(255, 255, 255, 0.06)" }),
    text: new Text({
      text: name,
      font: "600 12px 'Inter Variable', system-ui, sans-serif",
      fill: new Fill({ color: "#ffffff" }),
      stroke: new Stroke({ color: "rgba(0, 0, 0, 0.7)", width: 3 }),
    }),
  });
}

const toMap = (polygons: Polygons) =>
  new MultiPolygon(polygons.map((p) => p.map((r) => r.map((c) => fromLonLat(c)))));

/** Moves the view to show ``extent``, with room around it. */
function fitTo(m: OlMap | null, extent: number[] | null | undefined, maxZoom = 17) {
  if (extent) m?.getView().fit(extent, { padding: [64, 64, 64, 64], maxZoom, duration: 300 });
}

const toLonLatPolygons = (g: Polygon | MultiPolygon): Polygons => {
  const polys = g instanceof Polygon ? [g.getCoordinates()] : g.getCoordinates();
  return polys.map((p) => p.map((r) => r.map((c) => toLonLat(c) as [number, number])));
};

interface Props {
  images: string[];
  ortho: string | null | undefined;
  aois: SavedAoi[]; // offered for picking (FR-AOI-014)
  aoiId: string | undefined;
  sketch: Polygons | null; // drawn or imported, not saved yet
  drawing: boolean;
  onImageBoxes: (boxes: Box[]) => void;
  onPickAoi: (id: string) => void;
  onSketch: (polygons: Polygons) => void;
  onCancelDraw: () => void;
}

export function MapView(props: Props) {
  const { images, ortho, aois, aoiId, sketch, drawing } = props;
  // The latest callbacks, for the map's own listeners, which are made once.
  const calls = useRef(props);
  useEffect(() => {
    calls.current = props;
  });
  const areas = useRef(new VectorSource());
  const sketched = useRef(new VectorSource());
  const draw = useRef<Draw | null>(null);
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
        new VectorLayer({ source: areas.current, zIndex: 2 }),
        new VectorLayer({ source: sketched.current, zIndex: 3, style: AOI_PICKED }),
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
    m.on("singleclick", (e) => {
      if (draw.current) return; // a click while drawing adds a corner, it picks nothing
      m.forEachFeatureAtPixel(e.pixel, (f) => {
        const id = f.get("aoi") as string | undefined;
        if (id) calls.current.onPickAoi(id);
        return !!id;
      });
    });
    const modify = new Modify({ source: sketched.current });
    modify.on("modifyend", (e) => {
      const g = e.features.item(0)?.getGeometry();
      if (g instanceof Polygon || g instanceof MultiPolygon) {
        sent.current = toLonLatPolygons(g);
        calls.current.onSketch(sent.current);
      }
    });
    m.addInteraction(modify);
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
      calls.current.onImageBoxes([]);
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
        calls.current.onImageBoxes(
          Object.entries(found).flatMap(([path, f]) =>
            "ring" in f && path !== ortho ? [boxOf(f.ring)] : [],
          ),
        );
        const extent = source.getExtent();
        if (features.length && extent && map.current) {
          fitTo(map.current, extent, 16);
        }
      },
      (e: Error) => {
        if (!live) return;
        setLacking({ key, list: [["", e.message]] });
        calls.current.onImageBoxes([]);
      },
    );
    return () => {
      live = false;
    };
  }, [key, ortho]);

  // The AOIs offered, built when the list changes; a pick restyles two features and moves
  // the view to the picked one.
  const byId = useRef(new Map<string, Feature>());
  useEffect(() => {
    const features = new Map(
      aois.map((a) => {
        const f = new Feature(toMap(a.polygons));
        f.setProperties({ aoi: a.id, name: a.name });
        f.setStyle(aoiOffered(a.name));
        return [a.id, f] as const;
      }),
    );
    byId.current = features;
    areas.current.clear();
    areas.current.addFeatures([...features.values()]);
  }, [aois]);
  useEffect(() => {
    const f = aoiId ? byId.current.get(aoiId) : undefined;
    if (!f) return;
    f.setStyle(AOI_PICKED);
    fitTo(map.current, f.getGeometry()?.getExtent());
    return () => f.setStyle(aoiOffered(f.get("name") as string));
  }, [aois, aoiId]); // aois: the features are new after each list change

  // The AOI being drawn or imported, editable by its corners. A corner moved on the map is
  // already there: only a sketch from elsewhere (drawn, imported) is rebuilt and fitted.
  const sent = useRef<Polygons | null>(null);
  useEffect(() => {
    if (sketch && sketch === sent.current) return;
    const source = sketched.current;
    source.clear();
    if (!sketch) return;
    source.addFeature(new Feature(toMap(sketch)));
    fitTo(map.current, source.getExtent());
  }, [sketch]);

  // Drawing a new AOI: corners by click, finished by a double click, Escape cancels.
  useEffect(() => {
    const m = map.current;
    if (!m || !drawing) return;
    const d = new Draw({ type: "Polygon", style: AOI_PICKED });
    d.on("drawend", (e) => {
      const g = e.feature.getGeometry();
      if (g instanceof Polygon) calls.current.onSketch(toLonLatPolygons(g));
    });
    const keys = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el?.closest?.("input, textarea, select, [contenteditable='true']")) return;
      if (e.key === "Escape") calls.current.onCancelDraw();
      if (e.key === "Backspace" || (e.key === "z" && (e.ctrlKey || e.metaKey))) d.removeLastPoint();
    };
    m.addInteraction(d);
    draw.current = d;
    window.addEventListener("keydown", keys);
    return () => {
      m.removeInteraction(d);
      draw.current = null;
      window.removeEventListener("keydown", keys);
    };
  }, [drawing]);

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
      {drawing && (
        <div className="draw-bar" role="status">
          <span>{t("area.drawing")}</span>
          <button
            type="button"
            className="btn small"
            onClick={() => draw.current?.removeLastPoint()}
          >
            {t("area.undo")}
          </button>
          <button type="button" className="btn small" onClick={() => props.onCancelDraw()}>
            {t("area.cancel")}
          </button>
        </div>
      )}
      {!wanted.length && <p className="map-hint">{t("map.empty")}</p>}
      {missing.length > 0 && (
        <div className="map-missing" role="status">
          <strong>{t("map.noFootprint", { n: missing.length })}</strong>
          <ul>
            {missing.map(([name, why], i) => (
              <li key={i}>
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
