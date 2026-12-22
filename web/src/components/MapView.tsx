// The map (SRS NFR-UI-002, FR-CRS-001): a basemap the user can switch or turn off, the
// outlines of the picked images and the orthophoto, and the ground point under the cursor.
import "ol/ol.css";
import Feature, { type FeatureLike } from "ol/Feature";
import OlMap from "ol/Map";
import View from "ol/View";
import { defaults as defaultControls, ScaleLine } from "ol/control";
import { containsExtent } from "ol/extent";
import Point from "ol/geom/Point";
import Polygon from "ol/geom/Polygon";
import TileLayer from "ol/layer/Tile";
import VectorLayer from "ol/layer/Vector";
import { fromLonLat, toLonLat } from "ol/proj";
import VectorSource from "ol/source/Vector";
import XYZ from "ol/source/XYZ";
import { Circle as CircleStyle, Fill, Stroke, Style, Text } from "ol/style";
import Draw from "ol/interaction/Draw";
import Modify from "ol/interaction/Modify";
import MultiPolygon from "ol/geom/MultiPolygon";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  mapApi,
  serviceTiles,
  type Basemap,
  type FoundImage,
  type Footprint,
  type MapService,
  type Polygons,
  type SavedAoi,
} from "../api";
import { boxOf, type Box } from "../aoi";
import { degrees, DMS_KEY, savedDms } from "../format";
import { t } from "../i18n";
import { base } from "../mission";

const BASEMAP_KEY = "georeg.basemap";
// Half the world's width in Web Mercator metres.
const WORLD = 20037508.342789244;

// Fixed colours with a dark halo: they read on satellite imagery and on a street map alike,
// in either theme.
const HALO = new Stroke({ color: "rgba(0, 0, 0, 0.55)", width: 4 });

function imageStyle(name: string): Style[] {
  return [
    new Style({ stroke: HALO }),
    new Style({
      stroke: new Stroke({ color: "#38bdf8", width: 2 }),
      fill: new Fill({ color: "rgba(56, 189, 248, 0.12)" }),
      text: new Text({
        text: name,
        font: "600 12px 'Geist Variable', system-ui, sans-serif",
        fill: new Fill({ color: "#ffffff" }),
        stroke: new Stroke({ color: "rgba(0, 0, 0, 0.7)", width: 3 }),
        overflow: true,
      }),
    }),
  ];
}

const ORTHO_STYLE = [
  new Style({ stroke: HALO }),
  new Style({ stroke: new Stroke({ color: "#facc15", width: 2, lineDash: [8, 6] }) }),
];

const AOI_PICKED = [
  new Style({ stroke: HALO }),
  new Style({
    stroke: new Stroke({ color: "#ff4f00", width: 2.5 }),
    fill: new Fill({ color: "rgba(255, 79, 0, 0.16)" }),
  }),
];

// A saved AOI on the map: dashed orange and named; under the pointer, solid; picked, filled.
const AOI_LABEL = { fill: new Fill({ color: "#ffffff" }), stroke: HALO };
const aoiStyles = new Map<string, Style[]>();
function aoiStyle(f: FeatureLike): Style[] {
  if (f.get("picked")) return AOI_PICKED;
  const hover = !!f.get("hover");
  const key = `${hover ? 1 : 0}${f.get("name") as string}`;
  let style = aoiStyles.get(key);
  if (!style) {
    style = [
      new Style({ stroke: HALO }),
      new Style({
        stroke: new Stroke({
          color: "#ff4f00",
          width: hover ? 2.5 : 1.75,
          lineDash: hover ? undefined : [6, 5],
        }),
        fill: new Fill({ color: hover ? "rgba(255, 79, 0, 0.18)" : "rgba(255, 79, 0, 0.05)" }),
        text: new Text({
          text: f.get("name") as string,
          font: "600 12px 'Geist Variable', system-ui, sans-serif",
          overflow: true, // named even when small on the screen
          offsetY: -14,
          ...AOI_LABEL,
        }),
      }),
    ];
    aoiStyles.set(key, style);
  }
  return style;
}

// A control point on the map: a ring, orange when picked in the editor's table. Two
// shared styles; the label is set as each point is drawn (OpenLayers draws it at once).
const pin = (on: boolean) =>
  new Style({
    image: new CircleStyle({
      radius: on ? 7 : 5,
      fill: new Fill({ color: on ? "#ff4f00" : "#ffffff" }),
      stroke: new Stroke({ color: "#0e0f11", width: 2 }),
    }),
    text: new Text({
      font: "600 12px 'Geist Variable', system-ui, sans-serif",
      offsetY: -15,
      ...AOI_LABEL,
    }),
  });
const PINS = [pin(false), pin(true)] as const;
function pinStyle(f: FeatureLike): Style {
  const s = PINS[f.get("on") ? 1 : 0];
  s.getText()?.setText(f.get("name") as string);
  return s;
}

const toMap = (polygons: Polygons) =>
  new MultiPolygon(polygons.map((p) => p.map((r) => r.map((c) => fromLonLat(c)))));

/** Moves the view to show ``extent``, with room around it. */
export function fitTo(m: OlMap | null, extent: number[] | null | undefined, maxZoom = 17) {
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
  showAll: number; // each change moves the view to every saved AOI
  marks: { key: string; lon: number; lat: number; label: string; on: boolean }[]; // GCPs
  onSpot: ((lon: number, lat: number) => void) | undefined; // a click, for the point editor
  found?: FoundImage[]; // images an image search found: their footprints
  foundOn?: string | undefined; // the one pointed at in the list
  services: MapService[]; // the site's map services, offered as basemaps
  onView?: (box: Box) => void; // what the map shows, after each move
}

const foundStyle = (width: number, alpha: number) => [
  new Style({ stroke: HALO }),
  new Style({
    stroke: new Stroke({ color: "#4ade80", width }),
    fill: new Fill({ color: `rgba(74, 222, 128, ${alpha})` }),
  }),
];
const FOUND_STYLE = foundStyle(1.75, 0.06);
const FOUND_ON = foundStyle(3, 0.22);

/** A found image's GeoJSON footprint on the map, if it is a polygon. */
function footprintOf(f: FoundImage): MultiPolygon | null {
  const g = f.footprint;
  if (g?.type === "Polygon") return toMap([g.coordinates as Polygons[number]]);
  if (g?.type === "MultiPolygon") return toMap(g.coordinates as Polygons);
  return null;
}

export function MapView(props: Props) {
  const { images, ortho, aois, aoiId, sketch, drawing, showAll, marks } = props;
  const pins = useRef(new VectorSource());
  const founds = useRef(new VectorSource());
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
  const [online, setOnline] = useState<Basemap[]>([]);
  const [chosen, setChosen] = useState(() => localStorage.getItem(BASEMAP_KEY));
  const [dms, setDms] = useState(savedDms);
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
        new VectorLayer({
          source: founds.current,
          zIndex: 1,
          style: (f) => (f.get("on") ? FOUND_ON : FOUND_STYLE),
        }),
        new VectorLayer({ source: outlines.current, zIndex: 1, declutter: true }),
        new VectorLayer({ source: areas.current, zIndex: 2, style: aoiStyle }),
        new VectorLayer({ source: sketched.current, zIndex: 3, style: AOI_PICKED }),
        new VectorLayer({ source: pins.current, zIndex: 4, style: pinStyle }),
      ],
      view: new View({ center: fromLonLat([35, 31.5]), zoom: 6, maxZoom: 21 }),
      controls: defaultControls({ attributionOptions: { collapsible: false } }).extend([
        new ScaleLine(),
      ]),
    });
    let hovered: FeatureLike | undefined;
    m.on("pointermove", (e) => {
      const [lon, lat] = toLonLat(e.coordinate);
      setCursor([lon ?? 0, lat ?? 0]);
      // A saved AOI under the pointer lights up and takes a click (FR-AOI-014).
      const over = draw.current
        ? undefined
        : m.forEachFeatureAtPixel(e.pixel, (f) => (f.get("aoi") ? f : undefined), {
            layerFilter: (l) => l.getSource() === areas.current,
          });
      if (over !== hovered) {
        if (hovered instanceof Feature) hovered.set("hover", false);
        if (over instanceof Feature) over.set("hover", true);
        hovered = over;
        m.getTargetElement()?.style.setProperty("cursor", over ? "pointer" : "");
      }
    });
    m.getViewport()?.addEventListener("pointerleave", () => setCursor(null));
    m.on("singleclick", (e) => {
      if (draw.current) return; // a click while drawing adds a corner, it picks nothing
      const spot = calls.current.onSpot;
      if (spot) {
        const [lon, lat] = toLonLat(e.coordinate);
        return spot(lon ?? 0, lat ?? 0); // the point editor's views go there
      }
      m.forEachFeatureAtPixel(e.pixel, (f) => {
        const id = f.get("aoi") as string | undefined;
        if (id) calls.current.onPickAoi(id);
        return !!id;
      });
    });
    m.on("moveend", () => {
      // The view within the one world (zoomed out or panned past the antimeridian, the map
      // shows more): west below east, as a STAC search takes it.
      const [x0, y0, x1, y1] = m.getView().calculateExtent(m.getSize());
      const x = (v: number | undefined) => Math.max(-WORLD, Math.min(WORLD, v ?? 0));
      const [w, s] = toLonLat([x(x0), x(y0)]);
      const [e, n] = toLonLat([x(x1), x(y1)]);
      calls.current.onView?.([w ?? -180, s ?? -85, e ?? 180, n ?? 85]);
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
      (c) => setOnline(c.basemaps),
      () => setOnline([]),
    );
  }, []);

  const basemaps = useMemo(
    () => [
      ...online,
      // The satellite basemap let as an orthophoto is among the online ones already.
      ...props.services
        .filter((s) => !s.basemap || !online.length)
        .map((s) => ({
          id: `service:${s.id}`,
          name: s.name,
          url: serviceTiles(s),
          attribution: s.name.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`), // read as HTML
          max_zoom: 22,
        })),
    ],
    [online, props.services],
  );
  const active = basemaps.find((b) => b.id === (chosen ?? basemaps[0]?.id));
  const { url, attribution, max_zoom: maxZoom } = active ?? {};
  useEffect(() => {
    // By its values: the list read again must not fetch the same map's tiles again.
    tiles.current.setSource(
      url ? new XYZ({ url, attributions: attribution, maxZoom, crossOrigin: null }) : null,
    );
  }, [url, attribution, maxZoom]);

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
    f.set("picked", true);
    fitTo(map.current, f.getGeometry()?.getExtent());
    return () => f.set("picked", false);
  }, [aois, aoiId]); // aois: the features are new after each list change

  // The control points, while the point editor is open.
  useEffect(() => {
    pins.current.clear();
    pins.current.addFeatures(
      marks.map((m) => {
        const f = new Feature(new Point(fromLonLat([m.lon, m.lat])));
        f.setProperties({ name: m.label, on: m.on });
        return f;
      }),
    );
  }, [marks]);

  useEffect(() => {
    if (showAll) fitTo(map.current, areas.current.getExtent(), 15);
  }, [showAll]);

  // An image search's footprints, the one pointed at in its list lit up.
  const found = props.found;
  useEffect(() => {
    const features: Feature[] = [];
    for (const f of found ?? []) {
      const g = footprintOf(f);
      if (!g) continue;
      const feature = new Feature(g);
      feature.setId(f.id);
      features.push(feature);
    }
    founds.current.clear();
    founds.current.addFeatures(features);
    // Moved to them only when some are out of sight: the view, searched again, stays put.
    const m = map.current;
    const seen = m?.getView().calculateExtent(m.getSize());
    const all = founds.current.getExtent();
    if (features.length && all && !(seen && containsExtent(seen, all))) fitTo(m, all, 15);
  }, [found]);
  const foundOn = props.foundOn;
  useEffect(() => {
    const f = foundOn ? founds.current.getFeatureById(foundOn) : null;
    f?.set("on", true);
    return () => f?.set("on", false);
  }, [found, foundOn]);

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
      {!wanted.length && !found?.length && <p className="map-hint">{t("map.empty")}</p>}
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
