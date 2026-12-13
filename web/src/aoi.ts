// AOIs on the client: reading an imported file, which saved AOIs a mission can use
// (SRS FR-AOI-010, FR-AOI-014), and an AOI's size (FR-AOI-003).
import GeoJSON from "ol/format/GeoJSON";
import KML from "ol/format/KML";
import type Geometry from "ol/geom/Geometry";
import GeometryCollection from "ol/geom/GeometryCollection";
import MultiPolygon from "ol/geom/MultiPolygon";
import Polygon from "ol/geom/Polygon";
import { getArea, getDistance } from "ol/sphere";
import { boundingExtent } from "ol/extent";
import type { Box, Polygons } from "./api";

export type { Box };
export { intersects as overlaps } from "ol/extent";

/** The polygons of a GeoJSON or KML file, in WGS 84; Error naming what is wrong. */
export function readAoiFile(name: string, text: string): Polygons {
  const lower = name.toLowerCase();
  let geometries: (Geometry | null | undefined)[];
  if (lower.endsWith(".kml")) {
    geometries = new KML({ extractStyles: false }).readFeatures(text).map((f) => f.getGeometry());
  } else if (lower.endsWith(".geojson") || lower.endsWith(".json")) {
    const json = JSON.parse(text) as { crs?: { properties?: { name?: string } } };
    const crs = json.crs?.properties?.name;
    if (crs && !/(EPSG::?4326|CRS84)$/.test(crs)) {
      throw new Error(`the file is in ${crs}; only WGS 84 GeoJSON can be read for now`);
    }
    const format = new GeoJSON();
    const g = (json as { type?: string }).type;
    geometries =
      g === "FeatureCollection" || g === "Feature"
        ? format.readFeatures(json).map((f) => f.getGeometry())
        : [format.readGeometry(json)];
  } else {
    throw new Error("give a GeoJSON or KML file (KMZ and Shapefile come later)");
  }
  const polygons: Polygons = [];
  // KML MultiGeometry and GeoJSON GeometryCollection hold their polygons one level down.
  const flat = geometries.flatMap((g) =>
    g instanceof GeometryCollection ? g.getGeometriesArrayRecursive() : [g],
  );
  for (const g of flat) {
    if (g instanceof Polygon) polygons.push(g.getCoordinates() as Polygons[number]);
    else if (g instanceof MultiPolygon) polygons.push(...(g.getCoordinates() as Polygons));
  }
  if (!polygons.length) throw new Error("the file holds no polygon");
  // Two-dimensional, closed rings, as the server keeps them.
  return polygons.map((p) =>
    p.map((ring) => {
      const flat = ring.map(([x, y]) => [x, y] as [number, number]);
      const [first, last] = [flat[0], flat[flat.length - 1]];
      return first && last && (first[0] !== last[0] || first[1] !== last[1])
        ? [...flat, first]
        : flat;
    }),
  );
}

export function boxOf(points: [number, number][]): Box {
  return boundingExtent(points) as Box;
}

/** Area on the ground in square kilometres, and the extent's width and height in km. */
export function size(
  polygons: Polygons,
  box: Box = boxOf(polygons.flat(2) as unknown as [number, number][]),
): { km2: number; widthKm: number; heightKm: number } {
  const km2 = getArea(new MultiPolygon(polygons), { projection: "EPSG:4326" }) / 1e6;
  const [w, s, e, n] = box;
  const mid = (s + n) / 2;
  return {
    km2,
    widthKm: getDistance([w, mid], [e, mid]) / 1000,
    heightKm: getDistance([w, s], [w, n]) / 1000,
  };
}
