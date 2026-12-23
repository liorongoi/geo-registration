# 6. The web app: one screen, built into the coordinator

Date: 2026-12-13 · Status: proposed

## Context

Phase 3 adds the web UI. The plan fixed the stack: React and TypeScript, with OpenLayers for
the map. The SRS asks for one consistent design system with light and dark themes, a
map-first screen that holds the map, the images and the jobs at once (NFR-UI-002), WCAG 2.2
AA, text in resource files (NFR-UI-005) and live progress that is pushed, not polled by
reloading (FR-PRG-002). Lior asked (13 Dec) for a simple, modern screen with a clear
workflow where everything important is visible and fits on one screen. Sites may be
air-gapped.

## Decision

- **One screen, three panes**: the new mission on the left as numbered steps (images,
  reference, accuracy, output) all open at once, with what is still missing above the Run
  button; the map in the middle; the queue with live progress and controls on the right.
  Nothing important sits behind a tab or a menu; only the folder browser opens over the
  screen.
- **Build**: Vite, built into `src/georeg/coordinator/static` (not kept in git; the wheel
  carries it) and served by the coordinator under `/app/`. One process serves the API and
  the app, so there is no cross-origin set-up and the API's local-origin rule still holds.
- **No component library yet**: the design system is a small set of CSS tokens
  (`web/src/styles.css`) and native, accessible elements. It keeps the bundle small and the
  licence list short; a library can be added when a screen needs one.
- **Nothing from the internet but the basemap**: the Geist font is bundled (OFL), and every
  page goes out with a Content-Security-Policy that allows only the coordinator's own files,
  plus images from the online basemaps' tile servers (Esri World Imagery, OpenStreetMap),
  which Lior allowed for now (13 Dec). `georeg serve --no-basemap` removes them for an
  air-gapped site; a local WMS/WMTS basemap replaces them later.
- **The satellite basemap as an orthophoto** (Lior, 22 Dec): offered in the Reference step,
  behind a warning that Esri's terms may not allow automatic downloads and that the map can
  be off by 5 m or more. An administrator who accepts it saves it as a map service
  (`georeg.coordinator.basemap_reference`): fetched by the coordinator at zoom 18, or
  up to two levels coarser where that is missing or too large, and no copy kept beyond its
  job. `--no-basemap` and the restricted mode do not offer it.
- **Queued first, downloaded after** (23 Dec): a mission that takes its orthophoto from a map
  service or its heights online is queued at once, and downloads them as its job's first
  stage, on the coordinator (`georeg.coordinator.fetching`). A whole satellite scene takes
  minutes, and a page that waited for it lost its answer to any break in the connection.
  Each submission carries a key, so one sent again after a lost answer is not queued twice.
- **The map** is OpenLayers in Web Mercator for display only; every coordinate the user sees
  is WGS 84 latitude and longitude, to 7 decimals or in DMS (FR-CRS-001).
- **Live progress by server-sent events** (`/jobs/stream`): one task reads the queue once a
  second while any screen listens and pushes the list when it changes, so ten open screens
  cost the queue what one does. SSE passes through NGINX as plain HTTP.
- **Text** lives in `web/src/i18n/en.json`; the layout uses logical CSS properties so a
  right-to-left language needs no new styles.
- **Checks in CI**: Prettier, ESLint (no raw HTML), TypeScript strict, Vitest with Testing
  Library, a licence gate on the shipped packages and `npm audit`.

## Consequences

Building the Python package now needs Node 22 and `npm ci && npm run build` first; a
checkout that has not built the app serves a page saying how. The Windows installer
(Phase 5) bundles the built files, so sites need no Node.
