// The submission workflow, every step on screen at once: images, reference, accuracy,
// output, and what is still missing before it can run.
import { useRef, useState, type ReactNode } from "react";
import { api, ApiError, workflowApi, type MapService, type Polygons, type SavedAoi } from "../api";
import { t } from "../i18n";
import {
  base,
  emptyWorkflow,
  missing,
  missingWorkflow,
  orthoChosen,
  parent,
  toMission,
  toWorkflow,
  type Draft,
} from "../mission";
import { Seg } from "./Seg";
import { FolderBrowser, WANTS, type Purpose } from "./FolderBrowser";
import { WorkflowStep } from "./WorkflowStep";
import { SatelliteWarning } from "./SatelliteWarning";

const CRS = [
  ["EPSG:4326", "WGS 84 (EPSG:4326)"],
  ["EPSG:3857", "Web Mercator (EPSG:3857)"],
  ["EPSG:326", "WGS 84 / UTM north: EPSG:32601 to 32660"],
  ["EPSG:327", "WGS 84 / UTM south: EPSG:32701 to 32760"],
] as const;

interface Props {
  area: ReactNode; // the Area step's body (AreaStep), which shares the map with the app
  points: ReactNode; // the Control points step's body, which opens the point editor
  services: MapService[]; // map services an orthophoto may come from
  onlineHeights: boolean; // the server fetches heights when no DEM tiles are named
  noFolder: boolean; // no folder is set up for what is fetched
  onSetUp: (() => void) | undefined; // opens the map services, for an administrator
  satellite: boolean; // the satellite basemap can be let as an orthophoto, once warned
  onServices: () => void; // the map services changed
  draft: Draft;
  aoi: { name: string; polygons: Polygons } | undefined; // the picked AOI
  setDraft: (update: (d: Draft) => Draft) => void;
  aois: SavedAoi[]; // the areas a workflow may search
  onSubmitted: () => void;
  onFind?: () => void; // opens image search
}

function Step(props: {
  n: number;
  title: string;
  done: boolean;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="step" aria-labelledby={`step-${props.n}`}>
      <h3 id={`step-${props.n}`}>
        <span className={`num${props.done ? " done" : ""}`} aria-hidden="true">
          {props.done ? "✓" : props.n}
        </span>
        {props.title}
        {props.action && <span className="step-action">{props.action}</span>}
      </h3>
      {props.children}
    </section>
  );
}

function Chosen(props: {
  value: string | undefined;
  onChange: () => void;
  label: string;
  unset?: string;
  extra?: ReactNode;
}) {
  return (
    <div className="chosen">
      {props.value ? (
        <span className="path" title={props.value}>
          {base(props.value)} <small>{parent(props.value).replace(/:$/, "")}</small>
        </span>
      ) : (
        // With a second way to fill it (extra), the two buttons say it all: no "Not set".
        <span className="unset">{props.extra ? "" : (props.unset ?? t("not.set"))}</span>
      )}
      {props.extra}
      <button type="button" className="btn small" onClick={props.onChange} aria-label={props.label}>
        {props.value ? t("change") : props.label}
      </button>
    </div>
  );
}

/** The picker's value for the satellite basemap before it is a saved service. */
const SATELLITE = "satellite";
const FOLDER_KEY = "georeg.folder";

/** The folder last picked from for ``p``, or else for anything: where the browser opens
 *  when the step has no file yet. */
function lastFolder(p: Purpose): string | undefined {
  return (
    localStorage.getItem(`${FOLDER_KEY}.${p}`) ?? localStorage.getItem(FOLDER_KEY) ?? undefined
  );
}

/** A key for one submission. Not randomUUID, which browsers give https pages only. */
const newKey = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");

function keepFolder(p: Purpose, folder: string) {
  localStorage.setItem(`${FOLDER_KEY}.${p}`, folder);
  localStorage.setItem(FOLDER_KEY, folder);
}

export function MissionForm(props: Props) {
  const { area, points, draft: d, aoi, setDraft, onSubmitted, onFind, services } = props;
  const [browsing, setBrowsing] = useState<Purpose | null>(null);
  const [state, setState] = useState<
    | { s: "idle" }
    | { s: "sending" }
    | { s: "sent" }
    | { s: "lost" }
    | { s: "refused"; why: string[] }
  >({ s: "idle" });
  /** The mission last sent whose answer has not come, and its key. */
  const sent = useRef<{ body: string; key: string } | null>(null);
  const [warning, setWarning] = useState(false); // the satellite map's, before its use
  const online = props.onlineHeights && !d.dem.length;
  const needs = missing(d, props.onlineHeights);
  const set = (patch: Partial<Draft>) => {
    setDraft((x) => ({ ...x, ...patch }));
    if (state.s !== "sending") setState({ s: "idle" });
  };

  const takeFrom = (s: MapService) =>
    set({ orthoService: { id: s.id, name: s.name, basemap: s.basemap } });

  const picked = (paths: string[]) => {
    const first = paths[0];
    if (browsing && first) keepFolder(browsing, WANTS[browsing].folder ? first : parent(first));
    if (browsing === "images") set({ images: [...new Set([...d.images, ...paths])] });
    if (browsing === "ortho") set({ ortho: paths[0], orthoService: undefined });
    if (browsing === "dem") set({ dem: [...new Set([...d.dem, ...paths])] });
    if (browsing === "geoid") set({ geoid: paths[0] });
    if (browsing === "output") set({ output: paths[0] });
    if (browsing === "watch" && d.workflow) set({ workflow: { ...d.workflow, folder: paths[0] } });
  };
  const startAt = (p: Purpose): string | undefined => {
    const nearby: Partial<Record<Purpose, string | null | undefined>> = {
      images: d.images[0],
      ortho: d.ortho,
      dem: d.dem[0],
      geoid: d.geoid,
      output: d.output,
      watch: d.workflow?.folder,
    };
    const own = nearby[p];
    if (own) return WANTS[p].folder ? own : parent(own);
    const near = d.images[0];
    return lastFolder(p) ?? (near ? parent(near) : undefined);
  };

  const submit = async () => {
    // The picked AOI no longer in the library: refuse rather than run the whole images.
    if (d.extent === "aoi" && !aoi) {
      setState({ s: "refused", why: [t("need.aoi")] });
      return;
    }
    setState({ s: "sending" });
    if (d.workflow) {
      const searched = props.aois.find((a) => a.id === d.workflow?.aoiId);
      try {
        await workflowApi.add(toWorkflow(d, d.workflow, aoi, searched), d.owner.trim());
      } catch (e) {
        setState(e instanceof ApiError ? { s: "refused", why: e.details } : { s: "lost" });
        return;
      }
      setState({ s: "sent" });
      onSubmitted();
      return;
    }
    const mission = toMission(d, aoi);
    const body = JSON.stringify(mission);
    if (sent.current?.body !== body) sent.current = { body, key: newKey() };
    try {
      await api.submit(mission, sent.current.key);
    } catch (e) {
      setState(e instanceof ApiError ? { s: "refused", why: e.details } : { s: "lost" });
      return;
    }
    sent.current = null; // the same mission run again is a new job
    setState({ s: "sent" });
    onSubmitted();
  };

  return (
    <>
      <div className="body">
        <Seg
          name="runs"
          label={t("runs.label")}
          options={["once", "workflow"] as const}
          value={d.workflow ? "workflow" : "once"}
          text={(v) => t(`runs.${v}`)}
          onChange={(v) => set({ workflow: v === "workflow" ? emptyWorkflow(d.aoiId) : undefined })}
        />
        {d.workflow ? (
          <Step n={1} title={t("step.workflow")} done={!missingWorkflow(d.workflow).length}>
            <WorkflowStep
              draft={d.workflow}
              aois={props.aois}
              onChange={(patch) =>
                setDraft((x) => (x.workflow ? { ...x, workflow: { ...x.workflow, ...patch } } : x))
              }
              onFolder={() => setBrowsing("watch")}
            />
          </Step>
        ) : (
          <Step
            n={1}
            title={d.images.length ? `${t("step.images")} · ${d.images.length}` : t("step.images")}
            done={d.images.length > 0}
            action={
              <>
                {d.images.length > 0 && (
                  <button
                    type="button"
                    className="btn quiet small"
                    onClick={() => set({ images: [] })}
                  >
                    {t("images.clear")}
                  </button>
                )}
                {onFind && (
                  <button type="button" className="btn quiet small" onClick={onFind}>
                    {t("images.find")}
                  </button>
                )}
                <button type="button" className="btn small" onClick={() => setBrowsing("images")}>
                  {t("images.add")}
                </button>
              </>
            }
          >
            {d.images.length ? (
              <ul className="list" aria-label={t("images.count", { n: d.images.length })}>
                {d.images.map((p) => (
                  <li key={p}>
                    <span title={p}>{base(p)}</span>
                    <button
                      type="button"
                      className="btn quiet icon"
                      aria-label={t("remove", { name: base(p) })}
                      onClick={() => set({ images: d.images.filter((x) => x !== p) })}
                    >
                      ×
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="unset" style={{ margin: 0 }}>
                {t("images.none")}
              </p>
            )}
          </Step>
        )}

        <Step
          n={2}
          title={t("step.reference")}
          done={orthoChosen(d) && !needs.includes("need.dem") && !needs.includes("need.ortho.none")}
        >
          <div className="field inline">
            <span>{t("ortho.label")}</span>
            {d.orthoService ? (
              <div className="chosen">
                <span className="path" title={d.orthoService.name}>
                  {d.orthoService.name} <small>{t("ortho.service")}</small>
                </span>
                <button
                  type="button"
                  className="btn small"
                  onClick={() => set({ orthoService: undefined })}
                >
                  {t("change")}
                </button>
              </div>
            ) : d.ortho === null ? (
              <div className="chosen">
                <span className="path">{t("ortho.none")}</span>
                <button
                  type="button"
                  className="btn small"
                  onClick={() => set({ ortho: undefined })}
                >
                  {t("change")}
                </button>
              </div>
            ) : (
              <Chosen
                value={d.ortho}
                label={t("choose")}
                onChange={() => setBrowsing("ortho")}
                extra={
                  d.ortho === undefined && (
                    <button
                      type="button"
                      className="btn quiet small"
                      onClick={() => set({ ortho: null })}
                    >
                      {t("ortho.none.short")}
                    </button>
                  )
                }
              />
            )}
            {d.ortho === null && <p className="note">{t("ortho.none.note")}</p>}
            {!orthoChosen(d) && !warning && (services.length > 0 || props.satellite) && (
              <select
                aria-label={t("ortho.service")}
                value=""
                onChange={(e) => {
                  if (e.target.value === SATELLITE) setWarning(true);
                  const s = services.find((x) => x.id === e.target.value);
                  if (s) takeFrom(s);
                }}
              >
                <option value="">{t("ortho.service.pick")}</option>
                {services.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
                {props.satellite && <option value={SATELLITE}>{t("sat.option")}</option>}
              </select>
            )}
            {!orthoChosen(d) && warning && (
              <SatelliteWarning
                onAccepted={(s) => {
                  setWarning(false);
                  takeFrom(s);
                  props.onServices();
                }}
                onCancel={() => setWarning(false)}
              />
            )}
            {d.orthoService?.basemap && <p className="note">{t("sat.note")}</p>}
            {!orthoChosen(d) && !warning && !services.length && props.onSetUp && (
              <button type="button" className="link" onClick={props.onSetUp}>
                {t("ortho.service.setUp")}
              </button>
            )}
            {d.orthoService &&
              props.noFolder &&
              (props.onSetUp ? (
                <button type="button" className="link" onClick={props.onSetUp}>
                  {t("ortho.service.folder.choose")}
                </button>
              ) : (
                <p className="note">{t("ortho.service.folder")}</p>
              ))}
          </div>
          <div className="field inline">
            <span>{t("dem.label")}</span>
            <div className="chosen">
              {d.dem.length ? (
                <span className="path" title={d.dem.join("\n")}>
                  {t("dem.count", { n: d.dem.length })}{" "}
                  <small>{parent(d.dem[0] ?? "").replace(/:$/, "")}</small>
                </span>
              ) : online ? (
                <span className="path" title={t("heights.glo30")}>
                  {t("dem.online")} <small>{t("dem.online.where")}</small>
                </span>
              ) : (
                <span className="unset">{t("not.set")}</span>
              )}
              {d.dem.length > 0 && (
                <button type="button" className="btn quiet small" onClick={() => set({ dem: [] })}>
                  {t("images.clear")}
                </button>
              )}
              <button type="button" className="btn small" onClick={() => setBrowsing("dem")}>
                {t("dem.pick")}
              </button>
            </div>
            {online && <p className="hint">{t("dem.online.geoid")}</p>}
            {online &&
              props.noFolder &&
              (props.onSetUp ? (
                <button type="button" className="link" onClick={props.onSetUp}>
                  {t("dem.online.folder.choose")}
                </button>
              ) : (
                <p className="note">{t("dem.online.folder")}</p>
              ))}
            {!online && !d.dem.length && props.onSetUp && (
              <button type="button" className="link" onClick={props.onSetUp}>
                {t("dem.online.setUp")}
              </button>
            )}
          </div>
          {!online && (
            <div className="field inline">
              <span>{t("geoid.label")}</span>
              <Chosen
                value={d.geoid}
                unset={t("geoid.optional")}
                label={t("choose")}
                onChange={() => setBrowsing("geoid")}
                extra={
                  d.geoid && (
                    <button
                      type="button"
                      className="btn quiet small"
                      onClick={() => set({ geoid: undefined })}
                    >
                      {t("images.clear")}
                    </button>
                  )
                }
              />
            </div>
          )}
        </Step>

        <Step n={3} title={t("step.points")} done={!!d.gcps}>
          {points}
        </Step>

        <Step n={4} title={t("step.area")} done={d.extent === "image" || !!d.aoiId}>
          {area}
        </Step>

        <Step n={5} title={t("step.accuracy")} done={!needs.includes("need.vendor")}>
          <Seg
            name="target"
            label={t("target.label")}
            options={[3, 5, 10] as const}
            value={d.target}
            text={(m) => `${m} m`}
            onChange={(target) => set({ target })}
          />
          <div className="field inline">
            <label htmlFor="vendor-ce90">{t("vendor.label")}</label>
            <span className="num-input">
              <input
                id="vendor-ce90"
                inputMode="decimal"
                value={d.vendorCe90}
                onChange={(e) => set({ vendorCe90: e.target.value })}
              />
              {t("vendor.unit")}
            </span>
          </div>
          {d.workflow ? (
            <p className="hint">{t("adjust.workflow")}</p>
          ) : (
            <Seg
              name="adjust"
              label={t("adjust.label")}
              options={["auto", "image", "joint"] as const}
              value={d.adjustment}
              text={(a) => t(`adjust.${a}`)}
              onChange={(adjustment) => set({ adjustment })}
            />
          )}
        </Step>

        <Step n={6} title={t("step.output")} done={!!d.output}>
          <div className="field inline">
            <span>{t("output.label")}</span>
            <Chosen
              value={d.output}
              label={t("output.pick")}
              onChange={() => setBrowsing("output")}
            />
          </div>
          <label className="check" htmlFor="export">
            <input
              id="export"
              type="checkbox"
              checked={d.exportCrs !== undefined}
              onChange={(e) => set({ exportCrs: e.target.checked ? "EPSG:" : undefined })}
            />
            {t("export.label")}
          </label>
          {d.exportCrs !== undefined && (
            <label className="field" htmlFor="export-crs" style={{ marginBlock: "8px 0" }}>
              <span>{t("export.crs")}</span>
              <input
                id="export-crs"
                className="text"
                list="crs-list"
                value={d.exportCrs}
                onChange={(e) => set({ exportCrs: e.target.value.toUpperCase() })}
              />
              <datalist id="crs-list">
                {CRS.map(([code, name]) => (
                  <option key={code} value={code}>
                    {name}
                  </option>
                ))}
              </datalist>
            </label>
          )}
        </Step>
      </div>

      <div className="submit">
        {needs.length > 0 && (
          <p className="needs">
            <strong>{t("ready.title")}:</strong>{" "}
            {needs.map((k, i) => (
              <span key={k}>
                {i > 0 && " · "}
                {t(k)}
              </span>
            ))}
          </p>
        )}
        <button
          type="button"
          className="btn primary big"
          disabled={needs.length > 0 || state.s === "sending"}
          onClick={submit}
        >
          {state.s === "sending" ? t("submitting") : t(d.workflow ? "submit.workflow" : "submit")}
        </button>
        <div aria-live="polite">
          {state.s === "sent" && <p className="msg ok">{t("submitted")}</p>}
          {state.s === "lost" && <p className="msg bad">{t("submit.lost")}</p>}
          {state.s === "refused" && (
            <div className="msg bad">
              {t("submit.failed")}
              <ul>
                {state.why.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {browsing && (
        <FolderBrowser
          purpose={browsing}
          start={startAt(browsing)}
          onPick={picked}
          onClose={() => setBrowsing(null)}
        />
      )}
    </>
  );
}
