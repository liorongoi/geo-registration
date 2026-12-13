// The submission workflow, every step on screen at once: images, reference, accuracy,
// output, and what is still missing before it can run.
import { useState, type ReactNode } from "react";
import { api, ApiError } from "../api";
import { t } from "../i18n";
import { base, missing, parent, toMission, type Draft } from "../mission";
import { FolderBrowser, type Purpose } from "./FolderBrowser";

const CRS = [
  ["EPSG:4326", "WGS 84 (EPSG:4326)"],
  ["EPSG:3857", "Web Mercator (EPSG:3857)"],
  ["EPSG:326", "WGS 84 / UTM north: EPSG:32601 to 32660"],
  ["EPSG:327", "WGS 84 / UTM south: EPSG:32701 to 32760"],
] as const;

interface Props {
  area: ReactNode; // the Area step's body (AreaStep), which shares the map with the app
  points: ReactNode; // the Control points step's body, which opens the point editor
  draft: Draft;
  setDraft: (update: (d: Draft) => Draft) => void;
  onSubmitted: (jobId: string) => void;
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

/** A row of radio buttons drawn as one segmented control. */
function Seg<T extends string | number>(props: {
  name: string;
  label: string;
  options: readonly T[];
  value: T;
  text: (v: T) => string;
  onChange: (v: T) => void;
}) {
  return (
    <div className="field inline">
      <span id={`${props.name}-label`}>{props.label}</span>
      <div className="seg" role="radiogroup" aria-labelledby={`${props.name}-label`}>
        {props.options.map((v) => (
          <label key={v}>
            <input
              type="radio"
              name={props.name}
              id={`${props.name}-${v}`}
              checked={props.value === v}
              onChange={() => props.onChange(v)}
            />
            <span>{props.text(v)}</span>
          </label>
        ))}
      </div>
    </div>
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

export function MissionForm({ area, points, draft: d, setDraft, onSubmitted }: Props) {
  const [browsing, setBrowsing] = useState<Purpose | null>(null);
  const [state, setState] = useState<
    { s: "idle" } | { s: "sending" } | { s: "sent" } | { s: "refused"; why: string[] }
  >({ s: "idle" });
  const needs = missing(d);
  const set = (patch: Partial<Draft>) => {
    setDraft((x) => ({ ...x, ...patch }));
    if (state.s !== "sending") setState({ s: "idle" });
  };

  const picked = (paths: string[]) => {
    if (browsing === "images") set({ images: [...new Set([...d.images, ...paths])] });
    if (browsing === "ortho") set({ ortho: paths[0] });
    if (browsing === "dem") set({ dem: [...new Set([...d.dem, ...paths])] });
    if (browsing === "geoid") set({ geoid: paths[0] });
    if (browsing === "output") set({ output: paths[0] });
  };
  const startAt = (p: Purpose): string | undefined => {
    const nearby: Partial<Record<Purpose, string | null | undefined>> = {
      images: d.images[0],
      ortho: d.ortho,
      dem: d.dem[0],
      geoid: d.geoid,
      output: d.output,
    };
    const near = nearby[p] ?? d.images[0];
    return near ? (p === "output" && near === d.output ? near : parent(near)) : undefined;
  };

  const submit = async () => {
    setState({ s: "sending" });
    try {
      const { job_id } = await api.submit(toMission(d));
      setState({ s: "sent" });
      onSubmitted(job_id);
    } catch (e) {
      setState({ s: "refused", why: e instanceof ApiError ? e.details : [String(e)] });
    }
  };

  return (
    <>
      <div className="body">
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

        <Step
          n={2}
          title={t("step.reference")}
          done={d.ortho !== undefined && d.dem.length > 0 && !needs.includes("need.ortho.none")}
        >
          <div className="field inline">
            <span>{t("ortho.label")}</span>
            {d.ortho === null ? (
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
          </div>
          <div className="field inline">
            <span>{t("dem.label")}</span>
            <div className="chosen">
              {d.dem.length ? (
                <span className="path" title={d.dem.join("\n")}>
                  {t("dem.count", { n: d.dem.length })}{" "}
                  <small>{parent(d.dem[0] ?? "").replace(/:$/, "")}</small>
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
          </div>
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
                placeholder="5"
                onChange={(e) => set({ vendorCe90: e.target.value })}
              />
              {t("vendor.unit")}
            </span>
          </div>
          <Seg
            name="adjust"
            label={t("adjust.label")}
            options={["auto", "image", "joint"] as const}
            value={d.adjustment}
            text={(a) => t(`adjust.${a}`)}
            onChange={(adjustment) => set({ adjustment })}
          />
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
          {state.s === "sending" ? t("submitting") : t("submit")}
        </button>
        <div aria-live="polite">
          {state.s === "sent" && <p className="msg ok">{t("submitted")}</p>}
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
