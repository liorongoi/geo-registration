// The mission's workflow step: where its images come from as time goes on, how often to
// look, and whether a result raises an alert.
import { useEffect, useState, type ReactNode } from "react";
import { searchApi, WORKFLOW_MODES, type Catalogue, type SavedAoi } from "../api";
import { t } from "../i18n";
import { EVERY, type WorkflowDraft } from "../mission";
import { Seg } from "./Seg";

interface Props {
  draft: WorkflowDraft;
  aois: SavedAoi[];
  onChange: (patch: Partial<WorkflowDraft>) => void;
  onFolder: () => void; // opens the folder browser
}

function Row({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <div className="field inline">
      <label htmlFor={id}>{label}</label>
      {children}
    </div>
  );
}

export function WorkflowStep({ draft: w, aois, onChange, onFolder }: Props) {
  const [catalogues, setCatalogues] = useState<Catalogue[] | null>(null);
  const archive = w.mode !== "folder";
  useEffect(() => {
    if (!archive) return;
    searchApi.catalogues().then(
      (c) => setCatalogues(c.catalogues),
      () => setCatalogues([]),
    );
  }, [archive]);
  const catalogue = catalogues?.find((c) => c.id === w.connection);
  const text = (key: "name" | "sensors", id: string, placeholder?: string) => (
    <input
      id={id}
      className="text"
      maxLength={key === "name" ? 80 : 500}
      value={w[key]}
      placeholder={placeholder}
      onChange={(e) => onChange({ [key]: e.target.value })}
    />
  );
  const number = (key: "cloud" | "cover" | "maxPast", id: string) => (
    <span className="num-input">
      <input
        id={id}
        inputMode="decimal"
        value={w[key]}
        onChange={(e) => onChange({ [key]: e.target.value })}
      />
    </span>
  );
  const time = (key: "start" | "end", id: string) => (
    <input
      id={id}
      className="text"
      type="datetime-local"
      value={w[key]}
      onChange={(e) => onChange({ [key]: e.target.value })}
    />
  );
  return (
    <>
      <Row id="wf-name" label={t("wf.name")}>
        {text("name", "wf-name")}
      </Row>
      <Row id="wf-mode" label={t("wf.mode")}>
        <select
          id="wf-mode"
          value={w.mode}
          onChange={(e) => onChange({ mode: e.target.value as WorkflowDraft["mode"] })}
        >
          {WORKFLOW_MODES.map((m) => (
            <option key={m} value={m}>
              {t(`wf.mode.${m}`)}
            </option>
          ))}
        </select>
      </Row>
      {!archive && (
        <>
          <div className="field inline">
            <span>{t("wf.folder")}</span>
            <div className="chosen">
              {w.folder ? (
                <span className="path" title={w.folder}>
                  {w.folder}
                </span>
              ) : (
                <span className="unset">{t("not.set")}</span>
              )}
              <button type="button" className="btn small" onClick={onFolder}>
                {t("wf.folder.pick")}
              </button>
            </div>
          </div>
          <label className="check" htmlFor="wf-existing">
            <input
              id="wf-existing"
              type="checkbox"
              checked={w.existing}
              onChange={(e) => onChange({ existing: e.target.checked })}
            />
            {t("wf.existing")}
          </label>
        </>
      )}
      {archive && (
        <>
          <Row id="wf-catalogue" label={t("wf.catalogue")}>
            <select
              id="wf-catalogue"
              value={w.connection}
              onChange={(e) => onChange({ connection: e.target.value })}
            >
              <option value="">{t("wf.catalogue.pick")}</option>
              {catalogues?.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
            {catalogues?.length === 0 && <p className="hint">{t("wf.catalogue.none")}</p>}
            {catalogue && !catalogue.terms_acknowledged && (
              <p className="note">{t("wf.catalogue.terms")}</p>
            )}
            {catalogue && !catalogue.held && <p className="note">{t("wf.catalogue.list")}</p>}
          </Row>
          <Row id="wf-area" label={t("wf.area")}>
            <select
              id="wf-area"
              value={w.aoiId}
              onChange={(e) => onChange({ aoiId: e.target.value })}
            >
              <option value="">{t("wf.area.pick")}</option>
              {aois.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
            {!aois.length && <p className="hint">{t("wf.area.none")}</p>}
          </Row>
          {w.mode !== "online" && (
            <Row id="wf-start" label={t("wf.start")}>
              {time("start", "wf-start")}
            </Row>
          )}
          <Row id="wf-end" label={t("wf.end")}>
            {time("end", "wf-end")}
            <p className="hint">{t(w.mode === "historic" ? "wf.local" : "wf.end.open")}</p>
          </Row>
          <Seg
            name="wf-data"
            label={t("wf.data")}
            options={["any", "eo", "sar"] as const}
            value={w.data}
            text={(v) => t(`wf.data.${v}`)}
            onChange={(data) => onChange({ data })}
          />
          {w.data !== "eo" && <p className="hint">{t("wf.data.note")}</p>}
          <Row id="wf-cloud" label={t("wf.cloud")}>
            {number("cloud", "wf-cloud")}
          </Row>
          <Row id="wf-cover" label={t("wf.cover")}>
            {number("cover", "wf-cover")}
            <p className="hint">{t("wf.cover.hint")}</p>
          </Row>
          <Row id="wf-sensors" label={t("wf.sensors")}>
            {text("sensors", "wf-sensors", "worldview-3, pleiades-neo")}
          </Row>
          {w.mode !== "online" && (
            <Row id="wf-past" label={t("wf.maxPast")}>
              {number("maxPast", "wf-past")}
            </Row>
          )}
        </>
      )}
      <Row id="wf-every" label={t("wf.every")}>
        <span className="num-input">
          <input
            id="wf-every"
            inputMode="decimal"
            value={w.every}
            onChange={(e) => onChange({ every: e.target.value })}
          />
          <select
            aria-label={t("wf.every")}
            value={w.unit}
            onChange={(e) => onChange({ unit: e.target.value as WorkflowDraft["unit"] })}
          >
            {(Object.keys(EVERY) as WorkflowDraft["unit"][]).map((u) => (
              <option key={u} value={u}>
                {t(`wf.every.${u}`)}
              </option>
            ))}
          </select>
        </span>
      </Row>
      <label className="check" htmlFor="wf-alert">
        <input
          id="wf-alert"
          type="checkbox"
          checked={w.alert}
          onChange={(e) => onChange({ alert: e.target.checked })}
        />
        {t("wf.alert")}
      </label>
    </>
  );
}
