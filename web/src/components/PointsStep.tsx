// The Control points step (optional): the mission's GCP file, how the fit uses it, and
// the way into the point editor.
import { t } from "../i18n";
import { base } from "../mission";
import { Seg } from "./Seg";

interface Props {
  gcps: { path: string; mode: "with_auto" | "only" } | undefined;
  count: number; // points in the editor
  onMode: (mode: "with_auto" | "only") => void;
  onOpen: () => void;
  onRemove: () => void;
}

export function PointsStep({ gcps, count, onMode, onOpen, onRemove }: Props) {
  return (
    <>
      <div className="field inline">
        <span>{t("step.points")}</span>
        <div className="chosen">
          {gcps ? (
            <span className="path" title={gcps.path}>
              {count ? t("points.file", { file: base(gcps.path), n: count }) : base(gcps.path)}
            </span>
          ) : (
            <span className="unset">{t("points.optional")}</span>
          )}
          {gcps && (
            <button
              type="button"
              className="tool danger"
              aria-label={t("points.remove")}
              title={t("points.remove")}
              onClick={onRemove}
            >
              ×
            </button>
          )}
          <button type="button" className="btn small" onClick={onOpen}>
            {t("points.open")}
          </button>
        </div>
      </div>
      {gcps && (
        <Seg
          name="points-mode"
          label={t("points.mode")}
          options={["with_auto", "only"] as const}
          value={gcps.mode}
          text={(m) => t(`points.mode.${m}`)}
          onChange={onMode}
        />
      )}
    </>
  );
}
