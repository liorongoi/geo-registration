// The Control points step (optional): the mission's GCP file, how the fit uses it, and
// the way into the point editor.
import { t } from "../i18n";
import { base } from "../mission";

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
        <div className="field inline">
          <span id="points-mode">{t("points.mode")}</span>
          <div className="seg" role="radiogroup" aria-labelledby="points-mode">
            {(["with_auto", "only"] as const).map((m) => (
              <label key={m}>
                <input
                  type="radio"
                  name="points-mode"
                  checked={gcps.mode === m}
                  onChange={() => onMode(m)}
                />
                <span>{t(`points.mode.${m}`)}</span>
              </label>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
