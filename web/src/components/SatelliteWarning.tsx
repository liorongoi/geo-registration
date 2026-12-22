// What to know before the map's satellite basemap is a mission's orthophoto: shown until an
// administrator accepts it, once for the site.
import { useState } from "react";
import { ApiError, serviceApi, type MapService } from "../api";
import { t } from "../i18n";

export function SatelliteWarning(props: {
  onAccepted: (s: MapService) => void;
  onCancel: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const accept = async () => {
    setBusy(true);
    setError("");
    try {
      props.onAccepted(await serviceApi.useBasemap());
    } catch (e) {
      setError(e instanceof ApiError ? e.details.join("; ") : String(e));
      setBusy(false);
    }
  };
  return (
    <div className="caution" role="group" aria-labelledby="sat-title">
      <strong id="sat-title">{t("sat.title")}</strong>
      <p>{t("sat.terms")}</p>
      <p>{t("sat.accuracy")}</p>
      {error && (
        <p className="msg bad" role="alert">
          {error}
        </p>
      )}
      <div className="caution-actions">
        <button type="button" className="btn small" disabled={busy} onClick={() => void accept()}>
          {t("sat.accept")}
        </button>
        <button type="button" className="btn quiet small" onClick={props.onCancel}>
          {t("browser.cancel")}
        </button>
      </div>
    </div>
  );
}
