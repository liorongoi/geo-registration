// Where missions get their heights when they name no DEM tiles: from the user's own tiles
// only, or online (Copernicus GLO-30). Part of the map services.
import { useState } from "react";
import { heightApi, why, type HeightSource } from "../api";
import { t } from "../i18n";
import { Seg } from "./Seg";

interface Props {
  heights: HeightSource;
  noFolder: boolean; // no folder is set up for what is fetched
  onChanged: () => void;
}

export function OnlineHeights({ heights, noFolder, onChanged }: Props) {
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);

  const change = async (to: "off" | "glo30") => {
    setBusy(true);
    setResult(null);
    try {
      const { problem } = await heightApi.setSource(to === "off" ? null : to);
      if (problem) setResult({ ok: false, text: t("heights.bad", { why: problem }) });
      else if (to !== "off") setResult({ ok: true, text: t("heights.ok") });
      onChanged();
    } catch (e) {
      setResult({ ok: false, text: why(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <h3>{t("heights.title")}</h3>
      {heights.offered ? (
        <>
          {/* One change at a time: the server saves, then tries the source. */}
          <fieldset className="plain" disabled={busy}>
            <Seg
              name="heights"
              label={t("heights.label")}
              options={["off", "glo30"] as const}
              value={heights.source ?? "off"}
              text={(v) => t(`heights.${v}`)}
              onChange={(v) => void change(v)}
            />
          </fieldset>
          {busy && <p className="hint">{t("heights.busy")}</p>}
          {result && (
            <p className={`msg ${result.ok ? "ok" : "bad"}`} role={result.ok ? "status" : "alert"}>
              {result.text}
            </p>
          )}
          {heights.source && noFolder && <p className="note">{t("heights.folder")}</p>}
          <p className="hint">{t("heights.hint")}</p>
          <p className="hint">{t("heights.credit")}</p>
        </>
      ) : (
        <p className="hint">{t("heights.restricted")}</p>
      )}
    </>
  );
}
