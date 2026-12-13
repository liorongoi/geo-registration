// The one screen (SRS NFR-UI-002): the mission on the left, the map in the middle, the
// queue with live progress on the right; nothing important behind a menu or a tab.
import { useCallback, useEffect, useState } from "react";
import { aoiApi, type Box, type Polygons, type SavedAoi } from "./api";
import { AreaStep } from "./components/AreaStep";
import { MapView } from "./components/MapView";
import { MissionForm } from "./components/MissionForm";
import { Queue } from "./components/Queue";
import { t } from "./i18n";
import { emptyDraft, type Draft } from "./mission";
import { applyTheme, savedTheme, THEMES, type Theme } from "./theme";
import { useJobs } from "./useJobs";

const OWNER_KEY = "georeg.owner";
const NO_AOIS: SavedAoi[] = [];

export function App() {
  const { jobs, first, feed } = useJobs();
  const [draft, setDraft] = useState<Draft>(() =>
    emptyDraft(localStorage.getItem(OWNER_KEY) ?? ""),
  );
  useEffect(() => localStorage.setItem(OWNER_KEY, draft.owner), [draft.owner]);
  const [aois, setAois] = useState<SavedAoi[]>([]);
  const [sketch, setSketch] = useState<Polygons | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [showAll, setShowAll] = useState(0);
  const [theme, setTheme] = useState<Theme>(savedTheme);
  const [imageBoxes, setImageBoxes] = useState<Box[]>([]);
  const reloadAois = useCallback(() => aoiApi.list().then(setAois, () => setAois(NO_AOIS)), []);
  useEffect(() => {
    void reloadAois();
  }, [reloadAois]);
  const pick = (aoiId: string | undefined) => setDraft((d) => ({ ...d, aoiId }));
  const takeSketch = (s: Polygons | null) => {
    setSketch(s);
    setDrawing(false);
  };
  // Off the AOI extent the map shows no AOI and draws nothing; drawing also stops.
  const aoiMode = draft.extent === "aoi";

  return (
    <div className="app">
      <header className="top">
        <h1>{t("app.title")}</h1>
        <p>{t("app.subtitle")}</p>
        <div className="seg theme" role="radiogroup" aria-label={t("theme.label")}>
          {THEMES.map((v) => (
            <label key={v}>
              <input
                type="radio"
                name="theme"
                checked={theme === v}
                onChange={() => {
                  setTheme(v);
                  applyTheme(v);
                }}
              />
              <span>{t(`theme.${v}`)}</span>
            </label>
          ))}
        </div>
        <div className="owner">
          <label htmlFor="owner">{t("owner.label")}</label>
          <input
            id="owner"
            value={draft.owner}
            autoComplete="name"
            placeholder={t("owner.hint")}
            onChange={(e) => setDraft((d) => ({ ...d, owner: e.target.value }))}
          />
        </div>
      </header>
      <main className="work">
        <section className="pane" aria-labelledby="mission-title">
          <header>
            <h2 id="mission-title">{t("mission.title")}</h2>
          </header>
          <MissionForm
            area={
              <AreaStep
                extent={draft.extent}
                aoiId={draft.aoiId}
                aois={aois}
                imageBoxes={imageBoxes}
                owner={draft.owner}
                sketch={sketch}
                drawing={drawing}
                onExtent={(extent) => {
                  setDraft((d) => ({ ...d, extent }));
                  if (extent !== "aoi") setDrawing(false);
                }}
                onPick={pick}
                onSketch={takeSketch}
                onDraw={setDrawing}
                onShowAll={() => setShowAll((n) => n + 1)}
                onChanged={(id) => {
                  void reloadAois();
                  pick(id);
                }}
              />
            }
            draft={draft}
            setDraft={setDraft}
            onSubmitted={() =>
              setDraft((d) => ({
                ...emptyDraft(d.owner),
                dem: d.dem,
                geoid: d.geoid,
                output: d.output,
                target: d.target,
                vendorCe90: d.vendorCe90,
              }))
            }
          />
        </section>
        <section className="pane map" aria-label={t("map.title")}>
          <MapView
            images={draft.images}
            ortho={draft.ortho}
            aois={aoiMode ? aois : NO_AOIS}
            aoiId={draft.aoiId}
            sketch={aoiMode ? sketch : null}
            drawing={aoiMode && drawing}
            onImageBoxes={setImageBoxes}
            onPickAoi={pick}
            onSketch={takeSketch}
            onCancelDraw={() => setDrawing(false)}
            showAll={showAll}
          />
        </section>
        <section className="pane" aria-label={t("queue.title")}>
          <Queue jobs={jobs} first={first} feed={feed} />
        </section>
      </main>
    </div>
  );
}
