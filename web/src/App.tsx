// The one screen (SRS NFR-UI-002): the mission on the left, the map in the middle, the
// queue with live progress on the right; nothing important behind a menu or a tab.
import { useCallback, useEffect, useState } from "react";
import { aoiApi, type SavedAoi } from "./api";
import type { Box } from "./aoi";
import { AreaStep, type Sketch } from "./components/AreaStep";
import { MapView } from "./components/MapView";
import { MissionForm } from "./components/MissionForm";
import { Queue } from "./components/Queue";
import { t } from "./i18n";
import { emptyDraft, type Draft } from "./mission";
import { useJobs } from "./useJobs";

const OWNER_KEY = "georeg.owner";

export function App() {
  const { jobs, first, feed } = useJobs();
  const [draft, setDraft] = useState<Draft>(() =>
    emptyDraft(localStorage.getItem(OWNER_KEY) ?? ""),
  );
  useEffect(() => localStorage.setItem(OWNER_KEY, draft.owner), [draft.owner]);
  const [aois, setAois] = useState<SavedAoi[]>([]);
  const [sketch, setSketch] = useState<Sketch | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [imageBoxes, setImageBoxes] = useState<Box[]>([]);
  const reloadAois = useCallback(
    () =>
      aoiApi.list().then(
        (a) => setAois(a),
        () => setAois([]),
      ),
    [],
  );
  useEffect(() => {
    void reloadAois();
  }, [reloadAois]);
  const pick = (aoiId: string | undefined) => setDraft((d) => ({ ...d, aoiId }));

  return (
    <div className="app">
      <header className="top">
        <h1>{t("app.title")}</h1>
        <p>{t("app.subtitle")}</p>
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
                onSketch={(s) => {
                  setSketch(s);
                  setDrawing(false);
                }}
                onDraw={setDrawing}
                onSaved={(id) => {
                  void reloadAois();
                  if (id) pick(id);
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
            aois={draft.extent === "aoi" ? aois : []}
            aoiId={draft.aoiId}
            sketch={draft.extent === "aoi" ? (sketch?.polygons ?? null) : null}
            drawing={draft.extent === "aoi" && drawing}
            onImageBoxes={setImageBoxes}
            onPickAoi={pick}
            onSketch={(polygons) => {
              setSketch({ polygons, sourceCrs: "EPSG:4326" });
              setDrawing(false);
            }}
            onCancelDraw={() => setDrawing(false)}
          />
        </section>
        <section className="pane" aria-label={t("queue.title")}>
          <Queue jobs={jobs} first={first} feed={feed} />
        </section>
      </main>
    </div>
  );
}
