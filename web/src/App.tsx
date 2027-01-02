// The one screen (SRS NFR-UI-002): the mission on the left, the map in the middle, the
// queue with live progress on the right; nothing important behind a menu or a tab.
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  aoiApi,
  mapApi,
  heightApi,
  serviceApi,
  type Basemap,
  type Box,
  type FoundImage,
  type HeightSource,
  type MapService,
  type Me,
  type Polygons,
  type ReferenceFolder,
  type SavedAoi,
} from "./api";
import { ImageSearch } from "./components/ImageSearch";
import { AreaStep } from "./components/AreaStep";
import { MapServices } from "./components/MapServices";
import { MapView } from "./components/MapView";
import { MissionForm } from "./components/MissionForm";
import { PointEditor, type Spot } from "./components/PointEditor";
import { PointsStep } from "./components/PointsStep";
import type { EditPoint } from "./points";
import { Queue } from "./components/Queue";
import { Questions } from "./components/Questions";
import { ReviewView } from "./components/ReviewView";
import { t } from "./i18n";
import { emptyDraft, type Draft } from "./mission";
import { applyTheme, savedTheme, THEMES, type Theme } from "./theme";
import { ChangePassword, Users } from "./components/Users";
import { useJobs } from "./useJobs";
import { useWorkflows } from "./useWorkflows";
import { WorkflowAlert, WorkflowResults, Workflows } from "./components/Workflows";

const OWNER_KEY = "georeg.owner";
const NO_AOIS: SavedAoi[] = [];
// The connections that give an orthophoto; the others are image catalogues.
const ORTHO_KINDS = ["wms", "wmts", "xyz", "arcgis"];
const NO_FOUND: FoundImage[] = [];

interface Props {
  user?: Me["user"]; // signed in; null when the server asks for no sign-in
  accounts?: boolean; // the users are georeg's own accounts
  onSignOut?: () => void;
}

export function App({ user = null, accounts = false, onSignOut }: Props) {
  const { jobs, first, feed } = useJobs();
  const { workflows, reload: reloadWorkflows } = useWorkflows();
  const [results, setResults] = useState(""); // the workflow whose results are open
  const shownResults = workflows.find((w) => w.id === results);
  // Signed in, the jobs are the user's; without sign-in, the name typed here.
  const [draft, setDraft] = useState<Draft>(() =>
    emptyDraft(user?.name ?? localStorage.getItem(OWNER_KEY) ?? ""),
  );
  const me = user ? user.name : draft.owner.trim();
  useEffect(() => {
    if (!user) localStorage.setItem(OWNER_KEY, draft.owner);
  }, [user, draft.owner]);
  const [aois, setAois] = useState<SavedAoi[]>([]);
  const [sketch, setSketch] = useState<Polygons | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [showAll, setShowAll] = useState(0);
  const [theme, setTheme] = useState<Theme>(savedTheme);
  const [editing, setEditing] = useState(false); // the point editor is open
  const [points, setPoints] = useState<EditPoint[]>([]);
  const [selected, setSelected] = useState<string | undefined>(undefined);
  const [spot, setSpot] = useState<Spot | null>(null);
  const [reviewing, setReviewing] = useState<{ jobId: string; unit: string } | null>(null);
  const openReview = useCallback(
    (jobId: string, unit: string) => setReviewing({ jobId, unit }),
    [],
  );
  const marks = useMemo(
    () =>
      editing
        ? points
            .filter((p) => p.onGround)
            .map((p) => ({
              key: p.key,
              lon: p.lon,
              lat: p.lat,
              label: p.id,
              on: p.key === selected,
            }))
        : [],
    [editing, points, selected],
  );
  const [imageBoxes, setImageBoxes] = useState<Box[]>([]);
  // Image search (FR-SRC-001): open in the map's pane, its footprints on the map.
  const [searching, setSearching] = useState(false);
  const [view, setView] = useState<Box | null>(null);
  const [found, setFound] = useState<FoundImage[]>([]);
  const [foundOn, setFoundOn] = useState<string | undefined>(undefined);
  const openResults = useCallback((id: string) => {
    setSearching(false);
    setEditing(false);
    setReviewing(null);
    setResults(id);
  }, []);
  const reloadAois = useCallback(() => aoiApi.list().then(setAois, () => setAois(NO_AOIS)), []);
  useEffect(() => {
    void reloadAois();
  }, [reloadAois]);
  // The site's map services: set up by an administrator, or anyone without sign-in.
  const admin = user === null || user.admin;
  const [services, setServices] = useState<MapService[]>([]);
  const [folder, setFolder] = useState<ReferenceFolder | null>(null);
  const [online, setOnline] = useState<Basemap[]>([]); // the map's online basemaps
  useEffect(() => {
    mapApi.config().then(
      (c) => setOnline(c.basemaps),
      () => undefined,
    );
  }, []);
  const [heights, setHeights] = useState<HeightSource | null>(null);
  const [settingUp, setSettingUp] = useState(false);
  const [people, setPeople] = useState<"" | "users" | "password">(""); // the dialog open
  const reloadServices = useCallback(() => {
    const usable = (s: MapService) => s.terms_acknowledged && ORTHO_KINDS.includes(s.kind);
    serviceApi.list().then(
      (all) => setServices(all.filter(usable)),
      () => undefined,
    );
    serviceApi.folder().then(setFolder, () => undefined);
    heightApi.source().then(setHeights, () => undefined);
  }, []);
  useEffect(reloadServices, [reloadServices]);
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
        {admin && (
          <button type="button" className="btn small services" onClick={() => setSettingUp(true)}>
            {t("svc.title")}
          </button>
        )}
        {accounts && user?.admin && (
          <button type="button" className="btn small" onClick={() => setPeople("users")}>
            {t("users.title")}
          </button>
        )}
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
        {user ? (
          <div className="owner">
            <span title={user.name}>{user.display}</span>
            {user.admin && <span className="role">{t("signin.admin")}</span>}
            {accounts && (
              <button type="button" className="btn small" onClick={() => setPeople("password")}>
                {t("password.change")}
              </button>
            )}
            <button type="button" className="btn small" onClick={onSignOut}>
              {t("signin.out")}
            </button>
          </div>
        ) : (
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
        )}
      </header>
      <main className="work">
        <section className="pane" aria-labelledby="mission-title">
          <header>
            <h2 id="mission-title">{t("mission.title")}</h2>
          </header>
          <MissionForm
            aoi={aois.find((a) => a.id === draft.aoiId)}
            area={
              <AreaStep
                extent={draft.extent}
                scope={draft.aoiScope}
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
                onScope={(aoiScope) => setDraft((d) => ({ ...d, aoiScope }))}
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
            points={
              <PointsStep
                gcps={draft.gcps}
                count={points.length}
                onMode={(mode) =>
                  setDraft((d) => (d.gcps ? { ...d, gcps: { ...d.gcps, mode } } : d))
                }
                onOpen={() => setEditing(true)}
                onRemove={() => {
                  setDraft((d) => ({ ...d, gcps: undefined }));
                  setPoints([]);
                }}
              />
            }
            services={services}
            onlineHeights={!!heights?.source}
            noFolder={folder !== null && !folder.folder}
            onSetUp={admin ? () => setSettingUp(true) : undefined}
            satellite={admin && online.some((b) => b.reference) && !services.some((s) => s.basemap)}
            onServices={reloadServices}
            draft={draft}
            setDraft={setDraft}
            aois={aois}
            onFind={() => {
              setEditing(false);
              setResults("");
              setSearching(true);
            }}
            onSubmitted={() => {
              reloadWorkflows();
              setPoints([]); // the draft's GCP file goes with the mission sent
              setSelected(undefined);
              setDraft((d) => ({
                ...emptyDraft(d.owner),
                dem: d.dem,
                geoid: d.geoid,
                output: d.output,
                target: d.target,
                vendorCe90: d.vendorCe90,
              }));
            }}
          />
        </section>
        <section
          className={`pane map${editing || searching || shownResults ? " editing" : ""}`}
          aria-label={t("map.title")}
        >
          <MapView
            images={draft.images}
            ortho={draft.ortho}
            online={online}
            services={services}
            aois={aoiMode ? aois : NO_AOIS}
            aoiId={draft.aoiId}
            sketch={aoiMode ? sketch : null}
            drawing={aoiMode && drawing}
            onImageBoxes={setImageBoxes}
            onPickAoi={pick}
            onSketch={takeSketch}
            onCancelDraw={() => setDrawing(false)}
            showAll={showAll}
            marks={marks}
            found={found}
            foundOn={foundOn}
            onView={setView}
            onSpot={
              editing ? (lon, lat) => setSpot((s) => ({ lon, lat, n: (s?.n ?? 0) + 1 })) : undefined
            }
          />
          {reviewing && (
            <ReviewView
              key={`${reviewing.jobId}|${reviewing.unit}`}
              jobId={reviewing.jobId}
              unit={reviewing.unit}
              onClose={() => setReviewing(null)}
            />
          )}
          {searching && !editing && (
            <ImageSearch
              view={view}
              aoiBox={aois.find((a) => a.id === draft.aoiId)?.box ?? null}
              onFound={setFound}
              hovered={foundOn}
              onHover={setFoundOn}
              onAdd={(paths) =>
                setDraft((d) => ({ ...d, images: [...new Set([...d.images, ...paths])] }))
              }
              onClose={() => {
                setSearching(false);
                setFound(NO_FOUND);
              }}
            />
          )}
          {shownResults && !editing && !searching && (
            <WorkflowResults
              key={shownResults.id}
              workflow={shownResults}
              mine={shownResults.owner === me}
              onFound={setFound}
              hovered={foundOn}
              onHover={setFoundOn}
              onReview={openReview}
              onChanged={reloadWorkflows}
              onClose={() => {
                setResults("");
                setFound(NO_FOUND);
              }}
            />
          )}
          {editing && (
            <PointEditor
              images={draft.images}
              ortho={draft.ortho}
              fromService={draft.orthoService !== undefined}
              dem={draft.dem}
              output={draft.output}
              owner={draft.owner}
              file={draft.gcps?.path}
              points={points}
              setPoints={setPoints}
              selected={selected}
              onSelect={setSelected}
              spot={spot}
              onSaved={(path) =>
                setDraft((d) => ({ ...d, gcps: { path, mode: d.gcps?.mode ?? "with_auto" } }))
              }
              onClose={() => setEditing(false)}
            />
          )}
        </section>
        <section className="pane" aria-label={t("queue.title")}>
          <Queue
            jobs={jobs}
            first={first}
            feed={feed}
            onReview={openReview}
            inbox={
              <>
                <Questions jobs={jobs} owner={draft.owner} signedIn={user !== null} />
                <Workflows workflows={workflows} onOpen={openResults} onChanged={reloadWorkflows} />
              </>
            }
          />
        </section>
      </main>
      <WorkflowAlert
        workflows={workflows.filter((w) => w.id !== results && w.owner === me)}
        onOpen={openResults}
      />
      {people === "users" && user && <Users me={user.name} onClose={() => setPeople("")} />}
      {people === "password" && <ChangePassword onClose={() => setPeople("")} />}
      {settingUp && (
        <MapServices
          folder={folder}
          heights={heights}
          onChanged={reloadServices}
          onClose={() => setSettingUp(false)}
        />
      )}
    </div>
  );
}
