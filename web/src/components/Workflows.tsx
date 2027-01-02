// The workflows that run by themselves: their list beside the queue, the alert that jumps
// up when one has a new result, and the results screen over the map.
import { useCallback, useEffect, useState } from "react";
import { why, workflowApi, type FoundImage, type Workflow, type WorkflowItem } from "../api";
import { duration } from "../format";
import { t } from "../i18n";
import { useNow } from "../useNow";
import { Icon } from "./Icon";

type Action = "pause" | "resume" | "stop" | "delete";

const ACTIONS: Record<Workflow["state"], Action[]> = {
  active: ["pause", "stop"],
  paused: ["resume", "stop"],
  stopped: ["resume", "delete"],
  done: ["delete"],
};
const CHIP = { active: "running", paused: "paused", stopped: "stopped", done: "done" } as const;
const ITEM_CHIP: Record<WorkflowItem["state"], string> = {
  found: "queued",
  downloading: "running",
  running: "running",
  done: "succeeded",
  failed: "failed",
  listed: "",
  duplicate: "",
};
const POLL_MS = 5000;

export function Workflows(props: {
  workflows: Workflow[];
  onOpen: (id: string) => void;
  onChanged: () => void;
}) {
  const [error, setError] = useState("");
  const now = useNow(30_000);
  if (!props.workflows.length) return null;
  const run = (w: Workflow, action: Action) => {
    if (action === "delete" && !window.confirm(t("wf.confirmDelete"))) return;
    setError("");
    const call: Promise<unknown> =
      action === "delete" ? workflowApi.remove(w.id) : workflowApi.control(w.id, action);
    call.then(props.onChanged, (e: unknown) =>
      setError(t("action.failed", { action: t(`action.${action}`).toLowerCase(), why: why(e) })),
    );
  };
  return (
    <section className="workflows" aria-labelledby="workflows-title">
      <h3 id="workflows-title">{t("wf.title")}</h3>
      {error && (
        <p className="msg bad" role="alert">
          {error}
        </p>
      )}
      <ul className="jobs">
        {props.workflows.map((w) => {
          const { unseen, ...states } = w.counts;
          const total = Object.values(states).reduce((a, b) => a + b, 0);
          return (
            <li key={w.id} className="job">
              <div className="row nowrap">
                <strong className="grow path" title={w.name}>
                  {w.name}
                </strong>
                <span className={`chip ${CHIP[w.state]}`}>{t(`wf.state.${w.state}`)}</span>
                <span className="acts">
                  {ACTIONS[w.state].map((a) => (
                    <button
                      key={a}
                      type="button"
                      className={`tool${a === "stop" || a === "delete" ? " danger" : ""}`}
                      aria-label={`${t(`action.${a}`)} ${w.name}`}
                      title={t(`action.${a}`)}
                      onClick={() => run(w, a)}
                    >
                      <Icon name={a} />
                    </button>
                  ))}
                </span>
              </div>
              <p className="hint">{t(`wf.mode.${w.mode}`)}</p>
              <div className="row">
                <span className="hint grow">
                  {w.checked_at === null
                    ? t("wf.unchecked")
                    : t("wf.checked", { t: duration(now - w.checked_at) })}
                  {" · "}
                  {t("wf.total", { n: total })}
                </span>
                {unseen > 0 && (
                  <span className="chip needs-input">{t("wf.new", { n: unseen })}</span>
                )}
                <button type="button" className="btn small" onClick={() => props.onOpen(w.id)}>
                  {t("wf.open")}
                </button>
              </div>
              {w.error && <p className="note">{t("wf.error", { why: w.error })}</p>}
              {w.note && <p className="hint">{w.note}</p>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** Jumps up when a workflow that alerts has results its owner has not opened; put off, it
 *  comes back with the next one. */
export function WorkflowAlert(props: { workflows: Workflow[]; onOpen: (id: string) => void }) {
  const [later, setLater] = useState<Record<string, number>>({});
  const due = props.workflows.filter((w) => w.alert && w.counts.unseen > (later[w.id] ?? 0));
  // Opened meanwhile: what was put off counts from nothing again.
  const opened = props.workflows.filter((w) => w.counts.unseen < (later[w.id] ?? 0));
  if (opened.length)
    setLater((l) => ({ ...l, ...Object.fromEntries(opened.map((w) => [w.id, w.counts.unseen])) }));
  return (
    <div className="alerts" role="alert">
      {due.map((w) => (
        <div key={w.id} className="alert-card">
          <strong>{t("wf.alert.title", { name: w.name, n: w.counts.unseen })}</strong>
          <div className="row">
            <button type="button" className="btn primary small" onClick={() => props.onOpen(w.id)}>
              {t("wf.alert.open")}
            </button>
            <button
              type="button"
              className="btn small"
              onClick={() => setLater((l) => ({ ...l, [w.id]: w.counts.unseen }))}
            >
              {t("wf.alert.later")}
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}

/** A catalogue product's line: when, by what, and how much it shows. */
function facts(i: WorkflowItem): string {
  const { datetime, sensor, cloud_cover: cloud, cover } = i.info;
  return [
    datetime?.slice(0, 16).replace("T", " "),
    sensor,
    typeof cloud === "number" ? `${t("search.cloudShort")} ${cloud.toFixed(0)}%` : null,
    typeof cover === "number" ? t("wf.item.cover", { n: Math.round(cover) }) : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Listed only because the workflow had its fill of past images: it may still be taken. */
const pastLimit = (i: WorkflowItem) =>
  i.state === "listed" && i.info.downloadable === true && i.info.data !== "sar";

interface ResultsProps {
  workflow: Workflow;
  mine: boolean; // opened by its owner: the results are then seen
  onFound: (items: FoundImage[]) => void; // their footprints go on the map
  hovered: string | undefined;
  onHover: (id: string | undefined) => void;
  onReview: (jobId: string, unit: string) => void;
  onChanged: () => void;
  onClose: () => void;
}

export function WorkflowResults(props: ResultsProps) {
  const { workflow: w, mine, onFound, onChanged } = props;
  const [items, setItems] = useState<WorkflowItem[] | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(
    () =>
      workflowApi.items(w.id).then(
        (found) => {
          setItems(found);
          setError("");
        },
        (e: unknown) => setError(why(e)),
      ),
    [w.id],
  );
  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);
  // On screen, they are seen.
  const { unseen } = w.counts;
  useEffect(() => {
    if (mine && unseen && items) workflowApi.seen(w.id).then(onChanged, () => undefined);
  }, [mine, unseen, items, w.id, onChanged]);
  // The map's footprints change only when the products do, not at each reading.
  const products = (items ?? []).filter((i) => i.info.footprint);
  const key = products.map((i) => i.id).join();
  useEffect(() => {
    onFound(products.map((i) => ({ ...i.info, id: i.id }) as FoundImage));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- key stands for products
  }, [key, onFound]);
  const retry = (i: WorkflowItem) =>
    workflowApi.retry(w.id, i.id).then(load, (e: unknown) => setError(why(e)));
  return (
    <section className="editor search" aria-label={t("wf.results", { name: w.name })}>
      <header className="editor-bar">
        <h3>{t("wf.results", { name: w.name })}</h3>
        <button type="button" className="btn quiet small" onClick={props.onClose}>
          {t("wf.results.close")}
        </button>
      </header>
      {error && (
        <p className="editor-msg bad" role="alert">
          {error}
        </p>
      )}
      <div className="editor-body search-body">
        {items && !items.length && <p className="unset">{t("wf.results.none")}</p>}
        <ul className="found results">
          {items?.map((i) => (
            <li
              key={i.id}
              className={i.id === props.hovered ? "on" : undefined}
              onMouseEnter={() => props.onHover(i.id)}
              onMouseLeave={() => props.onHover(undefined)}
            >
              <span className={`chip ${ITEM_CHIP[i.state]}`}>{t(`wf.item.${i.state}`)}</span>
              <div className="grow">
                <b title={i.path ?? i.name}>{i.name}</b>
                <small>{facts(i) || i.path}</small>
                {i.reason && (
                  <small className={i.state === "failed" ? "bad" : ""}>{i.reason}</small>
                )}
              </div>
              {i.state === "done" &&
                i.job_id &&
                i.units.map((u) => (
                  <button
                    key={u}
                    type="button"
                    className="btn small"
                    aria-label={t("wf.item.review", { name: u })}
                    onClick={() => i.job_id && props.onReview(i.job_id, u)}
                  >
                    {i.units.length > 1 ? u : t("review.open")}
                  </button>
                ))}
              {(i.state === "failed" || pastLimit(i)) && (
                <button type="button" className="btn small" onClick={() => void retry(i)}>
                  {t(i.state === "failed" ? "wf.item.retry" : "wf.item.take")}
                </button>
              )}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
