// The queue and progress (SRS FR-PRG-001 to 004, FR-JOB-006): every job with its bar,
// state, place in line, time taken and left, each image's step, and its controls.
import { memo, useEffect, useState, type ReactNode } from "react";
import { api, ApiError, reviewApi, type ImageStatus, type JobStatus, type Review } from "../api";
import { duration, percent, remaining } from "../format";
import { t, type Key } from "../i18n";
import type { Feed, Sample } from "../useJobs";
import { useNow } from "../useNow";
import { Icon } from "./Icon";

type Action = "pause" | "resume" | "stop" | "rerun" | "delete";

/** The job's time taken and left, the only parts of a card that change every second. */
function Times({ job, first }: { job: JobStatus; first: Sample | undefined }) {
  const now = useNow();
  const left =
    job.state === "running" && first ? remaining(first, { at: now, progress: job.progress }) : null;
  return (
    <>
      {job.state !== "done" && job.state !== "stopped" && (
        <span>{t("job.elapsed", { t: duration(now - job.submitted_at) })}</span>
      )}
      {left !== null && <span className="strong">{t("job.left", { t: duration(left) })}</span>}
    </>
  );
}

/** What a job, or one of its images, can be told to do in its state. */
export function actions(state: string, image: boolean): Action[] {
  const can: Action[] = [];
  const active = ["running", "queued", "waiting", "needs-input"].includes(state);
  if (active) can.push("pause");
  if (state === "paused") can.push("resume");
  if (active || state === "paused") can.push("stop");
  if (!image && (state === "stopped" || state === "done")) can.push("rerun", "delete");
  return can;
}

/** The state a job shows: one paused in the queue is paused, and can be resumed. */
export function shown(job: JobStatus): JobStatus["state"] {
  return job.state === "queued" && job.paused ? "paused" : job.state;
}

function Controls(props: {
  job: JobStatus;
  image?: ImageStatus;
  onError: (m: string | null) => void;
}) {
  const { job, image } = props;
  const run = (action: Action) => {
    if (action === "delete" && !window.confirm(t("action.confirmDelete"))) return;
    props.onError(null); // a new action: the last one's failure no longer stands
    const call =
      action === "delete" ? api.remove(job.job_id) : api.control(job.job_id, action, image?.name);
    call.catch((e: unknown) =>
      props.onError(
        t("action.failed", {
          action: t(`action.${action}`).toLowerCase(),
          why: e instanceof ApiError ? e.message : String(e),
        }),
      ),
    );
  };
  const who = image ? image.name : job.job_id.slice(0, 8);
  return (
    <span className="acts">
      {actions(image ? image.state : shown(job), !!image).map((a) => (
        <button
          key={a}
          type="button"
          className={`tool${a === "stop" || a === "delete" ? " danger" : ""}`}
          aria-label={`${t(`action.${a}`)} ${who}`}
          title={t(`action.${a}`)}
          onClick={() => run(a)}
        >
          <Icon name={a} />
        </button>
      ))}
    </span>
  );
}

interface JobProps {
  job: JobStatus;
  first: Sample | undefined;
  onError: (m: string | null) => void;
  onReview: (jobId: string, unit: string) => void;
}

/** Finished images' results, fetched once per job and image (a result never changes). */
const results = new Map<string, Promise<Review | null>>();

/** A finished image's grade and CE90 (its QA JSON), in place of the "Succeeded" chip. */
function Result({ jobId, unit }: { jobId: string; unit: string }) {
  const [r, setR] = useState<Review | null>(null);
  useEffect(() => {
    const key = `${jobId}|${unit}`;
    let got = results.get(key);
    if (!got) {
      got = reviewApi.get(jobId, unit).catch(() => {
        results.delete(key); // a failed fetch is tried again next time, not kept
        return null;
      });
      results.set(key, got);
    }
    let live = true;
    void got.then((v) => live && setR(v));
    return () => {
      live = false;
    };
  }, [jobId, unit]);
  if (!r?.grade) return <span className="chip succeeded">{t("state.succeeded")}</span>;
  return (
    <span className="result" title={t("queue.result")}>
      <span className={`grade g${r.grade}`}>{r.grade}</span>
      {r.ce90_m != null && <span className="ce90">{r.ce90_m.toFixed(2)} m</span>}
    </span>
  );
}

const Job = memo(function Job({ job, first, onError, onReview }: JobProps) {
  const [open, setOpen] = useState<boolean | null>(null);
  // A queued job's images run too: their downloads need no place among the running jobs.
  const showImages =
    open ??
    (job.state === "running" ||
      job.state === "paused" ||
      job.images.some((i) => i.state === "running"));
  const done = job.images.filter((i) => i.state === "succeeded").length;
  const failed = job.images.filter((i) => i.state === "failed").length;
  const asking = job.images.filter((i) => i.state === "needs-input").length;
  const last = job.events[job.events.length - 1];
  const short = job.job_id.slice(0, 8);
  const other = job.anonymous === true; // another user's: its place and progress only
  return (
    <li
      className={`job ${job.state}${other ? " other" : ""}`}
      aria-label={other ? t("queue.other") : `${job.owner ?? ""} ${short}`}
    >
      <div className="head">
        <strong>{other ? t("queue.other") : job.owner}</strong>
        {!other && <span className="id">{short}</span>}
        <span className={`chip ${shown(job)}`}>{t(`state.${shown(job)}` as Key)}</span>
        {!other && <Controls job={job} onError={onError} />}
        <b className="pct">{percent(job.progress)}</b>
      </div>
      <div
        className={`bar${failed ? " failed" : ""}`}
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.floor(job.progress * 100)}
        aria-label={t("job.images", { done, n: job.images.length })}
      >
        <i style={{ width: percent(job.progress) }} />
      </div>
      <div className="facts">
        <span>{t("job.images", { done, n: job.images.length })}</span>
        {failed > 0 && <span className="bad">{t("job.failed", { n: failed })}</span>}
        {asking > 0 && <span className="warn">{t("job.asking", { n: asking })}</span>}
        {job.state === "queued" && job.position !== null && (
          <span>
            {job.position <= 1 ? t("job.position") : t("job.positionN", { n: job.position })}
          </span>
        )}
        <Times job={job} first={first} />
      </div>
      {other ? null : (
        <JobDetails
          job={job}
          last={last}
          showImages={showImages}
          setOpen={setOpen}
          onError={onError}
          onReview={onReview}
        />
      )}
    </li>
  );
});

function JobDetails({
  job,
  last,
  showImages,
  setOpen,
  onError,
  onReview,
}: {
  job: JobStatus;
  last: string | undefined;
  showImages: boolean;
  setOpen: (open: boolean) => void;
  onError: (m: string | null) => void;
  onReview: (jobId: string, unit: string) => void;
}) {
  return (
    <>
      {last && job.state !== "done" && (
        <p className="last" title={last}>
          {last}
        </p>
      )}
      <div className="more">
        <button
          type="button"
          className="link"
          aria-expanded={showImages}
          onClick={() => setOpen(!showImages)}
        >
          {showImages ? t("job.hideImages") : t("job.showImages", { n: job.images.length })}
        </button>
        {job.events.length > 1 && (
          <details className="events">
            <summary>{t("job.events", { n: job.events.length })}</summary>
            <ol>
              {job.events.map((e, n) => (
                <li key={n}>{e}</li>
              ))}
            </ol>
          </details>
        )}
      </div>
      {showImages && (
        <ul className="images">
          {job.images.map((i) => (
            <li key={i.name}>
              <span className="name" title={i.name}>
                {i.name}
              </span>
              <span className={`bar${i.state === "failed" ? " failed" : ""}`} aria-hidden="true">
                <i style={{ width: percent(i.progress) }} />
              </span>
              {i.state === "succeeded" ? (
                <Result jobId={job.job_id} unit={i.name} />
              ) : i.state === "needs-input" ? (
                <button
                  type="button"
                  className="chip needs-input"
                  title={t("ask.answer")}
                  onClick={() =>
                    document.getElementById("questions")?.scrollIntoView({ behavior: "smooth" })
                  }
                >
                  {t("state.needs-input")}
                </button>
              ) : (
                <span className={`chip ${i.state}`}>{t(`state.${i.state}` as Key)}</span>
              )}
              {i.state === "succeeded" ? (
                <button
                  type="button"
                  className="btn small"
                  onClick={() => onReview(job.job_id, i.name)}
                >
                  {t("review.open")}
                </button>
              ) : (
                <Controls job={job} image={i} onError={onError} />
              )}
              {i.message && (i.state === "running" || i.state === "failed") && (
                <span className="stage" title={i.message}>
                  {i.message}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

interface QueueProps {
  jobs: JobStatus[];
  first: ReadonlyMap<string, Sample>;
  feed: Feed;
  onReview: (jobId: string, unit: string) => void;
  inbox?: ReactNode; // what the user's jobs ask them, above the jobs
}

export function Queue({ jobs, first, feed, onReview, inbox }: QueueProps) {
  const [error, setError] = useState<string | null>(null);
  const [cls, label] =
    feed === "live"
      ? ["on", t("queue.live")]
      : feed === "unavailable"
        ? ["off", t("queue.unavailable")]
        : ["off", t("queue.offline")];
  const running = jobs.filter((j) => j.state === "running").length;
  const waiting = jobs.filter((j) => j.state === "queued").length;
  // Newest first: what the user just ran is on top.
  const ordered = [...jobs].reverse();
  return (
    <>
      <header>
        <h2 id="queue-title">{t("queue.title")}</h2>
        {jobs.length > 0 && (
          <span className="counts">{t("queue.counts", { running, waiting })}</span>
        )}
        <span className={`live ${cls}`} role="status">
          {label}
        </span>
      </header>
      <div className="body">
        {error && (
          <p className="msg bad" role="alert">
            {error}
          </p>
        )}
        {inbox}
        {ordered.length ? (
          <ul className="jobs">
            {ordered.map((j) => (
              <Job
                key={j.job_id}
                job={j}
                first={first.get(j.job_id)}
                onError={setError}
                onReview={onReview}
              />
            ))}
          </ul>
        ) : (
          <p className="blank">{t("queue.empty")}</p>
        )}
      </div>
    </>
  );
}
