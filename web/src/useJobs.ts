// The job list, pushed by the coordinator (/jobs/stream) as it changes (FR-PRG-002).
import { useEffect, useState } from "react";
import { authApi, SIGNED_OUT, type JobStatus } from "./api";

export type Feed = "connecting" | "live" | "offline" | "unavailable";
/** A running job's progress when this screen first saw it run: the time left is
 * measured from there. */
export type Sample = { at: number; progress: number };

interface State {
  jobs: JobStatus[];
  first: ReadonlyMap<string, Sample>;
}

export function track(prev: State, jobs: JobStatus[], at: number): State {
  const first = new Map<string, Sample>();
  for (const j of jobs) {
    if (j.state !== "running") continue;
    first.set(j.job_id, prev.first.get(j.job_id) ?? { at, progress: j.progress });
  }
  return { jobs, first };
}

export function useJobs(): State & { feed: Feed } {
  const [state, setState] = useState<State>({ jobs: [], first: new Map() });
  const [feed, setFeed] = useState<Feed>("connecting");
  useEffect(() => {
    const source = new EventSource("/jobs/stream");
    source.addEventListener("jobs", (e) => {
      const jobs = JSON.parse((e as MessageEvent<string>).data) as JobStatus[];
      setState((prev) => track(prev, jobs, Date.now() / 1000));
      setFeed("live");
    });
    source.addEventListener("unavailable", () => setFeed("unavailable"));
    // EventSource reconnects by itself, also when the server ends a stream (every few
    // minutes): only a connection still down after a moment is shown.
    let late: ReturnType<typeof setTimeout> | undefined;
    source.onerror = () => {
      clearTimeout(late);
      late = setTimeout(() => {
        if (source.readyState === EventSource.OPEN) return;
        setFeed("offline");
        // A stream refused because the session ended (401) does not reconnect, and an
        // EventSource cannot see the status: ask the server who is signed in.
        authApi
          .me()
          .then((me) => {
            if (me.sign_in && me.user === null) window.dispatchEvent(new Event(SIGNED_OUT));
          })
          .catch(() => undefined); // the server is down: "offline" says so
      }, 3000);
    };
    return () => {
      clearTimeout(late);
      source.close();
    };
  }, []);
  return { ...state, feed };
}
