// "Needs your input" (ask, don't guess: FR-ASK-001 to 005): the questions the user's jobs
// asked, each with its options, the app's suggestion and what it is based on. An image
// waits until its question is answered; the rest of its job runs on.
import { memo, useCallback, useEffect, useMemo, useState } from "react";
import { questionApi, why, type JobStatus, type Question } from "../api";
import { duration } from "../format";
import { t } from "../i18n";
import { useNow } from "../useNow";

/** The evidence as label and value pairs when it is a JSON object, else as text. */
export function evidenceRows(evidence: string): [string, string][] | string {
  if (!evidence) return [];
  try {
    const v: unknown = JSON.parse(evidence);
    if (v && typeof v === "object" && !Array.isArray(v)) {
      return Object.entries(v).map(([k, x]) => [k, typeof x === "string" ? x : JSON.stringify(x)]);
    }
  } catch {
    // plain text
  }
  return evidence;
}

/** What changes when a question is asked or answered: the user's images waiting for one. */
export function askingKey(jobs: JobStatus[]): string {
  return jobs
    .filter((j) => !j.anonymous)
    .flatMap((j) =>
      j.images.filter((i) => i.state === "needs-input").map((i) => `${j.job_id}/${i.name}`),
    )
    .join("|");
}

interface CardProps {
  q: Question;
  by: string;
  onAnswered: (id: string) => void;
}

const Card = memo(function Card({ q, by, onAnswered }: CardProps) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const send = (answer: string) => {
    setBusy(true);
    setError(null);
    questionApi.answer(q, answer.trim(), by).then(
      () => onAnswered(q.id),
      (e: unknown) => {
        setError(why(e));
        setBusy(false);
      },
    );
  };
  const ev = useMemo(() => evidenceRows(q.evidence), [q.evidence]);
  const now = useNow(30_000);
  return (
    <li className="question">
      <div className="head">
        <strong title={q.image}>{q.image}</strong>
        <span className="id">{q.job_id.slice(0, 8)}</span>
        <span className="when">
          {t("ask.asked", { t: duration(Math.max(now - q.asked_at, 0)) })}
        </span>
      </div>
      <p className="ask-text">{q.text}</p>
      {typeof ev === "string"
        ? ev && <p className="evidence">{ev}</p>
        : ev.length > 0 && (
            <dl className="evidence">
              {ev.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          )}
      {q.options.length > 0 && (
        <div className="row options" role="group" aria-label={t("ask.options")}>
          {q.options.map((o) => {
            const suggested = o === q.suggestion;
            return (
              <button
                key={o}
                type="button"
                className={`btn small${suggested ? " primary" : ""}`}
                disabled={busy}
                onClick={() => send(o)}
              >
                {o}
                {suggested && " "}
                {suggested && <span className="tag">{t("ask.suggested")}</span>}
              </button>
            );
          })}
        </div>
      )}
      {q.free && (
        <form
          className="row nowrap free"
          onSubmit={(e) => {
            e.preventDefault();
            send(text); // the button is off while there is no text
          }}
        >
          <input
            className="grow"
            value={text}
            maxLength={200}
            aria-label={t("ask.own")}
            placeholder={
              q.suggestion && !q.options.includes(q.suggestion)
                ? t("ask.ownSuggested", { s: q.suggestion })
                : t("ask.own")
            }
            onChange={(e) => setText(e.target.value)}
          />
          <button type="submit" className="btn small" disabled={busy || !text.trim()}>
            {t("ask.send")}
          </button>
        </form>
      )}
      {error && (
        <p className="msg bad" role="alert">
          {error}
        </p>
      )}
    </li>
  );
});

interface Props {
  jobs: JobStatus[];
  owner: string; // without sign-in, whose questions; signed in, the server knows
  signedIn: boolean;
}

/** The open questions of the user's jobs, oldest first; nothing when there are none. */
export function Questions({ jobs, owner, signedIn }: Props) {
  const [found, setFound] = useState<Question[]>([]);
  const [error, setError] = useState<string | null>(null);
  const key = useMemo(() => askingKey(jobs), [jobs]);
  const whose = signedIn ? undefined : owner.trim() || undefined;
  useEffect(() => {
    let live = true;
    // A moment's wait: the name is typed a letter at a time.
    const wait = setTimeout(() => {
      questionApi.list(whose).then(
        (qs) => {
          if (!live) return;
          setFound(qs);
          setError(null);
        },
        (e: unknown) => live && setError(why(e)),
      );
    }, 300);
    return () => {
      live = false;
      clearTimeout(wait);
    };
  }, [key, whose]);
  // Gone at once; the next fetch follows when its image stops waiting.
  const answered = useCallback((id: string) => setFound((f) => f.filter((x) => x.id !== id)), []);
  if (!found.length && !error) return null;
  return (
    <section className="ask" id="questions" aria-labelledby="ask-title">
      <h3 id="ask-title">{t("ask.title", { n: found.length })}</h3>
      {error && (
        <p className="msg bad" role="alert">
          {t("ask.failed", { why: error })}
        </p>
      )}
      <ul>
        {found.map((q) => (
          <Card key={q.id} q={q} by={owner} onAnswered={answered} />
        ))}
      </ul>
    </section>
  );
}
