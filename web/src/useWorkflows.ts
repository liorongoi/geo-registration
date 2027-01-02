// The user's workflows, read again every few seconds: they change by themselves.
import { useCallback, useEffect, useState } from "react";
import { workflowApi, type Workflow } from "./api";

const POLL_MS = 5000;

export function useWorkflows() {
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  // Unread for a moment (the queue says when the server is away): the last list stands.
  const reload = useCallback(() => {
    workflowApi.list().then(
      // unchanged, the same list: nothing is drawn again
      (now) => setWorkflows((was) => (JSON.stringify(was) === JSON.stringify(now) ? was : now)),
      () => undefined,
    );
  }, []);
  useEffect(() => {
    reload();
    const timer = window.setInterval(() => {
      if (!document.hidden) reload();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [reload]);
  return { workflows, reload };
}
