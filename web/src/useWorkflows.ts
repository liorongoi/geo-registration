// The user's workflows, read again every few seconds: they change by themselves.
import { useCallback, useEffect, useState } from "react";
import { workflowApi, type Workflow } from "./api";

const POLL_MS = 5000;

export function useWorkflows() {
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  // Unread for a moment (the queue says when the server is away): the last list stands.
  const reload = useCallback(() => {
    workflowApi.list().then(setWorkflows, () => undefined);
  }, []);
  useEffect(() => {
    reload();
    const timer = window.setInterval(reload, POLL_MS);
    return () => window.clearInterval(timer);
  }, [reload]);
  return { workflows, reload };
}
