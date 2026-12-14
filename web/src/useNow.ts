import { useEffect, useState } from "react";

/** The time now in seconds since the epoch, updated every ``every`` milliseconds. */
export function useNow(every = 1000): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now() / 1000), every);
    return () => clearInterval(id);
  }, [every]);
  return now;
}
