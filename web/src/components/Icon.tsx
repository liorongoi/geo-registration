// The few icons the screens use, drawn inline (no icon font, nothing fetched).
const PATHS = {
  pause: "M7 5h3v14H7zM14 5h3v14h-3z",
  resume: "M8 5v14l11-7z",
  stop: "M6 6h12v12H6z",
  rerun: "M12 5a7 7 0 1 1-6.6 4.7l1.9.6A5 5 0 1 0 12 7v3L7.5 6 12 2z",
  delete: "M9 3h6l1 2h4v2H4V5h4zM6 9h12l-1 12H7z",
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name }: { name: IconName }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} fill="currentColor" />
    </svg>
  );
}
