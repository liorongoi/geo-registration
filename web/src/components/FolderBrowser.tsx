// Pick files or a folder under the coordinator's storage roots (SRS FR-ING-001).
import { useEffect, useMemo, useRef, useState } from "react";
import { api, type FileKind, type Listing } from "../api";
import { size } from "../format";
import { t, type Key } from "../i18n";

export type Purpose = "images" | "ortho" | "dem" | "geoid" | "output" | "gcp" | "qa" | "reference";

export const WANTS: Record<Purpose, { kinds: FileKind[]; many: boolean; folder: boolean }> = {
  images: { kinds: ["raw", "image"], many: true, folder: false },
  ortho: { kinds: ["image"], many: false, folder: false },
  dem: { kinds: ["dem", "image"], many: true, folder: false },
  geoid: { kinds: ["dem", "image", "other"], many: false, folder: false },
  output: { kinds: [], many: false, folder: true },
  reference: { kinds: [], many: false, folder: true },
  gcp: { kinds: ["gcp"], many: false, folder: false },
  qa: { kinds: ["other"], many: false, folder: false },
};

interface Props {
  purpose: Purpose;
  start?: string | undefined; // a stored folder to open at
  onPick: (paths: string[]) => void;
  onClose: () => void;
}

export function FolderBrowser({ purpose, start, onPick, onClose }: Props) {
  const wants = WANTS[purpose];
  const dialog = useRef<HTMLDialogElement>(null);
  const [roots, setRoots] = useState<string[] | null>(null);
  const [where, setWhere] = useState<{ root: string; path: string } | null>(() => {
    if (!start) return null;
    const i = start.indexOf(":");
    return { root: start.slice(0, i), path: start.slice(i + 1) };
  });
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const chosen = useMemo(() => new Set(picked), [picked]);

  useEffect(() => {
    dialog.current?.showModal();
    api.roots().then(
      (r) => {
        setRoots(r);
        setWhere((w) => w ?? (r[0] ? { root: r[0], path: "" } : null));
      },
      (e: Error) => setError(e.message),
    );
  }, []);

  useEffect(() => {
    if (!where) return;
    let live = true;
    api.folder(where.root, where.path).then(
      (l) => {
        if (!live) return;
        setListing(l);
        setError(null);
      },
      (e: Error) => {
        if (!live) return;
        // A remembered folder that is gone: start from its root.
        if (where.path) setWhere({ root: where.root, path: "" });
        else setError(e.message);
      },
    );
    return () => {
      live = false;
    };
  }, [where]);

  const open = (path: string) => {
    setListing(null);
    setWhere({ root: where?.root ?? "", path });
  };
  const usable = (listing?.files ?? []).filter((f) =>
    wants.kinds.includes(listing?.kinds[f.name] ?? "other"),
  );
  const toggle = (path: string) =>
    setPicked((p) =>
      wants.many ? (p.includes(path) ? p.filter((x) => x !== path) : [...p, path]) : [path],
    );
  const parts = where?.path ? where.path.split("/") : [];
  const here = where ? `${where.root}:${where.path}` : "";
  const close = () => {
    dialog.current?.close();
    onClose();
  };

  return (
    <dialog ref={dialog} aria-labelledby="browser-title" onCancel={close}>
      <div className="dlg-head">
        <h2 id="browser-title">{t(`browser.title.${purpose}` as Key)}</h2>
        {roots && roots.length > 1 && (
          <label className="row" style={{ marginInlineStart: "auto" }}>
            <span className="sr">{t("browser.root")}</span>
            <select
              id="browser-root"
              value={where?.root ?? ""}
              onChange={(e) => {
                setListing(null);
                setWhere({ root: e.target.value, path: "" });
              }}
            >
              {roots.map((r) => (
                <option key={r}>{r}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      <nav className="crumbs" aria-label={t("browser.root")}>
        {where && (
          <button type="button" disabled={!parts.length} onClick={() => open("")}>
            {where.root}
          </button>
        )}
        {parts.map((p, i) => (
          <span key={i} className="row" style={{ gap: 4 }}>
            <span aria-hidden="true">/</span>
            <button
              type="button"
              disabled={i === parts.length - 1}
              onClick={() => open(parts.slice(0, i + 1).join("/"))}
            >
              {p}
            </button>
          </span>
        ))}
      </nav>
      <div className="entries">
        {error ? (
          <p className="blank">{error}</p>
        ) : roots && !roots.length ? (
          <p className="blank">{t("browser.noRoots")}</p>
        ) : !listing ? (
          <p className="blank">{t("browser.loading")}</p>
        ) : !listing.folders.length && !listing.files.length ? (
          <p className="blank">{t("browser.empty")}</p>
        ) : (
          <table>
            <tbody>
              {listing.folders.map((f) => (
                <tr key={f.path}>
                  {!wants.folder && <td className="pick" />}
                  <td colSpan={2}>
                    <button
                      type="button"
                      className="folder"
                      onClick={() => open(f.path.slice(f.path.indexOf(":") + 1))}
                    >
                      {f.name}
                    </button>
                  </td>
                </tr>
              ))}
              {listing.files.map((f) => {
                const kind = listing.kinds[f.name] ?? "other";
                const ok = !wants.folder && wants.kinds.includes(kind);
                const id = `pick-${f.path}`;
                return (
                  <tr key={f.path} className={ok ? "" : "dim"}>
                    {!wants.folder && (
                      <td className="pick">
                        {ok && (
                          <input
                            id={id}
                            type={wants.many ? "checkbox" : "radio"}
                            name="pick"
                            checked={chosen.has(f.path)}
                            onChange={() => toggle(f.path)}
                          />
                        )}
                      </td>
                    )}
                    <td>
                      <label htmlFor={ok ? id : undefined}>{f.name}</label>
                      {kind !== "other" && <span className="kind">{kind}</span>}
                    </td>
                    <td className="size">{size(f.size)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      {listing?.cut && (
        <p className="note" style={{ paddingInline: 20 }}>
          {t("browser.cut")}
        </p>
      )}
      <div className="dlg-foot">
        <span className="grow">{wants.folder ? here : ""}</span>
        {wants.many && usable.length > 1 && (
          <button
            type="button"
            className="btn"
            onClick={() => setPicked(usable.map((f) => f.path))}
          >
            {t("browser.allMatching", { n: usable.length })}
          </button>
        )}
        <button type="button" className="btn quiet" onClick={close}>
          {t("browser.cancel")}
        </button>
        {wants.folder ? (
          <button
            type="button"
            className="btn primary"
            disabled={!where?.path}
            onClick={() => {
              onPick([here]);
              close();
            }}
          >
            {t("browser.useFolder")}
          </button>
        ) : (
          <button
            type="button"
            className="btn primary"
            disabled={!picked.length}
            onClick={() => {
              onPick(picked);
              close();
            }}
          >
            {wants.many ? t("browser.add", { n: picked.length }) : t("choose")}
          </button>
        )}
      </div>
    </dialog>
  );
}
