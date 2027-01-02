// Pick files or a folder under the coordinator's storage roots (SRS FR-ING-001).
import { useEffect, useMemo, useRef, useState } from "react";
import { api, type FileKind, type FolderImage, type Listing, type Storage } from "../api";
import { size } from "../format";
import { t, type Key } from "../i18n";
import { base, split } from "../mission";

export type Purpose =
  | "images"
  | "ortho"
  | "dem"
  | "geoid"
  | "output"
  | "gcp"
  | "qa"
  | "reference"
  | "watch";

export const WANTS: Record<Purpose, { kinds: FileKind[]; many: boolean; folder: boolean }> = {
  images: { kinds: ["raw", "image"], many: true, folder: false },
  ortho: { kinds: ["image"], many: false, folder: false },
  dem: { kinds: ["dem", "image"], many: true, folder: false },
  geoid: { kinds: ["dem", "image", "other"], many: false, folder: false },
  output: { kinds: [], many: false, folder: true },
  reference: { kinds: [], many: false, folder: true },
  watch: { kinds: [], many: false, folder: true },
  gcp: { kinds: ["gcp"], many: false, folder: false },
  qa: { kinds: ["other"], many: false, folder: false },
};

/** A stored path (root:a/b, or root: for the root itself) as the browser goes there. */
function place(stored: string) {
  const [root, path] = split(stored);
  return { root, path };
}

interface Props {
  purpose: Purpose;
  start?: string | undefined; // a stored folder to open at
  onPick: (paths: string[]) => void;
  onClose: () => void;
}

export function FolderBrowser({ purpose, start, onPick, onClose }: Props) {
  const wants = WANTS[purpose];
  const dialog = useRef<HTMLDialogElement>(null);
  const [storage, setStorage] = useState<Storage | null>(null);
  const roots = storage?.roots ?? null;
  const folders = storage?.folders ?? null; // on one's own PC: folders are theirs to add
  const [where, setWhere] = useState<{ root: string; path: string } | null>(() =>
    start ? place(start) : null,
  );
  const [finding, setFinding] = useState(false); // images in subfolders too, not folders
  const [found, setFound] = useState<{ images: FolderImage[]; cut: boolean } | null>(null);
  const [waiting, setWaiting] = useState(false); // for a pick in the PC's own window
  const [refused, setRefused] = useState<string | null>(null);
  const gone = useRef(false);
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const chosen = useMemo(() => new Set(picked), [picked]);

  useEffect(() => {
    dialog.current?.showModal();
    gone.current = false;
    api.storage().then(
      (s) => {
        setStorage(s);
        const first = s.roots[0];
        setWhere((w) =>
          w && s.roots.includes(w.root) ? w : first ? { root: first, path: "" } : null,
        );
      },
      (e: Error) => setError(e.message),
    );
    return () => {
      gone.current = true;
    };
  }, []);

  useEffect(() => {
    if (!where || purpose !== "images") return;
    let live = true;
    api.images(where.root, where.path, finding).then(
      (f) => {
        if (!live) return;
        setFound(f);
        if (finding) setPicked(f.images.filter((x) => !x.preview).map((x) => x.path));
      },
      (e: Error) => live && setError(e.message),
    );
    return () => {
      live = false;
    };
  }, [where, finding, purpose]);

  useEffect(() => {
    if (!where || finding) return;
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
  }, [where, finding]);

  const go = (to: { root: string; path: string }) => {
    if (finding) setPicked([]); // they were ticked for the folder left
    setListing(null);
    setFound(null);
    setError(null);
    setWhere(to);
  };
  const open = (path: string) => go({ root: where?.root ?? "", path });
  const find = (on: boolean) => {
    setFound(null);
    setError(null);
    setPicked([]);
    setFinding(on);
  };
  /** Pick in the PC's own window: files (or the folder to write in) are the answer; a
   *  folder is added, and opened here. */
  const pickOnPc = async (what: "folder" | Exclude<Purpose, "reference" | "watch">) => {
    setWaiting(true);
    setRefused(null);
    try {
      const { paths, previews } = await api.pick(what, where ? here : undefined);
      if (gone.current) return;
      if (previews.length) {
        // Kept open, to say why; the full-size ones picked with them stay ticked.
        setRefused(t("browser.pc.previews", { names: previews.map(base).join(", ") }));
        setPicked((p) => [...new Set([...p, ...paths])]);
        setStorage(await api.storage());
        return;
      }
      if (!paths[0]) return;
      if (what !== "folder") {
        onPick(wants.many ? [...new Set([...picked, ...paths])] : paths);
        close();
        return;
      }
      setStorage(await api.storage());
      setPicked([]);
      setFinding(purpose === "images");
      go(place(paths[0]));
    } catch (e) {
      setRefused(e instanceof Error ? e.message : String(e));
    } finally {
      setWaiting(false);
    }
  };
  // Only full-size images can be picked (Lior, 22 Dec 2026), once it is known which are.
  const heads = new Map(found?.images.map((x) => [x.path, x]));
  const canPick = (f: { name: string; path: string }) =>
    !wants.folder &&
    wants.kinds.includes(listing?.kinds[f.name] ?? "other") &&
    (purpose !== "images" || heads.get(f.path)?.preview === false);
  const usable = (listing?.files ?? []).filter(canPick);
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
              onChange={(e) => go({ root: e.target.value, path: "" })}
            >
              {roots.map((r) => (
                <option key={r} value={r}>
                  {folders?.[r] ?? r}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {folders && (
        <div className="dlg-pc">
          <button
            type="button"
            className="btn primary"
            disabled={waiting}
            onClick={() =>
              void pickOnPc(
                purpose === "reference" ? "output" : purpose === "watch" ? "folder" : purpose,
              )
            }
          >
            {t("browser.pc")}
          </button>
          {!wants.folder && (
            <button
              type="button"
              className="btn"
              disabled={waiting}
              onClick={() => void pickOnPc("folder")}
            >
              {t("browser.pc.folder")}
            </button>
          )}
          <span className="note" role="status">
            {waiting ? t("browser.pc.waiting") : refused}
          </span>
        </div>
      )}
      <nav className="crumbs" aria-label={t("browser.root")}>
        {where && (
          <button type="button" disabled={!parts.length} onClick={() => open("")}>
            {folders?.[where.root] ?? where.root}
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
        {purpose === "images" && where && (
          <button type="button" className="find" onClick={() => find(!finding)}>
            {t(finding ? "browser.find.back" : "browser.find")}
          </button>
        )}
      </nav>
      <div className="entries">
        {error ? (
          <p className="blank">{error}</p>
        ) : roots && !roots.length ? (
          <p className="blank">{t(folders ? "browser.pc.empty" : "browser.noRoots")}</p>
        ) : finding ? (
          <Found images={found?.images ?? null} chosen={chosen} onToggle={toggle} />
        ) : !listing ? (
          <p className="blank">{t("browser.loading")}</p>
        ) : !listing.folders.length && !listing.files.length ? (
          <p className="blank">{t(folders ? "browser.pc.empty" : "browser.empty")}</p>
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
                const ok = canPick(f);
                const head = heads.get(f.path);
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
                      {head?.preview ? (
                        <WhyNot image={head} />
                      ) : (
                        kind !== "other" && <span className="kind">{kind}</span>
                      )}
                    </td>
                    <td className="size">{size(f.size)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      {(finding ? found?.cut : listing?.cut) && (
        <p className="note" style={{ paddingInline: 20 }}>
          {t(finding ? "browser.found.cut" : "browser.cut")}
        </p>
      )}
      <div className="dlg-foot">
        <span className="grow">{wants.folder ? here : ""}</span>
        {wants.many && !finding && usable.length > 1 && (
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

/** Why an image cannot be picked. */
function WhyNot({ image }: { image: FolderImage }) {
  const why = !image.width
    ? "browser.found.unread"
    : image.rpc
      ? "browser.found.preview"
      : "browser.found.noRpc";
  return <span className="kind">{t(why)}</span>;
}

/** The images found in a folder and below it: the full-size ones first, then those that
 *  cannot be picked, so nobody wonders where they are. */
function Found(props: {
  images: FolderImage[] | null;
  chosen: Set<string>;
  onToggle: (path: string) => void;
}) {
  const { images, chosen, onToggle } = props;
  if (!images) return <p className="blank">{t("browser.finding")}</p>;
  if (!images.length) return <p className="blank">{t("browser.found.none")}</p>;
  const groups = [
    { title: "browser.found.full", of: images.filter((x) => !x.preview) },
    { title: "browser.found.previews", of: images.filter((x) => x.preview) },
  ] as const;
  return (
    <table>
      {groups.map(
        ({ title, of }) =>
          of.length > 0 && (
            <tbody key={title}>
              <tr>
                <th colSpan={3} scope="rowgroup">
                  {t(title, { n: of.length })}
                  {title === "browser.found.previews" && (
                    <small>{t("browser.found.previews.note")}</small>
                  )}
                </th>
              </tr>
              {of.map((x) => {
                const id = `pick-${x.path}`;
                return (
                  <tr key={x.path} className={x.preview ? "dim" : ""}>
                    <td className="pick">
                      {!x.preview && (
                        <input
                          id={id}
                          type="checkbox"
                          checked={chosen.has(x.path)}
                          onChange={() => onToggle(x.path)}
                        />
                      )}
                    </td>
                    <td>
                      <label htmlFor={x.preview ? undefined : id}>{x.below}</label>
                      {x.preview && <WhyNot image={x} />}
                    </td>
                    <td className="size">
                      {x.width > 0 &&
                        `${x.width.toLocaleString("en")} × ${x.height.toLocaleString("en")} px · `}
                      {size(x.size)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          ),
      )}
    </table>
  );
}
