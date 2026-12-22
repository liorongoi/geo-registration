// The map services (SRS FR-CON-002 to 007): an administrator adds a WMS or WMTS by its
// address, user name, password and any text that goes after it, picks a layer from those it
// offers, and sees a first tile. Missions then take their orthophoto from it, and the map
// shows it.
import { useCallback, useEffect, useRef, useState, type InputHTMLAttributes } from "react";
import {
  serviceApi,
  why,
  type AdminService,
  type HeightSource,
  type LayersOffered,
  type ReferenceFolder,
  type ServiceLayer,
  type ServiceTest,
} from "../api";
import { t } from "../i18n";
import {
  emptyForm,
  fromService,
  matrixSets,
  pickLayer,
  problem,
  sameServer,
  splitAddress,
  stillOffered,
  toConnection,
  toService,
  type ServiceForm,
} from "../mapservice";
import { OnlineHeights } from "./OnlineHeights";
import { FolderBrowser } from "./FolderBrowser";
import { Seg } from "./Seg";

interface Props {
  folder: ReferenceFolder | null;
  heights: HeightSource | null;
  onChanged: () => void; // a service or the folder changed
  onClose: () => void;
}

function TestResult({ test }: { test: ServiceTest }) {
  if (!test.ok)
    return (
      <p className="msg bad" role="alert">
        {t("svc.test.bad", { why: test.error })}
      </p>
    );
  return (
    <div className="svc-test" role="status">
      {test.first_tile_png && (
        <img src={`data:image/png;base64,${test.first_tile_png}`} alt={t("svc.test.tile")} />
      )}
      <p className="msg ok">
        {test.first_tile_png
          ? t("svc.test.ok", { ms: Math.round(test.open_ms + test.tile_ms) })
          : t("svc.test.empty")}
      </p>
    </div>
  );
}

export function MapServices({ folder, heights, onChanged, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [services, setServices] = useState<AdminService[] | null>(null);
  const [editing, setEditing] = useState<{ was: AdminService | undefined } | null>(null);
  const [tests, setTests] = useState<Record<string, ServiceTest>>({});
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [browsing, setBrowsing] = useState(false);

  const reload = useCallback(() => serviceApi.all().then(setServices, (e) => setError(why(e))), []);
  useEffect(() => {
    dialog.current?.showModal();
    void reload();
  }, [reload]);

  /** Run one action on service ``id``. */
  const act = async (id: string, what: () => Promise<unknown>) => {
    setBusy(id);
    setError("");
    try {
      await what();
    } catch (e) {
      setError(why(e));
    } finally {
      setBusy("");
    }
  };
  /** One that changes what is saved: the list is read again. */
  const change = (id: string, what: () => Promise<unknown>) =>
    act(id, async () => {
      await what();
      await reload();
      onChanged();
    });
  const test = (s: AdminService) =>
    act(s.id, async () => {
      const result = await serviceApi.test(s.id);
      setTests((now) => ({ ...now, [s.id]: result }));
    });
  const remove = (s: AdminService) => {
    if (!window.confirm(t("svc.confirmRemove", { name: s.name }))) return;
    void change(s.id, () => serviceApi.remove(s.id));
  };
  const close = () => {
    dialog.current?.close();
    onClose();
  };

  return (
    <dialog
      ref={dialog}
      className="svc"
      aria-labelledby="svc-title"
      onCancel={(e) => {
        if (e.target === e.currentTarget) close(); // not the folder browser's, inside it
      }}
    >
      <div className="dlg-head">
        <h2 id="svc-title">
          {editing
            ? t(editing.was ? "svc.title.change" : "svc.title.add", {
                name: editing.was?.name ?? "",
              })
            : t("svc.title")}
        </h2>
      </div>
      {editing ? (
        <Form
          was={editing.was}
          onBack={() => setEditing(null)}
          onSaved={(id, result) => {
            if (result) setTests((now) => ({ ...now, [id]: result }));
            setEditing(null);
            void reload();
            onChanged();
          }}
        />
      ) : (
        <>
          <div className="svc-body">
            {error && (
              <p className="msg bad" role="alert">
                {error}
              </p>
            )}
            {folder && !folder.lasting && <p className="note">{t("svc.notLasting")}</p>}
            {services && !services.length && <p className="blank">{t("svc.none")}</p>}
            <ul className="svc-list">
              {services?.map((s) => (
                <li key={s.id}>
                  <div className="row">
                    <strong>{s.name}</strong>
                    <span className="kind">{s.source.layer.kind.toUpperCase()}</span>
                    <span className="grow" />
                    <button
                      type="button"
                      className="btn small"
                      disabled={busy === s.id}
                      aria-label={t("svc.test.name", { name: s.name })}
                      onClick={() => void test(s)}
                    >
                      {busy === s.id ? t("svc.busy") : t("svc.test")}
                    </button>
                    {(s.source.layer.kind === "wms" || s.source.layer.kind === "wmts") && (
                      <button
                        type="button"
                        className="btn small"
                        aria-label={t("svc.change.name", { name: s.name })}
                        onClick={() => setEditing({ was: s })}
                      >
                        {t("change")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn small danger"
                      aria-label={t("remove", { name: s.name })}
                      onClick={() => remove(s)}
                    >
                      {t("svc.remove")}
                    </button>
                  </div>
                  <span className="hint path">{s.request_url}</span>
                  {!s.terms_acknowledged && (
                    <div className="row">
                      <span className="note">{t("svc.terms.missing")}</span>
                      <button
                        type="button"
                        className="btn small"
                        onClick={() => void change(s.id, () => serviceApi.acknowledge(s.id))}
                      >
                        {t("svc.terms.confirm")}
                      </button>
                    </div>
                  )}
                  {tests[s.id] && <TestResult test={tests[s.id] as ServiceTest} />}
                </li>
              ))}
            </ul>
            <h3>{t("svc.folder")}</h3>
            <div className="chosen">
              {folder?.folder ? (
                <span className="path" title={folder.folder}>
                  {folder.folder}
                </span>
              ) : (
                <span className="unset">{t("not.set")}</span>
              )}
              {folder && !folder.fixed && (
                <button
                  type="button"
                  className="btn small"
                  aria-label={t("svc.folder.pick")}
                  onClick={() => setBrowsing(true)}
                >
                  {folder.folder ? t("change") : t("svc.folder.pick")}
                </button>
              )}
            </div>
            <p className={folder && !folder.folder ? "note" : "hint"}>{t("svc.folder.hint")}</p>
            {heights && (
              <OnlineHeights
                heights={heights}
                noFolder={folder !== null && !folder.folder}
                onChanged={onChanged}
              />
            )}
          </div>
          <div className="dlg-foot">
            <span className="grow" />
            <button type="button" className="btn quiet" onClick={close}>
              {t("search.close")}
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={() => setEditing({ was: undefined })}
            >
              {t("svc.add")}
            </button>
          </div>
        </>
      )}
      {browsing && (
        <FolderBrowser
          purpose="reference"
          start={folder?.folder ?? undefined}
          onPick={([to]) => {
            if (to) void change("", () => serviceApi.setFolder(to));
          }}
          onClose={() => setBrowsing(false)}
        />
      )}
    </dialog>
  );
}

function TextField({
  id,
  label,
  hint,
  ...input
}: { id: string; label: string; hint?: string } & InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div className="field inline">
      <label htmlFor={id}>{label}</label>
      <input id={id} className="text" aria-describedby={hint && `${id}-hint`} {...input} />
      {hint && (
        <span id={`${id}-hint`} className="hint">
          {hint}
        </span>
      )}
    </div>
  );
}

function Form(props: {
  was: AdminService | undefined;
  onBack: () => void;
  onSaved: (id: string, test: ServiceTest | null) => void;
}) {
  const { was } = props;
  const [form, setForm] = useState<ServiceForm>(() => (was ? fromService(was) : emptyForm));
  const [offered, setOffered] = useState<LayersOffered | null>(null);
  const [busy, setBusy] = useState<"" | "layers" | "saving">("");
  const [error, setError] = useState("");
  const set = (patch: Partial<ServiceForm>) => setForm((f) => ({ ...f, ...patch }));
  /** A change to where the service is, or how it is signed in to: its layers are asked for
   *  again. */
  const asked = useRef(0); // which request for layers is the latest
  const reach = (patch: Partial<ServiceForm>) => {
    asked.current += 1; // an answer still on its way is about the service as it was
    setBusy("");
    set(patch);
    setOffered(null);
  };
  const { layer } = form;
  const setLayer = (patch: Partial<ServiceLayer>) => {
    if (layer) set({ layer: { ...layer, ...patch } });
  };

  const readLayers = async () => {
    const f = splitAddress(form); // also when the address field was never left
    setForm(f);
    const bad = problem(f);
    if (bad) return setError(t(bad));
    const n = ++asked.current;
    setBusy("layers");
    setError("");
    try {
      const o = await serviceApi.layers(toConnection(f, was?.source.connection), f.kind, was?.id);
      if (n !== asked.current) return;
      setOffered(o);
      // The layer picked before, when the service still has it; else its first.
      const now = f.layer && o.layers.find((l) => l.name === f.layer?.layer);
      const [first] = o.layers;
      if (f.layer && now) set({ layer: stillOffered(f.kind, f.layer, now, o) });
      else set({ layer: first ? pickLayer(f.kind, first, o) : null });
      if (!first) setError(t("svc.layers.none"));
      setBusy("");
    } catch (e) {
      if (n !== asked.current) return;
      setError(why(e));
      setBusy("");
    }
  };

  const save = async () => {
    const f = splitAddress(form);
    setForm(f);
    const bad = f.name.trim() ? problem(f) : "svc.need.name";
    if (bad || !f.layer) return setError(t(bad ?? "svc.need.layer"));
    setBusy("saving");
    setError("");
    try {
      const body = toService(f, f.layer, was);
      const saved = was ? await serviceApi.change(was.id, body) : await serviceApi.add(body);
      try {
        if (f.terms && !saved.terms_acknowledged) await serviceApi.acknowledge(saved.id);
      } finally {
        props.onSaved(saved.id, saved.test); // it is saved: the list shows what is missing
      }
    } catch (e) {
      setError(why(e));
      setBusy("");
    }
  };

  const at = offered?.layers.find((l) => l.name === layer?.layer);
  const choice = (
    id: string,
    label: string,
    value: string,
    options: readonly (readonly [string, string])[],
    onChange: (v: string) => void,
  ) => (
    <div className="field inline">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, text]) => (
          <option key={v} value={v}>
            {text}
          </option>
        ))}
      </select>
    </div>
  );
  const same = (all: readonly string[]) => all.map((v) => [v, v] as const);

  return (
    <form
      className="svc-form"
      autoComplete="off"
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        void (offered || (was && layer) ? save() : readLayers());
      }}
    >
      <div className="svc-body">
        <TextField
          id="svc-name"
          label={t("svc.name")}
          value={form.name}
          maxLength={100}
          onChange={(e) => set({ name: e.target.value })}
        />
        <Seg
          name="svc-kind"
          label={t("svc.kind")}
          options={["wmts", "wms"] as const}
          value={form.kind}
          text={(k) => k.toUpperCase()}
          onChange={(kind) => reach({ kind, kindPicked: true, layer: null })}
        />
        <TextField
          id="svc-url"
          label={t("svc.url")}
          hint={t("svc.url.hint")}
          type="url"
          value={form.url}
          placeholder="https://maps.example.com/wmts"
          onChange={(e) => {
            const url = e.target.value;
            // Another provider's terms are another matter.
            reach(sameServer(url, form.url) ? { url } : { url, terms: false });
          }}
          onBlur={() => setForm(splitAddress)}
        />
        <TextField
          id="svc-user"
          label={t("signin.name")}
          autoComplete="off"
          value={form.user}
          onChange={(e) => reach({ user: e.target.value })}
        />
        <TextField
          id="svc-password"
          label={t("signin.password")}
          type="password"
          autoComplete="new-password"
          value={form.password}
          onChange={(e) => reach({ password: e.target.value })}
        />
        <TextField
          id="svc-extra"
          label={t("svc.extra")}
          hint={t("svc.extra.hint")}
          autoComplete="off"
          spellCheck={false}
          value={form.extra}
          placeholder="name=value"
          onChange={(e) => reach({ extra: e.target.value })}
        />
        <div className="field inline">
          <span>{t("svc.layer")}</span>
          <div className="row">
            {offered && layer ? (
              <select
                className="grow"
                aria-label={t("svc.layer")}
                value={layer.layer}
                onChange={(e) => {
                  const l = offered.layers.find((x) => x.name === e.target.value);
                  if (l) set({ layer: pickLayer(form.kind, l, offered) });
                }}
              >
                {offered.layers.map((l) => (
                  <option key={l.name} value={l.name}>
                    {l.title && l.title !== l.name ? `${l.title} (${l.name})` : l.name}
                  </option>
                ))}
              </select>
            ) : (
              <span className={layer ? "grow" : "unset"}>{layer?.layer ?? t("not.set")}</span>
            )}
            <button
              type="button"
              className="btn small"
              disabled={busy !== ""}
              onClick={() => void readLayers()}
            >
              {busy === "layers" ? t("svc.layers.busy") : t("svc.layers")}
            </button>
          </div>
        </div>
        {offered && layer && at && (
          <>
            {layer.kind === "wmts" &&
              choice(
                "svc-matrix",
                t("svc.matrix"),
                layer.tile_matrix_set ?? "",
                matrixSets(at, offered).map((s) => [
                  s,
                  `${s} (${(offered.tile_matrix_sets?.[s] ?? "").replace(/^.*:(EPSG)[^:]*:.*?(\w+)$/, "$1:$2")})`,
                ]),
                (tile_matrix_set) => setLayer({ tile_matrix_set }),
              )}
            {layer.kind === "wms" &&
              choice("svc-crs", t("svc.crs"), layer.crs ?? "", same(at.crs ?? []), (crs) =>
                setLayer({ crs }),
              )}
            {choice(
              "svc-format",
              t("svc.format"),
              layer.format ?? "",
              same((layer.kind === "wms" ? offered.formats : at.formats) ?? []),
              (format) => setLayer({ format }),
            )}
            {at.styles.length > 1 &&
              choice(
                "svc-style",
                t("svc.style"),
                layer.style ?? "",
                [["", t("svc.style.default")], ...same(at.styles.filter(Boolean))],
                (style) => setLayer({ style }),
              )}
          </>
        )}
        <label className="check" htmlFor="svc-terms">
          <input
            id="svc-terms"
            type="checkbox"
            checked={form.terms}
            disabled={was?.terms_acknowledged && sameServer(form.url, was.source.connection.url)}
            onChange={(e) => set({ terms: e.target.checked })}
          />
          {t("svc.terms")}
        </label>
        <label className="check" htmlFor="svc-cache">
          <input
            id="svc-cache"
            type="checkbox"
            checked={form.cache}
            onChange={(e) => set({ cache: e.target.checked })}
          />
          {t("svc.cache")}
        </label>
        {error && (
          <p className="msg bad" role="alert">
            {error}
          </p>
        )}
      </div>
      <div className="dlg-foot">
        <span className="grow">{t("svc.secrets")}</span>
        <button type="button" className="btn quiet" onClick={props.onBack}>
          {t("browser.cancel")}
        </button>
        <button
          type="button"
          className="btn primary"
          disabled={busy !== "" || !layer}
          onClick={() => void save()}
        >
          {busy === "saving" ? t("svc.saving") : t("svc.save")}
        </button>
      </div>
    </form>
  );
}
