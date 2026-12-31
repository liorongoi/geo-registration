// georeg's own user accounts, for a server with no company directory (ADR 0022): an
// administrator adds, changes and removes them, and everyone changes their own password.
import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { ApiError, authApi, MIN_PASSWORD, userApi, why, type Account } from "../api";
import { t } from "../i18n";
import { TextField } from "./TextField";

function Dialog(props: { title: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => dialog.current?.showModal(), []);
  return (
    <dialog ref={dialog} className="svc" aria-labelledby="users-title" onCancel={props.onClose}>
      <div className="dlg-head">
        <h2 id="users-title">{props.title}</h2>
      </div>
      {props.children}
    </dialog>
  );
}

function Failed({ error }: { error: string }) {
  if (!error) return null;
  return (
    <p className="msg bad" role="alert">
      {error}
    </p>
  );
}

/** A form of the dialog: ``save`` does the work, and its failure is shown. */
function Form(props: {
  save: () => Promise<unknown>;
  ready: boolean;
  go: string;
  back: string;
  onBack: () => void;
  children: ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    props.save().catch((err: unknown) => {
      setError(why(err));
      setBusy(false);
    });
  };
  return (
    <form className="svc-form" autoComplete="off" onSubmit={submit}>
      <div className="svc-body">
        {props.children}
        <Failed error={error} />
      </div>
      <div className="dlg-foot">
        <span className="grow" />
        <button type="button" className="btn quiet" onClick={props.onBack}>
          {props.back}
        </button>
        <button type="submit" className="btn primary" disabled={busy || !props.ready}>
          {props.go}
        </button>
      </div>
    </form>
  );
}

const NOBODY = { name: "", display: "", password: "", admin: false };

function AddUser({ onBack, onSaved }: { onBack: () => void; onSaved: () => Promise<unknown> }) {
  const [who, setWho] = useState(NOBODY);
  const set = (patch: Partial<typeof NOBODY>) => setWho((w) => ({ ...w, ...patch }));
  // A removed user had this name: whoever gets it gets their jobs, so the administrator
  // says that it is the same person.
  const [before, setBefore] = useState("");
  const [again, setAgain] = useState(false);
  const add = () =>
    userApi.add({ ...who, display: who.display.trim(), again: again && before === who.name });
  return (
    <Form
      save={() =>
        add().then(onSaved, (err: unknown) => {
          if (err instanceof ApiError && err.status === 410) setBefore(who.name);
          throw err;
        })
      }
      ready={!!who.name && !!who.display.trim() && who.password.length >= MIN_PASSWORD}
      go={t("users.add")}
      back={t("users.back")}
      onBack={onBack}
    >
      <TextField
        id="user-name"
        label={t("users.name")}
        hint={t("users.name.hint")}
        value={who.name}
        maxLength={64}
        autoComplete="off"
        spellCheck={false}
        autoFocus
        onChange={(e) => set({ name: e.target.value.trim().toLowerCase() })}
      />
      <TextField
        id="user-display"
        label={t("users.display")}
        value={who.display}
        maxLength={80}
        autoComplete="off"
        onChange={(e) => set({ display: e.target.value })}
      />
      <TextField
        id="user-password"
        label={t("users.password")}
        hint={t("users.password.hint", { n: MIN_PASSWORD })}
        type="password"
        value={who.password}
        maxLength={256}
        autoComplete="new-password"
        onChange={(e) => set({ password: e.target.value })}
      />
      <label className="check">
        <input
          type="checkbox"
          checked={who.admin}
          onChange={(e) => set({ admin: e.target.checked })}
        />
        <span>{t("users.admin")}</span>
      </label>
      {before !== "" && before === who.name && (
        <label className="check">
          <input type="checkbox" checked={again} onChange={(e) => setAgain(e.target.checked)} />
          <span>{t("users.again", { name: before })}</span>
        </label>
      )}
    </Form>
  );
}

function ResetPassword(props: {
  user: Account;
  onBack: () => void;
  onSaved: () => Promise<unknown>;
}) {
  const [password, setPassword] = useState("");
  return (
    <Form
      save={() => userApi.change(props.user.name, { password }).then(props.onSaved)}
      ready={password.length >= MIN_PASSWORD}
      go={t("password.save")}
      back={t("users.back")}
      onBack={props.onBack}
    >
      <TextField
        id="user-password"
        label={t("password.new")}
        hint={t("users.password.hint", { n: MIN_PASSWORD })}
        type="password"
        value={password}
        maxLength={256}
        autoComplete="new-password"
        autoFocus
        onChange={(e) => setPassword(e.target.value)}
      />
    </Form>
  );
}

/** The Users screen; ``me`` is the signed-in administrator, who cannot change themselves. */
export function Users({ me, onClose }: { me: string; onClose: () => void }) {
  const [users, setUsers] = useState<Account[] | null>(null);
  const [open, setOpen] = useState<"add" | Account | null>(null);
  const [error, setError] = useState("");
  const reload = useCallback(() => userApi.list().then(setUsers, (e) => setError(why(e))), []);
  useEffect(() => {
    void reload();
  }, [reload]);
  const saved = () => {
    setOpen(null);
    return reload();
  };
  const act = (what: Promise<unknown>) => {
    setError("");
    what.then(reload, (e) => setError(why(e)));
  };
  const back = () => setOpen(null);

  if (open === "add")
    return (
      <Dialog key="add" title={t("users.add")} onClose={onClose}>
        <AddUser onBack={back} onSaved={saved} />
      </Dialog>
    );
  if (open)
    return (
      <Dialog key="reset" title={t("users.reset.title", { name: open.display })} onClose={onClose}>
        <ResetPassword user={open} onBack={back} onSaved={saved} />
      </Dialog>
    );
  return (
    <Dialog key="list" title={t("users.title")} onClose={onClose}>
      <div className="svc-body">
        <Failed error={error} />
        {users && !users.length && <p className="blank">{t("users.none")}</p>}
        <ul className="svc-list">
          {users?.map((u) => (
            <li key={u.name}>
              <div className="row">
                <strong>{u.display}</strong>
                <span className="hint">{u.name}</span>
                {u.admin && <span className="kind">{t("signin.admin")}</span>}
                <span className="grow" />
                {u.name === me ? (
                  <span className="hint">{t("users.you")}</span>
                ) : (
                  <>
                    <button
                      type="button"
                      className="btn small"
                      aria-label={t("users.reset.name", { name: u.display })}
                      onClick={() => setOpen(u)}
                    >
                      {t("users.reset")}
                    </button>
                    <button
                      type="button"
                      className="btn small"
                      aria-label={t(u.admin ? "users.notAdmin.name" : "users.makeAdmin.name", {
                        name: u.display,
                      })}
                      onClick={() => act(userApi.change(u.name, { admin: !u.admin }))}
                    >
                      {t(u.admin ? "users.notAdmin" : "users.makeAdmin")}
                    </button>
                    <button
                      type="button"
                      className="btn small danger"
                      aria-label={t("remove", { name: u.display })}
                      onClick={() => {
                        if (window.confirm(t("users.confirmRemove", { name: u.display })))
                          act(userApi.remove(u.name));
                      }}
                    >
                      {t("users.remove")}
                    </button>
                  </>
                )}
              </div>
            </li>
          ))}
        </ul>
      </div>
      <div className="dlg-foot">
        <span className="grow" />
        <button type="button" className="btn quiet" onClick={onClose}>
          {t("search.close")}
        </button>
        <button type="button" className="btn primary" onClick={() => setOpen("add")}>
          {t("users.add")}
        </button>
      </div>
    </Dialog>
  );
}

export function ChangePassword({ onClose }: { onClose: () => void }) {
  const [old, setOld] = useState("");
  const [now, setNow] = useState("");
  const [again, setAgain] = useState("");
  const [done, setDone] = useState(false);
  const differ = again !== "" && !now.startsWith(again) && again !== now;
  if (done)
    return (
      <Dialog title={t("password.change")} onClose={onClose}>
        <div className="svc-body">
          <p className="msg ok" role="status">
            {t("password.done")}
          </p>
        </div>
        <div className="dlg-foot">
          <span className="grow" />
          <button type="button" className="btn primary" onClick={onClose}>
            {t("search.close")}
          </button>
        </div>
      </Dialog>
    );
  const field = (
    id: string,
    label: string,
    value: string,
    set: (v: string) => void,
    hint?: string,
  ) => (
    <TextField
      id={id}
      label={label}
      {...(hint ? { hint } : {})}
      type="password"
      value={value}
      maxLength={256}
      autoComplete={id === "password-old" ? "current-password" : "new-password"}
      onChange={(e) => set(e.target.value)}
    />
  );
  return (
    <Dialog title={t("password.change")} onClose={onClose}>
      <Form
        save={() => authApi.password(old, now).then(() => setDone(true))}
        ready={!!old && now.length >= MIN_PASSWORD && again === now}
        go={t("password.save")}
        back={t("search.close")}
        onBack={onClose}
      >
        {field("password-old", t("password.old"), old, setOld)}
        {field(
          "password-new",
          t("password.new"),
          now,
          setNow,
          t("password.hint", { n: MIN_PASSWORD }),
        )}
        {field("password-again", t("password.again"), again, setAgain)}
        {differ && <p className="note">{t("password.differ")}</p>}
      </Form>
    </Dialog>
  );
}
