// The sign-in screen (SRS NFR-SEC-001): the user's AD name and password, or
// those of georeg's own account (`own`).
import { useState, type FormEvent } from "react";
import { authApi, why, type Me } from "../api";
import { t } from "../i18n";

interface Props {
  own?: boolean;
  onIn: (user: NonNullable<Me["user"]>) => void;
}

export function SignIn({ own = false, onIn }: Props) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setFailed(null);
    authApi.login(name.trim(), password).then(onIn, (err: unknown) => {
      setFailed(why(err));
      setPassword("");
      setBusy(false);
    });
  };

  return (
    <main className="signin">
      <form onSubmit={submit} aria-labelledby="signin-title">
        <h1 id="signin-title">{t("app.title")}</h1>
        <p>{t(own ? "signin.intro.own" : "signin.intro")}</p>
        <label htmlFor="signin-name">{t("signin.name")}</label>
        <input
          id="signin-name"
          value={name}
          autoComplete="username"
          autoFocus
          required
          onChange={(e) => setName(e.target.value)}
        />
        <label htmlFor="signin-password">{t("signin.password")}</label>
        <input
          id="signin-password"
          type="password"
          value={password}
          autoComplete="current-password"
          required
          onChange={(e) => setPassword(e.target.value)}
        />
        {failed && (
          <p className="msg bad" role="alert">
            {failed}
          </p>
        )}
        <button type="submit" className="btn primary" disabled={busy || !name || !password}>
          {t(busy ? "signin.busy" : "signin.go")}
        </button>
      </form>
    </main>
  );
}
