// Asks for a sign-in when the server wants one, and again when the session ends.
import { useEffect, useState } from "react";
import { App } from "./App";
import { authApi, SIGNED_OUT, type Me } from "./api";
import { SignIn } from "./components/SignIn";

export function Gate() {
  const [me, setMe] = useState<Me | null>(null);
  useEffect(() => {
    // Unreachable: show the app, which says the server cannot be reached.
    authApi.me().then(setMe, () => setMe({ sign_in: false, user: null }));
    const out = () => setMe((m) => (m?.sign_in ? { ...m, user: null } : m));
    window.addEventListener(SIGNED_OUT, out);
    return () => window.removeEventListener(SIGNED_OUT, out);
  }, []);
  if (me === null) return null;
  if (me.sign_in && !me.user)
    return <SignIn own={!!me.accounts} onIn={(user) => setMe({ ...me, user })} />;
  return (
    <App
      user={me.user}
      accounts={!!me.accounts}
      onSignOut={() => {
        void authApi.logout().finally(() => window.dispatchEvent(new Event(SIGNED_OUT)));
      }}
    />
  );
}
