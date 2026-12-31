# 22. Several users on the offline Linux package, with no containers

Date: 2026-12-31 · Status: proposed

## Context

The offline Linux package (ADR 0021) served one machine, with no sign-in. Several users needed
the containers, a PostgreSQL of the site's own, an NGINX and Active Directory. Lior decided
(31 Dec): several people use georeg from their own computers, and there are to be no
containers of any kind.

## Decision

- **One question in `install.sh`**: should people open georeg from their own computers? No
  keeps ADR 0021's install. Yes makes it *shared*. `--shared` and `--local` answer it.
- **georeg's own accounts**, in `users.json` beside the local administrator's hash, as scrypt
  hashes. An administrator adds, changes and removes them on the web app's Users screen, and
  each user changes their own password there. They need nothing else on the site. A user who is
  removed, or whose password or rights are changed, is signed out at once. Jobs belong to a
  name, so a removed user's name goes only to the same person: the administrator confirms it.
- **TLS in georeg itself** (uvicorn, `--tls-cert`, `--tls-key`), so there is no NGINX to
  install. georeg refuses to listen beyond the machine without both sign-in and encryption.
- **A certificate of its own unless the site gives one.** It is self-signed (P-256, 825 days,
  not a certificate authority) and names the machine's names and addresses and any
  `--host-name`. It is made again at a start when a name is new or a year is left.
  `install.sh` prints its SHA-256 fingerprint. `--cert` and `--cert-key` take the site's own.
- **The administrator's password is asked for at the install**, typed twice, and goes through
  a pipe, never a command line. `install.sh` sets it before it opens the page.
- **firewalld**: `install.sh` asks, then opens the port. It remembers the port it opened and
  closes only that one, when the port changes or georeg goes back to local or is removed.

## Consequences

- Browsers warn until georeg's own certificate is trusted on each computer. Only a certificate
  from the site avoids that.
- Any address of the machine is accepted while it runs, as it may change (DHCP). The
  certificate names a new one after `systemctl restart georeg`.
- georeg must restart once a year at least, for its own certificate to be made in time.
- Active Directory stays with `georeg serve --ad-config`: the package does not ask for it.
  The two are not used together.
- Other firewalls than firewalld are the site's to open.
- Uvicorn faces the site's network with no proxy in front. A flood of requests is not held off
  as an NGINX would.
