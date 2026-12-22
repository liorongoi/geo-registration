# 20. A per-user Windows installer that needs no administrator

Date: 2026-12-21 · Status: proposed

## Context

The MSI (ADR 0007) is for a site's IT: it registers Windows services, needs an administrator
and has no screens, so a user who double-clicks it sees nothing happen. Lior asked (21 Dec)
for a Windows installer that does everything on one computer without admin permissions.

Without an administrator there are no Windows services, no Program Files, no Event Log
source, no firewall rule and no Visual C++ redistributable.

## Decision

- **A second package from the same bundle.** `build.ps1` stages once and builds both the MSI
  and `georeg-<version>-user-setup.exe`. The MSI stays the package for sites.
- **NSIS** builds it: a wizard with a folder page for the user's images, `requestedExecutionLevel`
  of the user, and one file. It is free for commercial use. Inno Setup asks commercial users
  to buy a licence. A per-user MSI is often blocked by policy, and WiX needs a registry key
  path for each of the bundle's files there.
- **A window instead of services** (`georeg.deploy.desktop`, Tk from the bundled Python). It
  starts PostgreSQL and `georeg serve --workers auto` as the user, opens the browser when
  the page answers, and stops both when it is closed. One runs per user. A Windows job object
  ends the coordinator if the window dies, and the next start takes over a database left
  running.
- **Only localhost**, so no firewall question. The ports move on when they are taken.
- **The user chooses the page's port** (Lior, 22 Dec: other programs on the PC needed 8000), in
  the installer or later in the window. The usual one is 8420, not 8000.
- **Folders are added in the web app, through Windows' own file window** (Lior, 22 Dec: an
  empty work folder left no way to add images). `georeg serve --own-folders FILE` opens the
  window on the PC's screen (`georeg.own_folders`); what the user picks there becomes a
  storage root at once and is kept in FILE. The page itself cannot name or list any other
  folder. A site's server has no such option: it is refused together with sign-in.
- **The C++ runtime goes beside the programs** (Microsoft allows app-local copies), in the
  MSI too, which had relied on the machine having it.
- **Nothing outside the user's profile and HKCU.** The data folder keeps the profile's
  access: the user, SYSTEM and Administrators.
- **CI installs it as a standard user with a Hebrew name** (`check-user-setup.ps1`), starts
  it, starts it again, upgrades it while it runs, and uninstalls it. PostgreSQL's programs
  read paths in the system's 8-bit code page, so they get the short (8.3) names of folders
  it cannot write.

## Consequences

- georeg runs only while the user is signed in and its window is open. Stopping it returns
  running tasks to the queue, and they go on at the next start.
- No sign-in, as for any coordinator that listens on localhost only: other users of the same
  PC can open the page (threat model).
- CPU PyTorch, as in the MSI. CUDA's libraries would take the setup past NSIS's 2 GB.
- Unsigned until there is a certificate (ADR 0007): SmartScreen warns, and AppLocker or WDAC
  can forbid programs in a user's folder. No installer can work around such a policy.
- A disk with no 8.3 names and a user name outside the system's code page cannot hold the
  database: the set-up stops and says so.
