# Running georeg on Windows: updates, logs and antivirus

This page is for the administrators of a site's Windows machines, after the MSI has
installed georeg ([the decision guide](decision-guide.md)). The MSI installs to
`C:\Program Files\georeg` and keeps its data in `C:\ProgramData\georeg`. The steps below
use those default locations.

## Before Windows Update: drain the worker

A worker that is stopped in the middle of a task loses that step. The task goes back to
the queue only when its lease runs out, and a reboot gives a service only a few seconds
to stop. So before a host updates, drain its worker. The worker finishes the tasks it is
running, takes no new ones, and stops:

```powershell
& "C:\Program Files\georeg\python\python.exe" -I -m georeg.cli drain `
    "C:\ProgramData\georeg\control\drain" --timeout 3600
```

The command returns when the worker has stopped, with exit code 0. If the tasks still
run after `--timeout` seconds, it returns 2. You can then wait longer, or stop the
service; its tasks then go back to the queue.

Once the worker is drained, the `georeg-worker` service is stopped. Let Windows Update
install and reboot. The service starts again at boot and works as before. If no reboot
was needed, run `Start-Service georeg-worker`.

A drain asked while the service is restarting or stopped waits for it: the worker that
starts next stops at once, and the command returns then. To cancel a request no worker
has answered, delete `C:\ProgramData\georeg\control\drain`.

To make this part of the site's maintenance window, run the same command from the task
or script that starts the window (Task Scheduler, or SCCM/Intune's pre-deployment step).

A coordinator machine (`ROLE=coordinator`) runs its workers inside the coordinator
service and has no drain file. Plan its updates for a quiet time. Any task it is running
goes back to the queue when its lease runs out.

Workers on Linux (`systemctl --user stop georeg-worker`) and in OpenShift (a pod's
SIGTERM) finish their running tasks when they are stopped, as long as those tasks end
within the stop timeout (2 minutes).

## The Event Log

Each georeg service writes its full log, one JSON object a line, under
`C:\ProgramData\georeg\logs`. Its warnings and errors also go to the Windows
**Application** log, under the source **georeg**, with event ID 1000. Each event names
the module and the message. When a task was running, it also names that task's job,
image and kind, and an error includes its traceback. Find them in Event Viewer
(Windows Logs > Application, filtered by source `georeg`), with Windows Event Forwarding,
or with the site's monitoring:

```powershell
Get-WinEvent -FilterHashtable @{LogName='Application'; ProviderName='georeg'} -MaxEvents 20
```

The MSI registers the source. It uses .NET's `EventLogMessages.dll` as the message file,
so the events need no message file from georeg. Service starts, stops and crashes are
also in the **System** log, under the Service Control Manager.

## Antivirus exclusions

georeg reads and writes large rasters and keeps a PostgreSQL database. When on-access
scanning covers these folders, the scanning slows georeg down and can lock its files
mid-write. The exclusions below are what we recommend. **The site's security team
decides** whether to apply them. By default the MSI adds none. Apply them through the
site's antivirus management (for Microsoft Defender, Group Policy or Intune), or on one
machine:

| Folder or process                          | Why                                             |
|--------------------------------------------|-------------------------------------------------|
| `C:\ProgramData\georeg\pgdata`             | PostgreSQL's data (coordinator); PostgreSQL's own advice |
| `C:\ProgramData\georeg\numba`              | compiled code caches, rewritten on upgrade        |
| `C:\ProgramData\georeg\cache`              | a remote worker's copies of inputs (`CACHEGB`) |
| the output folders on the shares (`ROOTS`) | large rasters written in parts, then renamed    |
| `C:\Program Files\georeg\pgsql\bin\postgres.exe` | the database process (coordinator)        |

```powershell
# Microsoft Defender, on one machine (run as an administrator)
Add-MpPreference -ExclusionPath "C:\ProgramData\georeg\pgdata", `
    "C:\ProgramData\georeg\numba", "C:\ProgramData\georeg\cache"
Add-MpPreference -ExclusionProcess "C:\Program Files\georeg\pgsql\bin\postgres.exe"
```

Keep scanning the input shares, where images arrive from outside, and
`C:\Program Files\georeg` itself.

Or let the MSI add them, for this machine's own folders and, on a coordinator,
`postgres.exe` (not the shares):

```powershell
msiexec /i georeg.msi /qn ... AVEXCLUSIONS=1
```

An upgrade keeps `AVEXCLUSIONS=1`; `AVEXCLUSIONS=0` removes them once (it is not kept,
so exclusions you add by hand later stay), and so does uninstalling, or an install that
fails and rolls back. If
Defender is not there, or the site's policy does not let local settings change it, the
install goes on and its log says the exclusions were not added. Check with
`Get-MpPreference | Select-Object ExclusionPath, ExclusionProcess`.

## The per-user install

`georeg-<version>-user-setup.exe` (ADR 0020) is another package, for one person on one PC.
It needs no administrator. The sections above are about the MSI and do not apply to it.

| What                              | Where                                                  |
|-----------------------------------|--------------------------------------------------------|
| The programs                      | `%LOCALAPPDATA%\Programs\georeg` (or the folder chosen) |
| The database, settings and secrets | `%LOCALAPPDATA%\georeg`                               |
| The logs                          | `%LOCALAPPDATA%\georeg\logs` (the window's **Logs** button) |
| Images and results                | the work folder chosen, and those added in the web app (**Browse this PC**, **Add a folder**) or with the window's **Folders...** |

- **Silent install:** `georeg-<version>-user-setup.exe /S /WORK=D:\images`. Add
  `/D=<folder>` last for another install folder.
- **Upgrade:** run the newer setup. It stops georeg, keeps the jobs and settings, and
  replaces the programs.
- **Uninstall:** Settings > Apps > georeg (this user). It keeps `%LOCALAPPDATA%\georeg` and
  the work folder; delete them by hand if they are not wanted.
- **The port:** the one chosen in the installer, which lists only ports that are free then
  (8420 first) and warns of a typed one that is taken; or the next free one
  when something else uses it as georeg starts. The window shows the address, and its
  **Port...** button changes the port. Silent: `/PORT=8620`. A new port is a new address for
  the browser, so the name, theme and unsent mission it kept for the old one start afresh;
  jobs, folders and map services are georeg's own and stay.
- **"Windows protected your PC":** SmartScreen shows this for a setup that is not signed:
  **More info**, then **Run anyway**. A site whose policy (AppLocker, WDAC) lets no program
  run from a user's folder blocks this install; only the site's IT can allow it.
- **Other users of the same PC** (a Remote Desktop server): the page has no sign-in, so
  anyone signed in to that PC can open it. Use the MSI with sign-in there.
