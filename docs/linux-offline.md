# georeg on one Linux machine, with no internet

One package holds everything: the web app, the database, the processing, the matcher weights
and CUDA. The machine downloads nothing. For a site with sign-in, several users or worker
machines, use [the containers](install-linux.md) instead.

## Get the package

Either take `georeg-<version>-linux-x86_64.tar` from the newest successful run of the
[Linux package workflow](https://github.com/liorongoi/geo-registration/actions/workflows/linux-package.yml)
(under Artifacts), or make it on a connected Linux machine with uv, Node 22 and git:

```sh
git pull
packaging/linux/build.sh      # downloads everything, writes build/linux/georeg-....tar
```

Carry it over with its `.sha256` file, then:

```sh
sha256sum -c georeg-*.tar.sha256
tar -xf georeg-*.tar && cd georeg-*/
```

## Check, install

```sh
sudo ./check.sh                                  # changes nothing; says what to fix
sudo ./install.sh --folder images=/srv/images    # for the whole machine
```

Without `sudo`, both work for your own account alone and need no root. `install.sh` runs the
check itself and stops if something fails. It then asks which port georeg's page gets: it
lists ports that are free now, and you can type another from 7000 to 65535. `--port N` gives
the port without the question. `--yes` asks nothing, for scripts (port 8420, or the one kept
from before); `--help` lists the options.

| Needs | |
|---|---|
| System | Linux on x86-64, systemd, glibc 2.28 or later: Red Hat or Rocky 8, Ubuntu 20.04, Debian 10, or newer |
| Memory | 8 GB at least, 48 to 64 GB recommended |
| Disk | about 7 GB for the programs (twice that during an upgrade), plus the data |
| GPU | optional: NVIDIA (such as the L40S) with driver 580 or later |

georeg then answers at `http://127.0.0.1:8420/`, or the port you chose, on that machine, starts with it, and has no
sign-in: anyone with an account on the machine can open it. From another computer, run
`ssh -L 8420:127.0.0.1:8420 NAME@MACHINE` and open the same address there.

On a machine with an NVIDIA GPU, georeg never falls back to the processor alone. Without a
working driver `install.sh` stops, and at each start the service first makes the driver's
device files and tests that CUDA works: if it does not, georeg does not start, tries again
every 10 seconds, and its log says why. When the log shows `GPU: CUDA uses NVIDIA L40S`, the
matching runs on the GPU. Reading, adjusting and writing images use the processor by design.

The `georeg` account must be able to read the folders, and to write where results go. The
installer tests that it can read them.

## Afterwards

| To | Do |
|---|---|
| Add a folder, change the port | run `install.sh` again: it asks for the port; `--folder` adds a folder |
| Upgrade | unpack the newer package and run its `install.sh` |
| See the log | `journalctl -u georeg -u georeg-postgres` |
| Stop, start | `systemctl stop georeg georeg-postgres`, `systemctl start georeg-postgres georeg` |
| Back up | stop both, copy the data folder (`/var/lib/georeg`), start both |
| Uninstall, keep the data | `sudo /opt/georeg/uninstall.sh` |
| Uninstall, delete the data | `sudo /opt/georeg/uninstall.sh --purge` |

For your own account's install, leave out `sudo`, write `systemctl --user` and
`journalctl --user`, and use `~/.local/opt/georeg` and `~/.local/share/georeg-data`.
Uninstalling never touches your image folders.
