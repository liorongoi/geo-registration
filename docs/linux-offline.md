# georeg on one Linux machine, with no internet

One package holds everything: the web app, the database, the processing, the matcher weights
and CUDA. The machine downloads nothing. Several people can use it from their own
computers, each with a sign-in. Only a site with several processing machines needs
[the containers](install-linux.md).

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
check itself and stops if something fails. It then asks:

- whether people should open georeg from their own computers (`--shared` or `--local`);
- which port georeg's page gets. It lists ports that are free now, and you can type another
  from 7000 to 65535 (`--port N`);
- when people sign in, the administrator's password, and whether to open the port in the
  machine's firewall (firewalld).

`--yes` asks nothing, for scripts: this machine only, on port 8420, or as it was before.
`--help` lists the options.

| Needs | |
|---|---|
| System | Linux on x86-64, systemd, glibc 2.28 or later: Red Hat or Rocky 8, Ubuntu 20.04, Debian 10, or newer |
| Memory | 8 GB at least, 48 to 64 GB recommended |
| Disk | about 7 GB for the programs (twice that during an upgrade), plus the data |
| GPU | optional: NVIDIA (such as the L40S) with driver 580 or later |

georeg starts with the machine.

**For this machine only**, it answers at `http://127.0.0.1:8420/`, or the port you chose, with
no sign-in: anyone with an account on the machine can open it. From another computer, run
`ssh -L 8420:127.0.0.1:8420 NAME@MACHINE` and open the same address there.

**For several people**, it answers at `https://MACHINE:8420/`. The installer prints the
addresses that work.

1. Open one and sign in as `georeg-admin`, with the password you typed at the install.
2. Press **Users** and add each person with a first password. They change it with **Change
   password**. Each sees their own jobs; administrators see everyone's.

The browser warns the first time, because georeg made its certificate itself. Compare the
fingerprint the installer printed before you go on. To have no warning, ask your organisation
for a certificate for the machine's name and give it:
`sudo ./install.sh --shared --cert FILE --cert-key FILE` (both PEM, the key with no password).
If people type a name the machine does not know itself, add `--host-name NAME`.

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
| Let other people in, or stop it | run `install.sh` again and answer yes or no (`--shared`, `--local`) |
| New password for `georeg-admin` | sign in and press Change password; forgotten: `sudo ./install.sh --shared --new-admin-password` |
| The machine got a new address, or runs for a year | `systemctl restart georeg`: it puts the address in its certificate, and renews it |
| Upgrade | unpack the newer package and run its `install.sh` |
| See the log | `journalctl -u georeg -u georeg-postgres` |
| Stop, start | `systemctl stop georeg georeg-postgres`, `systemctl start georeg-postgres georeg` |
| Back up | stop both, copy the data folder (`/var/lib/georeg`), start both |
| Uninstall, keep the data | `sudo /opt/georeg/uninstall.sh` |
| Uninstall, delete the data | `sudo /opt/georeg/uninstall.sh --purge` |

For your own account's install, leave out `sudo`, write `systemctl --user` and
`journalctl --user`, and use `~/.local/opt/georeg` and `~/.local/share/georeg-data`.
Uninstalling never touches your image folders.
