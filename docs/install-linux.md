# Installing georeg on Linux (the containers)

This is for a site with several machines. One Linux machine that does everything, with
several users or one, needs no containers: see [linux-offline.md](linux-offline.md).

[The decision guide](decision-guide.md) says which role a machine takes. On Linux each
role is a rootless Podman container, run by the systemd of a site service account (a
Quadlet unit in that account's `~/.config/containers/systemd`). `georeg-setup-linux.py`,
in the air-gapped bundle's `linux/` folder, sets it up. It needs only the host's `python3`
(3.9 or later) and Podman 4.5 or later; RHEL 9.3 and later have both.

The set-up asks for no root and refuses to run as root. The containers' user is the
service account (`--userns keep-id`): the secrets, the cache and the shares are that
account's own, and no other host account has any part in it.

## Before you start

The site's administrators do this once per host. Each step is one that needs root
anyway:

- **A service account**, as `useradd georeg`. RHEL 9 gives it the subordinate IDs
  rootless Podman needs (`/etc/subuid`, `/etc/subgid`). If its policy does not let the
  account turn lingering on itself, also run `loginctl enable-linger georeg`.
- **The shares** are mounted where the services will see them (as `/srv/inputs`), and
  the account may read them (and write the outputs). On SELinux hosts, a share on NFS
  needs `setsebool -P virt_use_nfs 1`; a local folder needs the `container_file_t` label
  (`chcon -R -t container_file_t /srv/inputs`, or `semanage fcontext`).
- **A GPU worker** has the NVIDIA driver and the NVIDIA container toolkit, with its CDI
  specification written: `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- **The coordinator** has a database: the site's PostgreSQL, or Patroni's HAProxy
  (`deploy/linux/patroni`), as `user@host:port/database`, and that user's password in a
  file the account can read. NGINX in front of it passes the web app to port 8000 and
  workers' gRPC (`grpc_pass`) to port 50051 (rootless: ports 1024 and up). Let only the
  NGINX servers reach those ports (`firewall-cmd`).
- **The images** are in the site's registry: the bundle's `images.txt`, pushed the way
  [deploy/airgap/README.md](../deploy/airgap/README.md) shows. If the registry needs a
  sign-in, run `podman login` as the account.

## Run it

Log in as the service account itself, over SSH or with `machinectl shell georeg@`, so
that `systemctl --user` reaches its session (`sudo -u` does not). Then run:

```sh
python3 georeg-setup-linux.py
```

It asks for the role, the registry and the version, then what that role needs, in the
decision guide's order. Every question is also a flag (`--help` lists them). With `--yes`
it asks nothing, for scripted installs:

```sh
python3 georeg-setup-linux.py --yes --role worker \
    --image-registry registry.site.example:5000/georeg --version 1.0.0 \
    --coordinator https://georeg.site.example --token-file ~/worker-token.txt \
    --ca-file ~/site-ca.pem --root inputs=/srv/inputs --root outputs=/srv/outputs
```

A coordinator also gives:

- `--dsn` and `--password-file`;
- `--trusted-proxy` for each NGINX server;
- `--public-host`;
- `--ad-config`, or `--set-admin-password` to set the local administrator's password first.

Role `both` is a coordinator that also processes.

## What it does

1. Copies the secrets it was given into a new folder beside `~/.config/georeg/secrets`
   (the account's alone, 0700). It keeps the secrets it was not given, and makes the
   coordinator's map-service key the first time.
2. Runs the install checks (`georeg check`) in the service's own image, with the same
   mounts, GPUs, user mapping and arguments the service will have.
3. If they pass, it puts the secrets in place and writes
   `~/.config/containers/systemd/georeg-<role>.container`. It then turns lingering on, so
   the service starts at boot whether or not anyone is logged in, reloads systemd and
   restarts the service. If a check fails, it changes nothing and says what to fix.
   `--checks warn` installs anyway.

Run it again to upgrade (a new `--version`) or to change a setting. It keeps the secrets,
and the coordinator's key, that it is not given.

## Afterwards

As the account:

```sh
systemctl --user status georeg-worker          # or georeg-coordinator
journalctl --user -u georeg-worker -f          # its log, one JSON object a line
```

Before maintenance of a host (an update, a reboot), run `systemctl --user stop
georeg-worker`. The worker finishes the task it is running (up to 2 minutes), then stops.

To remove a role, run `systemctl --user stop georeg-<role>`, delete its `.container`
file, and run `systemctl --user daemon-reload`. `~/.config/georeg` keeps the secrets
until you delete it.
