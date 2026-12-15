# Installing georeg on Linux (the containers)

[The decision guide](decision-guide.md) says which role a machine takes. On Linux each
role is a Podman container run by systemd (a Quadlet unit in `/etc/containers/systemd`),
set up by `georeg-setup-linux.py` from the air-gapped bundle's `linux/` folder. It needs
only the host's `python3` (3.9 or later) and Podman 4.5 or later (RHEL 9.3 and later have both).

## Before you start

- **The images** are in the site's registry: the bundle's `images.txt`, pushed the way
  [deploy/airgap/README.md](../deploy/airgap/README.md) shows. `podman login` to it if it
  needs a sign-in.
- **The shares** are mounted on the host where the services will see them (as
  `/srv/inputs`). On SELinux hosts, a share on NFS needs
  `setsebool -P virt_use_nfs 1`; a local folder needs the `container_file_t` label
  (`chcon -R -t container_file_t /srv/inputs`, or `semanage fcontext`).
- **A GPU worker** has the NVIDIA driver and the NVIDIA container toolkit, with its CDI
  specification written: `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- **The coordinator** has a database: the site's PostgreSQL, or Patroni's HAProxy
  (`deploy/linux/patroni`), as `user@host:port/database`, and that user's password in a
  file. NGINX in front of it passes the web app to port 8000 and workers' gRPC
  (`grpc_pass`) to port 50051. Let only the NGINX servers reach those ports
  (`firewall-cmd`).

## Run it

As root, on each machine:

```sh
sudo python3 georeg-setup-linux.py
```

It asks for the role, the registry and version, then what that role needs, in the
decision guide's order. Every question is also a flag (`--help` lists them); with `--yes`
it asks nothing, for scripted installs:

```sh
sudo python3 georeg-setup-linux.py --yes --role worker \
    --image-registry registry.site.example:5000/georeg --version 1.0.0 \
    --coordinator https://georeg.site.example --token-file /root/worker-token.txt \
    --ca-file /root/site-ca.pem --root inputs=/srv/inputs --root outputs=/srv/outputs
```

A coordinator gives `--dsn`, `--password-file`, `--trusted-proxy` (each NGINX server),
`--public-host`, and `--ad-config` (or `--set-admin-password` to set the local
administrator's password first). Role `both` is a coordinator that also processes.

## What it does

1. Copies the secrets it was given into a new folder beside `/etc/georeg/secrets`
   (root's, readable by group 0, which the containers run in), keeping the ones it was not given, and makes
   the coordinator's map-service key once.
2. Runs the install checks (`georeg check`) in the service's own image, with the same
   mounts, GPUs and arguments the service will have.
3. If they pass: puts the secrets in place, writes
   `/etc/containers/systemd/georeg-<role>.container`, reloads systemd and restarts the
   service. If one fails it changes nothing and says what to fix; `--checks warn`
   installs anyway.

Run it again to upgrade (a new `--version`) or to change a setting: it keeps the secrets,
and the coordinator's key, that it is not given.

## Afterwards

```sh
systemctl status georeg-worker          # or georeg-coordinator
journalctl -u georeg-worker -f          # its log, one JSON object a line
```

Before maintenance of a host (an update, a reboot): `systemctl stop georeg-worker`
lets the worker finish the task it is running (up to 2 minutes) before it stops.

To remove a role: `systemctl stop georeg-<role>`, delete its `.container` file, and
`systemctl daemon-reload`. `/etc/georeg` keeps the secrets until you delete it.
