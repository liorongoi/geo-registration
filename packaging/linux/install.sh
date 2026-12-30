#!/usr/bin/env bash
# Installs georeg on this machine from the files beside this script. Uses no internet.
#
#   sudo ./install.sh --folder images=/srv/images     # machine-wide
#   ./install.sh --folder images=$HOME/images         # for you alone, no root
#
# Run it again to upgrade (from a newer package), to add a folder or to change a port: it
# keeps the database, the settings and every choice not given again.
set -euo pipefail
umask 022
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

usage() {
  say "Usage: ./install.sh [options]"; say
  options_help
  say "  --yes                  ask nothing"
  say "  --repair               unpack the programs again even when this version is installed"
  say; say "check.sh tests the machine and changes nothing. uninstall.sh removes georeg."
}

parse_options "$@"

# As the account the services run as.
as_account() {
  if [ $MODE = system ]; then (cd / && runuser -u "$ACCOUNT" -- env HOME="$DATA" "$@"); else "$@"; fi
}
native=("$HOME_DIR/python/bin/python3.12" -I -X utf8 -m georeg.deploy.linux_native)
where=(--home "$HOME_DIR" --data "$DATA")

# --------------------------------------------------------------- check, then ask
ASKS_PORT=""  # set: a port that is taken is not a failure, the user chooses another
[ $YES = 1 ] || [ ! -t 0 ] || [ ${#PORTS[@]} -gt 0 ] || ASKS_PORT=1
GEOREG_ASKS_PORT="$ASKS_PORT" "$BASH" "$HERE/check.sh" "$@" || exit 2

BUILD="$(conf "$HERE/VERSION" build)"
VERSION="$(conf "$HERE/VERSION" version)"
[ -n "$BUILD" ] && [ -f "$HERE/payload.tar.gz" ] || die "this folder is not the whole package: unpack it again"
INSTALLED="$(conf "$CONF" version)"

if [ $YES = 0 ]; then
  [ -t 0 ] || die "nobody to ask here: add --yes"
  if [ ${#FOLDERS[@]} = 0 ] && [ -z "$INSTALLED" ]; then
    say; read -r -p "The folder with your images (Enter for none now): " folder
    if [ -n "$folder" ]; then
      [ -d "$folder" ] || die "$folder is not there"
      FOLDERS=("images=$(cd "$folder" && pwd)")
    fi
  fi
  if [ -n "$ASKS_PORT" ]; then
    say; ask_port
    PORTS=(--port "$PORT")
  fi
  say
  say "georeg $VERSION ${INSTALLED:+(now $INSTALLED) }goes into $HOME_DIR, its data into $DATA."
  say "Its page will be http://127.0.0.1:$PORT/ on this machine."
  read -r -p "Go on? [Y/n] " answer
  case "$answer" in ""|[Yy]*) ;; *) say "Nothing was changed."; exit 1 ;; esac
fi

# ------------------------------------------------------------- unpack beside the old one
NEW="$HOME_DIR.new" OLD="$HOME_DIR.old" SCRATCH="" SWAPPED=0 STOPPED=0 MADE_ACCOUNT=0 STAYS=0
# A run cut off half way through its swap: the old programs go back first.
if [ -e "$OLD/install.conf" ] && [ ! -e "$HOME_DIR" ]; then mv "$OLD" "$HOME_DIR"; CONF="$HOME_DIR/install.conf"; fi

undo() {
  local code=$?
  trap - EXIT
  [ -z "$SCRATCH" ] || rm -rf "$SCRATCH"
  if [ $code != 0 ]; then
    if [ $SWAPPED = 1 ]; then
      rm -rf "$HOME_DIR"
      if [ -d "$OLD" ]; then mv "$OLD" "$HOME_DIR"
      else rm -f "$UNITS/georeg.service" "$UNITS/georeg-postgres.service" "$GPU_UNIT"; fi
    fi
    [ ! -e "$NEW/install.conf" ] || rm -rf "$NEW"
    if [ $STOPPED = 1 ]; then "${SYSTEMCTL[@]}" start georeg-postgres georeg || true; fi
    # An account made for nothing goes too, unless it owns data by now.
    if [ $MADE_ACCOUNT = 1 ] && rmdir "$DATA" 2>/dev/null; then userdel "$ACCOUNT" || true; fi
    [ $STAYS = 1 ] || say "georeg: the install stopped, and the programs are as they were" >&2
  fi
  exit "$code"
}
trap undo EXIT
trap 'exit 130' INT TERM

FRESH=0
if ! same_build; then
  FRESH=1
  say; say "1/4 Checking the package's files"
  (cd "$HERE" && sha256sum --check --quiet --strict SHA256SUMS) ||
    die "the package is damaged: copy or download it again"
  say "2/4 Unpacking georeg $VERSION (a few minutes)"
  if [ -e "$NEW" ]; then
    [ -e "$NEW/install.conf" ] || die "$NEW is not georeg's: move it away"
    rm -rf "$NEW"
  fi
  mkdir -p "$NEW"
  : > "$NEW/install.conf"  # marks the folder as georeg's, for undo and the next run
  tar -xzf "$HERE/payload.tar.gz" -C "$NEW" --no-same-owner
  install -m 755 "$HERE/uninstall.sh" "$NEW/"
  install -m 644 "$HERE/common.sh" "$NEW/"
  RUN="$NEW"
else
  say; say "georeg $VERSION is installed already: changing its settings only"
  RUN="$HOME_DIR"
fi

# ------------------------------------------------------------------- the account, the data
if [ $MODE = system ]; then
  if ! getent passwd "$ACCOUNT" >/dev/null; then
    group=(--user-group)
    ! getent group "$ACCOUNT" >/dev/null || group=(--gid "$ACCOUNT")
    useradd --system "${group[@]}" --home-dir "$DATA" --no-create-home --comment "$ACCOUNT_MARK" \
      --shell "$(command -v nologin || echo /sbin/nologin)" "$ACCOUNT"
    MADE_ACCOUNT=1
  fi
  if [ ! -d "$DATA" ]; then
    mkdir -p "$(dirname "$DATA")"
    install -d -m 700 -o "$ACCOUNT" -g "$(id -gn "$ACCOUNT")" "$DATA"
  elif [ -z "$(ls -A "$DATA")" ]; then
    chown "$ACCOUNT:$(id -gn "$ACCOUNT")" "$DATA"
  elif [ "$(stat -c %U "$DATA")" != "$ACCOUNT" ]; then
    die "$DATA belongs to $(stat -c %U "$DATA"), not to $ACCOUNT: give --account $(stat -c %U "$DATA")"
  fi
fi

# What the service will use, tested as its account: the folders, the GPU.
roots=() folders=()
for f in ${FOLDERS[@]+"${FOLDERS[@]}"}; do roots+=(--root "$f"); folders+=(--folder "$f"); done
say "3/4 Testing georeg as the account it will run as"
SCRATCH="$(as_account mktemp -d)"
if ! as_account env NUMBA_CACHE_DIR="$SCRATCH" GEOREG_WEIGHTS="$RUN/weights" "$RUN/python/bin/python3.12" \
    -I -X utf8 -m georeg.cli check serve ${roots[@]+"${roots[@]}"}; then
  die "fix what failed above, then run this again${ACCOUNT:+ (the account is $ACCOUNT)}"
fi

# gpu_unit: what the service does about the GPU before each start. The driver's device
# files may be missing after a restart of the machine, and only root (or NVIDIA's setuid
# tool, which NoNewPrivileges stops) can make them: georeg would then use the processor and
# say nothing. So they are made first, and georeg does not start while the machine has an
# NVIDIA GPU that it cannot use: systemd tries again every 10 seconds.
gpu_unit() {
  local root=+ own=""
  [ $MODE = system ] || root="" own="NoNewPrivileges=no"
  cat <<EOF
# Written by georeg's install.sh; an upgrade writes it again.
[Unit]
After=nvidia-persistenced.service

[Service]
$own
TimeoutStartSec=600
ExecStartPre=-$root/usr/bin/nvidia-modprobe -c 0 -u
ExecStartPre=-$root/usr/bin/nvidia-smi -L
ExecStartPre=$HOME_DIR/python/bin/python3.12 -I -X utf8 -c "from georeg.install_check import gpu, gpu_seen; f = gpu('auto', gpu_seen()); print('GPU:', f.detail, f.fix and '(fix: ' + f.fix + ')'); raise SystemExit(0 if f.ok else 1)"
EOF
}

# --------------------------------------------------------------- swap, set up and start
say "4/4 Setting up the database and the services"
# Written before the swap: a power cut after it still leaves the choices.
printf 'version=%s\nbuild=%s\ndata=%s\naccount=%s\n' "$VERSION" "$BUILD" "$DATA" "$ACCOUNT" > "$RUN/install.conf"
if [ -n "$INSTALLED" ]; then
  STOPPED=1
  "${SYSTEMCTL[@]}" stop georeg georeg-postgres 2>/dev/null || true
fi
if [ $FRESH = 1 ]; then
  [ ! -e "$OLD" ] || { [ -e "$OLD/install.conf" ] || die "$OLD is not georeg's: move it away"; rm -rf "$OLD"; }
  [ ! -e "$HOME_DIR" ] || mv "$HOME_DIR" "$OLD"
  SWAPPED=1
  mv "$NEW" "$HOME_DIR"
fi
PORT="$(as_account "${native[@]}" prepare "${where[@]}" ${PORTS[@]+"${PORTS[@]}"} ${folders[@]+"${folders[@]}"})"
account=()
[ $MODE = user ] || account=(--account "$ACCOUNT")
mkdir -p "$UNITS"
"${native[@]}" units "${where[@]}" --out "$UNITS" ${account[@]+"${account[@]}"}
mkdir -p "$(dirname "$GPU_UNIT")"
gpu_unit > "$GPU_UNIT"
# SELinux (Red Hat): the labels the system's policy gives these places.
if [ $MODE = system ] && command -v restorecon >/dev/null; then
  [ $FRESH = 0 ] || restorecon -R "$HOME_DIR" "$DATA" || true
  restorecon "$UNITS/georeg.service" "$UNITS/georeg-postgres.service" "$GPU_UNIT" || true
fi
"${SYSTEMCTL[@]}" daemon-reload
"${SYSTEMCTL[@]}" enable --quiet georeg-postgres georeg
SWAPPED=0 STOPPED=0 MADE_ACCOUNT=0 STAYS=1  # from here on the new programs stay
rm -rf "$OLD"
logs="journalctl $([ $MODE = system ] || echo "--user ")-u georeg -u georeg-postgres"
if ! "${SYSTEMCTL[@]}" restart georeg-postgres georeg; then
  say "georeg is installed but does not start. Its log says why: $logs" >&2
  exit 3
fi

if [ $MODE = user ] && [ "$(loginctl show-user "$(id -un)" --property=Linger --value 2>/dev/null)" != yes ] &&
  ! loginctl enable-linger 2>/dev/null; then
  say "WARN  georeg will run only while you are logged in."
  say "      fix: ask an administrator to run: loginctl enable-linger $(id -un)"
fi
say "Starting (the first start can take a few minutes)"
if ! "${native[@]}" wait "${where[@]}"; then
  say "georeg is installed but does not answer. Its log says why: $logs" >&2
  exit 3
fi
say
say "georeg $VERSION runs: open http://127.0.0.1:$PORT/ in a browser on this machine."
if [ "$(nvidia_gpus)" = 0 ]; then say "It uses the processor: this machine has no NVIDIA GPU."
else say "It uses the NVIDIA GPU, and does not start when it cannot."; fi
say "From another computer: ssh -L $PORT:127.0.0.1:$PORT $(id -un)@$(uname -n), then the same address there."
say "Its log:   $logs"
say "Remove it: $([ $MODE = system ] && echo "sudo ")$HOME_DIR/uninstall.sh"
