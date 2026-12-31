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
OPENED="$(conf "$CONF" firewall)"  # the port the last install opened in the firewall

PASSWORD=""
[ -z "$PASSWORD_FILE" ] || IFS= read -r PASSWORD < "$PASSWORD_FILE" || [ -n "$PASSWORD" ] ||
  die "$PASSWORD_FILE is empty"
PASSWORD="${PASSWORD%$'\r'}"  # a file from Windows
needs_password() {
  [ "$SHARED" = 1 ] && [ -z "$PASSWORD" ] && { [ $NEW_PASSWORD = 1 ] || [ ! -e "$DATA/secrets/admin.hash" ]; }
}

if [ $YES = 0 ]; then
  [ -t 0 ] || die "nobody to ask here: add --yes"
  if [ ${#FOLDERS[@]} = 0 ] && [ -z "$INSTALLED" ]; then
    say; read -r -p "The folder with your images (Enter for none now): " folder
    if [ -n "$folder" ]; then
      [ -d "$folder" ] || die "$folder is not there"
      FOLDERS=("images=$(cd "$folder" && pwd)")
    fi
  fi
  if [ -z "$SHARED_GIVEN" ]; then say; ask_shared; fi
  if [ "$SHARED" = 1 ] && [ "$(kept_shared)" = 0 ] && [ ${#HOSTS[@]} = 0 ]; then
    say; say "The name people will type for this machine, as your network knows it. Its own name"
    say "($(uname -n)) and its addresses work without this."
    while :; do
      read -r -p "Another name (Enter for none): " answer
      [ -n "$answer" ] || break
      if [[ "$answer" =~ ^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$ ]]; then HOSTS=("$answer"); break; fi
      say "Only the name, without https:// or a port."
    done
  fi
  if [ -n "$ASKS_PORT" ]; then
    say; ask_port
    PORTS=(--port "$PORT")
  fi
  if needs_password; then say; ask_password; fi
  if [ "$SHARED" = 1 ] && [ $FIREWALL = 1 ] && firewall_runs; then
    say; read -r -p "Open port $PORT in this machine's firewall, so that other computers reach it? [Y/n] " answer
    case "$answer" in ""|[Yy]*) ;; *) FIREWALL=0 ;; esac
  fi
  say
  say "georeg $VERSION ${INSTALLED:+(now $INSTALLED) }goes into $HOME_DIR, its data into $DATA."
  if [ "$SHARED" = 1 ]; then say "People open it from their own computers, over https on port $PORT, and sign in."
  else say "Its page will be http://127.0.0.1:$PORT/ on this machine, with no sign-in."; fi
  read -r -p "Go on? [Y/n] " answer
  case "$answer" in ""|[Yy]*) ;; *) say "Nothing was changed."; exit 1 ;; esac
elif needs_password; then
  die "people sign in, so the administrator needs a password: add --admin-password-file FILE, or leave out --yes to be asked"
fi
if [ "$SHARED" = 1 ] && [ -n "$PASSWORD" ]; then
  { [ ${#PASSWORD} -ge $MIN_PASSWORD ] && [ ${#PASSWORD} -le 256 ]; } ||
    die "the administrator's password must be $MIN_PASSWORD to 256 characters"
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
certificate_files() { cat "$CERT"; echo; cat "$CERT_KEY"; }
[ -z "$CERT" ] || certificate_files | as_account env TMPDIR="$SCRATCH" "$RUN/python/bin/python3.12" \
  -I -X utf8 -m georeg.deploy.linux_native certificate --check-only "${where[@]}" ||
  die "nobody could connect with that certificate and key"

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
keep_conf() {
  printf 'version=%s\nbuild=%s\ndata=%s\naccount=%s\nfirewall=%s\n' "$VERSION" "$BUILD" "$DATA" "$ACCOUNT" "$OPENED" > "$1/install.conf"
}
keep_conf "$RUN"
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
# Sign-in first, and only then the opening to other computers. The password and the key go
# through a pipe: a command line can be read by everyone on the machine.
if [ "$SHARED" = 1 ]; then
  [ -z "$PASSWORD" ] || printf '%s\n' "$PASSWORD" | as_account "${native[@]}" password "${where[@]}"
  if [ -n "$CERT" ]; then
    certificate_files | as_account "${native[@]}" certificate "${where[@]}"
  elif [ $OWN_CERT = 1 ]; then as_account "${native[@]}" certificate "${where[@]}" </dev/null; fi
  hosts=()
  for f in ${HOSTS[@]+"${HOSTS[@]}"}; do hosts+=(--host-name "$f"); done
  as_account "${native[@]}" prepare "${where[@]}" --shared ${hosts[@]+"${hosts[@]}"} >/dev/null
elif [ "$(kept_shared)" = 1 ]; then as_account "${native[@]}" prepare "${where[@]}" --no-shared >/dev/null; fi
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
if [ $MODE = user ] && [ "$(loginctl show-user "$(id -un)" --property=Linger --value 2>/dev/null)" != yes ] &&
  ! loginctl enable-linger 2>/dev/null; then
  say "WARN  georeg will run only while you are logged in."
  say "      fix: ask an administrator to run: loginctl enable-linger $(id -un)"
fi

# The firewall, for the port as it is now. Only a port install.sh opened is closed again.
if [ -n "$OPENED" ] && { [ "$SHARED" = 0 ] || [ "$OPENED" != "$PORT" ] || [ $FIREWALL = 0 ]; }; then
  firewall_close "$OPENED"
  OPENED=""; keep_conf "$HOME_DIR"
fi
if [ "$SHARED" = 1 ] && [ $FIREWALL = 1 ] && [ -z "$OPENED" ] && firewall_runs &&
  ! firewall-cmd --quiet --permanent --query-port="$PORT/tcp"; then
  OPENED="$PORT"; keep_conf "$HOME_DIR"
  if ! firewall_open "$PORT"; then
    say "WARN  port $PORT could not be opened in firewalld"
    firewall-cmd --quiet --permanent --remove-port="$PORT/tcp" || true
    OPENED=""; keep_conf "$HOME_DIR"
  fi
fi

logs="journalctl $([ $MODE = system ] || echo "--user ")-u georeg -u georeg-postgres"
if ! "${SYSTEMCTL[@]}" restart georeg-postgres georeg; then
  say "georeg is installed but does not start. Its log says why: $logs" >&2
  exit 3
fi
say "Starting (the first start can take a few minutes)"
if ! "${native[@]}" wait "${where[@]}"; then
  say "georeg is installed but does not answer. Its log says why: $logs" >&2
  exit 3
fi
say
if [ "$SHARED" = 0 ]; then
  say "georeg $VERSION runs: open http://127.0.0.1:$PORT/ in a browser on this machine."
else
  say "georeg $VERSION runs. People open it in a browser at any of these:"
  fingerprint=""
  while read -r line; do
    case "$line" in fingerprint*) fingerprint="${line#* }" ;; *) say "  $line" ;; esac
  done < <(as_account "${native[@]}" address "${where[@]}")
  say "Sign in first as $ADMIN_NAME, and add everyone else with the Users button."
  if [ -n "$fingerprint" ]; then
    say "The browser warns the first time, because georeg made its certificate itself. Go on only"
    say "if the certificate it shows has this SHA-256 fingerprint:"
    say "  $fingerprint"
    say "With a certificate from your own organisation there is no warning: --cert, --cert-key."
  fi
  [ -n "$OPENED" ] || say "If other computers do not reach it, a firewall must let TCP port $PORT in."
fi
if [ "$(nvidia_gpus)" = 0 ]; then say "It uses the processor: this machine has no NVIDIA GPU."
else say "It uses the NVIDIA GPU, and does not start when it cannot."; fi
[ "$SHARED" = 1 ] || say "From another computer: ssh -L $PORT:127.0.0.1:$PORT $(id -un)@$(uname -n), then the same address there."
say "Its log:   $logs"
say "Remove it: $([ $MODE = system ] && echo "sudo ")$HOME_DIR/uninstall.sh"
