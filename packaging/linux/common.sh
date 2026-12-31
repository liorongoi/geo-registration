# shellcheck shell=bash disable=SC2034
# What check.sh, install.sh and uninstall.sh share: the options and where things go.
# Sourced, not run.

HOME_DIR="" DATA="" ACCOUNT="" PORT="" YES=0 REPAIR=0
FOLDERS=()
PORTS=()  # --port as given, for the set-up: it keeps the last one itself
SHARED="" SHARED_GIVEN=""  # 1: people open the page from their own computers; 0: this machine only
HOSTS=()  # --host-name as given
CERT="" CERT_KEY="" OWN_CERT=0 PASSWORD_FILE="" NEW_PASSWORD=0 FIREWALL=1
#: The administrator georeg starts with (georeg.coordinator.auth), and the shortest password.
ADMIN_NAME=georeg-admin MIN_PASSWORD=12
#: The comment on an account install.sh made: uninstall.sh --purge removes only such a one.
ACCOUNT_MARK="made by georeg install.sh"

say() { printf '%s\n' "$*"; }
die() { printf 'georeg: %s\n' "$*" >&2; exit 2; }

options_help() {
  cat <<'EOF'
Run it as root for a machine-wide install (a service that starts with the machine), or as
yourself for an install in your own account (no root needed).

  --folder NAME=/FOLDER  a folder georeg may read and write (repeat for more); NAME is a
                         short lower-case name, as images=/srv/images
  --port N               the web page's port (install.sh asks, and offers 8420)
  --home /FOLDER         where the programs go (/opt/georeg, or ~/.local/opt/georeg)
  --data /FOLDER         where the database and settings go (/var/lib/georeg, or
                         ~/.local/share/georeg-data)
  --account NAME         as root: the account georeg runs as (georeg, made if missing)

Who can open georeg (install.sh asks):

  --shared               people on their own computers, over https, each with a user name
                         and password
  --local                this machine only, with no sign-in (the usual)
  --host-name NAME       with --shared: a name or address people type for this machine,
                         besides its own and those given before
  --cert FILE            with --shared: your own certificate (PEM, with any chain) ...
  --cert-key FILE        ... and its key (PEM, no password). Without them georeg makes a
                         certificate of its own, and browsers warn until it is trusted
  --own-cert             go back to georeg's own certificate
  --admin-password-file FILE
                         with --shared: the administrator's password is this file's first
                         line (else install.sh asks for it)
  --new-admin-password   with --shared: ask for a new administrator's password
  --no-firewall          with --shared, as root: do not open the port in firewalld
EOF
}

# value OPTION "$@": the option's value, or stop
value() { [ $# -ge 3 ] && [ -n "$3" ] || die "$1 needs a value"; printf '%s' "$3"; }

parse_options() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --folder) FOLDERS+=("$(value "$1" "$@")") || exit 2; shift ;;
      --port) PORT="$(value "$1" "$@")" || exit 2; PORTS+=("$1" "$2"); shift ;;
      --home) HOME_DIR="$(value "$1" "$@")" || exit 2; shift ;;
      --data) DATA="$(value "$1" "$@")" || exit 2; shift ;;
      --account) ACCOUNT="$(value "$1" "$@")" || exit 2; shift ;;
      --shared) SHARED=1 SHARED_GIVEN=1 ;;
      --local) SHARED=0 SHARED_GIVEN=1 ;;
      --host-name) HOSTS+=("$(value "$1" "$@")") || exit 2; shift ;;
      --cert) CERT="$(value "$1" "$@")" || exit 2; shift ;;
      --cert-key) CERT_KEY="$(value "$1" "$@")" || exit 2; shift ;;
      --own-cert) OWN_CERT=1 ;;
      --admin-password-file) PASSWORD_FILE="$(value "$1" "$@")" || exit 2; shift ;;
      --new-admin-password) NEW_PASSWORD=1 ;;
      --no-firewall) FIREWALL=0 ;;
      --yes|-y) YES=1 ;;
      --repair) REPAIR=1 ;;
      --help|-h) usage; exit 0 ;;
      *) die "unknown option $1 (--help lists them)" ;;
    esac
    shift
  done
  settle
}

# conf FILE KEY: one value the last install kept (read, never run as a script)
conf() { [ ! -r "$1" ] || sed -n "/^$2=/{s/^$2=//p;q}" "$1"; }

# kept_port: the page's port kept in the data folder's settings
kept_port() {
  [ -r "$DATA/server.json" ] || return 0
  sed -n 's/^ *"port": *\([0-9][0-9]*\),\{0,1\}$/\1/p' "$DATA/server.json"
}

# kept_shared: 1 when the data folder's settings open the page to other computers, else 0
kept_shared() {
  if grep -qs '^ *"shared": *true,\{0,1\}$' "$DATA/server.json"; then printf 1; else printf 0; fi
}

# good_port N: a port the page can have. Browsers refuse to open some below 7000, and 10080;
# 55433 is the Windows database's (georeg.deploy.desktop: check_port).
good_port() {
  [[ "$1" =~ ^[1-9][0-9]{3,4}$ ]] && [ "$1" -ge 7000 ] && [ "$1" -le 65535 ] &&
    [ "$1" != 10080 ] && [ "$1" != 55433 ]
}

# good_host NAME: a name or an IPv4 address alone
good_host() { [[ "$1" =~ ^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$ ]]; }

# listening N: something on this machine listens on port N
listening() {
  local hex; hex="$(printf '%04X' "$1")"
  { cat /proc/net/tcp /proc/net/tcp6 2>/dev/null || true; } |
    awk -v p=":$hex" '$4 == "0A" && substr($2, length($2) - 4) == p {found = 1} END {exit !found}'
}

# own_port N: the port of the georeg that runs here now
own_port() { [ "$1" = "$(kept_port)" ] && "${SYSTEMCTL[@]}" is-active --quiet georeg; }

# free_port N: georeg can have it
free_port() { ! listening "$1" || own_port "$1"; }

#: The ports install.sh offers when they are free (the Windows setup's: georeg.nsi).
OFFERED_PORTS=(8420 8520 8620 8720 8820 9420 9520 9620)

# ask_port: lets the user choose PORT, the free ones offered; Enter takes the one kept, or
# the first that is free.
ask_port() {
  local port answer usual="" free=()
  for port in "${OFFERED_PORTS[@]}"; do ! free_port "$port" || free+=("$port"); done
  if free_port "$PORT"; then
    usual="$PORT"
    case " ${free[*]-} " in *" $PORT "*) ;; *) free=("$PORT" ${free[@]+"${free[@]}"}) ;; esac
  else
    say "Another program uses port $PORT."
    usual="${free[0]-}"
  fi
  say "The port of georeg's page, the number in its address (http://127.0.0.1:${usual:-$PORT}/)."
  if [ ${#free[@]} -gt 0 ]; then
    say "These are free now:"
    for port in "${!free[@]}"; do say "  $((port + 1))) ${free[port]}"; done
  fi
  while :; do
    read -r -p "Choose from the list, or type a port from 7000 to 65535${usual:+ (Enter for $usual)}: " answer ||
      die "no port was chosen"
    answer="${answer:-$usual}"
    if [[ "$answer" =~ ^[1-9]$ ]] && [ "$answer" -le ${#free[@]} ]; then answer="${free[answer - 1]}"; fi
    if ! good_port "$answer"; then
      say "Choose a port from 7000 to 65535, but not 10080 (browsers do not open it) or 55433."
    elif ! free_port "$answer"; then say "Another program uses port $answer: choose another."
    else PORT="$answer"; return; fi
  done
}

# ask_shared: lets the user choose SHARED; Enter keeps what is, at first this machine only
ask_shared() {
  local answer usual=n
  [ "$SHARED" = 0 ] || usual=y
  say "Should people open georeg from their own computers?"
  say "  y) yes: over https, and each signs in with a user name and password"
  say "  n) no: only on this machine, with no sign-in"
  while :; do
    read -r -p "y or n (Enter for $usual): " answer || die "nothing was chosen"
    case "${answer:-$usual}" in
      [Yy]|[Yy][Ee][Ss]) SHARED=1; return ;;
      [Nn]|[Nn][Oo]) SHARED=0; return ;;
    esac
  done
}

# ask_password: the administrator's PASSWORD, typed twice and not shown
ask_password() {
  local again
  say "Choose the password of georeg's administrator. They sign in as $ADMIN_NAME, and add"
  say "everyone else on georeg's Users screen. At least $MIN_PASSWORD characters; it is not shown as you type."
  while :; do
    read -rs -p "Password: " PASSWORD || die "no password was chosen"; say
    if [ ${#PASSWORD} -lt $MIN_PASSWORD ]; then say "That is shorter than $MIN_PASSWORD characters."; continue; fi
    read -rs -p "The same again: " again || die "no password was chosen"; say
    [ "$PASSWORD" != "$again" ] || return 0
    say "The two are not the same."
  done
}

# The firewall Red Hat's family runs. FIREWALL_PORT in install.conf is the one install.sh
# opened: only that one is ever closed again.
firewall_runs() {
  [ "$MODE" = system ] && command -v firewall-cmd >/dev/null && firewall-cmd --quiet --state 2>/dev/null
}
firewall_open() {  # for now, and for after a restart
  firewall-cmd --quiet --permanent --add-port="$1/tcp" && firewall-cmd --quiet --add-port="$1/tcp"
}
firewall_close() {
  [ -n "$1" ] || return 0
  { firewall_runs && firewall-cmd --quiet --permanent --remove-port="$1/tcp" &&
    firewall-cmd --quiet --remove-port="$1/tcp"; } ||
    say "WARN  port $1 is still open in this machine's firewall: firewall-cmd --permanent --remove-port=$1/tcp"
}

# nvidia_gpus: how many NVIDIA GPUs the machine holds, driver or not
nvidia_gpus() {
  local dev count=0
  for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor" 2>/dev/null)" = 0x10de ] || continue
    case "$(cat "$dev/class" 2>/dev/null)" in 0x0300*|0x0302*) count=$((count + 1)) ;; esac
  done
  printf '%s' $count
}

# hidden FOLDER: why the machine's services could not use it (their units' sandbox)
hidden() {
  [ "$MODE" = system ] || return 0
  case "$(readlink -m "$1")/" in
    /tmp/*|/var/tmp/*) say "the services have a /tmp of their own" ;;
    /usr/*|/etc/*|/boot/*) say "the services may not write in the system's own folders" ;;
  esac
}

# locate: whose install this is, and where it is: --home, else where the installed services
# run from, else the usual place. Sets MODE, SYSTEMCTL, UNITS, GPU_UNIT,
# HOME_DIR and CONF.
locate() {
  local usual installed=""
  if [ "$(id -u)" = 0 ]; then
    MODE=system usual=/opt/georeg
    SYSTEMCTL=(systemctl)
    UNITS=/etc/systemd/system
  else
    MODE=user usual="$HOME/.local/opt/georeg"
    SYSTEMCTL=(systemctl --user)
    UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  fi
  GPU_UNIT="$UNITS/georeg.service.d/gpu.conf"
  installed="$(conf "$UNITS/georeg.service" X-Georeg-Home)"
  HOME_DIR="$(readlink -m "${HOME_DIR:-${installed:-$usual}}")"
  [ -z "$installed" ] || [ "$installed" = "$HOME_DIR" ] ||
    die "georeg is installed in $installed: uninstall it there first, or leave out --home"
  CONF="$HOME_DIR/install.conf"
  # An upgrade cut off in the middle of its swap: the last install is still beside it.
  [ -e "$HOME_DIR" ] || [ ! -e "$HOME_DIR.old/install.conf" ] || CONF="$HOME_DIR.old/install.conf"
}

# same_build: the package beside this script is the one installed (and no --repair)
same_build() {
  local build; build="$(conf "$CONF" build)"
  [ $REPAIR = 0 ] && [ -n "$build" ] && [ "$build" = "$(conf "$HERE/VERSION" build)" ]
}

# The choices not given: the last install's, else the usual ones.
settle() {
  local text
  locate
  [ $MODE = system ] || [ -z "$ACCOUNT" ] || die "--account is for an install as root"
  [ -z "$DATA" ] || DATA="$(readlink -m "$DATA")"  # the folder itself, not a link to it
  text="$(conf "$CONF" data)"
  if [ -n "$text" ]; then
    [ -z "$DATA" ] || [ "$DATA" = "$text" ] ||
      die "georeg is installed with its data in $text: it cannot be moved by an install"
    DATA="$text"
    ACCOUNT="${ACCOUNT:-$(conf "$CONF" account)}"
  fi
  if [ $MODE = system ]; then
    : "${DATA:=/var/lib/georeg}" "${ACCOUNT:=georeg}"
    [[ "$ACCOUNT" =~ ^[a-z_][a-z0-9_-]{0,31}$ ]] || die "not an account name: $ACCOUNT"
    [ "$ACCOUNT" != root ] || die "georeg does not run as root: give another --account"
  else
    : "${DATA:=$HOME/.local/share/georeg-data}"
  fi
  DATA="$(readlink -m "$DATA")"
  for text in "$HOME_DIR" "$DATA"; do
    [[ "$text" =~ ^/[A-Za-z0-9._+@:/-]+$ ]] ||
      die "a folder of georeg's own is a full path of plain letters, digits and . _ + @ : -, got '$text'"
    [ -z "$(hidden "$text")" ] || die "$text cannot hold georeg: $(hidden "$text")"
  done
  case "$HOME_DIR/" in "$DATA/"*) die "--home cannot be inside --data" ;; esac
  case "$DATA/" in "$HOME_DIR/"*) die "--data cannot be inside --home" ;; esac
  text="$(kept_port)"; PORT="${PORT:-${text:-8420}}"
  good_port "$PORT" ||
    die "--port is from 7000 to 65535, but not 10080 (browsers do not open it) or 55433, got $PORT"
  SHARED="${SHARED:-$(kept_shared)}"
  if [ -n "$CERT$CERT_KEY$PASSWORD_FILE${HOSTS[*]-}" ] || [ $OWN_CERT$NEW_PASSWORD != 00 ]; then
    [ "$SHARED" = 1 ] || die "a host name, a certificate and a password are for --shared"
  fi
  { [ -z "$CERT" ] && [ -z "$CERT_KEY" ]; } || { [ -n "$CERT" ] && [ -n "$CERT_KEY" ]; } ||
    die "--cert and --cert-key go together"
  [ -z "$CERT" ] || [ $OWN_CERT = 0 ] || die "give --cert or --own-cert, not both"
  for text in ${HOSTS[@]+"${HOSTS[@]}"}; do
    good_host "$text" ||
      die "--host-name is a name or an IPv4 address alone, without https:// or a port, got '$text'"
  done
  for text in ${FOLDERS[@]+"${FOLDERS[@]}"}; do
    [[ "$text" =~ ^[a-z][a-z0-9_-]{0,31}=/.+$ ]] ||
      die "a folder is NAME=/FOLDER, with a short lower-case name and a full path, got '$text'"
  done
}
