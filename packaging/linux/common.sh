# shellcheck shell=bash disable=SC2034
# What check.sh and install.sh share: the options and where things go. Sourced, not run.

HOME_DIR="" DATA="" ACCOUNT="" PORT="" DB_PORT="" YES=0 REPAIR=0
FOLDERS=()

say() { printf '%s\n' "$*"; }
die() { printf 'georeg: %s\n' "$*" >&2; exit 2; }

options_help() {
  cat <<'EOF'
Run it as root for a machine-wide install (a service that starts with the machine), or as
yourself for an install in your own account (no root needed).

  --folder NAME=/FOLDER  a folder georeg may read and write (repeat for more); NAME is a
                         short lower-case name, as images=/srv/images
  --port N               the web page's port (8420)
  --db-port N            the database's port, on this machine only (55433)
  --home /FOLDER         where the programs go (/opt/georeg, or ~/.local/opt/georeg)
  --data /FOLDER         where the database and settings go (/var/lib/georeg, or
                         ~/.local/share/georeg-data)
  --account NAME         as root: the account georeg runs as (georeg, made if missing)
EOF
}

# value OPTION "$@": the option's value, or stop
value() { [ $# -ge 3 ] && [ -n "$3" ] || die "$1 needs a value"; printf '%s' "$3"; }

parse_options() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --folder) FOLDERS+=("$(value "$1" "$@")") || exit 2; shift ;;
      --port) PORT="$(value "$1" "$@")" || exit 2; shift ;;
      --db-port) DB_PORT="$(value "$1" "$@")" || exit 2; shift ;;
      --home) HOME_DIR="$(value "$1" "$@")" || exit 2; shift ;;
      --data) DATA="$(value "$1" "$@")" || exit 2; shift ;;
      --account) ACCOUNT="$(value "$1" "$@")" || exit 2; shift ;;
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

# kept_port KEY: a port kept in the data folder's settings
kept_port() {
  [ -r "$DATA/server.json" ] || return 0
  sed -n "s/^ *\"$1\": *\([0-9][0-9]*\),\{0,1\}$/\1/p" "$DATA/server.json"
}

# hidden FOLDER: why the machine's services could not use it (their units' sandbox)
hidden() {
  [ "$MODE" = system ] || return 0
  case "$(readlink -m "$1")/" in
    /tmp/*|/var/tmp/*) say "the services have a /tmp of their own" ;;
    /usr/*|/etc/*|/boot/*) say "the services may not write in the system's own folders" ;;
  esac
}

# The choices not given: the last install's, else the usual ones.
settle() {
  local text usual
  if [ "$(id -u)" = 0 ]; then
    MODE=system
    usual=/opt/georeg
    SYSTEMCTL=(systemctl)
    UNITS=/etc/systemd/system
  else
    MODE=user
    [ -z "$ACCOUNT" ] || die "--account is for an install as root"
    usual="$HOME/.local/opt/georeg"
    SYSTEMCTL=(systemctl --user)
    UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  fi
  # Where the installed services run from: an install elsewhere needs no --home again.
  text="$([ ! -r "$UNITS/georeg.service" ] || sed -n 's/^ExecStart=.* --home \([^ ]*\) .*/\1/p' "$UNITS/georeg.service")"
  HOME_DIR="$(readlink -m "${HOME_DIR:-${text:-$usual}}")"
  [ -z "$text" ] || [ "$text" = "$HOME_DIR" ] ||
    die "georeg is installed in $text: uninstall it there first, or leave out --home"
  [ -z "$DATA" ] || DATA="$(readlink -m "$DATA")"  # the folder itself, not a link to it
  CONF="$HOME_DIR/install.conf"
  # An upgrade cut off in the middle of its swap: the last install is still beside it.
  [ -e "$HOME_DIR" ] || [ ! -e "$HOME_DIR.old/install.conf" ] || CONF="$HOME_DIR.old/install.conf"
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
  # Known only now, and again by check.sh: the kept ports, where the folder can be read.
  text="$(kept_port port)"; PORT="${PORT:-${text:-8420}}"
  text="$(kept_port db_port)"; DB_PORT="${DB_PORT:-${text:-55433}}"
  for text in "$PORT" "$DB_PORT"; do
    [[ "$text" =~ ^[1-9][0-9]{3,4}$ ]] && [ "$text" -ge 1024 ] && [ "$text" -le 65535 ] ||
      die "a port is a number from 1024 to 65535, got $text"
  done
  # Browsers refuse to open some ports below 7000, and 10080 (georeg.deploy.desktop).
  [ "$PORT" -ge 7000 ] && [ "$PORT" != 10080 ] || die "--port is from 7000 to 65535, but not 10080: browsers do not open it"
  [ "$PORT" != "$DB_PORT" ] || die "--port and --db-port must differ"
  for text in ${FOLDERS[@]+"${FOLDERS[@]}"}; do
    [[ "$text" =~ ^[a-z][a-z0-9_-]{0,31}=/.+$ ]] ||
      die "a folder is NAME=/FOLDER, with a short lower-case name and a full path, got '$text'"
  done
}
