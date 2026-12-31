#!/usr/bin/env bash
# Removes georeg from this machine. Keeps the database and the settings unless --purge.
# Your image folders and results are never touched.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

usage() {
  cat <<'EOF'
Usage: uninstall.sh [options]   (as root for a machine-wide install, else as yourself)

  --purge          also delete the database, the settings and georeg's account
  --yes            ask nothing
  --home /FOLDER   where georeg is installed, if not in the usual place
EOF
}
PURGE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --purge) PURGE=1 ;;
    --yes|-y) YES=1 ;;
    --home) [ $# -ge 2 ] || die "--home needs a value"; HOME_DIR="${2%/}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option $1 (--help lists them)" ;;
  esac
  shift
done
[ -n "$HOME_DIR" ] || [ ! -f "$HERE/install.conf" ] || HOME_DIR="$HERE"  # the installed copy
locate
CONF="$HOME_DIR/install.conf"
[ -f "$CONF" ] && [ -d "$HOME_DIR/python" ] || die "no georeg in $HOME_DIR (another place: --home)"
[ -O "$CONF" ] || die "$HOME_DIR was installed by $(stat -c %U "$CONF"): run this as that account"
DATA="$(conf "$CONF" data)" ACCOUNT="$(conf "$CONF" account)"
[ -n "$DATA" ] || die "$HOME_DIR/install.conf does not name the data folder"
OPENED="$(conf "$CONF" firewall)"
DATA="$(readlink -m "$DATA")"  # the folder itself, not a link to it
"${SYSTEMCTL[@]}" show-environment >/dev/null 2>&1 ||
  die "systemd cannot be reached, so georeg cannot be stopped: log in as this account itself, not with su or sudo"
cd /

if [ $YES = 0 ]; then
  [ -t 0 ] || die "nobody to ask here: add --yes"
  say "This removes georeg $(conf "$CONF" version) from $HOME_DIR and its services."
  if [ $PURGE = 1 ]; then
    say "It also DELETES $DATA: jobs, settings, user accounts, saved map services and the audit log, for good."
    read -r -p "Type delete to go on: " answer
    [ "$answer" = delete ] || { say "Nothing was changed."; exit 1; }
  else
    say "The database and the settings stay in $DATA."
    read -r -p "Go on? [y/N] " answer
    case "$answer" in [Yy]*) ;; *) say "Nothing was changed."; exit 1 ;; esac
  fi
fi

"${SYSTEMCTL[@]}" disable --quiet --now georeg georeg-postgres 2>/dev/null || true
for unit in georeg georeg-postgres; do
  ! "${SYSTEMCTL[@]}" is-active --quiet $unit || die "$unit does not stop: see systemctl status $unit"
done
rm -f "$UNITS/georeg.service" "$UNITS/georeg-postgres.service" "$GPU_UNIT"
rmdir "$(dirname "$GPU_UNIT")" 2>/dev/null || true  # kept when it holds settings of yours
"${SYSTEMCTL[@]}" daemon-reload
"${SYSTEMCTL[@]}" reset-failed georeg georeg-postgres 2>/dev/null || true
firewall_close "$OPENED"

if [ $PURGE = 1 ]; then
  # Only a folder georeg's own set-up made.
  if [ -f "$DATA/server.json" ] && [ -d "$DATA/secrets" ]; then rm -rf "$DATA"
  elif [ -e "$DATA" ]; then say "WARN  $DATA does not look like georeg's data: not deleted"; fi
  if [ $MODE = system ] && [[ "$(getent passwd "$ACCOUNT")" = *":$ACCOUNT_MARK:"* ]]; then
    userdel "$ACCOUNT" || say "WARN  the account $ACCOUNT was not removed"
  fi
fi
rm -rf "$HOME_DIR"
say "georeg is removed."
[ $PURGE = 1 ] || say "Its data is still in $DATA. Installing georeg again picks it up."
