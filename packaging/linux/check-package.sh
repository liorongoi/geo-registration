#!/usr/bin/env bash
# Tries the package as a site would, on a throwaway machine with systemd and no georeg:
# checks, installs, uses, changes, reinstalls and uninstalls it. Run as root for the
# machine-wide install, as another account for the account's own. CI runs it in containers
# with no network (.github/workflows/linux-package.yml).
#
#   check-package.sh PACKAGE_FOLDER
set -euo pipefail
PACKAGE="$(cd "$1" && pwd)"
if [ "$(id -u)" = 0 ]; then
  AT=/opt/georeg DATA=/var/lib/georeg SYSTEMCTL=(systemctl) IMAGES=/srv/georeg-images
  UNITS=/etc/systemd/system
else
  AT="$HOME/.local/opt/georeg" DATA="$HOME/.local/share/georeg-data" SYSTEMCTL=(systemctl --user)
  IMAGES="$HOME/georeg-images" UNITS="$HOME/.config/systemd/user"
fi
step() { printf '\n=== %s\n' "$*"; }
bad() { echo "FAILED: $*" >&2; exit 1; }
get() { "$AT/python/bin/python3.12" -I -c '
import sys, urllib.request
print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(sys.argv[1], timeout=30).read().decode())' "$1"; }
stopped() { ! "${SYSTEMCTL[@]}" is-active --quiet georeg && ! "${SYSTEMCTL[@]}" is-active --quiet georeg-postgres; }
refused() { local want="$1" out; shift; if out="$("$@" 2>&1)"; then bad "not refused: $*"; fi
  [[ "$out" = *"$want"* ]] || bad "refused, but not for '$want': $out"; echo "ok: refused ($want)"; }

mkdir -p "$IMAGES"; echo mine > "$IMAGES/keep.txt"; chmod 755 "$IMAGES"
cd /

step "refuses what it should, and changes nothing"
refused "is not there" "$PACKAGE/install.sh" --yes --folder "images=/no/such"
refused "from 7000" "$PACKAGE/install.sh" --yes --port 80
refused "nobody to ask" "$PACKAGE/install.sh" </dev/null
[ ! -e "$AT" ] && [ ! -e "$DATA" ] || bad "a refused install left files"

step "installs"
"$PACKAGE/install.sh" --yes --folder "images=$IMAGES"
[[ "$(get http://127.0.0.1:8420/health)" = *'"ok"'* ]] || bad "no health"
[[ "$(get http://127.0.0.1:8420/)" = *"<html"* ]] || bad "no web page"
"${SYSTEMCTL[@]}" is-enabled --quiet georeg georeg-postgres || bad "not started at boot"
[ "$(stat -c %a "$DATA")" = 700 ] || bad "the data folder is open to others"
key="$(sha256sum "$DATA/secrets/connections.key")"

"$AT/bin/georeg" --help >/dev/null || bad "the georeg command does not run"

step "tests the GPU before each start"
[ "$("${SYSTEMCTL[@]}" show georeg --property=NeedDaemonReload --value)" = no ] || bad "systemd has not read the units"
[[ "$("${SYSTEMCTL[@]}" cat georeg)" = *"ExecStartPre=$AT/python"* ]] || bad "no GPU test"

step "only this machine can reach it, and the database only its own account"
listens="$({ cat /proc/net/tcp /proc/net/tcp6 2>/dev/null || true; } | awk '$4 == "0A" && $2 ~ /:20E4$/ {print $2}' | sort -u)"
[ "$listens" = 0100007F:20E4 ] || bad "it listens on: $listens"
[ -S "$DATA/run/.s.PGSQL.5432" ] || bad "no database socket"
! grep -q ':1538' /proc/net/tcp || bad "the database listens on a port"

step "comes back when it dies, and after the database restarts"
"${SYSTEMCTL[@]}" kill --signal=KILL georeg
sleep 12
"$AT/python/bin/python3.12" -I -m georeg.deploy.linux_native wait --home "$AT" --data "$DATA"
"${SYSTEMCTL[@]}" restart georeg-postgres; sleep 3
get http://127.0.0.1:8420/jobs >/dev/null || bad "no jobs after the database restarted"

step "asks for the port, and offers only free ones"
"$AT/python/bin/python3.12" -I -m http.server --bind 127.0.0.1 --directory "$IMAGES" 8520 >/dev/null 2>&1 &
other=$!
sleep 2
# Someone at a terminal: a port that is taken, one browsers refuse, the second of the list, go on.
out="$(printf '8520\n80\n2\n\n' | "$AT/python/bin/python3.12" -I -c '
import os, pty, sys
sys.exit(os.waitstatus_to_exitcode(pty.spawn(sys.argv[1:])))' "$PACKAGE/install.sh")" || bad "it stopped: $out"
kill $other
for want in "1) 8420" "2) 8620" "uses port 8520" "Choose a port from 7000"; do
  [[ "$out" = *"$want"* ]] || bad "it did not say '$want': $out"
done
[[ "$out" != *") 8520"* ]] || bad "it offered a port that is taken: $out"
get http://127.0.0.1:8620/health >/dev/null || bad "it is not on the port chosen"

step "the same package again: another folder and another port, nothing unpacked"
mkdir -p "$IMAGES/more"
out="$("$PACKAGE/install.sh" --yes --folder "more=$IMAGES/more" --port 8421)"
[[ "$out" = *"changing its settings only"* ]] || bad "it unpacked again: $out"
get http://127.0.0.1:8421/health >/dev/null
for name in images more; do grep -q "\"$name\"" "$DATA/server.json" || bad "folder $name was lost"; done

step "an upgrade: the programs unpacked again and swapped while georeg runs"
"$PACKAGE/install.sh" --yes --repair
get http://127.0.0.1:8421/health >/dev/null || bad "it does not answer after the upgrade"
[ ! -e "$AT.old" ] && [ ! -e "$AT.new" ] || bad "the upgrade left folders behind"

step "a damaged package changes nothing"
broken="$(mktemp -d "${TMPDIR:-/var/tmp}/broken.XXXXXX")"
cp "$PACKAGE"/*.sh "$PACKAGE/README.txt" "$PACKAGE/SHA256SUMS" "$broken/"
sed 's/^build=.*/build=another/' "$PACKAGE/VERSION" > "$broken/VERSION"
echo damaged > "$broken/payload.tar.gz"
refused "damaged" "$broken/install.sh" --yes
rm -rf "$broken"
get http://127.0.0.1:8421/health >/dev/null || bad "the running georeg was disturbed"

step "uninstalls, and keeps the data"
"$AT/uninstall.sh" --yes
stopped || bad "still running"
[ ! -e "$AT" ] || bad "$AT is still there"
[ ! -e "$UNITS/georeg.service.d" ] ||
  bad "the GPU part of the unit is still there"
[ -f "$DATA/pgdata/PG_VERSION" ] || bad "the data is gone"

step "installs again on the kept data, then goes for good"
"$PACKAGE/install.sh" --yes
[ "$key" = "$(sha256sum "$DATA/secrets/connections.key")" ] || bad "the key changed"
get http://127.0.0.1:8421/health >/dev/null || bad "the kept port was lost"
"$AT/uninstall.sh" --yes --purge
stopped || bad "still running"
[ ! -e "$AT" ] && [ ! -e "$DATA" ] || bad "purge left files"
! getent passwd georeg >/dev/null || bad "the account georeg is still there"
[ "$(cat "$IMAGES/keep.txt")" = mine ] || bad "the images folder was touched"
step "all passed"
