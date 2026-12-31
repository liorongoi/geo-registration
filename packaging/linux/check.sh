#!/usr/bin/env bash
# Checks that this machine has what georeg needs, and says what to fix. Changes nothing.
# install.sh runs it first. Exit: 0 when georeg can be installed, 2 when something failed.
set -euo pipefail
export LC_ALL=C
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

usage() { say "Usage: ./check.sh [options]   (install.sh's own, so the same choices are checked)"; say; options_help; }

FAILED=0 WARNED=0
ok() { say "ok    $1"; }
warn() { say "WARN  $1"; say "      fix: $2"; WARNED=$((WARNED + 1)); }
fail() { say "FAIL  $1"; say "      fix: $2"; FAILED=$((FAILED + 1)); }

at_least() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" = "$1" ]; }  # NEED HAVE

check_system() {
  local name glibc need
  name="$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release 2>/dev/null | tr -d '"' || true)"
  if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ]; then ok "system: ${name:-Linux}, x86-64"
  else fail "this is $(uname -s) on $(uname -m)" "georeg needs Linux on a 64-bit Intel or AMD processor"; fi

  need="$(conf "$HERE/VERSION" glibc)"; need="${need:-2.28}"
  glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')" || glibc=""
  if [ -z "$glibc" ]; then fail "this system has no glibc" "use a Red Hat, Rocky, Ubuntu, Debian or SUSE system"
  elif at_least "$need" "$glibc"; then ok "glibc $glibc"
  else fail "glibc $glibc is too old" "georeg needs $need or later: Red Hat 8, Ubuntu 20.04, Debian 10 or later"; fi
}

check_tools() {
  local tool missing=()
  for tool in tar gzip sha256sum awk sed; do command -v $tool >/dev/null || missing+=("$tool"); done
  if [ $MODE = system ]; then
    for tool in runuser useradd; do command -v $tool >/dev/null || missing+=("$tool"); done
  fi
  if [ ${#missing[@]} = 0 ]; then ok "the system's tools are there"
  else fail "missing: ${missing[*]}" "install them from your system's own packages"; fi
}

check_libraries() {
  local line lib package missing=() known
  known="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)"
  while read -r lib package; do
    case "$known" in *"$lib "*x86-64*) ;; *) missing+=("$lib ($package)") ;; esac
  done <<'EOF'
libstdc++.so.6 libstdc++ on Red Hat, libstdc++6 on Ubuntu
libgcc_s.so.1 libgcc on Red Hat, libgcc-s1 on Ubuntu
libz.so.1 zlib on Red Hat, zlib1g on Ubuntu
libexpat.so.1 expat on Red Hat, libexpat1 on Ubuntu
EOF
  if [ ${#missing[@]} = 0 ]; then ok "the system's libraries are there"
  else for line in "${missing[@]}"; do fail "missing library ${line%% (*}" "install the package: ${line#*(}" ; done; fi
}

check_systemd() {
  if ! command -v systemctl >/dev/null || [ ! -d /run/systemd/system ]; then
    fail "systemd does not run this machine" "georeg's services need systemd (in WSL: systemd=true under [boot] in /etc/wsl.conf)"
  elif [ $MODE = user ] && ! systemctl --user show-environment >/dev/null 2>&1; then
    fail "your account's own systemd cannot be reached" "log in as this account itself (over SSH or on the screen), not with su or sudo"
  else ok "systemd $(systemctl --version | awk 'NR==1 {print $2}')"; fi
}

check_processor() {
  local flags cores
  flags=" $(sed -n '/^flags/{s/^[^:]*: //p;q}' /proc/cpuinfo) "
  cores="$(getconf _NPROCESSORS_ONLN)"
  if [[ "$flags" != *" sse4_2 "* ]]; then fail "the processor has no SSE4.2" "georeg needs a processor from 2009 or later (a virtual machine may hide it: use the host's processor type)"
  elif [[ "$flags" != *" avx2 "* ]]; then warn "the processor has no AVX2: processing will be slow" "in a virtual machine, choose the host's processor type"
  elif [ "$cores" -lt 4 ]; then warn "$cores processor cores: processing will be slow" "4 or more are recommended"
  else ok "processor: $cores cores"; fi
}

check_memory() {
  local gb
  gb="$(awk '/^MemTotal/ {printf "%d", $2 / 1048576 + 0.5}' /proc/meminfo)"
  if [ "$gb" -lt 6 ]; then fail "$gb GB of memory" "georeg needs 8 GB at least; 48 to 64 GB is recommended for full images"
  elif [ "$gb" -lt 31 ]; then warn "$gb GB of memory: enough for small images" "48 to 64 GB is recommended for full images"
  else ok "memory: $gb GB"; fi
}

# existing PATH: PATH, or the nearest folder above it that is there
existing() { local p="$1"; while [ ! -e "$p" ]; do p="$(dirname "$p")"; done; printf '%s' "$p"; }

# df_field PATH N: the Nth field of the disk PATH is on (4: MB free, 6: its mount point)
df_field() { df -Pm "$1" | awk -v n="$2" 'NR==2 {print $n}'; }

check_disk() {
  local home_disk at_home at_data need free data_free
  need="$(conf "$HERE/VERSION" installed_mb)"; need=$((${need:-8000} + 500))
  if same_build; then need=100; fi  # there already
  at_home="$(existing "$(dirname "$HOME_DIR")")"  # unpacked beside it, then renamed
  at_data="$(existing "$DATA")"
  free="$(df_field "$at_home" 4)" home_disk="$(df_field "$at_home" 6)"
  if [ "$free" -ge "$need" ]; then ok "disk: $((free / 1024)) GB free for the programs in $HOME_DIR"
  else fail "$free MB free for $HOME_DIR, $need MB needed" "free some space, or choose another place with --home"; fi
  data_free="$(df_field "$at_data" 4)"
  [ "$home_disk" != "$(df_field "$at_data" 6)" ] || data_free=$((data_free - need))
  if [ "$data_free" -ge 2048 ]; then ok "disk: room for the data in $DATA"
  else warn "little room for the data in $DATA" "2 GB or more is recommended, or choose another place with --data"; fi
  if [ -d "$HOME_DIR" ] && [ "$(stat -c %m "$HOME_DIR")" = "$HOME_DIR" ]; then
    fail "$HOME_DIR is a disk of its own (a mount point)" "choose a folder on it: --home $HOME_DIR/georeg"
  fi
  if [ $MODE = user ] && { [ ! -w "$at_home" ] || [ ! -w "$at_data" ]; }; then
    fail "you cannot write in $at_home or $at_data" "choose folders of your own with --home and --data"
  fi
  case ",$(awk -v m="$home_disk" '$2 == m {o = $4} END {print o}' /proc/mounts)," in
    *,noexec,*) fail "programs may not run from $at_home (noexec)" "choose another place with --home" ;;
  esac
}

check_port() {
  if ! listening "$PORT"; then ok "port $PORT is free"
  elif own_port "$PORT"; then ok "port $PORT is georeg's own"
  elif [ -n "${GEOREG_ASKS_PORT:-}" ]; then ok "port $PORT is taken: you choose another below"
  else fail "another program uses port $PORT" "choose another with --port"; fi
}

check_gpu() {
  local count driver
  count="$(nvidia_gpus)"
  if [ "$count" = 0 ]; then ok "no NVIDIA GPU: georeg will use the processor"; return; fi
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sed -n 1p)" || driver=""
  if [ -z "$driver" ]; then fail "$count NVIDIA GPU(s), but no working driver (nvidia-smi shows none)" "install NVIDIA's driver, 580 or later (CUDA itself comes with georeg)"
  elif at_least 580 "$driver"; then ok "$count NVIDIA GPU(s), driver $driver"
  else fail "NVIDIA driver $driver is too old for georeg to use the GPU" "install driver 580 or later (CUDA itself comes with georeg)"; fi
}

check_folders() {
  local item path
  for item in ${FOLDERS[@]+"${FOLDERS[@]}"}; do
    path="${item#*=}"
    if [ -n "$(hidden "$path")" ]; then fail "folder ${item%%=*}: $path cannot be used, $(hidden "$path")" "choose another folder"
    elif [ ! -d "$path" ]; then fail "folder ${item%%=*}: $path is not there" "make it or mount it first"
    elif [ $MODE = user ] && { [ ! -r "$path" ] || [ ! -x "$path" ]; }; then fail "folder ${item%%=*}: you cannot read $path" "ask its owner for access"
    else ok "folder ${item%%=*}: $path"; fi
  done
}

check_data() {
  if [ -d "$DATA" ] && [ ! -e "$DATA/server.json" ] && [ -n "$(ls -A "$DATA" 2>/dev/null)" ]; then
    fail "$DATA holds files that are not georeg's" "choose an empty or new folder with --data"
  fi
  if [ -e "$HOME_DIR" ] && [ ! -e "$CONF" ] && [ -n "$(ls -A "$HOME_DIR" 2>/dev/null)" ]; then
    fail "$HOME_DIR holds files that are not georeg's" "choose another folder with --home"
  fi
}

check_shared() {
  local file
  [ "$SHARED" = 1 ] || return 0
  for file in ${CERT:+"$CERT" "$CERT_KEY"} ${PASSWORD_FILE:+"$PASSWORD_FILE"}; do
    if [ -f "$file" ] && [ -r "$file" ]; then ok "$file can be read"
    else fail "$file cannot be read" "give the full path of a file you may read"; fi
  done
  if [ $MODE = user ]; then ok "other computers: if this machine has a firewall, its administrator opens port $PORT"
  elif firewall_runs; then ok "other computers: firewalld runs here$([ $FIREWALL = 0 ] || echo ", and install.sh opens georeg's port in it")"
  else ok "other computers: firewalld does not run here; any other firewall must let georeg's port in"; fi
}

parse_options "$@"
say "Checking this machine for georeg ($([ $MODE = system ] && echo "machine-wide" || echo "for $(id -un) alone"))"
check_system; check_tools; check_libraries; check_systemd; check_processor; check_memory
check_disk; check_data
check_port; check_shared; check_gpu; check_folders
say
if [ $FAILED -gt 0 ]; then say "$FAILED failed, $WARNED warnings: georeg cannot be installed yet"; exit 2; fi
say "Everything georeg needs is here ($WARNED warnings)"
