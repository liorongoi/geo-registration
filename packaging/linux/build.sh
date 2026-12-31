#!/usr/bin/env bash
# Downloads everything georeg needs and makes the offline Linux package from this checkout
# (ADR 0021): one tar with install.sh, check.sh, uninstall.sh and the programs. Run it on a
# connected Linux x86-64 machine with uv, Node 22 and git; carry the tar to the machine
# that gets georeg, which downloads nothing.
#
#   git pull                             # the newest georeg
#   packaging/linux/build.sh             # into build/linux
#   packaging/linux/build.sh --fast      # packed quickly (a larger file), to try something
#
# Every download is checked against a pinned hash (uv.lock, build-requirements.txt,
# weights.toml, downloads.toml; npm's lock file for the web app).
set -euo pipefail
umask 022
export LC_ALL=C
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$REPO/build/linux" LEVEL=6
#: The oldest glibc the package runs on (PyTorch's own floor), and uv's name for it.
GLIBC=2.28
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ $# -ge 2 ] || { echo "--out needs a folder" >&2; exit 2; }; OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; shift ;;
    --fast) LEVEL=1 ;;
    *) echo "usage: build.sh [--out FOLDER] [--fast]" >&2; exit 2 ;;
  esac
  shift
done
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "build on Linux x86-64" >&2; exit 2; }
for tool in uv npm git tar sha256sum; do
  command -v $tool >/dev/null || { echo "missing: $tool" >&2; exit 2; }
done
cd "$REPO"
VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n 1)"
COMMIT="$(git rev-parse --short=10 HEAD)$([ -z "$(git status --porcelain)" ] || echo -modified)"
NAME="georeg-$VERSION-linux-x86_64"
mkdir -p "$OUT"
WORK="$(mktemp -d "$OUT/work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/stage" PACKAGE="$WORK/$NAME"
mkdir -p "$STAGE" "$PACKAGE"

echo "1/6 Python 3.12 (a relocatable CPython build, through uv)"
uv python install 3.12 --install-dir "$WORK/uv-python" --no-bin
py="$(find "$WORK/uv-python" -maxdepth 1 -type d -name 'cpython-3.12.*-linux-x86_64-gnu' | head -n 1)"
[ -n "$py" ] || { echo "uv installed no Python 3.12" >&2; exit 2; }
mv "$py" "$STAGE/python"
rm -f "$STAGE"/python/lib/python3.12/EXTERNALLY-MANAGED
PYTHON="$STAGE/python/bin/python3.12"

echo "2/6 The locked packages, checked against uv.lock's hashes"
uv export --frozen --no-dev --no-emit-project --quiet --format requirements-txt -o "$WORK/requirements.txt"
uv pip install --quiet --python "$PYTHON" --python-platform "x86_64-manylinux_${GLIBC/./_}" \
  --only-binary :all: --require-hashes --no-deps --link-mode copy -r "$WORK/requirements.txt"

echo "3/6 The web app and georeg itself"
(cd web && npm ci --no-audit --no-fund && npm run build)
uv build --quiet --wheel --out-dir "$WORK/wheel" --require-hashes \
  --build-constraints packaging/container/build-requirements.txt
uv pip install --quiet --python "$PYTHON" --no-deps --link-mode copy "$WORK"/wheel/georeg-*.whl

echo "4/6 The matcher weights and PostgreSQL, checked against their SHA-256"
for m in src/georeg/matching/weights.toml packaging/linux/downloads.toml; do
  [[ "$(uv run --frozen georeg-data validate "$m")" = *"(frozen,"* ]] ||
    { echo "$m is not frozen, so its downloads would not be checked" >&2; exit 2; }
  uv run --frozen georeg-data fetch "$m" --root "$WORK/fetched"
done
# GEOREG_WEIGHTS names a fetch root: <root>/weights/<item>/<file>.
mkdir -p "$STAGE/weights" "$STAGE/pgsql"
mv "$WORK/fetched/weights" "$STAGE/weights/"
"$PYTHON" -I - "$WORK"/fetched/linux-bundle/postgresql/*.jar "$STAGE/pgsql" <<'EOF'
import io, sys, tarfile, zipfile
with zipfile.ZipFile(sys.argv[1]) as jar:
    inner = jar.read("postgres-linux-x86_64.txz")
with tarfile.open(fileobj=io.BytesIO(inner)) as tar:
    tar.extractall(sys.argv[2], filter="data")
EOF
"$STAGE/pgsql/bin/postgres" --version | sed 's/^.*) \([0-9]*\).*$/\1/' > "$STAGE/pgsql/PG_MAJOR"

# pip's commands name this build's folder in their first line, gone when it ends: georeg's
# own runs from wherever it is unpacked, and the others are not needed.
grep -lIF "$WORK" "$STAGE"/python/bin/* | xargs -r rm -f
install -D -m 755 /dev/stdin "$STAGE/bin/georeg" <<'EOF'
#!/bin/sh
# georeg's command line (georeg --help).
home="$(dirname "$(dirname "$(readlink -f "$0")")")"
export GEOREG_WEIGHTS="${GEOREG_WEIGHTS:-$home/weights}"
exec "$home/python/bin/python3.12" -I -X utf8 -m georeg.cli "$@"
EOF

echo "5/6 Checking the bundle"
"$STAGE/bin/georeg" --help >/dev/null
# What only compiles C or C++ against the packages: size.
rm -rf "$STAGE"/python/lib/python3.12/site-packages/torch/{include,share} "$STAGE"/python/include
rm -f "$STAGE"/pgsql/lib/*.a
# The kernels' and modules' byte code, by content: the services may not write it here.
"$PYTHON" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$STAGE/python/lib/python3.12" >/dev/null || true
mkdir "$WORK/numba"
GEOREG_WEIGHTS="$STAGE/weights" NUMBA_CACHE_DIR="$WORK/numba" "$PYTHON" -I -B tools/check_contents.py
# Nothing in it may need a newer system than the package promises.
newest="$(find "$STAGE" -type f \( -name '*.so*' -o -path '*/bin/*' \) -print0 |
  xargs -0 grep -ahoE 'GLIBC_2\.[0-9]{1,2}\b' | sort -Vu | tail -n 1 || true)"
echo "newest glibc symbol: $newest"
[ "$(printf '%s\n%s\n' "$newest" "GLIBC_$GLIBC" | sort -V | tail -n 1)" = "GLIBC_$GLIBC" ] ||
  { echo "something in the bundle needs $newest, above $GLIBC" >&2; exit 2; }

echo "6/6 The package"
if command -v pigz >/dev/null; then zip=(pigz "-$LEVEL"); else zip=(gzip "-$LEVEL"); fi
# Hashed as it is written: it is over 3 GB, and reading it again takes a while.
SUM="$(tar -C "$STAGE" --sort=name --owner=0 --group=0 --numeric-owner -cf - . | "${zip[@]}" |
  tee "$PACKAGE/payload.tar.gz" | sha256sum | cut -d ' ' -f 1)"
for f in install.sh check.sh uninstall.sh; do install -m 755 "packaging/linux/$f" "$PACKAGE/$f"; done
install -m 644 packaging/linux/common.sh packaging/linux/README.txt "$PACKAGE/"
printf 'version=%s\ncommit=%s\nbuild=%s\nglibc=%s\ninstalled_mb=%s\n' "$VERSION" "$COMMIT" \
  "${SUM:0:16}" "$GLIBC" "$(du -sm "$STAGE" | cut -f1)" > "$PACKAGE/VERSION"
(cd "$PACKAGE" && sha256sum -- *.sh README.txt VERSION && echo "$SUM  payload.tar.gz") > "$WORK/SHA256SUMS"
mv "$WORK/SHA256SUMS" "$PACKAGE/"
SUM="$(tar -C "$WORK" --owner=0 --group=0 --numeric-owner -cf - "$NAME" | tee "$OUT/$NAME.tar" | sha256sum | cut -d ' ' -f 1)"
echo "$SUM  $NAME.tar" > "$OUT/$NAME.tar.sha256"
echo "built $OUT/$NAME.tar ($(du -m "$OUT/$NAME.tar" | cut -f1) MB, georeg $VERSION at $COMMIT)"
