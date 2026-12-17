#!/usr/bin/env bash
# Run from the standalone methods export. No publishing or system installs.
set -euo pipefail

build=$(realpath -m -- "${1:?usage: build-wheel.sh BUILD_DIR}")
root=$(pwd -P)
case "$build" in
  "$root"|"$root"/*)
    echo "BUILD_DIR must be outside the export: $build" >&2
    exit 1
    ;;
esac
git rev-parse --is-inside-work-tree >/dev/null
test "$(git rev-parse --show-toplevel)" = "$root"
git diff --quiet
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git diff --cached --quiet
fi
test -z "$(git ls-files --others)"
tree=$(git write-tree)

image=quay.io/pypa/manylinux_2_28_x86_64@sha256:d086f64cddcace250ef0f0073583c51b8298159303290a730c9f59bd91edfd2c
target=x86_64-unknown-linux-gnu
rust=1.98.1-$target
toolchain=$(dirname "$(dirname "$(rustup which --toolchain "$rust" rustc)")")
manifest=rust/bekiper-methods-py/Cargo.toml
notices=rust/bekiper-methods-py/THIRD-PARTY-NOTICES

mkdir -p "$build"
exec 9>"$build/.lock"
flock -n 9 || {
  echo "Another build-wheel.sh run is using $build" >&2
  exit 1
}
out=$(mktemp -d "$build/release.XXXXXX")
src=$(realpath -- "$(mktemp -d -t bekiper-methods-src.XXXXXX)")
cleanup() {
  chmod -R u+w "$src" 2>/dev/null || true
  rm -rf -- "$src"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
case "$src" in
  "$build"|"$build"/*)
    echo "Source snapshot must be outside BUILD_DIR: $src" >&2
    exit 1
    ;;
esac
# Extract $tree without external attributes or CRLF filters, then verify raw
# bytes, paths, symlinks, and executable modes directly against git ls-tree
# (no Git clean/filter conversions or template attributes).
GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
  git -c core.attributesFile=/dev/null -c core.autocrlf=false \
  archive --format=tar "$tree" | tar -x -C "$src"
python3 -IB - "$tree" "$src" <<'VERIFY_TREE'
import hashlib, os, stat, subprocess, sys

tree, src = sys.argv[1], sys.argv[2]
raw = subprocess.check_output(["git", "ls-tree", "-r", "-z", tree])
expected = {}
for rec in raw.split(b"\0"):
    if not rec:
        continue
    meta, path_b = rec.split(b"\t", 1)
    mode_b, kind_b, oid_b = meta.split(b" ")
    if kind_b != b"blob":
        raise SystemExit(f"unsupported tree entry {kind_b!r} for {path_b!r}")
    expected[os.fsdecode(path_b)] = (mode_b.decode(), oid_b.decode())

seen = set()
for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
    entries = list(filenames)
    for name in list(dirnames):
        if stat.S_ISLNK(os.lstat(os.path.join(dirpath, name)).st_mode):
            dirnames.remove(name)
            entries.append(name)
    if not dirnames and not entries and dirpath != src:
        raise SystemExit(f"unexpected empty directory in snapshot: {dirpath}")
    for name in entries:
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, src)
        seen.add(rel)
        if rel not in expected:
            raise SystemExit(f"unexpected file in snapshot: {rel}")
        mode, expected_oid = expected[rel]
        if len(expected_oid) != 40:
            raise SystemExit(f"expected SHA-1 oid for {rel}")
        st = os.lstat(full)
        if mode == "120000":
            if not stat.S_ISLNK(st.st_mode):
                raise SystemExit(f"expected symlink: {rel}")
            data = os.fsencode(os.readlink(full))
        elif mode in ("100644", "100755"):
            if not stat.S_ISREG(st.st_mode):
                raise SystemExit(f"expected regular file: {rel}")
            if bool(st.st_mode & stat.S_IXUSR) != (mode == "100755"):
                raise SystemExit(f"mode mismatch: {rel}")
            with open(full, "rb") as fh:
                data = fh.read()
        else:
            raise SystemExit(f"unsupported git mode {mode} for {rel}")
        got_oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if got_oid != expected_oid:
            raise SystemExit(f"raw byte mismatch for {rel}: {got_oid} != {expected_oid}")

missing = set(expected) - seen
if missing:
    raise SystemExit(f"missing files in snapshot: {sorted(missing)[:5]}")
VERIFY_TREE
chmod -R a-w "$src"

test "$(cargo about --version)" = 'cargo-about 0.9.0'
test "$(cargo deny --version)" = 'cargo-deny 0.20.2'
(
  cd "$src"
  cargo deny --manifest-path "$manifest" --locked --exclude-dev --target "$target" --features static-hdf5 check licenses
  python3 -B release/methods/notices.py > "$out/THIRD-PARTY-NOTICES"
  if ! cmp "$notices" "$out/THIRD-PARTY-NOTICES"; then
    echo "Stale wheel notices; review the regenerated file: $out/THIRD-PARTY-NOTICES" >&2
    exit 1
  fi
)

podman run --rm -i --userns=keep-id --cgroups=disabled \
  -v "$build:/build" -v "$src:/src:ro" -v "$toolchain:/toolchain:ro" -w /src \
  "$image" bash -es -- "/build/${out##*/}" "$target" <<'CONTAINER'
set -euo pipefail
out=$1 target=$2
export PATH="/toolchain/bin:$PATH" CARGO_HOME=/build/cargo CARGO_TARGET_DIR=/build/target
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_PANIC=unwind
export POLARS_MAX_THREADS=4 RAYON_NUM_THREADS=4
python=/opt/python/cp312-cp312/bin/python
tests=rust/bekiper-methods-py/tests
"$python" -m venv "$out/tools"
"$out/tools/bin/python" -Im pip install 'maturin==1.16.0' 'numpy==2.5.5' 'pytest==9.2.0' 'pyarrow==26.0.1'

rustc -vV | grep -Fx "host: $target"
rustc --version
"$out/tools/bin/maturin" build --manifest-path rust/bekiper-methods-py/Cargo.toml \
  --locked --release --compatibility manylinux_2_28 --auditwheel check -j 4 -i "$python" -o "$out"
wheel=$(find "$out" -maxdepth 1 -name '*-cp312-abi3-manylinux_2_28_x86_64.whl' -print)
test -f "$wheel"
auditwheel show "$wheel" | tee "$out/auditwheel.txt"
grep -F '"manylinux_2_28_x86_64"' "$out/auditwheel.txt"
"$python" - "$wheel" <<'VERIFY'
import sys
from pathlib import Path
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as wheel:
    (name,) = (name for name in wheel.namelist() if name.endswith('.dist-info/licenses/THIRD-PARTY-NOTICES'))
    assert wheel.read(name) == Path('rust/bekiper-methods-py/THIRD-PARTY-NOTICES').read_bytes()
    print(f'Verified {name}')
    (extension,) = (name for name in wheel.namelist() if name.endswith('.abi3.so'))
    Path(sys.argv[1]).with_suffix('.so').write_bytes(wheel.read(extension))
VERIFY
readelf -d "${wheel%.whl}.so" | grep NEEDED | tee "$out/needed.txt"
if grep -Eiq 'hdf5|liblz4|libzstd' "$out/needed.txt"; then
  echo 'Expected HDF5, lz4 and zstd to be statically linked' >&2
  exit 1
fi
rm -- "${wheel%.whl}.so"
stat -c '%n %s bytes' "$wheel"

"$python" -m venv "$out/smoke"
"$out/smoke/bin/python" -Im pip install 'numpy==2.5.5' "$wheel"
"$out/smoke/bin/python" -I "$tests/smoke_wheel.py"

cargo build --locked --release -p bekiper-methods -p bekiper-methods-py \
  --features bekiper-methods/cli,bekiper-methods-py/static-hdf5 -j 4
"$out/tools/bin/python" -Im pip install --no-deps "$wheel"
BEKIPER_METHODS_CLI=/build/target/release/bekiper-methods \
  "$out/tools/bin/python" -Im pytest -p no:cacheprovider -q "$tests"
CONTAINER
test -f "$out/auditwheel.txt"
# Written only after every check above passed on the isolated $tree snapshot;
# attach SHA256SUMS with the wheel and sign the release tag from QUALIFICATION
# (git tag -s -F).
(
  cd "$out"
  shopt -s nullglob
  wheels=(bekiper_methods-*-cp312-abi3-manylinux_2_28_x86_64.whl)
  test "${#wheels[@]}" -eq 1
  sha256sum -- "${wheels[0]}" > SHA256SUMS
  {
    printf 'tree %s\n' "$tree"
    cat SHA256SUMS
  } > QUALIFICATION
)
cat "$out/QUALIFICATION"
printf '%s\n' "$out" > "$build/latest-qualified-release"
printf 'Qualified wheel directory: %s\n' "$out"
