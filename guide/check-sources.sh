#!/usr/bin/env bash
# Run from the root of the methods export.
set -euo pipefail

paths=$(sed -n \
  -e 's|^\[[^]]*\]: https://github.com/caniko/bekiper/blob/methods/\([^ #]*\).*|\1|p' \
  -e 's|^{{#include ../../\([^ }]*\)}}$|\1|p' \
  guide/src/*.md)
test -n "$paths"
while IFS= read -r path; do
  if [[ ! -f "$path" ]]; then
    printf 'Missing methods guide source: %s\n' "$path" >&2
    exit 1
  fi
done <<< "$paths"
