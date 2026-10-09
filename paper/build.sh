#!/usr/bin/env sh
# Build the CRYPTA paper with Tectonic.
# Usage:  sh build.sh          (from paper/)
#         sh paper/build.sh    (from repo root)
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
"$DIR/../tools/tectonic.exe" main.tex "$@"
