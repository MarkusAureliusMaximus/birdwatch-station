#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
OUT_BIN="${HOME}/.local/bin/kinect_grabber"
mkdir -p "${HOME}/.local/bin" "$ROOT/data/live"

export PKG_CONFIG_PATH="${HOME}/.local/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="${HOME}/.local/lib:${LD_LIBRARY_PATH:-}"

cflags=( $(pkg-config --cflags freenect2) )
libs=( $(pkg-config --libs freenect2) )

# libjpeg-turbo (SIMD) — much faster than stb JPEG at 1080p
if pkg-config --exists libturbojpeg 2>/dev/null; then
  cflags+=( $(pkg-config --cflags libturbojpeg) )
  libs+=( $(pkg-config --libs libturbojpeg) )
else
  libs+=( -lturbojpeg )
fi

echo "Building kinect_grabber (shm + TurboJPEG) → $OUT_BIN"
# -lrt for shm_open on some distros; turbojpeg for optional --jpeg 1
libs+=( -lrt -lturbojpeg )
g++ -O3 -DNDEBUG -std=c++11 -march=native \
  -I"$SCRIPTS" \
  "${cflags[@]}" \
  "$SCRIPTS/kinect_grabber.cpp" \
  -o "$OUT_BIN" \
  "${libs[@]}" \
  -Wl,-rpath,"${HOME}/.local/lib"

cp -f "$OUT_BIN" "$SCRIPTS/kinect_grabber"
echo "OK: $OUT_BIN"
"$OUT_BIN" --help || true
