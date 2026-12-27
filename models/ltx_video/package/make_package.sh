#!/usr/bin/env bash
# Assemble the self-contained riscv64 package of a built LTX-Video model.
#
# Usage: make_package.sh <model build dir> <riscv64 buddy-cli> \
#          <riscv gnu toolchain> <assets dir> <output dir> [patchelf]
#
# The weights of the text encoder (9.5 GB), which only --prompt needs, are a
# part of their own: <output dir>-text-encoder, to be unpacked over the package.
#
# <assets dir> holds what goes into the package as is: assets/ (first frame,
# prompt, font) and licenses/. The output directory must not exist.
set -euo pipefail
M="$1"; CLI="$2"; TC="$3"; ASSETS="$4"; OUT="$5"; PATCHELF="${6:-patchelf}"
HERE="$(cd "$(dirname "$0")" && pwd)"
T="$OUT-text-encoder"
for d in "$OUT" "$T"; do
  [[ ! -e "$d" ]] || { echo "$d exists" >&2; exit 1; }
done
STRIP="$TC/bin/riscv64-unknown-linux-gnu-strip"
D="$OUT/models/ltx_video"
mkdir -p "$OUT/bin" "$OUT/lib" "$D" "$OUT/output"

install -m 755 "$CLI" "$OUT/bin/buddy-cli"
for lib in libstdc++.so.6 libgcc_s.so.1; do
  src="$(find -L "$TC/sysroot" "$TC/riscv64-unknown-linux-gnu/lib" -name "$lib" -print -quit)"
  install -m 755 "$src" "$OUT/lib/$lib"
done
install -m 644 "$M"/{ltx_video.rax,arg0.data,conditions.bin,tokenizer.json} "$D/"
mkdir -p "$T/models/ltx_video"
install -m 644 "$M/text_encoder.data" "$T/models/ltx_video/"
( cd "$T" && sha256sum models/ltx_video/text_encoder.data > TEXT_ENCODER.SHA256 )
install -m 755 "$M/ffmpeg" "$M"/*.so "$M"/libmlir_*.so.* "$D/"
"$STRIP" "$OUT/bin/buddy-cli" "$OUT"/lib/* "$D"/*.so*
# Only paths inside the package.
"$PATCHELF" --set-rpath '$ORIGIN/../lib' "$OUT/bin/buddy-cli"
for f in "$D"/*.so*; do "$PATCHELF" --set-rpath '$ORIGIN:$ORIGIN/../../lib' "$f"; done
"$PATCHELF" --set-rpath '$ORIGIN' "$OUT/lib/libstdc++.so.6"
# Source paths in assertion messages: overwrite the home directory of the
# build machine, keeping the length of the strings.
python3 - "$HOME" "$OUT"/bin/* "$OUT"/lib/* "$D"/*.so* "$D/ffmpeg" <<'PY'
import sys

home = sys.argv[1].encode()
for path in sys.argv[2:]:
    with open(path, "r+b") as f:
        data = f.read()
        f.seek(0)
        f.write(data.replace(home, b"/build".ljust(len(home), b"_")[: len(home)]))
PY

cp -r "$ASSETS"/. "$OUT/"
sed 's#(\.\./\.\./docs/#(https://github.com/buddy-compiler/buddy-mlir/blob/main/docs/#' \
  "$HERE/../README.md" > "$OUT/README.md"
# What re-creates conditions.bin.
mkdir -p "$OUT/tools/assets" "$OUT/tools/codegen" "$OUT/tools/specs"
cp "$HERE/../assets/make_first_frame.py" "$OUT/tools/assets/"
cp "$HERE/../codegen/prepare_conditions.py" "$OUT/tools/codegen/"
cp "$HERE/../specs/k3_ime_512x288.json" "$OUT/tools/specs/"
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -P 8 -n 1 sha256sum | sort -k2 > SHA256SUMS )
if grep -rl --exclude=arg0.data -e "$HOME" "$OUT" 2>/dev/null | grep .; then
  echo "error: a developer path is in the files above" >&2; exit 1
fi
for f in "$OUT/bin/buddy-cli" "$D"/*.so* "$D/ffmpeg"; do
  if readelf -d "$f" 2>/dev/null | grep -E "RPATH|RUNPATH" | grep -v ORIGIN; then
    echo "error: absolute search path in $f" >&2; exit 1
  fi
done
du -sh "$OUT" "$T"
