#!/usr/bin/env bash
# Assemble the self-contained riscv64 package of a built LTX-Video model.
#
# Usage: make_package.sh <model build dir> <riscv64 buddy-cli> \
#          <riscv gnu toolchain> <assets dir> <output dir> [patchelf]
#
# <assets dir> holds what goes into the package as is: licenses/ and sources/.
# The output directory must not exist.
set -euo pipefail
M="$1"; CLI="$2"; TC="$3"; ASSETS="$4"; OUT="$5"; PATCHELF="${6:-patchelf}"
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ ! -e "$OUT" ]] || { echo "$OUT exists" >&2; exit 1; }
STRIP="$TC/bin/riscv64-unknown-linux-gnu-strip"
D="$OUT/models/ltx_video"
mkdir -p "$OUT/bin" "$OUT/lib" "$D" "$OUT/output"

install -m 755 "$CLI" "$OUT/bin/buddy-cli"
for lib in libstdc++.so.6 libgcc_s.so.1; do
  src="$(find -L "$TC/sysroot" "$TC/riscv64-unknown-linux-gnu/lib" -name "$lib" -print -quit)"
  install -m 755 "$src" "$OUT/lib/$lib"
done
install -m 644 "$M"/{ltx_video.rax,arg0.data,text_encoder.data,tokenizer.json} "$D/"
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
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -P 8 -n 1 sha256sum | sort -k2 > SHA256SUMS )
if grep -rl --exclude={arg0,text_encoder}.data -e "$HOME" "$OUT" 2>/dev/null | grep .; then
  echo "error: a developer path is in the files above" >&2; exit 1
fi
for f in "$OUT/bin/buddy-cli" "$D"/*.so* "$D/ffmpeg"; do
  if readelf -d "$f" 2>/dev/null | grep -E "RPATH|RUNPATH" | grep -v ORIGIN; then
    echo "error: absolute search path in $f" >&2; exit 1
  fi
done
du -sh "$OUT"
