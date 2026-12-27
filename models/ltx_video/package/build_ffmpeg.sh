#!/usr/bin/env bash
# Static riscv64 ffmpeg and ffprobe with libx264 (GPL-2.0-or-later), the MP4
# encoder of the package.
#
# Usage: build_ffmpeg.sh <riscv gnu toolchain> <source dir>
#
# <source dir> holds ffmpeg-7.1.1.tar.xz (https://ffmpeg.org/releases/) and
# x264/, a checkout of https://code.videolan.org/videolan/x264.git at
# b35605ace3ddf7c1a5d67a2eb553f034aef41d55 whose config.sub knows riscv64
# (else replace it with a current one of GNU config). Results: prefix/ there.
set -euo pipefail
TC="$1"; D="$(cd "$2" && pwd)"; P="$D/prefix"; C="$TC/bin/riscv64-unknown-linux-gnu-"
echo "733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1  $D/ffmpeg-7.1.1.tar.xz" | sha256sum -c -
cd "$D/x264"
./configure --host=riscv64-linux-gnu --cross-prefix="$C" --prefix="$P" --enable-static --disable-cli --disable-opencl --disable-asm
make -j"$(nproc)" && make install
cd "$D"; rm -rf ffmpeg-7.1.1; tar xf ffmpeg-7.1.1.tar.xz; cd ffmpeg-7.1.1
export PATH="$TC/bin:$PATH"
PKG_CONFIG_LIBDIR="$P/lib/pkgconfig" ./configure --enable-cross-compile --cross-prefix=riscv64-unknown-linux-gnu- --arch=riscv64 --target-os=linux --pkg-config=pkg-config --pkg-config-flags=--static --disable-rvv \
  --enable-gpl --enable-libx264 --enable-static --disable-shared --extra-ldflags="-static -L../prefix/lib" --extra-cflags="-I../prefix/include" --extra-libs="-lpthread -lm" \
  --disable-everything --disable-network --disable-autodetect --disable-doc --disable-debug --disable-ffplay \
  --enable-encoder=libx264,rawvideo,png,wrapped_avframe --enable-decoder=h264,hevc,rawvideo,png --enable-parser=h264,png \
  --enable-muxer=mp4,rawvideo,null,image2,framemd5 --enable-demuxer=mov,rawvideo,image2 --enable-protocol=file,pipe \
  --enable-filter=scale,format,select,null,copy,vflip,signalstats,metadata,blackdetect,freezedetect,fps --enable-swscale || { tail -30 ffbuild/config.log; exit 1; }
make -j"$(nproc)"
"${C}strip" -o "$P/ffmpeg" ffmpeg; "${C}strip" -o "$P/ffprobe" ffprobe
