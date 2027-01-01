// REQUIRES: system-linux
// RUN: clang -std=gnu11 -O2 %s -o %t && env BUDDY_SPACEMIT_TCM=0 %t
// Licensed under the Apache License, Version 2.0. See LICENSE for details.

// Use two synthetic regions so the test can run without a K3 or /dev/tcm.
#define _GNU_SOURCE
#include <assert.h>
#include <sched.h>
#include <string.h>

static int testCpu;
#define sched_getcpu() testCpu
#include "../../../runtime/spacemit/BuddySpacemitTcm.c"
#undef sched_getcpu

static ByteBuffer acquire(int64_t bytes) {
  ByteBuffer buf;
  _mlir_ciface_buddy_spacemit_acquire_panels(&buf, bytes, 2);
  assert(buf.allocated && buf.allocated == buf.aligned && !buf.offset);
  assert(buf.size == bytes * 2 && buf.stride == 1);
  assert((uintptr_t)buf.aligned % 64 == 0);
  return buf;
}

int main(void) {
  static _Alignas(64) char scratch[256], legacy[256];
  assert(!numRegions);
  numRegions = 2;
  regionBase[0] = scratch;
  regionBase[1] = legacy;
  regionBytes[0] = regionBytes[1] = sizeof(scratch);
  cpuRegion[0] = 0;
  cpuRegion[1] = 1;
  ByteBuffer big = acquire(65);
  assert(big.allocated != scratch && big.allocated != scratch + 128);
  _mlir_ciface_buddy_spacemit_release_panels(&big);
  ByteBuffer a = acquire(64), b = acquire(64), busy = acquire(64);
  assert(a.allocated == scratch && b.allocated == scratch + 128);
  memset(a.aligned, 17, a.size);
  memset(b.aligned, 91, b.size);
  memset(busy.aligned, 0, busy.size);
  for (int i = 0; i < 128; ++i) {
    assert(a.aligned[i] == 17);
    assert(b.aligned[i] == 91);
  }
  _mlir_ciface_buddy_spacemit_release_panels(&busy);

  // Release after migration. The other half must stay occupied.
  testCpu = 1;
  _mlir_ciface_buddy_spacemit_release_panels(&a);
  testCpu = 0;
  a = acquire(64);
  assert(a.allocated == scratch);
  _mlir_ciface_buddy_spacemit_release_panels(&a);
  _mlir_ciface_buddy_spacemit_release_panels(&b);
  assert(!_mlir_ciface_buddy_spacemit_tcm_here(2, 256));

  // A persistent activation copy reserves the entire second region.
  assert(_mlir_ciface_buddy_spacemit_tcm_pair(1, 2, 256) == (intptr_t)legacy);
  testCpu = 1;
  assert(_mlir_ciface_buddy_spacemit_tcm_here(2, 128) == (intptr_t)legacy);
  assert(!_mlir_ciface_buddy_spacemit_tcm_pair(1, 1, 128));
  assert(!_mlir_ciface_buddy_spacemit_tcm_here(2, 257));
  ByteBuffer fallback = acquire(64);
  assert(fallback.allocated != legacy && fallback.allocated != legacy + 128);
  _mlir_ciface_buddy_spacemit_release_panels(&fallback);
  assert(_mlir_ciface_buddy_spacemit_tcm_here(2, 256) == (intptr_t)legacy);
}
