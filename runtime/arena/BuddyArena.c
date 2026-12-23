//===- BuddyArena.c - Per-call bump arena for model libraries -------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Linked into the model library of a buddy-codegen model whose spec sets
// "arena": true (docs/ModelMemoryOptions.md). The model is then lowered with
// -finalize-memref-to-llvm=use-generic-functions=true and without the buffer
// deallocation passes, so every buffer it allocates comes from the functions
// below: allocations bump a pointer in one reserved address range, and the
// generated ModelSession calls buddy_arena_reset() before each forward call,
// after it has copied out the results of the previous one. A free gives its
// buffer back only when it is the last one allocated (the scratch buffers a
// kernel frees in the reverse order of their allocations); the others are
// freed with the whole call. The arena holds the call's other buffers at
// once: its size is the sum of those allocations, not their peak. Only the
// pages that are touched take memory; they stay mapped and are reused by the
// next calls.
//
// Environment:
//   BUDDY_ARENA_RESERVE_MB   address range reserved (default 16384)
//   BUDDY_ARENA_PREFAULT_MB  pages faulted in when the library is loaded
//                            instead of during the first call (default
//                            BUDDY_ARENA_DEFAULT_PREFAULT_MB: the spec's
//                            "arena_prefault_mb", else 512)
//   BUDDY_ARENA_STATS=1      print the largest call's usage at exit
//
//===----------------------------------------------------------------------===//

#define _GNU_SOURCE
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

#define HIDDEN __attribute__((visibility("hidden")))

#ifndef BUDDY_ARENA_DEFAULT_PREFAULT_MB
#define BUDDY_ARENA_DEFAULT_PREFAULT_MB 512
#endif

static char *arenaBase;
static size_t arenaSize;
static _Atomic size_t arenaUsed;
static _Atomic size_t arenaHigh; // the most used at once, for the statistics

// arenaHigh = max(arenaHigh, used), atomically: threads allocate at once.
static void noteHigh(size_t used) {
  size_t high = atomic_load_explicit(&arenaHigh, memory_order_relaxed);
  while (used > high && !atomic_compare_exchange_weak_explicit(
                            &arenaHigh, &high, used, memory_order_relaxed,
                            memory_order_relaxed))
    ;
}

static size_t envMiB(const char *name, size_t fallback) {
  const char *e = getenv(name);
  return (e && *e ? (size_t)strtoull(e, NULL, 10) : fallback) << 20;
}

static void arenaStats(void) {
  noteHigh(atomic_load(&arenaUsed));
  fprintf(stderr, "[BuddyArena] largest call: %zu MiB of %zu MiB reserved\n",
          atomic_load(&arenaHigh) >> 20, arenaSize >> 20);
}

// Reserves the range when the library is loaded, before any forward call
// (and so before any OpenMP thread allocates).
__attribute__((constructor)) static void arenaInit(void) {
  arenaSize = envMiB("BUDDY_ARENA_RESERVE_MB", 16384);
  void *p = mmap(NULL, arenaSize, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) {
    perror("[BuddyArena] mmap");
    abort();
  }
#ifdef MADV_HUGEPAGE
  madvise(p, arenaSize, MADV_HUGEPAGE);
#endif
  // Otherwise the first call faults its pages in, and the page faults of
  // its threads serialize in the kernel (SpacemiT K3, int4 DeepSeek R1: the
  // first 64-token prefill call takes 0.12 s longer, of 0.57 s). 512 MiB
  // covers the calls of the int4 DeepSeek R1; a model whose calls take more
  // sets "arena_prefault_mb" in its spec (Qwen3-VL-30B-A3B, 1.3 GiB per
  // 64-token prefill call: the first one took 2.2 instead of 1.4 s). More
  // is faulted in when needed.
  size_t prefault =
      envMiB("BUDDY_ARENA_PREFAULT_MB", BUDDY_ARENA_DEFAULT_PREFAULT_MB);
  if (prefault > arenaSize)
    prefault = arenaSize;
#ifdef MADV_POPULATE_WRITE
  if (prefault)
    madvise(p, prefault, MADV_POPULATE_WRITE); // best effort
#endif
  const char *stats = getenv("BUDDY_ARENA_STATS");
  if (stats && stats[0] == '1')
    atexit(arenaStats);
  arenaBase = (char *)p;
}

// Called by the session before each forward call: the buffers of the
// previous call are dead.
void buddy_arena_reset(void) { noteHigh(atomic_exchange(&arenaUsed, 0)); }

// Each buffer is preceded by its range [start, end) of offsets in the arena
// (the 16 bytes before it), which a free reads.
typedef struct {
  size_t start, end;
} ArenaHeader;

__attribute__((noreturn)) static void outOfSpace(void) {
  fprintf(stderr,
          "[BuddyArena] out of space: a forward call needs more than %zu "
          "MiB (set BUDDY_ARENA_RESERVE_MB)\n",
          arenaSize >> 20);
  abort();
}

HIDDEN void *_mlir_memref_to_llvm_aligned_alloc(size_t alignment, size_t size) {
  if (alignment < 64)
    alignment = 64;
  // A size or an alignment larger than the whole range cannot fit; checked
  // first so that `need` below cannot overflow.
  if (size > arenaSize || alignment > arenaSize)
    outOfSpace();
  // Room for the header and the alignment, in multiples of 64 bytes so that
  // the next allocation starts 64-byte aligned.
  size_t need = (size + alignment + 64 + 63) & ~(size_t)63;
  size_t offset = atomic_fetch_add(&arenaUsed, need);
  if (offset > arenaSize || need > arenaSize - offset)
    outOfSpace();
  noteHigh(offset + need);
  uintptr_t p = (uintptr_t)(arenaBase + offset) + 64;
  p = (p + alignment - 1) & ~(uintptr_t)(alignment - 1);
  ArenaHeader *h = (ArenaHeader *)p - 1;
  h->start = offset;
  h->end = offset + need;
  return (void *)p;
}

HIDDEN void *_mlir_memref_to_llvm_alloc(size_t size) {
  return _mlir_memref_to_llvm_aligned_alloc(64, size);
}

// Gives the buffer back if it is the last one allocated (nothing allocated
// after it, even by another thread: the compare-and-swap then fails).
HIDDEN void _mlir_memref_to_llvm_free(void *ptr) {
  if (!ptr)
    return;
  ArenaHeader *h = (ArenaHeader *)ptr - 1;
  size_t end = h->end;
  atomic_compare_exchange_strong(&arenaUsed, &end, h->start);
}
