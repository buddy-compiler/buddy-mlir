// clang-format off
// RUN: clang -std=c11 -O2 -Wall -Wextra -Werror %s \
// RUN:   %S/../../../runtime/xsai/BuddyXsaiAllocator.c -pthread -o %t
// RUN: env BUDDY_XSAI_ALLOC_MODE=anon BUDDY_XSAI_POOL_MB=1 %t
// clang-format on
//
// Exercise the allocator itself: over-aligned requests, reuse after adjacent
// frees, and independent concurrent allocations must preserve live data.

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void *buddy_xsai_alloc(size_t bytes);
void *buddy_xsai_aligned_alloc(size_t alignment, size_t bytes);
void buddy_xsai_free(void *pointer);
void *_mlir_memref_to_llvm_alloc(size_t bytes);
void *_mlir_memref_to_llvm_aligned_alloc(size_t alignment, size_t bytes);
void _mlir_memref_to_llvm_free(void *pointer);

static void *worker(void *argument) {
  uintptr_t id = (uintptr_t)argument;
  uint32_t state = (uint32_t)id + 1;
  for (int i = 0; i < 2000; ++i) {
    state = state * 1664525u + 1013904223u;
    size_t bytes = state % 8192 + 1;
    size_t alignment = i % 2 ? 64 : 4096;
    unsigned char value = (unsigned char)(state >> 24);
    unsigned char *data = buddy_xsai_aligned_alloc(alignment, bytes);
    assert((uintptr_t)data % alignment == 0);
    memset(data, value, bytes);
    for (size_t j = 0; j < bytes; ++j)
      assert(data[j] == value);
    buddy_xsai_free(data);
  }
  return NULL;
}

int main(void) {
  const size_t poolBytes = (size_t)1 << 20;
  const size_t alignments[] = {1, 16, 64, 256, 4096, 65536};
  for (size_t i = 0; i < sizeof(alignments) / sizeof(alignments[0]); ++i) {
    size_t alignment = alignments[i];
    unsigned char *data = _mlir_memref_to_llvm_aligned_alloc(alignment, 10003);
    assert((uintptr_t)data % (alignment < 64 ? 64 : alignment) == 0);
    memset(data, 0x5a, 10003);
    _mlir_memref_to_llvm_free(data);
  }
  _mlir_memref_to_llvm_free(_mlir_memref_to_llvm_alloc(0));
  buddy_xsai_free(NULL);

  void *a = buddy_xsai_alloc(poolBytes / 4);
  void *b = buddy_xsai_alloc(poolBytes / 4);
  unsigned char *c = buddy_xsai_alloc(poolBytes / 4);
  memset(c, 0x73, poolBytes / 4);
  buddy_xsai_free(b);
  buddy_xsai_free(a);
  // Larger than either freed block and the trailing free range: adjacent
  // blocks must coalesce, without damaging the still-live third block.
  void *merged = buddy_xsai_alloc(500 * 1024);
  memset(merged, 0x19, 500 * 1024);
  for (size_t i = 0; i < poolBytes / 4; ++i)
    assert(c[i] == 0x73);
  buddy_xsai_free(c);
  buddy_xsai_free(merged);

  pthread_t threads[4];
  for (uintptr_t i = 0; i < 4; ++i)
    assert(pthread_create(&threads[i], NULL, worker, (void *)i) == 0);
  for (int i = 0; i < 4; ++i)
    assert(pthread_join(threads[i], NULL) == 0);

  // All aligned requests and concurrent allocations have returned their
  // complete spans. A single allocation can consume the entire pool again.
  void *whole = buddy_xsai_alloc(poolBytes - 64);
  memset(whole, 0xa5, poolBytes - 64);
  buddy_xsai_free(whole);
  puts("XSAI allocator: alignment, coalescing, concurrency PASS");
  return 0;
}
