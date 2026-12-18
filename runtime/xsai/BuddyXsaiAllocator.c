//===- BuddyXsaiAllocator.c - Model-local XSAI physical memory pool
//--------===//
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
// Linked only into prefill_xsai_ame model libraries. The generated session and
// MLIR allocation hooks share this pool; libc malloc/free are not interposed.
// BUDDY_XSAI_PHYS_BASE must match a reserved-memory region of the guest DTB.
// BUDDY_XSAI_POOL_MB is its size in MiB (default 3000). The explicit test mode
// BUDDY_XSAI_ALLOC_MODE=anon uses anonymous pages, NOT physically contiguous
// RAM.
//
//===----------------------------------------------------------------------===//

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define HIDDEN __attribute__((visibility("hidden")))
#define ALIGNMENT ((size_t)64)

typedef struct FreeBlock {
  size_t bytes;
  struct FreeBlock *next;
} FreeBlock;

typedef struct {
  FreeBlock *block;
  size_t bytes;
} AllocationHeader;

static pthread_mutex_t poolLock = PTHREAD_MUTEX_INITIALIZER;
static void *poolBase;
static size_t poolBytes;
static FreeBlock *freeList;

static void fail(const char *message) {
  fprintf(stderr, "[BuddyXsaiAllocator] %s\n", message);
  abort();
}

static uint64_t parse(const char *name, const char *text) {
  char *end;
  errno = 0;
  if (!text || !*text || *text == '-') {
    fprintf(stderr, "[BuddyXsaiAllocator] %s must be an unsigned integer\n",
            name);
    abort();
  }
  unsigned long long value = strtoull(text, &end, 0);
  if (errno || *end) {
    fprintf(stderr, "[BuddyXsaiAllocator] invalid %s: %s\n", name, text);
    abort();
  }
  return (uint64_t)value;
}

// Called with poolLock held, once per loaded model library.
static void initialize(void) {
  const char *mode = getenv("BUDDY_XSAI_ALLOC_MODE");
  int anonymous = mode && strcmp(mode, "anon") == 0;
  if (mode && strcmp(mode, "phys") != 0 && !anonymous)
    fail("BUDDY_XSAI_ALLOC_MODE must be phys or anon");

  const char *size = getenv("BUDDY_XSAI_POOL_MB");
  uint64_t mib = size ? parse("BUDDY_XSAI_POOL_MB", size) : 3000;
  if (!mib || mib > (SIZE_MAX >> 20))
    fail("BUDDY_XSAI_POOL_MB is zero or too large");
  poolBytes = (size_t)mib << 20;

  int fd = -1;
  off_t offset = 0;
  uint64_t physicalBase = 0;
  if (!anonymous) {
    const char *base = getenv("BUDDY_XSAI_PHYS_BASE");
    if (!base || !*base)
      fail("set BUDDY_XSAI_PHYS_BASE to the DTB reserved-memory base; "
           "use BUDDY_XSAI_ALLOC_MODE=anon only for user-mode tests");
    physicalBase = parse("BUDDY_XSAI_PHYS_BASE", base);
    long pageSize = sysconf(_SC_PAGESIZE);
    if (pageSize <= 0 || physicalBase % (uint64_t)pageSize ||
        poolBytes % (size_t)pageSize)
      fail("physical pool base and size must be page-aligned");
    if (physicalBase > INT64_MAX ||
        poolBytes - 1 > (uint64_t)INT64_MAX - physicalBase)
      fail("physical pool does not fit in the mmap offset range");
    offset = (off_t)physicalBase;
    fd = open("/dev/mem", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
      perror("[BuddyXsaiAllocator] open /dev/mem");
      abort();
    }
  }

  void *mapped =
      mmap(NULL, poolBytes, PROT_READ | PROT_WRITE,
           anonymous ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, offset);
  int savedErrno = errno;
  if (fd >= 0)
    close(fd);
  if (mapped == MAP_FAILED) {
    errno = savedErrno;
    perror("[BuddyXsaiAllocator] mmap");
    abort();
  }
  poolBase = mapped;
  freeList = (FreeBlock *)mapped;
  freeList->bytes = poolBytes;
  freeList->next = NULL;
  if (anonymous)
    fprintf(stderr,
            "[BuddyXsaiAllocator] mode=anon bytes=%zu "
            "(test only; physical contiguity NOT guaranteed)\n",
            poolBytes);
  else
    fprintf(stderr,
            "[BuddyXsaiAllocator] mode=phys base=%#" PRIx64 " bytes=%zu\n",
            physicalBase, poolBytes);
}

static void *allocate(size_t alignment, size_t bytes) {
  if (!alignment || (alignment & (alignment - 1)))
    fail("allocation alignment must be a power of two");
  if (alignment < ALIGNMENT)
    alignment = ALIGNMENT;
  if (!bytes)
    bytes = 1;

  pthread_mutex_lock(&poolLock);
  if (!poolBase)
    initialize();

  FreeBlock **link = &freeList;
  while (*link) {
    FreeBlock *block = *link;
    uintptr_t raw = (uintptr_t)block + sizeof(AllocationHeader);
    if (raw > UINTPTR_MAX - (alignment - 1)) {
      link = &block->next;
      continue;
    }
    uintptr_t payload = (raw + alignment - 1) & ~(uintptr_t)(alignment - 1);
    size_t prefix = payload - (uintptr_t)block;
    if (prefix > block->bytes || bytes > block->bytes - prefix) {
      link = &block->next;
      continue;
    }
    // Every free block is a multiple of 64 bytes. Rounding a fitting request
    // up to 64 therefore still fits, without overflowing size_t.
    size_t used = (prefix + bytes + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
    size_t remaining = block->bytes - used;
    if (remaining) {
      FreeBlock *tail = (FreeBlock *)((char *)block + used);
      tail->bytes = remaining;
      tail->next = block->next;
      *link = tail;
    } else {
      *link = block->next;
    }
    AllocationHeader *header = (AllocationHeader *)payload - 1;
    header->block = block;
    header->bytes = used;
    pthread_mutex_unlock(&poolLock);
    return (void *)payload;
  }

  fprintf(stderr,
          "[BuddyXsaiAllocator] out of memory: requested %zu bytes "
          "aligned to %zu in a %zu-byte pool\n",
          bytes, alignment, poolBytes);
  abort();
}

static void deallocate(void *pointer) {
  if (!pointer)
    return;
  pthread_mutex_lock(&poolLock);
  uintptr_t address = (uintptr_t)pointer;
  uintptr_t base = (uintptr_t)poolBase;
  if (!poolBase || address < base + sizeof(AllocationHeader) ||
      address - base >= poolBytes)
    fail("free of a pointer outside this model's pool");

  AllocationHeader *header = (AllocationHeader *)pointer - 1;
  FreeBlock *block = header->block;
  size_t bytes = header->bytes;
  uintptr_t start = (uintptr_t)block;
  if (start < base || start - base >= poolBytes || (start - base) % ALIGNMENT ||
      !bytes || bytes % ALIGNMENT || bytes > poolBytes - (start - base))
    fail("invalid allocation header");

  FreeBlock *previous = NULL;
  FreeBlock **link = &freeList;
  while (*link && (uintptr_t)*link < start) {
    previous = *link;
    link = &(*link)->next;
  }
  block->bytes = bytes;
  block->next = *link;
  *link = block;
  if (block->next && (char *)block + block->bytes == (char *)block->next) {
    block->bytes += block->next->bytes;
    block->next = block->next->next;
  }
  if (previous && (char *)previous + previous->bytes == (char *)block) {
    previous->bytes += block->bytes;
    previous->next = block->next;
  }
  pthread_mutex_unlock(&poolLock);
}

void *buddy_xsai_alloc(size_t bytes) { return allocate(ALIGNMENT, bytes); }
void *buddy_xsai_aligned_alloc(size_t alignment, size_t bytes) {
  return allocate(alignment, bytes);
}
void buddy_xsai_free(void *pointer) { deallocate(pointer); }

HIDDEN void *_mlir_memref_to_llvm_alloc(size_t bytes) {
  return allocate(ALIGNMENT, bytes);
}
HIDDEN void *_mlir_memref_to_llvm_aligned_alloc(size_t alignment,
                                                size_t bytes) {
  return allocate(alignment, bytes);
}
HIDDEN void _mlir_memref_to_llvm_free(void *pointer) { deallocate(pointer); }

__attribute__((destructor)) static void destroy(void) {
  if (poolBase)
    munmap(poolBase, poolBytes);
}
