# RUN: %PYTHON %s buddy-opt 2>&1 | FileCheck %s
#
# runtime/arena/BuddyArena.c, the arena of models built with "arena": true
# (docs/ModelMemoryOptions.md). A function that allocates is lowered with the
# arena passes of compile_pipeline.py, linked with the arena and a C driver,
# and run: its buffers are bumped from one range, 64-byte aligned or more,
# frees do nothing, and buddy_arena_reset() makes the next call reuse the
# same memory.

import os
import shutil
import subprocess
import sys
import tempfile

from Inputs.runtime_test_utils import llc_target_args

SRC = os.environ["BUDDY_SRC_ROOT"]
sys.path.insert(0, os.path.join(SRC, "tools", "buddy-codegen"))
import compile_pipeline  # noqa: E402

# f(n) returns a buffer of n floats filled with 1.0, after allocating (and
# freeing) a scratch buffer of 3 floats aligned to 256 bytes.
MLIR = """
func.func @f(%n: index) -> memref<?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() alignment = 256 : memref<3xf32>
  memref.store %one, %t[%c0] : memref<3xf32>
  memref.dealloc %t : memref<3xf32>
  %b = memref.alloc(%n) : memref<?xf32>
  scf.for %i = %c0 to %n step %c1 {
    memref.store %one, %b[%i] : memref<?xf32>
  }
  return %b : memref<?xf32>
}
"""

DRIVER = r"""
#include <stdint.h>
#include <stdio.h>

typedef struct {
  float *allocated, *aligned;
  intptr_t offset, size, stride;
} Buf;
extern void _mlir_ciface_f(Buf *result, intptr_t n);
extern void buddy_arena_reset(void);

static Buf call(intptr_t n) {
  Buf b;
  _mlir_ciface_f(&b, n);
  float sum = 0;
  for (intptr_t i = 0; i < n; ++i)
    sum += b.aligned[i];
  printf("n=%ld sum=%g aligned64=%d\n", (long)n, sum,
         (int)((uintptr_t)b.aligned % 64 == 0));
  return b;
}

void *_mlir_memref_to_llvm_alloc(size_t size);
void _mlir_memref_to_llvm_free(void *ptr);

int main(void) {
  Buf a = call(1000);
  Buf b = call(10);  // same call: after a
  long gap = (long)((char *)b.aligned - (char *)a.aligned);
  printf("second buffer after the first: %d\n", gap >= 1000 * 4);
  buddy_arena_reset();
  Buf c = call(1000);  // next call: reuses a's memory
  printf("after reset, same address: %d\n", c.aligned == a.aligned);
  // a free gives back the last buffer allocated (a kernel's scratch freed
  // in reverse order), not an earlier one
  buddy_arena_reset();
  void *x = _mlir_memref_to_llvm_alloc(100);
  void *y = _mlir_memref_to_llvm_alloc(100);
  _mlir_memref_to_llvm_free(y);
  void *z = _mlir_memref_to_llvm_alloc(100);
  printf("last buffer freed, reused: %d\n", z == y);
  _mlir_memref_to_llvm_free(x);
  void *w = _mlir_memref_to_llvm_alloc(100);
  printf("earlier buffer freed, kept: %d\n", (char *)w > (char *)z);
  return 0;
}
"""

work = tempfile.mkdtemp()


def path(name):
    return os.path.join(work, name)


with open(path("f.mlir"), "w") as f:
    f.write(MLIR)
with open(path("driver.c"), "w") as f:
    f.write(DRIVER)

passes = [
    "-convert-scf-to-cf",
    *compile_pipeline.lower_to_llvm(arena=True),
]
llvm_ir = subprocess.run(
    [sys.argv[1], path("f.mlir"), *passes],
    capture_output=True,
    text=True,
    check=True,
).stdout
llvm_ir = subprocess.run(
    [shutil.which("mlir-translate"), "-mlir-to-llvmir"],
    input=llvm_ir,
    capture_output=True,
    text=True,
    check=True,
).stdout
with open(path("f.ll"), "w") as f:
    f.write(llvm_ir)
# CHECK: _mlir_memref_to_llvm_alloc 1, _mlir_memref_to_llvm_free 1, malloc 0, free 0
print(
    ", ".join(
        f"{fn} {int(f'@{fn}(' in llvm_ir)}"
        for fn in (
            "_mlir_memref_to_llvm_alloc",
            "_mlir_memref_to_llvm_free",
            "malloc",
            "free",
        )
    )
)

subprocess.run(
    [
        shutil.which("llc"),
        "-filetype=obj",
        "-relocation-model=pic",
        *llc_target_args(),
        path("f.ll"),
        "-o",
        path("f.o"),
    ],
    check=True,
)
cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
subprocess.run(
    [
        cc,
        "-O2",
        path("driver.c"),
        path("f.o"),
        os.path.join(SRC, "runtime", "arena", "BuddyArena.c"),
        "-o",
        path("run"),
    ],
    check=True,
)
env = dict(os.environ, BUDDY_ARENA_RESERVE_MB="64", BUDDY_ARENA_STATS="1")
run = subprocess.run([path("run")], capture_output=True, text=True, env=env)
print(run.stdout + run.stderr)
# CHECK: n=1000 sum=1000 aligned64=1
# CHECK-NEXT: n=10 sum=10 aligned64=1
# CHECK-NEXT: second buffer after the first: 1
# CHECK-NEXT: n=1000 sum=1000 aligned64=1
# CHECK-NEXT: after reset, same address: 1
# CHECK-NEXT: last buffer freed, reused: 1
# CHECK-NEXT: earlier buffer freed, kept: 1
# CHECK-NEXT: [BuddyArena] largest call: 0 MiB of 64 MiB reserved

# A call that needs more than the reserved range stops with a message.
with open(path("big.c"), "w") as f:
    f.write(DRIVER.replace("Buf a = call(1000);", "Buf a = call(20 << 20);"))
subprocess.run(
    [
        cc,
        "-O2",
        path("big.c"),
        path("f.o"),
        os.path.join(SRC, "runtime", "arena", "BuddyArena.c"),
        "-o",
        path("big"),
    ],
    check=True,
)
run = subprocess.run([path("big")], capture_output=True, text=True, env=env)
print("exit", "abort" if run.returncode != 0 else run.returncode)
print(run.stderr.strip())
# CHECK: exit abort
# CHECK-NEXT: [BuddyArena] out of space: a forward call needs more than 64 MiB (set BUDDY_ARENA_RESERVE_MB)

# The peak survives frees and resets; a size near SIZE_MAX is refused.
EDGES = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void *_mlir_memref_to_llvm_alloc(size_t size);
void _mlir_memref_to_llvm_free(void *ptr);
extern void buddy_arena_reset(void);
int main(int argc, char **argv) {
  if (argc > 1) {  // overflow
    void *p = _mlir_memref_to_llvm_alloc(SIZE_MAX - 127);
    printf("huge request returned %p\n", p);
    return 0;
  }
  void *big = _mlir_memref_to_llvm_alloc(8 << 20);
  memset(big, 1, 8 << 20);
  _mlir_memref_to_llvm_free(big);
  buddy_arena_reset();
  void *small = _mlir_memref_to_llvm_alloc(1 << 20);
  printf("small reuses the freed space: %d\n", small == big);
  return 0;
}
"""
# Threads allocating, filling, checking and freeing (LIFO) at once.
THREADS = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void *_mlir_memref_to_llvm_alloc(size_t size);
void _mlir_memref_to_llvm_free(void *ptr);
static int bad;
static pthread_barrier_t start;
static void *work(void *arg) {
  unsigned char id = (unsigned char)(uintptr_t)arg;
  pthread_barrier_wait(&start);  // all threads allocate at once
  // Each round allocates 50 buffers, so the threads raise the peak at once,
  // checks them and frees them in reverse order.
  for (int round = 0; round < 20; ++round) {
    unsigned char *b[50];
    size_t n[50];
    for (int i = 0; i < 50; ++i) {
      n[i] = 64 + (size_t)((round * 37 + i * 11 + id * 7) % 1000);
      b[i] = _mlir_memref_to_llvm_alloc(n[i]);
      memset(b[i], (unsigned char)(id * 50 + i), n[i]);
    }
    for (int i = 0; i < 50; ++i)
      for (size_t k = 0; k < n[i]; ++k)
        if (b[i][k] != (unsigned char)(id * 50 + i))
          __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
    for (int i = 49; i >= 0; --i)
      _mlir_memref_to_llvm_free(b[i]);
  }
  return NULL;
}
int main(void) {
  pthread_t t[8];
  pthread_barrier_init(&start, NULL, 8);
  for (uintptr_t i = 0; i < 8; ++i)
    pthread_create(&t[i], NULL, work, (void *)i);
  for (int i = 0; i < 8; ++i)
    pthread_join(t[i], NULL);
  printf("threads: buffers disjoint %d\n", !bad);
  return 0;
}
"""


def build(name, source, extra=()):
    with open(path(name + ".c"), "w") as f:
        f.write(source)
    return (
        subprocess.run(
            [
                cc,
                "-O1",
                "-g",
                *extra,
                path(name + ".c"),
                os.path.join(SRC, "runtime", "arena", "BuddyArena.c"),
                "-lpthread",
                "-o",
                path(name),
            ],
            capture_output=True,
        ).returncode
        == 0
    )


build("edges", EDGES)
run = subprocess.run([path("edges")], capture_output=True, text=True, env=env)
print(run.stdout + run.stderr.strip())
# CHECK: small reuses the freed space: 1
# CHECK-NEXT: [BuddyArena] largest call: 8 MiB of 64 MiB reserved
run = subprocess.run(
    [path("edges"), "huge"], capture_output=True, text=True, env=env
)
print("huge:", "abort" if run.returncode != 0 else run.stdout.strip())
print(run.stderr.strip().splitlines()[0])
# CHECK: huge: abort
# CHECK-NEXT: [BuddyArena] out of space

build("threads", THREADS)
run = subprocess.run([path("threads")], capture_output=True, text=True, env=env)
print(run.stdout.strip())
# CHECK: threads: buffers disjoint 1
# ThreadSanitizer, where it builds and runs: it cannot start in some
# containers (high ASLR entropy that it may not disable), then unavailable.
tsan = "unavailable"
if build("threads_tsan", THREADS, ["-fsanitize=thread"]):
    run = subprocess.run(
        [path("threads_tsan")], capture_output=True, text=True, env=env
    )
    if "data race" in run.stderr:
        tsan = "RACE"
    elif run.returncode == 0 and "threads:" in run.stdout:
        tsan = "clean"
print("tsan:", tsan)
# CHECK: tsan: {{clean|unavailable}}
