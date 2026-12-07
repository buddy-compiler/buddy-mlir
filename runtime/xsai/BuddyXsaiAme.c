//===- BuddyXsaiAme.c - Check the XSAIAME matrix unit of a model ---------===//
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
// Linked into each library that holds the code of a buddy-codegen model built
// with "prefill_xsai_ame": true. Its prefill matmuls run on the XSAI matrix
// unit (Zames and Zmasync) in complete tiles only: 128 x 128 C tiles of 32-bit
// elements and A/B rows of 512 bits. On a CPU without the matrix unit the
// model dies of an illegal instruction in its first matmul; on a matrix unit
// of other tile dimensions it computes wrong results. When the library is
// loaded, it reads the tile dimensions of the CPU (the tlenb, trlenb and
// alenb CSRs) and stops the process if they are missing or differ.
//
// It checks the CPU of the thread that loads the library, once: a last
// guard, not a check of every thread.
//
//===----------------------------------------------------------------------===//

#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

// The tile the generated code is built for (XSAIAMETileRules.h).
enum {
  kTileRows = 128,
  kRowBytes = 512 / 8,
  kAccumulatorBytes = kTileRows * kTileRows * 4,
};

static sigjmp_buf buddyXsaiAmeIllegal;

static void buddyXsaiAmeOnIllegal(int sig) {
  (void)sig;
  siglongjmp(buddyXsaiAmeIllegal, 1);
}

__attribute__((constructor)) static void buddyXsaiAmeCheck(void) {
  struct sigaction probe, previous;
  memset(&probe, 0, sizeof(probe));
  probe.sa_handler = buddyXsaiAmeOnIllegal;
  sigemptyset(&probe.sa_mask);
  sigaction(SIGILL, &probe, &previous);
  // volatile: they are read after siglongjmp
  volatile unsigned long tlenb = 0, trlenb = 0, alenb = 0;
  volatile int present = 0;
  if (!sigsetjmp(buddyXsaiAmeIllegal, 1)) {
    unsigned long value;
    // tlenb, trlenb, alenb (CSRs 0xcc1-0xcc3) by number: the assembler knows
    // their names only with Zames
    __asm__ volatile("csrr %0, 0xcc1" : "=r"(value));
    tlenb = value;
    __asm__ volatile("csrr %0, 0xcc2" : "=r"(value));
    trlenb = value;
    __asm__ volatile("csrr %0, 0xcc3" : "=r"(value));
    alenb = value;
    present = 1;
  }
  sigaction(SIGILL, &previous, NULL);

  if (!present) {
    fprintf(stderr, "buddy model: built for the XSAI matrix unit (Zames and "
                    "Zmasync), but this CPU or its kernel has none.\n");
  } else if (tlenb == kTileRows * kRowBytes && trlenb == kRowBytes &&
             alenb == kAccumulatorBytes) {
    return;
  } else {
    fprintf(stderr,
            "buddy model: built for XSAI matrix tiles of %d rows of %d bits "
            "(tlenb %d, trlenb %d, alenb %d), but this CPU has tlenb %lu, "
            "trlenb %lu, alenb %lu: the results would be wrong.\n",
            kTileRows, kRowBytes * 8, kTileRows * kRowBytes, kRowBytes,
            kAccumulatorBytes, tlenb, trlenb, alenb);
  }
  // not exit(): it would run the destructors under the loader's lock
  _exit(1);
}
