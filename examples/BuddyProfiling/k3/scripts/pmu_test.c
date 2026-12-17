// Tiny PMU calibration workload for perf stat on X100 vs A100 cores.
// mode "alu":    N iterations of a dependent integer chain -> known instruction
// count mode "stream": sweep a 256 MiB buffer with a 64-byte stride -> cache /
// TLB misses mode "branch": data-dependent unpredictable branches -> branch
// misses
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "alu";
  long n = argc > 2 ? atol(argv[2]) : 200000000L;
  volatile uint64_t sink;
  if (!strcmp(mode, "alu")) {
    uint64_t x = 1;
    // loop body: 4 ALU ops + addi + bne = 6 instructions per iteration (checked
    // with objdump)
    for (long i = 0; i < n; i++) {
      __asm__ volatile("add %0, %0, %1\n\txor %0, %0, %1\n\tslli %0, %0, "
                       "1\n\tsrli %0, %0, 1\n"
                       : "+r"(x)
                       : "r"(i));
    }
    sink = x;
  } else if (!strcmp(mode, "stream")) {
    size_t sz = 256u << 20;
    char *b = malloc(sz);
    memset(b, 1, sz);
    uint64_t s = 0;
    for (int r = 0; r < (int)(n / 100000000L + 1); r++)
      for (size_t i = 0; i < sz; i += 64)
        s += b[i];
    sink = s;
    free(b);
  } else if (!strcmp(mode, "branch")) {
    uint64_t s = 0, r = 88172645463325252ULL;
    for (long i = 0; i < n; i++) {
      r ^= r << 13;
      r ^= r >> 7;
      r ^= r << 17; // xorshift
      if (r & 1)
        s += i;
      else
        s ^= i;
    }
    sink = s;
  }
  (void)sink;
  return 0;
}
