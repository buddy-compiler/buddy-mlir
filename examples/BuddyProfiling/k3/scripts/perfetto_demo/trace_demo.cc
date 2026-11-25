// Stretch goal: a Perfetto SDK timeline on riscv64 (SpacemiT K3), built
// natively with g++. A toy "inference runtime": a pool of worker threads (on
// the A100 cores when started as an AI process) runs parallel "kernel" regions
// (a float GEMV that streams a weight matrix, like a decode step) separated by
// barriers; the main thread emits prefill / decode_step slices and a tok/s
// counter. Every kernel slice carries the user-space cycles and instructions of
// that thread for the slice, read from per-thread perf_event_open() counters
// (self-monitoring, perf_event_paranoid=2 is fine), so the trace has PMU data
// per region -> IPC per kernel with SQL in trace_processor.
//
// Build: g++ -O2 -std=c++20 trace_demo.cc perfetto.o -o trace_demo -lpthread
// (see build_run.sh)
//        (perfetto.o: g++ -O1 -std=c++17 -c perfetto.cc)
// Run:   ./trace_demo out.pftrace [threads] [decode_steps]
#include "perfetto.h"

#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

PERFETTO_DEFINE_CATEGORIES(
    perfetto::Category("runtime").SetDescription("LLM runtime phases"),
    perfetto::Category("kernel").SetDescription("parallel kernel regions"));
PERFETTO_TRACK_EVENT_STATIC_STORAGE();

namespace {

struct Pmu { // cycles + instructions of the calling thread, user space only
  int fd_cyc = -1, fd_ins = -1;
  static int open1(uint64_t config, int group) {
    perf_event_attr a;
    std::memset(&a, 0, sizeof a);
    a.size = sizeof a;
    a.type = PERF_TYPE_HARDWARE;
    a.config = config;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, 0 /*this thread*/, -1, group,
                        0);
  }
  void open() {
    fd_cyc = open1(PERF_COUNT_HW_CPU_CYCLES, -1);
    fd_ins = open1(PERF_COUNT_HW_INSTRUCTIONS, fd_cyc);
  }
  uint64_t rd(int fd) const {
    uint64_t v = 0;
    if (fd >= 0 && ::read(fd, &v, sizeof v) != sizeof v)
      v = 0;
    return v;
  }
  uint64_t cycles() const { return rd(fd_cyc); }
  uint64_t instructions() const { return rd(fd_ins); }
};

constexpr int K =
    2048; // GEMV  y[N] = W[N x K] x[K], W streamed from DRAM every call
std::vector<float> W, X, Y;

void gemv_rows(int r0, int r1) {
  for (int r = r0; r < r1; ++r) {
    const float *w = &W[(size_t)r * K];
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
      acc += w[k] * X[k];
    Y[r] = acc;
  }
}

} // namespace

int main(int argc, char **argv) {
  const char *out = argc > 1 ? argv[1] : "trace_demo.pftrace";
  const int T = argc > 2 ? std::atoi(argv[2]) : 8;
  const int steps = argc > 3 ? std::atoi(argv[3]) : 16;
  const int kernels[] = {6144, 2048,
                         4096}; // rows per kernel ("glu", "down", "qkv")
  const char *names[] = {"k_glu_gemv", "k_down_gemv", "k_qkv_gemv"};
  const int maxN = 6144;
  W.assign((size_t)maxN * K, 0.5f);
  X.assign(K, 1.0f);
  Y.assign(maxN, 0.f);

  perfetto::TracingInitArgs args;
  args.backends |= perfetto::kInProcessBackend;
  perfetto::Tracing::Initialize(args);
  perfetto::TrackEvent::Register();

  perfetto::TraceConfig cfg;
  cfg.add_buffers()->set_size_kb(32 * 1024);
  auto *ds = cfg.add_data_sources()->mutable_config();
  ds->set_name("track_event");
  auto session = perfetto::Tracing::NewTrace();
  session->Setup(cfg);
  session->StartBlocking();

  // A toy pool: all T threads (main = thread 0) run every region, std::barrier
  // between regions.
  std::barrier sync(T);
  std::atomic<int> job{-1};
  std::atomic<bool> quit{false};
  auto region = [&](int tid, Pmu &pmu, int which) {
    const int N = kernels[which];
    const int r0 = (int)((long)N * tid / T),
              r1 = (int)((long)N * (tid + 1) / T);
    const uint64_t c0 = pmu.cycles(), i0 = pmu.instructions();
    TRACE_EVENT_BEGIN("kernel", perfetto::StaticString{names[which]}, "rows",
                      r1 - r0);
    gemv_rows(r0, r1);
    const uint64_t c1 = pmu.cycles(), i1 = pmu.instructions();
    TRACE_EVENT_END("kernel", "cycles", c1 - c0, "instructions", i1 - i0);
    TRACE_EVENT("kernel", "barrier_wait");
    sync.arrive_and_wait();
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < T; ++t)
    pool.emplace_back([&, t] {
      Pmu pmu;
      pmu.open();
      for (;;) {
        sync.arrive_and_wait(); // wait for a region
        if (quit.load())
          return;
        region(t, pmu, job.load());
      }
    });
  Pmu pmu0;
  pmu0.open();
  if (pmu0.fd_cyc < 0)
    std::perror("perf_event_open (PMU args will be 0)");
  auto run = [&](int which) {
    job.store(which);
    sync.arrive_and_wait(); // release the workers
    region(0, pmu0, which);
  };
  {
    TRACE_EVENT("runtime", "prefill");
    for (int c = 0; c < 4; ++c) {
      TRACE_EVENT("runtime", "prefill_chunk", "chunk", c);
      for (int l = 0; l < 4; ++l) {
        run(2);
        run(0);
        run(1);
      }
    }
  }
  for (int s = 0; s < steps; ++s) {
    auto t0 = std::chrono::steady_clock::now();
    {
      TRACE_EVENT("runtime", "decode_step", "step", s);
      for (int l = 0; l < 4; ++l) {
        run(2);
        run(0);
        run(1);
      }
    }
    double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    TRACE_COUNTER("runtime", "decode tok/s", 1.0 / dt);
  }
  quit.store(true);
  sync.arrive_and_wait();
  for (auto &th : pool)
    th.join();

  perfetto::TrackEvent::Flush();
  session->StopBlocking();
  std::vector<char> data(session->ReadTraceBlocking());
  std::ofstream(out, std::ios::binary)
      .write(data.data(), (std::streamsize)data.size());
  std::printf("wrote %zu bytes to %s (threads %d, decode steps %d)\n",
              data.size(), out, T, steps);
  return 0;
}
