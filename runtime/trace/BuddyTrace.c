//===- BuddyTrace.c - Linux userspace Chrome-Trace runtime ----------------===//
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

#define _GNU_SOURCE
#include "BuddyTrace.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define BUDDY_TRACE_CHUNK_CAP 4096

typedef struct {
  uint64_t ts_ns;
  int64_t id;
  int64_t tid;
  int64_t path[4];
  int32_t depth;
  char ph; /* 'B' = Begin, 'E' = End */
} BuddyTraceEvent;

typedef struct BuddyTraceChunk {
  struct BuddyTraceChunk *next;
  size_t count;
  BuddyTraceEvent events[BUDDY_TRACE_CHUNK_CAP];
} BuddyTraceChunk;

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_list_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_enabled = 0;
static char *g_output_path = NULL;
static uint64_t g_base_ns = 0;
static int64_t g_pid = 0;
static BuddyTraceChunk *g_head = NULL;
static BuddyTraceChunk *g_tail = NULL;

static __thread BuddyTraceChunk *tl_chunk = NULL;
static __thread int64_t tl_tid = 0;

static uint64_t getMonotonicNs(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void buddyTraceFlush(void) {
  pthread_mutex_lock(&g_list_mutex);
  __atomic_store_n(&g_enabled, 0, __ATOMIC_RELEASE);

  if (g_output_path) {
    FILE *fp = fopen(g_output_path, "w");
    if (!fp) {
      fprintf(stderr, "[BuddyTrace] Failed to open trace file: %s\n",
              g_output_path);
    } else {
      fprintf(fp, "{\n  \"traceEvents\": [\n");
      int first = 1;
      for (BuddyTraceChunk *c = g_head; c != NULL; c = c->next) {
        for (size_t i = 0; i < c->count; ++i) {
          const BuddyTraceEvent *ev = &c->events[i];
          uint64_t rel_ns =
              (ev->ts_ns >= g_base_ns) ? (ev->ts_ns - g_base_ns) : 0;
          double ts_us = (double)rel_ns / 1000.0;
          int32_t d = ev->depth;
          if (d < 0)
            d = 0;
          if (d > 4)
            d = 4;

          if (!first)
            fprintf(fp, ",\n");
          first = 0;

          fprintf(fp,
                  "    {\"name\": \"trace_%" PRId64
                  "\", \"cat\": \"buddy_trace\", \"ph\": \"%c\", "
                  "\"ts\": %.3f, \"pid\": %" PRId64 ", \"tid\": %" PRId64
                  ", \"args\": {\"id\": %" PRId64 ", \"depth\": %" PRId32
                  ", \"path\": [",
                  ev->id, ev->ph, ts_us, g_pid, ev->tid, ev->id, d);
          for (int32_t k = 0; k < d; ++k) {
            fprintf(fp, "%s%" PRId64, (k > 0 ? ", " : ""), ev->path[k]);
          }
          fprintf(fp, "]}}");
        }
      }
      fprintf(fp, "\n  ]\n}\n");
      fclose(fp);
    }
    free(g_output_path);
    g_output_path = NULL;
  }

  BuddyTraceChunk *cur = g_head;
  while (cur) {
    BuddyTraceChunk *next = cur->next;
    free(cur);
    cur = next;
  }
  g_head = NULL;
  g_tail = NULL;
  pthread_mutex_unlock(&g_list_mutex);
}

static void buddyTraceInit(void) {
  const char *env = getenv("BUDDY_TRACE");
  if (!env || env[0] == '\0') {
    __atomic_store_n(&g_enabled, 0, __ATOMIC_RELEASE);
    return;
  }
  g_output_path = strdup(env);
  if (!g_output_path) {
    __atomic_store_n(&g_enabled, 0, __ATOMIC_RELEASE);
    return;
  }
  g_pid = (int64_t)getpid();
  g_base_ns = getMonotonicNs();
  atexit(buddyTraceFlush);
  __atomic_store_n(&g_enabled, 1, __ATOMIC_RELEASE);
}

static void recordTraceEvent(char ph, int64_t id, int64_t depth, int64_t path0,
                             int64_t path1, int64_t path2, int64_t path3) {
  pthread_once(&g_init_once, buddyTraceInit);
  if (!__atomic_load_n(&g_enabled, __ATOMIC_ACQUIRE))
    return;

  if (!tl_chunk || tl_chunk->count >= BUDDY_TRACE_CHUNK_CAP) {
    BuddyTraceChunk *next_chunk =
        (BuddyTraceChunk *)malloc(sizeof(BuddyTraceChunk));
    if (!next_chunk)
      return;
    next_chunk->next = NULL;
    next_chunk->count = 0;

    pthread_mutex_lock(&g_list_mutex);
    if (!__atomic_load_n(&g_enabled, __ATOMIC_ACQUIRE)) {
      pthread_mutex_unlock(&g_list_mutex);
      free(next_chunk);
      return;
    }
    if (!g_head) {
      g_head = next_chunk;
      g_tail = next_chunk;
    } else {
      g_tail->next = next_chunk;
      g_tail = next_chunk;
    }
    pthread_mutex_unlock(&g_list_mutex);
    tl_chunk = next_chunk;
  }

  if (tl_tid == 0)
    tl_tid = (int64_t)syscall(SYS_gettid);

  BuddyTraceEvent *ev = &tl_chunk->events[tl_chunk->count++];
  ev->ts_ns = getMonotonicNs();
  ev->id = id;
  ev->tid = tl_tid;
  ev->path[0] = path0;
  ev->path[1] = path1;
  ev->path[2] = path2;
  ev->path[3] = path3;
  ev->depth = (int32_t)depth;
  ev->ph = ph;
}

void _mlir_ciface_buddyTraceCycleStartPath(int64_t id, int64_t depth,
                                           int64_t path0, int64_t path1,
                                           int64_t path2, int64_t path3) {
  recordTraceEvent('B', id, depth, path0, path1, path2, path3);
}

void _mlir_ciface_buddyTraceCycleEndPath(int64_t id, int64_t depth,
                                         int64_t path0, int64_t path1,
                                         int64_t path2, int64_t path3) {
  recordTraceEvent('E', id, depth, path0, path1, path2, path3);
}
