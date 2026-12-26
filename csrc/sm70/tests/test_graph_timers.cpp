// SPDX-License-Identifier: Apache-2.0
// Replays must publish new timestamps, without changing a cross-stream edge.
#include "onecat/runtime.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
void check(OnecatStatus status, int line) {
  if (status != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] graph timer line %d: %s\n", line,
                 onecat_last_error());
    std::exit(EXIT_FAILURE);
  }
}
#define OK(call) check((call), __LINE__)
}  // namespace

int main() {
  OnecatSession session = nullptr;
  OK(onecat_session_create(0, &session));
  auto compute = onecat_session_compute_stream(session);
  auto producer = onecat_session_copy_stream(session);
  OnecatGraphCache graph = nullptr;
  OnecatEvent start{}, end{}, outer{}, fork{}, join{};
  OK(onecat_graph_cache_create(session, &graph));
  OK(onecat_event_create(session, true, &start));
  OK(onecat_event_create(session, true, &end));
  OK(onecat_event_create(session, true, &outer));
  OK(onecat_event_create(session, false, &fork));
  OK(onecat_event_create(session, false, &join));
  constexpr size_t bytes = 8u << 20;
  void* data = nullptr;
  OK(onecat_vram_alloc(session, bytes, &data));
  OK(onecat_stream_sync(compute));
  OK(onecat_graph_begin_capture(graph, compute));
  OK(onecat_event_record(start, compute));
  OK(onecat_event_record(fork, compute));
  OK(onecat_stream_wait_event(producer, fork));
  OK(onecat_memset_async(data, 51, bytes, producer));
  OK(onecat_event_record(join, producer));
  OK(onecat_stream_wait_event(compute, join));
  OK(onecat_event_record(end, compute));
  OK(onecat_graph_end_capture(graph, 7, compute));
  for (int i = 0; i < 3; ++i) {
    OK(onecat_memset_async(data, 0, bytes, compute));
    OK(onecat_event_record(outer, compute));
    OK(onecat_graph_launch(graph, 7, compute));
    int word = 0;
    OK(onecat_memcpy_d2h_async(&word, data, sizeof(word), compute));
    OK(onecat_stream_sync(compute));
    float us = 0, from_outer = 0;
    OK(onecat_event_elapsed_us(start, end, &us));
    OK(onecat_event_elapsed_us(outer, end, &from_outer));
    if (word != 0x33333333 || !std::isfinite(us) || !std::isfinite(from_outer) ||
        us <= 0 || from_outer < us) {
      std::fprintf(stderr, "[FAIL] replay %d: %d, %g/%g us\n", i, word, us, from_outer);
      return EXIT_FAILURE;
    }
  }
  onecat_graph_cache_destroy(graph);
  onecat_vram_free(session, data);
  onecat_event_destroy(start);
  onecat_event_destroy(end);
  onecat_event_destroy(outer);
  onecat_event_destroy(fork);
  onecat_event_destroy(join);
  onecat_session_destroy(session);
  std::puts("[PASS] external timing and internal fork/join on three graph replays");
  return EXIT_SUCCESS;
}
