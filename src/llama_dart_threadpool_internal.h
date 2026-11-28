#pragma once

#include "ggml-cpu.h"

#include <cstdint>

// Persistent CPU thread pools of one llama context. ggml spawns and joins a
// disposable pool for every graph compute when a context has none.
struct llama_dart_threadpool_set {
  ggml_threadpool_t pool = nullptr;
  ggml_threadpool_t pool_batch = nullptr;
  decltype(ggml_threadpool_free) *free_fn = nullptr;
  int32_t n_threads = 0;
  int32_t n_threads_batch = 0;
  uint32_t poll = 0;

  llama_dart_threadpool_set() = default;
  llama_dart_threadpool_set(const llama_dart_threadpool_set &) = delete;
  llama_dart_threadpool_set &
  operator=(const llama_dart_threadpool_set &) = delete;
  ~llama_dart_threadpool_set();
};
