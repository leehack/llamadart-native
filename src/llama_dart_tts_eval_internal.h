#pragma once

#include "ggml-backend.h"

#include <atomic>
#include <cstdint>

static constexpr double llama_dart_tts_eval_budget = 2.5e9;
static constexpr double llama_dart_tts_eval_cpu_first_budget = 1.8e9;
static constexpr double llama_dart_tts_eval_cpu_budget = 5.0e8;
static constexpr double llama_dart_tts_eval_cpu_non_matmul_weight = 32.0;

static inline bool llama_dart_tts_cancel_observed(std::atomic<bool> *latched,
                                                  const int8_t *flag) {
  using atomic_flag_byte = std::atomic<int8_t>;
  static_assert(sizeof(atomic_flag_byte) == sizeof(int8_t) &&
                    alignof(atomic_flag_byte) == alignof(int8_t) &&
                    atomic_flag_byte::is_always_lock_free,
                "a caller-owned cancel byte must be readable atomically");
  if (latched->load(std::memory_order_acquire)) {
    return true;
  }
  if (flag == nullptr ||
      reinterpret_cast<const atomic_flag_byte *>(flag)->load(
          std::memory_order_relaxed) == 0) {
    return false;
  }
  latched->store(true, std::memory_order_release);
  return true;
}

struct llama_dart_tts_eval_chunker {
  double budget = llama_dart_tts_eval_budget;
  double work = 0.0;
  bool boundary_due = false;
  bool past_first_boundary = false;
};

static inline double llama_dart_tts_eval_node_work(const ggml_tensor *node) {
  switch (node->op) {
  case GGML_OP_NONE:
  case GGML_OP_VIEW:
  case GGML_OP_RESHAPE:
  case GGML_OP_PERMUTE:
  case GGML_OP_TRANSPOSE:
    return 0.0;
  case GGML_OP_MUL_MAT:
    return static_cast<double>(ggml_nelements(node)) *
           static_cast<double>(node->src[0]->ne[0]);
  default:
    return static_cast<double>(ggml_nelements(node));
  }
}

static inline bool llama_dart_tts_eval_is_cpu_tensor(const ggml_tensor *node) {
  if (node->buffer == nullptr) {
    return false;
  }
  const auto buft = ggml_backend_buffer_get_type(node->buffer);
  if (buft == nullptr) {
    return false;
  }
  // Metal shared buffers are host-accessible as well. The plain CPU buffer
  // type has no device in ggml.
  const auto device = ggml_backend_buft_get_device(buft);
  return device == nullptr ||
         ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// The code predictor runs first and feeds sampled indices to get_rows, so a
// cancel waits until the first budget boundary. A break stops only the
// current scheduler split; later splits still run.
//
// Keep accelerator boundaries on MUL_MAT. After the first boundary on CPU,
// weight bandwidth-heavy ops too, but keep RMS_NORM with its fused MUL.
static inline bool llama_dart_tts_eval_answer(
    llama_dart_tts_eval_chunker *chunker, const ggml_tensor *node, bool ask,
    bool cancelled, bool on_cpu = false) {
  if (!ask) {
    return !cancelled;
  }
  if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
    return false;
  }
  if (cancelled && chunker->past_first_boundary) {
    return true;
  }
  const bool fine_cpu_chunks = on_cpu && chunker->past_first_boundary;
  const double budget = fine_cpu_chunks ? llama_dart_tts_eval_cpu_budget
      : on_cpu ? llama_dart_tts_eval_cpu_first_budget : chunker->budget;
  const bool matmul = node->op == GGML_OP_MUL_MAT;
  const double work = llama_dart_tts_eval_node_work(node);
  chunker->work += fine_cpu_chunks && !matmul
      ? work * llama_dart_tts_eval_cpu_non_matmul_weight : work;
  if (chunker->work >= budget) {
    chunker->boundary_due = true;
  }
  const bool boundary_op = fine_cpu_chunks
      ? work > 0.0 && node->op != GGML_OP_RMS_NORM : matmul;
  if (!chunker->boundary_due || !boundary_op) {
    return false;
  }
  chunker->work = 0.0;
  chunker->boundary_due = false;
  chunker->past_first_boundary = true;
  return true;
}
