#pragma once

#include "llama_dart_wrapper.h"

#include <cmath>
#include <cstdint>
#include <random>

// The parts of upstream's examples/diffusion/diffusion.cpp that hold no state.
// Their arithmetic has to stay as upstream has it, for token parity.

static inline float llama_dart_diffusion_confidence(
    const llama_token_data_array &cur_p, int32_t algorithm,
    std::mt19937 &rng) {
  switch (algorithm) {
  case LLAMA_DART_DIFFUSION_ALGORITHM_ENTROPY_BASED: {
    float entropy = 0.0f;
    const float epsilon = 1e-10f;
    for (size_t i = 0; i < cur_p.size; i++) {
      float prob = cur_p.data[i].p;
      entropy += prob * logf(prob + epsilon);
    }
    return -entropy;
  }
  case LLAMA_DART_DIFFUSION_ALGORITHM_MARGIN_BASED:
    return (cur_p.size > 1) ? cur_p.data[0].p - cur_p.data[1].p
                            : cur_p.data[0].p;
  case LLAMA_DART_DIFFUSION_ALGORITHM_RANDOM: {
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    return uniform(rng);
  }
  default:
    return cur_p.data[cur_p.selected].p;
  }
}

static inline int32_t llama_dart_diffusion_timestep_transfer(
    int32_t step, int32_t total_steps, int32_t remaining_masked, float eps) {
  float t = 1.0f - (float)step / total_steps * (1.0f - eps);
  float s = 1.0f - (float)(step + 1) / total_steps * (1.0f - eps);
  float p_transfer = (step < total_steps - 1) ? (1.0f - s / t) : 1.0f;
  return (int32_t)(remaining_masked * p_transfer);
}

// The row of the canvas logits that predicts a position. Position 0 has no
// earlier one, so it reads its own row when the logits are shifted.
static inline int32_t llama_dart_diffusion_logits_row(bool shift_logits,
                                                      int32_t position) {
  return shift_logits && position > 0 ? position - 1 : position;
}

// The share of a block's masked positions that the block's step fills.
static inline int32_t llama_dart_diffusion_block_transfer(int32_t step,
                                                          int32_t steps,
                                                          int32_t mask_count) {
  return mask_count / steps + (step < mask_count % steps ? 1 : 0);
}

#if defined(LLAMADART_TESTING)
// The calling thread borrows the hooks until they are cleared.
struct llama_dart_diffusion_test_hooks {
  void *data = nullptr;
  // Replaces the status of a decode that ran.
  int32_t (*decode_status)(void *, int32_t) = nullptr;
  // After a successful decode, before its logits are read.
  void (*after_decode)(void *) = nullptr;
};

extern "C" LLAMADART_API void llama_dart_test_diffusion_set_hooks(
    const llama_dart_diffusion_test_hooks *hooks);
#endif
