#pragma once

#include "llama.h"

#include <cstdint>

// Counts the tokens of a vocabulary of n_vocab tokens for which is_eog holds
// and copies the first out_capacity of them, in ascending order, to
// out_tokens. Returns the full count, or -1 for invalid arguments, which
// writes nothing.
template <typename IsEog>
static inline int32_t llama_dart_collect_eog_tokens(int32_t n_vocab,
                                                    IsEog &&is_eog,
                                                    int32_t *out_vocab_size,
                                                    llama_token *out_tokens,
                                                    int32_t out_capacity) {
  if (n_vocab < 0 || out_capacity < 0 ||
      (out_tokens == nullptr && out_capacity > 0)) {
    return -1;
  }
  if (out_vocab_size != nullptr) {
    *out_vocab_size = n_vocab;
  }
  int32_t count = 0;
  for (llama_token token = 0; token < n_vocab; ++token) {
    if (is_eog(token)) {
      if (count < out_capacity) {
        out_tokens[count] = token;
      }
      ++count;
    }
  }
  return count;
}
