#pragma once

#if defined(LLAMADART_TESTING)

#include "llama_dart_wrapper.h"

#include <limits>
#include <string>
#include <string_view>

struct llama_dart_asr_test_projector {
  bool mrope = false;
  std::string probe_reason;
};

struct llama_dart_asr_test_hooks {
  void *data = nullptr;
  size_t max_buffer_samples = std::numeric_limits<size_t>::max();
  void (*before_track)(void *) = nullptr;
  void (*before_release)(llama_dart_asr_stream *, void *) = nullptr;
  void (*before_queue_insert)() = nullptr;
  std::string_view old_segment_tail;
  std::string_view new_segment_head;
};

struct llama_dart_asr_test_input {
  void *data;
  int32_t (*push)(void *, const float *, size_t);
  int32_t (*flush)(void *);
  int32_t (*step)(void *);
  const float *embeddings = nullptr;
  bool fail_fill = false;
  void (*after_decode)(void *) = nullptr;
  void (*after_synchronize)(void *) = nullptr;
};

extern "C" {

// The calling thread borrows the hooks until they are cleared.
LLAMADART_API void
llama_dart_test_asr_set_hooks(const llama_dart_asr_test_hooks *hooks);
LLAMADART_API mtmd_context *
llama_dart_test_asr_set_projector(llama_dart_asr_test_projector *projector);
LLAMADART_API llama_dart_asr_stream *
llama_dart_test_asr_input_stream(const llama_dart_asr_test_input *input,
                                llama_context *ctx = nullptr);
#if LLAMADART_HAS_BATCH_EXT
LLAMADART_API int32_t llama_dart_test_asr_decode_rows(
    llama_context *ctx, llama_seq_id sequence_id, llama_pos n_past,
    const float *embeddings, int32_t rows, bool fail_fill);
#endif
}

#endif
