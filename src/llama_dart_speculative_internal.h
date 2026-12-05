#pragma once

#include "llama_dart_session_lifetime_internal.h"
#include "llama_dart_threadpool_internal.h"
#include "llama_dart_speculative_compat.h"
#include "llama_dart_wrapper.h"
#include "speculative.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_dart_speculative {
  llama_dart_internal::session_lifetime lifetime{
      this, llama_dart_internal::session_kind::speculative};
  llama_context *ctx_tgt = nullptr;
  llama_context *ctx_dft = nullptr;
  std::shared_ptr<llama_dart_threadpool_set> threadpools;
  common_speculative *spec = nullptr;
  // Attached to ctx_dft at sequence 0 and owned here, so it is detached
  // before common_speculative_free and freed after it.
  llama_sampler *draft_sampler_chain = nullptr;
  std::vector<llama_token> suppressed_tokens;
  std::vector<uint32_t> target_output_layer_ids;
  std::vector<llama_token> prompt;
  std::vector<llama_token> draft;
  std::vector<int8_t> process_output_mask;
  llama_dart_speculative_embedding_requirements embedding_requirements;
  bool caps_draft_process_outputs = false;
  bool has_last_draft = false;
};

#if defined(LLAMADART_TESTING)
extern "C" LLAMADART_API void
llama_dart_test_speculative_set_internal_accept_hook(void (*hook)());
#endif
