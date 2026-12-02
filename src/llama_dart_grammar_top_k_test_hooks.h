#pragma once

#if defined(LLAMADART_TESTING)
#include "llama_dart_wrapper.h"

extern "C" LLAMADART_API llama_token llama_dart_test_sample_candidates(
    struct llama_sampler *sampler, struct llama_token_data_array *candidates);

extern "C" LLAMADART_API void
llama_dart_test_set_grammar_top_k_init_hook(void (*hook)());
extern "C" LLAMADART_API void
llama_dart_test_set_grammar_top_k_p_init_hook(void (*hook)());
#endif
