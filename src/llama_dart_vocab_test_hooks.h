#pragma once

#if defined(LLAMADART_TESTING)
#include "llama_dart_wrapper.h"

// Called once inside the scan of llama_dart_model_get_eog_tokens, after the
// vocabulary size has been read.
extern "C" LLAMADART_API void
llama_dart_test_set_model_eog_tokens_hook(void (*hook)());
#endif
