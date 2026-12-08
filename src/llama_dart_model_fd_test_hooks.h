#pragma once

#if defined(LLAMADART_TESTING) && !defined(_WIN32)
#include "llama_dart_wrapper.h"

enum class llama_dart_model_fd_setup_step { seek, open_stream };

extern "C" LLAMADART_API void llama_dart_test_set_model_fd_setup_hooks(
    int (*setup_error)(llama_dart_model_fd_setup_step), void (*diagnostic)());
#endif
