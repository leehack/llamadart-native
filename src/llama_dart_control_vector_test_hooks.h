#pragma once

#include "llama_dart_wrapper.h"

#if defined(LLAMADART_TESTING)
extern "C" LLAMADART_API void llama_dart_test_fail_next_control_vector_apply(void);
extern "C" LLAMADART_API void llama_dart_test_set_control_vector_observer(
    void (*observer)(const float *data, size_t len, int32_t n_embd,
                     int32_t start, int32_t end, void *user_data),
    void *user_data);
#endif
