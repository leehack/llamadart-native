#pragma once

#include "llama_dart_wrapper.h"

#if defined(LLAMADART_TESTING)
extern "C" LLAMADART_API void llama_dart_test_fail_next_control_vector_apply(void);
#endif
