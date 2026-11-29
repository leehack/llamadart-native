#pragma once

#if defined(LLAMADART_TESTING)

#include <cstdint>

#if defined(_WIN32) && !defined(LLAMADART_API)
#define LLAMADART_TEST_HOOK_API __declspec(dllexport)
#else
#define LLAMADART_TEST_HOOK_API
#endif

#if !defined(LLAMADART_API)
#define LLAMADART_API LLAMADART_TEST_HOOK_API
#endif

extern "C" {

// Reports 1 after a tracked context's llama_free returns and 2 when its
// threadpools are about to be freed. A pool set shared with a draft context
// reports 2 once, when the last holder lets go.
LLAMADART_API void llama_dart_test_set_threadpool_observer(
    void (*observer)(int32_t event));

}

#endif
