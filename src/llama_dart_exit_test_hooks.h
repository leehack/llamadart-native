#pragma once

#if defined(LLAMADART_TESTING)
#include "llama_dart_wrapper.h"

extern "C" LLAMADART_API bool llama_dart_test_exit_teardown_started();
extern "C" LLAMADART_API int32_t llama_dart_test_exit_in_flight_calls();
extern "C" LLAMADART_API void
llama_dart_test_set_exit_park_hook(void (*hook)(void *), void *data);
#if defined(__linux__) && !defined(__ANDROID__)
extern "C" LLAMADART_API bool llama_dart_test_linux_exit_requested();
extern "C" LLAMADART_API int32_t llama_dart_test_exit_registrations();
extern "C" LLAMADART_API void llama_dart_test_set_exit_register_interval_ms(int32_t ms);
#endif
#endif
