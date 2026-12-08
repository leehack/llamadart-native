#pragma once

#if defined(LLAMADART_TESTING)
#include "llama_dart_wrapper.h"

extern "C" LLAMADART_API bool llama_dart_test_exit_teardown_started();
#endif
