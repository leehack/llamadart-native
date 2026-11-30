#pragma once

#if defined(LLAMADART_TESTING) && !defined(_WIN32)
#include "llama_dart_wrapper.h"
#include <stdio.h>

extern "C" LLAMADART_API enum llama_dart_file_sha256_status
llama_dart_test_sha256_and_close(FILE *file, int64_t size, uint8_t digest[32],
                                 const int8_t *cancel_flag);
#endif
