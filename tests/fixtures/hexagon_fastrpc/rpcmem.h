#pragma once

#include <stddef.h>

enum { RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS };

extern "C" {
void *rpcmem_alloc2(int, unsigned, size_t);
void rpcmem_free(void *);
int rpcmem_to_fd(void *);
}
