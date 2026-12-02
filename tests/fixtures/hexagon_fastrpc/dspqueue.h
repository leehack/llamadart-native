#pragma once

#include <stdint.h>

using dspqueue_t = uint64_t;
using dspqueue_callback = void (*)(dspqueue_t, void *);
enum { DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER = 1, DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT = 2 };

struct dspqueue_buffer {
    void *ptr;
    int fd;
    uint32_t flags;
    uint32_t offset;
    uint32_t size;
};

extern "C" {
int dspqueue_create(int, uint32_t, uint32_t, uint32_t, dspqueue_callback, dspqueue_callback,
                    void *, dspqueue_t *);
int dspqueue_export(dspqueue_t, uint64_t *);
int dspqueue_close(dspqueue_t);
int dspqueue_read(dspqueue_t, uint32_t *, uint32_t, uint32_t *, dspqueue_buffer *,
                  uint32_t, uint32_t *, uint8_t *, uint32_t);
int dspqueue_write(dspqueue_t, uint32_t, uint32_t, const dspqueue_buffer *,
                   uint32_t, const uint8_t *, uint32_t);
}
